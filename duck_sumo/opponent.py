"""The sumo opponent: the learner's past selves, a pool of frozen actors, one drawn per env per bout.

The tug's `OpponentAction` drives the `opponent` duck with one frozen ONNX on one constant command:
to PPO it is a fixed part of the environment. Here the same term (same 61-number `observe()`, same
servos, same "both ducks act on one state" timing) instead:
- reacts: its command's twist slots are the referee pilot's `twist_opp` toward the learner, written
  into a per-env (n, 13) buffer each step (head and body slots stay 0, as the Arena sends);
- evolves: its weights come from `SlotPool`, P = 8 stacked actors run as one batched forward, each env
  picking its own slot's row. Slot 0 is `walker.onnx` (the learner at iteration 0), slot 1 the user's
  own walker (walk-4096-v1) when `load_actor` reads it, slots 2-7 a ring of learner snapshots that
  `SumoRunner.save()` pushes every SNAPSHOT_INTERVAL iterations (slot 2 starts as a walker copy, so
  the ring is never empty).
A slot and a `stand` flag are drawn per env at reset (`SLOT_PROBS`; stand = zero twist, the pilot
reads it). Both live in `env._sumo` (state.py), the referee counts each bout's outcome against the
slot that fought it. The observation stays clean and the action deterministic, as the tug's and the
Arena's opponent.

Perception mode (`SumoOpponentActionCfg.percept`, False by default; the aware task, aware.py, sets it):
the opponent's observation is the same 61 numbers followed by `perception.opponent_percept(env,
"opponent")`, the PERCEPT_DIM numbers its own camera and odometry would give it (the learner's view
of the bout, mirrored), and the pool is OBS_DIM + PERCEPT_DIM = 69 inputs wide. A 69-input aware
snapshot loads as it is; a 61-input actor (the anchors, a base-task pool file's snapshots) gets zero
first-layer columns and normalizer mean 0 / std 1 for the 8 extra inputs (widen.py), so it acts on
the first 61 numbers exactly as it does alone and never sees the percept. With percept False nothing
here differs from the base task: the pool is 61 wide and `observe()` is the parent's.

Normalizer convention (rsl_rl 5.0.1 `EmpiricalNormalization.forward = (x - _mean) / (_std + eps)`, the
ONNX exporter folds eps into its Div): the pool stores `std` with eps already in, so ONNX anchors and
live snapshots share one formula, `(x - mean) / std`.

CONTRACT DEVIATION: none in names or signatures. Behaviour the contract does not spell out, or widens:
- anchor_mine falls back to the walker on any exception from `load_actor`/the shape check (the contract
  names FileNotFoundError/ValueError; a corrupt file raises protobuf's DecodeError, a renamed tensor a
  KeyError), logged with the reason; the fallback slot is named "anchor_mine=walker".
- `pool_dir` accepts a pool_it*.pt file, a pool dir, or a run dir holding `pool/` (env.py maps
  SUMO_POOL_DIR onto it in play only; this term reads no environment variable).
- `SlotPool.push` of the iteration the ring's most recent write holds overwrites that slot instead of
  taking a new one: rsl_rl saves twice at one iteration when the last iteration is a multiple of
  save_interval, and a resume re-saves its start iteration.
- A full ring is overwritten by write order (`SlotPool.age`, persisted in pool_it*.pt), not by smallest
  iteration: after a MICRODUCK_WARM_START load the iteration restarts at 0 under a restored pool of
  higher iterations. The referee still labels snap_newest/snap_oldest by iteration, so until the old
  run's snapshots are all overwritten (6 saves) those two scores name the old run's slots.
- `load_pool` re-draws the slot of any env whose slot is empty in the loaded pool, and marks every env
  tainted (weights changed mid-bout).
- Pool writes run under `torch.inference_mode()` (in-place writes into normal and inference tensors are
  both legal there), so the viewer may reload a checkpoint from inside its inference loop; the
  contract only requires writes outside the rollout, which still holds in training.
- `self.policy` (the parent's reference.onnx network) is rebound to the pool's forward, so even the
  parent's `process_actions` would run the pool; `process_actions` here still calls
  `JointPositionAction.process_actions` directly, as the contract says.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from microduck_challenges.sock_heist_6m.walker import WALKER
from microduck_challenges.tug_of_war.opponent import Normalize, OpponentAction, OpponentActionCfg, load_actor
from mjlab.envs.mdp.actions import JointPositionAction
from rsl_rl.models import MLPModel

from duck_sumo.constants import (
    ACT_DIM,
    COMMAND_DIM,
    HIDDEN_DIMS,
    NUM_STEPS_PER_ENV,
    OBS_DIM,
    PERCEPT_DIM,
    POOL_DIRNAME,
    POOL_FILE_FMT,
    POOL_SIZE,
    RING_SLOTS,
    SLOT_ANCHOR_MINE,
    SLOT_ANCHOR_WALKER,
    SLOT_PROBS,
    STAND_PROB_EARLY,
    STAND_PROB_LATE,
    STAND_SWITCH_ITER,
    WALK_4096_ONNX,
)
from duck_sumo.perception import opponent_percept
from duck_sumo.state import sumo_state
from duck_sumo.widen import can_widen, widen_input, widen_pool_state

SLOT_ITER_SEED = -1  # env._sumo.slot_iter of an anchor or of the ring's walker seed
SLOT_ITER_EMPTY = -2  # ... of a slot nothing was loaded into
POOL_FORMAT_VERSION = 1

_POOL_PREFIX, _POOL_SUFFIX = POOL_FILE_FMT.split("{it}")


def _writing():
    """The context every write into the pool's persistent tensors runs in.

    rsl_rl rolls out under `torch.inference_mode()`, play viewers may reload checkpoints inside it, and
    an env built under it would own inference tensors. In-place writes into both normal and inference
    tensors are legal inside inference mode (normal ones are what mjlab's own buffers are, written
    there every step), and nothing autograd could record happens in it. Only `copy_`/index writes into
    preallocated tensors run here, so no inference tensor outlives the block.
    """
    return torch.inference_mode()


def _linear_layers(modules: Sequence[torch.nn.Module], where: str) -> list[torch.nn.Linear]:
    """The Linear layers of `Linear, ELU, ..., ELU, Linear` (ELU alpha 1, the pool's activation).

    Anything else (another activation, a reshaping last layer such as a heteroscedastic Gaussian's
    Unflatten) is a ValueError naming `where`: the pool runs exactly this network."""
    linears = list(modules[0::2])
    activations = list(modules[1::2])
    if (
        len(modules) % 2 != 1
        or not all(isinstance(m, torch.nn.Linear) for m in linears)
        or not all(isinstance(m, torch.nn.ELU) and m.alpha == 1.0 for m in activations)
    ):
        names = [type(m).__name__ for m in modules]
        raise ValueError(f"{where}: layers {names}, the pool runs Linear, ELU, ..., ELU, Linear")
    return linears


def pool_file_iter(name: str) -> int | None:
    """N of a file named POOL_FILE_FMT (pool_it{N}.pt), else None."""
    if not (name.startswith(_POOL_PREFIX) and name.endswith(_POOL_SUFFIX)):
        return None
    digits = name[len(_POOL_PREFIX) : len(name) - len(_POOL_SUFFIX)]
    return int(digits) if digits.isdigit() else None


def find_pool_file(where: str | Path, max_it: int | None = None) -> Path | None:
    """The newest pool_it{N}.pt at `where` (that file itself, a pool dir, or a run dir holding
    POOL_DIRNAME), with N <= max_it when given; None when there is none."""
    where = Path(where).expanduser()
    if where.is_file():
        return where
    for directory in (where, where / POOL_DIRNAME):
        if not directory.is_dir():
            continue
        found = [(pool_file_iter(p.name), p) for p in directory.iterdir() if p.is_file()]
        found = [(it, p) for it, p in found if it is not None and (max_it is None or it <= max_it)]
        if found:
            return max(found, key=lambda f: f[0])[1]
    return None


class SlotPool:
    """P frozen actors (obs_dim -> 512 -> 256 -> 128 -> 14, ELU), stacked so one batched forward runs
    them all. obs_dim is OBS_DIM (61) for the base task, OBS_DIM + PERCEPT_DIM (69) in perception mode.

    `W[l]` is [P, out, in] (a Linear's weight per slot), `b[l]` [P, out], `mean`/`std` [P, obs_dim]
    the slot's observation normalizer with eps in `std`. `act` runs every slot on every env (4 bmm,
    about 3 GFLOP and 16 MB at 1024 envs) and keeps row `slot[e]` of env e: no masks, no per-slot
    launches, no host syncs; an empty slot's zero weights only produce rows nobody picks.

    An actor narrower than the pool (its inputs a prefix of the pool's observation: a 61-input actor
    in a 69-wide pool) is widened as it is written (widen.py: zero first-layer columns, mean 0 / std 1
    for the extra inputs), so it acts on the first 61 numbers exactly as it does alone. So is a
    narrower pool file. A wider actor or file is refused: its extra inputs would be cut off.

    `slot_iter` / `slot_filled` are env._sumo's (P,) tensors, written in place: SLOT_ITER_SEED for an
    anchor or the seed, SLOT_ITER_EMPTY for an empty slot, else the learner iteration snapshotted.
    A plain object, not an nn.Module: nothing here is a parameter, and nothing else should see it.
    """

    def __init__(
        self,
        num_slots: int,
        device,
        slot_iter: torch.Tensor,
        slot_filled: torch.Tensor,
        obs_dim: int = OBS_DIM,
        hidden: tuple[int, ...] = HIDDEN_DIMS,
        act_dim: int = ACT_DIM,
    ):
        if num_slots <= RING_SLOTS[0]:
            raise ValueError(f"{num_slots} slots: the pool needs the two anchors and at least one ring slot")
        if tuple(slot_iter.shape) != (num_slots,) or tuple(slot_filled.shape) != (num_slots,):
            raise ValueError(f"slot_iter {tuple(slot_iter.shape)} / slot_filled {tuple(slot_filled.shape)}, not ({num_slots},)")
        self.num_slots = num_slots
        self.device = torch.device(device)
        self.dims = (obs_dim, *hidden, act_dim)
        self.W = [torch.zeros(num_slots, o, i, device=self.device) for i, o in zip(self.dims[:-1], self.dims[1:])]
        self.b = [torch.zeros(num_slots, o, device=self.device) for o in self.dims[1:]]
        self.mean = torch.zeros(num_slots, obs_dim, device=self.device)
        self.std = torch.ones(num_slots, obs_dim, device=self.device)  # never 0: empty rows stay finite
        self.slot_iter = slot_iter
        self.slot_filled = slot_filled
        self.names = ["empty"] * num_slots
        # Write order (host-side): age[s] = the write clock when slot s was last written, -1 if never.
        # The ring overwrites by write order, not by iteration number, because iterations do not always
        # grow: a MICRODUCK_WARM_START load (mjlab_microduck Patch 5) restarts the iteration at 0 while
        # the pool restored with the checkpoint still holds the source run's snapshots (650..900, say).
        self.age = [-1] * num_slots
        self._clock = 0
        # The ring is RING_SLOTS (2..7) for the real pool, 2..num_slots-1 for a smaller one (tests).
        self.ring = tuple(range(RING_SLOTS[0], num_slots))
        self._ring = torch.tensor(self.ring, dtype=torch.long, device=self.device)
        self._anchors = torch.tensor((SLOT_ANCHOR_WALKER, SLOT_ANCHOR_MINE), dtype=torch.long, device=self.device)
        self._probs = torch.tensor(SLOT_PROBS, dtype=torch.float32, device=self.device)
        with _writing():
            self.slot_iter.fill_(SLOT_ITER_EMPTY)
            self.slot_filled.fill_(False)

    # --- Writing slots (build time and SumoRunner.save/load only) ----------------------------------

    def _write(
        self,
        slot: int,
        linears: Sequence[torch.nn.Linear],
        mean: torch.Tensor,
        std: torch.Tensor,
        it: int,
        name: str,
    ) -> None:
        """Check every shape first (a refused network leaves the slot as it was), then copy in.

        Only the input may differ from the pool's, and only narrower: the first layer and the
        normalizer are then widened (widen.py). At the pool's own width they are copied as given."""
        if not 0 <= slot < self.num_slots:
            raise IndexError(f"slot {slot} outside the pool's {self.num_slots}")
        mean, std = mean.detach().reshape(-1), std.detach().reshape(-1)
        shapes = [tuple(layer.weight.shape) for layer in linears]
        wanted = [tuple(w.shape[1:]) for w in self.W]
        width = shapes[0][1]  # the network's input; _linear_layers guarantees one Linear at least
        dims = (width, *(s[0] for s in shapes))
        fits = can_widen(dims, self.dims) and shapes[1:] == wanted[1:]
        if not fits or mean.numel() != width or std.numel() != width:
            raise ValueError(
                f"{name}: layers {shapes}, normalizer {mean.numel()}/{std.numel()}; "
                f"the pool's are {wanted}, {self.dims[0]} (a narrower input is padded, a wider one refused)"
            )
        if not bool(torch.all(std > 0)):
            raise ValueError(f"{name}: a normalizer std is <= 0")
        weights = [layer.weight.detach() for layer in linears]
        weights[0], mean, std = widen_input(weights[0], mean, std, self.dims[0])  # as is at full width
        with _writing():
            for l, (layer, weight) in enumerate(zip(linears, weights)):
                self.W[l][slot].copy_(weight)
                self.b[l][slot].copy_(layer.bias.detach())
            self.mean[slot].copy_(mean)
            self.std[slot].copy_(std)
            self.slot_iter[slot] = int(it)
            self.slot_filled[slot] = True
        self.names[slot] = name
        self.age[slot] = self._clock
        self._clock += 1

    def load_sequential(self, slot: int, seq: torch.nn.Sequential, it: int, name: str) -> None:
        """Load `load_actor()`'s output: Normalize (eps already in its std), then the layers."""
        normalize, *layers = list(seq)
        if not isinstance(normalize, Normalize):
            raise ValueError(f"{name}: first module is {type(normalize).__name__}, load_actor's is Normalize")
        self._write(slot, _linear_layers(layers, name), normalize.mean, normalize.std, it, name)

    def load_mlp_model(self, slot: int, model: MLPModel, it: int, name: str) -> None:
        """Snapshot a live rsl_rl actor: `model.mlp` Linear 0/2/4/6 and its normalizer, `_std + eps`
        as the ONNX exporter folds it (`deepcopy`-free: values are copied into the slot's rows).
        The deterministic output of rsl_rl's Gaussian is the MLP output, so the slot acts as
        `model(obs)` with `stochastic_output=False`. Its input may be the pool's width (a 69-input
        aware learner in a perception pool) or narrower (widened, see `_write`)."""
        linears = _linear_layers(list(model.mlp), name)
        width = linears[0].in_features
        normalizer = model.obs_normalizer
        if isinstance(normalizer, torch.nn.Identity):  # an actor trained with obs_normalization=False
            mean = torch.zeros(width, device=self.device)
            std = torch.ones(width, device=self.device)
        elif hasattr(normalizer, "_mean") and hasattr(normalizer, "_std") and hasattr(normalizer, "eps"):
            mean, std = normalizer._mean[0], normalizer._std[0] + normalizer.eps
        else:
            raise ValueError(f"{name}: obs normalizer {type(normalizer).__name__} is not rsl_rl's EmpiricalNormalization")
        self._write(slot, linears, mean, std, it, name)

    def push(self, model: MLPModel, it: int) -> int:
        """Snapshot `model` at iteration `it` into the ring: the ring's most recent write when it holds
        `it` (a re-save: rsl_rl's final save at a save_interval iteration, a resume re-running its start
        iteration), else the first empty ring slot, else the walker seed (slot_iter < 0), else the
        snapshot written longest ago (write order, not iteration number: see `age`). Returns the slot."""
        it = int(it)
        iters = self.slot_iter[self._ring].tolist()
        filled = self.slot_filled[self._ring].tolist()
        newest = max(self.age[s] for s in self.ring)
        again = [s for s, i, f in zip(self.ring, iters, filled) if f and i == it and self.age[s] == newest]
        if again:
            slot = again[0]
        elif not all(filled):
            slot = self.ring[filled.index(False)]
        else:
            iter_of = dict(zip(self.ring, iters))
            slot = min(self.ring, key=lambda s: (iter_of[s] >= 0, self.age[s]))
        self.load_mlp_model(slot, model, it, f"snap_it{it}")
        return slot

    # --- Per-step use (inside the rollout) ---------------------------------------------------------

    def sample(self, k: int) -> torch.Tensor:
        """(k,) int64 slots: SLOT_PROBS over (slot 0, slot 1, one of the filled ring slots uniformly).

        A category with nothing filled gets no mass and the rest renormalise. All on device, no sync:
        the category by inverse CDF, the ring slot by argmax of uniform scores over the filled ones."""
        filled = self.slot_filled
        ring = filled[self._ring]
        available = torch.stack((filled[SLOT_ANCHOR_WALKER], filled[SLOT_ANCHOR_MINE], ring.any())).float()
        cdf = (self._probs * available).cumsum(0)
        u = torch.rand(k, device=self.device) * cdf[-1]
        kind = torch.searchsorted(cdf, u, right=True).clamp_(max=2)
        score = torch.rand(k, self._ring.numel(), device=self.device).masked_fill_(~ring, -1.0)
        snapshot = self._ring[score.argmax(dim=1)]
        return torch.where(kind == 2, snapshot, self._anchors[kind.clamp(max=1)])

    @torch.no_grad()
    def act(self, obs: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """(n, obs_dim) observations, (n,) slots -> (n, 14) deterministic actions, row e from slot[e]'s actor."""
        x = (obs.unsqueeze(0) - self.mean.unsqueeze(1)) / self.std.unsqueeze(1)  # (P, n, obs_dim)
        last = len(self.W) - 1
        for l, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b.unsqueeze(1), x, w.transpose(1, 2))  # (P, n, out) = x @ W^T + b per slot
            if l < last:
                x = F.elu(x, inplace=True)
        rows = slot.view(1, -1, 1).expand(1, -1, x.shape[-1])
        return x.gather(0, rows).squeeze(0)

    # --- Persistence and reporting -----------------------------------------------------------------

    def state_dict(self) -> dict:
        """Every slot (anchors too) as CPU copies, plus names and iterations: pool_it{N}.pt.
        `dims` records the layer sizes, its first entry the input width (61, or 69 with percept)."""

        def cpu(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", copy=True)

        return {
            "version": POOL_FORMAT_VERSION,
            "dims": list(self.dims),
            "W": [cpu(w) for w in self.W],
            "b": [cpu(b) for b in self.b],
            "mean": cpu(self.mean),
            "std": cpu(self.std),
            "slot_iter": cpu(self.slot_iter),
            "slot_filled": cpu(self.slot_filled),
            "names": list(self.names),
            "age": list(self.age),
            "clock": self._clock,
        }

    def load_state_dict(self, d: dict) -> None:
        """Restore a `state_dict()` in place (the env._sumo tensors keep their identity).

        A file narrower than the pool (a 61-wide base-task pool into a 69-wide perception pool) is
        widened slot by slot as `_write` widens a network; a wider file, other hidden sizes or another
        slot count is refused."""
        if not can_widen(d["dims"], self.dims) or len(d["names"]) != self.num_slots:
            raise ValueError(
                f"pool file dims {tuple(d['dims'])} x {len(d['names'])} slots, this pool's {self.dims} x {self.num_slots}"
                " (only a narrower input is padded)"
            )
        d = widen_pool_state(d, self.dims)  # the same dict when the widths already match
        with _writing():
            for dst, src in zip(self.W + self.b, list(d["W"]) + list(d["b"])):
                dst.copy_(src)
            self.mean.copy_(d["mean"])
            self.std.copy_(d["std"])
            self.slot_iter.copy_(d["slot_iter"])
            self.slot_filled.copy_(d["slot_filled"])
        self.names[:] = list(d["names"])
        # Files written before `age` existed: their iterations stand in for the write order.
        self.age = [int(a) for a in d.get("age", d["slot_iter"].tolist())]
        self._clock = int(d.get("clock", max(self.age) + 1))

    def table(self) -> list[dict]:
        """One row per slot for selfplay_table.json (host sync: save time only)."""
        iters, filled = self.slot_iter.tolist(), self.slot_filled.tolist()
        return [
            {"slot": s, "name": self.names[s], "iter": int(iters[s]), "filled": bool(filled[s])}
            for s in range(self.num_slots)
        ]

    def describe(self) -> str:
        """One line: the filled slots, `slot:name`."""
        return ", ".join(f"{row['slot']}:{row['name']}" for row in self.table() if row["filled"])


@dataclass(kw_only=True)
class SumoOpponentActionCfg(OpponentActionCfg):
    """The opponent's servos, driven by the pool on the pilot's `twist_opp`.

    `command` only seeds the per-env buffer (its slots 3:13, head and body, stay as given: zeros);
    `anchor_mine_onnx` is slot 1 ("" or a refused file -> the walker); `pool_dir` loads the newest
    pool_it*.pt at build time, for a viewer with no runner (SumoRunner.load restores it otherwise),
    and for the aware task, whose pool starts from a base run's (a 61-wide file, widened);
    `percept` switches the perception mode on (module docstring): the opponent also observes
    `opponent_percept(env, "opponent")` and the pool is OBS_DIM + PERCEPT_DIM wide."""

    command: tuple[float, ...] = (0.0,) * COMMAND_DIM
    twist_command_name: str = "twist_opp"
    anchor_mine_onnx: str = str(WALK_4096_ONNX)
    pool_dir: str | None = None
    percept: bool = False

    def build(self, env) -> "SumoOpponentAction":
        return SumoOpponentAction(self, env)


class SumoOpponentAction(OpponentAction):
    """The tug's opponent term with a pilot and a pool. `action_dim` stays 0 (the learner's action and
    its exporter are untouched), `observe()` is the parent's (plus the opponent's percept in
    perception mode), `last_action` and `prev_joint_vel` keep their meaning per env across slot
    changes (both zeroed at reset, as a new bout's are)."""

    cfg: SumoOpponentActionCfg
    pool: SlotPool
    slot: torch.Tensor  # (n,) int64, env._sumo.slot: the slot each env fights this bout
    stand: torch.Tensor  # (n,) bool, env._sumo.stand: this bout's opponent stands (zero twist)

    def __init__(self, cfg: SumoOpponentActionCfg, env):
        super().__init__(cfg, env)  # loads reference.onnx into self.policy: rebound to the pool below
        if len(cfg.command) != COMMAND_DIM:
            raise ValueError(f"command has {len(cfg.command)} numbers, the actor's command is {COMMAND_DIM}")
        self._state = sumo_state(env)
        self.slot, self.stand = self._state.slot, self._state.stand  # the same tensors, never rebound
        # The parent's command is one read-only expand() view; this one is written per env each step.
        self._command = torch.tensor(cfg.command, dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        obs_dim = OBS_DIM + PERCEPT_DIM if cfg.percept else OBS_DIM
        self.pool = SlotPool(POOL_SIZE, self.device, self._state.slot_iter, self._state.slot_filled, obs_dim=obs_dim)
        self._seed_pool()
        if cfg.pool_dir:
            found = find_pool_file(cfg.pool_dir)
            if found is None:
                print(f"[sumo] no {POOL_FILE_FMT.format(it='*')} at {cfg.pool_dir}: keeping the seeded pool", flush=True)
            else:
                self.load_pool(found)
        self.policy = self._pool_policy
        with _writing():  # the env's first reset draws again; this only makes the tensors valid now
            self.slot.copy_(self.pool.sample(self.num_envs))
            self.stand.fill_(False)
        print(f"[sumo] opponent pool: {self.pool.describe()}", flush=True)

    def _seed_pool(self) -> None:
        """Slot 0 = walker.onnx, slot 1 = anchor_mine (walker if refused), ring slot 2 = a walker copy."""
        walker = load_actor(WALKER)
        self.pool.load_sequential(SLOT_ANCHOR_WALKER, walker, SLOT_ITER_SEED, "anchor_walker")
        mine_loaded = False
        if self.cfg.anchor_mine_onnx:
            path = Path(self.cfg.anchor_mine_onnx).expanduser()
            try:
                mine = load_actor(path)
                self.pool.load_sequential(SLOT_ANCHOR_MINE, mine, SLOT_ITER_SEED, f"anchor_mine:{path.parent.name}")
                mine_loaded = True
            except Exception as e:  # noqa: BLE001 - an optional anchor never stops a run; logged below
                print(
                    f"[sumo] anchor_mine {path} not usable ({type(e).__name__}: {e}); slot {SLOT_ANCHOR_MINE} = walker",
                    flush=True,
                )
        if not mine_loaded:
            self.pool.load_sequential(SLOT_ANCHOR_MINE, walker, SLOT_ITER_SEED, "anchor_mine=walker")
        self.pool.load_sequential(RING_SLOTS[0], walker, SLOT_ITER_SEED, "seed_walker")

    def _pool_policy(self, obs: torch.Tensor) -> torch.Tensor:
        """The parent's `policy` contract, (n, obs_dim) -> (n, 14), on each env's current slot."""
        return self.pool.act(obs, self.slot)

    def observe(self) -> torch.Tensor:
        """(n, 61): the parent's observation (Arena `runner._observe`). In perception mode
        (n, 61 + PERCEPT_DIM): followed by what the opponent's own camera and odometry give it,
        read at the start of the step from the reading the learner's observation saw at the end
        of the last one (perception.py advances once per control step)."""
        obs = super().observe()
        if self.cfg.percept:
            obs = torch.cat((obs, opponent_percept(self._env, "opponent")), dim=-1)
        return obs

    @property
    def slot_names(self) -> list[str]:
        """Name of each pool slot (index with `slot` for an env's opponent)."""
        return self.pool.names

    def process_actions(self, actions: torch.Tensor) -> None:
        """`actions` is the learner's empty slice. The pilot's twist (computed after the last step's
        forward, from the state the learner's observation saw) goes into the command, the duck observes,
        its slot's actor acts, it keeps this step's joint velocity for its next observation, and the
        joint-position parent sets its targets. Not `super()`: that would run the parent's step."""
        self._command[:, :3] = self._env.command_manager.get_command(self.cfg.twist_command_name)
        obs = self.observe()
        action = self.pool.act(obs, self.slot)
        self.prev_joint_vel[:] = self._entity.data.joint_vel[:, self.target_ids]
        JointPositionAction.process_actions(self, action)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """A new bout: the parent clears joint velocity and last action; a slot and a stand flag are drawn.

        Runs in `_reset_idx` before the termination reset, after the referee counted the finished bout
        against the old slot in its step call."""
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        k = self._count(ids)
        it = getattr(self._env, "common_step_counter", 0) // NUM_STEPS_PER_ENV
        p_stand = STAND_PROB_EARLY if it < STAND_SWITCH_ITER else STAND_PROB_LATE
        self.slot[ids] = self.pool.sample(k)
        self.stand[ids] = torch.rand(k, device=self.device) < p_stand

    def _count(self, ids) -> int:
        if isinstance(ids, slice):
            return len(range(self.num_envs)[ids])
        if isinstance(ids, torch.Tensor):
            return int(ids.sum()) if ids.dtype == torch.bool else ids.numel()
        return len(ids)

    # --- Called by SumoRunner, outside the rollout -------------------------------------------------

    def push_snapshot(self, model: MLPModel, it: int) -> int:
        """The learner at iteration `it` into the ring; envs fighting the overwritten slot are tainted
        (their opponent changed mid-bout: the referee leaves the bout out of SelfPlay stats)."""
        slot = self.pool.push(model, it)
        with _writing():
            self._state.tainted.logical_or_(self.slot == slot)
        return slot

    def save_pool(self, path: Path) -> None:
        """Write the pool to `path` (atomically: a viewer may poll the directory)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(self.pool.state_dict(), tmp)
        os.replace(tmp, path)

    def load_pool(self, path: Path) -> None:
        """Restore every slot from `path`; envs on a slot the file leaves empty draw again, and every
        env is tainted (its opponent's weights may have changed mid-bout)."""
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.pool.load_state_dict(state)
        with _writing():
            valid = self.pool.slot_filled[self.slot]
            self.slot.copy_(torch.where(valid, self.slot, self.pool.sample(self.num_envs)))
            self._state.tainted.fill_(True)
        file_width = int(state["dims"][0])
        widened = f" ({file_width}-input file widened to {self.pool.dims[0]})" if file_width != self.pool.dims[0] else ""
        print(f"[sumo] opponent pool <- {path}{widened}: {self.pool.describe()}", flush=True)
