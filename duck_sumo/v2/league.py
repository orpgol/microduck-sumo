"""The v2 league: 32 opponent slots, group sampling with PFSP, the recent ring, two history banks, the hall of fame
(plan 5.8; spec section 4).

Slot layout (constants, P = LEAGUE_SLOTS = 32):

  0        VelStand v8 (ONNX): the body of every scripted style and of the statue, the takeover policy
  1, 2     hall of fame: R4 it HOF_R4_IT, aware1 it HOF_AWARE_IT (fixed; also bench entries)
  3        bench only: R4 it BENCH_PUSHER_IT (never group-sampled)
  4, 5     hall of fame: this run's best by the bench, double-buffered (empty until the first promotion)
  6-11     recent: a ring of 6, the newest RECENT_SAMPLEABLE (5) sampleable, 1 retiring
  12-31    history: two banks of 10 (HISTORY_BANKS), one active, the other draining or being written

Sampling (per bout, on device, no host sync; `sample_league`): a group from GROUP_PROBS over (scripted, history,
recent, hof) with groups that have no sampleable slot masked out and the rest renormalised (the inverse-CDF pattern
of SlotPool.sample, duck_sumo/opponent.py:298-311); then a candidate inside the group by PFSP weight. The learned
groups' candidates are their sampleable slots (pfsp rows 0..31); the scripted group's are the 8 styles, weighted
STYLE_PROBS x pfsp (rows 32..39), all played by slot 0. Row PFSP_SINK_ROW (40) is never a candidate. The candidate
column IS the pfsp row of a sampled bout (slot s -> row s, scripted style j -> row 32 + j).

PFSP (`pfsp_weights`): smooth prior, no hard minimum-N switch: w_hat = (W + D/2 + a/2) / (N + a) with a =
PFSP_PRIOR_A, weight = max((1 - w_hat)^PFSP_POWER, PFSP_FLOOR). W/D/L are the learner's decayed results against the
row (SumoStatsV2 adds them, 25-it half-life). An unseen row has w_hat 0.5; a beaten row slides smoothly to the
floor, where the old "w_hat = 0.5 when N < 20" switch made it flip between the floor and 0.35 (critique C2-15).

Writes (build time and the runner's saves only, never in the rollout). The drain guarantee: no slot is written
unless it has been non-sampleable for at least one save interval (50 its x 24 steps = 1200 steps > the longest
bout, the constants invariant), so no bout ever sees its opponent's weights change:
- recent ring: each push writes the slot retired at the previous push, makes it sampleable and retires the oldest
  sampleable one; empty slots are written first; a re-save of the newest iteration overwrites it in place (rsl_rl's
  final save at a save-interval iteration, a resume re-running its start iteration; duck_sumo/opponent.py:37-39);
- history: the inactive bank is written, then `sampleable` flips for both banks;
- run-best: the same flip for slots 4 and 5.
Every write bumps `slot_gen[slot]`, zeroes the slot's pfsp row (a new opponent starts with the prior) and sets
`slot_servo[slot]` (the head-yaw servo command is for VelStand and this run's v2 snapshots only, plan 5.6) and
`slot_v1[slot]` (`v1_source`: a checkpoint whose actor has v1's narrower input, 61 for R3/R4 and 69 for aware1, and
is not tagged "self": the history's R3/R4/aware1 members, HOF R4/aware1, the bench r4_pusher; never a 71-input v2
actor, whatever its tag; user 2026-11-02, F2). The referee indexes
slot_v1 by the bout's slot each step for the v1 crouch gate (referee.crouch_gate), so the flag changes exactly when
the slot's weights do; the manifest and selfplay_table.json record it per slot. Envs
still on a written slot (`stragglers`, a host sync at save time) are tainted, as duck_sumo/opponent.py:512-518;
that only happens with a shortened save interval (s3), and is printed.

Act (`chunked_act`): SlotPool.act's math (duck_sumo/opponent.py:313-323) for chunks of ACT_CHUNK_SLOTS slots, each
env keeping its own slot's row: about 35 MB peak at 2048 envs instead of about 200 MB. Chunks with no filled slot
are skipped (a host-side list, no sync): their rows are never anyone's slot.

The pure part (above the mjlab marker) runs on the laptop's Python 3.9 + torch 2.5 (plan ground rule 6):
tests/v2/test_league.py executes only that text. `LeaguePool` below the marker subclasses v1's SlotPool (its
stacked weights, `_write` shape checks and widening of 61/69-input actors to 71, duck_sumo/opponent.py:149-323).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from duck_sumo.v2 import experiment as _experiment
from duck_sumo.v2.constants import (
    ACT_CHUNK_SLOTS,
    GROUP_HISTORY,
    GROUP_HOF,
    GROUP_RECENT,
    GROUP_SCRIPTED,
    LEAGUE_SLOTS,
    NUM_SAMPLED_GROUPS,
    NUM_SCRIPTED,
    PFSP_FLOOR,
    PFSP_POWER,
    PFSP_PRIOR_A,
    RECENT_SAMPLEABLE,
    SLOT_VELSTAND,
    SLOTS_RECENT,
    STYLE_LEARNED,
    V2_OBS_DIM,
)

Tensor = torch.Tensor

# The four sampled groups are the codes 0..3, so a sampled group index IS its group code (constants: rule 10).
assert (GROUP_SCRIPTED, GROUP_HISTORY, GROUP_RECENT, GROUP_HOF) == tuple(range(NUM_SAMPLED_GROUPS))
LEARNED_GROUPS = (GROUP_HISTORY, GROUP_RECENT, GROUP_HOF)


def v1_source(source: Optional[Dict[str, object]], in_dim: int, self_tag: str = "self") -> bool:
    """Whether a slot's network is a v1 fighter, decided from the network itself: a checkpoint ("ckpt"), not tagged
    as this run's own (`self_tag`, archive.SELF_TAG), whose actor input `in_dim` is narrower than V2_OBS_DIM, i.e. an
    actor trained on v1's observation (61 inputs: R3 / R4; 69: aware1; the pool widens both to 71). Every v2 actor
    (this run's snapshots, another v2 run given as an archive root or as an eval_v2 path entry) has V2_OBS_DIM
    inputs and VelStand is an ONNX, so none of them is v1 whatever its tag (reviewer: "any tag but self" flagged an
    eval_v2 `/x/model_N.pt` entry and a v2 run under SUMO_V2_ARCHIVE). Its bouts use the referee's crouch gate
    (module docstring)."""
    if not source:
        return False
    return (source.get("kind") == "ckpt" and source.get("tag") not in (None, self_tag)
            and 0 < int(in_dim) < V2_OBS_DIM)


def pfsp_weights(wdl: Tensor, power: float = PFSP_POWER, floor: float = PFSP_FLOOR,
                 a: float = PFSP_PRIOR_A) -> Tensor:
    """(R,) PFSP weights of the rows of `wdl` (R, 3) = the learner's decayed (W, D, L) against each row.

    w_hat = (W + D/2 + a/2) / (N + a) (0.5 for an unseen row), weight = max((1 - w_hat)^power, floor): rows the
    learner loses to are drawn more, rows it beats sink smoothly to the floor (module docstring). The caller
    decides which rows are candidates; the sink row never is."""
    w, d, l = wdl.float().unbind(-1)
    n = w + d + l
    w_hat = (w + 0.5 * d + 0.5 * a) / (n + a)
    return (1.0 - w_hat).clamp(min=0.0).pow(power).clamp(min=floor)


def sample_categorical_rows(weights: Tensor, rows: Tensor, u: Optional[Tensor] = None,
                            generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) long: for each k a column of `weights[rows[k]]` (R, C) drawn with probability proportional to its
    weight, by inverse CDF (cdf = cumsum; searchsorted(cdf[rows], u * total, right=True)).

    The draw value is kept strictly below the row total (nextafter), so the pick is always a column whose weight
    is > 0 (the CDF steps up there), never a zero-weight column at the end; a row whose weights are all 0 gives
    the last column (index safety only: callers never draw from such a row). `u` (k,) in [0, 1) for tests,
    else torch.rand. No host sync."""
    cdf = weights.float().cumsum(-1)
    c = cdf[rows.long()]                                                   # (k, C)
    total = c[:, -1:]
    if u is None:
        u = torch.rand(rows.shape[0], 1, device=weights.device, generator=generator)
    else:
        u = u.reshape(-1, 1).to(c)
    v = torch.minimum(u * total, torch.nextafter(total, torch.zeros_like(total)))
    idx = torch.searchsorted(c, v, right=True).squeeze(-1)
    return idx.clamp_(min=0, max=weights.shape[-1] - 1)


_X_PFSP_POWER = _experiment.pfsp_power()   # PFSP_POWER unless SUMO_V2_X_PFSP_POWER is set (stalling fix tests)


def candidate_weights(slot_group: Tensor, sampleable: Tensor, pfsp_wdl: Tensor, style_probs: Tensor,
                      num_slots: int = LEAGUE_SLOTS) -> Tensor:
    """(NUM_SAMPLED_GROUPS, num_slots + NUM_SCRIPTED): row g = group g's candidates over the pfsp rows.

    Learned groups (history, recent, hof): column s < num_slots = sampleable[s] & (slot_group[s] == g) x pfsp(s).
    Scripted group: column num_slots + j = STYLE_PROBS[j] x pfsp(num_slots + j). The sink row is not a column."""
    pf = pfsp_weights(pfsp_wdl[: num_slots + NUM_SCRIPTED], power=_X_PFSP_POWER)
    codes = torch.arange(NUM_SAMPLED_GROUPS, device=slot_group.device).unsqueeze(1)          # (G, 1)
    member = (slot_group.long().unsqueeze(0) == codes) & sampleable.bool().unsqueeze(0) & (codes != GROUP_SCRIPTED)
    learned = member.float() * pf[:num_slots].unsqueeze(0)                                    # (G, P)
    scripted = (codes == GROUP_SCRIPTED).float() * (style_probs.float() * pf[num_slots:]).unsqueeze(0)  # (G, 8)
    return torch.cat((learned, scripted), dim=-1)


def sample_league(k: int, slot_group: Tensor, sampleable: Tensor, pfsp_wdl: Tensor, group_probs: Tensor,
                  style_probs: Tensor, num_slots: int = LEAGUE_SLOTS,
                  generator: Optional[torch.Generator] = None) -> Tuple[Tensor, Tensor, Tensor]:
    """(slot, group, style), each (k,) long, for k new bouts (module docstring). A scripted draw has slot
    SLOT_VELSTAND and its style; a learned draw has its slot and STYLE_LEARNED. The scripted group always has
    candidates (STYLE_PROBS > 0, pfsp >= floor), so the group draw never runs dry. All on device, no host sync."""
    w = candidate_weights(slot_group, sampleable, pfsp_wdl, style_probs, num_slots)
    avail = (w.sum(-1) > 0).float()
    gp = (group_probs.float() * avail).unsqueeze(0)                                           # (1, G)
    zero_rows = torch.zeros(k, dtype=torch.long, device=w.device)
    group = sample_categorical_rows(gp, zero_rows, generator=generator)
    col = sample_categorical_rows(w, group, generator=generator)
    learned = col < num_slots
    slot = torch.where(learned, col, torch.full_like(col, SLOT_VELSTAND))
    style = torch.where(learned, torch.full_like(col, STYLE_LEARNED), col - num_slots)
    return slot, group, style


@torch.no_grad()
def chunked_act(W: Sequence[Tensor], b: Sequence[Tensor], mean: Tensor, std: Tensor, obs: Tensor, slot: Tensor,
                chunk: int = ACT_CHUNK_SLOTS, live: Optional[Sequence[bool]] = None) -> Tensor:
    """(n, act_dim): row e = slot[e]'s network applied to obs[e], computed chunk by chunk.

    `W[l]` (P, out, in), `b[l]` (P, out), `mean`/`std` (P, in) as SlotPool stores them (eps inside std). Each
    chunk of `chunk` slots runs SlotPool.act's batched forward (duck_sumo/opponent.py:313-323: normalise,
    baddbmm, ELU between layers); env e keeps row slot[e] - c0 when slot[e] falls inside the chunk
    (`idx.clamp` keeps every gather index in range, rule 10). `live[c]` False skips chunk c (no filled slot).
    No host sync."""
    num_slots = mean.shape[0]
    act_dim = b[-1].shape[-1]
    out = obs.new_zeros(obs.shape[0], act_dim)
    last = len(W) - 1
    slot = slot.long()
    for ci, c0 in enumerate(range(0, num_slots, chunk)):
        if live is not None and not live[ci]:
            continue
        c1 = min(c0 + chunk, num_slots)
        x = (obs.unsqueeze(0) - mean[c0:c1].unsqueeze(1)) / std[c0:c1].unsqueeze(1)       # (c, n, in)
        for layer, (w, bias) in enumerate(zip(W, b)):
            x = torch.baddbmm(bias[c0:c1].unsqueeze(1), x, w[c0:c1].transpose(1, 2))
            if layer < last:
                x = F.elu(x, inplace=True)
        idx = slot - c0
        inside = (idx >= 0) & (idx < c1 - c0)
        rows = idx.clamp(0, c1 - c0 - 1).view(1, -1, 1).expand(1, -1, act_dim)
        out = torch.where(inside.unsqueeze(-1), x.gather(0, rows).squeeze(0), out)
    return out


class RecentRing:
    """Bookkeeping of the recent group's ring (host-side, pure): which slot the next push writes and which it
    retires (module docstring). `order` lists the filled ring slots oldest first; `retired` is the one slot made
    non-sampleable at the previous push (it is written by the next one); `iters[s]` is slot s's iteration."""

    def __init__(self, slots: Sequence[int] = SLOTS_RECENT, sampleable: int = RECENT_SAMPLEABLE):
        if not 0 < sampleable < len(slots):
            raise ValueError(f"{len(slots)} ring slots need 1..{len(slots) - 1} sampleable, got {sampleable}")
        self.slots = tuple(int(s) for s in slots)
        self.max_sampleable = int(sampleable)
        self.order: List[int] = []
        self.retired: Optional[int] = None
        self.iters: Dict[int, int] = {}

    def sampleable_slots(self) -> List[int]:
        return [s for s in self.order if s != self.retired]

    def plan(self, it: int) -> Tuple[int, Optional[int], bool]:
        """(slot to write, slot to retire or None, re-save of the newest) for a push of iteration `it`, without
        changing anything."""
        it = int(it)
        if self.order and self.order[-1] != self.retired and self.iters.get(self.order[-1]) == it:
            return self.order[-1], None, True              # re-save: overwrite the newest in place
        live = self.sampleable_slots()
        empty = [s for s in self.slots if s not in self.order]
        if empty:
            slot = empty[0]
        elif self.retired is not None:
            slot = self.retired
        else:                                              # cannot happen with a consistent ring; oldest
            slot = self.order[0]
        after = [s for s in live if s != slot] + [slot]
        retire = after[0] if len(after) > self.max_sampleable else None
        return slot, retire, False

    def commit(self, plan: Tuple[int, Optional[int], bool], it: int) -> None:
        """Apply a plan whose write succeeded."""
        slot, retire, resave = plan
        self.iters[slot] = int(it)
        if resave:
            return
        if slot in self.order:
            self.order.remove(slot)
        self.order.append(slot)
        if slot == self.retired:
            self.retired = None
        if retire is not None:
            self.retired = retire

    def restore(self, order: Sequence[int], retired: Optional[int], iters: Dict[int, int]) -> None:
        self.order = [int(s) for s in order if int(s) in self.slots]
        self.retired = None if retired is None or int(retired) not in self.order else int(retired)
        self.iters = {int(s): int(i) for s, i in iters.items() if int(s) in self.order}


# >>> mjlab part <<<

import json  # noqa: E402
from collections import namedtuple  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  first: mjlab's task plugins before mjlab_microduck / challenges / v1 (WP0)

from duck_sumo.opponent import SLOT_ITER_EMPTY, SLOT_ITER_SEED, SlotPool, _writing  # noqa: E402
from duck_sumo.v2.archive import SELF_TAG, ArchiveEntry  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    GROUP_NAMES,
    GROUP_PROBS,
    HISTORY_BANKS,
    NORMALIZER_EPS,
    SLOTS_RUN_BEST,
    STYLE_PROBS,
)
from duck_sumo.v2.state import SumoStateV2, default_slot_groups  # noqa: E402

VELSTAND_TAG = "velstand"
SERVO_TAGS = (VELSTAND_TAG, SELF_TAG)        # slots that get the head-yaw servo command (plan 5.6)
MANIFEST_VERSION = 1
_Layer = namedtuple("_Layer", ("weight", "bias"))   # what SlotPool._write reads from a Linear


def linears_from_state(state: Dict[str, Tensor]) -> Tuple[List[_Layer], Tensor, Tensor]:
    """The layers and the (mean, std with eps) of an rsl_rl MLPModel actor_state_dict: mlp.{0,2,4,6}.weight/bias;
    mean = obs_normalizer._mean[0]; std = obs_normalizer._std[0] + NORMALIZER_EPS (EmpiricalNormalization.forward
    divides by _std + eps, rsl_rl normalization.py:48; the pool keeps eps in std, duck_sumo/opponent.py:27-29, 271).
    An actor without a normalizer gets mean 0 / std 1."""
    idx = sorted(int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight"))
    if not idx:
        raise ValueError(f"no mlp.N.weight in the actor state ({sorted(state)[:6]}...)")
    layers = [_Layer(state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]) for i in idx]
    width = int(layers[0].weight.shape[1])
    if "obs_normalizer._mean" in state and "obs_normalizer._std" in state:
        mean = state["obs_normalizer._mean"].reshape(-1)
        std = state["obs_normalizer._std"].reshape(-1) + NORMALIZER_EPS
    else:
        mean, std = torch.zeros(width), torch.ones(width)
    return layers, mean, std


class LeaguePool(SlotPool):
    """SlotPool with the v2 league on top (module docstring). The per-slot tables live in env._sumo (SumoStateV2:
    slot_iter, slot_filled, slot_group, sampleable, slot_servo, slot_v1, slot_gen, pfsp_wdl), written in place only
    here
    (pfsp_wdl rows: zeroed at a write; SumoStatsV2 adds results). Host mirrors of those tables (`_filled`,
    `_sampleable`, `_group`, `_gen`, `_v1`) keep the save-time code free of device syncs; the pool is their only
    writer.

    Host state: `source[s]` = {kind: onnx|ckpt, path, tag, it} of slot s (None when empty), `gen_names[(s, gen)]`
    = the name of slot s's gen-th weights (for labels written before a later rewrite), the recent ring, the active
    history bank (initially 1, empty, so the first rotation writes and activates bank 0) and the run-best record."""

    def __init__(self, device, st: SumoStateV2, obs_dim: int = V2_OBS_DIM):
        SlotPool.__init__(self, LEAGUE_SLOTS, device, st.slot_iter, st.slot_filled, obs_dim)
        self.st = st
        self.slot_group, self.sampleable, self.slot_servo = st.slot_group, st.sampleable, st.slot_servo
        self.slot_v1 = st.slot_v1
        self.slot_gen, self.pfsp_wdl = st.slot_gen, st.pfsp_wdl
        groups = default_slot_groups(LEAGUE_SLOTS)
        with _writing():
            self.slot_group.copy_(torch.tensor(groups, dtype=self.slot_group.dtype))
            self.sampleable.fill_(False)
            self.slot_servo.fill_(False)
            self.slot_v1.fill_(False)
        self._group = list(groups)
        self._filled = [False] * LEAGUE_SLOTS
        self._sampleable = [False] * LEAGUE_SLOTS
        self._v1 = [False] * LEAGUE_SLOTS                            # host mirror of slot_v1 (manifest, table)
        self._gen = [int(g) for g in st.slot_gen.tolist()]          # build time: one sync
        self.source: List[Optional[dict]] = [None] * LEAGUE_SLOTS
        self.gen_names: Dict[Tuple[int, int], str] = {}
        self.recent = RecentRing()
        self.active_bank = 1
        self.run_best: Dict[str, object] = {"slot": None, "it": None, "score": None}
        self._stage: Optional[Tuple[dict, int]] = None
        self._group_probs = torch.tensor(_experiment.group_probs(), dtype=torch.float32, device=self.device)
        self._style_probs = torch.tensor(STYLE_PROBS, dtype=torch.float32, device=self.device)
        self._live = self._live_chunks()

    # --- slot writes (build time and runner saves only) ------------------------------------------------------

    @contextmanager
    def _staged(self, source: dict, group: int):
        """The source and group the next `_write` records (the SlotPool loaders call `_write` with 6 arguments)."""
        self._stage = (dict(source), int(group))
        try:
            yield
        finally:
            self._stage = None

    def _write(self, slot, linears, mean, std, it, name) -> None:
        """SlotPool._write (shape checks first: a refused network leaves the slot as it was; widening 61/69 -> 71,
        duck_sumo/opponent.py:209-249), then: slot_gen + 1, its pfsp row zeroed, slot_servo from the source, slot_v1
        from the source and the network's input width (`v1_source`), its group, not sampleable (the caller flips it
        on). Only through the loaders below (`_staged`)."""
        if self._stage is None:
            raise RuntimeError("LeaguePool slots are written through load_onnx / load_actor_state / push_recent / "
                               "rotate_history / set_run_best, which record the slot's source and group")
        source, group = self._stage
        if not 0 <= int(group) < len(GROUP_NAMES):
            raise ValueError(f"group {group} is not a GROUP_* code")
        SlotPool._write(self, slot, linears, mean, std, it, name)
        gen = self._gen[slot] + 1
        v1 = v1_source(source, int(linears[0].weight.shape[1]), SELF_TAG)   # the network's own input width
        with _writing():
            self.slot_gen[slot] = gen
            self.pfsp_wdl[slot] = 0.0
            self.slot_servo[slot] = source.get("tag") in SERVO_TAGS
            self.slot_v1[slot] = v1
            self.slot_group[slot] = int(group)
            self.sampleable[slot] = False
        self._v1[slot] = v1
        self._gen[slot] = gen
        self._group[slot] = int(group)
        self._filled[slot] = True
        self._sampleable[slot] = False
        self.source[slot] = source
        self.gen_names[(slot, gen)] = name
        self._live = self._live_chunks()

    def _clear(self, slot: int) -> None:
        """Mark a slot empty (never sampled, its rows unused); its old weights stay but nobody's slot is it."""
        with _writing():
            self.slot_filled[slot] = False
            self.slot_iter[slot] = SLOT_ITER_EMPTY
            self.sampleable[slot] = False
            self.slot_servo[slot] = False
            self.slot_v1[slot] = False
        self._v1[slot] = False
        self._filled[slot] = False
        self._sampleable[slot] = False
        self.source[slot] = None
        self.names[slot] = "empty"
        self._live = self._live_chunks()

    def _set_sampleable(self, slots: Sequence[int], value: bool) -> None:
        slots = [int(s) for s in slots if not value or self._filled[int(s)]]
        if not slots:
            return
        with _writing():
            for s in slots:
                self.sampleable[s] = bool(value)
        for s in slots:
            self._sampleable[s] = bool(value)

    def _live_chunks(self) -> Tuple[bool, ...]:
        c = ACT_CHUNK_SLOTS
        return tuple(any(self._filled[c0:c0 + c]) for c0 in range(0, LEAGUE_SLOTS, c))

    def load_onnx(self, slot: int, path: str, group: int, name: str, tag: str = VELSTAND_TAG,
                  it: int = SLOT_ITER_SEED) -> None:
        """VelStand's ONNX into `slot`: duck_sumo.v2.velstand.load_velstand (the tug's load_actor, tug
        opponent.py:47-72, plus the contract check: 61 -> 14, joint order, action_scale 1.0, observation names,
        default_joint_pos ~ HOME; it fails loudly naming SUMO_V2_VELSTAND), then SlotPool.load_sequential. Not
        sampleable: the caller decides. The only ONNX a v2 league holds is VelStand (slot 0)."""
        from duck_sumo.v2.velstand import load_velstand   # lazy: velstand's mjlab part (onnx) is only needed here

        path = str(Path(path).expanduser())
        seq = load_velstand("cpu", Path(path), check=True)
        with self._staged({"kind": "onnx", "path": path, "tag": tag, "it": int(it)}, group):
            self.load_sequential(slot, seq, int(it), name)

    def load_actor_state(self, slot: int, actor_state: dict, it: int, name: str, group: int, source: dict) -> None:
        """An rsl_rl actor_state_dict (archive.read_actor_state's) into `slot` (linears_from_state). `source` =
        {kind: "ckpt", path, tag, it}. Not sampleable: the caller decides."""
        layers, mean, std = linears_from_state(actor_state)
        with self._staged(source, group):
            self._write(slot, layers, mean.to(self.device), std.to(self.device), int(it), name)

    def push_recent(self, model, it: int, source: dict) -> Tuple[int, int]:
        """The learner `model` (rsl_rl MLPModel, alg.get_policy()) at iteration `it` into the recent ring (module
        docstring). Returns (slot written, stragglers tainted)."""
        plan = self.recent.plan(it)
        slot, retire, resave = plan
        with self._staged(source, GROUP_RECENT):
            self.load_mlp_model(slot, model, int(it), f"self_it{int(it)}")
        self.recent.commit(plan, it)
        self._set_sampleable([slot], True)
        if retire is not None:
            self._set_sampleable([retire], False)
        tainted = self._taint(slot)
        if resave:
            print(f"[sumo_v2] league: re-save of it {it} overwrote recent slot {slot}", flush=True)
        return slot, tainted

    def rotate_history(self, members: Sequence[Tuple[dict, ArchiveEntry]]) -> List[int]:
        """Write `members` (actor state, archive entry) into the INACTIVE history bank, clear its unused slots,
        then flip: the written slots become sampleable and the old bank stops being sampled (it drains for one
        save interval before the next rotation writes it). Nothing written: no flip (warning). Returns the slots
        written; envs still on one of them are tainted."""
        target = 1 - self.active_bank
        bank = HISTORY_BANKS[target]
        written: List[int] = []
        for slot, (state, entry) in zip(bank, members):
            source = {"kind": "ckpt", "path": str(entry.path), "tag": entry.tag, "it": int(entry.it),
                      "era": int(entry.era)}
            try:
                self.load_actor_state(slot, state, entry.it, f"{entry.tag}_it{entry.it}", GROUP_HISTORY, source)
            except ValueError as e:
                print(f"[sumo_v2] league: {entry.key} refused by the pool ({e}); slot {slot} left empty", flush=True)
                continue
            written.append(slot)
        if not written:
            print(f"[sumo_v2] league: no history member loaded; bank {self.active_bank} stays active", flush=True)
            return written
        for slot in bank:
            if slot not in written:
                self._clear(slot)
        self._set_sampleable(HISTORY_BANKS[self.active_bank], False)
        self._set_sampleable(written, True)
        self.active_bank = target
        for slot in written:
            self._taint(slot)
        return written

    def set_run_best(self, model, it: int, source: dict, score: float) -> int:
        """The learner at `it` into the run-best slot that is not active, then flip slots 4/5 (module docstring).
        Returns the slot written."""
        cur = self.run_best["slot"]
        target = SLOTS_RUN_BEST[1] if cur == SLOTS_RUN_BEST[0] else SLOTS_RUN_BEST[0]
        with self._staged(source, GROUP_HOF):
            self.load_mlp_model(target, model, int(it), f"best_it{int(it)}")
        self._set_sampleable([target], True)
        if cur is not None:
            self._set_sampleable([int(cur)], False)
        self.run_best = {"slot": target, "it": int(it), "score": float(score)}
        self._taint(target)
        return target

    def stragglers(self, slot: int, env_slot: Tensor, env_mask: Tensor) -> Tensor:
        """(n,) bool: the envs of `env_mask` whose current opponent slot is `slot` (no sync by itself)."""
        return (env_slot == int(slot)) & env_mask.bool()

    def _taint(self, slot: int) -> int:
        """Taint the envs still fighting `slot` (style LEARNED: scripted and statue bouts run slot 0, which is never
        rewritten), as duck_sumo/opponent.py:512-518. Host sync: save time only. Returns how many."""
        mask = self.stragglers(slot, self.st.slot, self.st.style == STYLE_LEARNED)
        n = int(mask.sum())
        if n:
            with _writing():
                self.st.tainted.logical_or_(mask)
            print(f"[sumo_v2] league: {n} env(s) still on slot {slot} at its write: tainted (expected only with "
                  f"a shortened save interval)", flush=True)
        return n

    def push(self, model, it: int) -> int:  # the v1 ring push: not the league's
        raise NotImplementedError("LeaguePool: use push_recent (the v1 SlotPool.push ring does not exist here)")

    # --- per bout and per step (device, no host sync) --------------------------------------------------------

    def sample(self, k: int) -> Tuple[Tensor, Tensor, Tensor]:
        """(slot, group, style), each (k,) long: `sample_league` on the live tables."""
        return sample_league(int(k), self.slot_group, self.sampleable, self.pfsp_wdl, self._group_probs,
                             self._style_probs, LEAGUE_SLOTS)

    @torch.no_grad()
    def act(self, obs: Tensor, slot: Tensor) -> Tensor:
        """(n, obs_dim), (n,) slots -> (n, 14) deterministic actions, ACT_CHUNK_SLOTS slots at a time."""
        return chunked_act(self.W, self.b, self.mean, self.std, obs, slot, ACT_CHUNK_SLOTS, self._live)

    # --- persistence and reporting (host) ----------------------------------------------------------------------

    def bank_of(self, slot: int) -> Optional[int]:
        for i, bank in enumerate(HISTORY_BANKS):
            if slot in bank:
                return i
        return None

    def manifest(self, rel_to: Optional[Path] = None) -> dict:
        """The league as plain JSON (plan 5.8 persistence): per slot {group, kind, path, tag, it, name, gen,
        sampleable, filled, bank, v1 (the crouch-gate flag, `v1_source` on the written network: recorded, and
        re-derived from the reloaded network when the slot is restored)}; recent_order, recent_retired, recent_iters, active_bank, run_best. Paths of files
        under `rel_to` (this run's directory) are written relative to it, every other path absolute (resolved), so
        no cwd-relative path ever reaches a manifest (a resume from mjlab's relative path would otherwise write
        one, which the next restore would join to ITS run dir)."""
        rows = []
        for s in range(LEAGUE_SLOTS):
            src = self.source[s] or {}
            path = src.get("path")
            if path is not None:
                full = Path(path).expanduser().resolve()
                path = str(full)
                if rel_to is not None:
                    try:
                        path = str(full.relative_to(Path(rel_to).expanduser().resolve()))
                    except ValueError:
                        pass
            rows.append({
                "slot": s, "group": self._group[s], "kind": src.get("kind"), "path": path, "tag": src.get("tag"),
                "it": src.get("it"), "era": src.get("era"), "name": self.names[s], "gen": self._gen[s],
                "sampleable": self._sampleable[s], "filled": self._filled[s], "bank": self.bank_of(s),
                "v1": bool(self._filled[s] and self._v1[s]),
            })
        return {
            "version": MANIFEST_VERSION,
            "slots": rows,
            "recent_order": list(self.recent.order),
            "recent_retired": self.recent.retired,
            "recent_iters": {str(s): i for s, i in self.recent.iters.items()},
            "active_bank": self.active_bank,
            "run_best": dict(self.run_best),
        }

    def _same_source(self, slot: int, src: dict, path: str) -> bool:
        cur = self.source[slot]
        if not self._filled[slot] or cur is None:
            return False
        return (cur.get("kind"), cur.get("tag"), cur.get("it")) == (src.get("kind"), src.get("tag"), src.get("it")) \
            and str(Path(cur.get("path", "")).expanduser().resolve()) == str(Path(path).expanduser().resolve())

    def restore(self, manifest: dict, run_dir: Path, load_state: Callable[[str], dict]) -> None:
        """Rebuild the league from `manifest()` output: every filled slot reloaded from its file (relative paths
        under `run_dir`; a slot already holding that exact file is kept, no gen bump), every other slot cleared,
        then `sampleable`, the ring, the active bank and the run-best record. A slot whose file cannot be loaded
        is cleared with a warning; slot 0 (VelStand) failing raises. Save/load time only."""
        if int(manifest.get("version", 0)) != MANIFEST_VERSION:
            raise ValueError(f"league manifest version {manifest.get('version')}, this pool reads {MANIFEST_VERSION}")
        run_dir = Path(run_dir).expanduser().resolve()   # restored slot paths are absolute (manifest() docstring)
        rows = {int(r["slot"]): r for r in manifest.get("slots", [])}
        loaded: List[int] = []
        for s in range(LEAGUE_SLOTS):
            r = rows.get(s)
            if r is None or not r.get("filled") or not r.get("path"):
                if self._filled[s]:
                    self._clear(s)
                continue
            path = Path(r["path"]).expanduser()
            if not path.is_absolute():
                path = run_dir / path
            src = {"kind": r.get("kind"), "path": str(path), "tag": r.get("tag"), "it": r.get("it")}
            if r.get("era") is not None:
                src["era"] = r["era"]
            group, name, it = int(r.get("group", self._group[s])), str(r.get("name", f"slot{s}")), int(r.get("it", -1))
            if self._same_source(s, src, str(path)):
                with _writing():
                    self.slot_group[s] = group
                self._group[s] = group
                loaded.append(s)
                continue
            try:
                if src["kind"] == "onnx":
                    self.load_onnx(s, str(path), group, name, tag=str(src["tag"]), it=it)
                else:
                    self.load_actor_state(s, load_state(str(path)), it, name, group, src)
            except Exception as e:  # noqa: BLE001 - a lost file empties its slot; VelStand must load
                if s == SLOT_VELSTAND:
                    raise
                print(f"[sumo_v2] league restore: slot {s} ({path}) not loaded ({type(e).__name__}: {e}); "
                      f"left empty", flush=True)
                self._clear(s)
                continue
            loaded.append(s)
        self._set_sampleable(range(LEAGUE_SLOTS), False)
        self._set_sampleable([s for s in loaded if rows[s].get("sampleable")], True)
        iters = {int(k): int(v) for k, v in dict(manifest.get("recent_iters", {})).items()}
        order = [s for s in manifest.get("recent_order", []) if int(s) in loaded]
        self.recent.restore(order, manifest.get("recent_retired"), iters)
        self.active_bank = int(manifest.get("active_bank", self.active_bank))
        rb = dict(manifest.get("run_best", {}) or {})
        self.run_best = {"slot": rb.get("slot") if rb.get("slot") in loaded else None, "it": rb.get("it"),
                         "score": rb.get("score")}

    def table(self) -> List[dict]:
        """One row per slot for selfplay_table.json (host only: the mirrors, plus one slot_iter sync)."""
        iters = self.slot_iter.tolist()
        return [{"slot": s, "group": GROUP_NAMES[self._group[s]], "name": self.names[s], "iter": int(iters[s]),
                 "gen": self._gen[s], "sampleable": self._sampleable[s], "filled": self._filled[s],
                 "servo": bool(self.source[s] and self.source[s].get("tag") in SERVO_TAGS),
                 "v1": bool(self._filled[s] and self._v1[s]),
                 "source": json.loads(json.dumps(self.source[s])) if self.source[s] else None}
                for s in range(LEAGUE_SLOTS)]

    def name_of(self, slot: int, gen: int) -> str:
        """The name slot `slot` had at generation `gen` (labels outlive rewrites), else its current name."""
        slot, gen = int(slot), int(gen)
        if (slot, gen) in self.gen_names:
            return self.gen_names[(slot, gen)]
        return self.names[slot] if 0 <= slot < LEAGUE_SLOTS else f"slot{slot}"

    def describe(self) -> str:
        """One line: the filled slots, `slot:name`, sampleable ones starred."""
        return ", ".join(f"{s}:{self.names[s]}{'*' if self._sampleable[s] else ''}"
                         for s in range(LEAGUE_SLOTS) if self._filled[s])
