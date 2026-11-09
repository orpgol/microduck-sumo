"""The v2 opponent action term: the league's fighters, VelStand as the scripted body and the get-up policy, the
statue, the start hold, the learner's sensing noise, and the archive results (plan 5.9; spec sections 0, 3, 4).

Each control step (`process_actions`, plan section 4 step 1.2, before physics, on the state the learner's last
observation saw; tug opponent.py:151-158 timing), in priority order:
1. Command: the twist slots are `twist_opp` (OpponentPilotCommand, computed by the last step's commands, as
   duck_sumo/opponent.py:484). Column 5 (head_yaw in twist(3) + head_pose(4)) is the pilot's head-yaw servo
   command (`head_yaw_cmd`, the 5.6 law on the opponent's own view) for slots trained with it (`st.slot_servo` of
   the body that runs: VelStand and this run's v2 snapshots), 0 for R3/R4/aware1 (they trained with head-yaw
   commands of +-0.07 at most, tug env.py:1030).
2. VelStand takeover of a fallen opponent (spec section 0): it starts when the referee's `fallen_opp` latch rises
   (it latched last step) or when `down_held_opp` reaches FALLEN_HOLD_STEPS while not in takeover (a re-fall before
   the 25-step latch cleared), and it ends once `up_held_opp >= TAKEOVER_RELEASE_UP_STEPS` (0.1 s of raw "up": a
   standing opponent does not idle for the 0.5 s the stats latch needs). A release never re-arms while the latch
   is still set (no rising edge, and down_held is 0 while raw up). The statue is exempt (it stands under VelStand
   all bout anyway). Counters: takeovers, takeover_steps, takeover_end_step. For a v1 fighter (R3/R4/aware1, the
   league's slot_v1) `fallen_opp` and `down_held_opp` follow the referee's crouch gate (tipped past 40 deg, or the
   trunk below V1_FALLEN_HEIGHT_M), so its fighting crouch never starts a takeover; `up_held_opp` is VelStand's raw
   up for every bout (the hand-back: VelStand stands at 0.118 m).
3. Standing still at a zero command (user 2026-11-02, F1/F1b): under takeover, before the bout's `release_opp` (the
   start line and any lead or delay) and for the statue all bout, the whole command is zeroed (zero twist, no
   head-yaw servo, nominal head and body) and VelStand drives: it balances in place and never walks. A joint hold at
   HOME tipped every held opponent and every statue over in about 1.1 s.
4. Which network runs: SLOT_VELSTAND when standing still (3) and for scripted styles; else the bout's slot.
5. Its action on the 71-number observation (below) is applied as is (offset HOME + action, the joint-position
   parent: mjlab actions.py:154-163, 218-219).
6. `prev_joint_vel` keeps this step's joint velocity for the next observation (tug opponent.py:157), and the
   joint-position parent sets the targets. At a handover both policies share one `last_action` (accepted, measured
   by falls/refall_1s_opp, plan risk 17), including the release of a held learned opponent from VelStand to its own
   network.

Observation (`observe`, (n, 71)): the tug's 61 numbers (tug opponent.py:134-149) with the learner's IMU/encoder
observation noise on the proprio columns (base_ang_vel 0:3, projected_gravity 3:6, joint_pos 6:20, joint_vel
20:34), then `percept_v2(env).observe("opponent", advance=False)` (10, the opponent's own camera view as the
learner's last observation left it: a read before physics never steps the views, even when runner.load restored
common_step_counter and the key jumped). The noise is the learner's actor terms' own mjlab noise cfgs
(cfg.observations["actor"].terms[name].noise), deep-copied and applied with the functions mjlab's observation
manager applies (NoiseCfg.apply / NoiseModel, observation_manager.py:330-333), and only when the learner's actor
group corrupts (enable_corruption, observation_manager.py:430-431). Spec section 3: "the opponent gets the same noisy
sensing"; VelStand and R3/R4/aware1 trained with that noise as learners. No observation delay, no IMU misalignment
and no encoder-bias DR for the opponent (plan section 12 (a), to confirm).

Per bout (`reset`, mjlab manager_based_rl_env.py:560, after the reset events, so the scenario, `still` and the
bench pin are this bout's): (slot, group, style) from the league's PFSP draw and aggr ~ U(0, 1); bench envs get
their entry's style and slot and group GROUP_BENCH; a still bout's opponent is the statue (style STATUE, group
GROUP_STILL, slot 0); a scripted draw at a back-edge start becomes a charger; at the training-only opp_edge start
(SUMO_V2_X_OEDGE_PROB, a stalling-fix test) a learned draw becomes the statue (group GROUP_STILL; spawn's `still`
stays False there, so `statue_mask` and the pilots' hold key on the statue style); `pfsp_row` = the slot for sampled
learned bouts, LEAGUE_SLOTS + style for sampled scripted bouts that were not forced and not opp_edge, else
PFSP_SINK_ROW (bench, still, forced chargers, opp_edge), every value in 0..40 (ground rule 10). `slot` =
SLOT_VELSTAND for every non-learned bout, `stand` = stander | still | opp_edge statue. Takeover counters zeroed.

Runner API (outside the rollout; this term is the ONLY owner of archive results): `push_snapshot` (recent ring),
`rotate_history` (records the retiring bank's results from st.pfsp_wdl into the archive, draws 10, loads them into
the other bank, flips), `set_run_best`, `manifest`, `restore`, `bench_available`.

Build (`__init__`): VelStand into slot 0, failing loudly when missing (unlike v1's anchor fallback,
duck_sumo/opponent.py:445-457); the HOF and bench checkpoints into slots 1-3 (a missing one leaves its slot empty
and unsampleable with a warning: its bench entry then reports n/a through `bench_available`); the archive, and
history bank 0 seeded with a draw at it 0.

The pure part (above the marker) runs on the laptop's Python 3.9 (tests/v2/test_opponent_v2.py executes it alone).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch

from duck_sumo.v2.constants import (
    ENV_VELSTAND,
    FALLEN_HOLD_STEPS,
    GROUP_BENCH,
    GROUP_STILL,
    LEAGUE_SLOTS,
    NUM_SCRIPTED,
    PFSP_SINK_ROW,
    SCEN_BACK_EDGE,
    SCEN_OPP_EDGE,
    SLOT_VELSTAND,
    STYLE_CHARGER,
    STYLE_LEARNED,
    STYLE_STANDER,
    STYLE_STATUE,
    TAKEOVER_RELEASE_UP_STEPS,
    VELSTAND_ONNX_DEFAULT,
)

Tensor = torch.Tensor

DEFAULT_VELSTAND_ONNX = VELSTAND_ONNX_DEFAULT   # shared with velstand.DEFAULT_VELSTAND (one default, constants.py)
HEAD_YAW_COLUMN = 5                      # twist(3) + head_pose(4) = (neck_pitch, head_pitch, head_yaw, head_roll)
HEAD_YAW_ATTR = "head_yaw_cmd"           # OpponentPilotCommand's (n,) servo command (plan 5.7)
PROPRIO_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")


def proprio_columns(num_joints: int) -> Dict[str, Tuple[int, int]]:
    """The noisy columns of the tug's 61-number observation (tug opponent.py:139-148), by the learner's actor term
    names: ang vel 0:3, gravity 3:6, joint pos 6:6+j, joint vel 6+j:6+2j (j = 14 -> 6:20, 20:34)."""
    j = int(num_joints)
    return {"base_ang_vel": (0, 3), "projected_gravity": (3, 6), "joint_pos": (6, 6 + j),
            "joint_vel": (6 + j, 6 + 2 * j)}


def velstand_onnx_path(cfg_path: str = "", environ: Optional[Mapping[str, str]] = None) -> Path:
    """VelStand's ONNX: the cfg's `velstand_onnx`, else ENV_VELSTAND, else DEFAULT_VELSTAND_ONNX. A missing file is a
    FileNotFoundError naming the env var (VelStand is the scripted body and the get-up policy: no fallback)."""
    environ = os.environ if environ is None else environ
    raw = (cfg_path or "").strip() or environ.get(ENV_VELSTAND, "").strip() or DEFAULT_VELSTAND_ONNX
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"[sumo_v2] VelStand ONNX {path} does not exist: set {ENV_VELSTAND} (or the opponent "
                                f"cfg's velstand_onnx) to velstand.onnx (pollen-robotics/microduck-policies v8)")
    return path


def statue_mask(style: Tensor, still: Tensor) -> Tensor:
    """(n,) bool: the opponent is the statue this bout (still, or the statue style)."""
    return still.bool() | (style == STYLE_STATUE)


def update_takeover(takeover: Tensor, fallen_prev: Tensor, fallen_opp: Tensor, down_held_opp: Tensor,
                    up_held_opp: Tensor, statue: Tensor, bout_step: Tensor, takeovers: Tensor,
                    takeover_steps: Tensor, takeover_end_step: Tensor,
                    release_up: int = TAKEOVER_RELEASE_UP_STEPS, fallen_hold: int = FALLEN_HOLD_STEPS) -> Tensor:
    """One step of the VelStand takeover (module docstring, step 2), in place on `takeover`, `fallen_prev`,
    `takeovers` (+1 per takeover started), `takeover_steps` (+1 per step under takeover) and `takeover_end_step`
    (bout_step of the step a takeover ended). Returns the new takeover mask. Masks only, no host sync.

    Start: the latch's rising edge (fallen_opp & ~fallen_prev) or down_held_opp >= fallen_hold (the latch's own set
    condition, which also catches a re-fall before the latch cleared). End: up_held_opp >= release_up. The statue
    never takes over."""
    rise = fallen_opp.bool() & ~fallen_prev
    refall = down_held_opp >= fallen_hold
    new = (takeover | rise | refall) & ~statue & (up_held_opp < release_up)
    started = new & ~takeover
    ended = takeover & ~new
    takeovers.add_(started.to(takeovers.dtype))
    takeover_steps.add_(new.to(takeover_steps.dtype))
    takeover_end_step.copy_(torch.where(ended, bout_step.to(takeover_end_step.dtype), takeover_end_step))
    takeover.copy_(new)
    fallen_prev.copy_(fallen_opp)
    return new


def standstill_mask(takeover: Tensor, bout_step: Tensor, release_opp: Tensor, statue: Tensor) -> Tensor:
    """(n,) bool: the opponent stands still under VelStand at a zero command this step (module docstring, step 3):
    under takeover, still held at the start line (`bout_step < release_opp`, the test the learner's hold applies
    at the same point of the step), or the statue."""
    return takeover.bool() | (bout_step < release_opp) | statue.bool()


def running_slot(takeover: Tensor, style: Tensor, still: Tensor, slot: Tensor) -> Tensor:
    """(n,) long: the slot whose network acts: SLOT_VELSTAND where `takeover` (the caller passes standstill_mask:
    takeover, held or statue), for scripted styles and the statue, else the bout's slot (plan 5.9 step 4). Always in
    0..LEAGUE_SLOTS-1 when `slot` is."""
    velstand = takeover.bool() | (style < NUM_SCRIPTED) | statue_mask(style, still)
    return torch.where(velstand, torch.full_like(slot, SLOT_VELSTAND), slot.long())


def body_slot(style: Tensor, still: Tensor, slot: Tensor) -> Tensor:
    """(n,) long: the bout's body without takeover (VelStand for scripted styles and the statue), whose slot_servo
    decides the head-yaw command column (plan 5.9 step 1)."""
    velstand = (style < NUM_SCRIPTED) | statue_mask(style, still)
    return torch.where(velstand, torch.full_like(slot, SLOT_VELSTAND), slot.long())


def resolve_draw(slot: Tensor, group: Tensor, style: Tensor, bench_entry: Tensor, still: Tensor, scenario: Tensor,
                 bench_style: Tensor, bench_slot: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The bout's opponent from the league's draw (slot, group, style; (k,) each) and the bout's pins (plan 5.9
    reset steps 3-7): (slot, group, style, pfsp_row, stand), long/long/long/long/bool.

    - bench envs (bench_entry >= 0): their entry's style and slot (bench_style / bench_slot (E,) tensors);
    - still: style STATUE;
    - a scripted draw at a back-edge start (not bench, not still) becomes a charger ("forced");
    - a learned draw at an opp_edge start (not bench; the training-only stalling-fix start) becomes the statue
      ("edge statue": the opp_edge opponent is always a VelStand body); never happens with the default shares;
    - slot SLOT_VELSTAND for every non-learned style;
    - group: GROUP_STILL for still and edge statues, then GROUP_BENCH for bench (a bench statue stays a bench bout);
    - pfsp_row: the slot (sampled learned), LEAGUE_SLOTS + style (sampled scripted, not forced, not opp_edge), else
      PFSP_SINK_ROW (opp_edge wins near the edge must not down-weight a style for every scenario);
    - stand: stander, still or edge statue.
    bench_entry is -1 for ordinary envs: it is clamped to 0 before indexing and its value is masked (rule 10)."""
    bench = bench_entry.long()
    is_bench = bench >= 0
    entry = bench.clamp(min=0)
    still = still.bool()
    style = torch.where(is_bench, bench_style[entry].long(), style.long())
    style = torch.where(still, torch.full_like(style, STYLE_STATUE), style)
    forced = (scenario.long() == SCEN_BACK_EDGE) & (style < NUM_SCRIPTED) & ~is_bench & ~still
    style = torch.where(forced, torch.full_like(style, STYLE_CHARGER), style)
    oedge = (scenario.long() == SCEN_OPP_EDGE) & ~is_bench
    edge_statue = oedge & (style == STYLE_LEARNED)
    style = torch.where(edge_statue, torch.full_like(style, STYLE_STATUE), style)
    learned = style == STYLE_LEARNED
    slot = torch.where(is_bench, bench_slot[entry].long(), slot.long())
    slot = torch.where(learned, slot, torch.full_like(slot, SLOT_VELSTAND))
    group = torch.where(still | edge_statue, torch.full_like(group, GROUP_STILL), group.long())
    group = torch.where(is_bench, torch.full_like(group, GROUP_BENCH), group)
    sampled = ~is_bench & ~still & ~oedge
    scripted_row = (LEAGUE_SLOTS + style).clamp(max=PFSP_SINK_ROW)
    row = torch.where(sampled & learned, slot,
                      torch.where(sampled & (style < NUM_SCRIPTED) & ~forced, scripted_row,
                                  torch.full_like(slot, PFSP_SINK_ROW)))
    stand = (style == STYLE_STANDER) | still | edge_statue
    return slot, group, style, row, stand


# >>> mjlab part <<<

from copy import deepcopy  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Callable, List  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  first: mjlab's task plugins before mjlab_microduck / challenges / v1 (WP0)
from microduck_challenges.tug_of_war.opponent import OpponentAction  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionAction  # noqa: E402
from mjlab.utils.noise import noise_cfg as _noise  # noqa: E402

from duck_sumo.opponent import SumoOpponentAction, SumoOpponentActionCfg, _writing  # noqa: E402
from duck_sumo.v2.archive import (  # noqa: E402
    MODEL_FILE_FMT,
    SELF_TAG,
    ArchiveEntry,
    ArchiveIndex,
    BadCheckpoint,
    archive_roots,
    extend_lineage,
    read_actor_state,
)
from duck_sumo.v2.constants import (  # noqa: E402
    AWARE1_RUN,
    BENCH_ENTRIES,
    BENCH_PUSHER_IT,
    COMMAND_DIM,
    GROUP_HOF,
    GROUP_SCRIPTED,
    HISTORY_BANKS,
    HOF_AWARE_IT,
    HOF_R4_IT,
    PERCEPT_V2_DIM,
    R4_RUN,
    SLOT_BENCH_PUSHER,
    SLOT_HOF_AWARE,
    SLOT_HOF_R4,
    V2_OBS_DIM,
    VELSTAND_NAME,
)
from duck_sumo.v2.league import VELSTAND_TAG, LeaguePool  # noqa: E402
from duck_sumo.v2.perception import percept_v2  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402

DRAW_ATTEMPTS = 3                        # redraws after a drawn checkpoint fails to load (it is blacklisted)


@dataclass(kw_only=True)
class SumoOpponentActionV2Cfg(SumoOpponentActionCfg):
    """The v2 opponent (module docstring). `percept` True appends the opponent's own percept_v2 view (False: 10
    zeros, "no track"); `velstand_onnx` "" means ENV_VELSTAND or DEFAULT_VELSTAND_ONNX. The inherited
    `anchor_mine_onnx` and `pool_dir` are not used by v2 (its league is restored by SumoRunnerV2.load from the
    run's pool_itN.json); anchor_mine_onnx defaults to "" here so the cfg names no v1 walker."""

    percept: bool = True
    velstand_onnx: str = ""
    anchor_mine_onnx: str = ""

    def build(self, env) -> "SumoOpponentActionV2":
        return SumoOpponentActionV2(self, env)


class _ProprioNoise:
    """One learner actor term's noise on the opponent's columns lo:hi: a NoiseCfg (apply) or a NoiseModelCfg (its
    model, reset per bout), as mjlab's observation manager applies them (observation_manager.py:330-333, 447-457)."""

    def __init__(self, name: str, lo: int, hi: int, cfg, num_envs: int, device):
        self.name, self.lo, self.hi = name, lo, hi
        self.cfg = deepcopy(cfg)                       # our own tensor cache, not the observation manager's copy
        if isinstance(self.cfg, _noise.NoiseModelCfg):
            self.model = self.cfg.class_type(self.cfg, num_envs=num_envs, device=device)
            self.fn: Callable[[Tensor], Tensor] = self.model
        elif isinstance(self.cfg, _noise.NoiseCfg):
            self.model = None
            self.fn = self.cfg.apply
        else:
            raise TypeError(f"actor term {name!r}: noise {type(cfg).__name__} is not an mjlab NoiseCfg/NoiseModelCfg")
        # Warm up outside inference mode: NoiseCfg caches its parameter tensors on first use (noise_cfg.py:27-36)
        # and NoiseModelWithAdditiveBias shapes its bias on first call (noise_model.py:69-82); made here, they are
        # normal tensors (plan ground rule 4).
        self.fn(torch.zeros(num_envs, hi - lo, device=device))

    def reset(self, env_ids) -> None:
        if self.model is not None:
            self.model.reset(env_ids)


class SumoOpponentActionV2(SumoOpponentAction):
    """The v2 opponent term (module docstring). `action_dim` stays 0 (the learner's action and its ONNX export are
    untouched). `self.slot` / `self.stand` are env._sumo's tensors (never rebound)."""

    cfg: SumoOpponentActionV2Cfg
    pool: LeaguePool
    archive: ArchiveIndex

    def __init__(self, cfg: SumoOpponentActionV2Cfg, env):
        st = sumo_state_v2(env)              # first (plan section 3: the first-creator trap)
        # The tug's term (servos, its 61-number observe(), prev_joint_vel, raw action buffer); SumoOpponentAction's
        # own __init__ (8-slot v1 pool and walker seeding, duck_sumo/opponent.py:417-438) is skipped on purpose.
        OpponentAction.__init__(self, cfg, env)
        if len(cfg.command) != COMMAND_DIM:
            raise ValueError(f"command has {len(cfg.command)} numbers, the actor's command is {COMMAND_DIM}")
        self._st = self._state = st
        self.slot, self.stand = st.slot, st.stand
        n, dev = self.num_envs, self.device
        # Written per env each step (the tug's command is one read-only expand() view, tug opponent.py:119).
        self._command = torch.tensor(cfg.command, dtype=torch.float32, device=dev).repeat(n, 1)
        self._percept = percept_v2(env) if cfg.percept else None
        self._no_percept = torch.zeros(n, PERCEPT_V2_DIM, device=dev)
        self._pilot = env.command_manager.get_term(cfg.twist_command_name)
        head = getattr(self._pilot, HEAD_YAW_ATTR, None)
        if not isinstance(head, torch.Tensor) or head.numel() != n:
            raise AttributeError(f"[sumo_v2] the {cfg.twist_command_name!r} command term has no ({n},) tensor "
                                 f"{HEAD_YAW_ATTR!r} (OpponentPilotCommand's head-yaw servo command, plan 5.7)")
        self._fallen_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self._standstill = torch.zeros(n, dtype=torch.bool, device=dev)   # this step's standstill_mask (read-only)
        self._slot_eff = torch.zeros(n, dtype=torch.long, device=dev)      # this step's running slot (read-only)
        self._all_ids = torch.arange(n, dtype=torch.long, device=dev)
        self._bench_style = torch.tensor([e[1] for e in BENCH_ENTRIES], dtype=torch.long, device=dev)
        self._bench_slot = torch.tensor([e[2] for e in BENCH_ENTRIES], dtype=torch.long, device=dev)

        self.pool = LeaguePool(dev, st, V2_OBS_DIM)
        velstand = velstand_onnx_path(cfg.velstand_onnx)
        self.pool.load_onnx(SLOT_VELSTAND, str(velstand), GROUP_SCRIPTED, VELSTAND_NAME, tag=VELSTAND_TAG)
        roots = archive_roots()
        self._load_fixed_slots(roots)
        self.archive = ArchiveIndex(roots, None, seed=0)
        seeded = self.pool.rotate_history(self._draw_members(0))
        self._noise = self._build_noise(env)
        self.policy = self._pool_policy
        self.reset(None)                     # valid draws now; the env's first reset draws again
        noise = ", ".join(z.name for z in self._noise) or "none"
        print(f"[sumo_v2] opponent league: VelStand <- {velstand}; {len(seeded)} history members in bank "
              f"{self.pool.active_bank}; archive {self.archive.counts()}; sensing noise on {noise}", flush=True)
        print(f"[sumo_v2] opponent league slots: {self.pool.describe()}", flush=True)

    # --- build -------------------------------------------------------------------------------------------------

    def _load_fixed_slots(self, roots: Mapping[str, Path]) -> None:
        """Slots 1-3: R4 HOF, aware1 HOF (sampleable, group hof) and R4 it250 (bench only). A file that is missing
        or refused leaves its slot empty with a warning."""
        r4 = Path(roots.get("r4", R4_RUN)).expanduser()
        aware1 = Path(roots.get("aware1", AWARE1_RUN)).expanduser()
        fixed = ((SLOT_HOF_R4, "r4", r4, HOF_R4_IT, GROUP_HOF, True),
                 (SLOT_HOF_AWARE, "aware1", aware1, HOF_AWARE_IT, GROUP_HOF, True),
                 (SLOT_BENCH_PUSHER, "r4", r4, BENCH_PUSHER_IT, GROUP_BENCH, False))
        for slot, tag, run, it, group, sampleable in fixed:
            path = run / MODEL_FILE_FMT.format(it=it)
            source = {"kind": "ckpt", "path": str(path), "tag": tag, "it": int(it)}
            try:
                self.pool.load_actor_state(slot, read_actor_state(path), it, f"{tag}_it{it}", group, source)
            except (BadCheckpoint, ValueError) as e:
                print(f"[sumo_v2] opponent: slot {slot} ({tag} it {it}) not loaded ({e}): unsampleable, its bench "
                      f"entry reports n/a", flush=True)
                continue
            if sampleable:
                self.pool._set_sampleable([slot], True)

    def _build_noise(self, env) -> List[_ProprioNoise]:
        """The learner's actor noise for the opponent's proprio columns (module docstring); [] when the learner's
        actor group does not corrupt or the cfg has no actor group."""
        observations = getattr(getattr(env, "cfg", None), "observations", None)
        group = observations.get("actor") if isinstance(observations, Mapping) else None
        if group is None:
            print("[sumo_v2] opponent: no actor observation group in the env cfg: no sensing noise", flush=True)
            return []
        if not getattr(group, "enable_corruption", False):
            return []
        terms = getattr(group, "terms", {}) or {}
        out = []
        for name, (lo, hi) in proprio_columns(self._num_targets).items():
            term = terms.get(name)
            noise = getattr(term, "noise", None) if term is not None else None
            if noise is not None:
                out.append(_ProprioNoise(name, lo, hi, noise, self.num_envs, self.device))
        return out

    def _draw_members(self, current_it: int) -> List[Tuple[dict, ArchiveEntry]]:
        """The archive's draw at `current_it`, each member loaded (read_actor_state, LRU-cached). A member that fails
        is blacklisted and the draw is repeated (up to DRAW_ATTEMPTS), so quotas fall back to loadable files."""
        members: List[Tuple[dict, ArchiveEntry]] = []
        for _ in range(DRAW_ATTEMPTS):
            members, failed = [], False
            for entry in self.archive.draw(int(current_it)):
                try:
                    members.append((read_actor_state(entry.path), entry))
                except BadCheckpoint as e:
                    self.archive.blacklist(entry, e)
                    failed = True
            if not failed:
                break
        return members

    # --- per step ------------------------------------------------------------------------------------------------

    def observe(self) -> Tensor:
        """(n, 71): the tug's 61 numbers (tug opponent.py:134-149) with the learner's sensing noise on the proprio
        columns, then the opponent's percept_v2 view (10). No host sync."""
        obs = OpponentAction.observe(self)                  # a fresh tensor (torch.cat)
        for z in self._noise:
            obs[:, z.lo:z.hi] = z.fn(obs[:, z.lo:z.hi])
        # advance=False: process_actions runs before physics; the views step once per control step, at the first
        # read after the forward (perception.py module docstring), even when the step key jumped (runner.load)
        percept = self._percept.observe("opponent", advance=False) if self._percept is not None else self._no_percept
        return torch.cat((obs, percept), dim=-1)

    def process_actions(self, actions: Tensor) -> None:
        """`actions` is the learner's empty slice. Steps 1-6 of the module docstring; masks only, no host sync, every
        persistent buffer written in place."""
        st = self._st
        self._command[:, :3] = self._env.command_manager.get_command(self.cfg.twist_command_name)
        servo = st.slot_servo[body_slot(st.style, st.still, st.slot)]
        head = getattr(self._pilot, HEAD_YAW_ATTR).reshape(-1)
        self._command[:, HEAD_YAW_COLUMN] = torch.where(servo, head, torch.zeros_like(head))
        statue = statue_mask(st.style, st.still)
        takeover = update_takeover(st.takeover, self._fallen_prev, st.fallen_opp, st.down_held_opp, st.up_held_opp,
                                   statue, st.bout_step, st.takeovers, st.takeover_steps, st.takeover_end_step)
        standing = self._standstill
        standing.copy_(standstill_mask(takeover, st.bout_step, st.release_opp, statue))
        self._command.mul_((~standing).unsqueeze(-1).to(self._command.dtype))
        self._slot_eff.copy_(running_slot(standing, st.style, st.still, st.slot))
        action = self.pool.act(self.observe(), self._slot_eff)
        self.prev_joint_vel[:] = self._entity.data.joint_vel[:, self.target_ids]
        JointPositionAction.process_actions(self, action)

    def standstill(self) -> Tensor:
        """(n,) bool: the rows that stood still under VelStand at a zero command on the latest process_actions
        (takeover, start-line hold or statue). Read-only, the same buffer on every call (smoke s0/s1, tests)."""
        return self._standstill

    def running_slots(self) -> Tensor:
        """(n,) long: the slot whose network acted on the latest process_actions. Read-only, the same buffer."""
        return self._slot_eff

    # --- per bout --------------------------------------------------------------------------------------------------

    def _ids(self, env_ids) -> Tensor:
        if env_ids is None:
            return self._all_ids
        if isinstance(env_ids, slice):
            return self._all_ids[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device)
        return ids.nonzero().squeeze(-1) if ids.dtype == torch.bool else ids.long().reshape(-1)

    def _draw(self, ids: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """(slot, group, style, pfsp_row, stand, aggr) for the envs `ids` (league draw + resolve_draw)."""
        st = self._st
        k = ids.shape[0]
        slot, group, style = self.pool.sample(k)
        aggr = torch.rand(k, device=self.device)
        slot, group, style, row, stand = resolve_draw(slot, group, style, st.bench_entry[ids], st.still[ids],
                                                      st.scenario[ids], self._bench_style, self._bench_slot)
        return slot, group, style, row, stand, aggr

    def reset(self, env_ids=None) -> None:
        """A new bout (module docstring, "Per bout"). Runs in _reset_idx after the reset events (spawn wrote the
        scenario, still and releases) and before the termination reset (the stats counted the old bout first)."""
        OpponentAction.reset(self, env_ids)                # prev_joint_vel and last action to 0
        st = self._st
        ids = self._ids(env_ids)
        slot, group, style, row, stand, aggr = self._draw(ids)
        st.slot[ids] = slot
        st.group[ids] = group.to(st.group.dtype)
        st.style[ids] = style.to(st.style.dtype)
        st.pfsp_row[ids] = row.to(st.pfsp_row.dtype)
        st.stand[ids] = stand
        st.aggr[ids] = aggr
        st.takeover[ids] = False
        st.takeovers[ids] = 0
        st.takeover_steps[ids] = 0
        st.takeover_end_step[ids] = -1
        self._fallen_prev[ids] = False
        for z in self._noise:
            z.reset(ids)

    # --- runner API (outside the rollout) ------------------------------------------------------------------------

    def _self_path(self, it: int) -> str:
        name = MODEL_FILE_FMT.format(it=int(it))
        return str(self.archive.self_dir / name) if self.archive.self_dir is not None else name

    def push_snapshot(self, model, it: int) -> int:
        """The learner at iteration `it` into the recent ring (LeaguePool.push_recent). Its source is this run's
        model_{it}.pt, which the runner writes right after (manifest before model, plan section 4 "Save")."""
        source = {"kind": "ckpt", "path": self._self_path(it), "tag": SELF_TAG, "it": int(it)}
        slot, _ = self.pool.push_recent(model, it, source)
        return slot

    def _record_active_bank(self) -> int:
        """archive.record(path, W, D, L) for every member of the active history bank, from st.pfsp_wdl (one host
        sync, save time). Returns how many members were recorded."""
        wdl = self._st.pfsp_wdl[:LEAGUE_SLOTS].tolist()
        recorded = 0
        for slot in HISTORY_BANKS[self.pool.active_bank]:
            src = self.pool.source[slot]
            if not self.pool._filled[slot] or not src or src.get("kind") != "ckpt":
                continue
            w, d, l = wdl[slot]
            self.archive.record(src["path"], w, d, l, tag=src.get("tag"), it=src.get("it"))
            recorded += 1
        return recorded

    def rotate_history(self, current_it: int) -> List[int]:
        """Record the active bank's results (st.pfsp_wdl rows) into the archive, draw 10 at `current_it`, load them
        into the inactive bank and flip (LeaguePool.rotate_history). Returns the slots written."""
        self._record_active_bank()
        return self.pool.rotate_history(self._draw_members(int(current_it)))

    def set_run_best(self, model, it: int, score: float) -> int:
        """The learner at `it` (bench score `score`) into the run-best HOF slot (LeaguePool.set_run_best)."""
        source = {"kind": "ckpt", "path": self._self_path(it), "tag": SELF_TAG, "it": int(it)}
        return self.pool.set_run_best(model, it, source, score)

    def manifest(self) -> dict:
        """pool_itN.json content: the league manifest (paths under this run's dir relative to it) + the archive."""
        out = self.pool.manifest(rel_to=self.archive.self_dir)
        out["archive"] = self.archive.to_json()
        return out

    def restore(self, manifest: dict, run_dir: Path, upto: Optional[int] = None) -> None:
        """Rebuild the league and the archive results from a manifest of the run at `run_dir` (relative paths are
        that run's files). `upto` = the restored checkpoint's iteration: the archive's self lineage gets `run_dir`
        capped there (archive.py module docstring). `run_dir` is resolved first: mjlab's resume path is
        cwd-relative (train.py:112, 131), and a relative slot path would reach the next manifest verbatim and point
        nowhere from the next run dir. Envs whose learned slot is now empty draw again, and every env is tainted
        (its opponent's weights may have changed mid-bout), as duck_sumo/opponent.py:528-536. Load time only."""
        run_dir = Path(run_dir).expanduser().resolve()
        self.pool.restore(manifest, run_dir, read_actor_state)
        if manifest.get("archive") is not None:
            self.archive = ArchiveIndex.from_json(manifest["archive"], self.archive.roots, self_dir=run_dir,
                                                  upto=upto)
        else:
            self.archive.self_lineage = extend_lineage(self.archive.self_lineage, run_dir, upto)
        st = self._st
        with _writing():
            empty = (st.style == STYLE_LEARNED) & ~st.slot_filled[st.slot]
            slot, group, style, row, stand, aggr = self._draw(self._all_ids)
            st.slot.copy_(torch.where(empty, slot, st.slot))
            st.group.copy_(torch.where(empty, group.to(st.group.dtype), st.group))
            st.style.copy_(torch.where(empty, style.to(st.style.dtype), st.style))
            st.pfsp_row.copy_(torch.where(empty, row.to(st.pfsp_row.dtype), st.pfsp_row))
            st.stand.copy_(torch.where(empty, stand, st.stand))
            st.tainted.fill_(True)
        print(f"[sumo_v2] opponent league <- manifest ({run_dir}): {self.pool.describe()}", flush=True)

    def bench_available(self) -> List[bool]:
        """Per BENCH_ENTRIES entry: whether its slot holds a network (False -> that entry reports n/a)."""
        return [bool(self.pool._filled[slot]) for _, _, slot in BENCH_ENTRIES]

    def save_pool(self, path) -> None:  # v1 API: pool_it*.pt
        raise NotImplementedError("v2 persists the league as pool_itN.json through manifest() / restore()")

    def load_pool(self, path) -> None:  # v1 API
        raise NotImplementedError("v2 persists the league as pool_itN.json through manifest() / restore()")

