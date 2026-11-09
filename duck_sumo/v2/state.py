"""The v2 bout's shared state, `env._sumo`: every v1 SumoState field plus the v2 fields (plan section 3).

`SumoStateV2` subclasses the v1 dataclass (duck_sumo/state.py:27-84), so the v1 helpers that read `env._sumo`
read the v2 object unchanged: `sumo_state` (state.py:87-93), the thin terminations (referee.py:358-378),
`draw_reward` (referee.py:384-386) and the critic's `sumo_obs` (referee.py:415-440).

Pure throughout (no mjlab marker): stdlib, torch, duck_sumo.state (torch + the stdlib v1 constants) and
duck_sumo.v2.constants, Python 3.9 + torch 2.5 safe, so every package's CPU tests can build it on the laptop.

`sumo_state_v2(env)` builds the object on its first call and installs it as `env._sumo`; every v2 term calls it
first in its `__init__`, before any `super().__init__`. The EventManager is built first (mjlab
manager_based_rl_env.py:301) and class event terms are instantiated at construction (mjlab
manager_base.py:138-139), so `StartScenarioEvent.__init__` is in practice the creator. If a v1 state is
already there it raises: `SumoPilotCommand.__init__` would otherwise have created an 8-slot v1 state
(pilot.py:162, state.py:57, 87-93) that no v2 term can use (the first-creator trap).

Every tensor is allocated once, in `create`, and only ever mutated in place, never rebound, so a term may keep a
reference to any field (the v1 rule, state.py:7-8). `create` refuses to run inside `torch.inference_mode()`:
tensors made there are inference tensors that the runner's out-of-mode writes cannot touch (plan ground rule 4,
rsl_rl on_policy_runner.py:82).

Writers (one per field, plan ground rule 7; readers in the plan's section 3 table):
  v1 fields   as in state.py:10-16 (referee: bout clock, radii, down_held_*, contact, verdicts, outcome;
              opponent: slot, stand, tainted; pool: slot_iter, slot_filled), with the v2 meanings below
  create      bench_entry (static, from `bench_layout`)
  spawn       scenario, release_self, release_opp, still, start_unseen (StartScenarioEvent)
  opponent    group, style, aggr, pfsp_row (its reset); takeover, takeovers, takeover_steps,
              takeover_end_step (process_actions; zeroed / set to -1 in its reset)
  pilot       pilot_mode (the learner's CameraPilotCommand._resample_command); cmd_paused_self (the same term:
              written only by its _update_command, camera_pilot.update_cmd_pause; cleared by its _resample_command,
              once per bout. HeadServoPoseCommand for the learner's view reads it; so do the stats and smoke s1)
  referee     fallen_*, up_held_*, up_held_latch_opp, falls_*, getups_*, getup_steps_*, down_steps_*,
              fall_start_*, steps_since_close, close_armed, d_live0, broken, pin_steps, pin, outcome_v2, exit_how,
              exit_fallen
  stats       near_misses, nm_before_exit; pfsp_wdl (decayed adds), bench_wdlv (adds)
  league      slot_group, sampleable, slot_servo, slot_v1, slot_gen (+1 on every slot write); it also zeroes a
              slot's pfsp_wdl row when it writes that slot (save time only)
  runner      clears bench_wdlv at every bench report

v1 fields with a v2 meaning: `slot` = the learned slot, or SLOT_VELSTAND for scripted and statue bouts;
`stand` = (style == STANDER) | still; `down_held_*` = consecutive raw-fallen steps (the critic's `sumo_obs` reads
it, referee.py:438-439), the opponent's by its bout's gate (the v1 crouch gate when slot_v1[slot], constants
V1_FALLEN_HEIGHT_M); `outcome` = the coarse v1 code from OV_TO_V1, BROKEN mapped to OUT_NONE.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import List, Mapping, Optional

import torch

from duck_sumo.state import SumoState
from duck_sumo.v2.constants import (
    BENCH_ENTRIES,
    BENCH_MIN_ENVS,
    BENCH_PER_ENTRY,
    CLOSE_WINDOW_STEPS,
    ENV_BENCH,
    ENV_BENCH_MIN_ENVS,
    ENV_BENCH_PER_ENTRY,
    ENV_EVAL,
    GROUP_BENCH,
    GROUP_HISTORY,
    GROUP_HOF,
    GROUP_RECENT,
    GROUP_SCRIPTED,
    HISTORY_BANKS,
    HOW_NONE,
    LEAGUE_SLOTS,
    OV_NONE,
    PFSP_ROWS,
    PFSP_SINK_ROW,
    PILOT_CHARGER,
    SCEN_STD,
    SETTLE_STEPS,
    SLOT_BENCH_PUSHER,
    SLOT_HOF_AWARE,
    SLOT_HOF_R4,
    SLOT_VELSTAND,
    SLOTS_RECENT,
    SLOTS_RUN_BEST,
    STYLE_CHARGER,
)

BENCH_MODES = ("auto", "off", "all")
NO_BENCH = -1  # bench_entry of an ordinary (not benchmark) env


def bench_layout(num_envs: int, mode: str, min_envs: int = BENCH_MIN_ENVS,
                 per_entry: int = BENCH_PER_ENTRY) -> List[int]:
    """Per env: NO_BENCH (-1), or the BENCH_ENTRIES index that env is pinned to (pure).

    "off", or "auto" with num_envs < min_envs: no bench env. "auto" with num_envs >= min_envs: the LAST
    len(BENCH_ENTRIES) * per_entry env ids hold entries 0..7 in blocks of per_entry (so the replay's envs 0-3 stay
    ordinary training bouts); it raises if that is more than half the envs. "all" (eval): env i gets i % 8.
    """
    if mode not in BENCH_MODES:
        raise ValueError(f"bench mode must be one of {BENCH_MODES}, got {mode!r}")
    n_entries = len(BENCH_ENTRIES)
    if mode == "all":
        return [i % n_entries for i in range(num_envs)]
    layout = [NO_BENCH] * num_envs
    if mode == "off" or num_envs < min_envs:
        return layout
    if per_entry < 1:
        raise ValueError(f"bench per_entry must be >= 1, got {per_entry}")
    size = n_entries * per_entry
    if size > num_envs // 2:
        raise ValueError(f"bench slice of {n_entries} x {per_entry} = {size} envs is more than half of {num_envs}")
    start = num_envs - size
    for i in range(size):
        layout[start + i] = i // per_entry
    return layout


def default_slot_groups(num_slots: int = LEAGUE_SLOTS) -> List[int]:
    """Each league slot's group code in the fixed layout of plan 5.8, the value `create` starts `slot_group`
    from (the league pool owns it after that). Slot 0 (VelStand, the body of every scripted style) carries
    GROUP_SCRIPTED; slot 3 (R4 it250) is bench only. Every code is non-negative (ground rule 10)."""
    groups = [GROUP_HISTORY] * num_slots
    fixed = {SLOT_VELSTAND: GROUP_SCRIPTED, SLOT_HOF_R4: GROUP_HOF, SLOT_HOF_AWARE: GROUP_HOF,
             SLOT_BENCH_PUSHER: GROUP_BENCH}
    fixed.update({s: GROUP_HOF for s in SLOTS_RUN_BEST})
    fixed.update({s: GROUP_RECENT for s in SLOTS_RECENT})
    fixed.update({s: GROUP_HISTORY for bank in HISTORY_BANKS for s in bank})
    for s, g in fixed.items():
        if s < num_slots:
            groups[s] = g
    return groups


@dataclass(eq=False)
class SumoStateV2(SumoState):
    """Every SumoState field (state.py:27-54) plus the v2 fields below: per env (n,), per slot (P,), or tables.
    Writers in the module docstring; plan section 3 has the readers."""

    # --- Start scenario (spawn event) ---
    scenario: torch.Tensor             # int8 (n,): SCEN_* code of this bout
    release_self: torch.Tensor         # int32 (n,): bout_step from which the learner is released
    release_opp: torch.Tensor          # int32 (n,): same for the opponent; HOLD_FOREVER for a statue
    still: torch.Tensor                # bool (n,): the opponent never moves this bout
    start_unseen: torch.Tensor         # bool (n,): the opponent started outside the learner's camera FOV
    bench_entry: torch.Tensor          # int16 (n,): BENCH_ENTRIES index of a pinned bench env, else -1 (static).
                                       #   -1 is not an index: use clamp(min=0) with a zero weight (rule 10)
    # --- Opponent draw (opponent reset) ---
    group: torch.Tensor                # int8 (n,): GROUP_* code, 0..5
    style: torch.Tensor                # int8 (n,): STYLE_* code, 0..9
    aggr: torch.Tensor                 # float32 (n,): aggression a in [0, 1] (speed/gain of the style pilot)
    pfsp_row: torch.Tensor             # int16 (n,): pfsp_wdl row this bout counts into, 0..40 (40 = sink)
    # --- Learner camera pilot (its resample) ---
    pilot_mode: torch.Tensor           # int8 (n,): PILOT_* code, 0..3
    cmd_paused_self: torch.Tensor      # bool (n,): the learner's twist and head-yaw commands are paused while it is
                                       #   down (true tilt > 35 deg until 5 raw-up steps; G1 calibration)
    # --- VelStand takeover of a fallen opponent (opponent process_actions) ---
    takeover: torch.Tensor             # bool (n,): VelStand drives the opponent this step
    takeovers: torch.Tensor            # int32 (n,): takeovers started this bout
    takeover_steps: torch.Tensor       # int32 (n,): steps under takeover this bout
    takeover_end_step: torch.Tensor    # int32 (n,): bout_step the last takeover ended, -1 if none
    # --- Falls and get-ups (referee) ---
    fallen_self: torch.Tensor          # bool (n,): stats latch, set at FALLEN_HOLD_STEPS down, cleared at
                                       #   UP_HOLD_STEPS up
    fallen_opp: torch.Tensor
    up_held_self: torch.Tensor         # int32 (n,): consecutive raw-up steps (VelStand's gate: tilt < 25, z > 0.09)
    up_held_opp: torch.Tensor          #   the same gate for the opponent: the takeover's hand-back reads it
    up_held_latch_opp: torch.Tensor    # int32 (n,): consecutive steps up by the opponent's bout gate, which clears
                                       #   fallen_opp (= up_held_opp, or tilt < 25 and z > 0.05 for a v1 fighter)
    falls_self: torch.Tensor           # int32 (n,): latch rising edges this bout
    falls_opp: torch.Tensor
    getups_self: torch.Tensor          # int32 (n,): latch falling edges this bout
    getups_opp: torch.Tensor
    getup_steps_self: torch.Tensor     # int32 (n,): summed get-up times, G1's t_rise (raw fall start -> up hold)
    getup_steps_opp: torch.Tensor
    down_steps_self: torch.Tensor      # int32 (n,): steps with the latch set
    down_steps_opp: torch.Tensor
    fall_start_self: torch.Tensor      # int32 (n,): bout_step of the latest fall
    fall_start_opp: torch.Tensor
    # --- Close gate and verdict (referee) ---
    steps_since_close: torch.Tensor    # int32 (n,): steps since the armed pair was last < CLOSE_DIST_M (capped)
    close_armed: torch.Tensor          # bool (n,)
    d_live0: torch.Tensor              # float32 (n,): trunk gap at the first live step
    broken: torch.Tensor               # bool (n,): physics blow-up this step
    pin_steps: torch.Tensor            # int32 (n,): consecutive steps the learner's latch is set in duck contact
                                       #   (last contact <= PIN_CONTACT_GAP_STEPS ago)
    pin: torch.Tensor                  # bool (n,): the pin rule ended the bout this step (a draw, OV_DRAW_PIN)
    outcome_v2: torch.Tensor           # int8 (n,): OV_* code decided this step, OV_NONE while running
    exit_how: torch.Tensor             # int8 (n,): HOW_* code of a win / loss / void, HOW_NONE otherwise
    exit_fallen: torch.Tensor          # bool (n,): the exiting duck was raw-fallen for EXIT_FALLEN_STEPS
    # --- Stats (stats term) ---
    near_misses: torch.Tensor          # int16 (n,)
    nm_before_exit: torch.Tensor       # bool (n,)
    # --- League (per slot) ---
    slot_group: torch.Tensor           # int8 (P,): GROUP_* code of each slot (default_slot_groups to start)
    sampleable: torch.Tensor           # bool (P,)
    slot_servo: torch.Tensor           # bool (P,): the slot gets the head-yaw servo command
    slot_v1: torch.Tensor              # bool (P,): the slot holds a v1 fighter (R3/R4/aware1: archive history,
                                       #   HOF R4/aware1, bench r4_pusher): its bouts use the crouch gate
    slot_gen: torch.Tensor             # int64 (P,): +1 on every write of the slot
    # --- Tables ---
    pfsp_wdl: torch.Tensor             # float32 (PFSP_ROWS, 3): decayed wins/draws/losses per PFSP row
    bench_wdlv: torch.Tensor           # float32 (len(BENCH_ENTRIES), 4): wins/draws/losses/voids per bench entry

    @classmethod
    def create(cls, num_envs: int, device, num_slots: int = LEAGUE_SLOTS, bench_mode: str = "auto",
               bench_min_envs: int = BENCH_MIN_ENVS, bench_per_entry: int = BENCH_PER_ENTRY,
               count_first_bout: bool = False) -> "SumoStateV2":
        """Fresh state. The v1 fields start as SumoState.create makes them (state.py:56-84: every bout a first
        bout, no contact, an empty pool), except that `count_first_bout` (eval: envs start at episode 0, so the
        first bout is a full bout) starts `first_bout` False. Codes start at their first value, `pfsp_row` at the
        sink, releases at SETTLE_STEPS (v1's settle), `steps_since_close` at CLOSE_WINDOW_STEPS (no close pass)."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("SumoStateV2.create inside torch.inference_mode(): its tensors would be inference "
                               "tensors (plan ground rule 4). Call sumo_state_v2(env) from a term's __init__.")
        if not 0 < num_slots <= LEAGUE_SLOTS:
            raise ValueError(f"num_slots must be in 1..{LEAGUE_SLOTS} (PFSP rows {LEAGUE_SLOTS}.. are the "
                             f"scripted styles and the sink), got {num_slots}")
        base = SumoState.create(num_envs, device, num_slots)
        v1 = {f.name: getattr(base, f.name) for f in fields(SumoState)}
        if count_first_bout:
            v1["first_bout"].zero_()

        def zeros(dtype, size=num_envs):
            return torch.zeros(size, dtype=dtype, device=device)

        def full(value, dtype):
            return torch.full((num_envs,), value, dtype=dtype, device=device)

        layout = bench_layout(num_envs, bench_mode, bench_min_envs, bench_per_entry)
        return cls(
            **v1,
            scenario=full(SCEN_STD, torch.int8),
            release_self=full(SETTLE_STEPS, torch.int32),
            release_opp=full(SETTLE_STEPS, torch.int32),
            still=zeros(torch.bool),
            start_unseen=zeros(torch.bool),
            bench_entry=torch.tensor(layout, dtype=torch.int16, device=device),
            group=full(GROUP_SCRIPTED, torch.int8),
            style=full(STYLE_CHARGER, torch.int8),
            aggr=zeros(torch.float32),
            pfsp_row=full(PFSP_SINK_ROW, torch.int16),
            pilot_mode=full(PILOT_CHARGER, torch.int8),
            cmd_paused_self=zeros(torch.bool),
            takeover=zeros(torch.bool),
            takeovers=zeros(torch.int32),
            takeover_steps=zeros(torch.int32),
            takeover_end_step=full(-1, torch.int32),
            fallen_self=zeros(torch.bool),
            fallen_opp=zeros(torch.bool),
            up_held_self=zeros(torch.int32),
            up_held_opp=zeros(torch.int32),
            up_held_latch_opp=zeros(torch.int32),
            falls_self=zeros(torch.int32),
            falls_opp=zeros(torch.int32),
            getups_self=zeros(torch.int32),
            getups_opp=zeros(torch.int32),
            getup_steps_self=zeros(torch.int32),
            getup_steps_opp=zeros(torch.int32),
            down_steps_self=zeros(torch.int32),
            down_steps_opp=zeros(torch.int32),
            fall_start_self=zeros(torch.int32),
            fall_start_opp=zeros(torch.int32),
            steps_since_close=full(CLOSE_WINDOW_STEPS, torch.int32),
            close_armed=zeros(torch.bool),
            d_live0=zeros(torch.float32),
            broken=zeros(torch.bool),
            pin_steps=zeros(torch.int32),
            pin=zeros(torch.bool),
            outcome_v2=full(OV_NONE, torch.int8),
            exit_how=full(HOW_NONE, torch.int8),
            exit_fallen=zeros(torch.bool),
            near_misses=zeros(torch.int16),
            nm_before_exit=zeros(torch.bool),
            slot_group=torch.tensor(default_slot_groups(num_slots), dtype=torch.int8, device=device),
            sampleable=zeros(torch.bool, num_slots),
            slot_servo=zeros(torch.bool, num_slots),
            slot_v1=zeros(torch.bool, num_slots),
            slot_gen=zeros(torch.int64, num_slots),
            pfsp_wdl=torch.zeros((PFSP_ROWS, 3), dtype=torch.float32, device=device),
            bench_wdlv=torch.zeros((len(BENCH_ENTRIES), 4), dtype=torch.float32, device=device),
        )


def _env_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def state_options(environ: Optional[Mapping[str, str]] = None) -> dict:
    """`SumoStateV2.create` keyword arguments from the environment (default os.environ): bench mode
    (ENV_BENCH: auto | off | all, empty = auto), the bench overrides (ENV_BENCH_MIN_ENVS, ENV_BENCH_PER_ENTRY)
    and eval counting (ENV_EVAL == "1"). Read once, when the state is created; never at import."""
    environ = os.environ if environ is None else environ
    mode = environ.get(ENV_BENCH, "").strip().lower() or "auto"
    if mode not in BENCH_MODES:
        raise ValueError(f"{ENV_BENCH} must be one of {BENCH_MODES}, got {mode!r}")
    return {
        "bench_mode": mode,
        "bench_min_envs": _env_int(environ, ENV_BENCH_MIN_ENVS, BENCH_MIN_ENVS),
        "bench_per_entry": _env_int(environ, ENV_BENCH_PER_ENTRY, BENCH_PER_ENTRY),
        "count_first_bout": environ.get(ENV_EVAL, "").strip() == "1",
    }


def sumo_state_v2(env) -> SumoStateV2:
    """`env._sumo`, created on the first call from env.num_envs, env.device and `state_options()` with
    LEAGUE_SLOTS slots, then the same object on every call. Raises TypeError if a v1 SumoState was created
    first (module docstring)."""
    state = getattr(env, "_sumo", None)
    if state is None:
        state = SumoStateV2.create(env.num_envs, env.device, num_slots=LEAGUE_SLOTS, **state_options())
        env._sumo = state
    elif not isinstance(state, SumoStateV2):
        raise TypeError(
            "v1 state created first: env._sumo is a v1 SumoState (a v1 term such as SumoPilotCommand called "
            "sumo_state(env) before any v2 term). Every v2 term must call sumo_state_v2(env) first in its "
            "__init__, and the v2 cfg must build a v2 term (StartScenarioEvent) before any v1 one.")
    return state
