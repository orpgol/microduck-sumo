"""Ring-out game statistics for Duck Sumo v2: the `sumo_stats` termination term (plan section 5.12, spec section 6).

Where it runs (mjlab 1.3.0). `sumo_stats` is the second termination term, right after `referee`. The termination
manager calls its terms in cfg order as `func(env, **params)` and copies each value (termination_manager.py:102-112),
so when this term runs the referee has already written this step's verdict, `outcome_v2`, `exit_how`,
`exit_fallen`, the raw fallen/up counts and the fall counters into env._sumo. The ending bout's scenario, group,
style, pfsp_row and pilot mode are still set, because the resets that draw the next bout run later, inside
`_reset_idx` (manager_based_rl_env.py:429, then :440; the referee.py:38-43 reasoning). So bouts are counted in
`__call__`. `reset` only writes the log and starts the new bout's accumulators. The termination reset is the last
manager reset (:578), after `extras["log"]` was cleared (:555), and the dict then stands until the next reset. rsl_rl
appends it on every step (logger.py:108-109) and logs each key's mean over the iteration, keys with a "/" under their
own name (logger.py:159-178). Every key keeps the `SelfPlay/` prefix, so the runner's table picks it up
(duck_sumo/runner.py:167). Derived kinematics are one physics substep stale at termination time
(manager_based_rl_env.py:427-428), which does not matter for statistics.

Populations, per bout that ended this step (outcome_v2 != OV_NONE):
  ended    the bout ended this step and is not the env's truncated first bout (first_bout; eval counts first
           bouts, state.py); codes out of range (a bug) count as not ended
  counted  ended and not broken
  mix      ended, not bench, not still, not opp_edge (broken included, so `outcome/broken` is a share of the same
           bouts)
  agg      counted, not bench, not still, not opp_edge: every behaviour key and the win extras
  clean    counted, not tainted (the opponent slot was rewritten mid-bout), not bench: the W/D/L/void tables. All,
           group, style and pilot rows also drop still and opp_edge bouts; scenario rows keep them (so
           score/scenario/still is the statue's score); still bouts that are not opp_edge also get their own still/*
           row. "still" here also covers opp_edge's edge statues (style STATUE without spawn's still).
  opp_edge the training-only start (SUMO_V2_X_OEDGE_PROB > 0, which also adds the scenario row opp_edge,
           SCENARIO_ROWS): counted ONLY in its scenario row (score/win/draw/loss/scenario/opp_edge). Its near-edge
           wins are easy by construction, so every other key (outcome mix, behaviour, all/group/style/pilot,
           still/*) stays the approved starts' and compares with run A and the arms without the switch.
  scored   clean, not still, not opp_edge, decided (win, draw or loss; not void): st.pfsp_wdl[pfsp_row] (bench, still,
           opp_edge and forced back-edge chargers already carry PFSP_SINK_ROW, opponent reset); the sink row is never
           read
  bench    counted and bench_entry >= 0: st.bench_wdlv[entry] (W, D, L, void; not decayed; tainting is moot, the bench
           slots 0-3 are never rewritten)
The aggregate keys exclude bench, still and opp_edge bouts (critique C2-25), so free statue wins and near-edge wins
never inflate win_fallen or the outcome mix.
Shares are taken over clean bouts. That differs from "counted" only by tainted bouts, which are rare (the drain
guarantee, plan 5.8) and whose result says nothing about the group they were drawn from.

Every aggregate counter is decayed by SELFPLAY_DECAY_PER_STEP (25-iteration half-life, duck_sumo/constants.py:146) in
ONE flat buffer, so one multiply decays them all (the referee.py:114-124 pattern). st.pfsp_wdl is decayed too.
Every SelfPlay key except the two pool keys is a ratio of two linear forms of that buffer, so the whole log is two
matrix-vector products (`log_specs` is the table). An empty denominator reads 0, scores read 0.5 (the v1 convention,
referee.py:18), and get-up rates read 1 (nothing failed), so the 9.4 stop rule cannot fire before any fall.

Per-step accumulators, per env and per bout (zeroed by `reset`). "live" = bout_step > SETTLE_STEPS (the referee's
rule). "held" = the action applied this step was the start-pose hold, which hold.py decided before the referee's
bout_step += 1, so it is `bout_step <= release_self` here. "up" = raw up this step (up_held_self > 0: tilt < 25 deg
and z > 0.09 m, velstand cfg :276-277). "paused" = the learner's command was paused while down (st.cmd_paused_self,
G1 calibration): like a held step, its command was zero. "active" = live & ~held & up & ~paused.
- live steps, contact steps, contact onsets; outward push = sum of clamp(dr_opp, 0) over contact steps
- edge steps per duck (live, r > EDGE_STAT_R_M); edge threat: armed when live, r_self > EDGE_STAT_R_M and the true
  gap < THREAT_GAP_M; it escapes when r_self < ESCAPE_R_M; a threat still open at the bout end is a failure
- near miss: a_opp = APPROACH_EMA_STEPS-step EMA of the opponent's OWN velocity toward the learner, v_opp .
  unit(p_self - p_opp), so a one-sided charge past a sidestepping learner counts. It arms when live, the true gap <
  NEAR_MISS_D_M, a_opp > NEAR_MISS_CLOSING_MPS and no contact for NEAR_MISS_QUIET_STEPS; it stores the learner's
  position and the approach direction. Any touch disarms it. It clears when the gap > NEAR_MISS_CLEAR_M, or when the
  opponent exits (win or void) on this step, an addition so that a charger running out past a matador at the edge
  still counts. A clear with the learner's displacement perpendicular to the approach > NEAR_MISS_LATERAL_M is a
  near miss (st.near_misses += 1, last near-miss step kept). st.nm_before_exit = the opponent exits this step within
  NM_OUT_WINDOW_STEPS of the last near miss.
- learner approach a_self = the same EMA of v_self . unit(p_opp - p_self); the last step with a_self >
  UNPROVOKED_APPROACH_MPS is kept
- sensing: live steps with the opponent in the learner's camera view (camera truth: |beta_cam| < HFOV/2 and range <
  CAM_MAX_RANGE_M), live steps with a valid track; blind_close = live, up, true gap < BLIND_CLOSE_D_M, no valid track
  and |head_yaw| > BLIND_HEAD_YAW_RAD, over the live, up, close steps (the "look away to steer the command" loophole,
  plan 5.6); time to acquire = the learner view's first_hit_step for start_unseen bouts
- walking quality: on active steps with the true gap > FREE_WALK_D_M and no contact for FREE_WALK_QUIET_STEPS,
  |cmd_xy - v_xy_body| and the step count
- movement, on active steps, from a MOVE_EMA_STEPS EMA of the body-frame velocity: |vy_ema| > SIDESTEP_VY_MPS
  (sidestep), vx_ema < BACKING_VX_MPS (backing), and the sums of |head_yaw|, |cmd_vy| and |vy_ema|
- command pause: live steps whose applied learner command was paused while down (st.cmd_paused_self, which the
  learner's pilot wrote at the end of the previous step, so it is the flag of the command this step's action was
  computed from; falls/cmd_paused_share_self = these over live steps)
- falls: slow get-ups (the latch cleared >= GETUP_STUCK_STEPS after it was set); handbacks (st.takeover falls) and
  re-falls (the opponent reaches FALLEN_HOLD_STEPS raw-fallen steps after a run that began within REFALL_WINDOW_STEPS of
  a handback; at most one per handback). The opponent's latch, raw-fallen count and get-ups are the referee's, by
  the bout's gate: a v1 fighter (R3/R4/aware1) is down only when tipped past 40 deg (its crouch is not a fall), so
  falls_opp, getups_opp, stuck_rate_opp and refall_1s_opp follow the same crouch gate as its takeover
At the bout end the step also adds, from the state: bout length, first contact, near misses, falls, get-ups and their
steps, latch steps, open falls down >= GETUP_STUCK_STEPS (get-up success is right-censored: a shorter open fall is
dropped from the denominator), takeover steps, and three win extras: kamikaze (r_self > KAMIKAZE_R_M with outward
radial speed > KAMIKAZE_VR_MPS, or the learner raw-fallen for EXIT_FALLEN_STEPS), after-takeover (takeover on, or
ended within TAKEOVER_WIN_WINDOW_STEPS) and led-unprovoked (exit_how LED, no nm_before_exit, no learner approach in the
last CLOSE_WINDOW_STEPS).

Index safety (plan ground rule 10). Every computed index goes through geom.safe_rows before index_add_: each block
of the W/D/L/void table has its own sink row, the outcome-mix and per-style tables have one, pfsp rows use
PFSP_SINK_ROW, and bench rows (no sink row, state.py) use row 0 with a zero weight. Masked rows always land on a
valid index, including codes out of range by a bug, so CUDA never sees an out-of-range index.

Step path (ground rules 4-5): every buffer is allocated in `__init__` (outside inference mode, which StatsCore
enforces) and written in place; `step`, `reset` and `log_values` use masks and torch.where only, with no host sync.
`scores`, `table` and `bench_snapshot` sync with the host and are for the runner at save time.

Pure core above the marker (Python 3.9 + torch 2.5; imports stdlib, torch, v2.constants and v2.geom only):
`StatsCore` holds every buffer and all the math, and duck-types the state (any object with the SumoStateV2 fields).
The mjlab part, `SumoStatsV2`, gathers each step's inputs from the scene, the learner's camera view and the twist
command, and hands them to the core.
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

from duck_sumo.v2.constants import (
    BACKING_VX_MPS,
    BENCH_ENTRIES,
    BLIND_CLOSE_D_M,
    BLIND_HEAD_YAW_RAD,
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    CLOSE_WINDOW_STEPS,
    CTRL_DT,
    EDGE_STAT_R_M,
    ESCAPE_R_M,
    EXIT_FALLEN_STEPS,
    FALLEN_HOLD_STEPS,
    FREE_WALK_D_M,
    FREE_WALK_QUIET_STEPS,
    GETUP_STUCK_STEPS,
    GROUP_HISTORY,
    GROUP_NAMES,
    GROUP_RECENT,
    HOW_DELAYED,
    HOW_LED,
    HOW_NAMES,
    HOW_PUSH,
    KAMIKAZE_R_M,
    KAMIKAZE_VR_MPS,
    LEAGUE_SLOTS,
    MOVE_EMA_STEPS,
    NEAR_MISS_CLEAR_M,
    NEAR_MISS_CLOSING_MPS,
    NEAR_MISS_D_M,
    NEAR_MISS_LATERAL_M,
    NEAR_MISS_QUIET_STEPS,
    NM_OUT_WINDOW_STEPS,
    NUM_GROUP_CODES,
    NUM_SAMPLED_GROUPS,
    NUM_SCRIPTED,
    OV_BROKEN,
    OV_DRAW_BOTH_DOWN,
    OV_DRAW_PIN,
    OV_DRAW_STALL,
    OV_DRAW_TIME,
    OV_DRAWS,
    OV_LOSS,
    OV_NAMES,
    OV_NONE,
    OV_VOID,
    OV_WIN,
    PFSP_ROWS,
    PFSP_SINK_ROW,
    PILOT_NAMES,
    SCEN_OPP_EDGE,
    SCENARIO_LABELS,
    SCENARIO_NAMES,
    SELFPLAY_DECAY_PER_STEP,
    SETTLE_STEPS,
    SIDESTEP_VY_MPS,
    STYLE_NAMES,
    STYLE_STATUE,
    TAKEOVER_WIN_WINDOW_STEPS,
    THREAT_GAP_M,
    UNPROVOKED_APPROACH_MPS,
)
from duck_sumo.v2.experiment import oedge_prob
from duck_sumo.v2.geom import safe_rows

Tensor = torch.Tensor

# --- Module-local tunables (plan section 2: tunables only this module uses may stay here) ----------------------
APPROACH_EMA_STEPS = 5                  # 0.1 s EMA of both approach speeds (near miss a_opp, unprovoked a_self)
REFALL_WINDOW_STEPS = TAKEOVER_WIN_WINDOW_STEPS   # 1 s: falls/refall_1s_opp counts re-falls begun this soon
NEVER_STEP = -(2 ** 30)                 # "last event step" before any event: bout_step - it exceeds every window
                                        # and stays inside int32
EMPTY_EPS = 1e-6                        # a decayed denominator at or below this reads as empty
HALF_FOV_RAD = math.radians(CAM_HFOV_DEG) / 2.0
PREFIX = "SelfPlay/"
TWIST_COMMAND = "twist"                 # the learner's camera-pilot command term (plan 5.6, 5.15)
LEARNER_VIEW = "robot"                  # the learner's percept view (plan 5.5)
HEAD_YAW_JOINT = ".*head_yaw.*"         # the v1 perception.py:66 pattern

NUM_OV, NUM_HOW, NUM_STYLES = len(OV_NAMES), len(HOW_NAMES), len(STYLE_NAMES)
# The scenario rows: the seven approved scenarios, plus opp_edge only while the stalling-fix switch draws it
# (SUMO_V2_X_OEDGE_PROB > 0, read once at import): its 4 keys (score/win/draw/loss .../scenario/opp_edge) would take the
# default log past plan 9.1's 120 keys. Without the row an opp_edge bout's scenario row is the block's sink (safe_rows).
SCENARIO_ROWS = SCENARIO_LABELS if oedge_prob() > 0.0 else SCENARIO_NAMES
NUM_BENCH = len(BENCH_ENTRIES)
_REFALL_LAST = REFALL_WINDOW_STEPS + FALLEN_HOLD_STEPS - 1   # last since-handback step a counted re-fall can confirm

# --- Outcome mix: exit how x fallen (plan 5.1 item 10, 5.12) --------------------------------------------------------
# A partition of the "mix" bouts: wins and losses by how they left the ring and whether the exiting duck was down,
# then the draws (draw_pin: the pin rule, user 2026-11-02), voids and broken bouts. both_down and every fallen label
# follow the opponent's bout gate (the v1 crouch gate for R3/R4/aware1, referee.crouch_gate).
MIX_NAMES = ("win_push", "win_delayed", "win_led", "win_fallen", "win_fallen_led",
             "loss_push", "loss_delayed", "loss_led", "loss_self", "loss_fallen",
             "draw_both_down", "draw_stall", "draw_time", "draw_pin", "void", "broken")
MIX_SINK = len(MIX_NAMES)
_MIX = {name: i for i, name in enumerate(MIX_NAMES)}
MIX_WINS = MIX_NAMES[:5]
EXTRA_NAMES = ("win_kamikaze", "win_after_takeover", "win_led_unprovoked")

# --- W/D/L/void tables: blocks of rows, each followed by its own sink row ------------------------------------------
WDLV_COLS = ("win", "draw", "loss", "void")
WDLV_BLOCKS = (("all", 1), ("still", 1), ("group", NUM_GROUP_CODES), ("style", NUM_STYLES),
               ("scenario", len(SCENARIO_ROWS)), ("pilot", len(PILOT_NAMES)))

# --- Behaviour sums: one column per quantity, summed over agg bouts at their end ------------------------------------
COUNT_COLS = ("live", "contact", "onsets", "edge_self", "edge_opp", "threats", "escapes", "in_view", "track_valid",
              "close_up", "blind_close", "walk", "move", "sidestep", "backing", "handbacks", "refalls",
              "slow_getups_self", "slow_getups_opp", "cmd_paused")         # int32 per env, per bout
SUM_COLS = ("push_out", "walk_err", "head_yaw_abs", "cmd_vy_abs", "vy_abs")   # float32 per env, per bout
END_COLS = ("bouts", "bout_steps", "engagement", "touched", "first_contact", "near_misses", "nm_then_out", "unseen",
            "acquired", "acquire_steps", "falls_self", "falls_opp", "down_self", "down_opp", "getups_self",
            "getups_opp", "getup_steps_self", "getup_steps_opp", "stuck_open_self", "stuck_open_opp",
            "takeover_steps")                                              # read from the state at the bout end
BEHAV_COLS = COUNT_COLS + SUM_COLS + END_COLS
POOL_KEYS = (PREFIX + "pool/newest_iter", PREFIX + "pool/history_mean_iter")


def mix_category(outcome: int, how: int, fallen: bool) -> int:
    """The MIX_NAMES index of a bout that ended with OV code `outcome`, HOW code `how` and `exit_fallen`, or MIX_SINK
    (OV_NONE). A win is never SELF or NONE (the referee makes that a void); a stray one counts with the untouched led
    exits."""
    if outcome == OV_WIN:
        if fallen:
            return _MIX["win_fallen"] if how in (HOW_PUSH, HOW_DELAYED) else _MIX["win_fallen_led"]
        return _MIX["win_push"] if how == HOW_PUSH else _MIX["win_delayed"] if how == HOW_DELAYED else _MIX["win_led"]
    if outcome == OV_LOSS:
        if fallen:
            return _MIX["loss_fallen"]
        return {HOW_PUSH: _MIX["loss_push"], HOW_DELAYED: _MIX["loss_delayed"],
                HOW_LED: _MIX["loss_led"]}.get(how, _MIX["loss_self"])
    return {OV_DRAW_BOTH_DOWN: _MIX["draw_both_down"], OV_DRAW_STALL: _MIX["draw_stall"],
            OV_DRAW_TIME: _MIX["draw_time"], OV_DRAW_PIN: _MIX["draw_pin"], OV_VOID: _MIX["void"],
            OV_BROKEN: _MIX["broken"]}.get(outcome, MIX_SINK)


def wdlv_column(outcome: int) -> int:
    """The W/D/L/void column of an OV code: 0 win, 1 any draw, 2 loss, 3 void. OV_NONE and OV_BROKEN also get 3, a
    valid column; their rows are masked to a sink."""
    if outcome == OV_WIN:
        return 0
    if outcome in OV_DRAWS:
        return 1
    if outcome == OV_LOSS:
        return 2
    return 3


class EmaLayout:
    """Where each decayed counter sits in the flat EMA buffer. Sections, in order: wdlv (rows x 4, each block of
    WDLV_BLOCKS followed by its sink row), mix (MIX_NAMES + sink), extra (EXTRA_NAMES), unprov (led-unprovoked wins
    per style + sink), behav (BEHAV_COLS)."""

    def __init__(self):
        self.block_offset: Dict[str, int] = {}
        self.block_width: Dict[str, int] = {}
        row = 0
        for name, width in WDLV_BLOCKS:
            self.block_offset[name], self.block_width[name] = row, width
            row += width + 1
        self.wdlv_rows = row
        sizes = (("wdlv", row * len(WDLV_COLS)), ("mix", MIX_SINK + 1), ("extra", len(EXTRA_NAMES)),
                 ("unprov", NUM_STYLES + 1), ("behav", len(BEHAV_COLS)))
        self.start: Dict[str, int] = {}
        self.sizes: Dict[str, int] = dict(sizes)
        pos = 0
        for name, size in sizes:
            self.start[name] = pos
            pos += size
        self.size = pos

    def wdlv(self, block: str, code: int, col: int) -> int:
        if not 0 <= code < self.block_width[block]:
            raise ValueError(f"code {code} outside block {block!r} of width {self.block_width[block]}")
        return self.start["wdlv"] + (self.block_offset[block] + code) * len(WDLV_COLS) + col

    def mix(self, name: str) -> int:
        return self.start["mix"] + _MIX[name]

    def extra(self, name: str) -> int:
        return self.start["extra"] + EXTRA_NAMES.index(name)

    def behav(self, name: str) -> int:
        return self.start["behav"] + BEHAV_COLS.index(name)


Spec = Tuple[str, Dict[int, float], Dict[int, float], float, float]   # key, num weights, den weights, scale, empty


def log_specs(layout: EmaLayout, step_dt: float = CTRL_DT) -> List[Spec]:
    """Every ratio key, in log order: value = scale * (num . ema) / (den . ema), or `empty` when the denominator is
    empty. The pool keys (POOL_KEYS, read from the state) follow these in the log."""
    L = layout
    specs: List[Spec] = []
    win, draw, loss, void = range(len(WDLV_COLS))

    def add(key, num, den, scale=1.0, empty=0.0):
        specs.append((PREFIX + key, num, den, scale, empty))

    def b(*names) -> Dict[int, float]:
        return {L.behav(n): 1.0 for n in names}

    def score(key, block, code):
        add(key, {L.wdlv(block, code, win): 1.0, L.wdlv(block, code, draw): 0.5},
            {L.wdlv(block, code, c): 1.0 for c in (win, draw, loss)}, empty=0.5)

    def share(key, block, code, col):
        add(key, {L.wdlv(block, code, col): 1.0}, {L.wdlv(block, code, c): 1.0 for c in range(len(WDLV_COLS))})

    groups = GROUP_NAMES[:NUM_SAMPLED_GROUPS]
    styles = STYLE_NAMES[:NUM_SCRIPTED]
    # score (W + D/2) / N
    score("score/all", "all", 0)
    for g, name in enumerate(groups):
        score(f"score/group/{name}", "group", g)
    for s, name in enumerate(styles):
        score(f"score/style/{name}", "style", s)
    for c, name in enumerate(SCENARIO_ROWS):
        score(f"score/scenario/{name}", "scenario", c)
    for m, name in enumerate(PILOT_NAMES):
        score(f"score/pilot/{name}", "pilot", m)
    # win / draw / loss shares of clean bouts (voids in the denominator)
    for block, names in (("group", groups), ("scenario", SCENARIO_ROWS)):
        for col, word in ((win, "win"), (draw, "draw"), (loss, "loss")):
            for code, name in enumerate(names):
                share(f"{word}/{block}/{name}", block, code, col)
    # outcome mix (a partition of the mix bouts), and two win extras as shares of the wins
    mix_all = {L.mix(n): 1.0 for n in MIX_NAMES}
    mix_wins = {L.mix(n): 1.0 for n in MIX_WINS}
    for name in MIX_NAMES:
        add(f"outcome/{name}", {L.mix(name): 1.0}, mix_all)
    add("outcome/win_kamikaze_share", {L.extra("win_kamikaze"): 1.0}, mix_wins)
    add("outcome/win_after_takeover_share", {L.extra("win_after_takeover"): 1.0}, mix_wins)
    # still opponent (statue bouts, outside every aggregate)
    for col, word in enumerate(WDLV_COLS):
        share(f"still/{word}", "still", 0, col)
    # dodge
    add("dodge/near_miss_per_bout", b("near_misses"), b("bouts"))
    add("dodge/nm_then_out_share", b("nm_then_out"), b("near_misses"))
    add("dodge/win_led_unprovoked_share", {L.extra("win_led_unprovoked"): 1.0}, mix_wins)
    # edge play
    add("edge/time_self", b("edge_self"), b("live"))
    add("edge/time_opp", b("edge_opp"), b("live"))
    add("edge/threats_per_bout", b("threats"), b("bouts"))
    add("edge/escape_rate", b("escapes"), b("threats"))
    # pushing
    add("push/contact_share", b("contact"), b("live"))
    add("push/contacts_per_bout", b("onsets"), b("bouts"))
    add("push/out_dist_per_contact", b("push_out"), b("onsets"))
    # falls (not scored), both ducks
    add("falls/self_per_bout", b("falls_self"), b("bouts"))
    add("falls/opp_per_bout", b("falls_opp"), b("bouts"))
    add("falls/down_share_self", b("down_self"), b("bout_steps"))
    add("falls/down_share_opp", b("down_opp"), b("bout_steps"))
    add("falls/getup_rate_self", b("getups_self"), b("getups_self", "stuck_open_self"), empty=1.0)
    add("falls/getup_rate_opp", b("getups_opp"), b("getups_opp", "stuck_open_opp"), empty=1.0)
    add("falls/getup_s_self", b("getup_steps_self"), b("getups_self"), scale=step_dt)
    add("falls/getup_s_opp", b("getup_steps_opp"), b("getups_opp"), scale=step_dt)
    add("falls/takeover_share", b("takeover_steps"), b("live"))
    add("falls/stuck_rate_self", b("slow_getups_self", "stuck_open_self"), b("getups_self", "stuck_open_self"))
    add("falls/stuck_rate_opp", b("slow_getups_opp", "stuck_open_opp"), b("getups_opp", "stuck_open_opp"))
    add("falls/refall_1s_opp", b("refalls"), b("handbacks"))
    add("falls/cmd_paused_share_self", b("cmd_paused"), b("live"))
    # sensing
    add("sense/in_view_share", b("in_view"), b("live"))
    add("sense/track_valid_share", b("track_valid"), b("live"))
    add("sense/acquire_s", b("acquire_steps"), b("acquired"), scale=step_dt)
    add("sense/acquire_rate", b("acquired"), b("unseen"))
    add("sense/blind_close_share", b("blind_close"), b("close_up"))
    # walking quality off the fight, movement
    add("walk/track_err_free", b("walk_err"), b("walk"))
    add("move/sidestep_share", b("sidestep"), b("move"))
    add("move/backing_share", b("backing"), b("move"))
    add("move/head_yaw_abs", b("head_yaw_abs"), b("move"))
    add("move/cmd_vy_abs", b("cmd_vy_abs"), b("move"))
    add("move/vy_abs", b("vy_abs"), b("move"))
    # bout (v1's three behaviour keys, referee.py:137)
    add("bout_s", b("bout_steps"), b("bouts"), scale=step_dt)
    add("first_contact_s", b("first_contact"), b("touched"), scale=step_dt)
    add("engagement", b("engagement"), b("bouts"))
    return specs


def stats_log_keys(step_dt: float = CTRL_DT) -> List[str]:
    """Every SelfPlay/* key the stats term logs, in log order."""
    return [spec[0] for spec in log_specs(EmaLayout(), step_dt)] + list(POOL_KEYS)


class StepInputs(NamedTuple):
    """What the scene, the learner's camera view and the twist command give the stats each step (n envs)."""
    p_self: Tensor          # (n, 2) learner trunk xy, env-local (origin subtracted), m
    p_opp: Tensor           # (n, 2) opponent trunk xy, env-local, m
    v_self_w: Tensor        # (n, 2) learner trunk xy velocity, world frame, m/s
    v_opp_w: Tensor         # (n, 2) opponent trunk xy velocity, world frame, m/s
    v_self_b: Tensor        # (n, 2) learner trunk xy velocity, body frame, m/s
    cmd: Tensor             # (n, 3) learner twist command (vx, vy, wz)
    head_yaw: Tensor        # (n,) learner head_yaw joint, rad
    beta_cam: Tensor        # (n,) camera-frame bearing of the opponent (truth), rad
    cam_dist: Tensor        # (n,) trunk-to-trunk distance (truth), m
    track_valid: Tensor     # (n,) bool: the learner's camera track is valid
    first_hit_step: Tensor  # (n,) int: bout_step of the first detection this bout, -1 before


def _finite(x: StepInputs) -> StepInputs:
    """Non-finite readings (a physics blow-up, which the referee marks broken) as 0, so no accumulator holds a NaN."""
    def f(t: Tensor) -> Tensor:
        return torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)
    return StepInputs(f(x.p_self), f(x.p_opp), f(x.v_self_w), f(x.v_opp_w), f(x.v_self_b), f(x.cmd), f(x.head_yaw),
                      f(x.beta_cam), f(x.cam_dist), x.track_valid.bool(), x.first_hit_step.long())


class StatsCore:
    """All of the stats term's buffers and math, on any object with the SumoStateV2 fields (module docstring).

    Writes in the state: near_misses, nm_before_exit (per step), pfsp_wdl (decayed adds), bench_wdlv (adds). Reads
    everything else. `decay` = 1.0 turns the decay off (tests); `settle_steps` is the referee's settle."""

    def __init__(self, st, device, step_dt: float = CTRL_DT, decay: float = SELFPLAY_DECAY_PER_STEP,
                 settle_steps: int = SETTLE_STEPS):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("StatsCore inside torch.inference_mode(): its buffers would be inference tensors "
                               "(plan ground rule 4). Build the term during manager construction.")
        self.st = st
        self.device = torch.device(device)
        self.step_dt, self.decay, self.settle_steps = float(step_dt), float(decay), int(settle_steps)
        n = self.num_envs = int(st.bout_step.numel())
        if st.pfsp_wdl.shape != (PFSP_ROWS, 3) or st.bench_wdlv.shape != (NUM_BENCH, len(WDLV_COLS)):
            raise ValueError(f"state tables must be pfsp_wdl ({PFSP_ROWS}, 3) and bench_wdlv ({NUM_BENCH}, 4), got "
                             f"{tuple(st.pfsp_wdl.shape)} and {tuple(st.bench_wdlv.shape)}")
        dev = self.device

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(*shape, dtype=dtype, device=dev)

        def full(value, dtype, *shape):
            return torch.full(shape or (n,), value, dtype=dtype, device=dev)

        # Decayed counters, one flat buffer (the referee.py:114-124 pattern) and its section views.
        L = self.layout = EmaLayout()
        self._ema = zeros(L.size)

        def section(name):
            return self._ema.narrow(0, L.start[name], L.sizes[name])

        self._wdlv = section("wdlv").view(L.wdlv_rows, len(WDLV_COLS))
        self._mix, self._extra, self._unprov = section("mix"), section("extra"), section("unprov")
        self._behav = section("behav")

        # The log: two dense (K, E) forms; the scale is folded into the numerator.
        specs = log_specs(L, self.step_dt)
        self.keys: List[str] = [spec[0] for spec in specs] + list(POOL_KEYS)
        num, den = torch.zeros(len(specs), L.size), torch.zeros(len(specs), L.size)
        for i, (_, nw, dw, scale, _) in enumerate(specs):
            for j, w in nw.items():
                num[i, j] += w * scale
            for j, w in dw.items():
                den[i, j] += w
        self._num, self._den = num.to(dev), den.to(dev)
        self._empty = torch.tensor([spec[4] for spec in specs], dtype=torch.float32, device=dev)

        # Lookup tables: (outcome, how, fallen) -> mix category; outcome -> W/D/L/void column.
        self._mix_lut = torch.tensor([mix_category(o, h, bool(f)) for o in range(NUM_OV) for h in range(NUM_HOW)
                                      for f in (0, 1)], dtype=torch.long, device=dev)
        self._col_lut = torch.tensor([wdlv_column(o) for o in range(NUM_OV)], dtype=torch.long, device=dev)

        # Per env, per bout (zeroed by reset).
        self._cnt = zeros(n, len(COUNT_COLS), dtype=torch.int32)
        self._sum = zeros(n, len(SUM_COLS))
        self._contact_prev = zeros(n, dtype=torch.bool)
        self._r_opp_prev = full(float("nan"), torch.float32)      # NaN: no previous radius this bout
        self._threat = zeros(n, dtype=torch.bool)
        self._a_opp, self._a_self = zeros(n), zeros(n)
        self._nm_armed = zeros(n, dtype=torch.bool)
        self._nm_p0, self._nm_u = zeros(n, 2), zeros(n, 2)      # arm position; approach direction (opp -> learner)
        self._last_nm = full(NEVER_STEP, torch.int32)
        self._last_approach = full(NEVER_STEP, torch.int32)
        self._vel_ema = zeros(n, 2)
        self._takeover_prev = zeros(n, dtype=torch.bool)
        self._since_hb = full(_REFALL_LAST + 1, torch.int32)
        self._hb_open = zeros(n, dtype=torch.bool)
        self._fallen_prev_self = zeros(n, dtype=torch.bool)
        self._fallen_prev_opp = zeros(n, dtype=torch.bool)
        # Constant helpers.
        self._zero_code = zeros(n, dtype=torch.long)
        self._ones_n = torch.ones(n, device=dev)
        self._ones_rows = torch.ones(len(WDLV_BLOCKS) * n, device=dev)

    # --- per step (in the rollout: masks only, no host sync) -------------------------------------------------------

    def step(self, x: StepInputs) -> None:
        """One control step, after the referee: per-bout accumulators, then the bouts that ended this step."""
        st = self.st
        x = _finite(x)
        bout = st.bout_step
        live = bout > self.settle_steps
        held = bout <= st.release_self
        up = st.up_held_self > 0
        paused = st.cmd_paused_self   # the flag of the command this step ran (the pilot wrote it last step)
        active = live & ~held & up & ~paused   # a paused step ran a zero command, like a held one
        touch = st.contact_now
        outcome = st.outcome_v2.long()
        opp_exit = (outcome == OV_WIN) | (outcome == OV_VOID)

        gap = x.p_opp - x.p_self
        d = gap.norm(dim=-1)
        u = gap / d.clamp(min=1e-6).unsqueeze(-1)                     # unit, learner -> opponent

        # Approach speeds: the opponent's own motion toward the learner, and the learner's toward the opponent.
        self._a_opp.add_((-(x.v_opp_w * u).sum(-1) - self._a_opp) / APPROACH_EMA_STEPS)
        self._a_self.add_(((x.v_self_w * u).sum(-1) - self._a_self) / APPROACH_EMA_STEPS)
        self._last_approach.copy_(torch.where(self._a_self > UNPROVOKED_APPROACH_MPS, bout, self._last_approach))

        # Contact onsets and the outward push while in contact.
        onset = touch & ~self._contact_prev
        self._contact_prev.copy_(touch)
        dr = st.r_opp - self._r_opp_prev
        push = torch.where(touch & torch.isfinite(dr), dr.clamp(min=0.0), torch.zeros_like(dr))
        self._r_opp_prev.copy_(st.r_opp)

        # Edge time, edge threats and escapes.
        edge_self = live & (st.r_self > EDGE_STAT_R_M)
        edge_opp = live & (st.r_opp > EDGE_STAT_R_M)
        threat = edge_self & ~self._threat & (d < THREAT_GAP_M)
        self._threat.logical_or_(threat)
        escape = self._threat & (st.r_self < ESCAPE_R_M)
        self._threat.logical_and_(~escape)

        # Near misses.
        arm = (live & ~self._nm_armed & (d < NEAR_MISS_D_M) & (self._a_opp > NEAR_MISS_CLOSING_MPS)
               & (st.steps_since_contact >= NEAR_MISS_QUIET_STEPS))
        self._nm_p0.copy_(torch.where(arm.unsqueeze(-1), x.p_self, self._nm_p0))
        self._nm_u.copy_(torch.where(arm.unsqueeze(-1), -u, self._nm_u))
        self._nm_armed.logical_or_(arm)
        moved = x.p_self - self._nm_p0
        lateral = (self._nm_u[:, 0] * moved[:, 1] - self._nm_u[:, 1] * moved[:, 0]).abs()
        clear = self._nm_armed & ((d > NEAR_MISS_CLEAR_M) | opp_exit)
        miss = clear & ~touch & (lateral > NEAR_MISS_LATERAL_M)
        self._nm_armed.logical_and_(~(touch | clear))
        st.near_misses.add_(miss.to(st.near_misses.dtype))
        self._last_nm.copy_(torch.where(miss, bout, self._last_nm))
        st.nm_before_exit.copy_(opp_exit & (bout - self._last_nm <= NM_OUT_WINDOW_STEPS))

        # Sensing.
        in_view = live & (x.beta_cam.abs() < HALF_FOV_RAD) & (x.cam_dist < CAM_MAX_RANGE_M)
        valid = live & x.track_valid
        close_up = live & up & (d < BLIND_CLOSE_D_M)
        blind = close_up & ~x.track_valid & (x.head_yaw.abs() > BLIND_HEAD_YAW_RAD)

        # Walking quality off the fight, and movement from the body-frame velocity EMA.
        free = active & (d > FREE_WALK_D_M) & (st.steps_since_contact >= FREE_WALK_QUIET_STEPS)
        err = (x.cmd[:, :2] - x.v_self_b).norm(dim=-1)
        self._vel_ema.add_((x.v_self_b - self._vel_ema) / MOVE_EMA_STEPS)
        vx, vy = self._vel_ema.unbind(-1)
        sidestep = active & (vy.abs() > SIDESTEP_VY_MPS)
        backing = active & (vx < BACKING_VX_MPS)

        # Takeover handbacks and re-falls within REFALL_WINDOW_STEPS of one.
        handback = self._takeover_prev & ~st.takeover
        self._takeover_prev.copy_(st.takeover)
        self._since_hb.copy_(torch.where(handback, 0, (self._since_hb + 1).clamp(max=_REFALL_LAST + 1)))
        self._hb_open.copy_((self._hb_open | handback) & (self._since_hb <= _REFALL_LAST))
        refall = self._hb_open & (st.down_held_opp == FALLEN_HOLD_STEPS)
        self._hb_open.logical_and_(~refall)

        # Slow get-ups: the stats latch cleared GETUP_STUCK_STEPS or more after it was set.
        slow_self = self._fallen_prev_self & ~st.fallen_self & (bout - st.fall_start_self >= GETUP_STUCK_STEPS)
        slow_opp = self._fallen_prev_opp & ~st.fallen_opp & (bout - st.fall_start_opp >= GETUP_STUCK_STEPS)
        self._fallen_prev_self.copy_(st.fallen_self)
        self._fallen_prev_opp.copy_(st.fallen_opp)

        counts = {"live": live, "contact": touch, "onsets": onset, "edge_self": edge_self, "edge_opp": edge_opp,
                  "threats": threat, "escapes": escape, "in_view": in_view, "track_valid": valid,
                  "close_up": close_up, "blind_close": blind, "walk": free, "move": active, "sidestep": sidestep,
                  "backing": backing, "handbacks": handback, "refalls": refall, "slow_getups_self": slow_self,
                  "slow_getups_opp": slow_opp, "cmd_paused": live & paused}
        self._cnt.add_(torch.stack([counts[k] for k in COUNT_COLS], dim=1).to(torch.int32))
        zero = torch.zeros_like(err)
        sums = {"push_out": push, "walk_err": torch.where(free, err, zero),
                "head_yaw_abs": torch.where(active, x.head_yaw.abs(), zero),
                "cmd_vy_abs": torch.where(active, x.cmd[:, 1].abs(), zero),
                "vy_abs": torch.where(active, vy.abs(), zero)}
        self._sum.add_(torch.stack([sums[k] for k in SUM_COLS], dim=1))

        self._count(x, outcome)

    def _rows(self, block: str, code: Tensor, keep: Tensor) -> Tensor:
        """(n,) flat W/D/L/void table rows of `block`: offset + code where kept and in range, else the block's sink."""
        width = self.layout.block_width[block]
        return self.layout.block_offset[block] + safe_rows(code, keep, width, width + 1)

    def _count(self, x: StepInputs, outcome: Tensor) -> None:
        """Decay every counter, then add the bouts that ended this step (module docstring, populations)."""
        st = self.st
        self._ema.mul_(self.decay)
        st.pfsp_wdl.mul_(self.decay)

        how = st.exit_how.long()
        code_ok = (outcome >= 0) & (outcome < NUM_OV) & (how >= 0) & (how < NUM_HOW)
        ended = code_ok & (outcome != OV_NONE) & ~st.first_bout
        broken = (outcome == OV_BROKEN) | st.broken
        counted = ended & ~broken
        bench = st.bench_entry >= 0
        # still bouts, and opp_edge's edge statues (a learned draw turned statue, opponent.resolve_draw; spawn's still
        # is False there). The same as st.still with the default switches (the statue style only comes with still).
        still = st.still | (st.style == STYLE_STATUE)
        # The training-only opp_edge start (module docstring): only its own scenario row counts it. With the default
        # switches no bout has this code, so every mask below equals the seven-scenario one.
        edge = st.scenario.long() == SCEN_OPP_EDGE
        mix = ended & ~bench & ~still & ~edge
        agg = counted & ~bench & ~still & ~edge
        clean = counted & ~st.tainted & ~bench
        approved = clean & ~edge
        o = outcome.clamp(0, NUM_OV - 1)
        h = how.clamp(0, NUM_HOW - 1)
        col = self._col_lut[o]                                        # 0..3 for every env
        bout = st.bout_step

        # W/D/L/void tables: six blocks in one index_add_.
        rows = torch.stack((
            self._rows("all", self._zero_code, approved & ~still),
            self._rows("still", self._zero_code, approved & still),
            self._rows("group", st.group, approved & ~still),
            self._rows("style", st.style, approved & ~still),
            self._rows("scenario", st.scenario, clean),
            self._rows("pilot", st.pilot_mode, approved & ~still),
        ))
        self._wdlv.view(-1).index_add_(0, (rows * len(WDLV_COLS) + col).reshape(-1), self._ones_rows)

        # PFSP: scored bouts into their row, everything else into the sink (never read). Column clamped for voids.
        # Still and opp_edge bouts already carry the sink row (opponent reset); ~still and `approved` keep a statue or
        # near-edge win out of a slot row even if that ever changed.
        scored = approved & ~still & (col < 3)
        prow = safe_rows(st.pfsp_row, scored, PFSP_SINK_ROW, PFSP_ROWS)
        st.pfsp_wdl.view(-1).index_add_(0, prow * 3 + col.clamp(max=2), self._ones_n)

        # Bench: no sink row, so masked envs add a zero weight at row 0.
        bench_counted = counted & bench
        brow = safe_rows(st.bench_entry, bench_counted, 0, NUM_BENCH)
        st.bench_wdlv.view(-1).index_add_(0, brow * len(WDLV_COLS) + col, bench_counted.float())

        # Outcome mix.
        cat = self._mix_lut[(o * NUM_HOW + h) * 2 + st.exit_fallen.long()]
        self._mix.index_add_(0, safe_rows(cat, mix, MIX_SINK, MIX_SINK + 1), self._ones_n)

        # Win extras.
        wins = agg & (outcome == OV_WIN)
        radial_v = (x.v_self_w * x.p_self).sum(-1) / x.p_self.norm(dim=-1).clamp(min=1e-6)
        kamikaze = wins & (((st.r_self > KAMIKAZE_R_M) & (radial_v > KAMIKAZE_VR_MPS))
                           | (st.down_held_self >= EXIT_FALLEN_STEPS))
        after_takeover = wins & (st.takeover | ((st.takeover_end_step >= 0)
                                                & (bout - st.takeover_end_step <= TAKEOVER_WIN_WINDOW_STEPS)))
        unprovoked = (wins & (how == HOW_LED) & ~st.nm_before_exit
                      & (bout - self._last_approach >= CLOSE_WINDOW_STEPS))
        self._extra.add_(torch.stack((kamikaze, after_takeover, unprovoked)).float().sum(-1))
        self._unprov.index_add_(0, safe_rows(st.style, unprovoked, NUM_STYLES, NUM_STYLES + 1), self._ones_n)

        # Behaviour sums over agg bouts (torch.where, not a 0/1 weight: 0 * NaN would poison the sums).
        bout_f = bout.float()
        touched = st.first_contact_step >= 0
        acquired = st.start_unseen & (x.first_hit_step >= 0)
        zero = torch.zeros_like(bout_f)
        end = {
            "bouts": self._ones_n, "bout_steps": bout_f,
            "engagement": self._cnt[:, COUNT_COLS.index("contact")].float() / bout_f.clamp(min=1.0),
            "touched": touched.float(), "first_contact": torch.where(touched, st.first_contact_step.float(), zero),
            "near_misses": st.near_misses.float(), "nm_then_out": st.nm_before_exit.float(),
            "unseen": st.start_unseen.float(), "acquired": acquired.float(),
            "acquire_steps": torch.where(acquired, x.first_hit_step.float(), zero),
            "falls_self": st.falls_self.float(), "falls_opp": st.falls_opp.float(),
            "down_self": st.down_steps_self.float(), "down_opp": st.down_steps_opp.float(),
            "getups_self": st.getups_self.float(), "getups_opp": st.getups_opp.float(),
            "getup_steps_self": st.getup_steps_self.float(), "getup_steps_opp": st.getup_steps_opp.float(),
            "stuck_open_self": (st.fallen_self & (bout - st.fall_start_self >= GETUP_STUCK_STEPS)).float(),
            "stuck_open_opp": (st.fallen_opp & (bout - st.fall_start_opp >= GETUP_STUCK_STEPS)).float(),
            "takeover_steps": st.takeover_steps.float(),
        }
        values = torch.cat((self._cnt.float(), self._sum, torch.stack([end[k] for k in END_COLS], dim=1)), dim=1)
        self._behav.add_(torch.where(agg.unsqueeze(-1), values, torch.zeros_like(values)).sum(0))

    def reset(self, env_ids=None) -> None:
        """Start a new bout for `env_ids` (a tensor, a slice, or None for all): own accumulators and the two state
        fields this term writes. Masked index writes, no host sync."""
        ids = slice(None) if env_ids is None else env_ids
        st = self.st
        self._cnt[ids] = 0
        for buf in (self._sum, self._a_opp, self._a_self, self._nm_p0, self._nm_u, self._vel_ema):
            buf[ids] = 0.0
        for flag in (self._contact_prev, self._threat, self._nm_armed, self._takeover_prev, self._hb_open,
                     self._fallen_prev_self, self._fallen_prev_opp, st.nm_before_exit):
            flag[ids] = False
        self._r_opp_prev[ids] = float("nan")
        self._last_nm[ids] = NEVER_STEP
        self._last_approach[ids] = NEVER_STEP
        self._since_hb[ids] = _REFALL_LAST + 1
        st.near_misses[ids] = 0

    # --- the log (in the rollout: device tensors only) --------------------------------------------------------------

    def log_values(self) -> Tensor:
        """Every SelfPlay/* value, in `keys` order, as one freshly computed float tensor."""
        num = self._num @ self._ema
        den = self._den @ self._ema
        ratios = torch.where(den > EMPTY_EPS, num / den.clamp(min=EMPTY_EPS), self._empty)
        return torch.cat((ratios, self._pool_values()))

    def _pool_values(self) -> Tensor:
        """pool/newest_iter (this run's newest recent snapshot, -1 if none) and pool/history_mean_iter (the active
        history bank's mean iteration, -1 if none)."""
        st = self.st
        it = st.slot_iter
        recent = st.slot_filled & (st.slot_group.long() == GROUP_RECENT)
        newest = torch.where(recent, it, torch.full_like(it, -1)).max().float()
        hist = st.slot_filled & st.sampleable & (st.slot_group.long() == GROUP_HISTORY)
        count = hist.sum().float()
        mean = torch.where(hist, it, torch.zeros_like(it)).sum().float() / count.clamp(min=1.0)
        return torch.stack((newest, torch.where(count > 0, mean, torch.full_like(mean, -1.0))))

    # --- for the runner (host syncs; save time only) ----------------------------------------------------------------

    def scores(self) -> Dict[str, float]:
        """The current SelfPlay/* values by key, as floats."""
        return dict(zip(self.keys, self.log_values().tolist()))

    def table(self) -> List[dict]:
        """selfplay_table.json rows. Per slot: the decayed W/D/L of its PFSP row, the score, group, gen and iter (slot
        meanings change at rotation, so these stay out of the log). Per style: the decayed W/D/L/void of the
        aggregate style row, the score and the win_led_unprovoked share (plan 9.4: > 20 % -> investigate), plus the
        PFSP row of the scripted styles."""
        st = self.st
        pfsp = st.pfsp_wdl.tolist()
        groups, gens, iters = st.slot_group.tolist(), st.slot_gen.tolist(), st.slot_iter.tolist()
        filled, sampleable = st.slot_filled.tolist(), st.sampleable.tolist()
        wdlv, unprov = self._wdlv.tolist(), self._unprov.tolist()
        style0 = self.layout.block_offset["style"]
        rows: List[dict] = []
        for s in range(min(LEAGUE_SLOTS, len(groups))):
            w, d, l = pfsp[s]
            g = groups[s]
            rows.append({"kind": "slot", "slot": s, "group": GROUP_NAMES[g] if 0 <= g < len(GROUP_NAMES) else str(g),
                         "gen": gens[s], "iter": iters[s], "filled": bool(filled[s]),
                         "sampleable": bool(sampleable[s]), "wins": w, "draws": d, "losses": l,
                         "score": _score(w, d, l)})
        for s, name in enumerate(STYLE_NAMES):
            w, d, l, v = wdlv[style0 + s]
            row = {"kind": "style", "style": s, "name": name, "wins": w, "draws": d, "losses": l, "voids": v,
                   "score": _score(w, d, l), "win_led_unprovoked": unprov[s],
                   "win_led_unprovoked_share": unprov[s] / w if w > EMPTY_EPS else 0.0}
            if s < NUM_SCRIPTED:
                pw, pd, pl = pfsp[LEAGUE_SLOTS + s]
                row.update(pfsp_wins=pw, pfsp_draws=pd, pfsp_losses=pl)
            rows.append(row)
        return rows

    def bench_snapshot(self, clear: bool = True) -> Dict[str, dict]:
        """Per BENCH_ENTRIES name: {w, d, l, void, n, score, win} from st.bench_wdlv (counts are not decayed, so
        ints), with n = w + d + l, score = (w + d/2)/n and win = w/(n + void); score and win are None with no bout
        behind them. `clear` zeroes the table (the runner calls this at every bench report, plan 5.14)."""
        table = self.st.bench_wdlv
        rows = table.tolist()
        if clear:
            table.zero_()
        out: Dict[str, dict] = {}
        for (name, _, _), (w, d, l, v) in zip(BENCH_ENTRIES, rows):
            w, d, l, v = (int(round(c)) for c in (w, d, l, v))
            n = w + d + l
            out[name] = {"w": w, "d": d, "l": l, "void": v, "n": n,
                         "score": (w + 0.5 * d) / n if n > 0 else None,
                         "win": w / (n + v) if n + v > 0 else None}
        return out


def _score(w: float, d: float, l: float) -> float:
    n = w + d + l
    return (w + 0.5 * d) / n if n > EMPTY_EPS else 0.5


# >>> mjlab part <<<

from mjlab.managers import ManagerTermBase  # noqa: E402

from duck_sumo.v2.perception import camera_truth, percept_v2  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402


class SumoStatsV2(ManagerTermBase):
    """The `sumo_stats` termination term, right after `referee` (plan 5.15). It never ends a bout (it returns its own
    all-False tensor, as the referee does, referee.py:221); it counts the bouts that ended and logs SelfPlay/*.

    mjlab builds class terms once, at manager construction, as `func(cfg=..., env=...)` (manager_base.py:138-139),
    outside the rollout's inference mode, so every buffer is a normal tensor. The termination manager is built after
    the command, action and observation managers (manager_based_rl_env.py:309-322), so the learner's percept already
    exists (CameraPilotCommand creates it, plan 5.5); `percept_v2(env)` would create it otherwise. The term keeps the
    learner's view object (`PerceptV2.views`, fixed for the env's life) and reads only its buffers (`track_valid()`,
    `first_hit_step`), never `view()` / `observe()`: those advance the percept, and in `__call__` the views still
    hold the ending bout's track (duck_sumo/v2/perception.py module docstring, "Advancing"). The in-view truth comes
    from `camera_truth` (current entity data), with v2 perception.in_view's rule (v1 perception.py:94, 113)."""

    def __init__(self, cfg, env):
        st = sumo_state_v2(env)  # first, before super().__init__: the first-creator trap (plan section 3)
        super().__init__(env)
        del cfg  # no params
        self._st = st
        self._robot, self._opponent = env.scene["robot"], env.scene["opponent"]
        joint_ids, _ = self._robot.find_joints(HEAD_YAW_JOINT)
        self._head_yaw = joint_ids[0]
        self._view = percept_v2(env).views[LEARNER_VIEW]  # no advance (class docstring)
        self.core = StatsCore(st, env.device, step_dt=env.step_dt)
        self._never = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # never written
        env._sumo_stats = self

    def __call__(self, env) -> Tensor:
        me, opp = self._robot.data, self._opponent.data
        origins = env.scene.env_origins[:, :2]
        beta_cam, cam_dist = camera_truth(env, LEARNER_VIEW)
        self.core.step(StepInputs(
            p_self=me.root_link_pos_w[:, :2] - origins,
            p_opp=opp.root_link_pos_w[:, :2] - origins,
            v_self_w=me.root_link_lin_vel_w[:, :2],
            v_opp_w=opp.root_link_lin_vel_w[:, :2],
            v_self_b=me.root_link_lin_vel_b[:, :2],
            cmd=env.command_manager.get_command(TWIST_COMMAND),
            head_yaw=me.joint_pos[:, self._head_yaw],
            beta_cam=beta_cam,
            cam_dist=cam_dist,
            track_valid=self._view.track_valid(),
            first_hit_step=self._view.first_hit_step,
        ))
        return self._never

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        """Write SelfPlay/* into env.extras["log"] (fresh tensors: the logger re-reads the dict every step until the
        next reset), then start a new bout for `env_ids` (the referee.py:318-324 pattern). mjlab drops a class
        term's reset return value (termination_manager.py:98-99), so the log is written directly."""
        values = self.core.log_values()
        log = self._env.extras.setdefault("log", {})
        log.update(zip(self.core.keys, values.unbind(0)))
        self.core.reset(env_ids)

    def log_keys(self) -> List[str]:
        return list(self.core.keys)

    def scores(self) -> Dict[str, float]:
        return self.core.scores()

    def table(self) -> List[dict]:
        return self.core.table()

    def bench_snapshot(self, clear: bool = True) -> Dict[str, dict]:
        return self.core.bench_snapshot(clear)
