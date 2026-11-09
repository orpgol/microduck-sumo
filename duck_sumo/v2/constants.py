"""Every number Duck Sumo v2 is built from, in one place (plans/sumo_v2_impl_plan.md section 2).

Pure stdlib on purpose, like the v1 constants (duck_sumo/constants.py:1-6): tests, scripts and the CPU replay
viewer import this without mjlab, torch or microduck_challenges, and it runs on Python 3.9. It re-exports the v1
numbers v2 keeps, so a v2 module's pure part imports only this file and v2.geom (plan ground rule 6).

Steps are control steps of CTRL_DT = 0.02 s. Values marked [g1], [s1], [s2b] or [g3b] are placeholders that the
named GPU smoke step calibrates (plan section 9.3); WP9 writes the measured values here and re-runs s0. Values
marked [s1 measured] were taken from s1's JSON (the comment names the run and the rule); s1 still reports them.

Code tuples (outcome, how, scenario, pilot mode, style, group) are all `range(len(names))`, so every code is a
non-negative index below its table's width (plan ground rule 10). Rows that must not be counted go to an
explicit sink row (PFSP_SINK_ROW), never to a negative index.

Environment variables are only NAMED here (ENV_*). Nothing reads them at import: each one is read once, at cfg
build or in a term's __init__ (duck_sumo.v2.state.sumo_state_v2 reads the bench and eval ones).
"""

from __future__ import annotations

from math import cos, radians

from duck_sumo.constants import (  # noqa: F401  re-exported: the v1 numbers v2 keeps
    ACT_DIM,
    BEARING_NOISE_RAD,
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    COMMAND_DIM,
    CONTACT_WINDOW_STEPS,
    CTRL_DT,
    DETECT_DROPOUT,
    DETECT_LAG_STEPS,
    DETECT_PERIOD_STEPS,
    DIST_NOISE_FRAC,
    EPISODE_S,
    EPISODE_STEPS,
    HIDDEN_DIMS,
    MAX_ACTION_STD,
    NUM_STEPS_PER_ENV,
    OBS_DIM,
    ODOM_DRIFT_M_PER_SQRT_S,
    OUT_DRAW_STALL,
    OUT_DRAW_TIME,
    OUT_LOSS_DOWN,
    OUT_LOSS_OUT,
    OUT_NONE,
    OUT_VOID,
    OUT_WIN_DOWN,
    OUT_WIN_OUT,
    OUTCOME_NAMES,
    PERCEPT_DIM,
    PUSH_SCALE_M,
    RING_RADIUS_M,
    SELFPLAY_DECAY_PER_STEP,
    SETTLE_STEPS,
    SPAWN_Z_RANGE_M,
    STALL_STEPS,
    TRACK_TIMEOUT_STEPS,
    W_PUSH,
    steps,
)

# --- identity, run shape -----------------------------------------------------------------------------------
V2_TASK_ID = "Mjlab-Sumo-V2-MicroDuck"
V2_PLAY_TASK_ID = V2_TASK_ID + "-Play"
V2_EXPERIMENT_NAME = "sumo_v2"          # $SUMO_ROOT/logs/rsl_rl/sumo_v2/<date>_<run>/
V2_RUN_NAME = "v2"
V2_NUM_ENVS = 2048                      # memory: 2048 is the max beside prod Ollama; 1536 is the fallback (G4)
V2_PLAY_NUM_ENVS = 4
V2_MAX_ITERATIONS = 2000
V2_SAVE_INTERVAL = 50                   # = league write interval (drain guarantee, plan 5.8)
V2_EPISODE_S = EPISODE_S                # 20.5 s in train AND play (eval must match training rules)
V2_GAMMA = 0.995
V2_MAX_ACTION_STD = 0.5                 # [g1] 0.35 if VelStand's get-up fails at sigma 0.5 (G1 decision rule)

# --- env vars (read once, at cfg build or term __init__; never at import) ----------------------------------
ENV_ROOT = "SUMO_ROOT"                   # repo root for scripts/docs; unset: the script's own tree
ENV_VELSTAND = "SUMO_V2_VELSTAND"        # default VELSTAND_ONNX_DEFAULT (below)
ENV_ARCHIVE = "SUMO_V2_ARCHIVE"          # os.pathsep list of "tag=run_dir"; default R3/R4/aware1 below
ENV_COLLISION = "SUMO_V2_COLLISION"      # "groundcontact" (default, Arena/tug set) | "allcollisions"
ENV_SOLVER = "SUMO_V2_SOLVER"            # "10/20" (default, tug) | "30/50" (VelStand prod)
ENV_BENCH = "SUMO_V2_BENCH"              # "auto" (on when num_envs >= bench min envs) | "off" | "all" (eval)
ENV_BENCH_MIN_ENVS = "SUMO_V2_BENCH_MIN_ENVS"      # int override of BENCH_MIN_ENVS (s3: 64)
ENV_BENCH_PER_ENTRY = "SUMO_V2_BENCH_PER_ENTRY"    # int override of BENCH_PER_ENTRY (s3: 2)
ENV_BENCH_EVERY = "SUMO_V2_BENCH_EVERY"            # int override of BENCH_REPORT_EVERY (s3: 10)
ENV_BENCH_MIN_N = "SUMO_V2_BENCH_MIN_N"            # int override of BENCH_MIN_N (s3: 1)
ENV_SCENARIO = "SUMO_V2_SCENARIO"        # "" | a SCENARIO_NAMES entry: pins every env, bench envs included (play/eval)
ENV_EVAL = "SUMO_V2_EVAL"                # "1": eval mode: first bouts are counted (envs start at episode 0)
ENV_REPLAY_DIR = "SUMO_V2_REPLAY_DIR"    # play/eval only (turns on the recorder's self-flush); training: <run>/replay
ENV_REPLAY_ENVS = "SUMO_V2_REPLAY_ENVS"  # "0,1,2,3" default; "0-127" ranges; WINS over the cfg's params["env_ids"]
ENV_RECORDER = "SUMO_V2_RECORDER"        # "on" (default) | "off": cfg.recorders = {} (G4 A/B)
ENV_LEARNED_PILOT = "SUMO_V2_LEARNED_OPP_PILOT"  # "camera" (default, spec) | "truth" (fallback, risk 10)
ENV_HEAD_SERVO = "SUMO_V2_HEAD_SERVO"    # "on" (default): head_yaw command = perceived bearing | "off": 0 (5.6)
ENV_BC_MIN_FALLEN = "SUMO_V2_BC_MIN_FALLEN"        # int override of BC_MIN_FALLEN (s3: 16)
ENV_BC_FORCE = "SUMO_V2_BC_FORCE"        # "1": BC every post-freeze update with any fallen frame (s3b)
ENV_PRONE_PROB = "SUMO_V2_PRONE_PROB"    # float, default 0: learner prone spawns via the installed helper (s3b)
ENV_PUSH_MPS = "SUMO_V2_PUSH_MPS"        # float, default 0: interval pushes on the learner (s3b)

# --- rules ---------------------------------------------------------------------------------------------------
CLOSE_DIST_M = 0.30                     # strict <, only while live and armed
CLOSE_ARM_DROP_M = 0.02                 # armed once d >= CLOSE_DIST_M, or d <= (d at the first live step) - this
CLOSE_WINDOW_STEPS = steps(1.5)         # 75
CLOSE_ARM_GRACE_STEPS = steps(0.5)      # ... or once the bout has been live this long (25): a pair that stays inside
                                        # 0.30 m is credited (spec 1), only the start gap itself (a walk-out in the
                                        # first 0.5 s) is not
CONTACT_CREDIT_STEPS = CONTACT_WINDOW_STEPS   # 100 (v1's 2 s credit kept)
PUSH_SPLIT_STEPS = steps(1.0)           # 50: "pushed out" = contact in the last 1 s (spec section 6)
EXIT_FALLEN_STEPS = 10                  # exit label "fallen": raw-fallen for the last 10 steps (not the latch)
FALLEN_TILT_DEG, FALLEN_HEIGHT_M = 40.0, 0.08   # velstand cfg :259, :264-265 (gates and fallen_too_long)
FALLEN_GRAVITY_Z = -cos(radians(FALLEN_TILT_DEG))   # -0.7660: raw fallen when g_z > this, or z < FALLEN_HEIGHT_M
UP_TILT_DEG, UP_HEIGHT_M = 25.0, 0.09   # velstand cfg :276-277 ("recovery complete", tax release, bounty)
UP_GRAVITY_Z = -cos(radians(UP_TILT_DEG))           # -0.9063: raw up when g_z < this and z > UP_HEIGHT_M
FALLEN_HOLD_STEPS, UP_HOLD_STEPS = 15, 25          # v2 choice: stats latch (fallen_*), 0.3 s down / 0.5 s up
TAKEOVER_RELEASE_UP_STEPS = 5           # VelStand hands back after 5 raw-up steps (the 25-step latch is stats only)
# The v1 fighters' crouch gate (user 2026-11-02, F2). R3/R4/aware1 fight in a low crouch (own-policy trunk z p50
# 0.058-0.087 m, mostly under FALLEN_HEIGHT_M), so for an opponent whose network comes from a v1 run (league
# slot_v1) "fallen" is tipped past FALLEN_TILT_DEG, with only a low trunk backstop V1_FALLEN_HEIGHT_M (aware1's
# crouch p5 is 0.050 m), for the takeover start, the stats latch, exit_fallen and the draw_both_down label. The
# latch then clears at tilt < UP_TILT_DEG and z > V1_UP_HEIGHT_M (25 steps), not at VelStand's 0.09 m, which a
# crouching fighter never reaches. The takeover hand-back keeps VelStand's raw up (UP_HEIGHT_M): VelStand stands at
# 0.118 m. Learner, statue and VelStand-bodied opponents keep VelStand's gates.
V1_FALLEN_HEIGHT_M = 0.045
V1_UP_HEIGHT_M = 0.05
# The pin rule (user 2026-11-02, F2; learner only): the bout ends as a draw (OV_DRAW_PIN, paid W_DRAW_V2) once the
# learner's fallen latch has been set with duck-duck contact (the last contact at most PIN_CONTACT_GAP_STEPS ago)
# for PIN_STEPS straight steps, whatever the opponent does. The count restarts when the latch clears or contact is
# absent for more than 0.5 s. The opponent is never pinned: a fallen opponent can still be pushed out.
PIN_STEPS = steps(3.0)                  # 150
PIN_CONTACT_GAP_STEPS = steps(0.5)      # 25
GETUP_STUCK_STEPS = steps(5.0)          # 250: a fall not recovered in 5 s = stuck (stats)
# [s1 measured, kept] s1_2026-11-02_06-59-04 (det / sigma 0.3 / sigma 0.5, 1634 bouts, 0 broken): trunk z p0.1
# 0.024 m (-0.05 is 7.5 cm below it and below the floor), z max p99.9 0.171 m, |v| p99.9 1.60 m/s, |w| p99.9
# 23.0 rad/s, so every limit is >= 2.5 x the largest legitimate value (plan 9.3: >= 2 x p99.9). Valid for the
# default training cfg; re-check with SUMO_V2_PUSH_MPS / PRONE_PROB / allcollisions / 30-50.
BROKEN_Z_LOW_M, BROKEN_Z_HIGH_M = -0.05, 0.60
BROKEN_LIN_VEL_MPS, BROKEN_ANG_VEL_RPS = 5.0, 60.0

# Outcome = what ended the bout; HOW and FALLEN label the exit on two separate axes (spec section 6). draw_pin
# (the pin rule, user 2026-11-02) comes last, so the codes written before it (replay files) keep their meaning.
OV_NONE, OV_WIN, OV_LOSS, OV_DRAW_BOTH_DOWN, OV_DRAW_STALL, OV_DRAW_TIME, OV_VOID, OV_BROKEN, OV_DRAW_PIN = range(9)
OV_NAMES = ("none", "win", "loss", "draw_both_down", "draw_stall", "draw_time", "void", "broken", "draw_pin")
OV_DRAWS = (OV_DRAW_BOTH_DOWN, OV_DRAW_STALL, OV_DRAW_TIME, OV_DRAW_PIN)   # every draw code (W_DRAW_V2, the D column)
# The coarse v1 outcome code (duck_sumo/constants.py:146-148) of each OV_* code; = (0, 1, 3, -1, 6, 5, 7, 0, 6).
# -1: both_down maps to its stall/time code at write time (the referee knows which); broken -> OUT_NONE, so v1
# tooling never counts broken envs; a pin is a stalled bout to v1 tooling. -1 is a sentinel, never an index.
OV_TO_V1 = (OUT_NONE, OUT_WIN_OUT, OUT_LOSS_OUT, -1, OUT_DRAW_STALL, OUT_DRAW_TIME, OUT_VOID, OUT_NONE,
            OUT_DRAW_STALL)
HOW_NONE, HOW_PUSH, HOW_DELAYED, HOW_LED, HOW_SELF = range(5)
HOW_NAMES = ("none", "push", "delayed_push", "led", "self")
# push: contact < 1 s before the exit; delayed: contact 1-2 s; led: no contact in 2 s but the close gate held;
# self: neither (voids, and losses walked out alone)

# --- start scenarios -----------------------------------------------------------------------------------------
SCEN_STD, SCEN_OPP_FIRST, SCEN_LEARNER_FIRST, SCEN_WIDE, SCEN_BACK_EDGE, SCEN_SIDE_ON, SCEN_STILL = range(7)
SCENARIO_NAMES = ("standard", "opp_first", "learner_first", "wide", "back_edge", "side_on", "still")
SCENARIO_PROBS = (0.30, 0.20, 0.10, 0.15, 0.10, 0.10, 0.05)
START_SEP_M, START_SEP_JITTER_M, START_MID_JITTER_M, START_YAW_ERR_DEG = 0.30, 0.01, 0.02, 10.0
LEAD_STEPS = (10, 50)                   # 0.2-1.0 s head start of the first mover
START_JITTER_STEPS = (0, 5)             # per duck, every scenario ("random start delay", spec 3: 0-0.1 s)
WIDE_SEP_M, WIDE_CENTRE_LIMIT_M, WIDE_YAW_ERR_DEG = (0.35, 0.60), 0.42, 20.0
EDGE_R_M, EDGE_YAW_ERR_DEG, EDGE_OPP_SEP_M, EDGE_OPP_YAW_ERR_DEG = (0.33, 0.40), 15.0, (0.25, 0.35), 10.0
SIDE_SEP_M, SIDE_YAW_OFF_DEG = (0.30, 0.45), (50.0, 180.0)
# opp_edge (stalling-fix tests; a change to the approved design that needs the user's yes; experiment.py
# SUMO_V2_X_OEDGE_*): a TRAINING-ONLY start, the mirror of back_edge. The opponent stands at r_o ~ U(r_lo(it), r_hi)
# facing the learner +-10 deg; the learner stands U(0.26, 0.32) m further in on that radius, facing outward (towards
# it) +-15 deg. Its code comes after the seven approved scenarios: SCENARIO_NAMES keeps 7 entries (the critic's
# scenario one-hot, referee.bout_obs, stays 7 wide, so BOUT_OBS_DIM stays 38 and run-A checkpoints load; code 7 reads
# an all-zero row there), and SCENARIO_LABELS names every code for logs, stats, replays and the eval pin. It is drawn
# only when SUMO_V2_X_OEDGE_PROB > 0; its opponent is always a VelStand body (opponent.resolve_draw).
SCEN_OPP_EDGE = len(SCENARIO_NAMES)     # 7
SCENARIO_LABELS = SCENARIO_NAMES + ("opp_edge",)
OEDGE_R_M = (0.33, 0.33, 0.40)          # default (r_lo at it 0, r_lo after the anneal, r_hi) = EDGE_R_M, no anneal
OEDGE_R_LIMITS_M = (0.15, 0.42)         # any r_lo / r_hi: the opponent stays inside WIDE_CENTRE_LIMIT_M
OEDGE_SEP_M, OEDGE_YAW_ERR_DEG, OEDGE_OPP_YAW_ERR_DEG = (0.26, 0.32), 15.0, 10.0
HOLD_FOREVER = 2**31 - 1                # release step of a statue (int32 max)
# The start line (user 2026-11-02, F1): a duck waiting for its release (and the statue, all bout) runs VelStand at a
# zero walk command, balancing in place: its 61-number input with the twist (BC_TWIST_SLICE, 48:51) and the head-yaw
# command (column 53: head_pose = neck_pitch, head_pitch, head_yaw, head_roll at 51:55) zeroed. A joint hold at HOME
# tipped every duck over in about 1.1 s in sim.
HEAD_YAW_CMD_COL = 53

# --- camera, perception v2 ----------------------------------------------------------------------------------
BURST_RATE_HZ, BURST_STEPS = 0.05, (50, 100)          # dropout bursts of 1-2 s, ~1 per 20 s per duck
RANGE_RATE_CLIP_MPS, BEARING_RATE_CLIP_RPS = 1.5, 3.0
PERCEPT_V2_DIM = 10                     # v1's 8 + range rate + bearing rate
V2_OBS_DIM = OBS_DIM + PERCEPT_V2_DIM   # 71
# Frozen normalizer stats for actor columns 61..70 (frozen for the whole run, actor.py). [s1 measured]
# s1_2026-11-02_22-42-21 (after F1/F2), the sigma 0.3 run (= INIT_ACTION_STD), mean/std over live learner steps
# (round 1, s1_2026-11-02_06-59-04, differed by <= 0.16 prior stds in any mean, <= 7 % in any std). The aware1
# priors they replace mis-scaled column 5 (r/R: std 0.105 vs 0.24, mean off by 2.75 prior stds) and column 8
# (0.15 vs 0.08). Adding the it-0 recent group moves them <= 7 % in std (diag nrm probe), below seed noise. May be
# re-measured after F1/F2 (start holds, v1 takeover gate): they change the valid share (col 0) and the down share.
PERCEPT_V2_NORM_MEAN = (0.5926, -0.0252, 0.5491, 0.1145, 0.2100, 0.4326, 0.0225, 0.2905, -0.0182, -0.0110)
PERCEPT_V2_NORM_STD = (0.4913, 0.2673, 0.4680, 0.1165, 0.2612, 0.2395, 0.6420, 0.7092, 0.0796, 0.4280)
# Honest camera: no detection lands while the viewer's trunk is tilted past this (perception._ViewV2, hit test and
# the start detection). 40 deg = VelStand's fallen gate (FALLEN_TILT_DEG): a duck lying down sees the floor.
CAM_MAX_TILT_DEG = FALLEN_TILT_DEG
CAM_UPRIGHT_GRAVITY_Z = -cos(radians(CAM_MAX_TILT_DEG))   # -0.7660: the camera sees only while g_z < this

# --- pilots and styles --------------------------------------------------------------------------------------
# VelStand's trained ranges (velocity cfg :648-650); every v2 command is clamped to these. A 0.30 vx cap from the
# first G1 run was reverted: its "falls 42 % at 0.4" were walkers leaving that run's 1.5 m floor; the G1 re-check on
# the +-5.5 m floor (2026-11-02, g1_2026-11-02_06-09-01.json) had 0/456 walking falls, vx 0.4 included.
TWIST_LIMITS = (0.4, 0.3, 1.0)
# The G1 harness's floor half extent (getup_gate.getup_gate_scene): v1's +-1.5 m tiles plus a frame of <= 2 m tiles
# (the tug's D18) out to +-5.5 m, past every gate family's reach (commanded speed x the 12.5 s run: 5.0 m at vx 0.4;
# VelStand walks slower than commanded). smoke_v2 s1 refuses a G1 JSON that ran on a smaller floor.
G1_FLOOR_HALF_EXTENT_M = 5.5
# learner camera pilot: speed U(0.25, 0.40), <= TWIST_LIMITS[0] (G1 re-check: VelStand walks 0.07 / 0.12 / 0.19 m/s
# at 0.2 / 0.3 / 0.4)
CAM_SPEED_RANGE, CAM_GAIN_RANGE, CAM_MIN_COS = (0.25, 0.40), (1.5, 2.5), 0.25
SEARCH_YAW_RATE = 0.8                   # signed per env; VelStand barely turns below 0.6 (velstand_policy.md:161-168)
# Learner camera-pilot modes, drawn per bout (plan 5.6). All steer from the perceived bearing/range/range rate.
PILOT_CHARGER, PILOT_CIRCLER, PILOT_SIDESTEP, PILOT_RETREAT = range(4)
PILOT_NAMES = ("charger", "circler", "sidestepper", "retreater")
PILOT_PROBS = (0.55, 0.15, 0.20, 0.10)
DODGE_GAP_M, DODGE_CLOSING_MPS, DODGE_HOLD_STEPS = 0.25, -0.10, 30   # trigger: perceived d < 0.25, range rate < -0.10
# DODGE_CLOSING_MPS is a RELATIVE closing speed: G1 measured VelStand at 0.07-0.19 m/s for 0.2-0.4 commands, so a
# head-on approach (the sidestepper pursues until it triggers) closes at about 0.18-0.38 m/s; a learner walking
# alone into a still opponent triggers only in the upper speed range.
DODGE_VY, RETREAT_VX, RETREAT_MAX_R_M = 0.30, -0.20, 0.30            # retreat only with room behind (r_hat < 0.30)
ENGAGE_D0_M, ENGAGE_SPAN_M = 0.15, 0.25 # linear tracking weight x clamp((d_perceived - 0.15)/0.25, 0, 1)
HEAD_SERVO_LIMIT_RAD, HEAD_SERVO_RATE_RPS = 1.2, 3.0  # head_yaw command; VelStand tracks +-1.40 (velocity cfg :815-827)
AGGR_SPEED = (0.25, 0.15)               # v = 0.25 + 0.15 a (<= 0.40 = TWIST_LIMITS[0]; plans/sumo_designs.md:95)
AGGR_GAIN = (1.0, 2.0)                  # k = 1.0 + 2.0 a (plans/sumo_designs.md:95)
STYLE_CHARGER, STYLE_FLANKER, STYLE_CIRCLER, STYLE_MATADOR, STYLE_FEINTER, STYLE_BACKPEDAL, STYLE_STANDER, \
    STYLE_WANDER, STYLE_LEARNED, STYLE_STATUE = range(10)
STYLE_NAMES = ("charger", "flanker", "circler", "matador", "feinter", "backpedal", "stander", "wander",
               "learned", "statue")
NUM_SCRIPTED = 8                        # the first 8 styles are scripted (VelStand body); learned, statue are not
STYLE_PROBS = (0.20, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.05)   # over the scripted styles, before PFSP
BETA_GO_DEG, BETA_HOLD_DEG = (25.0, 45.0), (15.0, 25.0)
FLANK_OFFSET_DEG, FLANK_UNTIL_M = 15.0, 0.20
CIRCLE_VY, CIRCLE_WITHIN_M = 0.15, 0.20
MATADOR_EDGE_M, MATADOR_GAP_M, MATADOR_VY = 0.35, 0.25, 0.30
FEINT_GO_S, FEINT_STOP_S = (1.0, 3.0), (0.5, 1.5)
BACKPEDAL_VX, BACKPEDAL_EDGE_M = -0.30, 0.35
WANDER_PERIOD_S, WANDER_EDGE_M = (2.0, 4.0), 0.35
EDGE_AVOID_M = 0.38                     # TRUE radius: every scripted style but the charger drops its outward
                                        # command component and turns to the centre past this (plan 5.7)

# --- league ----------------------------------------------------------------------------------------------
LEAGUE_SLOTS = 32
SLOT_VELSTAND, SLOT_HOF_R4, SLOT_HOF_AWARE, SLOT_BENCH_PUSHER = 0, 1, 2, 3
SLOTS_RUN_BEST = (4, 5)                 # double-buffered
SLOTS_RECENT = tuple(range(6, 12))      # 6 physical, RECENT_SAMPLEABLE newest sampleable, 1 retiring
RECENT_SAMPLEABLE = 5
HISTORY_BANKS = (tuple(range(12, 22)), tuple(range(22, 32)))
# Group codes are all >= 0 (rule 10). Only the first NUM_SAMPLED_GROUPS are drawn; bench and still are pinned.
GROUP_SCRIPTED, GROUP_HISTORY, GROUP_RECENT, GROUP_HOF, GROUP_BENCH, GROUP_STILL = range(6)
NUM_GROUP_CODES, NUM_SAMPLED_GROUPS = 6, 4
GROUP_NAMES = ("scripted", "history", "recent", "hof", "bench", "still")
GROUP_PROBS = (0.25, 0.35, 0.30, 0.10)  # over the 4 sampled groups
PFSP_POWER, PFSP_FLOOR, PFSP_PRIOR_A = 1.5, 0.05, 10.0   # smooth prior, no hard min-N switch (plan 5.8)
PFSP_ROWS = LEAGUE_SLOTS + NUM_SCRIPTED + 1             # 0..31 slots, 32..39 scripted styles, 40 = sink
PFSP_SINK_ROW = PFSP_ROWS - 1           # bench, still, forced back-edge chargers, unscored bouts
HISTORY_QUOTA = (("r3", 1), ("r4", 3), ("aware1", 3), ("self", 3))   # 10 = one bank
HISTORY_MIN_IT = 50                     # model_0 is a walker or an init copy: never in the archive
SELF_EXCLUDE_NEWEST_ITERS = 250         # this run's newest 250 its are "recent", not "history"
ERA_EDGES = {"r3": (50, 250, 500), "r4": (50, 350, 850, 1400, 1900), "aware1": (50, 700, 1350, 2050)}
V1_LOGS = "~/Developer/microduck_sumo/logs/rsl_rl"     # the v1 tree, absolute, whatever D5 decides
R3_RUN = V1_LOGS + "/sumo/2026-10-31_19-48-43_r3_warmup_lr"
R4_RUN = V1_LOGS + "/sumo/2026-10-31_20-41-38_r4_fixes"
AWARE1_RUN = V1_LOGS + "/sumo_aware/2026-10-31_23-16-50_aware1"
# [s2b measured] the R4 / aware1 checkpoints the VelStand init scores lowest against (G2b, s2b_2026-11-02_22-54,
# 64 deterministic bouts each): r4 it1400 0.391 among the candidates (it350 0.467, it850 0.437, it1850 0.445;
# it250 0.367 is BENCH_PUSHER_IT, run for reference only, never a HOF pick); aware1 it1999 0.453 (it700 0.484,
# it1500 0.469; mostly draws, within noise). it1999 is aware1's final save.
HOF_R4_IT, HOF_AWARE_IT = 1400, 1999
BENCH_PUSHER_IT = 250                   # R4 while it was still a pusher (half its wins ring-outs)
ACT_CHUNK_SLOTS = 8                     # pool forward in chunks of 8 slots (VRAM, risk 8)
MANIFEST_FMT = "pool_it{it}.json"       # <run>/pool/
VELSTAND_NAME = "velstand_v8"
# VelStand v8 (Hub pollen-robotics/microduck-policies tag v8): pool slot 0, the BC teacher and the learner init.
# ENV_VELSTAND overrides it (velstand.velstand_path, opponent.velstand_onnx_path).
VELSTAND_ONNX_DEFAULT = "~/Developer/microduck_sims/official/microduck-policies/velstand.onnx"

# --- benchmark: in-run trend slice + post-run deterministic sweep ------------------------------------------
BENCH_MIN_ENVS, BENCH_PER_ENTRY = 512, 16          # 8 entries x 16 = the LAST 128 env ids
BENCH_ENTRIES = (                                   # (name, style, slot); r4/aware1 names follow HOF_*_IT
    ("charger", STYLE_CHARGER, SLOT_VELSTAND), ("stander", STYLE_STANDER, SLOT_VELSTAND),
    ("matador", STYLE_MATADOR, SLOT_VELSTAND), ("circler", STYLE_CIRCLER, SLOT_VELSTAND),
    ("r4_pusher", STYLE_LEARNED, SLOT_BENCH_PUSHER), ("r4_hof", STYLE_LEARNED, SLOT_HOF_R4),
    ("aware1_hof", STYLE_LEARNED, SLOT_HOF_AWARE), ("statue", STYLE_STATUE, SLOT_VELSTAND))
BENCH_SPEED, BENCH_GAIN = 0.35, 2.0
BENCH_REPORT_EVERY, BENCH_MIN_N, BENCH_LB_Z = 100, 16, 1.645   # promotion needs LB(5 % one-sided) > incumbent
BENCH_LOG, EVAL_BENCH_LOG = "bench.jsonl", "eval_bench.jsonl"
EVAL_EVERY, EVAL_BOUTS_PER_ENTRY, EVAL_SEED = 100, 64, 0       # deterministic sweep after run A (plan 5.13)

# --- learner and get-up anchor -------------------------------------------------------------------------------
INIT_ACTION_STD = 0.3                   # <= V2_MAX_ACTION_STD; velstand.onnx has no std
NORMALIZER_EPS = 1e-2                   # rsl_rl normalization.py:18
BC_TILT_DEG, BC_ANCHOR_TILT_DEG = 35.0, 25.0     # distill.py:69 (expert gate), :81 (anchor gate); velstand cfg :294
# BC_TRUST_COEF 10 (plan: 1.0): WP5 measured that one BC pass at 1.0 leaves 20-46 % of the no-trust upright drift
# (student = perturbed teacher; 60-73 % with random nets) and 1-10 % at 10, the plan's "<= 10 %" (9.1). G3b still
# verifies it on the GPU (bc_upright_delta bound, probe model_20 vs model_65); its fallback lowers BC_LR to 1e-4.
BC_COEF, BC_TRUST_COEF, BC_LR, BC_EPOCHS, BC_MINI_BATCHES = 1.0, 10.0, 3e-4, 5, 4   # distill.py:67-72
BC_MIN_FALLEN, BC_MIN_MINIBATCH, BC_UPRIGHT_SAMPLE = 64, 512, 8192   # distill.py:72-73; upright frames per pass
BC_TWIST_SLICE = (48, 51)               # teacher input: twist zeroed only (distill.py:75, 101-104)
# [g1] Learner command pause while down (plans/sumo_v2_g1_calibration.md). Its first-G1 premise ("VelStand gets up
# only at a zero walk command") was a floor-edge artifact: the G1 re-check kicked ducks walking at 0.30 and 22/22 rose
# with the command kept, 21/21 with it paused. Kept anyway: the student's input then matches the BC teacher's (twist
# zeroed) on fallen frames, it mirrors the opponent takeover, and a real controller stops walking a fallen duck.
# The learner's twist and head-yaw commands are zero from a frame with the TRUE tilt > CMD_PAUSE_TILT_DEG until
# CMD_RESUME_UP_STEPS consecutive raw-up steps (the referee's up_held_self), camera_pilot.update_cmd_pause.
CMD_PAUSE_TILT_DEG = BC_TILT_DEG        # 35: VelStand's expert gate (distill.py:69), the BC teacher's twist gate
CMD_PAUSE_GRAVITY_Z = -cos(radians(CMD_PAUSE_TILT_DEG))   # -0.8192: paused when projected gravity z > this
CMD_RESUME_UP_STEPS = TAKEOVER_RELEASE_UP_STEPS           # 5: the opponent takeover's hand-back hysteresis
# [g3b measured] rad^2: MSE of the student's upright mean action across one BC pass. G3b (256 envs x 66 its, 50 %
# prone + pushes, forced BC): p99 5.3e-4 / 8.9e-4 (max 6.5e-4 / 1.3e-3) in two runs (s3b 2026-11-02 23:10, 23:44),
# while the probe at it 65 vs it 20 showed no harm (walking error 0.204 vs 0.210, 0 walking falls, every prone family
# 100 %). Bound = the larger p99, rounded up; run A reports > this for 10 consecutive its (plan 9.4).
BC_UPRIGHT_DELTA_MAX = 1e-3

# --- rewards ----------------------------------------------------------------------------------------------------
# [s1 measured, kept] +-45 per event (user-approved). The rule (v1 constants.py:107, plan 9.3) is a FLOOR:
# W*CTRL_DT >= 3*dense_pos/(1-gamma), rounded up to 250. s1_2026-11-02_06-59-04: det dense_pos 0.0489/step (the
# largest of the three runs; sigma 0.3: 0.0433, sigma 0.5: 0.0317) -> floor 1467 (rounded up 1500), so 2250 has a
# 53 % margin for the dense terms PPO will raise (track/in_view sit far below their per-step max at it 0). Ending a
# bout also forgoes the dense continuation V = dense_pos/(1-gamma) = 9.78, so per event a win nets +35.2 and a loss
# -54.8 (at 1500: +20.2 / -39.8, a stronger loss aversion, plan risk 4). May be re-measured after F1/F2.
W_WIN_V2 = 2250.0
W_LOSS_V2 = -W_WIN_V2
W_DRAW_V2 = -W_WIN_V2 / 4               # keeps v1's draw:win ratio (-250:1000, constants.py:107-109; decision (k))
W_OUTCOME_CLAMP = (1000.0, 3000.0)      # s1 rule result is clamped here; hitting 3000 is reported (D4)
W_FALLEN_TAX = -0.5                     # per s while the tax is armed (velstand cfg :546-562, ramp target), from it 0
FALLEN_PENALTY_SCALE = 0.1              # smoothness/impact penalties x0.1 while raw fallen (velstand cfg :298,
                                        # :484-494)
ACTION_RATE_STAGES = ((0, -0.1), (500 * NUM_STEPS_PER_ENV, -0.2), (750 * NUM_STEPS_PER_ENV, -0.3))  # cap -0.3
HEAD_BIAS_STAGES = ((0, 0.0), (600 * NUM_STEPS_PER_ENV, 1.0))                                       # cap 1.0 (D3)
W_IN_VIEW = 0.25                        # <= 5 per 20 s bout vs +45 for a win
W_HEAD_TRACK_V2 = 0.5                   # head_pose_tracking on neck_pitch/head_pitch/head_roll only
W_HEAD_YAW_LIMIT, HEAD_YAW_SOFT_LIMIT_RAD = 0.0, 1.57   # off by default (risk 7 knob)

# --- stats --------------------------------------------------------------------------------------------------
EDGE_STAT_R_M, ESCAPE_R_M, THREAT_GAP_M = 0.40, 0.30, 0.30
# Stats only (no reward, no referee). Each [s1 measured] value comes from s1_2026-11-02_06-59-04 and may be
# re-measured after F1/F2 (start holds, v1 takeover gate), which change who touches whom and how.
# [s1 measured] max(p10 of the trunk gap at first contact + 0.02, 0.12): s1_2026-11-02_22-42-21 (after F1/F2) 0.126
# at sigma 0.3 (det 0.129, sigma 0.5 0.142; round 1 gave 0.138-0.146).
NEAR_MISS_D_M, NEAR_MISS_CLEAR_M = 0.13, 0.25
# [s1 measured] the OPPONENT's own speed toward the learner, p25 over the 0.5 s before first contacts, reweighted to
# GROUP_PROBS: s1's raw p25 (0.087-0.096) over-sampled the v1 lungers (history p25 0.21-0.23 vs scripted 0.03-0.05)
# and had no recent group; with recent = the charger law (styles.py) the training mix gives 0.073-0.075 (90 % CI
# 0.066-0.089; diag verdict on F3/NEAR_MISS). s1 now reports the GROUP_PROBS-weighted p25 itself, with the real
# recent group: s1_2026-11-02_22-42-21 (after F1/F2) 0.068 / 0.063 / 0.062 (det / sigma 0.3 / sigma 0.5).
NEAR_MISS_CLOSING_MPS = 0.065
NEAR_MISS_QUIET_STEPS, NEAR_MISS_LATERAL_M, NM_OUT_WINDOW_STEPS = 25, 0.03, steps(1.5)
MOVE_EMA_STEPS = 25                     # 0.5 s EMA of body-frame velocity for the movement stats
# [s1 measured] on the EMA, aiming at plan 9.3's <= 2 % false positives on straight-walk frames of the stats' own
# frame set (stats.py `active`: live, released, up, command not paused; command vy = 0, no dodge, true gap > 0.5 m),
# det: s1's det p98 |vy_ema| 0.070 / p2 vx_ema -0.093 give 1.5 % / 2.2 % there pooled over 3 seeds x 64 envs x ALL
# 2600 steps (CPU probe, n 4389; 0.05 / -0.05 gave 5.3 % / 3.6 %). Over s1's own 1300-step window the same probe
# reads 1.6 / 1.4 / 3.3 % (vy) and 0.0 / 10.1 / 3.0 % (vx) per seed, about 2.1 % / 4.8 % pooled: the backing tail
# is a few envs' uncommanded drift, so one run's rate is noisy and s1 reports it as INFO (plan 9.3), never gates it.
# Stochastic learners (sigma 0.3-0.5) read 30-40 % either way: these shares are noise early. Kept after
# s1_2026-11-02_22-42-21 (det: vy 2.5 % / vx 0.6 % over 707 frames, inside the per-seed spread above).
SIDESTEP_VY_MPS, BACKING_VX_MPS = 0.07, -0.10
KAMIKAZE_R_M, KAMIKAZE_VR_MPS = 0.45, 0.05
UNPROVOKED_APPROACH_MPS = 0.03          # learner speed toward the opponent below this over the close window
BLIND_CLOSE_D_M, BLIND_HEAD_YAW_RAD = 0.6, 0.3
FREE_WALK_D_M, FREE_WALK_QUIET_STEPS = 0.5, 50          # "non-engaged" frames for walk/track_err_free
TAKEOVER_WIN_WINDOW_STEPS = steps(1.0)

# --- replay ---------------------------------------------------------------------------------------------------
REPLAY_DIRNAME, REPLAY_ENV_IDS, REPLAY_CAPACITY = "replay", (0, 1, 2, 3), 2 * NUM_STEPS_PER_ENV   # 48 rows
REPLAY_KEEP_BOUTS, REPLAY_MAX_MB, REPLAY_PORT = 300, 256, 8085
FLAG_CONTACT, FLAG_FALLEN_SELF, FLAG_FALLEN_OPP, FLAG_TAKEOVER = 1, 2, 4, 8
FLAG_IN_VIEW, FLAG_TRACK_VALID, FLAG_HELD_SELF, FLAG_HELD_OPP = 16, 32, 64, 128
REPLAY_LABELS = ("iteration", "outcome_v2", "exit_how", "exit_fallen", "scenario", "group", "style", "pilot_mode",
                 "slot", "slot_iter", "slot_gen", "bout_step", "first_bout", "tainted", "falls_self", "falls_opp",
                 "getups_self", "getups_opp", "takeovers", "near_misses", "nm_before_exit", "bench_entry",
                 "aggr_milli", "release_self", "release_opp", "opp_v1")   # opp_v1: the crouch gate applied (F2)
