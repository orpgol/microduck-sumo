"""Every number the sumo MVP ('fast' design, plans/sumo_designs.md) is built from, in one place.

Pure stdlib on purpose: tests and scripts import this without mjlab, torch or microduck_challenges
(importing microduck_challenges builds all six challenge configs). Steps are control steps of
CTRL_DT = 0.02 s (4 x 5 ms physics substeps). Placeholders calibrated by smoke test S4 are marked [S4].
"""

import math
import os
from pathlib import Path

# --- Task, run, logs -------------------------------------------------------------------------
TASK_ID = "Mjlab-Sumo-MicroDuck"
PLAY_TASK_ID = TASK_ID + "-Play"     # alias whose train and play cfgs are both the play cfg (viewer)
EXPERIMENT_NAME = "sumo"            # logs/rsl_rl/sumo/<date>_<run_name>/ under the launch dir
RUN_NAME = "sumo"
NUM_ENVS = 1024                     # the only size that always fits beside production Ollama
PLAY_NUM_ENVS = 4
MAX_ITERATIONS = 1000
NUM_STEPS_PER_ENV = 24              # = tug_of_war.env.NUM_STEPS_PER_ENV; iteration = common_step_counter // this

# --- Sim (inherited from the tug unless stated) ------------------------------------------------
PHYSICS_DT = 0.005
DECIMATION = 4
CTRL_DT = PHYSICS_DT * DECIMATION   # 0.02 s
JACOBIAN = "dense"                  # cfg.sim.mujoco.jacobian: sparse zeroes qfrc_constraint BAM reads (mjwarp #1500)
MAX_DENSE_NV = 60                   # dense is supported up to nv 60; two standard ducks = nv 40
NCONMAX = 200                       # [S4] drop to 100 only if peak contacts/world <= 60
NJMAX = 1500


def steps(seconds: float) -> int:
    """Whole control steps in `seconds`."""
    return round(seconds / CTRL_DT)


# --- Ring and floor ----------------------------------------------------------------------------
RING_RADIUS_M = 0.50                # trunk xy radius > this (from the env origin, 0) = out
RING_INNER_RADIUS_M = 0.45          # visual inner disk only (5 cm border counts as inside)
RING_DISK_HALF_HEIGHT_M = 0.0005
RING_GEOM_GROUP = 2                 # visual: contype = conaffinity = 0
START_MARK_X_M = 0.15               # visual start marks at x = +-0.15
FLOOR_HALF_EXTENT_M = 1.5           # tug `tiles([("floor", (0,0,-FLOOR_HALF_THICK_M), (1.5,1.5,FLOOR_HALF_THICK_M))])`
FLOOR_HALF_THICK_M = 0.025          # -> four 1.5 m tiles (<= TILE_M 2.0, D18), top face at z = 0
FLOOR_BODY = "terrain"              # feet_ground_contact's secondary body; must keep this name

# --- Bout timing -------------------------------------------------------------------------------
SETTLE_S = 0.5
SETTLE_STEPS = steps(SETTLE_S)      # 25: pilots command zero, no outcome can fire
BOUT_S = 20.0                       # training
PLAY_BOUT_S = 45.0                  # viewer / play cfg (Arena length)
EPISODE_S = SETTLE_S + BOUT_S       # cfg.episode_length_s = 20.5 -> 1025 steps
PLAY_EPISODE_S = SETTLE_S + PLAY_BOUT_S   # 45.5 -> 2275 steps
EPISODE_STEPS = steps(EPISODE_S)
IS_FINITE_HORIZON = True            # time-up is terminal (draw), not bootstrapped

# --- Down rule (each duck), held DOWN_HOLD_STEPS straight steps ---------------------------------
DOWN_GRAVITY_Z = -0.5               # projected gravity z above this = tilt > 60 deg (= tug FALL_GRAVITY_Z)
DOWN_HEIGHT_M = 0.05                # [S4] trunk z below this = down (backstop; non-foot contact is primary)
DOWN_HOLD_S = 0.3
DOWN_HOLD_STEPS = steps(DOWN_HOLD_S)   # 15
FEET_BODIES = ("ankle_left", "ankle_right")   # = tug_of_war.rewards.FEET: only bodies allowed on the floor

# --- Outcome rules -----------------------------------------------------------------------------
CONTACT_WINDOW_S = 2.0              # [S4] opponent out/down counts as a WIN only with duck contact this recent
CONTACT_WINDOW_STEPS = steps(CONTACT_WINDOW_S)   # 100
STALL_S = 10.0                      # [S4] no duck-to-duck contact this long = draw (stall)
STALL_STEPS = steps(STALL_S)        # 500

# --- Spawn (reset_root_state_uniform ranges; env origin is 0) -----------------------------------
SPAWN_X_RANGE_M = (0.13, 0.17)      # |x|: learner at -x facing +x, opponent at +x facing -x
SPAWN_Y_RANGE_M = (-0.05, 0.05)
SPAWN_Z_RANGE_M = (0.12, 0.13)
SPAWN_YAW_DEG = 25.0                # learner yaw +-25 deg, opponent pi +- 25 deg
SPAWN_YAW_RAD = math.radians(SPAWN_YAW_DEG)
JOINT_PERTURBATION_RAD = 0.01

# --- Pilot (identical law for both ducks: twist = [vx, 0, wz] toward the other trunk) -----------
PILOT_SPEED_RANGE = (0.30, 0.50)    # v per bout (m/s command; walker reaches ~0.45 of it)
PILOT_GAIN_RANGE = (1.5, 2.5)       # k per bout, around the Arena's steering gain 2.0
PILOT_MAX_YAW_RATE = 1.0            # |wz| clamp (Arena max_yaw_rate)
PILOT_MIN_COS = 0.25                # vx = v * clamp(cos(beta), PILOT_MIN_COS, 1)
PILOT_RESAMPLE_S = (60.0, 60.0)     # > any bout: one draw per bout (at reset)
STAND_PROB_EARLY = 0.15             # opponent "stand" (zero twist) probability before STAND_SWITCH_ITER
STAND_PROB_LATE = 0.05
STAND_SWITCH_ITER = 200

# --- Self-play pool ----------------------------------------------------------------------------
POOL_SIZE = 8                       # P
SLOT_ANCHOR_WALKER = 0              # walker.onnx (the learner at iteration 0)
SLOT_ANCHOR_MINE = 1                # walk-4096-v1 if load_actor accepts it, else walker
RING_SLOTS = tuple(range(2, POOL_SIZE))   # 2..7: learner snapshots, oldest overwritten; slot 2 seeded = walker
SLOT_PROBS = (0.10, 0.10, 0.80)     # (anchor_walker, anchor_mine, uniform over filled ring slots)
SNAPSHOT_INTERVAL = 50              # = RL_CFG.save_interval; SumoRunner.save() snapshots on every save
OBS_DIM = 61                        # actor contract, both ducks
ACT_DIM = 14
HIDDEN_DIMS = (512, 256, 128)       # all microduck actors; pool stacks W0[P,512,61] .. W3[P,14,128]
COMMAND_DIM = 13                    # twist(3) + head_pose(4) + body_pose(6); opponent gets zeros in 3:13
POOL_DIRNAME = "pool"               # <run_dir>/pool/pool_it{N}.pt
POOL_FILE_FMT = "pool_it{it}.pt"
SELFPLAY_TABLE = "selfplay_table.json"
WALK_4096_ONNX = Path(os.environ.get(
    "SUMO_ANCHOR_MINE_ONNX", "~/Developer/microduck_policies/walk-4096-v1/policy.onnx")).expanduser()
# walker.onnx path comes from microduck_challenges.sock_heist_6m.walker.WALKER (imported in opponent.py).

# --- Rewards (engine pays w * raw * CTRL_DT per step) -------------------------------------------
W_WIN = 1000.0                      # +20 per event; rule: W_WIN*CTRL_DT >= 3*dense_pos_per_step/(1-gamma) [S4]
W_LOSS = -1000.0
W_DRAW = -250.0                     # time-up or stall, not charged on an env's truncated first bout
W_PUSH = 10.0                       # potential dPhi/dt, Phi = (r_opp - r_self) / PUSH_SCALE_M
PUSH_SCALE_M = RING_RADIUS_M
W_TRACK_LIN = 1.0                   # tug 3.0: a clinch stalls forward speed
W_TRACK_ANG = 1.0                   # tug 2.0
W_UPRIGHT = 1.0
W_POSE = 0.5                        # tug 1.0
W_AIR_TIME = 0.5                    # tug 1.0
W_HEAD_POSE_TRACKING = 0.5          # tug 2.0
# Unchanged from the tug (not re-set): foot_slip -0.1, body_ang_vel -0.05, angular_momentum -0.02,
# self_collisions -1, dof_pos_limits -1, action_rate_l2 -0.1 + curriculum, head_pose_bias curriculum.
GAMMA = 0.99

# --- PPO warm start (R1: one update at lr 1e-3 against the fresh critic tipped the walker over) ----
ACTOR_FREEZE_ITERS = 25             # PPO trains only the critic for the run's first iterations
CRITIC_WARMUP_LR = 1.0e-3           # held fixed through the freeze (R2: the adaptive schedule drifted to 1e-2)
LEARNING_RATE = 1.0e-4              # tug 1e-3; set at the unfreeze, then the adaptive schedule takes over
MAX_ACTION_STD = 0.5                # rad, clamped after every update (R3 drifted 0.3 -> 1.57: training flailed)
ENTROPY_COEF = 0.005                # tug 0.01

# --- Opponent perception (perception.py): what the real duck could sense ------------------------
# The head camera's duck detector gives direction (and distance from the box size) at 2 Hz, 26-58 ms
# late (npu-bringup.md); most ducks have no ToF fitted, and nothing senses the ring but odometry.
CAM_HFOV_DEG = 60.0                 # assumed: IMX219 stock lens ~62 deg; the beta board's GC2093 is unknown
CAM_MAX_RANGE_M = 1.5               # beyond this the detector box is too small to trust
DETECT_PERIOD_STEPS = 25            # 2 Hz detector, each env on its own random phase
DETECT_LAG_STEPS = (1, 3)           # capture + 26-58 ms inference = 1-3 control steps
DETECT_DROPOUT = 0.1                # missed detections per frame
BEARING_NOISE_RAD = math.radians(2.0)
DIST_NOISE_FRAC = 0.10              # distance from the box size: 10 % multiplicative noise
TRACK_TIMEOUT_STEPS = 50            # 1 s without a detection: the track is dropped (valid = 0)
ODOM_DRIFT_M_PER_SQRT_S = 0.02      # dead reckoning from the start mark: ~9 cm after a 20 s bout
PERCEPT_DIM = 8                     # valid, sin/cos bearing, distance, age, own r/R, sin/cos to centre

# --- Critic normalisers and metrics -------------------------------------------------------------
CONTACT_STEPS_NORM = 500.0          # sumo_state: steps since contact / this
SELFPLAY_HALF_LIFE_ITERS = 25       # decayed outcome counters in SelfPlay/*
SELFPLAY_DECAY_PER_STEP = 0.5 ** (1.0 / (SELFPLAY_HALF_LIFE_ITERS * NUM_STEPS_PER_ENV))

# Outcome codes (int8 in env._sumo.outcome; 0 = bout still running)
OUT_NONE, OUT_WIN_OUT, OUT_WIN_DOWN, OUT_LOSS_OUT, OUT_LOSS_DOWN = 0, 1, 2, 3, 4
OUT_DRAW_TIME, OUT_DRAW_STALL, OUT_VOID = 5, 6, 7
OUTCOME_NAMES = ("none", "win_out", "win_down", "loss_out", "loss_down", "draw_time", "draw_stall", "void")
