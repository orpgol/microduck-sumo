"""duck_sumo/v2/constants.py: the invariants of plan section 2, and that the module stays stdlib-only.

Pure: runs on the laptop (Python 3.9) and on the server alike. From the repo root:
    python3 -I -m pytest -q tests/v2/test_constants_v2.py
"""

import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from duck_sumo import constants as V1  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402

REEXPORTED = ("CTRL_DT", "steps", "RING_RADIUS_M", "SETTLE_STEPS", "EPISODE_S", "EPISODE_STEPS", "NUM_STEPS_PER_ENV",
              "OBS_DIM", "PERCEPT_DIM", "CAM_HFOV_DEG", "CAM_MAX_RANGE_M", "TRACK_TIMEOUT_STEPS", "SPAWN_Z_RANGE_M",
              "MAX_ACTION_STD", "CONTACT_WINDOW_STEPS", "STALL_STEPS", "SELFPLAY_DECAY_PER_STEP", "W_PUSH",
              "PUSH_SCALE_M",
              # beyond the plan's list, so pure parts need only v2.constants (ground rule 6)
              "ACT_DIM", "HIDDEN_DIMS", "COMMAND_DIM", "OUT_NONE", "OUT_WIN_OUT", "OUT_WIN_DOWN", "OUT_LOSS_OUT",
              "OUT_LOSS_DOWN", "OUT_DRAW_TIME", "OUT_DRAW_STALL", "OUT_VOID", "OUTCOME_NAMES")


def test_reexports_are_v1_values():
    for name in REEXPORTED:
        assert getattr(C, name) is getattr(V1, name), name
    assert C.EPISODE_STEPS == 1025 and C.NUM_STEPS_PER_ENV == 24 and C.OBS_DIM == 61


def test_stdlib_only_import():
    """Importing the constants pulls in no torch / numpy / mjlab (the CPU viewer and tests rely on it)."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import duck_sumo.v2.constants; "
            "bad = sorted(m for m in ('torch', 'numpy', 'mjlab', 'mjlab_microduck', 'microduck_challenges', "
            "'rsl_rl', 'mujoco') if m in sys.modules); print(','.join(bad))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, env=env,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"constants imported {out.stdout.strip()}"


def test_drain_invariant():
    # The league's drain guarantee (plan 5.8): no slot is written while a bout that drew it can still run.
    longest = C.EPISODE_STEPS + C.LEAD_STEPS[1] + C.START_JITTER_STEPS[1]
    assert longest == 1080
    assert longest < C.V2_SAVE_INTERVAL * C.NUM_STEPS_PER_ENV == 1200


@pytest.mark.parametrize("probs,names", [
    ("SCENARIO_PROBS", "SCENARIO_NAMES"), ("PILOT_PROBS", "PILOT_NAMES"), ("STYLE_PROBS", None),
    ("GROUP_PROBS", None)])
def test_probabilities(probs, names):
    p = getattr(C, probs)
    assert math.isclose(sum(p), 1.0, abs_tol=1e-12), probs
    assert all(x > 0 for x in p)
    if names is not None:
        assert len(p) == len(getattr(C, names))
    assert len(C.STYLE_PROBS) == C.NUM_SCRIPTED
    assert len(C.GROUP_PROBS) == C.NUM_SAMPLED_GROUPS


def test_slot_layout_disjoint_and_complete():
    groups = [(C.SLOT_VELSTAND,), (C.SLOT_HOF_R4,), (C.SLOT_HOF_AWARE,), (C.SLOT_BENCH_PUSHER,), C.SLOTS_RUN_BEST,
              C.SLOTS_RECENT, *C.HISTORY_BANKS]
    flat = [s for g in groups for s in g]
    assert len(flat) == len(set(flat)) == C.LEAGUE_SLOTS
    assert sorted(flat) == list(range(C.LEAGUE_SLOTS))
    assert C.RECENT_SAMPLEABLE == len(C.SLOTS_RECENT) - 1  # one retiring
    assert len(C.HISTORY_BANKS[0]) == len(C.HISTORY_BANKS[1]) == sum(q for _, q in C.HISTORY_QUOTA) == 10
    assert len(C.SLOTS_RUN_BEST) == 2
    assert C.LEAGUE_SLOTS % C.ACT_CHUNK_SLOTS == 0


def test_bench_entries():
    fixed = {C.SLOT_VELSTAND, C.SLOT_HOF_R4, C.SLOT_HOF_AWARE, C.SLOT_BENCH_PUSHER}
    names = [name for name, _, _ in C.BENCH_ENTRIES]
    assert len(names) == len(set(names)) == 8
    for name, style, slot in C.BENCH_ENTRIES:
        assert slot in fixed, name
        assert 0 <= style < len(C.STYLE_NAMES), name
        # learned entries play a learned slot; every other style rides VelStand (slot 0)
        assert (style == C.STYLE_LEARNED) == (slot != C.SLOT_VELSTAND), name
    assert ("statue", C.STYLE_STATUE, C.SLOT_VELSTAND) in C.BENCH_ENTRIES
    assert len(C.BENCH_ENTRIES) * C.BENCH_PER_ENTRY <= C.BENCH_MIN_ENVS // 2
    assert len(C.BENCH_ENTRIES) * C.BENCH_PER_ENTRY == 128
    assert 0 < C.BENCH_SPEED <= C.TWIST_LIMITS[0]


def _codes(prefix_names):
    return [getattr(C, n) for n in prefix_names]


@pytest.mark.parametrize("codes,names", [
    (("OV_NONE", "OV_WIN", "OV_LOSS", "OV_DRAW_BOTH_DOWN", "OV_DRAW_STALL", "OV_DRAW_TIME", "OV_VOID", "OV_BROKEN",
      "OV_DRAW_PIN"), "OV_NAMES"),
    (("HOW_NONE", "HOW_PUSH", "HOW_DELAYED", "HOW_LED", "HOW_SELF"), "HOW_NAMES"),
    (("SCEN_STD", "SCEN_OPP_FIRST", "SCEN_LEARNER_FIRST", "SCEN_WIDE", "SCEN_BACK_EDGE", "SCEN_SIDE_ON",
      "SCEN_STILL"), "SCENARIO_NAMES"),
    (("PILOT_CHARGER", "PILOT_CIRCLER", "PILOT_SIDESTEP", "PILOT_RETREAT"), "PILOT_NAMES"),
    (("STYLE_CHARGER", "STYLE_FLANKER", "STYLE_CIRCLER", "STYLE_MATADOR", "STYLE_FEINTER", "STYLE_BACKPEDAL",
      "STYLE_STANDER", "STYLE_WANDER", "STYLE_LEARNED", "STYLE_STATUE"), "STYLE_NAMES"),
    (("GROUP_SCRIPTED", "GROUP_HISTORY", "GROUP_RECENT", "GROUP_HOF", "GROUP_BENCH", "GROUP_STILL"), "GROUP_NAMES"),
])
def test_code_tuples_are_ranges(codes, names):
    """Every code is range(len(names)), so non-negative and below its one-hot / table width (rule 10)."""
    values = _codes(codes)
    table = getattr(C, names)
    assert values == list(range(len(table)))
    assert len(set(table)) == len(table)
    assert all(isinstance(v, int) and v >= 0 for v in values)


def test_group_and_style_counts():
    assert C.NUM_GROUP_CODES == len(C.GROUP_NAMES) == 6
    assert C.NUM_SAMPLED_GROUPS == 4 and C.GROUP_BENCH >= C.NUM_SAMPLED_GROUPS and C.GROUP_STILL >= 4
    assert C.NUM_SCRIPTED == C.STYLE_LEARNED == 8
    assert C.STYLE_STATUE == len(C.STYLE_NAMES) - 1


def test_pfsp_rows():
    assert C.PFSP_SINK_ROW == C.LEAGUE_SLOTS + C.NUM_SCRIPTED == 40
    assert C.PFSP_ROWS == C.PFSP_SINK_ROW + 1 == 41
    # scripted styles map to rows 32 + style, all below the sink
    assert all(C.LEAGUE_SLOTS + s < C.PFSP_SINK_ROW for s in range(C.NUM_SCRIPTED))
    assert 0 < C.PFSP_FLOOR < 1 and C.PFSP_PRIOR_A > 0 and C.PFSP_POWER > 0


def test_outcome_to_v1():
    assert len(C.OV_TO_V1) == len(C.OV_NAMES)
    assert C.OV_TO_V1 == (0, 1, 3, -1, 6, 5, 7, 0, 6)
    assert C.OV_TO_V1[C.OV_DRAW_PIN] == C.OUT_DRAW_STALL   # a pin is a stalled bout to v1 tooling
    # draw_pin was appended: the codes replay files already hold keep their meaning
    assert C.OV_NAMES[:8] == ("none", "win", "loss", "draw_both_down", "draw_stall", "draw_time", "void", "broken")
    assert C.OV_NAMES[C.OV_DRAW_PIN] == "draw_pin"
    assert set(C.OV_DRAWS) == {C.OV_DRAW_BOTH_DOWN, C.OV_DRAW_STALL, C.OV_DRAW_TIME, C.OV_DRAW_PIN}
    assert [i for i, v in enumerate(C.OV_TO_V1) if v < 0] == [C.OV_DRAW_BOTH_DOWN]  # resolved by the referee
    assert C.OV_TO_V1[C.OV_BROKEN] == C.OUT_NONE  # v1 tooling never counts broken envs
    assert C.OV_TO_V1[C.OV_WIN] == C.OUT_WIN_OUT and C.OV_TO_V1[C.OV_LOSS] == C.OUT_LOSS_OUT
    assert C.OV_TO_V1[C.OV_DRAW_STALL] == C.OUT_DRAW_STALL and C.OV_TO_V1[C.OV_DRAW_TIME] == C.OUT_DRAW_TIME
    assert C.OV_TO_V1[C.OV_VOID] == C.OUT_VOID and C.OV_TO_V1[C.OV_NONE] == C.OUT_NONE
    assert all(v == -1 or 0 <= v < len(C.OUTCOME_NAMES) for v in C.OV_TO_V1)


def test_std_ordering_and_outcome_weights():
    assert C.INIT_ACTION_STD <= C.V2_MAX_ACTION_STD <= C.MAX_ACTION_STD
    lo, hi = C.W_OUTCOME_CLAMP
    assert lo <= C.W_WIN_V2 <= hi
    assert C.W_LOSS_V2 == -C.W_WIN_V2
    assert C.W_DRAW_V2 == -C.W_WIN_V2 / 4
    assert C.W_DRAW_V2 / C.W_WIN_V2 == V1.W_DRAW / V1.W_WIN  # v1's draw:win ratio
    assert C.W_WIN_V2 * C.CTRL_DT == pytest.approx(45.0)    # user-approved +-45 per event
    # [s1 measured] the plan's rule is a floor: W * dt >= 3 dense_pos / (1 - gamma); s1's largest dense_pos (det,
    # 0.0489/step) gives 1467, rounded up 1500, so the kept 2250 has a 53 % margin
    assert C.W_WIN_V2 * C.CTRL_DT >= 3 * 0.0489 / (1 - C.V2_GAMMA) and C.W_WIN_V2 % 250 == 0
    assert C.W_FALLEN_TAX < 0 and 0 < C.FALLEN_PENALTY_SCALE < 1


def test_fallen_and_up_thresholds():
    assert C.FALLEN_GRAVITY_Z == pytest.approx(-0.7660, abs=1e-4)
    assert C.UP_GRAVITY_Z == pytest.approx(-0.9063, abs=1e-4)
    # hysteresis: "up" is strictly stricter than "not fallen" on both tilt and height
    assert C.UP_GRAVITY_Z < C.FALLEN_GRAVITY_Z and C.UP_HEIGHT_M > C.FALLEN_HEIGHT_M
    assert C.TAKEOVER_RELEASE_UP_STEPS < C.UP_HOLD_STEPS
    assert C.EXIT_FALLEN_STEPS <= C.FALLEN_HOLD_STEPS
    assert C.BROKEN_Z_LOW_M < 0 < C.FALLEN_HEIGHT_M < C.BROKEN_Z_HIGH_M


def test_rule_windows():
    assert C.CLOSE_WINDOW_STEPS == 75 and C.CLOSE_DIST_M == 0.30
    assert C.PUSH_SPLIT_STEPS == 50 < C.CONTACT_CREDIT_STEPS == C.CONTACT_WINDOW_STEPS == 100
    assert C.GETUP_STUCK_STEPS == 250
    assert C.CLOSE_WINDOW_STEPS < C.STALL_STEPS


def test_start_timing():
    assert C.LEAD_STEPS == (C.steps(0.2), C.steps(1.0))
    assert C.START_JITTER_STEPS == (0, C.steps(0.1))
    assert C.HOLD_FOREVER == 2**31 - 1  # int32 max: release_* is int32
    assert C.SETTLE_STEPS + C.LEAD_STEPS[1] + C.START_JITTER_STEPS[1] < C.EPISODE_STEPS


def test_start_geometry_inside_the_ring():
    limit = C.WIDE_CENTRE_LIMIT_M
    mid = C.START_MID_JITTER_M * math.sqrt(2.0)
    assert (C.START_SEP_M + C.START_SEP_JITTER_M) / 2 + mid <= limit
    assert C.WIDE_SEP_M[0] > C.START_SEP_M and C.WIDE_SEP_M[1] / 2 <= limit
    assert C.EDGE_R_M[1] <= limit < C.RING_RADIUS_M
    assert C.SIDE_SEP_M[1] / 2 + mid <= limit
    assert C.EDGE_OPP_SEP_M[1] - C.EDGE_R_M[0] <= limit  # an opponent placed past the centre stays inside
    assert C.SIDE_YAW_OFF_DEG[0] >= C.CAM_HFOV_DEG / 2 and C.SIDE_YAW_OFF_DEG[1] <= 180.0
    assert C.EDGE_AVOID_M < C.RING_RADIUS_M


def test_command_ranges_within_twist_limits():
    vx, vy, wz = C.TWIST_LIMITS
    assert C.CAM_SPEED_RANGE[1] <= vx and sum(C.AGGR_SPEED) <= vx + 1e-12 and C.BENCH_SPEED <= vx
    assert C.DODGE_VY <= vy and C.CIRCLE_VY <= vy and C.MATADOR_VY <= vy
    assert abs(C.RETREAT_VX) <= vx and abs(C.BACKPEDAL_VX) <= vx
    assert C.SEARCH_YAW_RATE <= wz
    assert C.HEAD_SERVO_LIMIT_RAD < 1.40
    assert C.ENGAGE_D0_M + C.ENGAGE_SPAN_M == pytest.approx(0.40)
    assert C.DODGE_CLOSING_MPS < 0


def test_speed_limits_restored_after_the_g1_recheck():
    """The first G1 run's 0.30 cap was a floor-edge artifact (re-check: 0/456 walking falls, vx 0.4 included), so the
    plan's values are back: VelStand's trained ranges and the designs' speeds."""
    assert C.TWIST_LIMITS == (0.4, 0.3, 1.0)
    assert C.CAM_SPEED_RANGE == (0.25, 0.40)
    assert C.AGGR_SPEED == (0.25, 0.15) and C.AGGR_SPEED[0] + C.AGGR_SPEED[1] == pytest.approx(0.40)
    assert C.BENCH_SPEED == 0.35
    assert max(abs(C.RETREAT_VX), abs(C.BACKPEDAL_VX)) <= C.TWIST_LIMITS[0]
    # [s1 measured] the GROUP_PROBS-weighted p25 of the opponent's approach before first contacts (0.062-0.068 after
    # F1/F2), below the slowest scripted charger's command (0.25 m/s; VelStand walks 0.07-0.12 m/s at 0.2-0.3)
    assert 0.06 <= C.NEAR_MISS_CLOSING_MPS <= 0.07 < C.AGGR_SPEED[0]


def test_s1_measured_stats_thresholds():
    """The [s1 measured] stats thresholds (s1_2026-11-02_06-59-04 and the diag verdicts; stats only)."""
    assert C.NEAR_MISS_D_M == pytest.approx(0.13) and C.NEAR_MISS_D_M < C.NEAR_MISS_CLEAR_M
    assert C.NEAR_MISS_D_M >= 0.12                       # the plan's floor: max(p10 gap at first contact + 0.02, 0.12)
    # <= 2 % false positives on the stats' straight-walk frames for the deterministic learner (det p98 |vy_ema|
    # 0.070, p2 vx_ema -0.093); both well inside what a real sidestep / retreat commands (DODGE_VY, RETREAT_VX)
    assert C.SIDESTEP_VY_MPS == pytest.approx(0.07) and C.BACKING_VX_MPS == pytest.approx(-0.10)
    assert C.SIDESTEP_VY_MPS < C.DODGE_VY and C.RETREAT_VX < C.BACKING_VX_MPS < 0


def test_g1_command_pause():
    assert C.CMD_PAUSE_TILT_DEG == C.BC_TILT_DEG == 35.0          # VelStand's expert gate, the BC teacher's gate
    assert C.CMD_PAUSE_GRAVITY_Z == pytest.approx(-math.cos(math.radians(35.0)))
    assert C.CMD_RESUME_UP_STEPS == C.TAKEOVER_RELEASE_UP_STEPS == 5   # the opponent takeover's hysteresis
    # between the up gate (25 deg) and the fallen gate (40 deg): a paused frame is never raw up
    assert C.UP_GRAVITY_Z < C.CMD_PAUSE_GRAVITY_Z < C.FALLEN_GRAVITY_Z
    assert C.CMD_RESUME_UP_STEPS < C.UP_HOLD_STEPS


def test_perception_dims_and_norm():
    assert C.PERCEPT_V2_DIM == C.PERCEPT_DIM + 2 == 10
    assert C.V2_OBS_DIM == 71
    assert len(C.PERCEPT_V2_NORM_MEAN) == len(C.PERCEPT_V2_NORM_STD) == C.PERCEPT_V2_DIM
    assert all(s > 0 for s in C.PERCEPT_V2_NORM_STD)
    # [s1 measured] (sigma 0.3 run of s1_2026-11-02_06-59-04): no longer the aware1 priors / placeholders, whose
    # column 5 (r/R) std 0.105 was 2.3x too small and column 8 (range rate) 0.15 1.8x too large
    assert C.PERCEPT_V2_NORM_STD[5] == pytest.approx(0.2395) and C.PERCEPT_V2_NORM_STD[8] == pytest.approx(0.0796)
    assert 0.0 < C.PERCEPT_V2_NORM_MEAN[0] < 1.0 and abs(C.PERCEPT_V2_NORM_MEAN[8]) < 0.1   # valid share; rate ~ 0
    # the honest camera (F12): no detection past VelStand's fallen tilt
    assert C.CAM_MAX_TILT_DEG == C.FALLEN_TILT_DEG == 40.0
    assert C.CAM_UPRIGHT_GRAVITY_Z == pytest.approx(C.FALLEN_GRAVITY_Z)
    assert C.BURST_STEPS == (C.steps(1.0), C.steps(2.0))
    assert C.BURST_STEPS[0] >= C.TRACK_TIMEOUT_STEPS  # a burst drops the track through the age timeout


def test_curricula_stages():
    for stages, cap in ((C.ACTION_RATE_STAGES, -0.3), (C.HEAD_BIAS_STAGES, 1.0)):
        steps_ = [s for s, _ in stages]
        assert steps_ == sorted(steps_) and steps_[0] == 0
        assert stages[-1][1] == cap
    assert min(w for _, w in C.ACTION_RATE_STAGES) == -0.3
    assert max(w for _, w in C.HEAD_BIAS_STAGES) == 1.0


def test_archive_constants():
    for tag, edges in C.ERA_EDGES.items():
        assert list(edges) == sorted(edges) and edges[0] == C.HISTORY_MIN_IT, tag
    assert {t for t, _ in C.HISTORY_QUOTA} == set(C.ERA_EDGES) | {"self"}
    for run in (C.R3_RUN, C.R4_RUN, C.AWARE1_RUN):
        assert run.startswith(C.V1_LOGS + "/")
    assert C.V1_LOGS.startswith("~/Developer/microduck_sumo/")  # the v1 tree, whatever D5 decides
    assert C.MANIFEST_FMT.format(it=50) == "pool_it50.json"
    # G2b picks: any saved model_N.pt (aware1's final save is model_1999); s0 loads both HOF slots with parity checks
    assert (C.HOF_R4_IT, C.HOF_AWARE_IT) == (1400, 1999) and C.HOF_R4_IT != C.BENCH_PUSHER_IT


def test_replay_constants():
    assert len(C.REPLAY_LABELS) == len(set(C.REPLAY_LABELS))
    flags = [C.FLAG_CONTACT, C.FLAG_FALLEN_SELF, C.FLAG_FALLEN_OPP, C.FLAG_TAKEOVER, C.FLAG_IN_VIEW,
             C.FLAG_TRACK_VALID, C.FLAG_HELD_SELF, C.FLAG_HELD_OPP]
    assert sorted(flags) == [1 << i for i in range(8)]  # distinct bits of one uint8
    assert C.REPLAY_CAPACITY == 2 * C.NUM_STEPS_PER_ENV == 48
    assert all(0 <= e < C.V2_PLAY_NUM_ENVS for e in C.REPLAY_ENV_IDS)


def test_env_var_names():
    names = [getattr(C, n) for n in dir(C) if n.startswith("ENV_")]
    assert len(names) == len(set(names)) == 21  # plan section 2
    assert all(v.startswith("SUMO_") for v in names)
    assert C.ENV_ROOT == "SUMO_ROOT"


def test_task_identity():
    assert C.V2_TASK_ID == "Mjlab-Sumo-V2-MicroDuck" and C.V2_PLAY_TASK_ID == C.V2_TASK_ID + "-Play"
    assert C.V2_TASK_ID not in (V1.TASK_ID, V1.PLAY_TASK_ID)
    assert C.V2_EPISODE_S == V1.EPISODE_S == 20.5
    assert C.V2_GAMMA == 0.995


def test_opp_edge_code_and_geometry_limits():
    """The training-only opp_edge start (stalling-fix switches): code 7 after the seven approved scenarios, which keep
    the critic's 7-wide one-hot; every radius it can use keeps both ducks inside the 0.42 m start limit."""
    assert C.SCEN_OPP_EDGE == len(C.SCENARIO_NAMES) == 7
    assert C.SCENARIO_LABELS[:7] == C.SCENARIO_NAMES and C.SCENARIO_LABELS[C.SCEN_OPP_EDGE] == "opp_edge"
    assert len(set(C.SCENARIO_LABELS)) == len(C.SCENARIO_LABELS)
    assert len(C.SCENARIO_PROBS) == len(C.SCENARIO_NAMES)                 # opp_edge has no plan share
    lo, hi = C.OEDGE_R_LIMITS_M
    assert 0 < lo < hi <= C.WIDE_CENTRE_LIMIT_M < C.RING_RADIUS_M
    assert all(lo <= r <= hi for r in C.OEDGE_R_M) and C.OEDGE_R_M[0] == C.OEDGE_R_M[1] <= C.OEDGE_R_M[2]
    assert 0 < C.OEDGE_SEP_M[0] < C.OEDGE_SEP_M[1] and hi - C.OEDGE_SEP_M[0] <= C.WIDE_CENTRE_LIMIT_M
    assert C.OEDGE_SEP_M[1] - lo <= C.WIDE_CENTRE_LIMIT_M                 # learner past the centre stays inside
    # both ducks face each other inside the camera FOV at the start (start_unseen stays False)
    assert max(C.OEDGE_YAW_ERR_DEG, C.OEDGE_OPP_YAW_ERR_DEG) < C.CAM_HFOV_DEG / 2
