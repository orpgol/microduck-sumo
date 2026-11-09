"""duck_sumo/v2/state.py: SumoStateV2 shapes, dtypes and starting values, `sumo_state_v2` (install, idempotent,
v1 trap, env options), `bench_layout`, and the FakeEnv harness every package's tests build on (tests/v2/fakes.py).

Pure: runs on the laptop (Python 3.9, torch 2.5). One test reads the v2 object through the v1 helpers
(duck_sumo.referee imports mjlab) and skips without mjlab.
    python3 -I -m pytest -q tests/v2/test_state_v2.py
"""

import importlib
import math
import sys
from dataclasses import fields
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import HEAD_YAW_INDEX, HOME_JOINT_POS, JOINT_NAMES, FakeCommandTerm, FakeEnv, ids  # noqa: E402

from duck_sumo.state import SumoState, sumo_state  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import (  # noqa: E402
    NO_BENCH,
    SumoStateV2,
    bench_layout,
    default_slot_groups,
    state_options,
    sumo_state_v2,
)

N = 6
P = C.LEAGUE_SLOTS
# field: (dtype, shape) for every v2 field (plan section 3 table); "n" = num_envs, "P" = slots
V2_FIELDS = {
    "scenario": (torch.int8, "n"), "release_self": (torch.int32, "n"), "release_opp": (torch.int32, "n"),
    "still": (torch.bool, "n"), "start_unseen": (torch.bool, "n"), "bench_entry": (torch.int16, "n"),
    "group": (torch.int8, "n"), "style": (torch.int8, "n"), "aggr": (torch.float32, "n"),
    "pfsp_row": (torch.int16, "n"), "pilot_mode": (torch.int8, "n"), "cmd_paused_self": (torch.bool, "n"),
    "takeover": (torch.bool, "n"),
    "takeovers": (torch.int32, "n"), "takeover_steps": (torch.int32, "n"), "takeover_end_step": (torch.int32, "n"),
    "fallen_self": (torch.bool, "n"), "fallen_opp": (torch.bool, "n"),
    "up_held_self": (torch.int32, "n"), "up_held_opp": (torch.int32, "n"), "up_held_latch_opp": (torch.int32, "n"),
    "falls_self": (torch.int32, "n"), "falls_opp": (torch.int32, "n"),
    "getups_self": (torch.int32, "n"), "getups_opp": (torch.int32, "n"),
    "getup_steps_self": (torch.int32, "n"), "getup_steps_opp": (torch.int32, "n"),
    "down_steps_self": (torch.int32, "n"), "down_steps_opp": (torch.int32, "n"),
    "fall_start_self": (torch.int32, "n"), "fall_start_opp": (torch.int32, "n"),
    "steps_since_close": (torch.int32, "n"), "close_armed": (torch.bool, "n"), "d_live0": (torch.float32, "n"),
    "broken": (torch.bool, "n"), "pin_steps": (torch.int32, "n"), "pin": (torch.bool, "n"),
    "outcome_v2": (torch.int8, "n"), "exit_how": (torch.int8, "n"),
    "exit_fallen": (torch.bool, "n"), "near_misses": (torch.int16, "n"), "nm_before_exit": (torch.bool, "n"),
    "slot_group": (torch.int8, "P"), "sampleable": (torch.bool, "P"), "slot_servo": (torch.bool, "P"),
    "slot_v1": (torch.bool, "P"), "slot_gen": (torch.int64, "P"),
    "pfsp_wdl": (torch.float32, (C.PFSP_ROWS, 3)), "bench_wdlv": (torch.float32, (len(C.BENCH_ENTRIES), 4)),
}
V1_DTYPES = {
    "bout_step": torch.int32, "r_self": torch.float32, "r_opp": torch.float32, "down_held_self": torch.int32,
    "down_held_opp": torch.int32, "contact_now": torch.bool, "steps_since_contact": torch.int32,
    "contact_ever": torch.bool, "first_contact_step": torch.int32, "first_bout": torch.bool, "tainted": torch.bool,
    "loss": torch.bool, "win": torch.bool, "void": torch.bool, "stall": torch.bool, "draw": torch.bool,
    "outcome": torch.int8, "slot": torch.int64, "stand": torch.bool, "slot_iter": torch.int64,
    "slot_filled": torch.bool,
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL):
        monkeypatch.delenv(name, raising=False)


def _all_tensors(st):
    return {f.name: getattr(st, f.name) for f in fields(st)}


# --- create ----------------------------------------------------------------------------------------------------


def test_create_v2_fields_shapes_and_dtypes():
    st = SumoStateV2.create(N, "cpu")
    assert isinstance(st, SumoState)
    names = [f.name for f in fields(SumoStateV2)]
    assert set(V2_FIELDS) | set(V1_DTYPES) == set(names)
    for name, (dtype, shape) in V2_FIELDS.items():
        t = getattr(st, name)
        want = (N,) if shape == "n" else (P,) if shape == "P" else shape
        assert t.dtype == dtype, name
        assert tuple(t.shape) == want, name
        assert t.device.type == "cpu"


def test_create_keeps_v1_fields():
    st = SumoStateV2.create(N, "cpu")
    ref = SumoState.create(N, "cpu", P)
    for name, dtype in V1_DTYPES.items():
        t = getattr(st, name)
        assert t.dtype == dtype, name
        assert torch.equal(t, getattr(ref, name)), name
    assert bool(st.first_bout.all()) and bool((st.first_contact_step == -1).all())
    assert bool((st.slot_iter == -2).all()) and st.slot_iter.numel() == P
    assert bool((st.slot == C.SLOT_VELSTAND).all())


def test_create_starting_values():
    st = SumoStateV2.create(N, "cpu")
    assert bool((st.pfsp_row == C.PFSP_SINK_ROW).all())
    assert bool((st.steps_since_close == C.CLOSE_WINDOW_STEPS).all())
    assert bool((st.release_self == C.SETTLE_STEPS).all()) and bool((st.release_opp == C.SETTLE_STEPS).all())
    assert bool((st.takeover_end_step == -1).all())
    assert bool((st.outcome_v2 == C.OV_NONE).all()) and bool((st.exit_how == C.HOW_NONE).all())
    assert bool((st.scenario == C.SCEN_STD).all()) and bool((st.pilot_mode == C.PILOT_CHARGER).all())
    assert bool((st.bench_entry == NO_BENCH).all())  # 6 envs: the bench is off
    assert st.slot_group.tolist() == default_slot_groups()
    for name in ("group", "style", "pilot_mode", "scenario", "pfsp_row", "slot_group", "outcome_v2", "exit_how"):
        assert bool((getattr(st, name) >= 0).all()), name  # ground rule 10: codes are non-negative
    assert float(st.pfsp_wdl.abs().sum()) == 0.0 and float(st.bench_wdlv.abs().sum()) == 0.0
    assert not bool(st.sampleable.any()) and not bool(st.slot_servo.any())
    assert not bool(st.cmd_paused_self.any())   # nobody paused before the learner's pilot runs


def test_default_slot_groups():
    g = default_slot_groups()
    assert len(g) == P and all(0 <= x < C.NUM_GROUP_CODES for x in g)
    assert g[C.SLOT_VELSTAND] == C.GROUP_SCRIPTED and g[C.SLOT_BENCH_PUSHER] == C.GROUP_BENCH
    assert g[C.SLOT_HOF_R4] == g[C.SLOT_HOF_AWARE] == C.GROUP_HOF
    assert all(g[s] == C.GROUP_HOF for s in C.SLOTS_RUN_BEST)
    assert all(g[s] == C.GROUP_RECENT for s in C.SLOTS_RECENT)
    assert all(g[s] == C.GROUP_HISTORY for bank in C.HISTORY_BANKS for s in bank)
    assert default_slot_groups(8) == g[:8]


def test_create_count_first_bout():
    assert not bool(SumoStateV2.create(N, "cpu", count_first_bout=True).first_bout.any())


def test_create_fields_never_alias():
    """Every field is its own buffer: a write to one can never show up in another."""
    st = SumoStateV2.create(N, "cpu")
    ptrs = [t.data_ptr() for t in _all_tensors(st).values() if t.numel() > 0]
    assert len(ptrs) == len(set(ptrs))


def test_create_slot_count():
    st = SumoStateV2.create(N, "cpu", num_slots=8)
    assert st.slot_iter.numel() == st.slot_group.numel() == st.slot_gen.numel() == 8
    assert tuple(st.pfsp_wdl.shape) == (C.PFSP_ROWS, 3)  # the sink row stays at PFSP_SINK_ROW
    with pytest.raises(ValueError):
        SumoStateV2.create(N, "cpu", num_slots=P + 1)


def test_create_refuses_inference_mode():
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="inference_mode"):
            SumoStateV2.create(N, "cpu")


def test_fields_mutate_in_place_outside_inference_mode():
    st = SumoStateV2.create(N, "cpu")
    ref = st.pfsp_wdl
    with torch.inference_mode():
        pass  # rollout
    st.pfsp_wdl.mul_(0.5).add_(1.0)  # runner / stats writes outside the rollout
    assert st.pfsp_wdl is ref and not st.pfsp_wdl.is_inference()


# --- sumo_state_v2 -------------------------------------------------------------------------------------------


def test_sumo_state_v2_installs_and_is_idempotent():
    env = FakeEnv(N)
    assert getattr(env, "_sumo", None) is None
    st = sumo_state_v2(env)
    assert env._sumo is st and isinstance(st, SumoStateV2)
    assert sumo_state_v2(env) is st
    assert st.slot_iter.numel() == P and st.bout_step.numel() == N
    assert sumo_state(env) is st  # the v1 helpers read the v2 object


def test_sumo_state_v2_raises_on_v1_state():
    env = FakeEnv(N)
    sumo_state(env)  # what SumoPilotCommand.__init__ would do first (pilot.py:162)
    with pytest.raises(TypeError, match="v1 state created first"):
        sumo_state_v2(env)


def test_sumo_state_v2_env_options(monkeypatch):
    monkeypatch.setenv(C.ENV_BENCH_MIN_ENVS, "64")
    monkeypatch.setenv(C.ENV_BENCH_PER_ENTRY, "2")
    env = FakeEnv(64, spacing=0.0)
    st = sumo_state_v2(env)
    assert st.bench_entry.tolist() == [NO_BENCH] * 48 + [i // 2 for i in range(16)]
    assert bool(st.first_bout.all())


def test_sumo_state_v2_eval(monkeypatch):
    monkeypatch.setenv(C.ENV_EVAL, "1")
    monkeypatch.setenv(C.ENV_BENCH, "all")
    st = sumo_state_v2(FakeEnv(10, spacing=0.0))
    assert not bool(st.first_bout.any())
    assert st.bench_entry.tolist() == [i % 8 for i in range(10)]


def test_state_options(monkeypatch):
    assert state_options({}) == {"bench_mode": "auto", "bench_min_envs": C.BENCH_MIN_ENVS,
                                 "bench_per_entry": C.BENCH_PER_ENTRY, "count_first_bout": False}
    got = state_options({C.ENV_BENCH: " OFF ", C.ENV_BENCH_MIN_ENVS: "64", C.ENV_BENCH_PER_ENTRY: "2",
                         C.ENV_EVAL: "1"})
    assert got == {"bench_mode": "off", "bench_min_envs": 64, "bench_per_entry": 2, "count_first_bout": True}
    assert state_options({C.ENV_EVAL: "0"})["count_first_bout"] is False
    assert state_options({C.ENV_BENCH: ""})["bench_mode"] == "auto"
    with pytest.raises(ValueError, match=C.ENV_BENCH):
        state_options({C.ENV_BENCH: "sometimes"})
    with pytest.raises(ValueError, match=C.ENV_BENCH_PER_ENTRY):
        state_options({C.ENV_BENCH_PER_ENTRY: "two"})
    monkeypatch.setenv(C.ENV_BENCH, "all")
    assert state_options()["bench_mode"] == "all"  # default: os.environ


# --- bench_layout -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n,expect_bench", [(64, 0), (511, 0), (512, 128), (2048, 128)])
def test_bench_layout_auto(n, expect_bench):
    layout = bench_layout(n, "auto")
    assert len(layout) == n
    bench = [i for i, e in enumerate(layout) if e != NO_BENCH]
    assert len(bench) == expect_bench
    if expect_bench:
        assert bench == list(range(n - 128, n))  # the LAST env ids; envs 0-3 (replay) stay ordinary
        assert [layout[i] for i in bench] == [k // C.BENCH_PER_ENTRY for k in range(128)]
    assert all(e == NO_BENCH or 0 <= e < len(C.BENCH_ENTRIES) for e in layout)


def test_bench_layout_modes():
    assert bench_layout(2048, "off") == [NO_BENCH] * 2048
    assert bench_layout(20, "all") == [i % 8 for i in range(20)]
    assert bench_layout(64, "auto", min_envs=64, per_entry=2)[-16:] == [i // 2 for i in range(16)]
    assert bench_layout(64, "auto", min_envs=64, per_entry=2)[:48] == [NO_BENCH] * 48
    assert bench_layout(100, "auto", min_envs=128) == [NO_BENCH] * 100
    with pytest.raises(ValueError):
        bench_layout(64, "auto", min_envs=0, per_entry=8)  # 64 envs > half of 64
    with pytest.raises(ValueError):
        bench_layout(64, "auto", min_envs=0, per_entry=0)
    with pytest.raises(ValueError):
        bench_layout(64, "sometimes")


# --- v1 helpers on the v2 object (server: duck_sumo.referee imports mjlab) -----------------------------------


def test_v1_helpers_read_v2_state():
    pytest.importorskip("mjlab_microduck")
    importlib.import_module("mjlab.tasks")  # task packages first (see test_geom._import_v1)
    referee = importlib.import_module("duck_sumo.referee")

    env = FakeEnv(N)
    st = sumo_state_v2(env)
    st.loss[1] = True
    st.win[2] = True
    st.draw[3] = True
    assert referee.sumo_loss(env) is st.loss and referee.sumo_win(env) is st.win
    assert referee.sumo_void(env) is st.void and referee.sumo_stall(env) is st.stall
    assert referee.draw_reward(env).tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    obs = referee.sumo_obs(env)
    assert tuple(obs.shape) == (N, 10) and bool(torch.isfinite(obs).all())
    assert torch.allclose(obs[:, 0], torch.full((N,), 0.15 / C.RING_RADIUS_M))  # the face-off start, origins used
    assert torch.allclose(obs[:, 2], torch.full((N,), 0.30), atol=1e-6)


# --- the FakeEnv harness ------------------------------------------------------------------------------------


def test_fake_scene_and_pose_helpers():
    env = FakeEnv(4)
    assert bool((env.scene.env_origins[:, :2].abs().sum(-1) > 0).all())  # origins are not 0 by default
    assert torch.allclose(env.local_xy("robot"), torch.tensor([[-0.15, 0.0]] * 4))
    assert env.scene.terrain is None
    robot = env.scene["robot"]
    assert robot.joint_names == JOINT_NAMES and robot.find_joints("head_yaw")[0] == [HEAD_YAW_INDEX]
    assert robot.find_joints([".*_ankle", "neck_pitch"], preserve_order=True)[1] == [
        "left_ankle", "right_ankle", "neck_pitch"]
    with pytest.raises(ValueError):
        robot.find_joints("tail")
    env.set_pose("opponent", tilt_deg=40.0, env_ids=[2])
    g = env.scene["opponent"].data.projected_gravity_b
    assert abs(float(g[2, 2]) - C.FALLEN_GRAVITY_Z) < 1e-5 and abs(float(g[0, 2]) + 1.0) < 1e-6
    q = env.sim.data.qpos
    assert tuple(q.shape) == (4, 42)
    assert torch.allclose(q[:, 0:3], robot.data.root_link_pos_w) and torch.allclose(
        q[:, 7:21], torch.tensor(HOME_JOINT_POS).expand(4, 14))
    env.set_contact(True, env_ids=[1])
    assert env.scene["duck_contact"].data.found[:, 0].tolist() == [0, 1, 0, 0]
    env.set_velocity("robot", lin_w=(0.0, 0.2, 0.0))  # facing +x: a world +y walk is a body +y walk
    assert torch.allclose(robot.data.root_link_lin_vel_b[:, 1], torch.full((4,), 0.2))


class _Recorder:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def __call__(self, env, *args, **params):
        self.log.append(self.name)
        return torch.zeros(env.num_envs, dtype=torch.bool)

    def reset(self, env_ids=None):
        self.log.append(f"reset:{self.name}")


class _Action:
    action_dim = 14

    def __init__(self):
        self.seen = None

    def process_actions(self, actions):
        self.seen = actions

    def reset(self, env_ids=None):
        pass


def test_fake_action_buffer_identity_and_routing():
    env = FakeEnv(3)
    term = _Action()
    env.action_manager.set_term("joint_pos", term)
    buf = env.action_manager.action
    a = torch.randn(3, 14)
    env.step(a)
    assert env.action_manager.action is buf and torch.equal(buf, a)
    assert term.seen.data_ptr() != buf.data_ptr() and torch.equal(term.seen, a)  # slices of the INPUT
    env.step(a * 2)
    assert torch.equal(env.action_manager.prev_action, a)
    assert env.action_manager.term_slice("joint_pos") == slice(0, 14)
    assert env.action_manager.term_slice("opponent") == slice(14, 14)


def test_fake_step_and_reset_order():
    env = FakeEnv(3)
    log = []
    env.event_manager.add("reset_base", _Recorder("event", log))
    env.observation_manager.add("percept", lambda e: torch.zeros(e.num_envs, 2))
    env.termination_manager.add("referee", _Recorder("referee", log))
    cmd = FakeCommandTerm(env, 3)
    env.command_manager.add_term("twist", cmd)
    env.reset()
    assert bool((cmd.command_counter == 1).all())
    env.trace.clear()
    env.step()  # no reset anywhere
    assert not any(t.startswith("reset:") or t.startswith("event:") for t in env.trace)
    assert env.trace.index("termination:referee") < env.trace.index("forward") < env.trace.index("command:twist") \
        < env.trace.index("observation:percept")
    env.trace.clear()
    env.step(terminate=torch.tensor([False, True, False]))
    order = [t for t in env.trace if t.startswith(("event:", "reset:", "forward", "command:", "observation:"))]
    assert order == ["event:reset_base", "reset:observations:percept", "reset:actions:joint_pos",
                     "reset:actions:opponent", "reset:commands:twist", "reset:events:reset_base",
                     "reset:terminations:referee", "forward", "command:twist", "observation:percept"]
    assert env.episode_length_buf.tolist() == [2, 0, 2]
    assert env.common_step_counter == 2
    assert cmd.command_counter.tolist() == [1, 1, 1]  # reset zeroes it, then _resample counts 1 (mjlab :105-106)


def test_fake_time_out():
    env = FakeEnv(2, max_episode_length=3)
    env.run(2)
    assert not bool(env.reset_buf.any())
    env.step()
    assert bool(env.reset_time_outs.all()) and env.episode_length_buf.tolist() == [0, 0]


def test_fake_face_off_matches_spawn_heights():
    env = FakeEnv(2)
    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    assert bool(((z >= C.SPAWN_Z_RANGE_M[0]) & (z <= C.SPAWN_Z_RANGE_M[1])).all())
    yaw = env.scene["opponent"].data.root_link_quat_w
    assert abs(abs(2 * math.atan2(float(yaw[0, 3]), float(yaw[0, 0]))) - math.pi) < 1e-5
    assert ids(1, 2).dtype == torch.long
