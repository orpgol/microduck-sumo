"""duck_sumo/v2/env.py and duck_sumo/v2/tasks.py (WP9, plan 5.15, 9.1 test_env_v2): the env switches, the curriculum
stages and (server) the cfgs themselves: V2_RL_CFG constructs through rsl_rl (gamma passed once, 0.995), the
recorder switch, the prone/push events only with their env vars, the 5.2 reward gating, the v2 terms in their keys
and order, register() idempotent with SumoRunnerV2, and the v1 cfg unchanged after the v2 cfgs were built.

The pure part of env.py (above its mjlab marker) runs on the laptop's Python 3.9 + torch 2.5; the rest needs mjlab,
mjlab_microduck, microduck_challenges and rsl_rl and runs on the server:
    python3 -I -m pytest -q tests/v2/test_env_v2.py
"""

import ast
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import constants as C  # noqa: E402

ENV_PY = ROOT / "duck_sumo" / "v2" / "env.py"
TASKS_PY = ROOT / "duck_sumo" / "v2" / "tasks.py"
MARKER = "\n# >>> mjlab part <<<"
PURE_IMPORTS = {"__future__", "os", "typing", "duck_sumo.v2.constants"}


def _head() -> dict:
    src = ENV_PY.read_text()
    assert src.count(MARKER) == 1, "env.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_env_head", "__file__": str(ENV_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(ENV_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


H = _head()


def _imports(text: str) -> set:
    out = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out.add(node.module)
    return out


# --- pure part (laptop) -------------------------------------------------------------------------------------------


def test_pure_part_imports_only_stdlib_and_constants():
    assert _imports(ENV_PY.read_text().split(MARKER, 1)[0]) <= PURE_IMPORTS


def test_tasks_registers_nothing_at_import():
    """tasks.py imports only constants at module level: nothing is registered or built until register() runs."""
    tree = ast.parse(TASKS_PY.read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module)
    assert top <= {"__future__", "duck_sumo.v2.constants"}
    calls = [n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    assert not calls
    from duck_sumo.v2 import tasks

    assert tasks.V2_TASK_IDS == (C.V2_TASK_ID, C.V2_PLAY_TASK_ID) == ("Mjlab-Sumo-V2-MicroDuck",
                                                                      "Mjlab-Sumo-V2-MicroDuck-Play")


def test_env_options_defaults():
    o = H["env_options"]({})
    assert o == {"collision": "groundcontact", "solver": (10, 20), "recorder": True, "head_servo": True,
                 "prone_prob": 0.0, "push_mps": 0.0}


def test_env_options_overrides():
    o = H["env_options"]({C.ENV_COLLISION: " AllCollisions ", C.ENV_SOLVER: "30/50", C.ENV_RECORDER: "off",
                          C.ENV_HEAD_SERVO: "off", C.ENV_PRONE_PROB: "0.5", C.ENV_PUSH_MPS: "1.0"})
    assert o == {"collision": "allcollisions", "solver": (30, 50), "recorder": False, "head_servo": False,
                 "prone_prob": 0.5, "push_mps": 1.0}
    assert H["env_options"]({C.ENV_HEAD_SERVO: "on"})["head_servo"] is True
    assert H["env_options"]({C.ENV_HEAD_SERVO: "anything"})["head_servo"] is True   # only "off" turns it off


@pytest.mark.parametrize("environ", [
    {C.ENV_COLLISION: "nope"}, {C.ENV_SOLVER: "10"}, {C.ENV_SOLVER: "a/b"}, {C.ENV_SOLVER: "0/20"},
    {C.ENV_RECORDER: "maybe"}, {C.ENV_PRONE_PROB: "1.5"}, {C.ENV_PRONE_PROB: "x"}, {C.ENV_PUSH_MPS: "-1"},
])
def test_env_options_refuses_bad_values(environ):
    with pytest.raises(ValueError) as e:
        H["env_options"](environ)
    assert next(iter(environ)) in str(e.value)


def test_curriculum_stages():
    ar, hb = H["ACTION_RATE_WEIGHT_STAGES"], H["HEAD_BIAS_WEIGHT_STAGES"]
    assert ar == [{"step": s, "weight": w} for s, w in C.ACTION_RATE_STAGES]
    assert min(s["weight"] for s in ar) == -0.3 and ar[0] == {"step": 0, "weight": -0.1}
    assert hb == [{"step": 0, "weight": 0.0}, {"step": 600 * C.NUM_STEPS_PER_ENV, "weight": 1.0}]
    assert all(isinstance(s["step"], int) and isinstance(s["weight"], float) for s in ar + hb)


def test_term_tables():
    assert H["TERMINATION_ORDER"] == ("referee", "sumo_stats", "sumo_loss", "sumo_win", "sumo_void", "stall",
                                      "sumo_pin", "sumo_broken", "time_out", "nan_state", "opponent_nan_state")
    gated = set(H["GATED_POSITIVE"]) | set(H["GATED_PENALTY"])
    assert not gated & set(H["UNGATED"]) and set(H["CAMERA_GATED"]) <= set(H["GATED_POSITIVE"])


def test_adopted_bc_trust_coef():
    assert C.BC_TRUST_COEF == 10.0   # WP5's measurement (plan 9.1 "<= 10 %"); G3b verifies on the GPU


# --- the cfgs (server) ---------------------------------------------------------------------------------------------


def _server():
    for mod in ("mjlab", "mjlab_microduck", "microduck_challenges", "rsl_rl"):
        pytest.importorskip(mod)
    import mjlab.tasks  # noqa: F401  load order first (WP0)
    from duck_sumo.v2 import env as V

    return V


def test_v2_rl_cfg_constructs_through_rsl_rl():
    V = _server()
    import torch
    from dataclasses import asdict

    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from rsl_rl.utils import resolve_callable
    from tensordict import TensorDict

    from duck_sumo.env import RL_CFG
    from duck_sumo.v2.getup import PpoWithGetupBc, PpoWithGetupBcCfg

    rl = V.V2_RL_CFG
    assert isinstance(rl.algorithm, PpoWithGetupBcCfg) and rl.algorithm.gamma == C.V2_GAMMA == 0.995
    assert rl.actor.class_name == "duck_sumo.v2.actor:SumoV2Actor"
    assert (rl.experiment_name, rl.run_name, rl.save_interval, rl.max_iterations) == (
        C.V2_EXPERIMENT_NAME, C.V2_RUN_NAME, C.V2_SAVE_INTERVAL, C.V2_MAX_ITERATIONS)
    assert rl.algorithm.getup_cfg["trust_coef"] == C.BC_TRUST_COEF and rl.algorithm.getup_cfg["force"] is False
    assert rl.algorithm.learning_rate == RL_CFG.algorithm.learning_rate and rl.num_steps_per_env == 24
    assert RL_CFG.algorithm.gamma != C.V2_GAMMA and RL_CFG.experiment_name == "sumo"   # v1 untouched
    d = asdict(rl.algorithm)
    cls = resolve_callable(d.pop("class_name"))
    assert cls is PpoWithGetupBc
    d.pop("share_cnn_encoders", None)
    obs0 = TensorDict({"actor": torch.zeros(4, C.V2_OBS_DIM), "critic": torch.zeros(4, 9)}, batch_size=[4])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(obs0, groups, "actor", 14, hidden_dims=(16,), activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"})
    critic = MLPModel(obs0, groups, "critic", 1, hidden_dims=(16,), activation="elu", obs_normalization=True)
    try:
        alg = cls(actor, critic, RolloutStorage("rl", 4, 2, obs0, [14], "cpu"), device="cpu", **d,
                  multi_gpu_cfg=None)
    except FileNotFoundError as e:   # the BC teacher is velstand.onnx
        pytest.skip(str(e))
    assert alg.gamma == 0.995 and alg.getup_cfg["trust_coef"] == 10.0


def test_cfg_wiring_train_and_play():
    V = _server()
    from duck_sumo.env import make_sumo_env_cfg
    from duck_sumo.v2.hold import HeldJointPositionActionCfg
    from duck_sumo.v2.opponent import SumoOpponentActionV2Cfg
    from duck_sumo.v2.pilots import CameraPilotCommandCfg, HeadServoPoseCommandCfg, OpponentPilotCommandCfg
    from duck_sumo.v2.referee import SumoRefereeV2
    from duck_sumo.v2.rewards import GatedTerm, HeadPoseBiasNoYaw, head_pose_tracking_no_yaw
    from duck_sumo.v2.spawn import StartScenarioEvent

    for play in (False, True):
        cfg = V.make_sumo_v2_env_cfg(play, environ={})
        v1 = make_sumo_env_cfg(play)
        assert list(cfg.actions) == ["joint_pos", "opponent"]
        assert type(cfg.actions["joint_pos"]) is HeldJointPositionActionCfg
        assert type(cfg.actions["opponent"]) is SumoOpponentActionV2Cfg
        assert list(cfg.commands) == ["twist", "head_pose", "body_pose", "twist_opp"]
        tw, hp, to = cfg.commands["twist"], cfg.commands["head_pose"], cfg.commands["twist_opp"]
        assert type(tw) is CameraPilotCommandCfg and type(hp) is HeadServoPoseCommandCfg
        assert type(to) is OpponentPilotCommandCfg and to.entity_name == "opponent" and to.head_servo is True
        assert tuple(tw.speed_range) == C.CAM_SPEED_RANGE and tw.max_yaw_rate == C.TWIST_LIMITS[2]
        assert tuple(hp.ranges[2]) == (0.0, 0.0) and hp.servo is True
        assert all(tuple(r) == (0.0, 0.0) for r in cfg.commands["body_pose"].ranges)
        assert tuple(cfg.terminations) == V.TERMINATION_ORDER
        ref = cfg.terminations["referee"]
        assert ref.func is SumoRefereeV2 and set(ref.params) == {"ring_radius", "settle_steps", "contact_sensor",
                                                                  "log_bouts"} and ref.params["log_bouts"] is play
        rw = cfg.rewards
        for k in V.GATED_POSITIVE + V.GATED_PENALTY:
            assert rw[k].func is GatedTerm and rw[k].params["inner_func"] is v1.rewards[k].func, k
            assert rw[k].weight == v1.rewards[k].weight, k
        assert rw["track_linear_velocity"].params["camera_gate"] is True
        assert rw["pose"].params["camera_gate"] is False and rw["pose"].params["fallen_scale"] == 0.0
        assert rw["action_rate_l2"].params["fallen_scale"] == C.FALLEN_PENALTY_SCALE
        assert rw["head_pose_tracking"].params["inner_func"] is head_pose_tracking_no_yaw
        assert rw["head_pose_bias"].func is HeadPoseBiasNoYaw and rw["head_pose_bias"].weight == 0.0
        assert (rw["win"].weight, rw["loss"].weight, rw["draw"].weight) == (C.W_WIN_V2, C.W_LOSS_V2, C.W_DRAW_V2)
        assert list(rw)[-3:] == list(V.NEW_REWARDS)
        assert cfg.events["reset_base"].func is StartScenarioEvent and "reset_opponent_base" not in cfg.events
        assert list(cfg.events)[0] == "reset_base" and V.PRONE_EVENT not in cfg.events
        assert cfg.events["foot_friction_opp"].params["asset_cfg"].name == "opponent"
        assert cfg.events["randomize_mass_inertia_opp"].params["asset_cfg"].name == "opponent"
        assert list(cfg.observations["actor"].terms)[-1] == V.PERCEPT_TERM
        assert list(cfg.observations["critic"].terms)[-2:] == [V.PERCEPT_TERM, V.BOUT_TERM]
        assert "opp_slot" not in cfg.observations["critic"].terms
        assert tuple(cfg.recorders[V.RECORDER_KEY].params["env_ids"]) == C.REPLAY_ENV_IDS
        assert cfg.episode_length_s == C.V2_EPISODE_S
        assert cfg.scene.num_envs == (C.V2_PLAY_NUM_ENVS if play else C.V2_NUM_ENVS)


def test_recorder_switch_and_s3b_events():
    V = _server()
    off = V.make_sumo_v2_env_cfg(False, environ={C.ENV_RECORDER: "off"})
    assert off.recorders == {}
    s3b = V.make_sumo_v2_env_cfg(False, environ={C.ENV_PRONE_PROB: "0.5", C.ENV_PUSH_MPS: "1.0"})
    ev = list(s3b.events)
    assert V.PRONE_EVENT in ev and V.PUSH_EVENT in ev
    assert ev.index(V.PRONE_EVENT) > ev.index("reset_robot_joints") and ev.index(V.PRONE_EVENT) > ev.index(
        "reset_opponent_joints")
    assert all(s3b.events[k].mode != "reset" for k in ev[ev.index(V.PRONE_EVENT) + 1:])
    p = s3b.events[V.PRONE_EVENT].params
    assert (p["prone_prob"], p["face_down_prob"], p["side_prob"], p["joint_random_prob"], p["prone_z_min"],
            p["prone_z_max"]) == (0.5, 0.5, 0.5, 0.5, 0.05, 0.09)
    push = s3b.events[V.PUSH_EVENT]
    assert push.mode == "interval" and tuple(push.interval_range_s) == (3.0, 6.0)
    assert push.params["velocity_range"] == {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
    servo_off = V.make_sumo_v2_env_cfg(False, environ={C.ENV_HEAD_SERVO: "off"})
    assert servo_off.commands["head_pose"].servo is False and servo_off.commands["twist_opp"].head_servo is False


def test_opp_edge_switches_reach_the_start_event():
    """Stalling-fix round 2: without a SUMO_V2_X_OEDGE_* switch the start event's params are the plan's exactly; with
    them, 8 shares and the schedule (experiment.scenario_probs / oedge_schedule)."""
    V = _server()
    plain = V.make_sumo_v2_env_cfg(False, environ={}).events["reset_base"].params
    assert plain == {"probs": tuple(C.SCENARIO_PROBS)}
    env = {"SUMO_V2_X_OEDGE_PROB": "0.35", "SUMO_V2_X_OEDGE_R": "0.38,0.20,0.42", "SUMO_V2_X_OEDGE_ANNEAL_ITS": "300",
           "SUMO_V2_X_OEDGE_STILL": "0.5"}
    p = V.make_sumo_v2_env_cfg(False, environ=env).events["reset_base"].params
    assert len(p["probs"]) == 8 and p["probs"][C.SCEN_OPP_EDGE] == 0.35
    assert p["oedge"] == (0.38, 0.20, 0.42, 300, 0.5)
    with pytest.raises(ValueError):
        V.make_sumo_v2_env_cfg(False, environ={"SUMO_V2_X_OEDGE_PROB": "0.9"})


def test_v1_cfg_unchanged_after_building_v2():
    V = _server()
    import importlib.util

    from duck_sumo.env import RL_CFG, make_sumo_env_cfg

    spec = importlib.util.spec_from_file_location("dump_v1_golden", ROOT / "scripts" / "dump_v1_golden.py")
    dump = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dump)
    before = [json.dumps(dump.canon(x), allow_nan=False) for x in (make_sumo_env_cfg(False),
                                                                   make_sumo_env_cfg(True), RL_CFG)]
    for env in ({}, {C.ENV_COLLISION: "allcollisions", C.ENV_SOLVER: "30/50", C.ENV_PRONE_PROB: "0.3",
                     C.ENV_PUSH_MPS: "0.5", C.ENV_RECORDER: "off", C.ENV_HEAD_SERVO: "off"}):
        for play in (False, True):
            V.make_sumo_v2_env_cfg(play, environ=env)
    after = [json.dumps(dump.canon(x), allow_nan=False) for x in (make_sumo_env_cfg(False),
                                                                  make_sumo_env_cfg(True), RL_CFG)]
    assert before == after


def test_register_idempotent_with_the_v2_runner():
    _server()
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_runner_cls

    from duck_sumo.v2 import tasks
    from duck_sumo.v2.runner import SumoRunnerV2

    tasks.register()
    assert set(tasks.V2_TASK_IDS) <= set(list_tasks())
    assert all(load_runner_cls(t) is SumoRunnerV2 for t in tasks.V2_TASK_IDS)
    assert tasks.register() == []
    play = load_env_cfg(C.V2_PLAY_TASK_ID)   # the play cfg under both names
    assert play.scene.num_envs == C.V2_PLAY_NUM_ENVS and play.terminations["referee"].params["log_bouts"] is True
