"""duck_sumo/v2/perception.py: PerceptV2 with bursts, closing speed, the pending-reset mask, the overlay estimate,
camera_truth and the PerceptV2Obs term (plan 5.5, test table 9.1).

The part of perception.py above its mjlab marker is executed as a module on the laptop (Python 3.9 + torch 2.5) and
driven with tests/v2/fakes.py's FakeEnv. The tests at the bottom need mjlab / mjlab_microduck (pytest.importorskip)
and run on the server: the copy of v1's view math against duck_sumo.perception._View, and the real PerceptV2Obs.
    cd $SUMO_ROOT && python -I -m pytest -q tests/v2/test_perception_v2.py
"""

import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import HEAD_YAW_INDEX, FakeEnv, ids  # noqa: E402

from duck_sumo.v2.constants import (  # noqa: E402
    BURST_RATE_HZ,
    BURST_STEPS,
    CAM_MAX_TILT_DEG,
    CTRL_DT,
    PERCEPT_V2_DIM,
    RANGE_RATE_CLIP_MPS,
    TRACK_TIMEOUT_STEPS,
)
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402

PERCEPTION_PY = ROOT / "duck_sumo" / "v2" / "perception.py"
MARKER = "\n# >>> mjlab part <<<"


def _load_head() -> types.ModuleType:
    """perception.py up to its mjlab marker, executed as a registered module (dataclasses need sys.modules)."""
    src = PERCEPTION_PY.read_text()
    assert src.count(MARKER) == 1, "perception.py must hold exactly one mjlab marker line"
    mod = types.ModuleType("duck_sumo_v2_perception_head")
    mod.__file__ = str(PERCEPTION_PY)
    sys.modules[mod.__name__] = mod
    exec(compile(src.split(MARKER, 1)[0], str(PERCEPTION_PY), "exec"), mod.__dict__)  # noqa: S102 - our own file
    return mod


P = _load_head()
NOISE_FREE = P.NOISE_FREE


def model(**kw):
    """A noise-free camera model with overrides."""
    base = dict(dropout=0.0, bearing_noise=0.0, dist_noise=0.0, drift_step=0.0, burst_p=0.0)
    base.update(kw)
    return P.CameraModel(**base)


def make(n=4, cam=None, spacing=2.0):
    env = FakeEnv(n, spacing=spacing)
    sumo_state_v2(env)
    return env, P.PerceptV2(env, NOISE_FREE if cam is None else cam)


def tick(env, perc, viewer="robot", move=None):
    """One control step as the percept sees it: physics (move), counters, then the first read after the forward."""
    if move is not None:
        move(env)
    env.common_step_counter += 1
    env._sumo.bout_step += 1
    return perc.observe(viewer)


# --- model, truth ---------------------------------------------------------------------------------------------


def test_camera_model_defaults_and_validation():
    m = P.CameraModel()
    assert m.history == 4 and m.period == 25 and m.lag == (1, 3)
    assert m.burst_p == pytest.approx(BURST_RATE_HZ * CTRL_DT) and m.burst_steps == BURST_STEPS
    assert m.upright_gz == pytest.approx(-math.cos(math.radians(CAM_MAX_TILT_DEG))) and CAM_MAX_TILT_DEG == 40.0
    for bad in (dict(lag=(2, 1)), dict(period=0), dict(burst_steps=(0, 5)), dict(burst_p=1.5), dict(upright_gz=-1.0)):
        with pytest.raises(ValueError):
            P.CameraModel(**bad)


def test_camera_truth_turns_with_head_yaw_and_ignores_origins():
    env = FakeEnv(3, spacing=2.0)
    beta, dist = P.camera_truth(env, "robot")
    assert torch.allclose(dist, torch.full((3,), 0.30), atol=1e-6) and torch.allclose(beta, torch.zeros(3), atol=1e-6)
    beta_o, _ = P.camera_truth(env, "opponent")
    assert torch.allclose(beta_o.abs(), torch.zeros(3), atol=1e-5), "the opponent faces the learner too"
    q = env.scene["robot"].data.joint_pos
    q[:, HEAD_YAW_INDEX] = torch.tensor([0.5, -0.6, 0.0])
    beta, _ = P.camera_truth(env, "robot")
    assert torch.allclose(beta, torch.tensor([-0.5, 0.6, 0.0]), atol=1e-6), "camera frame = trunk bearing - head yaw"
    assert P.in_view(beta, dist).tolist() == [True, False, True], "+-30 deg field of view"
    env.set_pose("opponent", xy=(-0.5, 0.0))  # behind the learner
    beta, dist = P.camera_truth(env, "robot")
    assert not P.in_view(beta, dist)[2]


# --- pending mask, keys -----------------------------------------------------------------------------------------


def test_sizing_call_then_reset_at_the_same_key_resets_the_views():
    env = FakeEnv(4)
    sumo_state_v2(env)
    for name in ("robot", "opponent"):  # construction poses: both ducks at the env origin
        env.set_pose(name, xy=(0.0, 0.0))
    perc = P.PerceptV2(env, NOISE_FREE)
    o0 = perc.observe("robot")  # the observation manager's sizing call (observation_manager.py:440), key 0
    assert torch.allclose(o0[:, 3], torch.zeros(4)), "construction poses: d = 0"
    env.face_off()              # env.reset() at the SAME key 0: reset events place the ducks ...
    perc.mark_reset(None)       # ... and the obs-manager reset marks every env (PerceptV2Obs.reset)
    assert env.common_step_counter == 0
    o1 = perc.observe("robot")  # first read after the forward
    assert torch.allclose(o1[:, 0], torch.ones(4)) and torch.allclose(o1[:, 3], torch.full((4,), 0.30), atol=1e-6)
    v = perc.views["robot"]
    assert torch.all(v.tick == 0), "no second step at key 0"
    assert torch.all(perc.pending == 0)


def test_two_reads_per_key_identical_and_views_step_once():
    env, perc = make(cam=P.CameraModel())  # full noise: equal reads prove no second draw
    perc.observe("robot")
    for _ in range(30):
        a = tick(env, perc)
        b = perc.observe("robot")
        assert torch.equal(a, b)
        assert torch.equal(perc.observe("opponent"), perc.observe("opponent"))
    assert torch.all(perc.views["robot"].tick == 30) and torch.all(perc.views["opponent"].tick == 30)


def test_masked_reset_touches_only_marked_envs():
    env, perc = make(n=4, cam=P.CameraModel())
    perc.observe("robot")
    for _ in range(7):
        tick(env, perc)
    v = perc.views["robot"]
    before = {k: getattr(v, k).clone() for k in ("hist", "phase", "tick", "beta", "dist", "age", "drift",
                                                   "burst_left", "rate", "has_pair", "cap_tick", "est_w",
                                                   "est_odom")}
    env.face_off(env_ids=ids(1, 3))
    perc.mark_reset(ids(1, 3))
    perc.observe("robot")
    assert v.tick.tolist() == [7, 0, 7, 0]
    keep = torch.tensor([True, False, True, False])
    for k, old in before.items():
        assert torch.equal(getattr(v, k)[keep], old[keep]), k
    assert torch.all(v.age[~keep] == 0) and torch.all(v.drift[~keep] == 0) and torch.all(v.rate[~keep] == 0)


def test_percept_v2_singleton_and_inference_mode():
    env = FakeEnv(2)
    sumo_state_v2(env)
    with torch.inference_mode():
        with pytest.raises(RuntimeError):
            P.percept_v2(env)
    perc = P.percept_v2(env)
    assert P.percept_v2(env) is perc and env._sumo_percept_v2 is perc
    assert getattr(env, "_sumo_percept", None) is None, "v1's percept slot is untouched"
    perc.observe("robot")
    with torch.inference_mode():  # the rollout: in-place writes on normal buffers
        for _ in range(3):
            tick(env, perc)
    perc.mark_reset(ids(0))      # outside inference mode again: a masked reset must still write
    tick(env, perc)
    assert not perc.views["robot"].tick.is_inference()


# --- closing speed ------------------------------------------------------------------------------------------------


def _detections(perc, viewer="robot"):
    return perc.views[viewer].age == 0


def test_range_rate_exact_on_noise_free_input():
    env, perc = make(n=3, cam=model(period=5, lag=(1, 3)))
    perc.observe("robot")
    v_away = torch.tensor([0.2, -0.1, 0.0])

    def move(e):
        e.scene["opponent"].data.root_link_pos_w[:, 0] += v_away * CTRL_DT

    detections = torch.zeros(3, dtype=torch.long)  # each env has its own detector phase
    for _ in range(60):
        o = tick(env, perc, move=move)
        detections += _detections(perc).long()
    v = perc.views["robot"]
    assert int(detections.min()) >= 5 and torch.all(v.has_pair)
    assert torch.allclose(v.rate[:, 0], v_away, atol=1e-4), "range rate = d(gap)/dt over the capture ticks"
    assert torch.allclose(v.rate[:, 1], torch.zeros(3), atol=1e-4)
    assert torch.allclose(o[:, 8], v_away, atol=1e-4) and torch.allclose(o[:, 9], torch.zeros(3), atol=1e-4)


def test_bearing_rate_exact_for_an_orbiting_opponent_and_for_own_rotation():
    env, perc = make(n=2, cam=model(period=4, lag=(2, 2)))
    w = torch.tensor([0.5, -0.5])
    rad = 0.4
    t = {"a": -0.4 * torch.sign(w)}

    def place(e):
        p = e.scene["robot"].data.root_link_pos_w[:, :2]
        e.scene["opponent"].data.root_link_pos_w[:, :2] = p + rad * torch.stack((torch.cos(t["a"]),
                                                                                  torch.sin(t["a"])), -1)

    place(env)
    perc.mark_reset(None)
    perc.observe("robot")

    def orbit(e):
        t["a"] = t["a"] + w * CTRL_DT
        place(e)

    for _ in range(40):
        tick(env, perc, move=orbit)
    v = perc.views["robot"]
    assert torch.allclose(v.rate[:, 1], w, atol=1e-4) and torch.allclose(v.rate[:, 0], torch.zeros(2), atol=1e-4)

    # own rotation, opponent fixed ahead: the trunk-frame bearing turns the other way
    env2, perc2 = make(n=1, cam=model(period=4, lag=(1, 1)))
    yaw = {"y": torch.tensor([-0.3])}
    env2.set_pose("robot", yaw=yaw["y"])
    perc2.mark_reset(None)
    perc2.observe("robot")

    def spin(e):
        yaw["y"] = yaw["y"] + 0.4 * CTRL_DT
        e.set_pose("robot", yaw=yaw["y"])

    for _ in range(30):
        tick(env2, perc2, move=spin)
    assert perc2.views["robot"].rate[0, 1].item() == pytest.approx(-0.4, abs=1e-4)


def test_rate_clipped_and_zero_without_a_pair():
    env, perc = make(n=2, cam=model(period=1, lag=(1, 1)))
    perc.observe("robot")

    def jump(e):
        e.scene["opponent"].data.root_link_pos_w[:, 0] += 0.2  # 10 m/s

    tick(env, perc, move=jump)
    o = tick(env, perc)
    assert torch.allclose(perc.views["robot"].rate[:, 0], torch.full((2,), RANGE_RATE_CLIP_MPS))
    # lose the track (opponent behind for > timeout), then one detection: no pair, zero rate
    behind = lambda e: e.set_pose("opponent", xy=(-0.6, 0.0))  # noqa: E731
    tick(env, perc, move=behind)
    for _ in range(TRACK_TIMEOUT_STEPS + 2):
        o = tick(env, perc)
    assert torch.all(o[:, 0] == 0) and torch.all(o[:, 8:] == 0)
    front = lambda e: e.set_pose("opponent", xy=(0.25, 0.0))  # noqa: E731
    tick(env, perc, move=front)   # the camera captured this pose; it lands next step (lag 1)
    o = tick(env, perc)
    v = perc.views["robot"]
    assert torch.all(o[:, 0] == 1) and torch.all(~v.has_pair) and torch.all(o[:, 8:] == 0)
    o = tick(env, perc)
    assert torch.all(v.has_pair) and torch.allclose(o[:, 8], torch.zeros(2), atol=1e-5)


# --- bursts -----------------------------------------------------------------------------------------------------


def test_bursts_block_hits_for_50_to_100_steps():
    env, perc = make(n=32, cam=model(period=1, lag=(1, 1), burst_p=1.0))
    perc.observe("robot")
    hits = []
    for _ in range(420):
        tick(env, perc)
        hits.append(_detections(perc).clone())
    hits = torch.stack(hits)  # (T, n)
    gaps = []
    for e in range(hits.shape[1]):
        steps = hits[:, e].nonzero().flatten().tolist()
        assert len(steps) >= 3
        gaps += [b - a for a, b in zip(steps, steps[1:])]
    # a burst of L steps blocks L hits, then the step it ends lets one through and the next burst starts at once
    assert min(gaps) >= BURST_STEPS[0] + 1 and max(gaps) <= BURST_STEPS[1] + 1, (min(gaps), max(gaps))
    assert min(gaps) <= BURST_STEPS[0] + 10 and max(gaps) >= BURST_STEPS[1] - 10, "lengths cover 50-100"
    # without bursts every frame is a hit
    env2, perc2 = make(n=4, cam=model(period=1, lag=(1, 1), burst_p=0.0))
    perc2.observe("robot")
    for _ in range(20):
        tick(env2, perc2)
        assert torch.all(_detections(perc2))


def test_burst_start_rate_and_reset_clears_bursts():
    torch.manual_seed(0)
    env, perc = make(n=2000, cam=P.CameraModel())
    perc.observe("robot")
    v = perc.views["opponent"]  # the opponent's view gets its own bursts too
    starts, free = 0, 0
    for _ in range(300):
        was_free = v.burst_left == 0
        tick(env, perc)
        starts += int((was_free & (v.burst_left > 0)).sum())
        free += int(was_free.sum())
    rate = starts / free
    assert rate == pytest.approx(BURST_RATE_HZ * CTRL_DT, rel=0.25), rate
    assert int((v.burst_left > 0).sum()) > 0
    perc.mark_reset(None)
    perc.observe("robot")
    assert torch.all(v.burst_left == 0) and torch.all(perc.views["robot"].burst_left == 0)


# --- observe, est_w, first detection -------------------------------------------------------------------------------


def test_observe_shape_and_zeros_when_invalid():
    env, perc = make(n=3, cam=P.CameraModel())
    o = perc.observe("robot")
    assert o.shape == (3, PERCEPT_V2_DIM) and torch.all(o[:, 0] == 1)
    env.set_pose("opponent", xy=(-0.5, 0.0))  # behind: no detection lands any more
    for _ in range(TRACK_TIMEOUT_STEPS):
        o = tick(env, perc)
    assert torch.all(o[:, [0, 1, 2, 3, 4, 8, 9]] == 0.0), "no track: every opponent column is 0"
    assert torch.all(o[:, 5] > 0) and torch.isfinite(o).all(), "own odometry columns stay"
    assert torch.allclose(o[:, 6] ** 2 + o[:, 7] ** 2, torch.ones(3), atol=1e-5)


def test_est_w_is_the_world_estimate():
    env, perc = make(n=4, cam=model(period=3, lag=(1, 2)), spacing=2.0)
    perc.observe("robot")
    opp_w = env.scene["opponent"].data.root_link_pos_w[:, :2]
    v = perc.views["robot"]
    assert torch.allclose(v.est_w, opp_w, atol=1e-5), "start detection, world frame (origins on a 2 m grid)"
    env.set_pose("opponent", xy=(0.35, 0.1))
    for _ in range(8):
        tick(env, perc)
    assert torch.allclose(v.est_w, env.scene["opponent"].data.root_link_pos_w[:, :2], atol=1e-5)
    env.set_pose("robot", yaw=0.2)  # a static scene with the viewer turned still estimates the true position
    for _ in range(8):
        tick(env, perc)
    assert torch.allclose(v.est_w, env.scene["opponent"].data.root_link_pos_w[:, :2], atol=1e-5)


def test_est_odom_is_the_estimate_in_the_odometry_frame():
    """est_odom = est_w moved into the viewer's odometry frame (env-local + drift), at the start detection and at
    every hit; odom_pose() is the frame of columns 5-7. With drift, the estimate is placed from the drifted pose (what
    the robot itself knows), and est_w stays the world estimate (replay)."""
    env, perc = make(n=3, cam=model(period=3, lag=(1, 2)), spacing=2.0)
    perc.observe("robot")
    v = perc.views["robot"]
    origins = env.scene.env_origins[:, :2]
    opp_local = env.scene["opponent"].data.root_link_pos_w[:, :2] - origins
    assert torch.allclose(v.est_odom, opp_local, atol=1e-5), "start detection: drift 0, the env-local position"
    p_hat, yaw = v.odom_pose()
    o = perc.observe("robot")
    assert torch.allclose(p_hat.norm(dim=-1) / 0.5, o[:, 5], atol=1e-6), "odom_pose is the frame of column 5"
    v.drift[:] = torch.tensor([[0.05, -0.02], [0.0, 0.0], [-0.03, 0.04]])   # the robot's odometry error
    env.set_pose("opponent", xy=(0.35, 0.1))
    for _ in range(8):
        tick(env, perc)
    opp_w = env.scene["opponent"].data.root_link_pos_w[:, :2]
    assert torch.allclose(v.est_w, opp_w, atol=1e-5), "est_w stays the world estimate"
    assert torch.allclose(v.est_odom, opp_w - origins + v.drift, atol=1e-5), "placed from the drifted pose"


def test_honest_camera_no_detection_while_tipped_over():
    """F12: no detection lands while the viewer is tilted past 40 deg, and no start detection is made then; the
    other view and upright envs are untouched, and detections resume once it is upright again."""
    env, perc = make(n=3, cam=model(period=1, lag=(1, 1)))
    perc.observe("robot")
    v = perc.views["robot"]
    assert torch.all(v.track_valid())
    env.set_pose("robot", tilt_deg=torch.tensor([39.0, 41.0, 90.0]))
    assert P.camera_upright(env.scene["robot"].data.projected_gravity_b[:, 2]).tolist() == [True, False, False]
    for _ in range(TRACK_TIMEOUT_STEPS + 2):
        tick(env, perc)
    assert v.track_valid().tolist() == [True, False, False], "tipped past 40 deg: the track times out, nothing lands"
    assert torch.all(perc.views["opponent"].track_valid()), "the opponent's own camera is upright and still sees"
    perc.mark_reset(None)
    env._sumo.bout_step.zero_()
    perc.observe("robot")
    assert v.track_valid().tolist() == [True, False, False] and v.first_hit_step.tolist() == [0, -1, -1], \
        "a bout that starts tipped over (a prone spawn) makes no start detection"
    env.set_pose("robot", tilt_deg=0.0)
    for _ in range(3):
        tick(env, perc)
    assert torch.all(v.track_valid()), "upright again: detections land"
    assert P.camera_upright(torch.tensor([float("nan")])).tolist() == [False]


def test_first_hit_step():
    env, perc = make(n=2, cam=model(period=1, lag=(1, 1)))
    env.set_pose("opponent", xy=(-0.5, 0.0), env_ids=ids(1))  # env 1 starts unseen
    perc.mark_reset(None)
    perc.observe("robot")
    v = perc.views["robot"]
    assert v.first_hit_step.tolist() == [0, -1], "a bout that starts in view: the start detection, bout_step 0"
    for _ in range(20):
        tick(env, perc)
    assert v.first_hit_step.tolist() == [0, -1]
    env.set_pose("opponent", xy=(0.15, 0.0), env_ids=ids(1))
    tick(env, perc)                # captured now, lands next step (lag 1)
    assert v.first_hit_step[1] == -1
    tick(env, perc)
    assert v.first_hit_step[1].item() == int(env._sumo.bout_step[1])
    first = v.first_hit_step.clone()
    for _ in range(5):
        tick(env, perc)
    assert torch.equal(v.first_hit_step, first), "kept for the rest of the bout"
    perc.mark_reset(ids(1))
    env._sumo.bout_step[1] = 0
    env.set_pose("opponent", xy=(-0.5, 0.0), env_ids=ids(1))
    perc.observe("robot")
    assert v.first_hit_step.tolist() == [0, -1], "reset per bout"


# --- the FakeEnv's mjlab step / reset order -------------------------------------------------------------------------


class _ObsTermAdapter:
    """What PerceptV2Obs does (the mjlab class itself is tested on the server below)."""

    def __init__(self, env):
        self._percept = P.percept_v2(env)

    def __call__(self, env, viewer="robot"):
        return self._percept.observe(viewer)

    def reset(self, env_ids=None):
        self._percept.mark_reset(env_ids)


def _run_mjlab_order(obs_term_factory):
    env = FakeEnv(4)
    sumo_state_v2(env)
    for name in ("robot", "opponent"):
        env.set_pose(name, xy=(0.0, 0.0))
    P.percept_v2(env, model(period=5, lag=(1, 1)))
    term = obs_term_factory(env)
    env.observation_manager.add("percept_v2", term, viewer="robot")
    env.event_manager.add("reset_base", lambda e, env_ids: e.face_off(env_ids=env_ids))
    env.observation_manager.sizing_call()                    # construction, key 0
    obs, _ = env.reset()                                     # RslRlVecEnvWrapper.__init__, same key 0
    assert torch.allclose(obs["actor"][:, 3], torch.full((4,), 0.30), atol=1e-5), "no stale d ~ 0 start"
    v = env._sumo_percept_v2.views["robot"]
    for _ in range(5):
        env.step()
    assert torch.all(v.tick == 5)
    term_mask = torch.tensor([False, False, True, False])
    env.step(terminate=term_mask)                            # env 2 resets: its view starts over after the forward
    assert v.tick.tolist() == [6, 6, 0, 6]
    trace = env.trace[env.trace.index("reset:observations:percept_v2"):]
    assert trace.index("forward") < trace.index("observation:percept_v2")


def test_mjlab_order_with_the_fake_env():
    _run_mjlab_order(_ObsTermAdapter)


# --- server: v1 parity and the mjlab term ----------------------------------------------------------------------------


def _v1_view_cls():
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    import mjlab.tasks  # noqa: F401  (first: the import-order pitfall noted in tests/v2/test_geom.py)
    from duck_sumo.perception import _View
    return _View


def test_view_copy_matches_v1_view_with_bursts_off():
    View = _v1_view_cls()
    env = FakeEnv(64, spacing=2.0)
    sumo_state_v2(env)
    g = torch.Generator().manual_seed(11)
    # varied poses and head angles, a few envs out of view
    env.set_pose("robot", xy=(torch.rand(64, 2, generator=g) - 0.5) * 0.4,
                 yaw=(torch.rand(64, generator=g) * 2 - 1) * math.pi)
    env.set_pose("opponent", xy=(torch.rand(64, 2, generator=g) - 0.5) * 0.6)
    env.scene["robot"].data.joint_pos[:, HEAD_YAW_INDEX] = (torch.rand(64, generator=g) - 0.5) * 0.8
    torch.manual_seed(5)
    v1 = View(env, "robot")
    torch.manual_seed(5)
    v2 = P._ViewV2(env, "robot", P.CameraModel(burst_p=0.0))
    assert v1.head_yaw == v2.head_yaw
    torch.manual_seed(6)
    v1.reset(torch.arange(64))
    torch.manual_seed(6)
    v2.reset(torch.ones(64, dtype=torch.bool))
    for step in range(80):
        if step % 7 == 0:
            env.set_pose("opponent", xy=(torch.rand(64, 2, generator=g) - 0.5) * 0.6)
        torch.manual_seed(100 + step)
        v1.step()
        torch.manual_seed(100 + step)
        v2.step()
        for k in ("hist", "phase", "tick", "beta", "dist", "age", "drift"):
            assert torch.equal(getattr(v1, k), getattr(v2, k)), (step, k)
        assert torch.allclose(v1.observe(), v2.observe()[:, :8], atol=1e-6)
        assert torch.allclose(v1._truth(), v2._truth(), atol=1e-6)


def test_perceptv2obs_term_on_the_fake_env():
    pytest.importorskip("mjlab")
    from duck_sumo.v2 import perception as real

    env = FakeEnv(3)
    term = real.PerceptV2Obs(cfg=None, env=env)
    assert type(env._sumo).__name__ == "SumoStateV2", "the term creates the v2 state first"
    out = term(env, viewer="robot")
    assert out.shape == (3, PERCEPT_V2_DIM)
    perc = real.percept_v2(env)
    term.reset(env_ids=ids(2))
    assert perc.pending.tolist() == [False, False, True]
    term(env, viewer="opponent")
    assert not perc.pending.any()

    _run_mjlab_order(lambda e: real.PerceptV2Obs(cfg=None, env=e))


# --- review fixes: the first pair after a reset, the pre-physics read after a counter jump ----------------------------


def test_first_pair_after_reset_needs_half_a_period():
    """Stationary ducks 0.30 m apart, the default noisy camera (no bursts, no dropout): the start detection
    (captured at the reset) pairs only with a frame captured >= pair_min_ticks later, so the first closing speed of
    a bout is never noise over one or two ticks (it saturated the 1.5 m/s clip in half of those envs)."""
    torch.manual_seed(0)
    n = 4000
    env = FakeEnv(n, spacing=0.0)
    env.face_off(sep=0.30)
    st = sumo_state_v2(env)
    cam = P.CameraModel(dropout=0.0, burst_p=0.0, drift_step=0.0)
    assert cam.pair_min_ticks == 12 and model(period=1).pair_min_ticks == 1 and model(period=5).pair_min_ticks == 2
    perc = P.PerceptV2(env, cam)
    perc.observe("robot")                      # resets every env at key 0 (the start detection, cap_tick 0)
    v = perc.views["robot"]
    first_rate = torch.zeros(n, 2)
    first_gap = torch.full((n,), -1, dtype=torch.long)
    done = torch.zeros(n, dtype=torch.bool)
    col8_at_26 = None
    for t in range(1, 61):
        cap_before = v.cap_tick.clone()
        env.common_step_counter += 1
        st.bout_step += 1
        o = perc.observe("robot")
        new = v.has_pair & (v.cap_tick != cap_before) & ~done
        first_rate[new] = v.rate[new]
        first_gap[new] = (v.cap_tick - cap_before)[new]
        done |= new
        if t == 26:
            col8_at_26 = o[:, 8].clone()
    assert bool(done.all()), "every env pairs within two frames"
    assert int(first_gap.min()) >= cam.pair_min_ticks
    assert float(first_rate[:, 0].abs().mean()) < 0.15, "true rate 0: the first pair is a 12+ tick difference"
    assert float((first_rate[:, 0].abs() >= RANGE_RATE_CLIP_MPS - 1e-3).float().mean()) == 0.0
    assert float((col8_at_26.abs() > 0.5).float().mean()) < 0.02, "the first live step sees no spurious closing"


def test_pre_physics_read_after_a_counter_jump_does_not_step_the_views():
    """A resume or play start: the wrapper's reset reads at key 0, then runner.load sets common_step_counter = K.
    The opponent action term's read in process_actions (advance=False) leaves the views alone; the first read
    after the forward steps them exactly once."""
    env, perc = make(n=3, cam=model(period=25))
    perc.observe("robot")                      # construction sizing read / the wrapper's reset, key 0
    v = perc.views["robot"]
    tick0 = v.tick.clone()
    env.common_step_counter = 720              # runner.load (mjlab rl/runner.py:138-139)
    perc.observe("opponent", advance=False)    # process_actions, before physics
    assert torch.equal(v.tick, tick0) and perc._key == 0
    o = tick(env, perc)                        # physics, counter 721, the twist command reads after the forward
    assert torch.equal(v.tick, tick0 + 1) and perc._key == 721 and o.shape == (3, PERCEPT_V2_DIM)
    perc.observe("opponent", advance=False)    # the next step's process_actions: same key, nothing moves
    assert torch.equal(v.tick, tick0 + 1)
