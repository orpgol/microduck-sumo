"""duck_sumo/v2/rewards.py: fallen and camera gates, the fallen tax, the gamma-correct push, the in-view reward and
the yaw-free head terms (plan 5.2, 9.1).

Two halves:
- The pure math (the part of rewards.py above its mjlab marker, executed as a namespace, the tests/test_brain.py
  convention) on the laptop's Python 3.9 + torch 2.5.
- The mjlab terms (GatedTerm, FallenTax, PushPotentialV2, HeadPoseBiasNoYaw, head_pose_tracking_no_yaw,
  opponent_in_view, head_yaw_soft_limit) on tests/v2/fakes.FakeEnv. They import the whole module and skip without
  mjlab (server). WP3's duck_sumo.v2.perception is replaced by a stand-in module in sys.modules, so these tests do
  not depend on it.
    python3 -I -m pytest -q tests/v2/test_rewards_v2.py
"""

import ast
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

from fakes import HEAD_YAW_INDEX, JOINT_NAMES, FakeCommandTerm, FakeEnv, ids  # noqa: E402

from duck_sumo.v2 import constants as C  # noqa: E402

REWARDS_PY = ROOT / "duck_sumo" / "v2" / "rewards.py"
MARKER = "\n# >>> mjlab part <<<"
PURE_IMPORTS = {"__future__", "typing", "torch", "math", "duck_sumo.v2.constants", "duck_sumo.v2.geom"}
GAMMA = C.V2_GAMMA
DT = C.CTRL_DT


def _load_head(path: Path) -> dict:
    """The file up to its mjlab marker, executed as a module namespace."""
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{path.name} must hold exactly one mjlab marker line"
    ns = {"__name__": f"{path.stem}_head", "__file__": str(path)}
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), ns)  # noqa: S102 - our own source file
    return ns


W = _load_head(REWARDS_PY)


def test_pure_part_imports_only_allowed_modules():
    head = REWARDS_PY.read_text().split(MARKER, 1)[0]
    found = set()
    for node in ast.walk(ast.parse(head)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module)
    assert found <= PURE_IMPORTS, found - PURE_IMPORTS


# --- Gates and the tax ---------------------------------------------------------------------------------------


def test_engagement_ramp():
    d = torch.tensor([0.0, 0.15, 0.275, 0.40, 1.2])
    assert W["engagement"](d).tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])


def test_gate_scale_fallen_and_camera():
    fallen = torch.tensor([False, True, False, True])
    assert W["gate_scale"](fallen, 0.0).tolist() == [1.0, 0.0, 1.0, 0.0]
    assert W["gate_scale"](fallen, 0.1).tolist() == pytest.approx([1.0, 0.1, 1.0, 0.1])
    track = torch.tensor([True, True, False, True])
    d = torch.tensor([0.5, 0.5, 0.5, 0.275])
    assert W["gate_scale"](fallen, 0.1, track, d).tolist() == pytest.approx([1.0, 0.1, 0.0, 0.05])
    close = W["gate_scale"](torch.zeros(3, dtype=torch.bool), 0.0, torch.ones(3, dtype=torch.bool),
                            torch.tensor([0.10, 0.20, 0.35]))
    assert close.tolist() == pytest.approx([0.0, 0.2, 0.8])


def test_fallen_tax_hysteresis():
    armed = torch.zeros(1, dtype=torch.bool)
    # (raw_fallen, raw_up) -> armed after the step
    seq = [((False, True), False),   # standing: never armed
           ((False, False), False),  # a crouch on its own does not arm
           ((True, False), True),    # a fall arms
           ((False, False), True),   # the crouch under 40 deg is no free rest: still armed
           ((False, False), True),
           ((False, True), False),   # genuinely up (tilt < 25, z > 0.09): released at once, no hold
           ((False, False), False)]  # crouching again after the stand: not armed
    for (f, u), expected in seq:
        W["fallen_tax_step"](armed, torch.tensor([f]), torch.tensor([u]))
        assert bool(armed) is expected


# --- Push potential ----------------------------------------------------------------------------------------


def _discounted(values, gamma):
    return sum(v * gamma ** t for t, v in enumerate(values))


def _run_bouts(phis, ends, gamma=GAMMA):
    """Drive push_potential_step over per-env Phi sequences with resets where `ends` (both (T, n)); returns the
    discounted push sum (out * dt, discounted from each bout's first step) and Phi at that first step, per bout."""
    T, n = phis.shape
    prev = torch.full((n,), float("nan"))
    sums, firsts = [], []
    cur = [[] for _ in range(n)]
    first = [None] * n
    for t in range(T):
        out = W["push_potential_step"](prev, phis[t], ends[t], gamma, DT)
        for e in range(n):
            if first[e] is None:
                first[e] = float(phis[t, e])
            cur[e].append(float(out[e]) * DT)
            if bool(ends[t, e]):
                sums.append(_discounted(cur[e], gamma))
                firsts.append(first[e])
                cur[e], first[e] = [], None
        prev[ends[t]] = float("nan")  # the term's reset (reward reset in _reset_idx, after the rewards)
    return sums, firsts


def test_void_bout_push_sum_is_minus_phi_at_start():
    """A void: the opponent wanders out with the learner at the centre. v1's dPhi/dt would pay ~ +8 for it
    (critique C2-3); the gamma-correct potential pays -Phi(start) whatever the path."""
    T = 120
    r_self = torch.full((T,), 0.15)
    r_opp = torch.linspace(0.15, 0.52, T)
    phi = W["potential"](r_self, r_opp, C.PUSH_SCALE_M).reshape(T, 1).float()
    ends = torch.zeros(T, 1, dtype=torch.bool)
    ends[-1] = True
    sums, firsts = _run_bouts(phi, ends)
    assert len(sums) == 1
    assert sums[0] == pytest.approx(-firsts[0], abs=1e-4)
    assert abs(sums[0]) < 0.01  # Phi(start) = 0 at a symmetric start: the void pays ~nothing


def test_any_bout_push_sum_is_minus_phi_at_start():
    g = torch.Generator().manual_seed(1)
    T, n = 600, 16
    phis = (torch.rand(T, n, generator=g) * 2.0 - 1.0).cumsum(0) * 0.05
    ends = torch.rand(T, n, generator=g) < 0.02
    ends[0, 0] = True   # a bout that ends on its first step
    ends[1, 0] = True   # and one more
    ends[-1] = True
    sums, firsts = _run_bouts(phis, ends)
    assert len(sums) > 2 * n
    for s, f in zip(sums, firsts):
        assert s == pytest.approx(-f, abs=2e-4)


def test_push_step_values():
    prev = torch.tensor([float("nan"), 0.2, 0.2])
    phi = torch.tensor([0.5, 0.3, 0.3])
    done = torch.tensor([False, False, True])
    out = W["push_potential_step"](prev, phi, done, 0.9, 0.5)
    assert out.tolist() == pytest.approx([(0.9 * 0.5 - 0.5) / 0.5, (0.9 * 0.3 - 0.2) / 0.5, -0.2 / 0.5])
    assert prev.tolist() == pytest.approx([0.5, 0.3, 0.3])


# --- In view, head ----------------------------------------------------------------------------------------------


def test_in_view_smooth_and_hard():
    hf = W["HALF_FOV_RAD"]
    assert hf == pytest.approx(math.radians(C.CAM_HFOV_DEG) / 2)
    beta = torch.tensor([0.0, hf / 2, -hf / 2, hf * 0.999, hf * 1.01, -math.pi])
    one = torch.ones(6, dtype=torch.bool)
    near = torch.full((6,), 0.5)
    smooth = W["in_view_value"](beta, near, one, ~one, True)
    assert smooth.tolist() == pytest.approx([1.0, 0.5, 0.5, 0.001, 0.0, 0.0], abs=1e-4)
    hard = W["in_view_value"](beta, near, one, ~one, False)
    assert hard.tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_in_view_gated_by_range_live_and_fallen():
    beta = torch.zeros(4)
    dist = torch.tensor([0.5, C.CAM_MAX_RANGE_M + 0.01, 0.5, 0.5])
    live = torch.tensor([True, True, False, True])
    fallen = torch.tensor([False, False, False, True])
    assert W["in_view_value"](beta, dist, live, fallen).tolist() == [1.0, 0.0, 0.0, 0.0]


def _head_args(n=3):
    names = list(JOINT_NAMES)
    neck = [names.index(k) for k in ("neck_pitch", "head_pitch", "head_roll")]
    return (torch.tensor(neck), torch.zeros(3, dtype=torch.long), torch.zeros(3),
            torch.tensor(W["HEAD_CMD_COLS_NO_YAW"]))


def test_head_terms_ignore_head_yaw():
    n = 4
    q = torch.zeros(n, len(JOINT_NAMES))
    default = torch.zeros_like(q)
    cmd = torch.zeros(n, 4)
    ids_, bl, mask, cols = _head_args()
    base = W["head_error"](q, default, cmd, ids_, bl, mask, cols)
    assert W["head_track_value"](base, 0.5).tolist() == pytest.approx([1.0] * n)
    q[:, HEAD_YAW_INDEX] = torch.tensor([0.0, 0.5, 1.2, -1.5])  # turn the head
    cmd[:, 2] = torch.tensor([0.0, -1.0, 0.3, 1.0])            # and command any yaw
    err = W["head_error"](q, default, cmd, ids_, bl, mask, cols)
    assert torch.equal(err, base) and W["head_track_value"](err, 0.5).tolist() == pytest.approx([1.0] * n)
    q[:, JOINT_NAMES.index("neck_pitch")] = 0.5  # a neck error still counts
    err = W["head_error"](q, default, cmd, ids_, bl, mask, cols)
    assert W["head_track_value"](err, 0.5).tolist() == pytest.approx([(math.exp(-1.0) + 2) / 3] * n)


def test_head_error_reads_through_backlash():
    q = torch.zeros(1, 16)
    q[0, 2], q[0, 14] = 0.1, 0.05  # servo 2 plus its backlash joint 14
    err = W["head_error"](q, torch.zeros(1, 16), torch.zeros(1, 4), torch.tensor([2, 3, 4]),
                          torch.tensor([14, 0, 0]), torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0, 1, 3]))
    assert err[0].tolist() == pytest.approx([0.15, 0.0, 0.0])


def test_bias_ema_step_gated():
    ema = torch.zeros(2, 3)
    err = torch.tensor([[0.2, -0.1, 0.0], [0.2, -0.1, 0.0]])
    gate = torch.tensor([1.0, 0.0])
    alpha = 0.02
    out = W["bias_ema_step"](ema, err, gate, alpha)
    assert ema[0].tolist() == pytest.approx([0.004, -0.002, 0.0]) and ema[1].tolist() == [0.0, 0.0, 0.0]
    assert out.tolist() == pytest.approx([-0.002, 0.0])
    ema[1] = torch.tensor([0.3, 0.3, 0.3])
    W["bias_ema_step"](ema, err, gate, alpha)
    assert ema[1].tolist() == pytest.approx([0.3 * 0.98] * 3)  # fallen: the EMA decays, nothing is charged


def test_soft_limit():
    q = torch.tensor([0.0, 1.0, 1.57, -1.77, 2.07])
    assert W["soft_limit_value"](q, 1.57).tolist() == pytest.approx([0.0, 0.0, 0.0, 0.04, 0.25], abs=1e-6)


# =================================================================================================================
# The mjlab terms on FakeEnv (server: needs mjlab to import the module)
# =================================================================================================================


class _FakeView:
    """Stands in for WP3's _ViewV2: the two buffers the camera gate reads."""

    def __init__(self, n):
        self.valid = torch.zeros(n, dtype=torch.bool)
        self.dist = torch.zeros(n)

    def track_valid(self):
        return self.valid


class _FakePercept:
    def __init__(self, n):
        self.views = {"robot": _FakeView(n), "opponent": _FakeView(n)}
        self.advances = 0

    def view(self, viewer):  # the advancing accessor: the reward phase must not use it
        self.advances += 1
        return self.views[viewer]

    def observe(self, viewer):
        self.advances += 1
        raise AssertionError("rewards must not advance the percept")


@pytest.fixture
def rw(monkeypatch):
    pytest.importorskip("mjlab")
    for name in (C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL):
        monkeypatch.delenv(name, raising=False)
    fake = types.ModuleType("duck_sumo.v2.perception")
    fake.truth = {}

    def percept_v2(env):
        obj = getattr(env, "_sumo_percept_v2", None)
        if obj is None:
            obj = env._sumo_percept_v2 = _FakePercept(env.num_envs)
        return obj

    def camera_truth(env, viewer):
        return fake.truth["beta"], fake.truth["dist"]

    fake.percept_v2, fake.camera_truth = percept_v2, camera_truth
    monkeypatch.setitem(sys.modules, "duck_sumo.v2.perception", fake)
    import duck_sumo.v2.rewards as module

    module.fake_perception = fake
    return module


def _cfg(rw, func, weight=1.0, **params):
    from mjlab.managers import RewardTermCfg

    return RewardTermCfg(func=func, weight=weight, params=params)


def _const(env, value=2.0):
    return torch.full((env.num_envs,), value)


def test_gated_function_term_fallen_scales(rw):
    env = FakeEnv(4)
    for scale in (0.0, 0.1):
        term = rw.GatedTerm(_cfg(rw, rw.GatedTerm, inner_func=_const, inner_params={"value": 2.0},
                                 fallen_scale=scale), env)
        env.face_off()
        env.set_pose("robot", tilt_deg=60.0, env_ids=ids(1))   # toppled
        env.set_pose("robot", z=0.05, env_ids=ids(2))          # sitting low
        env.set_pose("robot", tilt_deg=30.0, env_ids=ids(3))   # a lean under the gate: full pay
        out = term(env, inner_func=_const, inner_params={"value": 2.0}, fallen_scale=scale)
        assert out.tolist() == pytest.approx([2.0, 2.0 * scale, 2.0 * scale, 2.0])
        env.set_pose("opponent", tilt_deg=90.0)  # the opponent's state never gates the learner's terms
        assert term(env, inner_func=_const, fallen_scale=scale).tolist() == pytest.approx(out.tolist())


def test_gated_class_term_built_with_a_cfg_copy_and_reset_forwarded(rw):
    from mjlab.managers import SceneEntityCfg

    calls = {}

    class Resolving(SceneEntityCfg):
        def resolve(self, scene):
            self.joint_names = ("resolved",)

    class Inner:
        def __init__(self, cfg, env):
            calls["cfg"] = cfg
            calls["init_asset"] = cfg.params["asset_cfg"]

        def __call__(self, env, scale, asset_cfg):
            calls["call"] = (scale, asset_cfg)
            return torch.full((env.num_envs,), scale)

        def reset(self, env_ids=None):
            calls["reset"] = env_ids

    env = FakeEnv(3)
    asset = Resolving("robot")
    params = {"inner_func": Inner, "inner_params": {"scale": 3.0, "asset_cfg": asset}, "fallen_scale": 0.1}
    cfg = _cfg(rw, rw.GatedTerm, weight=-0.5, **params)
    term = rw.GatedTerm(cfg, env)
    assert calls["cfg"].weight == -0.5 and calls["cfg"].func is Inner
    assert calls["init_asset"] is not asset and calls["init_asset"].joint_names == ("resolved",)
    assert asset.joint_names is None  # the cfg's own params stay untouched (deep copy)
    env.set_pose("robot", tilt_deg=80.0, env_ids=ids(0))
    out = term(env, **cfg.params)
    assert out.tolist() == pytest.approx([0.3, 3.0, 3.0])
    assert calls["call"][1] is calls["init_asset"]
    term.reset(env_ids=ids(2))
    assert calls["reset"].tolist() == [2]


def test_gated_term_in_the_reward_manager_flow(rw):
    """Through FakeEnv's reward manager (reward_manager.py:125 call shape) and reset (:112-113)."""
    resets = []

    class Inner:
        def __init__(self, cfg, env):
            pass

        def __call__(self, env):
            return torch.ones(env.num_envs)

        def reset(self, env_ids=None):
            resets.append(env_ids)

    env = FakeEnv(2, max_episode_length=5)
    cfg = _cfg(rw, rw.GatedTerm, inner_func=Inner, inner_params={}, fallen_scale=0.0)
    env.reward_manager.add("pose", rw.GatedTerm(cfg, env), **cfg.params)
    env.reset()
    env.run(5)
    assert env.reward_manager.last["pose"].tolist() == [1.0, 1.0]
    assert len(resets) == 2  # the initial reset and the time-out


def test_camera_gate_reads_the_view_without_advancing(rw):
    env = FakeEnv(4)
    cfg = _cfg(rw, rw.GatedTerm, inner_func=_const, inner_params={}, fallen_scale=0.0, camera_gate=True)
    term = rw.GatedTerm(cfg, env)
    percept = env._sumo_percept_v2  # created in __init__ (outside inference mode)
    view = percept.views["robot"]
    view.valid[:] = torch.tensor([False, True, True, True])
    view.dist[:] = torch.tensor([1.0, 1.0, 0.275, 0.10])
    out = term(env, **cfg.params)
    assert out.tolist() == pytest.approx([0.0, 2.0, 1.0, 0.0])  # no track; far; half-engaged; too close
    env.set_pose("robot", tilt_deg=70.0, env_ids=ids(1))
    assert term(env, **cfg.params).tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0])
    assert percept.advances == 0


def test_fallen_tax_term(rw):
    env = FakeEnv(2)
    tax = rw.FallenTax(_cfg(rw, rw.FallenTax), env)
    assert not tax.armed.is_inference()
    assert tax(env).tolist() == [0.0, 0.0]
    env.set_pose("robot", tilt_deg=60.0, env_ids=ids(0))
    assert tax(env).tolist() == [1.0, 0.0]
    env.set_pose("robot", tilt_deg=30.0, env_ids=ids(0))  # crouch: still taxed
    assert tax(env).tolist() == [1.0, 0.0]
    env.set_pose("robot", tilt_deg=10.0, z=0.085, env_ids=ids(0))  # upright but below 0.09: still taxed
    assert tax(env).tolist() == [1.0, 0.0]
    env.set_pose("robot", tilt_deg=10.0, z=0.11, env_ids=ids(0))  # up: released
    assert tax(env).tolist() == [0.0, 0.0]
    env.set_pose("robot", tilt_deg=60.0, env_ids=ids(0, 1))
    with torch.inference_mode():  # the rollout
        tax(env)
    tax.reset(env_ids=ids(1))  # outside inference mode: the buffer is a normal tensor
    assert tax.armed.tolist() == [True, False]


def test_push_potential_v2_in_fake_env_bouts(rw):
    """The referee measures the radii, the push term pays gamma-correct shaping; over each bout the discounted push
    sum is -Phi at the bout's first step (critique C2-3), voids and timeouts included."""
    from mjlab.managers import TerminationTermCfg

    import duck_sumo.v2.referee as ref

    env = FakeEnv(3, max_episode_length=C.SETTLE_STEPS + 60)
    params = {"ring_radius": C.RING_RADIUS_M, "settle_steps": C.SETTLE_STEPS, "contact_sensor": "duck_contact"}
    referee = ref.SumoRefereeV2(TerminationTermCfg(func=ref.SumoRefereeV2, params=params), env)
    st = env._sumo
    env.termination_manager.add("referee", referee, **params)
    env.termination_manager.add("sumo_void", lambda env: st.void)
    env.termination_manager.add("sumo_win", lambda env: st.win)
    env.termination_manager.add("sumo_loss", lambda env: st.loss)
    cfg = _cfg(rw, rw.PushPotentialV2, weight=C.W_PUSH, scale=C.PUSH_SCALE_M, gamma=GAMMA)
    push = rw.PushPotentialV2(cfg, env)
    env.reward_manager.add("push", push, weight=C.W_PUSH, **cfg.params)
    env.reset()
    g = torch.Generator().manual_seed(3)
    speed = torch.tensor([0.012, -0.004, 0.0])  # env 0: opponent walks out (void); 1: learner backs out; 2: time-up

    def physics(env):
        env.scene["opponent"].data.root_link_pos_w[0, 0] += float(speed[0])
        env.scene["robot"].data.root_link_pos_w[1, 0] += float(speed[1]) * 3
        jitter = (torch.rand(3, 2, generator=g) - 0.5) * 0.004
        env.scene["opponent"].data.root_link_pos_w[:, :2] += jitter

    bouts = {e: [] for e in range(3)}
    firsts = {e: None for e in range(3)}
    done_sums = {e: [] for e in range(3)}
    for _ in range(3 * (C.SETTLE_STEPS + 60)):
        env.step(physics=physics)
        out = env.reward_manager.last["push"]
        for e in range(3):
            if firsts[e] is None:
                firsts[e] = float((st.r_opp[e] - st.r_self[e]) / C.PUSH_SCALE_M) if not bool(env.reset_buf[e]) \
                    else float("nan")
            bouts[e].append(float(out[e]) * env.step_dt)
            if bool(env.reset_buf[e]):
                done_sums[e].append((_discounted(bouts[e], GAMMA), firsts[e]))
                bouts[e], firsts[e] = [], None
        if all(len(v) >= 2 for v in done_sums.values()):
            break
    for e in range(3):
        assert len(done_sums[e]) >= 2
        for s, f in done_sums[e][1:]:  # the first bout started from the construction-time pose
            assert s == pytest.approx(-f, abs=1e-3)


def test_push_potential_first_step_after_reset_uses_the_sentinel(rw):
    env = FakeEnv(1)
    push = rw.PushPotentialV2(_cfg(rw, rw.PushPotentialV2), env)
    st = env._sumo
    st.r_self.fill_(0.1)
    st.r_opp.fill_(0.3)
    out = push(env, scale=0.5, gamma=0.9)
    assert float(out) == pytest.approx((0.9 * 0.4 - 0.4) / env.step_dt)
    st.r_opp.fill_(0.35)
    env.reset_buf[:] = True
    assert float(push(env, scale=0.5, gamma=0.9)) == pytest.approx(-0.4 / env.step_dt)  # Phi(terminal) = 0
    push.reset(env_ids=ids(0))
    assert math.isnan(float(push._prev[0]))


def _head_env(n=3):
    env = FakeEnv(n)
    env.command_manager.add_term("head_pose", FakeCommandTerm(env, 4))
    return env


def test_head_pose_tracking_no_yaw(rw):
    env = _head_env()
    q = env.scene["robot"].data.joint_pos
    cmd = env.command_manager.get_command("head_pose")
    with torch.inference_mode():  # first call inside the rollout: the cached indices must be normal tensors
        out = rw.head_pose_tracking_no_yaw(env, command_name="head_pose", std=0.5)
    assert out.tolist() == pytest.approx([1.0] * 3)
    assert not env._sumo_v2_head_joints.ids.is_inference()
    assert env._sumo_v2_head_joints.yaw == HEAD_YAW_INDEX
    q[:, HEAD_YAW_INDEX] += torch.tensor([0.4, -1.0, 1.4])
    cmd[:, 2] = torch.tensor([1.0, 0.0, -1.0])
    assert rw.head_pose_tracking_no_yaw(env, "head_pose", 0.5).tolist() == pytest.approx([1.0] * 3)
    cmd[:, 0] = 0.5  # neck_pitch commanded up, not followed
    expected = (math.exp(-1.0) + 2.0) / 3.0
    assert rw.head_pose_tracking_no_yaw(env, "head_pose", 0.5).tolist() == pytest.approx([expected] * 3)


def test_head_pose_bias_no_yaw(rw):
    env = _head_env(2)
    term = rw.HeadPoseBiasNoYaw(_cfg(rw, rw.HeadPoseBiasNoYaw, weight=0.0, command_name="head_pose"), env)
    q = env.scene["robot"].data.joint_pos
    q[:, HEAD_YAW_INDEX] = 1.2  # head turned: no bias charged
    for _ in range(50):
        out = term(env, command_name="head_pose", tau_s=1.0)
    assert out.tolist() == pytest.approx([0.0, 0.0])
    q[:, JOINT_NAMES.index("head_pitch")] -= 0.3  # a droop
    env.set_pose("robot", tilt_deg=70.0, env_ids=ids(1))  # env 1 fallen: gated
    alpha = env.step_dt / 1.0
    for k in range(1, 4):
        out = term(env, command_name="head_pose", tau_s=1.0)
        ema = 0.3 * (1.0 - (1.0 - alpha) ** k)
        assert out.tolist() == pytest.approx([-ema / 3.0, 0.0], abs=1e-6)
    term.reset(env_ids=ids(0))
    assert term._ema[0].tolist() == [0.0, 0.0, 0.0]


def test_opponent_in_view(rw):
    env = FakeEnv(4)
    st = rw.sumo_state_v2(env)
    hf = math.radians(C.CAM_HFOV_DEG) / 2
    rw.fake_perception.truth.update(beta=torch.tensor([0.0, hf / 2, 0.0, 0.0]),
                                    dist=torch.tensor([0.4, 0.4, 0.4, 2.0]))
    assert rw.opponent_in_view(env).tolist() == [0.0] * 4  # bout_step 0: not live
    st.bout_step.fill_(C.SETTLE_STEPS + 1)
    env.set_pose("robot", tilt_deg=80.0, env_ids=ids(2))
    assert rw.opponent_in_view(env).tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0])
    assert rw.opponent_in_view(env, smooth=False).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_head_yaw_soft_limit(rw):
    env = FakeEnv(2)
    env.scene["robot"].data.joint_pos[:, HEAD_YAW_INDEX] = torch.tensor([1.0, -1.77])
    assert rw.head_yaw_soft_limit(env, limit_rad=1.57).tolist() == pytest.approx([0.0, 0.04], abs=1e-6)


def test_v2_terms_refuse_a_v1_state(rw):
    from duck_sumo.state import SumoState

    env = FakeEnv(2)
    env._sumo = SumoState.create(2, "cpu")
    with pytest.raises(TypeError, match="v1 state created first"):
        rw.FallenTax(_cfg(rw, rw.FallenTax), env)


# --- Against WP3's real duck_sumo.v2.perception (server: needs mjlab) ----------------------------------------


@pytest.fixture
def rw_real(monkeypatch):
    pytest.importorskip("mjlab")
    for name in (C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL):
        monkeypatch.delenv(name, raising=False)
    import duck_sumo.v2.perception as perception
    import duck_sumo.v2.rewards as module

    return module, perception


def test_camera_gate_with_the_real_percept(rw_real):
    rw, perception = rw_real
    env = FakeEnv(3)
    cfg = _cfg(rw, rw.GatedTerm, inner_func=_const, inner_params={}, fallen_scale=0.0, camera_gate=True)
    term = rw.GatedTerm(cfg, env)
    percept = perception.percept_v2(env)
    assert env._sumo_percept_v2 is percept
    key = percept._key
    assert term(env, **cfg.params).tolist() == [0.0, 0.0, 0.0]  # no track yet (age at the timeout)
    view = percept.views["robot"]
    view.age[:] = 0
    view.dist[:] = torch.tensor([1.0, 0.275, 0.1])
    assert term(env, **cfg.params).tolist() == pytest.approx([2.0, 1.0, 0.0])
    assert percept._key == key  # the reward never advanced the percept


def test_in_view_with_the_real_camera_truth(rw_real):
    rw, _ = rw_real
    env = FakeEnv(3)  # face-off: the opponent dead ahead
    rw.sumo_state_v2(env).bout_step.fill_(C.SETTLE_STEPS + 1)
    hf = math.radians(C.CAM_HFOV_DEG) / 2
    env.scene["robot"].data.joint_pos[:, HEAD_YAW_INDEX] = torch.tensor([0.0, hf / 2, hf * 1.5])
    assert rw.opponent_in_view(env).tolist() == pytest.approx([1.0, 0.5, 0.0], abs=1e-4)
