"""duck_sumo/v2/spawn.py: the seven start scenarios and StartScenarioEvent (plan 5.3; plan 9.1, row test_spawn).

Laptop (Python 3.9, torch 2.5): the part above spawn.py's mjlab marker, executed as a namespace (the
tests/test_brain.py:27-32 pattern). It covers each scenario's geometry over 10k samples, the r <= 0.42 bound, the
start_unseen shares (side_on >= 99 %, standard <= 1 %), the releases, the statue, bench -> standard, the ENV_SCENARIO
pin (bench envs included), and `start_bout` writing poses and state on tests/v2/fakes.FakeEnv, whose env origins
are not zero. Server (mjlab, skipped elsewhere): the StartScenarioEvent class through mjlab's real EventManager,
the first-creator rule, and the pin and shares read at construction.
    python3 -I -m pytest -q tests/v2/test_spawn.py
"""

import importlib
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeEnv, ids  # noqa: E402

from duck_sumo.state import SumoState, sumo_state  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.geom import bearing, radius_xy, yaw_of  # noqa: E402
from duck_sumo.v2.state import SumoStateV2  # noqa: E402

SPAWN_PY = ROOT / "duck_sumo" / "v2" / "spawn.py"
MARKER = "\n# >>> mjlab part <<<"
N = 10_000
PI = math.pi
TOL_M = 1e-5
TOL_RAD = 1e-4
DEG = math.pi / 180.0


def _load_head() -> dict:
    """spawn.py up to its mjlab marker, executed as a module namespace."""
    src = SPAWN_PY.read_text()
    assert src.count(MARKER) == 1, "spawn.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_spawn_head", "__file__": str(SPAWN_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(SPAWN_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


S = _load_head()


@pytest.fixture(autouse=True)
def _no_sumo_env(monkeypatch):
    """No SUMO_V2_* variable from the shell leaks into a test (the pin, the bench and eval options)."""
    import os
    for name in list(os.environ):
        if name.startswith("SUMO_V2_"):
            monkeypatch.delenv(name, raising=False)


def gen(seed: int = 0) -> "torch.Generator":
    return torch.Generator().manual_seed(seed)


def starts(scen: int, n: int = N, seed: int = 0):
    return S["sample_starts"](torch.full((n,), scen, dtype=torch.long), "cpu", gen(seed))


def ang(a):
    """Angles into [-pi, pi) in float64 (compare angles through differences)."""
    return torch.remainder(a.double() + PI, 2 * PI) - PI


def geometry(b):
    """(theta, sep, mid, e_self, e_opp) in float64: the pair axis from learner to opponent, the separation, the
    midpoint, and each duck's heading error against the plan's facing directions (theta, theta + pi)."""
    d = (b.p_opp - b.p_self).double()
    theta = torch.atan2(d[:, 1], d[:, 0])
    return (theta, d.norm(dim=-1), (b.p_self.double() + b.p_opp.double()) / 2,
            ang(b.yaw_self.double() - theta), ang(b.yaw_opp.double() - theta - PI))


def assert_fills(x, lo, hi, tol=TOL_M, frac=0.01):
    """Every sample in [lo, hi] (to tol), and both ends reached within `frac` of the span (catches a wrong range)."""
    x = x.double()
    span = hi - lo
    assert float(x.min()) >= lo - tol and float(x.max()) <= hi + tol, (float(x.min()), float(x.max()), lo, hi)
    assert float(x.min()) <= lo + frac * span and float(x.max()) >= hi - frac * span, (float(x.min()),
                                                                                      float(x.max()), lo, hi)


def assert_covers_circle(a, bins=8):
    """Angles spread over the whole circle: every 45-degree bin holds >= 10 % of the samples."""
    idx = ((ang(a) + PI) / (2 * PI) * bins).long().clamp(0, bins - 1)
    share = torch.bincount(idx, minlength=bins).double() / a.numel()
    assert float(share.min()) >= 0.10, share


# --- Tables and constants ----------------------------------------------------------------------------------------


def test_constants_the_module_uses():
    assert S["STATUE_ENTRY"] == 7 and C.BENCH_ENTRIES[S["STATUE_ENTRY"]][1] == C.STYLE_STATUE
    assert S["HALF_FOV_RAD"] == pytest.approx(math.radians(30.0))
    assert (S["ROBOT"], S["OPPONENT"]) == ("robot", "opponent")
    assert C.HOLD_FOREVER == torch.iinfo(torch.int32).max
    assert list(S["StartBatch"]._fields) == ["p_self", "yaw_self", "p_opp", "yaw_opp", "z_self", "z_opp",
                                             "release_self", "release_opp", "still", "start_unseen"]


# --- sample_scenarios ---------------------------------------------------------------------------------------------


def test_sample_scenarios_shares():
    k = 200_000
    codes = S["sample_scenarios"](k, C.SCENARIO_PROBS, "cpu", gen(1))
    assert codes.dtype == torch.long and codes.shape == (k,)
    assert int(codes.min()) >= 0 and int(codes.max()) < len(C.SCENARIO_NAMES)
    share = torch.bincount(codes, minlength=len(C.SCENARIO_NAMES)).double() / k
    for s, p in enumerate(C.SCENARIO_PROBS):
        sigma = math.sqrt(p * (1 - p) / k)
        assert abs(float(share[s]) - p) < 5 * sigma, (C.SCENARIO_NAMES[s], float(share[s]), p)


def test_sample_scenarios_tensor_probs_empty_and_invalid():
    p = S["scenario_probs"](C.SCENARIO_PROBS, "cpu")
    assert p.dtype == torch.float32 and p.shape == (7,)
    only_wide = S["scenario_probs"]((0, 0, 0, 1, 0, 0, 0), "cpu")
    assert bool((S["sample_scenarios"](500, only_wide, "cpu", gen()) == C.SCEN_WIDE).all())
    empty = S["sample_scenarios"](0, p, "cpu")
    assert empty.shape == (0,) and empty.dtype == torch.long
    eight = S["scenario_probs"](C.SCENARIO_PROBS + (0.3,), "cpu")   # + opp_edge (experiment.scenario_probs)
    assert eight.shape == (8,)
    only_oedge = S["scenario_probs"]((0,) * 7 + (1,), "cpu")
    assert bool((S["sample_scenarios"](500, only_oedge, "cpu", gen()) == C.SCEN_OPP_EDGE).all())
    for bad in ((0.5, 0.5), (0.3, 0.2, 0.1, 0.15, 0.1, 0.1, -0.05), (0,) * 7, (float("nan"),) + (0.1,) * 6,
                (0,) * 8, (0.1,) * 9, (0.1,) * 7 + (-0.1,)):
        with pytest.raises(ValueError):
            S["scenario_probs"](bad, "cpu")
        with pytest.raises(ValueError):
            S["sample_scenarios"](3, bad, "cpu")


# --- sample_starts: properties of every scenario ----------------------------------------------------------------


@pytest.mark.parametrize("scen", range(len(C.SCENARIO_LABELS)), ids=C.SCENARIO_LABELS)
def test_every_scenario_common(scen):
    b = starts(scen)
    assert b.p_self.shape == (N, 2) and b.p_opp.shape == (N, 2) and b.yaw_self.shape == (N,)
    for t in (b.p_self, b.p_opp, b.yaw_self, b.yaw_opp, b.z_self, b.z_opp):
        assert t.dtype == torch.float32 and bool(torch.isfinite(t).all())
    assert b.release_self.dtype == torch.int32 and b.release_opp.dtype == torch.int32
    assert b.still.dtype == torch.bool and b.start_unseen.dtype == torch.bool
    # Inside r <= 0.42 m (< RING_RADIUS_M) for both ducks.
    assert float(radius_xy(b.p_self).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
    assert float(radius_xy(b.p_opp).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
    assert C.WIDE_CENTRE_LIMIT_M < C.RING_RADIUS_M
    assert_fills(b.z_self, *C.SPAWN_Z_RANGE_M)
    assert_fills(b.z_opp, *C.SPAWN_Z_RANGE_M)
    for yaw in (b.yaw_self, b.yaw_opp):
        assert float(yaw.abs().max()) <= PI + 1e-6
        q = S["yaw_quat"](yaw)
        assert torch.allclose(q.norm(dim=-1), torch.ones(N), atol=1e-6)
        assert float(ang(yaw_of(q) - yaw).abs().max()) < TOL_RAD
    # start_unseen is the FOV test of the opponent's bearing (head yaw 0 at HOME).
    beta = ang(bearing(b.p_self.double(), b.yaw_self.double(), b.p_opp.double()))
    assert bool((b.start_unseen == (beta.abs() >= math.radians(C.CAM_HFOV_DEG / 2))).all())
    # Releases: never before the settle; the non-statue latest is SETTLE + LEAD max + JITTER max = 80.
    latest = C.SETTLE_STEPS + C.LEAD_STEPS[1] + C.START_JITTER_STEPS[1]
    assert int(b.release_self.min()) >= C.SETTLE_STEPS and int(b.release_self.max()) <= latest
    moving = ~b.still
    assert bool((b.release_opp[moving] >= C.SETTLE_STEPS).all()) and bool((b.release_opp[moving] <= latest).all())


@pytest.mark.parametrize("scen", [C.SCEN_STD, C.SCEN_OPP_FIRST, C.SCEN_LEARNER_FIRST, C.SCEN_STILL],
                         ids=["standard", "opp_first", "learner_first", "still"])
def test_standard_geometry(scen):
    b = starts(scen, seed=2)
    theta, sep, mid, e_self, e_opp = geometry(b)
    assert_fills(sep, C.START_SEP_M - C.START_SEP_JITTER_M, C.START_SEP_M + C.START_SEP_JITTER_M)
    for axis in (0, 1):
        assert_fills(mid[:, axis], -C.START_MID_JITTER_M, C.START_MID_JITTER_M)
    half = math.radians(C.START_YAW_ERR_DEG)
    assert_fills(e_self, -half, half, tol=TOL_RAD)
    assert_fills(e_opp, -half, half, tol=TOL_RAD)
    assert_covers_circle(theta)
    assert float(b.start_unseen.double().mean()) <= 0.01  # plan 9.1: standard start_unseen <= 1 % (here 0)


def test_releases_per_scenario():
    base = set(range(C.SETTLE_STEPS + C.START_JITTER_STEPS[0], C.SETTLE_STEPS + C.START_JITTER_STEPS[1] + 1))
    lo = C.SETTLE_STEPS + C.START_JITTER_STEPS[0] + C.LEAD_STEPS[0]  # 35
    hi = C.SETTLE_STEPS + C.START_JITTER_STEPS[1] + C.LEAD_STEPS[1]  # 80
    mean_led = C.SETTLE_STEPS + sum(C.START_JITTER_STEPS) / 2 + sum(C.LEAD_STEPS) / 2  # 57.5
    for scen in range(len(C.SCENARIO_LABELS)):   # opp_edge (default schedule: never still) has the base releases
        b = starts(scen, seed=3)
        rs, ro = set(b.release_self.tolist()), set(b.release_opp.tolist())
        if scen == C.SCEN_OPP_FIRST:
            assert min(rs) == lo and max(rs) == hi and ro == base
            assert abs(float(b.release_self.double().mean()) - mean_led) < 0.5
            assert int((b.release_self - b.release_opp).min()) >= C.LEAD_STEPS[0] - C.START_JITTER_STEPS[1]
        elif scen == C.SCEN_LEARNER_FIRST:
            assert min(ro) == lo and max(ro) == hi and rs == base
            assert abs(float(b.release_opp.double().mean()) - mean_led) < 0.5
        elif scen == C.SCEN_STILL:
            assert rs == base and ro == {C.HOLD_FOREVER} and bool(b.still.all())
        else:
            assert rs == base and ro == base, C.SCENARIO_NAMES[scen]
        if scen != C.SCEN_STILL:
            assert not bool(b.still.any()), C.SCENARIO_NAMES[scen]


def test_wide_geometry():
    b = starts(C.SCEN_WIDE, seed=4)
    theta, sep, mid, e_self, e_opp = geometry(b)
    assert_fills(sep, *C.WIDE_SEP_M)
    limit = (C.WIDE_CENTRE_LIMIT_M - sep / 2).clamp(min=0.0)
    r_mid = mid.norm(dim=-1)
    assert bool((r_mid <= limit + TOL_M).all())
    # Uniform in the disk: (r / R)^2 is U(0, 1).
    assert abs(float((r_mid / limit).pow(2).mean()) - 0.5) < 0.02
    assert_covers_circle(torch.atan2(mid[:, 1], mid[:, 0]))
    half = math.radians(C.WIDE_YAW_ERR_DEG)
    assert_fills(e_self, -half, half, tol=TOL_RAD)
    assert_fills(e_opp, -half, half, tol=TOL_RAD)
    assert_covers_circle(theta)
    assert not bool(b.start_unseen.any())


def test_back_edge_geometry():
    b = starts(C.SCEN_BACK_EDGE, seed=5)
    p_self, p_opp = b.p_self.double(), b.p_opp.double()
    r_self = p_self.norm(dim=-1)
    assert_fills(r_self, *C.EDGE_R_M)
    assert_covers_circle(torch.atan2(p_self[:, 1], p_self[:, 0]))
    # The learner faces the centre +-15 deg.
    to_centre = torch.atan2(-p_self[:, 1], -p_self[:, 0])
    assert_fills(ang(b.yaw_self.double() - to_centre), -math.radians(C.EDGE_YAW_ERR_DEG),
                 math.radians(C.EDGE_YAW_ERR_DEG), tol=TOL_RAD)
    # The opponent sits U(0.25, 0.35) further in, on the learner's radius.
    s_o = (p_opp - p_self).norm(dim=-1)
    assert_fills(s_o, *C.EDGE_OPP_SEP_M)
    on_radius = p_self * (1 - s_o / r_self)[:, None]
    assert float((p_opp - on_radius).norm(dim=-1).max()) < TOL_M
    assert bool((((p_opp - p_self) * p_self).sum(-1) < 0).all())  # inward
    # ... facing the learner +-10 deg.
    to_learner = torch.atan2(p_self[:, 1] - p_opp[:, 1], p_self[:, 0] - p_opp[:, 0])
    assert_fills(ang(b.yaw_opp.double() - to_learner), -math.radians(C.EDGE_OPP_YAW_ERR_DEG),
                 math.radians(C.EDGE_OPP_YAW_ERR_DEG), tol=TOL_RAD)
    assert float(p_opp.norm(dim=-1).max()) <= C.EDGE_R_M[1] - C.EDGE_OPP_SEP_M[0] + TOL_M  # <= 0.15 m
    assert not bool(b.start_unseen.any())


def test_side_on_geometry():
    b = starts(C.SCEN_SIDE_ON, seed=6)
    theta, sep, mid, e_self, e_opp = geometry(b)
    assert_fills(sep, *C.SIDE_SEP_M)
    for axis in (0, 1):
        assert_fills(mid[:, axis], -C.START_MID_JITTER_M, C.START_MID_JITTER_M)
    lo, hi = (math.radians(a) for a in C.SIDE_YAW_OFF_DEG)
    assert_fills(e_self.abs(), lo, hi, tol=TOL_RAD)
    assert 0.45 < float((e_self > 0).double().mean()) < 0.55  # both sides
    half = math.radians(C.EDGE_OPP_YAW_ERR_DEG)
    assert_fills(e_opp, -half, half, tol=TOL_RAD)
    assert float(b.start_unseen.double().mean()) >= 0.99  # plan 9.1 (with these ranges: every start)


def test_draws_do_not_depend_on_the_scenario_mix():
    """A fixed number of draws per call, and each row's values come from that row's draws only. Two batches with
    the same seed agree on every row whose scenario is the same, whatever the other rows are."""
    a = torch.randint(0, 7, (2000,), generator=gen(7))
    b = torch.where(torch.rand(2000, generator=gen(8)) < 0.5, a, (a + 3) % 7)
    sa = S["sample_starts"](a, "cpu", gen(9))
    sb = S["sample_starts"](b, "cpu", gen(9))
    same = a == b
    assert 0 < int(same.sum()) < 2000
    for x, y in zip(sa, sb):
        assert torch.equal(x[same], y[same])
    again = S["sample_starts"](a, "cpu", gen(9))
    for x, y in zip(sa, again):
        assert torch.equal(x, y)
    empty = S["sample_starts"](torch.zeros(0, dtype=torch.long), "cpu", gen())
    assert all(t.shape[0] == 0 for t in empty)


# --- Scenario choice, statue, pin -----------------------------------------------------------------------------


def test_choose_scenarios_bench_and_pin():
    bench = torch.tensor([-1, -1, 0, 3, 7, -1, 5, -1], dtype=torch.int16)
    only_side = S["scenario_probs"]((0, 0, 0, 0, 0, 1, 0), "cpu")
    got = S["choose_scenarios"](bench, only_side, None, gen())
    assert got.dtype == torch.long
    assert got.tolist() == [C.SCEN_SIDE_ON, C.SCEN_SIDE_ON, C.SCEN_STD, C.SCEN_STD, C.SCEN_STD, C.SCEN_SIDE_ON,
                            C.SCEN_STD, C.SCEN_SIDE_ON]
    for pin in range(len(C.SCENARIO_NAMES)):  # the pin wins everywhere, bench envs included
        assert S["choose_scenarios"](bench, only_side, pin).tolist() == [pin] * 8


def test_pin_statue():
    scen = torch.tensor([C.SCEN_STD, C.SCEN_SIDE_ON, C.SCEN_WIDE, C.SCEN_STD, C.SCEN_OPP_FIRST])
    bench = torch.tensor([-1, S["STATUE_ENTRY"], 0, S["STATUE_ENTRY"], -1], dtype=torch.int16)
    b = S["sample_starts"](scen, "cpu", gen())
    p = S["pin_statue"](b, bench)
    statue = bench == S["STATUE_ENTRY"]
    assert p.still.tolist() == statue.tolist()
    assert bool((p.release_opp[statue] == C.HOLD_FOREVER).all()) and p.release_opp.dtype == torch.int32
    assert torch.equal(p.release_opp[~statue], b.release_opp[~statue])
    for name in ("p_self", "yaw_self", "p_opp", "yaw_opp", "z_self", "z_opp", "release_self", "start_unseen"):
        assert torch.equal(getattr(p, name), getattr(b, name)), name


def test_pinned_scenario_parsing():
    assert S["pinned_scenario"]({}) is None
    assert S["pinned_scenario"]({C.ENV_SCENARIO: ""}) is None
    assert S["pinned_scenario"]({C.ENV_SCENARIO: "   "}) is None
    for code, name in enumerate(C.SCENARIO_NAMES):
        assert S["pinned_scenario"]({C.ENV_SCENARIO: name}) == code
        assert S["pinned_scenario"]({C.ENV_SCENARIO: f" {name.upper()} "}) == code
    with pytest.raises(ValueError, match="side_on"):
        S["pinned_scenario"]({C.ENV_SCENARIO: "sideways"})


def test_as_env_ids():
    f = S["as_env_ids"]
    assert f(None, 5, "cpu").tolist() == [0, 1, 2, 3, 4]
    assert f(slice(None), 5, "cpu").tolist() == [0, 1, 2, 3, 4]
    assert f(slice(1, 4), 5, "cpu").tolist() == [1, 2, 3]
    assert f([4, 0], 5, "cpu").tolist() == [4, 0]
    got = f(torch.tensor([2, 3], dtype=torch.int32), 5, "cpu")
    assert got.dtype == torch.long and got.tolist() == [2, 3]
    with pytest.raises(TypeError):
        f(torch.tensor([True, False, True, False, True]), 5, "cpu")


# --- start_bout on the FakeEnv (the event's body) -------------------------------------------------------------


def bench_env(n: int = 16, mode: str = "auto", per_entry: int = 1):
    """A FakeEnv (origins on a 2 m grid, NOT zero) whose state has the bench in its last 8 * per_entry envs."""
    env = FakeEnv(n)
    env._sumo = SumoStateV2.create(n, "cpu", bench_mode=mode, bench_min_envs=n, bench_per_entry=per_entry)
    return env, env._sumo


def snapshot(env):
    out = {}
    for name in ("robot", "opponent"):
        d = env.scene[name].data
        out[name] = {k: getattr(d, k).clone() for k in ("root_link_pos_w", "root_link_quat_w", "root_link_lin_vel_w",
                                                        "root_link_ang_vel_b", "joint_pos")}
    return out


V2_SPAWN_FIELDS = ("scenario", "release_self", "release_opp", "still", "start_unseen")


def test_start_bout_writes_poses_and_state():
    env, st = bench_env(16)
    assert st.bench_entry[8:].tolist() == list(range(8)) and bool((st.bench_entry[:8] == -1).all())
    assert float(env.scene.env_origins[:, :2].abs().sum()) > 0  # the test is blind to missing origins otherwise
    before = snapshot(env)
    fields_before = {f: getattr(st, f).clone() for f in V2_SPAWN_FIELDS}
    ptrs = {f: getattr(st, f).data_ptr() for f in V2_SPAWN_FIELDS}
    dtypes = {f: getattr(st, f).dtype for f in V2_SPAWN_FIELDS}
    probs = S["scenario_probs"](C.SCENARIO_PROBS, "cpu")
    reset = ids(0, 3, 5, 9, 15)  # 9 = bench entry 1 (stander), 15 = entry 7 (statue)

    got_ids, scen, batch = S["start_bout"](env, st, reset, probs, None, gen(11))
    assert got_ids.tolist() == reset.tolist()
    origins = env.scene.env_origins[reset]
    for name, p, z, yaw in (("robot", batch.p_self, batch.z_self, batch.yaw_self),
                            ("opponent", batch.p_opp, batch.z_opp, batch.yaw_opp)):
        d = env.scene[name].data
        assert torch.allclose(d.root_link_pos_w[reset, :2] - origins[:, :2], p, atol=1e-6)
        assert torch.allclose(d.root_link_pos_w[reset, 2] - origins[:, 2], z, atol=1e-6)
        assert torch.allclose(d.root_link_quat_w[reset], S["yaw_quat"](yaw), atol=1e-6)
        assert float(d.root_link_lin_vel_w[reset].abs().max()) == 0.0
        assert float(d.root_link_ang_vel_b[reset].abs().max()) == 0.0
        assert float(radius_xy(d.root_link_pos_w[reset], origins).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
        keep = torch.ones(16, dtype=torch.bool)
        keep[reset] = False
        for k, v in before[name].items():
            assert torch.equal(getattr(d, k)[keep], v[keep]), (name, k)
        assert torch.equal(d.joint_pos, before[name]["joint_pos"])  # joints are the joint reset events' job

    # Bench envs start standard; the statue is still and never released.
    assert int(scen[3]) == C.SCEN_STD and int(scen[4]) == C.SCEN_STD
    assert bool(st.still[15]) and int(st.release_opp[15]) == C.HOLD_FOREVER
    assert not bool(st.still[9]) and int(st.release_opp[9]) < C.HOLD_FOREVER
    # State written at the reset ids only, in place, dtypes unchanged.
    assert st.scenario[reset].tolist() == scen.tolist()
    assert torch.equal(st.release_self[reset], batch.release_self)
    assert torch.equal(st.release_opp[reset], batch.release_opp)
    assert torch.equal(st.still[reset], batch.still)
    assert torch.equal(st.start_unseen[reset], batch.start_unseen)
    keep = torch.ones(16, dtype=torch.bool)
    keep[reset] = False
    for f in V2_SPAWN_FIELDS:
        t = getattr(st, f)
        assert t.data_ptr() == ptrs[f] and t.dtype == dtypes[f], f
        assert torch.equal(t[keep], fields_before[f][keep]), f


def test_start_bout_pin_covers_bench_envs():
    env, st = bench_env(16)
    probs = S["scenario_probs"](C.SCENARIO_PROBS, "cpu")
    _, scen, batch = S["start_bout"](env, st, None, probs, C.SCEN_SIDE_ON, gen(12))
    assert scen.tolist() == [C.SCEN_SIDE_ON] * 16 and st.scenario.tolist() == [C.SCEN_SIDE_ON] * 16
    assert bool(st.start_unseen.all())
    assert st.still.tolist() == [False] * 15 + [True]  # the statue is still in any scenario
    assert int(st.release_opp[15]) == C.HOLD_FOREVER


def test_start_bout_all_envs_and_bench_modes():
    for mode in ("all", "off"):
        env, st = bench_env(16, mode=mode)
        only_wide = S["scenario_probs"]((0, 0, 0, 1, 0, 0, 0), "cpu")
        for env_ids in (None, slice(None)):
            st.scenario.fill_(C.SCEN_STILL)
            _, scen, _ = S["start_bout"](env, st, env_ids, only_wide, None, gen(13))
            want = C.SCEN_STD if mode == "all" else C.SCEN_WIDE
            assert scen.tolist() == [want] * 16 and st.scenario.tolist() == [want] * 16
        statue = (st.bench_entry == S["STATUE_ENTRY"])
        assert st.still.tolist() == statue.tolist()
        assert bool((st.release_opp[statue] == C.HOLD_FOREVER).all())


def test_start_bout_inside_inference_mode_keeps_state_writable():
    """The rollout runs under torch.inference_mode() (rsl_rl on_policy_runner.py:82). The event writes the
    state there in place, and the state stays made of normal tensors that out-of-mode code can still write
    (ground rule 4)."""
    env, st = bench_env(16)
    probs = S["scenario_probs"](C.SCENARIO_PROBS, "cpu")
    with torch.inference_mode():
        S["start_bout"](env, st, ids(1, 2, 12), probs, None)
    for f in V2_SPAWN_FIELDS:
        t = getattr(st, f)
        assert not t.is_inference(), f
        t[0] = t[0]  # an out-of-mode in-place write must not raise
    # A v1 helper reads the same object (v1 terms work on the v2 state, plan section 3).
    assert sumo_state(env) is st and isinstance(st, SumoState)


# --- opp_edge: the training-only reachable-win start (stalling-fix switches, experiment.py) -----------------------


def oedge_starts(n=N, seed=0, r=(0.20, 0.42), still=0.0):
    return S["sample_starts"](torch.full((n,), C.SCEN_OPP_EDGE, dtype=torch.long), "cpu", gen(seed),
                              oedge_r=r, oedge_still=still)


@pytest.mark.parametrize("r", [(0.38, 0.42), (0.20, 0.42), (0.33, 0.40)])
def test_opp_edge_geometry(r):
    b = oedge_starts(seed=31, r=r)
    p_self, p_opp = b.p_self.double(), b.p_opp.double()
    r_opp = p_opp.norm(dim=-1)
    assert_fills(r_opp, *r)                                             # the opponent near the edge
    assert_covers_circle(torch.atan2(p_opp[:, 1], p_opp[:, 0]))
    # The learner sits U(0.26, 0.32) further in, on the opponent's radius (through the centre when r_o < s).
    s_x = (p_opp - p_self).norm(dim=-1)
    assert_fills(s_x, *C.OEDGE_SEP_M)
    on_radius = p_opp * (1 - s_x / r_opp)[:, None]
    assert float((p_self - on_radius).norm(dim=-1).max()) < TOL_M
    assert bool((((p_opp - p_self) * p_opp).sum(-1) > 0).all())        # learner -> opponent points outward
    assert bool((radius_xy(b.p_self) < radius_xy(b.p_opp)).all())       # the opponent is the one nearer the edge
    # The learner faces the opponent (outward) +-15 deg, the opponent faces the learner +-10 deg.
    theta, _, _, e_self, e_opp = geometry(b)
    assert_fills(e_self, -math.radians(C.OEDGE_YAW_ERR_DEG), math.radians(C.OEDGE_YAW_ERR_DEG), tol=TOL_RAD)
    assert_fills(e_opp, -math.radians(C.OEDGE_OPP_YAW_ERR_DEG), math.radians(C.OEDGE_OPP_YAW_ERR_DEG), tol=TOL_RAD)
    assert float(ang(theta - torch.atan2(p_opp[:, 1], p_opp[:, 0])).abs().max()) < TOL_RAD
    assert float(radius_xy(b.p_self).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
    assert float(radius_xy(b.p_opp).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
    assert not bool(b.start_unseen.any()) and not bool(b.still.any())
    base = set(range(C.SETTLE_STEPS + C.START_JITTER_STEPS[0], C.SETTLE_STEPS + C.START_JITTER_STEPS[1] + 1))
    assert set(b.release_self.tolist()) == base and set(b.release_opp.tolist()) == base


def test_opp_edge_still_share_and_statue_release():
    b = oedge_starts(seed=32, still=0.25)
    share = float(b.still.double().mean())
    assert abs(share - 0.25) < 5 * math.sqrt(0.25 * 0.75 / N), share
    assert bool((b.release_opp[b.still] == C.HOLD_FOREVER).all())
    assert bool((b.release_opp[~b.still] < C.HOLD_FOREVER).all())
    assert bool(oedge_starts(seed=33, still=1.0).still.all())


def test_opp_edge_switch_values_touch_only_opp_edge_rows():
    """Bit-identity with the default switches: the opp_edge values (radius range, still share) change no row of the
    seven approved scenarios, and add no draw (column 10 is reused): the default RNG stream is unchanged."""
    scen = torch.arange(4000) % 7
    plain = S["sample_starts"](scen, "cpu", gen(34))
    tuned = S["sample_starts"](scen, "cpu", gen(34), oedge_r=(0.20, 0.42), oedge_still=0.9)
    for x, y in zip(plain, tuned):
        assert torch.equal(x, y)
    g1, g2 = gen(35), gen(35)
    S["sample_starts"](scen, "cpu", g1)
    S["sample_starts"](torch.full((4000,), C.SCEN_OPP_EDGE), "cpu", g2, oedge_r=(0.2, 0.42), oedge_still=0.5)
    assert torch.equal(torch.rand(5, generator=g1), torch.rand(5, generator=g2))   # same number of draws
    mixed = torch.where(torch.arange(4000) % 3 == 0, torch.full_like(scen, C.SCEN_OPP_EDGE), scen)
    m = S["sample_starts"](mixed, "cpu", gen(34), oedge_r=(0.20, 0.42), oedge_still=0.9)
    keep = mixed != C.SCEN_OPP_EDGE
    for x, y in zip(plain, m):
        assert torch.equal(x[keep], y[keep])


def test_oedge_schedule_range_and_iteration():
    sched = S["check_oedge"]((0.38, 0.20, 0.42, 300, 0.25))
    assert sched == (0.38, 0.20, 0.42, 300, 0.25)
    rng = S["oedge_range"]
    assert rng(sched, 0) == (0.38, 0.42) and rng(sched, -5) == (0.38, 0.42)
    assert rng(sched, 150)[0] == pytest.approx(0.29) and rng(sched, 300)[0] == pytest.approx(0.20)
    assert rng(sched, 5000)[0] == pytest.approx(0.20)
    assert rng(S["OEDGE_DEFAULT"], 10_000) == (0.33, 0.40)                    # no anneal by default
    it = S["iteration_of"]
    for counter, want in ((0, 0), (1, 0), (24, 0), (25, 1), (24 * 300 + 1, 300)):
        assert it(type("E", (), {"common_step_counter": counter})()) == want, counter
    assert it(object()) == 0
    for bad in ((0.38, 0.20, 0.42, 0, 0.0), (0.38, 0.20, 0.45, 300, 0.0), (0.43, 0.43, 0.42, 0, 0.0),
                (0.3, 0.3, 0.4, 0, 1.5), (0.3, 0.3, 0.4, -1, 0.0), (0.0, 0.0, 0.4, 0, 0.0), (0.3, 0.4)):
        with pytest.raises(ValueError):
            S["check_oedge"](bad)


def test_pinned_opp_edge():
    assert S["pinned_scenario"]({C.ENV_SCENARIO: "opp_edge"}) == C.SCEN_OPP_EDGE
    with pytest.raises(ValueError, match="opp_edge"):
        S["pinned_scenario"]({C.ENV_SCENARIO: "edge"})


def test_start_bout_opp_edge_anneals_with_the_iteration():
    """start_bout on the FakeEnv: bench envs start standard, every other env opp_edge (shares 0..0,1), and the
    opponent's radius range follows the schedule at the env's common_step_counter."""
    env, st = bench_env(64, per_entry=1)
    only_oedge = S["scenario_probs"]((0,) * 7 + (1,), "cpu")
    sched = (0.38, 0.20, 0.42, 300, 0.5)
    origins = env.scene.env_origins
    radii, stills = {}, {}
    for it in (0, 300):
        env.common_step_counter = it * C.NUM_STEPS_PER_ENV + 1
        r_all, s_all = [], []
        for k in range(20):
            _, scen, batch = S["start_bout"](env, st, None, only_oedge, None, gen(40 + k), oedge=sched)
            free = st.bench_entry < 0
            assert scen[free].tolist() == [C.SCEN_OPP_EDGE] * int(free.sum())
            assert scen[~free].tolist() == [C.SCEN_STD] * 8
            r_opp = radius_xy(env.scene["opponent"].data.root_link_pos_w, origins)
            r_all.append(r_opp[free])
            s_all.append(st.still[free])
            assert bool((st.release_opp[st.still] == C.HOLD_FOREVER).all())
        radii[it], stills[it] = torch.cat(r_all), torch.cat(s_all)
    assert float(radii[0].min()) >= 0.38 - 1e-5 and float(radii[0].max()) <= 0.42 + 1e-5
    assert float(radii[300].min()) < 0.25 and float(radii[300].max()) <= 0.42 + 1e-5
    for it in (0, 300):
        assert 0.4 < float(stills[it].double().mean()) < 0.6


# --- The event class (server: mjlab) --------------------------------------------------------------------------


def _spawn_module():
    pytest.importorskip("mjlab.managers.event_manager")
    return importlib.import_module("duck_sumo.v2.spawn")


def _event_cfg(probs=C.SCENARIO_PROBS):
    from mjlab.managers.event_manager import EventTermCfg
    spawn = _spawn_module()
    return EventTermCfg(func=spawn.StartScenarioEvent, mode="reset", params={"probs": probs})


def test_event_through_mjlab_event_manager_creates_state_and_writes():
    spawn = _spawn_module()
    from mjlab.managers.event_manager import EventManager
    from mjlab.managers.manager_base import ManagerTermBase

    env = FakeEnv(8)
    assert getattr(env, "_sumo", None) is None
    cfg = _event_cfg()
    mgr = EventManager({"reset_base": cfg}, env)
    # The manager deep-copies its cfg (event_manager.py:154); the instance sits in that copy (manager_base.py:138-139).
    term = mgr.get_term_cfg("reset_base").func
    assert isinstance(term, spawn.StartScenarioEvent) and isinstance(term, ManagerTermBase)
    st = env._sumo
    assert isinstance(st, SumoStateV2)  # the event is the creator
    assert st.bench_entry.tolist() == [-1] * 8  # 8 envs < BENCH_MIN_ENVS: no bench

    before = snapshot(env)
    reset = ids(1, 4, 6)
    with torch.inference_mode():
        mgr.apply(mode="reset", env_ids=reset, global_env_step_count=0)
    mgr.reset(reset)
    for name in ("robot", "opponent"):
        d = env.scene[name].data
        moved = (d.root_link_pos_w - before[name]["root_link_pos_w"]).abs().sum(-1) > 0
        assert moved.tolist() == [i in (1, 4, 6) for i in range(8)], name
        assert float(radius_xy(d.root_link_pos_w, env.scene.env_origins).max()) <= C.WIDE_CENTRE_LIMIT_M + 1e-6
    assert bool((st.release_self[reset] >= C.SETTLE_STEPS).all())
    assert not st.scenario.is_inference()


def test_event_pin_and_bench_from_environment(monkeypatch):
    spawn = _spawn_module()
    monkeypatch.setenv(C.ENV_SCENARIO, "side_on")
    monkeypatch.setenv(C.ENV_BENCH_MIN_ENVS, "16")
    monkeypatch.setenv(C.ENV_BENCH_PER_ENTRY, "1")
    env = FakeEnv(16)
    term = spawn.StartScenarioEvent(cfg=_event_cfg(), env=env)
    st = env._sumo
    assert st.bench_entry[8:].tolist() == list(range(8))
    term(env, None, probs=C.SCENARIO_PROBS)
    assert st.scenario.tolist() == [C.SCEN_SIDE_ON] * 16  # bench envs included
    assert st.still.tolist() == [False] * 15 + [True]
    assert bool(st.start_unseen.all())

    monkeypatch.setenv(C.ENV_SCENARIO, "sideways")
    with pytest.raises(ValueError, match="sideways"):
        spawn.StartScenarioEvent(cfg=_event_cfg(), env=FakeEnv(4))


def test_event_shares_from_cfg_and_call(monkeypatch):
    spawn = _spawn_module()
    monkeypatch.setenv(C.ENV_BENCH_MIN_ENVS, "16")
    monkeypatch.setenv(C.ENV_BENCH_PER_ENTRY, "1")
    only_back = (0, 0, 0, 0, 1, 0, 0)
    env = FakeEnv(16)
    term = spawn.StartScenarioEvent(cfg=_event_cfg(only_back), env=env)
    st = env._sumo
    term(env, ids(*range(16)), probs=only_back)
    assert st.scenario.tolist() == [C.SCEN_BACK_EDGE] * 8 + [C.SCEN_STD] * 8
    only_wide = (0, 0, 0, 1, 0, 0, 0)
    term(env, slice(None), probs=only_wide)  # different shares at call time win
    assert st.scenario.tolist() == [C.SCEN_WIDE] * 8 + [C.SCEN_STD] * 8
    with pytest.raises(ValueError):
        term(env, None, probs=(1.0, 0.0))
    with pytest.raises(ValueError):
        spawn.StartScenarioEvent(cfg=_event_cfg((0,) * 7), env=FakeEnv(4))


def test_event_takes_the_opp_edge_schedule_from_params(monkeypatch):
    spawn = _spawn_module()
    from mjlab.managers.event_manager import EventTermCfg

    monkeypatch.setenv(C.ENV_BENCH_MIN_ENVS, "16")
    monkeypatch.setenv(C.ENV_BENCH_PER_ENTRY, "1")
    probs = (0,) * 7 + (1,)
    sched = (0.40, 0.40, 0.42, 0, 1.0)
    cfg = EventTermCfg(func=spawn.StartScenarioEvent, mode="reset", params={"probs": probs, "oedge": sched})
    env = FakeEnv(16)
    term = spawn.StartScenarioEvent(cfg=cfg, env=env)
    st = env._sumo
    term(env, None, probs=probs, oedge=sched)
    assert st.scenario.tolist() == [C.SCEN_OPP_EDGE] * 8 + [C.SCEN_STD] * 8
    assert st.still[:8].tolist() == [True] * 8                          # still share 1.0
    r_opp = radius_xy(env.scene["opponent"].data.root_link_pos_w, env.scene.env_origins)
    assert float(r_opp[:8].min()) >= 0.40 - 1e-5
    term(env, None, probs=probs, oedge=(0.33, 0.33, 0.40, 0, 0.0))     # a call with another schedule wins
    assert st.still[:8].tolist() == [False] * 8
    with pytest.raises(ValueError):
        term(env, None, probs=probs, oedge=(0.38, 0.20, 0.42, 0, 0.0))
    with pytest.raises(ValueError):
        spawn.StartScenarioEvent(cfg=EventTermCfg(func=spawn.StartScenarioEvent, mode="reset",
                                                  params={"probs": probs, "oedge": (0.5, 0.5, 0.5, 0, 0.0)}),
                                 env=FakeEnv(4))


def test_event_refuses_a_v1_state_created_first():
    spawn = _spawn_module()
    env = FakeEnv(4)
    env._sumo = SumoState.create(4, "cpu")  # what a v1 SumoPilotCommand built first would leave (pilot.py:162)
    with pytest.raises(TypeError, match="v1 state created first"):
        spawn.StartScenarioEvent(cfg=_event_cfg(), env=env)


def test_full_module_head_matches_the_tested_head():
    """The server module's pure functions are the ones the laptop tests ran (same source above the marker)."""
    spawn = _spawn_module()
    a = spawn.sample_starts(torch.arange(14) % 7, "cpu", gen(21))
    b = S["sample_starts"](torch.arange(14) % 7, "cpu", gen(21))
    for x, y in zip(a, b):
        assert torch.equal(x, y)
