"""duck_sumo/v2/pilots.py: the per-bout draws and hold masks (pure part) and the three command terms
CameraPilotCommand, HeadServoPoseCommand and OpponentPilotCommand (plan 5.6, 5.7).

The part above pilots.py's mjlab marker is executed as a module on the laptop (Python 3.9 + torch 2.5). The command
terms subclass mjlab_microduck's velocity / pose commands, so their tests skip without it and run on the server on
tests/v2/fakes.py's FakeEnv:
    cd $SUMO_ROOT && python -I -m pytest -q tests/v2/test_pilots.py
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

from fakes import FakeEnv, ids  # noqa: E402

from duck_sumo.v2.constants import CMD_RESUME_UP_STEPS as C_RESUME  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    AGGR_GAIN,
    AGGR_SPEED,
    BENCH_GAIN,
    BENCH_SPEED,
    BETA_GO_DEG,
    BETA_HOLD_DEG,
    CAM_GAIN_RANGE,
    CAM_SPEED_RANGE,
    FEINT_GO_S,
    FEINT_STOP_S,
    HEAD_SERVO_RATE_RPS,
    PILOT_CHARGER,
    PILOT_PROBS,
    SCEN_STD,
    SEARCH_YAW_RATE,
    STYLE_CHARGER,
    STYLE_FLANKER,
    STYLE_LEARNED,
    STYLE_STANDER,
    STYLE_STATUE,
    STYLE_WANDER,
    TRACK_TIMEOUT_STEPS,
    TWIST_LIMITS,
    WANDER_PERIOD_S,
)

PILOTS_PY = ROOT / "duck_sumo" / "v2" / "pilots.py"
MARKER = "\n# >>> mjlab part <<<"
RAD = math.pi / 180.0


def _load_head() -> types.ModuleType:
    src = PILOTS_PY.read_text()
    assert src.count(MARKER) == 1, "pilots.py must hold exactly one mjlab marker line"
    mod = types.ModuleType("duck_sumo_v2_pilots_head")
    mod.__file__ = str(PILOTS_PY)
    sys.modules[mod.__name__] = mod
    exec(compile(src.split(MARKER, 1)[0], str(PILOTS_PY), "exec"), mod.__dict__)  # noqa: S102 - our own file
    return mod


H = _load_head()


# --- pure part ----------------------------------------------------------------------------------------------------


def test_sample_codes_shares_and_range():
    g = torch.Generator().manual_seed(0)
    cdf = H.make_cdf(PILOT_PROBS, "cpu")
    n = 200_000
    codes = H.sample_codes(cdf, n, g)
    assert codes.dtype == torch.long and int(codes.min()) >= 0 and int(codes.max()) <= len(PILOT_PROBS) - 1
    counts = torch.bincount(codes, minlength=len(PILOT_PROBS)).float() / n
    for share, p in zip(counts.tolist(), PILOT_PROBS):
        assert abs(share - p) < 3 * math.sqrt(p * (1 - p) / n) + 1e-9
    # unnormalised weights and a zero weight; the top code never overflows
    cdf2 = H.make_cdf((0.0, 2.0, 2.0), "cpu")
    c2 = H.sample_codes(cdf2, 50_000, g)
    assert int(c2.min()) >= 1 and int(c2.max()) <= 2


def test_random_signs_and_uniform():
    g = torch.Generator().manual_seed(1)
    s = H.random_signs(10_000, "cpu", g)
    assert set(s.unique().tolist()) == {-1.0, 1.0} and abs(float(s.mean())) < 0.05
    u = H.uniform(10_000, 0.2, 0.3, "cpu", g)
    assert float(u.min()) >= 0.2 and float(u.max()) <= 0.3


def test_learner_bout_draw():
    g = torch.Generator().manual_seed(2)
    d = H.learner_bout_draw(H.make_cdf(PILOT_PROBS, "cpu"), 1000, CAM_SPEED_RANGE, CAM_GAIN_RANGE, g)
    assert set(d) == {"pilot_mode", "speed", "gain", "side_sign", "search_sign"}
    assert int(d["pilot_mode"].max()) <= 3 and int(d["pilot_mode"].min()) >= 0
    assert float(d["speed"].min()) >= CAM_SPEED_RANGE[0] and float(d["speed"].max()) <= CAM_SPEED_RANGE[1]
    assert float(d["gain"].min()) >= CAM_GAIN_RANGE[0] and float(d["gain"].max()) <= CAM_GAIN_RANGE[1]
    assert set(d["side_sign"].unique().tolist()) == {-1.0, 1.0}


def test_pin_bench_learner_fixes_mode_speed_gain_on_bench_rows_only():
    """WP9: bench envs' learner pilot is the charger at mid speed and gain; other rows keep their draw."""
    g = torch.Generator().manual_seed(1)
    d = H.learner_bout_draw(H.make_cdf(PILOT_PROBS, "cpu"), 2000, CAM_SPEED_RANGE, CAM_GAIN_RANGE, g)
    bench = torch.arange(2000) % 3 == 0
    p = H.pin_bench_learner(d, bench, CAM_SPEED_RANGE, CAM_GAIN_RANGE)
    assert p is not d and set(p) == set(d)
    assert (p["pilot_mode"][bench] == PILOT_CHARGER).all() and p["pilot_mode"].dtype == d["pilot_mode"].dtype
    assert torch.equal(p["pilot_mode"][~bench], d["pilot_mode"][~bench])
    assert torch.allclose(p["speed"][bench], torch.full((int(bench.sum()),), sum(CAM_SPEED_RANGE) / 2))
    assert torch.allclose(p["gain"][bench], torch.full((int(bench.sum()),), sum(CAM_GAIN_RANGE) / 2))
    assert torch.equal(p["speed"][~bench], d["speed"][~bench]) and torch.equal(p["gain"][~bench], d["gain"][~bench])
    assert torch.equal(p["side_sign"], d["side_sign"]) and torch.equal(p["search_sign"], d["search_sign"])
    assert len(set(d["pilot_mode"][~bench].tolist())) == len(PILOT_PROBS)   # the mix stays for training envs


def test_draw_style_params_aggression_and_bench():
    g = torch.Generator().manual_seed(3)
    aggr = torch.tensor([0.0, 0.5, 1.0, 0.3])
    bench = torch.tensor([False, False, False, True])
    d = H.draw_style_params(aggr, bench, g)
    assert set(d) == {"speed", "gain", "beta_go", "beta_hold", "flank_sign", "circle_sign", "feint_go",
                      "feint_stop", "wander_period"}
    assert torch.allclose(d["speed"][:3], AGGR_SPEED[0] + AGGR_SPEED[1] * aggr[:3])
    assert torch.allclose(d["gain"][:3], AGGR_GAIN[0] + AGGR_GAIN[1] * aggr[:3])
    assert float(d["speed"].max()) <= TWIST_LIMITS[0] + 1e-6
    assert d["speed"][3] == pytest.approx(BENCH_SPEED) and d["gain"][3] == pytest.approx(BENCH_GAIN)
    assert d["beta_go"][3] == pytest.approx(35.0 * RAD) and d["beta_hold"][3] == pytest.approx(20.0 * RAD)
    big = H.draw_style_params(torch.rand(5000, generator=g), torch.zeros(5000, dtype=torch.bool), g)
    for key, (lo, hi) in (("beta_go", (BETA_GO_DEG[0] * RAD, BETA_GO_DEG[1] * RAD)),
                          ("beta_hold", (BETA_HOLD_DEG[0] * RAD, BETA_HOLD_DEG[1] * RAD)),
                          ("feint_go", FEINT_GO_S), ("feint_stop", FEINT_STOP_S), ("wander_period", WANDER_PERIOD_S)):
        assert float(big[key].min()) >= lo - 1e-6 and float(big[key].max()) <= hi + 1e-6, key
    assert torch.all(big["beta_hold"] < big["beta_go"]), "hold below go: the hysteresis band is never empty"


def test_hold_masks():
    bout = torch.tensor([10, 30, 30, 30, 30], dtype=torch.int32)
    rel = torch.tensor([25, 25, 25, 25, 2**31 - 1], dtype=torch.int32)
    still = torch.tensor([False, False, False, True, False])
    style = torch.tensor([STYLE_CHARGER, STYLE_CHARGER, STYLE_STANDER, STYLE_CHARGER, STYLE_STATUE], dtype=torch.int8)
    assert H.opponent_hold(bout, rel, still, style).tolist() == [True, False, True, True, True]
    assert H.learner_hold(bout, rel).tolist() == [True, False, False, False, True]


# --- mjlab command terms (server) ----------------------------------------------------------------------------------


def _real():
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    import mjlab.tasks  # noqa: F401  (import order: tests/v2/test_geom.py's pitfall note)
    from duck_sumo.v2 import pilots
    return pilots


def _env(n=4, noise_free=True):
    """A FakeEnv whose percept (created here, before any term) has a noise-free camera, so the tests can check
    values; noise_free=False leaves the env bare (the terms then create the state and a default percept)."""
    _real()  # these envs are only for the mjlab terms: skip before importing the full perception module
    env = FakeEnv(n, spacing=2.0)
    if noise_free:
        from duck_sumo.v2.perception import NOISE_FREE, percept_v2
        from duck_sumo.v2.state import sumo_state_v2

        sumo_state_v2(env)
        percept_v2(env, NOISE_FREE)
    return env


def _step(env, *terms):
    env.common_step_counter += 1
    env._sumo.bout_step += 1
    for t in terms:
        t.compute(dt=env.step_dt)


def test_camera_pilot_creates_v2_state_and_percept_and_draws_per_bout():
    pl = _real()
    env = _env(8, noise_free=False)
    assert getattr(env, "_sumo", None) is None
    term = pl.CameraPilotCommandCfg().build(env)
    assert type(env._sumo).__name__ == "SumoStateV2" and env._sumo_percept_v2 is not None
    assert term.cfg.entity_name == "robot" and term.cfg.target_name == "opponent"
    st = env._sumo
    st.pilot_mode.fill_(7)  # garbage that the resample must overwrite
    term.reset(torch.arange(8))
    assert int(st.pilot_mode.min()) >= 0 and int(st.pilot_mode.max()) <= 3
    assert float(term.speed.min()) >= CAM_SPEED_RANGE[0] and float(term.speed.max()) <= CAM_SPEED_RANGE[1]
    assert torch.all(term.dodge_timer == 0) and torch.all(term.yaw_since == 0)


def test_camera_pilot_holds_until_release_then_pursues_the_perceived_opponent():
    pl = _real()
    from duck_sumo.v2.camera_pilot import pursuit_twist

    env = _env(4)
    term = pl.CameraPilotCommandCfg().build(env)
    st = env._sumo
    term.reset(torch.arange(4))
    st.pilot_mode.fill_(PILOT_CHARGER)
    st.release_self.copy_(torch.tensor([25, 25, 40, 40], dtype=torch.int32))
    st.bout_step.zero_()
    env.set_pose("opponent", xy=(0.25, 0.1))  # ahead and a bit left of the learner at (-0.15, 0)
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)  # env.reset()'s compute at key 0
    assert torch.all(term.command == 0.0)
    for _ in range(30):
        _step(env, term)
    cmd = term.command
    assert torch.all(cmd[2:] == 0.0), "still held: bout_step 30 < release 40"
    p = env._sumo_percept_v2.observe("robot")  # same key: the reading the term used
    want = pursuit_twist(p, term.yaw_since, term.speed, term.gain, TWIST_LIMITS[2], term.cfg.min_cos)
    assert torch.allclose(cmd[:2], want[:2], atol=1e-6)
    assert torch.all(cmd[:2, 0] > 0) and torch.all(cmd[:2, 2] > 0), "walks at it, turning left"


def test_camera_pilot_searches_toward_the_last_seen_side():
    pl = _real()
    env = _env(2)
    term = pl.CameraPilotCommandCfg().build(env)
    st = env._sumo
    term.reset(torch.arange(2))
    st.release_self.zero_()
    env.set_pose("opponent", xy=(0.10, 0.10))  # seen to the left
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)
    term.search_sign.fill_(-1.0)               # the bout's random first sign: kept while the track is held
    _step(env, term)
    assert torch.all(term.search_sign == -1.0) and torch.all(term.track_was_valid)
    env.set_pose("opponent", xy=(-0.6, 0.0))   # gone behind
    for _ in range(TRACK_TIMEOUT_STEPS + 1):
        _step(env, term)
    assert torch.all(term.search_sign == 1.0), "set at the timeout: the last estimate lies to the left"
    assert torch.allclose(term.command, torch.tensor([[0.0, 0.0, SEARCH_YAW_RATE]] * 2))


def test_camera_pilot_search_sign_dead_reckons_the_learners_own_walk():
    """F10 on the real command term: the opponent is seen slightly left, then the learner is moved sideways past the
    opponent's line without turning and the opponent vanishes. The rotation-only held bearing still says left; the
    search turns right, toward where the last detection puts the opponent from the learner's new (odometry) pose."""
    pl = _real()
    env = _env(2)
    term = pl.CameraPilotCommandCfg().build(env)
    st = env._sumo
    term.reset(torch.arange(2))
    st.release_self.zero_()
    env.set_pose("robot", xy=(0.0, 0.0), yaw=0.0)
    env.set_pose("opponent", xy=(0.20, 0.05))  # +14 deg: left
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)
    term.search_sign.fill_(1.0)
    _step(env, term)
    env.set_pose("robot", xy=(0.0, 0.20))      # sideways, no rotation: the estimate is now at -37 deg
    env.set_pose("opponent", xy=(-0.6, -0.3))  # out of view: no new detection
    for _ in range(TRACK_TIMEOUT_STEPS + 1):
        _step(env, term)
    assert torch.all(term.search_sign == -1.0)
    assert torch.allclose(term.command, torch.tensor([[0.0, 0.0, -SEARCH_YAW_RATE]] * 2))


def test_head_servo_pose_command():
    pl = _real()
    env = _env(2)
    ranges = ((-0.05, 0.05), (-0.05, 0.05), (0.0, 0.0), (-0.015, 0.015))
    head = pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), ranges=ranges).build(env)
    head.reset(torch.arange(2))
    env.set_pose("robot", xy=(0.0, 0.0), yaw=0.0)
    env.set_pose("opponent", xy=(0.3 * math.cos(0.4), 0.3 * math.sin(0.4)))  # 0.4 rad to the left, in view
    env._sumo_percept_v2.mark_reset(None)
    head.compute(dt=0.0)
    step = HEAD_SERVO_RATE_RPS * env.step_dt
    assert torch.allclose(head.command[:, 2], torch.full((2,), step), atol=1e-6), "rate limited"
    for _ in range(20):
        env.common_step_counter += 1
        env._sumo.bout_step += 1
        head.compute(dt=env.step_dt)
    assert torch.allclose(head.command[:, 2], torch.full((2,), 0.4), atol=2e-2), "follows the perceived bearing"
    assert torch.all(head.command[:, 0].abs() <= 0.05) and torch.all(head.command[:, 3].abs() <= 0.015)
    head.reset(ids(1))
    assert head.head_cmd[1] == 0.0 and head.head_cmd[0] > 0.3, "per-bout reset clears the servo"
    off = pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), servo=False,
                                     ranges=((0.0, 0.0), (0.0, 0.0), (-0.07, 0.07), (0.0, 0.0))).build(env)
    off.reset(torch.arange(2))
    off.compute(dt=env.step_dt)
    assert torch.all(off.command[:, 2] == 0.0), "servo off pins head_yaw at 0"
    with pytest.raises(ValueError):
        pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), ranges=((0.0, 0.0),) * 2).build(env)


def test_camera_pilot_pauses_while_down_and_the_head_servo_follows():
    """G1 calibration: tipping the learner over (true tilt > 35 deg, the referee's up count 0) zeroes its twist and
    head-yaw command on the next compute; standing it up again resumes the command on the 5th raw-up step, and the
    head re-acquires from 0 at the servo rate. The other env is untouched."""
    pl = _real()
    env = _env(2)
    term = pl.CameraPilotCommandCfg().build(env)
    head = pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), ranges=((0.0, 0.0),) * 4).build(env)
    st = env._sumo
    assert head._paused is st.cmd_paused_self, "the learner's view reads the learner's pause"
    for t in (term, head):
        t.reset(torch.arange(2))
    st.pilot_mode.fill_(PILOT_CHARGER)
    st.release_self.zero_()
    env.set_pose("robot", xy=(0.0, 0.0), yaw=0.0)
    env.set_pose("opponent", xy=(0.3 * math.cos(0.4), 0.3 * math.sin(0.4)))   # in view, 0.4 rad left
    env._sumo_percept_v2.mark_reset(None)
    st.up_held_self.fill_(30)                                                 # the referee: up for a while
    term.compute(dt=0.0)
    head.compute(dt=0.0)
    for _ in range(20):
        _step(env, term, head)
    assert not bool(st.cmd_paused_self.any())
    assert torch.all(term.command[:, 0] > 0) and torch.all(head.command[:, 2] > 0.3)
    env.set_pose("robot", tilt_deg=90.0, env_ids=ids(0))                      # env 0 falls
    st.up_held_self[0] = 0
    _step(env, term, head)
    assert st.cmd_paused_self.tolist() == [True, False]
    assert torch.all(term.command[0] == 0.0) and float(term.command[1].abs().max()) > 0
    assert head.command[0, 2].item() == 0.0 and head.head_cmd[0].item() == 0.0 and head.command[1, 2].item() > 0.3
    assert term.dodge_timer[0].item() == 0
    step = HEAD_SERVO_RATE_RPS * env.step_dt
    env.set_pose("robot", tilt_deg=0.0, env_ids=ids(0))                       # up again
    for k in range(1, 8):
        st.up_held_self[0] = k            # the referee's count of the step just simulated (it runs first)
        _step(env, term, head)
        assert bool(st.cmd_paused_self[0]) == (k < C_RESUME), k
        if k < C_RESUME:
            assert torch.all(term.command[0] == 0.0) and head.command[0, 2].item() == 0.0, k
        else:
            assert float(term.command[0].abs().max()) > 0, k
            assert 0.0 <= head.command[0, 2].item() <= (k - C_RESUME + 1) * step + 1e-6, "re-acquires at the rate"
    # the resample (once per bout) clears the pause; another viewer's servo never reads it
    st.cmd_paused_self[:] = True
    term.reset(ids(1))
    assert st.cmd_paused_self.tolist() == [True, False]
    other = pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), ranges=((0.0, 0.0),) * 4,
                                       viewer="opponent").build(env)
    assert other._paused is None
    other.reset(torch.arange(2))
    st.cmd_paused_self[:] = True
    for _ in range(5):
        _step(env, other)
    assert torch.all(other.command[:, 2].abs() > 0), "the opponent's view follows its own bearing"


def test_camera_pilot_is_the_learners_only():
    pl = _real()
    env = _env(2)
    with pytest.raises(ValueError):
        pl.CameraPilotCommandCfg(entity_name="opponent", target_name="robot").build(env)


def _opp(env, styles, aggr=None, bench=None, still=None, release=0):
    pl = _real()
    term = pl.OpponentPilotCommandCfg().build(env)
    st = env._sumo
    n = env.num_envs
    st.style.copy_(torch.tensor(styles, dtype=torch.int8))
    st.aggr.copy_(torch.full((n,), 0.5) if aggr is None else torch.tensor(aggr))
    st.bench_entry.copy_(torch.full((n,), -1, dtype=torch.int16) if bench is None
                         else torch.tensor(bench, dtype=torch.int16))
    st.still.copy_(torch.zeros(n, dtype=torch.bool) if still is None else torch.tensor(still))
    st.release_opp.fill_(release)
    st.scenario.fill_(SCEN_STD)
    term.reset(torch.arange(n))
    env._sumo_percept_v2.mark_reset(None)
    return term


def test_opponent_pilot_reads_this_bouts_style_draw():
    env = _env(4)
    term = _opp(env, [STYLE_CHARGER] * 4, aggr=[0.0, 1.0, 0.5, 0.2], bench=[-1, -1, -1, 0])
    assert term.cfg.entity_name == "opponent" and term.cfg.target_name == "robot"
    assert torch.allclose(term.speed[:3], torch.tensor([0.25, 0.40, 0.325]))   # 0.25 + 0.15 a
    assert torch.allclose(term.gain[:3], torch.tensor([1.0, 3.0, 2.0]))
    assert term.speed[3] == pytest.approx(BENCH_SPEED) and term.gain[3] == pytest.approx(BENCH_GAIN)
    assert term.prm.speed is term.speed, "StyleParams aliases the v1 pilot's speed buffer"
    assert torch.all(term.mem.feint_timer == term.prm.feint_go) and torch.all(term.mem.feint_going)


def test_opponent_pilot_zero_while_held_still_stander_statue():
    env = _env(5)
    term = _opp(env, [STYLE_CHARGER, STYLE_CHARGER, STYLE_STANDER, STYLE_STATUE, STYLE_CHARGER],
                still=[False, False, False, False, True])
    st = env._sumo
    st.release_opp.copy_(torch.tensor([0, 100, 0, 0, 0], dtype=torch.int32))
    term.compute(dt=0.0)
    for _ in range(5):
        _step(env, term)
    cmd = term.command
    assert cmd[0, 0] > 0.0, "a released charger facing the learner walks at it"
    assert torch.all(cmd[1:] == 0.0)


def test_opponent_edge_guard_on_true_radius_charger_exempt():
    env = _env(4)
    # opponent near the edge facing OUT (+x), the learner in front of it, just inside the ring
    env.set_pose("opponent", xy=(0.40, 0.0), yaw=0.0)
    env.set_pose("robot", xy=(0.48, 0.0), yaw=math.pi)
    term = _opp(env, [STYLE_CHARGER, STYLE_FLANKER, STYLE_CHARGER, STYLE_FLANKER])
    env.set_pose("opponent", xy=(0.30, 0.0), yaw=0.0, env_ids=ids(2, 3))  # inside EDGE_AVOID_M
    env.set_pose("robot", xy=(0.38, 0.0), yaw=math.pi, env_ids=ids(2, 3))
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)
    _step(env, term)
    cmd = term.command
    assert cmd[0, 0] > 0.2, "the charger may run out (exempt)"
    assert cmd[1, 0] == pytest.approx(0.0, abs=1e-6), "the flanker's outward command is removed"
    assert abs(cmd[1, 2].item()) == pytest.approx(TWIST_LIMITS[2]), "and it turns to the centre"
    assert cmd[2, 0] > 0.2 and cmd[3, 0] > 0.2, "inside 0.38 m nothing is guarded"


def test_opponent_head_yaw_cmd_and_wander_ignore_track():
    env = _env(2)
    term = _opp(env, [STYLE_LEARNED, STYLE_WANDER])
    env.set_pose("robot", xy=(-0.15, 0.08))  # the learner a little to the opponent's right
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)
    for _ in range(10):
        _step(env, term)
    assert term.head_yaw_cmd[0] < 0.0, "servo toward the learner (to the opponent's right)"
    assert torch.isfinite(term.command).all()
    for i, lim in enumerate(TWIST_LIMITS):
        assert float(term.command[:, i].abs().max()) <= lim + 1e-6


def test_opponent_learned_truth_fallback(monkeypatch):
    pl = _real()
    from duck_sumo.pilot import pilot_twist
    from duck_sumo.v2.geom import yaw_of

    monkeypatch.setenv("SUMO_V2_LEARNED_OPP_PILOT", "truth")
    env = _env(2)
    term = _opp(env, [STYLE_LEARNED, STYLE_LEARNED])
    assert term.learned_pilot == "truth"
    env.set_pose("robot", xy=(-0.6, 0.0), env_ids=ids(1))  # out of the camera's range for the camera pilot
    env._sumo_percept_v2.mark_reset(None)
    term.compute(dt=0.0)
    _step(env, term)
    me, other = env.scene["opponent"].data, env.scene["robot"].data
    want = pilot_twist(me.root_link_pos_w[:, :2], yaw_of(me.root_link_quat_w), other.root_link_pos_w[:, :2],
                       term.speed, term.gain, TWIST_LIMITS[2], term.cfg.min_cos)
    assert torch.allclose(term.command, want, atol=1e-6), "true poses, whatever the camera sees"
    monkeypatch.setenv("SUMO_V2_LEARNED_OPP_PILOT", "bogus")
    with pytest.raises(ValueError):
        pl.OpponentPilotCommandCfg().build(_env(1, noise_free=False))
    with pytest.raises(ValueError):
        pl.OpponentPilotCommandCfg(learned_pilot="bogus")


def test_terms_step_inside_inference_mode_and_reset_outside():
    pl = _real()
    env = _env(3)
    learner = pl.CameraPilotCommandCfg().build(env)
    opp = pl.OpponentPilotCommandCfg().build(env)
    head = pl.HeadServoPoseCommandCfg(resampling_time_range=(2.0, 2.0), ranges=((0.0, 0.0),) * 4).build(env)
    for t in (learner, opp, head):
        t.reset(torch.arange(3))
    env._sumo.release_self.zero_()
    with torch.inference_mode():
        for _ in range(5):
            _step(env, learner, head, opp)
    for t in (learner, opp, head):
        t.reset(ids(1))           # a reset outside the rollout writes the same buffers in place
    _step(env, learner, head, opp)
    for buf in (learner.yaw_since, learner.dodge_timer, opp.mem.wander_twist, opp.head_yaw_cmd, head.head_cmd,
                env._sumo_percept_v2.views["robot"].hist):
        assert not buf.is_inference()


def test_v1_state_first_is_refused():
    pl = _real()
    from duck_sumo.state import sumo_state

    env = _env(2, noise_free=False)
    sumo_state(env)  # the first-creator trap: a v1 term ran first
    with pytest.raises(TypeError):
        pl.CameraPilotCommandCfg().build(env)
