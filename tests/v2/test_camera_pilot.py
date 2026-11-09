"""duck_sumo/v2/camera_pilot.py: the learner's camera-pilot laws (plan 5.6, test table 9.1).

Pure torch: runs on the laptop (Python 3.9 + torch 2.5) and on the server alike:
    cd $SUMO_ROOT && python -I -m pytest -q tests/v2/test_camera_pilot.py
The brain parity test executes duck_sumo/brain.py's head (the part above its mjlab marker, as tests/test_brain.py
does); brain.py itself is never imported (plan ground rule 3).
"""

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import camera_pilot as cp  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    CIRCLE_VY,
    CMD_PAUSE_GRAVITY_Z,
    CMD_RESUME_UP_STEPS,
    DODGE_HOLD_STEPS,
    DODGE_VY,
    HEAD_SERVO_LIMIT_RAD,
    HEAD_SERVO_RATE_RPS,
    PILOT_CHARGER,
    PILOT_CIRCLER,
    PILOT_RETREAT,
    PILOT_SIDESTEP,
    RETREAT_VX,
    RING_RADIUS_M,
    TRACK_TIMEOUT_STEPS,
    TWIST_LIMITS,
    UP_GRAVITY_Z,
    UP_HEIGHT_M,
)

ATOL = 1e-6
BRAIN_PY = HERE.parents[1] / "duck_sumo" / "brain.py"
MARKER = "\n# >>> mjlab part <<<"


def percept(valid=1.0, beta=0.0, d=0.5, age=0.0, r=0.0, centre=0.0, rr=0.0, br=0.0, n=None) -> torch.Tensor:
    """A (n, 10) percept from per-env (or scalar) values, laid out as perception.py's observe()."""
    vals = [torch.as_tensor(x, dtype=torch.float32) for x in (valid, beta, d, age, r, centre, rr, br)]
    n = n or max(v.numel() for v in vals)
    valid, beta, d, age, r, centre, rr, br = [v.expand(n) if v.dim() == 0 else v.reshape(n) for v in vals]
    return torch.stack((valid, valid * torch.sin(beta), valid * torch.cos(beta), valid * d,
                        valid * age / TRACK_TIMEOUT_STEPS, r / RING_RADIUS_M, torch.sin(centre), torch.cos(centre),
                        valid * rr, valid * br), dim=-1)


def buffers(n: int):
    return torch.zeros(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int8)


def run(mode, p, speed=0.25, gain=2.0, search=0.8, side=1.0, timer=None, kind=None, yaw_since=None):
    n = p.shape[0]
    t, k = buffers(n) if timer is None else (timer, kind)
    return cp.learner_pilot_twist(
        torch.full((n,), mode) if isinstance(mode, int) else mode, p,
        torch.zeros(n) if yaw_since is None else yaw_since, torch.full((n,), speed), torch.full((n,), gain),
        torch.full((n,), search), torch.full((n,), side), t, k), t, k


def _brain_head() -> dict:
    src = BRAIN_PY.read_text()
    assert src.count(MARKER) == 1
    ns = {"__name__": "duck_sumo_brain_head", "__file__": str(BRAIN_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(BRAIN_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


# --- copies of brain.py --------------------------------------------------------------------------------------


def test_pursuit_and_yaw_since_equal_brain_law():
    b = _brain_head()
    g = torch.Generator().manual_seed(0)
    n = 512
    beta = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    d = torch.rand(n, generator=g) * 1.4
    age = torch.randint(0, TRACK_TIMEOUT_STEPS, (n,), generator=g).float()
    valid = (torch.rand(n, generator=g) < 0.7).float()
    p10 = percept(valid, beta, d, age, n=n)
    p8 = p10[:, :8]
    yaw_since = (torch.rand(n, generator=g) * 2 - 1) * 0.5
    for speed, gain in ((0.4, 1.5), (0.25, 2.5), (0.33, 2.0)):
        want = b["percept_pilot_twist"](p8, yaw_since, speed=speed, gain=gain, max_yaw_rate=TWIST_LIMITS[2],
                                        min_cos=0.25, search_yaw_rate=0.0)
        got = cp.pursuit_twist(p10, yaw_since, speed, gain, TWIST_LIMITS[2], 0.25)
        assert torch.allclose(got, want, atol=ATOL), "pursuit = brain.py:278-297 where valid, 0 elsewhere"
        got_t = cp.pursuit_twist(p10, yaw_since, torch.full((n,), speed), torch.full((n,), gain), TWIST_LIMITS[2],
                                 0.25)
        assert torch.allclose(got_t, want, atol=ATOL), "per-env speed and gain"
    rate = torch.randn(n, generator=g)
    assert torch.allclose(cp.track_yaw_since(yaw_since, p10, rate, 0.02),
                          b["track_yaw_since"](yaw_since, p8, rate, 0.02), atol=ATOL)


def test_pursuit_known_values():
    p = percept(valid=[1.0, 1.0, 1.0, 0.0], beta=[0.0, 0.4, math.pi, 0.3], n=4)
    tw = cp.pursuit_twist(p, torch.zeros(4), 0.4, 2.0)
    assert torch.allclose(tw[0], torch.tensor([0.4, 0.0, 0.0]), atol=ATOL), "dead ahead: full speed, no turn"
    assert tw[1, 2] == pytest.approx(0.8, abs=1e-6) and tw[1, 0] == pytest.approx(0.4 * math.cos(0.4), abs=1e-6)
    assert tw[2, 0] == pytest.approx(0.1, abs=1e-6) and abs(tw[2, 2]) == pytest.approx(1.0, abs=1e-6), "behind"
    assert torch.all(tw[3] == 0.0), "no track: zero (callers add their search)"
    # yaw_since rotates the held bearing into the current frame
    tw2 = cp.pursuit_twist(percept(beta=0.4, n=1), torch.tensor([0.4]), 0.4, 2.0)
    assert tw2[0, 2] == pytest.approx(0.0, abs=1e-6)


def test_track_yaw_since_zero_on_landing_else_integrates():
    ys = torch.tensor([0.3, 0.3, 0.3])
    p = percept(valid=[1.0, 1.0, 0.0], age=[0.0, 5.0, 0.0], n=3)
    out = cp.track_yaw_since(ys, p, torch.tensor([1.0, 1.0, 1.0]), 0.02)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(0.32) and out[2] == pytest.approx(0.32)


# --- learner modes -------------------------------------------------------------------------------------------


def test_charger_is_pursuit_and_circler_adds_vy_only_when_close():
    p = percept(beta=[0.2, 0.2, 0.2], d=[0.5, 0.19, 0.21], n=3)
    charge, _, _ = run(PILOT_CHARGER, p)
    want = cp.pursuit_twist(p, torch.zeros(3), 0.25, 2.0)   # run()'s speed, inside the 0.30 cap
    assert torch.allclose(charge, want, atol=ATOL)
    for side in (1.0, -1.0):
        circ, _, _ = run(PILOT_CIRCLER, p, side=side)
        assert circ[0, 1] == 0.0 and circ[2, 1] == 0.0, "no vy at d >= CIRCLE_WITHIN_M"
        assert circ[1, 1] == pytest.approx(side * CIRCLE_VY), "vy = side * CIRCLE_VY inside 0.20 m"
        assert torch.allclose(circ[:, [0, 2]], want[:, [0, 2]], atol=ATOL)
        assert abs(circ[1, 1]) <= TWIST_LIMITS[1]


def test_sidestepper_triggers_only_when_close_and_closing():
    # rows: (gap, range rate) combinations; only row 0 satisfies d < 0.25 and rr < -0.10
    p = percept(beta=0.1, d=[0.20, 0.30, 0.20, 0.20, 0.20], rr=[-0.2, -0.2, -0.05, 0.3, -0.2],
                valid=[1, 1, 1, 1, 0], centre=0.5, n=5)
    tw, timer, kind = run(PILOT_SIDESTEP, p)
    assert timer.tolist() == [DODGE_HOLD_STEPS - 1, 0, 0, 0, 0]
    assert kind[0].item() == cp.DODGE_LEFT
    assert tw[0, 0] == 0.0 and tw[0, 1] == pytest.approx(DODGE_VY), "vx 0, vy toward the centre side (left)"
    assert tw[0, 2] == pytest.approx(0.2), "keeps facing: wz = k beta"
    assert tw[1, 1] == 0.0 and tw[2, 1] == 0.0 and tw[3, 1] == 0.0
    # no track: search, never a dodge
    assert torch.allclose(tw[4], torch.tensor([0.0, 0.0, 0.8]))
    # the charger never dodges
    _, t2, _ = run(PILOT_CHARGER, p)
    assert torch.all(t2 == 0)


def test_sidestep_holds_for_dodge_hold_steps_and_side_follows_centre():
    for centre, sign, code in ((1.0, 1.0, cp.DODGE_LEFT), (-1.0, -1.0, cp.DODGE_RIGHT)):
        timer, kind = buffers(1)
        close = percept(beta=0.0, d=0.2, rr=-0.3, centre=centre, n=1)
        far = percept(beta=0.0, d=0.6, rr=0.0, centre=-centre, n=1)  # the centre flips: the stored side holds
        vys = []
        for step in range(DODGE_HOLD_STEPS + 3):
            tw, timer, kind = run(PILOT_SIDESTEP, close if step == 0 else far, timer=timer, kind=kind)
            vys.append(tw[0, 1].item())
            if step == 0:
                assert kind[0].item() == code
        assert vys[:DODGE_HOLD_STEPS] == [pytest.approx(sign * DODGE_VY)] * DODGE_HOLD_STEPS
        assert vys[DODGE_HOLD_STEPS:] == [0.0] * 3, "back to pursuit after DODGE_HOLD_STEPS steps"
        assert timer[0].item() == 0 and kind[0].item() == cp.DODGE_NONE


def test_dodge_machine_frozen_while_held():
    """A charging opponent closes while the learner is still held (opp_first starts): no dodge triggers and a running
    one keeps its clock, so the full dodge starts at the release instead of being used up behind a zero command."""
    close = percept(beta=0.0, d=0.2, rr=-0.3, centre=1.0, n=2)
    timer, kind = buffers(2)
    held = torch.tensor([True, False])
    for _ in range(5):
        cp.learner_pilot_twist(torch.full((2,), PILOT_SIDESTEP), close, torch.zeros(2), 0.35, 2.0,
                               torch.full((2,), 0.8), torch.ones(2), timer, kind, held=held)
    assert timer.tolist() == [0, DODGE_HOLD_STEPS - 5] and kind.tolist() == [cp.DODGE_NONE, cp.DODGE_LEFT]
    # released: the held row triggers now, with the whole DODGE_HOLD_STEPS ahead
    cp.learner_pilot_twist(torch.full((2,), PILOT_SIDESTEP), close, torch.zeros(2), 0.35, 2.0,
                           torch.full((2,), 0.8), torch.ones(2), timer, kind, held=torch.tensor([False, False]))
    assert timer[0].item() == DODGE_HOLD_STEPS - 1 and kind[0].item() == cp.DODGE_LEFT
    # a dodge already running when a hold starts (not a real flow, but the freeze is exact): clock and kind kept
    t2, k2 = torch.tensor([7], dtype=torch.int32), torch.tensor([cp.DODGE_RIGHT], dtype=torch.int8)
    cp.learner_pilot_twist(torch.full((1,), PILOT_SIDESTEP), close[:1], torch.zeros(1), 0.35, 2.0,
                           torch.full((1,), 0.8), torch.ones(1), t2, k2, held=torch.tensor([True]))
    assert t2.item() == 7 and k2.item() == cp.DODGE_RIGHT


def test_retreater_backs_only_with_room_else_sidesteps():
    p = percept(beta=0.1, d=0.2, rr=-0.3, r=[0.10, 0.29, 0.31, 0.45], centre=-0.5, n=4)
    tw, timer, kind = run(PILOT_RETREAT, p)
    assert torch.all(timer == DODGE_HOLD_STEPS - 1)
    assert torch.allclose(tw[:2, 0], torch.full((2,), RETREAT_VX)) and torch.all(tw[:2, 1] == 0.0), "room behind"
    assert torch.all(tw[2:, 0] == 0.0) and torch.allclose(tw[2:, 1], torch.full((2,), -DODGE_VY)), \
        "no room: the sidestep toward the centre's side (right here)"
    assert torch.allclose(tw[:, 2], torch.full((4,), 0.2))
    # a retreat that reaches the edge radius mid-dodge turns into the sidestep of its side
    edge = percept(beta=0.1, d=0.2, rr=0.0, r=0.35, centre=-0.5, n=4)
    tw2, _, _ = run(PILOT_RETREAT, edge, timer=timer, kind=kind)
    assert torch.all(tw2[:, 0] == 0.0) and torch.allclose(tw2[:, 1], torch.full((4,), -DODGE_VY))


def test_search_after_the_track_times_out_every_mode():
    for mode in (PILOT_CHARGER, PILOT_CIRCLER, PILOT_SIDESTEP, PILOT_RETREAT):
        p = percept(valid=0.0, beta=0.3, d=0.1, n=2)
        tw = cp.learner_pilot_twist(torch.full((2,), mode), p, torch.zeros(2), 0.35, 2.0,
                                    torch.tensor([0.8, -0.8]), torch.ones(2), *buffers(2))
        assert torch.allclose(tw, torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, -0.8]]))


def test_dodge_clock_runs_while_searching():
    timer, kind = buffers(1)
    _, timer, kind = run(PILOT_SIDESTEP, percept(d=0.2, rr=-0.3, n=1), timer=timer, kind=kind)
    tw, timer, kind = run(PILOT_SIDESTEP, percept(valid=0.0, n=1), timer=timer, kind=kind)
    assert timer[0].item() == DODGE_HOLD_STEPS - 2
    assert torch.allclose(tw[0], torch.tensor([0.0, 0.0, 0.8])), "the search overrides the dodge"


def test_update_search_sign_at_the_timeout_edge_only():
    """F10: the sign is set once, on the step the track times out, from the bearing of the last detection's
    dead-reckoned estimate seen from the current odometry pose; kept on every other step."""
    sign = torch.tensor([1.0, -1.0, -1.0, -1.0, 1.0, 1.0])
    was = torch.tensor([True, True, True, False, True, True])
    valid = torch.tensor([False, False, True, False, False, False])
    est = torch.tensor([[0.2, -0.1], [0.2, 0.1], [0.2, -0.1], [0.2, 0.1], [0.3, 0.0], [-0.2, 0.1]])
    pos = torch.zeros(6, 2)
    yaw = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, math.pi])
    out = cp.update_search_sign(sign, was, valid, est, pos, yaw)
    # 0: lost, estimate to the right -> -1; 1: lost, left -> +1; 2: still valid -> kept; 3: already searching ->
    # kept (no re-aim while turning); 4: dead ahead (bearing 0) -> kept; 5: facing -x, estimate behind-left of the
    # origin is ahead-right of the heading -> -1
    assert out.tolist() == [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0]


def test_update_search_sign_uses_translation_not_only_rotation():
    """The case the held bearing gets wrong (diag F10): seen slightly left, then the duck walks sideways past the
    opponent's line without turning. The rotation-only held bearing still says left; the dead-reckoned estimate is
    now to the right."""
    est = torch.tensor([[0.20, 0.05]])            # detection at the start pose (0, 0): bearing +14 deg, left
    p_seen = percept(valid=1.0, beta=math.atan2(0.05, 0.20), d=0.206, n=1)
    assert cp.held_bearing(p_seen, torch.zeros(1)).item() > 0, "the held bearing (no rotation since) says left"
    out = cp.update_search_sign(torch.ones(1), torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), est,
                                torch.tensor([[0.0, 0.20]]), torch.zeros(1))
    assert out.tolist() == [-1.0], "from (0, 0.20) the estimate lies at -37 deg: search right"
    turned = cp.update_search_sign(torch.ones(1), torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
                                   est, torch.tensor([[0.0, 0.20]]), torch.tensor([-1.2]))
    assert turned.tolist() == [1.0], "the same place, heading -69 deg: now the estimate is to the left"


def test_all_modes_within_twist_limits_on_random_inputs():
    g = torch.Generator().manual_seed(1)
    n = 4096
    p = percept(valid=(torch.rand(n, generator=g) < 0.8).float(), beta=(torch.rand(n, generator=g) * 2 - 1) * 3.2,
                d=torch.rand(n, generator=g) * 1.5, age=torch.randint(0, 50, (n,), generator=g).float(),
                r=torch.rand(n, generator=g) * 0.6, centre=(torch.rand(n, generator=g) * 2 - 1) * 3.2,
                rr=torch.randn(n, generator=g), br=torch.randn(n, generator=g), n=n)
    mode = torch.randint(0, 4, (n,), generator=g)
    timer, kind = buffers(n)
    for _ in range(5):
        tw, timer, kind = run(mode, p, speed=0.4, gain=3.0, search=1.0, timer=timer, kind=kind,
                              side=1.0)
        for i, lim in enumerate(TWIST_LIMITS):
            assert float(tw[:, i].abs().max()) <= lim + 1e-6
        assert torch.isfinite(tw).all()
        assert int(kind.min()) >= 0 and int(kind.max()) <= cp.DODGE_BACK_RIGHT
        assert int(timer.min()) >= 0 and int(timer.max()) < DODGE_HOLD_STEPS


def test_needs_the_v2_percept_width():
    with pytest.raises(ValueError):
        cp.learner_pilot_twist(torch.zeros(1), torch.zeros(1, 8), torch.zeros(1), 0.3, 2.0, torch.zeros(1),
                               torch.ones(1), *buffers(1))


def test_clamp_twist():
    tw = torch.tensor([[1.0, -1.0, 5.0], [0.1, 0.2, -0.3]])
    assert torch.allclose(cp.clamp_twist(tw), torch.tensor([[0.4, -0.3, 1.0], [0.1, 0.2, -0.3]]))
    assert TWIST_LIMITS == (0.4, 0.3, 1.0)
    assert torch.allclose(cp.clamp_twist(tw, (0.4, 0.3, 1.0)), torch.tensor([[0.4, -0.3, 1.0], [0.1, 0.2, -0.3]]))


# --- head servo ---------------------------------------------------------------------------------------------


def test_head_servo_clamp_rate_limit_and_decay():
    step = HEAD_SERVO_RATE_RPS * 0.02
    cmd = torch.zeros(3)
    p = percept(valid=1.0, beta=[0.03, 2.0, -2.0], n=3)
    out = cp.head_servo(cmd, p, torch.zeros(3))
    assert out[0] == pytest.approx(0.03), "a small error is reached at once"
    assert out[1] == pytest.approx(step) and out[2] == pytest.approx(-step), "rate limited to 3 rad/s"
    for _ in range(200):
        out = cp.head_servo(out, p, torch.zeros(3))
    assert out[1] == pytest.approx(HEAD_SERVO_LIMIT_RAD) and out[2] == pytest.approx(-HEAD_SERVO_LIMIT_RAD), \
        "clamped at +-1.2 rad"
    # the track is lost: ease back to 0 at the same rate
    lost = percept(valid=0.0, beta=2.0, n=3)
    nxt = cp.head_servo(out, lost, torch.zeros(3))
    assert nxt[1] == pytest.approx(HEAD_SERVO_LIMIT_RAD - step)
    for _ in range(200):
        nxt = cp.head_servo(nxt, lost, torch.zeros(3))
    assert torch.all(nxt == 0.0)
    # the target is the CURRENT-frame bearing: held bearing minus yaw turned since
    assert cp.head_servo(torch.zeros(1), percept(beta=0.05, n=1), torch.tensor([0.05]))[0] == pytest.approx(0.0)


# --- command pause while down (G1 calibration) ----------------------------------------------------------------


def gz_of(tilt_deg) -> torch.Tensor:
    """Projected gravity z of a trunk tilted by `tilt_deg` (per row): -cos(tilt)."""
    return -torch.cos(torch.as_tensor(tilt_deg, dtype=torch.float32) * math.pi / 180.0)


def pause_run(tilts, z=0.12):
    """Steps a referee-style raw-up counter (tilt < 25 deg and z > 0.09 m, referee.raw_masks) and then
    update_cmd_pause, in the run's order (the pilot reads the count of the step just simulated). `tilts`: a list of
    per-step tilt lists (one value per row). Returns the pause flag after each step, as lists."""
    n = len(tilts[0])
    paused = torch.zeros(n, dtype=torch.bool)
    up_held = torch.zeros(n, dtype=torch.int32)
    out = []
    for row in tilts:
        g = gz_of(row)
        raw_up = (g < UP_GRAVITY_Z) & (torch.full((n,), float(z)) > UP_HEIGHT_M)
        up_held.add_(1).mul_(raw_up)
        ret = cp.update_cmd_pause(paused, g, up_held)
        assert ret is paused, "in place, returns its buffer"
        out.append(paused.tolist())
    return out


def test_cmd_pause_constants():
    assert CMD_PAUSE_GRAVITY_Z == pytest.approx(-math.cos(math.radians(35.0)))
    assert CMD_RESUME_UP_STEPS == 5
    assert UP_GRAVITY_Z < CMD_PAUSE_GRAVITY_Z, "a paused frame (tilt > 35 deg) is never raw up (tilt < 25 deg)"


def test_cmd_pause_sets_on_tilt_over_35_deg_only():
    flags = pause_run([[0.0, 30.0, 34.9, 35.5, 90.0, 180.0]])
    assert flags[0] == [False, False, False, True, True, True]


def test_cmd_pause_holds_between_25_and_35_deg_and_resumes_after_5_up_steps():
    seq = [[40.0]] + [[30.0]] * 10 + [[10.0]] * 6   # down, crouched (25-35: neither up nor paused-new), up
    flags = [f[0] for f in pause_run(seq)]
    assert flags[0] and all(flags[1:11]), "stays paused while the tilt is between 25 and 35 deg"
    up = flags[11:]
    assert up[:CMD_RESUME_UP_STEPS - 1] == [True] * (CMD_RESUME_UP_STEPS - 1), "paused for the first 4 up steps"
    assert up[CMD_RESUME_UP_STEPS - 1:] == [False] * (len(up) - CMD_RESUME_UP_STEPS + 1), "resumes on the 5th"


def test_cmd_pause_unpaused_crouch_never_pauses_and_low_trunk_keeps_a_pause():
    flags = [f[0] for f in pause_run([[30.0]] * 5 + [[20.0]] * 3)]
    assert not any(flags), "a crouch below 35 deg never pauses a running command"
    # a pause also holds while the trunk is too low to count as up (z < 0.09 m), even upright
    flags = [f[0] for f in pause_run([[60.0]] + [[5.0]] * 8, z=0.08)]
    assert all(flags)


def test_cmd_pause_refall_inside_the_resume_window_repauses():
    seq = [[60.0]] + [[5.0]] * 3 + [[45.0]] + [[5.0]] * 5
    flags = [f[0] for f in pause_run(seq)]
    assert flags[:5] == [True] * 5, "the re-fall on step 5 (3 up steps in) keeps it paused"
    assert flags[5:9] == [True] * 4 and flags[9] is False, "the window restarts: 5 more up steps"


def test_cmd_pause_rows_are_independent_and_nan_sets_nothing():
    seq = [[0.0, 50.0, 30.0], [0.0, 10.0, 50.0]] + [[0.0, 10.0, 10.0]] * 5
    flags = pause_run(seq)
    assert [f[0] for f in flags] == [False] * 7
    assert [f[1] for f in flags] == [True, True, True, True, True, False, False]
    assert [f[2] for f in flags] == [False, True, True, True, True, True, False]
    paused = torch.zeros(2, dtype=torch.bool)
    cp.update_cmd_pause(paused, torch.tensor([float("nan"), -0.2]), torch.zeros(2, dtype=torch.int32))
    assert paused.tolist() == [False, True]


def test_dodge_cancelled_and_never_triggered_while_paused():
    """A sidestep running when the learner falls is cancelled (timer 0, kind none), nothing triggers while it is
    paused, and after the pause the dodge machine starts afresh."""
    close = percept(beta=0.0, d=0.2, rr=-0.3, centre=1.0, n=2)
    timer, kind = buffers(2)
    mode = torch.full((2,), PILOT_SIDESTEP)
    for _ in range(3):   # both rows start a dodge
        cp.learner_pilot_twist(mode, close, torch.zeros(2), 0.25, 2.0, torch.full((2,), 0.8), torch.ones(2),
                               timer, kind)
    assert timer.tolist() == [DODGE_HOLD_STEPS - 3] * 2 and kind.tolist() == [cp.DODGE_LEFT] * 2
    paused = torch.tensor([True, False])
    cp.learner_pilot_twist(mode, close, torch.zeros(2), 0.25, 2.0, torch.full((2,), 0.8), torch.ones(2), timer,
                           kind, paused=paused)
    assert timer.tolist() == [0, DODGE_HOLD_STEPS - 4] and kind.tolist() == [cp.DODGE_NONE, cp.DODGE_LEFT]
    for _ in range(5):   # still close and closing, but paused: no trigger
        cp.learner_pilot_twist(mode, close, torch.zeros(2), 0.25, 2.0, torch.full((2,), 0.8), torch.ones(2),
                               timer, kind, paused=paused)
    assert timer[0].item() == 0 and kind[0].item() == cp.DODGE_NONE
    # paused wins over held (both set: cancelled, not frozen)
    t2, k2 = torch.tensor([7], dtype=torch.int32), torch.tensor([cp.DODGE_RIGHT], dtype=torch.int8)
    cp.learner_pilot_twist(mode[:1], close[:1], torch.zeros(1), 0.25, 2.0, torch.full((1,), 0.8), torch.ones(1),
                           t2, k2, held=torch.tensor([True]), paused=torch.tensor([True]))
    assert t2.item() == 0 and k2.item() == cp.DODGE_NONE
    # resumed: a fresh trigger with the whole DODGE_HOLD_STEPS ahead
    cp.learner_pilot_twist(mode, close, torch.zeros(2), 0.25, 2.0, torch.full((2,), 0.8), torch.ones(2), timer,
                           kind, paused=torch.tensor([False, False]))
    assert timer[0].item() == DODGE_HOLD_STEPS - 1 and kind[0].item() == cp.DODGE_LEFT
