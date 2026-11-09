"""duck_sumo/v2/styles.py: the scripted opponents' style laws and the true-radius edge guard (plan 5.7, 9.1).

Pure torch: runs on the laptop (Python 3.9 + torch 2.5) and on the server alike:
    cd $SUMO_ROOT && python -I -m pytest -q tests/v2/test_styles.py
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

from duck_sumo.v2 import styles as S  # noqa: E402
from duck_sumo.v2.camera_pilot import chase_twist  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    BACKPEDAL_VX,
    CAM_MIN_COS,
    CIRCLE_VY,
    EDGE_AVOID_M,
    FLANK_OFFSET_DEG,
    MATADOR_VY,
    NUM_SCRIPTED,
    RING_RADIUS_M,
    SEARCH_YAW_RATE,
    STYLE_BACKPEDAL,
    STYLE_CHARGER,
    STYLE_CIRCLER,
    STYLE_FEINTER,
    STYLE_FLANKER,
    STYLE_LEARNED,
    STYLE_MATADOR,
    STYLE_NAMES,
    STYLE_STANDER,
    STYLE_STATUE,
    STYLE_WANDER,
    TWIST_LIMITS,
)

DT = 0.02
RAD = math.pi / 180.0


def obs(beta=0.0, d=0.5, valid=True, r_hat=0.0, centre=0.0, n=1) -> S.Perceived:
    def t(x, dtype=torch.float32):
        x = torch.as_tensor(x, dtype=dtype)
        return x.expand(n).clone() if x.dim() == 0 else x.reshape(n).clone()

    return S.Perceived(beta=t(beta), d=t(d), valid=t(valid, torch.bool), r_hat=t(r_hat), centre_beta=t(centre))


def params(n=1, speed=0.25, gain=2.0, go_deg=30.0, hold_deg=20.0, flank=1.0, circle=1.0, feint_go=1.0,
           feint_stop=0.5, wander=2.0) -> S.StyleParams:
    prm = S.StyleParams.zeros(n, "cpu")
    for name, v in (("speed", speed), ("gain", gain), ("beta_go", go_deg * RAD), ("beta_hold", hold_deg * RAD),
                    ("flank_sign", flank), ("circle_sign", circle), ("feint_go", feint_go),
                    ("feint_stop", feint_stop), ("wander_period", wander)):
        getattr(prm, name).fill_(v)
    return prm


def memory(n=1, prm=None) -> S.StyleMemory:
    mem = S.StyleMemory.zeros(n, "cpu")
    prm = prm or params(n)
    mem.reset(slice(None), feint_go=prm.feint_go, search_sign=torch.ones(n))
    return mem


def twist(style, o, prm=None, mem=None, **kw):
    n = o.beta.shape[0]
    prm = prm or params(n)
    mem = mem or memory(n, prm)
    st = torch.full((n,), style) if isinstance(style, int) else style
    return S.style_twist(st, o, prm, mem, DT, **kw), mem


def in_limits(tw):
    return all(float(tw[:, i].abs().max()) <= lim + 1e-6 for i, lim in enumerate(TWIST_LIMITS))


# --- percept view --------------------------------------------------------------------------------------------


def test_perceived_from_percept():
    beta, d, r, c = 0.4, 0.3, 0.25, -1.0
    p = torch.tensor([[1.0, math.sin(beta), math.cos(beta), d, 0.0, r / RING_RADIUS_M, math.sin(c), math.cos(c),
                       0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0]])
    o = S.perceived_from_percept(p, torch.tensor([0.1, 0.0]))
    assert o.beta[0] == pytest.approx(beta - 0.1, abs=1e-6) and o.d[0] == pytest.approx(d)
    assert o.r_hat[0] == pytest.approx(r) and o.centre_beta[0] == pytest.approx(c, abs=1e-6)
    assert o.valid.tolist() == [True, False]


# --- the laws ------------------------------------------------------------------------------------------------


def test_charger_turn_go_hysteresis():
    prm = params(go_deg=30.0, hold_deg=20.0, gain=2.0, speed=0.25)   # inside the 0.30 cap (G1)
    mem = memory(1, prm)
    seq = [(5.0, "go"), (35.0, "turn"), (25.0, "turn"), (19.0, "go"), (25.0, "go"), (31.0, "turn")]
    for deg, mode in seq:
        tw, _ = twist(STYLE_CHARGER, obs(beta=deg * RAD), prm, mem)
        if mode == "go":
            assert tw[0, 0] == pytest.approx(0.25) and tw[0, 2] == pytest.approx(min(2.0 * deg * RAD, 1.0), abs=1e-6)
        else:
            assert tw[0, 0] == 0.0
            assert tw[0, 2] == pytest.approx(min(max(2.0 * deg * RAD, S.TURN_WZ_FLOOR), 1.0), abs=1e-6)
        assert bool(mem.turn_mode[0]) == (mode == "turn")
    # turn mode floor: |wz| >= 0.6 even for a small k |beta|, sign follows beta
    prm2 = params(gain=1.0, go_deg=25.0, hold_deg=15.0)
    tw, _ = twist(STYLE_CHARGER, obs(beta=-26.0 * RAD), prm2)
    assert tw[0, 2] == pytest.approx(-S.TURN_WZ_FLOOR)
    # the hysteresis state does not move while the track is lost
    mem3 = memory(1, prm)
    twist(STYLE_CHARGER, obs(beta=40.0 * RAD), prm, mem3)
    twist(STYLE_CHARGER, obs(beta=0.0, valid=False), prm, mem3)
    assert bool(mem3.turn_mode[0])


def test_flanker_aims_off_until_close():
    prm = params(flank=1.0, gain=2.0, go_deg=40.0, hold_deg=25.0)
    far, _ = twist(STYLE_FLANKER, obs(beta=0.0, d=0.5), prm)
    assert far[0, 2] == pytest.approx(-2.0 * FLANK_OFFSET_DEG * RAD, abs=1e-6), "aims 15 deg off (flank sign +1)"
    close, _ = twist(STYLE_FLANKER, obs(beta=0.0, d=0.19), prm)
    assert close[0, 2] == pytest.approx(0.0, abs=1e-6), "straight at it inside 0.20 m"


def test_circler_adds_vy_inside_020():
    tw, _ = twist(STYLE_CIRCLER, obs(beta=0.0, d=torch.tensor([0.19, 0.25]), n=2), params(2, circle=-1.0))
    assert tw[0, 1] == pytest.approx(-CIRCLE_VY) and tw[1, 1] == 0.0
    assert torch.allclose(tw[:, 0], torch.full((2,), 0.25))   # params()' speed


def test_matador_sidesteps_at_the_edge_else_holds_and_faces():
    # centre to the left (+), opponent close, past the edge radius -> vy = +0.30, still facing
    tw, _ = twist(STYLE_MATADOR, obs(beta=0.1, d=0.2, r_hat=0.40, centre=0.6), params())
    assert tw[0, 0] == 0.0 and tw[0, 1] == pytest.approx(MATADOR_VY) and tw[0, 2] == pytest.approx(0.2)
    tw, _ = twist(STYLE_MATADOR, obs(beta=0.1, d=0.2, r_hat=0.40, centre=-0.6), params())
    assert tw[0, 1] == pytest.approx(-MATADOR_VY), "toward the centre's side"
    # the centre behind: turn to it on the spot
    tw, _ = twist(STYLE_MATADOR, obs(beta=0.1, d=0.2, r_hat=0.40, centre=2.5), params())
    assert tw[0, 0] == 0.0 and tw[0, 1] == 0.0 and tw[0, 2] == pytest.approx(1.0)
    # not at the edge, or the opponent far: hold and face
    for o in (obs(beta=0.3, d=0.2, r_hat=0.30, centre=0.6), obs(beta=0.3, d=0.4, r_hat=0.45, centre=0.6)):
        tw, _ = twist(STYLE_MATADOR, o, params())
        assert tw[0, 0] == 0.0 and tw[0, 1] == 0.0 and tw[0, 2] == pytest.approx(0.6)


def test_backpedal_backs_while_facing_then_circles_at_the_edge():
    tw, _ = twist(STYLE_BACKPEDAL, obs(beta=0.2, r_hat=0.2), params())
    assert tw[0, 0] == pytest.approx(BACKPEDAL_VX) and tw[0, 1] == 0.0 and tw[0, 2] == pytest.approx(0.4)
    tw, _ = twist(STYLE_BACKPEDAL, obs(beta=0.2, r_hat=0.36), params(circle=-1.0))
    assert tw[0, 0] == 0.0 and tw[0, 1] == pytest.approx(-CIRCLE_VY) and tw[0, 2] == pytest.approx(0.4)


def test_feinter_timers():
    prm = params(feint_go=0.5, feint_stop=0.3, go_deg=40.0, hold_deg=25.0)
    mem = memory(1, prm)
    going = []
    for _ in range(130):
        tw, _ = twist(STYLE_FEINTER, obs(beta=0.0), prm, mem)
        going.append(tw[0, 0].item() > 0.0)
    # 0.5 s go = 25 steps (the first call is the first go step), 0.3 s stop = 15 steps, repeating exactly
    runs, cur, cnt = [], going[0], 0
    for g in going:
        if g == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = g, 1
    assert going[0] is True
    assert runs[:5] == [(True, 25), (False, 15), (True, 25), (False, 15), (True, 25)], runs[:5]


def test_stander_and_statue_are_zero_even_without_track():
    for style in (STYLE_STANDER, STYLE_STATUE):
        for valid in (True, False):
            tw, _ = twist(style, obs(beta=1.0, d=0.1, valid=valid, r_hat=0.45))
            assert torch.all(tw == 0.0), STYLE_NAMES[style]


def test_wander_random_twists_change_every_period_and_return_to_centre():
    g = torch.Generator().manual_seed(3)
    prm = params(wander=0.2)  # 10 steps
    mem = memory(1, prm)
    seen = []
    for _ in range(31):
        tw, _ = twist(STYLE_WANDER, obs(beta=0.0, valid=False, r_hat=0.1), prm, mem, generator=g)
        seen.append(tw[0].clone())
        assert in_limits(tw)
    assert torch.equal(seen[0], seen[9]) and not torch.equal(seen[9], seen[10]), "new twist every 10 steps"
    assert torch.equal(seen[10], seen[19]) and not torch.equal(seen[19], seen[20])
    assert seen[0][2] != SEARCH_YAW_RATE, "the wanderer ignores the opponent: no search"
    # past the edge radius: home to the centre (chase law on the centre bearing, min cos 0)
    tw, _ = twist(STYLE_WANDER, obs(r_hat=0.36, centre=0.5), prm, mem, generator=g)
    want = chase_twist(torch.tensor([0.5]), prm.speed, prm.gain, 1.0, 0.0)
    assert torch.allclose(tw, want, atol=1e-6)
    tw, _ = twist(STYLE_WANDER, obs(r_hat=0.36, centre=3.0), prm, mem, generator=g)
    assert tw[0, 0] == 0.0 and tw[0, 2] == pytest.approx(1.0), "facing out: turn first"


def test_learned_is_the_chase_law_and_searches_without_track():
    o = obs(beta=torch.tensor([0.3, -2.0, 0.3]), valid=torch.tensor([True, True, False]), n=3)
    tw, mem = twist(STYLE_LEARNED, o, params(3, speed=0.3, gain=1.5))
    want = chase_twist(o.beta[:2], 0.3, 1.5, 1.0, CAM_MIN_COS)
    assert torch.allclose(tw[:2], want, atol=1e-6)
    assert torch.allclose(tw[2], torch.tensor([0.0, 0.0, SEARCH_YAW_RATE]))


def test_no_track_search_follows_last_seen_side():
    prm = params()
    mem = memory(1, prm)
    twist(STYLE_CHARGER, obs(beta=-0.5), prm, mem)
    assert mem.search_sign[0] == -1.0
    for style in (STYLE_CHARGER, STYLE_FLANKER, STYLE_CIRCLER, STYLE_MATADOR, STYLE_FEINTER, STYLE_BACKPEDAL):
        tw, _ = twist(style, obs(valid=False, r_hat=0.45, d=0.1), prm, mem)
        assert torch.allclose(tw[0], torch.tensor([0.0, 0.0, -SEARCH_YAW_RATE])), STYLE_NAMES[style]


def test_every_style_within_limits_on_random_inputs():
    g = torch.Generator().manual_seed(7)
    n = 4000
    o = S.Perceived(beta=(torch.rand(n, generator=g) * 2 - 1) * math.pi, d=torch.rand(n, generator=g) * 1.5,
                    valid=torch.rand(n, generator=g) < 0.8, r_hat=torch.rand(n, generator=g) * 0.6,
                    centre_beta=(torch.rand(n, generator=g) * 2 - 1) * math.pi)
    prm = params(n, speed=0.40, gain=3.0, go_deg=25.0, hold_deg=15.0)
    prm.flank_sign.copy_(torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0))
    mem = memory(n, prm)
    style = torch.randint(0, len(STYLE_NAMES), (n,), generator=g)
    for _ in range(30):
        tw = S.style_twist(style, o, prm, mem, DT, generator=g)
        assert in_limits(tw) and torch.isfinite(tw).all()


def test_style_memory_reset():
    mem = S.StyleMemory.zeros(3, "cpu")
    mem.turn_mode.fill_(True)
    mem.feint_going.fill_(False)
    mem.wander_timer.fill_(5.0)
    mem.yaw_since.fill_(1.0)
    mem.reset(torch.tensor([0, 2]), feint_go=torch.tensor([1.5, 2.5]), search_sign=torch.tensor([-1.0, 1.0]))
    assert mem.turn_mode.tolist() == [False, True, False]
    assert mem.feint_timer.tolist() == [1.5, 0.0, 2.5] and mem.feint_going.tolist() == [True, False, True]
    assert mem.wander_timer.tolist() == [0.0, 5.0, 0.0] and mem.yaw_since.tolist() == [0.0, 1.0, 0.0]
    assert mem.search_sign.tolist() == [-1.0, 1.0, 1.0]


# --- edge guard ------------------------------------------------------------------------------------------------


def test_edge_frame():
    p = torch.tensor([[0.4, 0.0], [0.4, 0.0], [0.0, -0.3], [0.0, 0.0]])
    yaw = torch.tensor([0.0, math.pi / 2, 0.0, 0.3])
    r, out_b, cb = S.edge_frame(p, yaw)
    assert torch.allclose(r, torch.tensor([0.4, 0.4, 0.3, 0.0]))
    assert torch.allclose(out_b[0], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(out_b[1], torch.tensor([0.0, -1.0]), atol=1e-6), "facing +y, outward +x is to the right"
    assert torch.allclose(out_b[2], torch.tensor([0.0, -1.0]), atol=1e-6)
    assert abs(abs(cb[0].item()) - math.pi) < 1e-5, "centre behind"
    assert cb[1].item() == pytest.approx(math.pi / 2, abs=1e-6), "centre to the left"
    assert cb[2].item() == pytest.approx(math.pi / 2, abs=1e-6)
    assert torch.isfinite(out_b[3]).all() and torch.isfinite(cb[3])


def test_edge_guard_removes_outward_and_turns_to_centre_charger_exempt():
    # duck at (0.40, 0) facing +x (outward): a forward command is fully outward
    p = torch.tensor([[0.40, 0.0]] * 4 + [[0.30, 0.0]])
    yaw = torch.zeros(5)
    r, out_b, cb = S.edge_frame(p, yaw)
    tw = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.2, 0.0], [-0.3, 0.1, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])
    style = torch.tensor([STYLE_WANDER, STYLE_BACKPEDAL, STYLE_MATADOR, STYLE_CHARGER, STYLE_WANDER])
    g = S.edge_guard(tw, r, out_b, cb, S.edge_exempt(style))
    assert g[0, 0] == pytest.approx(0.0, abs=1e-6) and g[0, 1] == 0.0, "outward part removed"
    assert g[1, 0] == pytest.approx(0.0, abs=1e-6) and g[1, 1] == pytest.approx(0.2), "tangential part kept"
    assert g[2, 0] == pytest.approx(-0.3) and g[2, 1] == pytest.approx(0.1), "inward part kept"
    assert abs(g[0, 2].item()) == pytest.approx(TWIST_LIMITS[2]), "turns toward the centre (behind: full rate)"
    assert torch.equal(g[3], tw[3]), "the charger is exempt (a missed charge may run out)"
    assert torch.equal(g[4], tw[4]), "inside EDGE_AVOID_M: unchanged"
    # radial velocity after the guard is never outward, for any heading and command
    gen = torch.Generator().manual_seed(5)
    n = 2000
    ang = torch.rand(n, generator=gen) * 2 * math.pi
    rad = EDGE_AVOID_M + 0.1 * torch.rand(n, generator=gen)
    p = torch.stack((rad * torch.cos(ang), rad * torch.sin(ang)), -1)
    yaw = (torch.rand(n, generator=gen) * 2 - 1) * math.pi
    r, out_b, cb = S.edge_frame(p, yaw)
    tw = (torch.rand(n, 3, generator=gen) * 2 - 1) * torch.tensor(TWIST_LIMITS)
    g = S.edge_guard(tw, r, out_b, cb, torch.zeros(n, dtype=torch.bool))
    assert float((g[:, :2] * out_b).sum(-1).max()) <= 1e-6
    lim = torch.tensor(TWIST_LIMITS)
    assert bool((g.abs() <= lim + 1e-6).all()), "the guarded twist stays inside VelStand's trained ranges"
    assert torch.all(torch.sign(g[:, 2]) == torch.sign(cb)) | torch.all((g[:, 2] == 0) == (cb == 0))


def test_edge_guard_never_leaves_twist_limits_at_the_corners():
    """Corner commands at the caps (wander (0.30, +-0.30), circler (0.30, 0.15)) and the old 0.4 corners at
    r = 0.40 m over every heading: removing the outward part leaves |vx| or |vy| up to 0.36 at the caps (0.45 / 0.40
    at the old corners); the guard scales (vx, vy) to fit, keeping the direction (never outward)."""
    n = 3600
    yaw = torch.linspace(-math.pi, math.pi, n)
    p = torch.tensor([[0.40, 0.0]]).expand(n, 2)
    r, out_b, cb = S.edge_frame(p, yaw)
    lim = torch.tensor(TWIST_LIMITS)
    lx, ly = TWIST_LIMITS[0], TWIST_LIMITS[1]
    for vx, vy in ((lx, ly), (lx, -ly), (lx, 0.15), (-lx, ly), (0.4, 0.3), (0.4, 0.15)):
        tw = torch.tensor([[vx, vy, 0.0]]).expand(n, 3).clone()
        g = S.edge_guard(tw, r, out_b, cb, torch.zeros(n, dtype=torch.bool))
        assert bool((g.abs() <= lim + 1e-6).all()), (vx, vy)
        assert float((g[:, :2] * out_b).sum(-1).max()) <= 1e-6
        removed = (tw[:, :2] * out_b).sum(-1).clamp(min=0)
        vxy_g = tw[:, :2] - removed[:, None] * out_b
        cos = (g[:, :2] * vxy_g).sum(-1) / (g[:, :2].norm(dim=-1) * vxy_g.norm(dim=-1)).clamp(min=1e-9)
        moving = vxy_g.norm(dim=-1) > 1e-3       # float32: the direction of a near-zero vector is noise
        assert bool((cos[moving] > 1 - 1e-4).all()), "scaled, not bent: same direction as the guarded vector"


def test_edge_exempt_codes():
    ex = S.edge_exempt(torch.arange(len(STYLE_NAMES)))
    assert ex.tolist() == [True] + [False] * (NUM_SCRIPTED - 1) + [True, True], \
        "guard every scripted style but the charger; learned and statue are not scripted"
