"""The referee pilot's control law (duck_sumo.pilot), and SumoPilotCommand's settle and stand gating on a
stand-in env (no simulation).

Run from the repo root in the duck-sumo env:  PYTHONPATH=$PWD python -m pytest tests/test_pilot.py -q
The S0 smoke cases are here: target ahead -> wz 0; target left -> wz > 0; target behind -> vx = 0.25 v, |wz| = 1.
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab_microduck", reason="duck_sumo.pilot subclasses mjlab_microduck's velocity command")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duck_sumo.constants import (  # noqa: E402
    PILOT_GAIN_RANGE,
    PILOT_MAX_YAW_RATE,
    PILOT_MIN_COS,
    PILOT_SPEED_RANGE,
    SETTLE_STEPS,
)
from duck_sumo.pilot import (  # noqa: E402
    SumoPilotCommandCfg,
    bearing,
    pilot_twist,
    wrap_to_pi,
    yaw_of,
)

ATOL = 1e-5


# --- Helpers -------------------------------------------------------------------------------------


def quat_yaw(yaw) -> torch.Tensor:
    """(n, 4) wxyz: a pure rotation of `yaw` (n,) about +z."""
    yaw = torch.as_tensor(yaw, dtype=torch.float32)
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def one(x) -> torch.Tensor:
    return torch.tensor([x], dtype=torch.float32)


def xy(x, y) -> torch.Tensor:
    return torch.tensor([[x, y]], dtype=torch.float32)


def twist_at(target_angle: float, yaw: float = 0.0, speed: float = 0.4, gain: float = 2.0) -> torch.Tensor:
    """(3,): the twist of a duck at the origin heading `yaw` toward a target 0.3 m away at world angle
    `target_angle`."""
    p_t = xy(0.3 * math.cos(target_angle), 0.3 * math.sin(target_angle))
    return pilot_twist(xy(0.0, 0.0), one(yaw), p_t, one(speed), one(gain))[0]


# --- Pure functions ------------------------------------------------------------------------------


def test_wrap_to_pi_range_and_identity():
    a = torch.linspace(-20.0, 20.0, 4001)
    w = wrap_to_pi(a)
    assert torch.all(w >= -math.pi) and torch.all(w < math.pi + 1e-6)
    # Same angle: sin and cos unchanged.
    assert torch.allclose(torch.sin(w), torch.sin(a), atol=1e-4)
    assert torch.allclose(torch.cos(w), torch.cos(a), atol=1e-4)
    inside = torch.linspace(-3.0, 3.0, 61)
    assert torch.allclose(wrap_to_pi(inside), inside, atol=1e-6)


def test_yaw_of_pure_yaw_round_trip():
    yaw = torch.linspace(-3.1, 3.1, 63)
    assert torch.allclose(yaw_of(quat_yaw(yaw)), yaw, atol=ATOL)


def test_yaw_of_ignores_roll_and_pitch():
    # q = Rz(yaw) * Ry(pitch) * Rx(roll): yaw_of reads the ZYX yaw, whatever the tilt.
    yaw = torch.tensor([0.7, -2.0, 3.0])
    pitch = torch.tensor([0.3, -0.4, 0.2])
    roll = torch.tensor([-0.25, 0.5, 0.1])
    z = torch.zeros(3)
    qy = torch.stack([torch.cos(pitch / 2), z, torch.sin(pitch / 2), z], dim=-1)
    qx = torch.stack([torch.cos(roll / 2), torch.sin(roll / 2), z, z], dim=-1)
    q = quat_mul(quat_mul(quat_yaw(yaw), qy), qx)
    assert torch.allclose(yaw_of(q), yaw, atol=ATOL)


def test_bearing_sign_convention():
    origin, yaw0 = xy(0.0, 0.0), one(0.0)
    assert bearing(origin, yaw0, xy(1.0, 0.0)).item() == pytest.approx(0.0, abs=ATOL)
    assert bearing(origin, yaw0, xy(0.0, 1.0)).item() == pytest.approx(math.pi / 2, abs=ATOL)  # left = +
    assert bearing(origin, yaw0, xy(0.0, -1.0)).item() == pytest.approx(-math.pi / 2, abs=ATOL)
    # Facing +y, a target on +x is to the right.
    assert bearing(origin, one(math.pi / 2), xy(1.0, 0.0)).item() == pytest.approx(-math.pi / 2, abs=ATOL)


def test_target_ahead_full_speed_no_turn():
    vx, vy, wz = twist_at(0.0, speed=0.4).tolist()
    assert vx == pytest.approx(0.4, abs=ATOL)
    assert vy == 0.0
    assert wz == pytest.approx(0.0, abs=ATOL)


def test_target_left_turns_left_and_right_turns_right():
    _, _, wz_left = twist_at(math.pi / 2).tolist()
    _, _, wz_right = twist_at(-math.pi / 2).tolist()
    assert wz_left > 0.0 and wz_right < 0.0
    # 2.0 * pi/2 is past the clamp; cos(90 deg) = 0 is below the floor.
    assert wz_left == pytest.approx(PILOT_MAX_YAW_RATE, abs=ATOL)
    assert wz_right == pytest.approx(-PILOT_MAX_YAW_RATE, abs=ATOL)
    assert twist_at(math.pi / 2, speed=0.4)[0].item() == pytest.approx(PILOT_MIN_COS * 0.4, abs=ATOL)


def test_target_behind_creeps_and_turns_at_max():
    vx, vy, wz = twist_at(math.pi, speed=0.4).tolist()
    assert vx == pytest.approx(PILOT_MIN_COS * 0.4, abs=ATOL)  # 0.25 v
    assert vy == 0.0
    assert abs(wz) == pytest.approx(PILOT_MAX_YAW_RATE, abs=ATOL)


def test_small_bearing_is_proportional():
    beta, v, k = 0.2, 0.35, 2.0
    vx, _, wz = twist_at(beta, speed=v, gain=k).tolist()
    assert wz == pytest.approx(k * beta, abs=ATOL)
    assert vx == pytest.approx(v * math.cos(beta), abs=ATOL)


def test_bearing_wraps_across_pi():
    # Heading 3.0 rad, target at world angle -3.0 rad: 0.283 rad to the LEFT, not 6 rad to the right.
    beta = 2.0 * math.pi - 6.0
    vx, _, wz = twist_at(-3.0, yaw=3.0, speed=0.4, gain=2.0).tolist()
    assert wz == pytest.approx(2.0 * beta, abs=1e-4)
    assert vx == pytest.approx(0.4 * math.cos(beta), abs=1e-4)


def test_invariant_to_moving_and_turning_the_whole_scene():
    g = torch.Generator().manual_seed(0)
    n = 256
    p_s = torch.rand(n, 2, generator=g) - 0.5
    p_t = torch.rand(n, 2, generator=g) - 0.5
    yaw = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    v = torch.rand(n, generator=g) * 0.2 + 0.3
    k = torch.rand(n, generator=g) + 1.5
    base = pilot_twist(p_s, yaw, p_t, v, k)

    phi, shift = 1.1, torch.tensor([0.8, -0.6])  # rotate the world about z, then move it (env origins)
    rot = torch.tensor([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    moved = pilot_twist(p_s @ rot.T + shift, yaw + phi, p_t @ rot.T + shift, v, k)
    # Ducks a few cm apart or more (float32 rounding swings the bearing of near-coincident points), and not
    # dead behind, where wrap_to_pi picks a side.
    ok = (torch.linalg.vector_norm(p_t - p_s, dim=-1) > 0.05) & (bearing(p_s, yaw, p_t).abs() < math.pi - 1e-2)
    assert ok.sum() > 100
    assert torch.allclose(base[ok], moved[ok], atol=1e-4)


def test_mirror_scene_mirrors_turn():
    # Reflect across the x axis (y -> -y, yaw -> -yaw): same speed, opposite turn.
    g = torch.Generator().manual_seed(1)
    n = 256
    p_s, p_t = torch.rand(n, 2, generator=g) - 0.5, torch.rand(n, 2, generator=g) - 0.5
    yaw = (torch.rand(n, generator=g) * 2 - 1) * 3.0
    v, k = torch.full((n,), 0.4), torch.full((n,), 2.0)
    flip = torch.tensor([1.0, -1.0])
    a = pilot_twist(p_s, yaw, p_t, v, k)
    b = pilot_twist(p_s * flip, -yaw, p_t * flip, v, k)
    # Skip near-exact bearings of pi, where wrap_to_pi picks a side.
    ok = bearing(p_s, yaw, p_t).abs() < math.pi - 1e-3
    assert torch.allclose(a[ok, 0], b[ok, 0], atol=1e-4)
    assert torch.allclose(a[ok, 2], -b[ok, 2], atol=1e-4)


def test_spawned_pair_walks_into_each_other():
    # Learner at -x facing +x, opponent at +x facing -x: both get [v, 0, 0].
    p = torch.tensor([[-0.15, 0.0], [0.15, 0.0]])
    yaw = torch.tensor([0.0, math.pi])
    v = torch.tensor([0.3, 0.5])
    tw = pilot_twist(p, yaw, p.flip(0), v, torch.full((2,), 2.0))
    assert torch.allclose(tw[:, 0], v, atol=ATOL)
    assert torch.allclose(tw[:, 1:], torch.zeros(2, 2), atol=ATOL)


def test_bounds_over_random_states():
    g = torch.Generator().manual_seed(2)
    n = 10_000
    p_s, p_t = torch.rand(n, 2, generator=g) - 0.5, torch.rand(n, 2, generator=g) - 0.5
    yaw = (torch.rand(n, generator=g) * 2 - 1) * 10.0  # unwrapped yaws too
    lo, hi = PILOT_SPEED_RANGE
    v = torch.rand(n, generator=g) * (hi - lo) + lo
    k = torch.rand(n, generator=g) * (PILOT_GAIN_RANGE[1] - PILOT_GAIN_RANGE[0]) + PILOT_GAIN_RANGE[0]
    tw = pilot_twist(p_s, yaw, p_t, v, k)
    assert tw.shape == (n, 3) and torch.isfinite(tw).all()
    assert torch.all(tw[:, 1] == 0.0)
    assert torch.all(tw[:, 2].abs() <= PILOT_MAX_YAW_RATE + 1e-6)
    assert torch.all(tw[:, 0] >= PILOT_MIN_COS * v - 1e-6) and torch.all(tw[:, 0] <= v + 1e-6)


def test_scalar_speed_and_gain_broadcast():
    p_s, p_t = torch.zeros(4, 2), torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.1]])
    yaw = torch.zeros(4)
    a = pilot_twist(p_s, yaw, p_t, 0.4, 2.0)
    b = pilot_twist(p_s, yaw, p_t, torch.full((4,), 0.4), torch.full((4,), 2.0))
    assert torch.allclose(a, b)


def test_custom_clamps():
    vx, _, wz = pilot_twist(xy(0, 0), one(0.0), xy(-1.0, 0.0), one(0.5), one(2.0), max_yaw_rate=0.5, min_cos=0.0)[0]
    assert vx.item() == pytest.approx(0.0, abs=ATOL)
    assert abs(wz.item()) == pytest.approx(0.5, abs=ATOL)


# --- SumoPilotCommand on a stand-in env ----------------------------------------------------------


def _fake_env(n: int):
    """The few env attributes the command term reads; `sumo_state(env)` builds env._sumo on it."""

    def duck(pos_xy, yaw):
        pos = torch.zeros(n, 3)
        pos[:, 0:2] = pos_xy
        pos[:, 2] = 0.12
        return SimpleNamespace(
            data=SimpleNamespace(
                root_link_pos_w=pos,
                root_link_quat_w=quat_yaw(yaw),
                root_link_lin_vel_b=torch.zeros(n, 3),
                root_link_ang_vel_b=torch.zeros(n, 3),
            )
        )

    # Learner at -x facing +x with a few heading errors; opponent at +x facing -x.
    yaw_l = torch.linspace(-0.4, 0.4, n)
    learner = duck(torch.tensor([-0.15, 0.02]), yaw_l)
    opponent = duck(torch.tensor([0.15, -0.03]), torch.full((n,), math.pi) + 0.2)
    return SimpleNamespace(
        num_envs=n,
        device="cpu",
        scene={"robot": learner, "opponent": opponent},
        step_dt=0.02,
        max_episode_length=1025,
    )


def _build(env, **kw):
    cfg = SumoPilotCommandCfg(**kw)
    term = cfg.build(env)
    term.reset(torch.arange(env.num_envs))
    return term


def test_bare_cfg_has_the_contract_values():
    cfg = SumoPilotCommandCfg(entity_name="robot", target_name="opponent")
    assert cfg.ranges.lin_vel_x == PILOT_SPEED_RANGE
    assert cfg.ranges.lin_vel_y == (0.0, 0.0) and cfg.ranges.ang_vel_z == (0.0, 0.0)
    assert cfg.heading_command is False and cfg.rel_heading_envs == 0.0
    assert cfg.rel_standing_envs == 0.0 and cfg.rel_forward_envs == 0.0 and cfg.rel_world_envs == 0.0
    assert cfg.init_velocity_prob == 0.0
    assert cfg.stand_gated is False


def test_command_draws_per_bout_and_gates_the_settle():
    n = 8
    env = _fake_env(n)
    term = _build(env, entity_name="robot", target_name="opponent")
    assert torch.all((term.speed >= PILOT_SPEED_RANGE[0]) & (term.speed <= PILOT_SPEED_RANGE[1]))
    assert torch.all((term.gain >= PILOT_GAIN_RANGE[0]) & (term.gain <= PILOT_GAIN_RANGE[1]))

    st = env._sumo
    st.bout_step[:] = 0
    term.compute(dt=0.0)
    assert torch.all(term.command == 0.0), "the settle commands zero"

    st.bout_step[:] = SETTLE_STEPS - 1
    term.compute(dt=0.02)
    assert torch.all(term.command == 0.0), "the last settle step is still zero"

    st.bout_step[:] = SETTLE_STEPS
    term.compute(dt=0.02)
    me, other = env.scene["robot"].data, env.scene["opponent"].data
    want = pilot_twist(
        me.root_link_pos_w[:, :2], yaw_of(me.root_link_quat_w), other.root_link_pos_w[:, :2], term.speed, term.gain
    )
    assert torch.allclose(term.command, want, atol=ATOL)
    assert torch.all(term.command[:, 0] > 0.0)

    # Per env: only the envs still inside their settle are held.
    st.bout_step[: n // 2] = 3
    term.compute(dt=0.02)
    assert torch.all(term.command[: n // 2] == 0.0)
    assert torch.allclose(term.command[n // 2 :], want[n // 2 :], atol=ATOL)
    assert all(torch.isfinite(m).all() for m in term.metrics.values())


def test_stand_gates_only_the_opponent_pilot():
    n = 6
    env = _fake_env(n)
    learner = _build(env, entity_name="robot", target_name="opponent")
    opp = _build(env, entity_name="opponent", target_name="robot", stand_gated=True)
    st = env._sumo
    st.bout_step[:] = SETTLE_STEPS + 10
    st.stand[:] = False
    st.stand[0] = True
    learner.compute(dt=0.02)
    opp.compute(dt=0.02)
    assert torch.all(opp.command[0] == 0.0)
    assert torch.all(opp.command[1:, 0] > 0.0)
    assert torch.all(learner.command[:, 0] > 0.0), "stand never gates the learner's twist"


def test_resample_redraws_only_the_reset_envs():
    n = 6
    env = _fake_env(n)
    term = _build(env, entity_name="robot", target_name="opponent")
    speed, gain = term.speed.clone(), term.gain.clone()
    ids = torch.tensor([1, 4])
    term.reset(ids)
    keep = torch.tensor([0, 2, 3, 5])
    assert torch.equal(term.speed[keep], speed[keep]) and torch.equal(term.gain[keep], gain[keep])
    assert torch.all(term.command[ids] == 0.0)
