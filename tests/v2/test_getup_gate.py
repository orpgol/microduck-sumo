"""duck_sumo/v2/getup_gate.py: the G1 harness. Families and layout, spawn geometry, GetupSpawnEvent, GateMetrics,
the verdict and the probe's numbers, and the step loop end to end on tests/v2/fakes.py (laptop); the env cfg for
variants A/B/C, the MuJoCo scene compile, GetupProneEvent and the probe policy (server, mjlab).

The env is never stepped here: stepping a mujoco_warp env on the CPU first compiles every Warp kernel for the CPU
(minutes; `scripts/smoke_getup.py g0 --step-env` does it on request). From the repo root:
    python3 -I -m pytest -q tests/v2/test_getup_gate.py
"""

import math
import sys
import types
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from duck_sumo.v2 import constants as C  # noqa: E402
from fakes import FakeEnv, yaw_of  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"


def load_head(rel: str, name: str) -> types.ModuleType:
    path = ROOT / rel
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{rel} must hold exactly one mjlab marker line"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


G = load_head("duck_sumo/v2/getup_gate.py", "duck_sumo_v2_getup_gate_head")


# --- families and layout ----------------------------------------------------------------------------------------


def test_g1_families_cover_the_plan():
    base = G.g1_families(())
    names = [f.name for f in base]
    assert len(names) == len(set(names)) == 34   # 26 of the first G1 run + 6 re-check walk + 2 kickwalk families
    kinds = [G.KINDS[f.kind] for f in base]
    assert kinds.count("prone") == 6 and kinds.count("push") == 6 and kinds.count("walk") == 19
    assert kinds.count("pileup") == 1 and kinds.count("kickwalk") == 2
    assert {f.name for f in base if f.kind == G.KIND_PRONE} == {
        f"prone_{p}_{j}" for p in ("face_down", "face_up", "side") for j in ("home", "rand")}
    assert {"walk_vx0.2", "walk_vx0.3", "walk_vx0.4", "walk_vy+0.2", "walk_vy-0.2", "walk_wz+0.6", "walk_wz-0.6",
            "walk_wz+1", "walk_wz-1", "walk_vx0.2_wz+0.6", "walk_vx0.2_wz-0.6", "walk_vx0.3_head+0.8",
            "walk_vx0.3_head-0.8", "walk_vx-0.2", "walk_vx-0.3", "walk_vy+0.3", "walk_vy-0.3", "walk_vx0.3_wz+1",
            "walk_vx0.3_wz-1"} == {f.name for f in base if f.kind == G.KIND_WALK}
    pushes = {(f.twist[0], f.kick_mps) for f in base if f.kind == G.KIND_PUSH}
    assert pushes == {(v, k) for v in (0.0, 0.15) for k in (0.8, 1.0, 1.2)}
    assert all(f.sigma == 0 for f in base)
    full = G.g1_families((0.3, 0.5))
    assert len(full) == 34 + 2 * 10 == 54
    assert len(full) * G.GATE_PER_FAMILY == 1296 and G.GATE_PER_FAMILY == 24
    assert not any(f.kind == G.KIND_KICKWALK for f in full if f.sigma > 0)   # sigma 0 only
    noisy = [f for f in full if f.sigma > 0]
    assert all(f.kind == G.KIND_PUSH or f.prone in (G.PRONE_FACE_UP, G.PRONE_SIDE) for f in noisy)
    assert {f.sigma for f in noisy} == {0.3, 0.5}
    assert len(full) * G.GATE_PER_FAMILY <= 2048   # one env per variant fits the training env count


def test_recheck_walk_families_are_the_commands_the_run_sends():
    """The G1 re-check families: the retreater's and backpedal's vx, the dodge / matador vy, a charger turning at
    0.3 m/s. All inside TWIST_LIMITS (the first run's 0.30 cap was reverted, so vx 0.4 is inside too)."""
    specs = {f.name: f for f in G.walk_families()}
    assert G.RECHECK_WALK_FAMILIES == ("walk_vx-0.2", "walk_vx-0.3", "walk_vy+0.3", "walk_vy-0.3",
                                       "walk_vx0.3_wz+1", "walk_vx0.3_wz-1")
    twists = {tuple(specs[n].twist) for n in G.RECHECK_WALK_FAMILIES}
    lx, ly, lz = C.TWIST_LIMITS
    assert (C.RETREAT_VX, 0.0, 0.0) in twists and (C.BACKPEDAL_VX, 0.0, 0.0) in twists
    assert {(0.0, C.DODGE_VY, 0.0), (0.0, -C.DODGE_VY, 0.0), (0.0, C.MATADOR_VY, 0.0)} <= twists
    assert {(0.3, 0.0, lz), (0.3, 0.0, -lz)} <= twists
    for name in G.RECHECK_WALK_FAMILIES:
        assert G.family_spec(name) == specs[name] and G.within_caps(specs[name].twist)
    assert G.within_caps(specs["walk_vx0.4"].twist) and G.within_caps(specs["walk_vx0.3_head+0.8"].twist)
    assert not G.within_caps(specs["walk_vx0.4"].twist, (0.3, 0.3, 1.0))
    assert G.within_caps((0.4, 0.0, 0.0), (0.4, 0.3, 1.0))   # computed from the limits passed, not hard-coded
    outside = [n for n, f in specs.items() if not G.within_caps(f.twist)]
    assert outside == []


def test_family_lookup_and_selection():
    assert G.family_spec("pileup").kind == G.KIND_PILEUP
    assert G.family_spec("push_walk_k1.2@s0.35").sigma == 0.35
    with pytest.raises(KeyError):
        G.family_spec("nope")
    sel = G.select_families(G.g1_families(), ["prone_", "pileup"])
    assert {f.kind for f in sel} == {G.KIND_PRONE, G.KIND_PILEUP}
    assert G.select_families(G.g1_families(), None) == G.g1_families()
    with pytest.raises(ValueError):
        G.select_families(G.g1_families(), ["xyz"])
    probe = G.probe_families()
    assert {f.kind for f in probe} == {G.KIND_WALK, G.KIND_PRONE} and all(f.sigma == 0 for f in probe)


def test_layout_assignment_and_commands():
    fams = (G.family_spec("walk_vx0.4"), G.family_spec("push_walk_k1"), G.family_spec("prone_side_rand"),
            G.family_spec("push_stand_k0.8@s0.5"))
    lay = G.FamilyLayout(fams, 10)
    assert lay.family.tolist() == [e % 4 for e in range(10)] and lay.counts == [3, 3, 2, 2]
    assert lay.kick_ids.tolist() == [1, 3, 5, 7, 9]
    pre, hy = lay.commands(0)
    post, _ = lay.commands(G.KICK_STEP)
    assert torch.allclose(pre[0], torch.tensor([0.4, 0.0, 0.0])) and torch.allclose(post[0], pre[0])
    assert torch.allclose(pre[1], torch.tensor([0.15, 0.0, 0.0])) and bool((post[1] == 0).all())
    assert lay.commands(G.KICK_STEP - 1)[0] is lay.twist_pre
    assert lay.starts_fallen.tolist() == [False, False, True, False] * 2 + [False, False]
    assert lay.sigma[3].item() == pytest.approx(0.5) and lay.random_joints[2].item()


def test_apply_family_inputs_touches_twist_and_head_yaw_only():
    obs = torch.randn(5, 61)
    keep = obs.clone()
    twist = torch.randn(5, 3)
    head = torch.randn(5)
    out = G.apply_family_inputs(obs, twist, head)
    assert torch.equal(obs, keep)
    assert torch.equal(out[:, 48:51], twist) and torch.equal(out[:, 53], head)
    mask = torch.ones(61, dtype=torch.bool)
    mask[48:51] = False
    mask[53] = False
    assert torch.equal(out[:, mask], obs[:, mask])
    wide = torch.randn(5, 71)
    assert G.apply_family_inputs(wide, twist, head).shape == (5, 61)


def test_no_track_percept():
    v = G.NO_TRACK_PERCEPT
    assert len(v) == C.PERCEPT_V2_DIM == 10
    assert v[0] == 0 and all(x == 0 for x in v[1:5]) and v[8] == 0 and v[9] == 0
    assert v[6] ** 2 + v[7] ** 2 == pytest.approx(1.0)


# --- geometry -------------------------------------------------------------------------------------------------------


def test_quaternion_helpers():
    yaw = torch.linspace(-3.0, 3.0, 13)
    assert torch.allclose(yaw_of(G.quat_from_yaw(yaw)), yaw, atol=1e-6)
    q = G.face_down_quat(yaw)
    assert torch.allclose(q.norm(dim=-1), torch.ones(13), atol=1e-6)
    assert torch.allclose(G.lying_heading(q), yaw, atol=1e-5)
    # lying face down: the trunk's gravity is horizontal in its own frame (raw fallen)
    from fakes import quat_apply_inverse
    g = quat_apply_inverse(q, torch.tensor([0.0, 0.0, -1.0]).expand(13, 3))
    assert bool((g[:, 2].abs() < 1e-5).all()) and bool((g[:, 2] > C.FALLEN_GRAVITY_Z).all())


def test_spawn_poses():
    k = 32
    origins = torch.randn(k, 3) * 4.0
    yaw, theta = torch.rand(k) * 6 - 3, torch.rand(k) * 6 - 3
    z = torch.full((k,), 0.125)
    robot, opp = G.spawn_poses(origins, yaw, theta, z, z)
    assert torch.allclose(robot[:, :2], origins[:, :2]) and torch.allclose(robot[:, 2], origins[:, 2] + 0.125)
    d = opp[:, :2] - robot[:, :2]
    assert torch.allclose(d.norm(dim=-1), torch.full((k,), G.OPP_FAR_M), atol=1e-5)
    # facing away: its heading is the direction from the robot to it
    heading = yaw_of(opp[:, 3:7])
    assert torch.allclose(torch.cos(heading - torch.atan2(d[:, 1], d[:, 0])), torch.ones(k), atol=1e-5)
    assert torch.allclose(yaw_of(robot[:, 3:7]), yaw, atol=1e-5)


def test_pileup_pose_crosses_the_robot():
    k = 8
    pos = torch.randn(k, 3)
    pos[:, 2] = 0.07
    yaw = torch.rand(k) * 6 - 3
    q = G.face_down_quat(yaw)
    pose = G.pileup_pose(pos, q)
    assert torch.allclose(pose[:, :2], pos[:, :2]) and torch.allclose(pose[:, 2], pos[:, 2] + G.PILEUP_DROP_Z_M)
    turn = G.lying_heading(pose[:, 3:7]) - yaw
    assert torch.allclose(torch.cos(turn), torch.zeros(k), atol=1e-5)   # 90 deg apart


# --- GetupSpawnEvent on the fake env --------------------------------------------------------------------------------


def spawn_event(env, families):
    names = tuple(f.name for f in families)
    return G.GetupSpawnEvent(SimpleNamespace(params={"families": names}), env), names


def test_spawn_event_writes_both_ducks():
    fams = G.g1_families(())[:4]
    env = FakeEnv(8)                                   # origins on a 2 m grid, not 0
    ev, names = spawn_event(env, fams)
    env.set_velocity("robot", lin_w=(1.0, 2.0, 0.0), ang_b=(0.0, 0.0, 3.0))
    ev(env, torch.arange(8), families=names)
    r, o = env.scene["robot"].data, env.scene["opponent"].data
    origins = env.scene.env_origins
    assert torch.allclose(r.root_link_pos_w[:, :2], origins[:, :2], atol=1e-6)
    z = r.root_link_pos_w[:, 2] - origins[:, 2]
    assert bool(((z >= C.SPAWN_Z_RANGE_M[0] - 1e-6) & (z <= C.SPAWN_Z_RANGE_M[1] + 1e-6)).all())
    d = o.root_link_pos_w[:, :2] - r.root_link_pos_w[:, :2]
    assert torch.allclose(d.norm(dim=-1), torch.full((8,), G.OPP_FAR_M), atol=1e-5)
    assert torch.allclose(torch.cos(yaw_of(o.root_link_quat_w) - torch.atan2(d[:, 1], d[:, 0])), torch.ones(8),
                          atol=1e-5)
    assert bool((r.root_link_lin_vel_w == 0).all()) and bool((r.root_link_ang_vel_b == 0).all())
    assert torch.allclose(r.projected_gravity_b, torch.tensor([0.0, 0.0, -1.0]).expand(8, 3), atol=1e-6)


def test_spawn_event_subset_and_slice():
    fams = G.g1_families(())[:3]
    env = FakeEnv(6)
    ev, names = spawn_event(env, fams)
    before = env.scene["robot"].data.root_link_pos_w.clone()
    ev(env, torch.tensor([1, 4]), families=names)
    after = env.scene["robot"].data.root_link_pos_w
    untouched = [0, 2, 3, 5]
    assert torch.equal(after[untouched], before[untouched])
    assert torch.allclose(after[[1, 4], :2], env.scene.env_origins[[1, 4], :2])
    ev(env, slice(None), families=names)   # mjlab passes slice(None) when env_ids is None
    assert torch.allclose(env.scene["robot"].data.root_link_pos_w[:, :2], env.scene.env_origins[:, :2])


# --- GateMetrics ----------------------------------------------------------------------------------------------------


def feed(m, step, gz, z, n, twist=None, lin=None, head_q=None, finite=None):
    zeros3 = torch.zeros(n, 3)
    m.update(step, torch.as_tensor(gz, dtype=torch.float32).expand(n).clone(),
             torch.as_tensor(z, dtype=torch.float32).expand(n).clone(),
             zeros3 if lin is None else lin, zeros3, torch.zeros(n) if head_q is None else head_q,
             zeros3 if twist is None else twist, torch.zeros(n),
             torch.ones(n, dtype=torch.bool) if finite is None else finite,
             torch.full((n,), -1.0), torch.full((n,), 0.12))


UP, DOWN = (-1.0, 0.12), (0.0, 0.05)


def test_metrics_paused_steps_are_not_steady_walking():
    lay = G.FamilyLayout((G.family_spec("walk_vx0.3"),), 2)
    m = G.GateMetrics(lay)
    twist = torch.tensor([[0.3, 0.0, 0.0]] * 2)
    lin = torch.tensor([[0.1, 0.0, 0.0]] * 2)
    for t in range(1, 201):
        paused = torch.tensor([150 <= t < 160, False])   # env 0 upright but paused for 10 steps
        m.update(t, torch.full((2,), -1.0), torch.full((2,), 0.12), lin, torch.zeros(2, 3), torch.zeros(2),
                 torch.where(paused[:, None], torch.zeros_like(twist), twist), torch.zeros(2),
                 torch.ones(2, dtype=torch.bool), torch.full((2,), -1.0), torch.full((2,), 0.12), paused=paused)
    row = m.summary()[0]
    assert row["steady_steps"] == pytest.approx(90 + 100) and row["paused_steps"] == 10
    assert row["lin_err"] == pytest.approx(0.2, rel=1e-5), "no zero-command step counted against tracking"


def test_metrics_prone_rise_time():
    lay = G.FamilyLayout((G.family_spec("prone_face_up_home"),), 1)
    m = G.GateMetrics(lay)
    for t in range(1, 201):
        gz, z = DOWN if t <= 60 else UP   # lying until step 60, up from step 61
        feed(m, t, gz, z, 1)
    row = m.summary()[0]
    assert row["rose"] == 1 and row["rise_den"] == 1 and row["rise_rate"] == 1.0
    assert row["t_rise_p50"] == pytest.approx(61 * C.CTRL_DT)
    assert row["rise_8s"] == 1


def test_metrics_prone_never_rises():
    lay = G.FamilyLayout((G.family_spec("prone_side_home"),), 2)
    m = G.GateMetrics(lay)
    for t in range(1, 101):
        feed(m, t, *DOWN, 2)
    row = m.summary()[0]
    assert row["rose"] == 0 and row["rise_den"] == 2 and row["rise_rate"] == 0.0 and row["t_rise_p90"] is None


def test_metrics_push_counts_only_falls_after_the_kick():
    lay = G.FamilyLayout((G.family_spec("push_stand_k1"),), 3)
    m = G.GateMetrics(lay)
    # env 0: falls at step 70 (after the kick), up from step 150; env 1: never falls; env 2: falls before the kick.
    # 400 steps: a fall at 70 leaves the 5 s rise window + the 0.5 s hold (275 steps), so it is scored, not censored
    for t in range(1, 401):
        gz = torch.full((3,), -1.0)
        z = torch.full((3,), 0.12)
        if 70 <= t < 150:
            gz[0], z[0] = 0.0, 0.05
        if 20 <= t < 40:
            gz[2], z[2] = 0.0, 0.05
        m.update(t, gz, z, torch.zeros(3, 3), torch.zeros(3, 3), torch.zeros(3), torch.zeros(3, 3), torch.zeros(3),
                 torch.ones(3, dtype=torch.bool), torch.full((3,), -1.0), torch.full((3,), 0.12))
    row = m.summary()[0]
    assert row["fell"] == 1 and row["pre_kick_fell"] == 1 and row["rise_den"] == 1 and row["rose"] == 1
    assert row["t_rise_p50"] == pytest.approx((150 - 70) * C.CTRL_DT)


def test_metrics_walk_speeds_and_falls():
    lay = G.FamilyLayout((G.family_spec("walk_vx0.4"),), 2)
    m = G.GateMetrics(lay)
    twist = torch.tensor([[0.4, 0.0, 0.0]] * 2)
    for t in range(1, 201):
        lin = torch.tensor([[0.2, 0.0, 0.0], [0.3, 0.0, 0.0]]) if t > G.WARMUP_STEPS else torch.tensor(
            [[9.0, 0.0, 0.0]] * 2)
        gz = torch.tensor([-1.0, 0.0 if 150 <= t < 170 else -1.0])   # env 1 falls for 20 steps
        z = torch.tensor([0.12, 0.05 if 150 <= t < 170 else 0.12])
        m.update(t, gz, z, lin, torch.zeros(2, 3), torch.zeros(2), twist, torch.zeros(2),
                 torch.ones(2, dtype=torch.bool), torch.full((2,), -1.0), torch.full((2,), 0.12))
    row = m.summary()[0]
    assert row["fell"] == 1 and row["n"] == 2
    # steady = after warm-up and raw up only: env 0 100 steps at 0.2, env 1 80 steps at 0.3 (not while down)
    assert row["steady_steps"] == pytest.approx(100 + 80)
    assert row["vx"] == pytest.approx((100 * 0.2 + 80 * 0.3) / 180, rel=1e-5)
    assert row["lin_err"] == pytest.approx((100 * 0.2 + 80 * 0.1) / 180, rel=1e-5)


def test_metrics_nan_flag():
    lay = G.FamilyLayout((G.family_spec("walk_vx0.2"),), 2)
    m = G.GateMetrics(lay)
    feed(m, 1, -1.0, 0.12, 2, finite=torch.tensor([True, False]))
    assert m.summary()[0]["nan"] == 1


def _walk_step(m, t, gz, z, xy, n):
    zeros3 = torch.zeros(n, 3)
    m.update(t, gz, z, zeros3, zeros3, torch.zeros(n), zeros3, torch.zeros(n), torch.ones(n, dtype=torch.bool),
             torch.full((n,), -1.0), torch.full((n,), 0.12), xy=xy)


def test_metrics_off_floor_envs_are_left_out_of_every_pool():
    """G1 review: on v1's 1.5 m floor the first run's walkers walked off the edge and fell into the void, and each
    counted as a walking fall that never rose. An env whose trunk reaches the floor's edge (minus the margin) or
    drops below its top is latched off_floor and leaves its family's counts (reported). Env 0 walks off the edge
    and falls through, env 1 falls on the floor and gets up, env 2 walks on."""
    lay = G.FamilyLayout((G.family_spec("walk_vx0.4"),), 3)
    m = G.GateMetrics(lay)   # the gate's floor: +-G1_FLOOR_HALF_EXTENT_M
    edge = C.G1_FLOOR_HALF_EXTENT_M - G.OFF_FLOOR_MARGIN_M
    for t in range(1, 401):
        gz, z = torch.full((3,), -1.0), torch.full((3,), 0.12)
        xy = torch.zeros(3, 2)
        xy[0, 0] = edge * min(1.0, t / 200) + (0.05 if t >= 200 else 0.0)   # reaches the edge at step 200
        if t >= 210:
            gz[0], z[0] = 0.3, 0.12 - 0.05 * (t - 210)                       # tips over the edge, falls through
        if 100 <= t < 150:
            gz[1], z[1] = 0.0, 0.05                                          # an on-floor fall, up from 150
        _walk_step(m, t, gz, z, xy, 3)
    r = m.summary()[0]
    assert r["n"] == 3 and r["off_floor"] == 1 and r["n_valid"] == 2
    assert r["fell"] == 1 and r["rose"] == 1 and r["rise_den"] == 1 and r["rise_rate"] == 1.0
    assert bool(m.off_floor[0]) and not bool(m.off_floor[1:].any())
    # the height alone also flags it (no xy: below the floor's top)
    m2 = G.GateMetrics(lay)
    feed(m2, 1, -1.0, -0.5, 3)
    assert m2.summary()[0]["off_floor"] == 3
    # the probe's walking fall rate and the verdict's walking-fall rules count on-floor envs only
    assert G.probe_summary([r])["walk_fall_rate"] == pytest.approx(1 / 2)


def test_metrics_late_falls_are_censored():
    """A fall too late for a rise within RISE_WINDOW_S plus the up-hold to be seen before the run ends is censored:
    out of rose and rise_den (the old harness counted it as a fall that never rose, capping the walking rise rate
    near the 90 % threshold with falls spread over the run)."""
    lay = G.FamilyLayout((G.family_spec("walk_vx0.3"),), 3)
    m = G.GateMetrics(lay)
    steps = G.gate_steps()
    assert steps == 624
    for t in range(1, steps + 1):
        gz, z = torch.full((3,), -1.0), torch.full((3,), 0.12)
        if 300 <= t < 400:
            gz[0], z[0] = 0.0, 0.05   # falls at 300 (scored: 624 - 300 >= 250 + 24), up from 400
        if t >= 600:
            gz[1], z[1] = 0.0, 0.05   # falls at 600, never up: its rise could not have been seen
        if 400 <= t < 450:
            gz[2], z[2] = 0.0, 0.05   # falls at 400 (> the last observable fall step), up from 450
        _walk_step(m, t, gz, z, torch.zeros(3, 2), 3)
    assert m.last_observable_fall_step() == steps - 250 - G.UP_HOLD_STEPS + 1 == 350
    r = m.summary()[0]
    assert r["fell"] == 3 and r["censored"] == 2 and r["censored_rose"] == 1
    assert r["rise_den"] == 1 and r["rose"] == 1 and r["rise_rate"] == 1.0
    assert r["fall_steps"] == [300, 600, 400]
    # prone and pile-up start fallen at step 0 and are never censored, even in a short run
    lp = G.FamilyLayout((G.family_spec("prone_face_up_home"),), 1)
    mp = G.GateMetrics(lp)
    for t in range(1, 41):
        feed(mp, t, *DOWN, 1)
    rp = mp.summary()[0]
    assert rp["rise_den"] == 1 and rp["censored"] == 0


def test_floor_frame_and_family_reach():
    """The gate's floor outlasts every family: v1's +-1.5 m floor plus a frame out to +-G1_FLOOR_HALF_EXTENT_M.
    On v1's floor alone the first run's vx 0.4 walker (reach 5 m at its command) could leave it."""
    inner, outer, ht = 1.5, C.G1_FLOOR_HALF_EXTENT_M, 0.025
    boxes = G.floor_frame_boxes(inner, outer, ht)
    assert [b[0] for b in boxes] == ["gate_floor_north", "gate_floor_south", "gate_floor_east", "gate_floor_west"]
    rects = [(c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1]) for _, c, h in boxes]
    area = sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in rects)
    assert area == pytest.approx((2 * outer) ** 2 - (2 * inner) ** 2)   # frame area, so with no overlap ...
    for i, (x0, x1, y0, y1) in enumerate(rects):                        # ... and nothing over the inner floor
        assert x1 <= -inner + 1e-9 or x0 >= inner - 1e-9 or y1 <= -inner + 1e-9 or y0 >= inner - 1e-9
        assert max(abs(x0), abs(x1), abs(y0), abs(y1)) == pytest.approx(outer)
        for j in range(i):
            a, b = rects[i], rects[j]
            ox = min(a[1], b[1]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[2], b[2])
            assert ox <= 1e-9 or oy <= 1e-9
    assert all(c[2] == -ht and h[2] == ht for _, c, h in boxes)   # top face at z = 0, v1's thickness
    with pytest.raises(ValueError):
        G.floor_frame_boxes(2.0, 1.5, ht)
    edge = C.G1_FLOOR_HALF_EXTENT_M - G.OFF_FLOOR_MARGIN_M
    reach = {f.name: G.family_reach_m(f) for f in G.g1_families((0.3, 0.35, 0.5))}
    assert max(reach.values()) <= edge, max(reach.items(), key=lambda kv: kv[1])
    assert reach["walk_vx0.4"] == pytest.approx(0.4 * G.GATE_EPISODE_S) and reach["walk_vx0.4"] > inner
    assert reach["kickwalk_vx0.3_k1.2"] == pytest.approx(0.3 * G.GATE_EPISODE_S + G.PUSH_TRAVEL_M)


def test_kickwalk_families_keep_the_twist_and_the_control_is_never_paused():
    kw = G.kickwalk_families()
    assert G.KICKWALK_FAMILIES == ("kickwalk_vx0.3_k1.2", "kickwalk_vx0.3_k1.2_nopause")
    assert [f.pause for f in kw] == [True, False] and all(f.kind == G.KIND_KICKWALK for f in kw)
    assert all(f.twist == (G.KICKWALK_VX, 0.0, 0.0) == (0.30, 0.0, 0.0) and f.kick_mps == 1.2 and f.sigma == 0 for f in kw)
    assert all(G.within_caps(f.twist) for f in kw)
    fams = (G.family_spec("push_walk_k1.2"),) + kw
    lay = G.FamilyLayout(fams, 3)
    # push: zero after the kick; kickwalk: kept after the kick (both families)
    assert lay.twist_post[0].abs().sum() == 0 and torch.allclose(lay.twist_post[1:], lay.twist_pre[1:])
    assert lay.pausable.tolist() == [True, True, False]
    assert lay.kick_ids.tolist() == [0, 1, 2]
    # a sigma variant keeps the pause flag (dataclasses.replace)
    assert G._with_sigma(kw[1], 0.3).pause is False and G._with_sigma(kw[1], 0.3).name.endswith("_nopause@s0.3")
    # kicked families: only falls after the kick count
    m = G.GateMetrics(lay)
    for t in range(1, 401):
        down = 20 <= t < 40 or 70 <= t < 100
        feed(m, t, *(DOWN if down else UP), 3)
    rows = {r["family"]: r for r in m.summary()}
    for name in ("push_walk_k1.2",) + G.KICKWALK_FAMILIES:
        assert rows[name]["pre_kick_fell"] == 1 and rows[name]["fell"] == 1 and rows[name]["rose"] == 1
    assert rows["kickwalk_vx0.3_k1.2_nopause"]["pause"] is False and rows["kickwalk_vx0.3_k1.2"]["pause"] is True


# --- verdict and probe ----------------------------------------------------------------------------------------------


def row(name, kind, sigma=0.0, n=24, fell=0, rose=24, den=24, t=None, **kw):
    spec = G._FAMILY_TABLE.get(name)
    r = {"family": name, "kind": kind, "sigma": sigma, "pause": spec.pause if spec else True, "n": n, "fell": fell,
         "pre_kick_fell": 0, "rose": rose,
         "twist": list(spec.twist) if spec else [0.0, 0.0, 0.0], "paused_steps": 0,
         "rise_den": den, "rise_rate": rose / den if den else None, "rise_8s": rose,
         "t_rise": t if t is not None else [1.0] * rose, "t_rise_p50": 1.0, "t_rise_p90": 1.5, "vx": None, "vy": None,
         "wz": None, "lin_err": None, "ang_err": None, "head_err": None, "steady_steps": 0.0, "nan": 0,
         "opp_fell": 0}
    r.update(kw)
    return r


def passing_rows():
    rows = []
    for f in G.g1_families((0.3, 0.5)):
        k = G.KINDS[f.kind]
        if k == "walk":
            rows.append(row(f.name, k, f.sigma, fell=0, rose=0, den=0, vx=0.2 if f.twist[0] else 0.0,
                            wz=f.twist[2], lin_err=0.1, head_err=0.1, steady_steps=1000.0))
        elif k in ("push", "kickwalk"):
            rows.append(row(f.name, k, f.sigma, fell=20, rose=20, den=20))
        else:
            rows.append(row(f.name, k, f.sigma))
    return rows


def test_verdict_passes_and_decides():
    v = G.gate_verdict(passing_rows(), {"peak_world": 50, "peak_nefc": 400}, 200, 1500)
    bad = [c for c in v["checks"] if c["blocking"] and not c["ok"]]
    assert v["passed"], bad
    assert v["max_action_std"] == 0.5 and v["pileup_ok"] is True


def test_verdict_fails_on_home_prone_and_lowers_the_std():
    rows = passing_rows()
    for r in rows:
        if r["family"] == "prone_side_home":
            r.update(rose=10, rise_rate=10 / 24, t_rise=[1.0] * 10)
        if r["sigma"] == 0.5:
            r.update(rose=int(r["rise_den"] * 0.5), t_rise=[1.0] * int(r["rise_den"] * 0.5))
    v = G.gate_verdict(rows)
    failed = {c["name"] for c in v["checks"] if c["blocking"] and not c["ok"]}
    assert "rise: HOME prone >= 95%" in failed and not v["passed"]
    assert v["max_action_std"] == 0.35
    # contact checks unmeasured: reported, not blocking
    assert all(not c["blocking"] for c in v["checks"] if c["name"].startswith(("peak contacts", "nefc")))


def by_name(v):
    return {c["name"]: c for c in v["checks"]}


CAP_RULE = "walking falls <= 2% within the run's command caps (|vx| <= 0.3, |vy| <= 0.3, |wz| <= 1)"
CAP_03 = (0.3, 0.3, 1.0)   # the first G1 run's cap, which these verdict tests keep exercising
ORIG_RULE = "walking falls <= 2% (original rule over every walk family, incl. vx 0.4, which the run no longer sends)"
RISE_RULE, RISE_P90 = "rise: walking falls (command paused) >= 90%", "walking falls t_rise p90 <= 5 s"


def set_walk_falls(rows, falls):
    """falls: {family: (fell, rose)}."""
    for r in rows:
        if r["family"] in falls:
            fell, rose = falls[r["family"]]
            r.update(fell=fell, rose=rose, rise_den=fell, rise_rate=rose / fell if fell else None,
                     t_rise=[1.0] * rose)


def test_verdict_walking_fall_rules_are_info_the_rise_rules_gate():
    """The first G1 run's shape: vx 0.4 falls 10/24, the capped families 4/288 = 1.4 %: both walking-fall rules
    are INFO (the G1 calibration: "falls are not scored and the duck gets up once the command pauses, so this does
    not block"; the old code made the within-caps one gating), and every fall rose (command paused): the variant
    passes."""
    rows = passing_rows()
    set_walk_falls(rows, {"walk_vx0.4": (10, 10), "walk_vx0.3": (1, 1), "walk_vx0.3_head+0.8": (1, 1),
                          "walk_vx0.3_head-0.8": (2, 2)})
    v = G.gate_verdict(rows, limits=CAP_03)
    c = by_name(v)
    assert c[ORIG_RULE]["blocking"] is False and c[ORIG_RULE]["ok"] is False
    assert c[ORIG_RULE]["value"] == pytest.approx(14 / (19 * 24))
    assert c[CAP_RULE]["blocking"] is False and c[CAP_RULE]["ok"] is True
    assert c[CAP_RULE]["value"] == pytest.approx(4 / (18 * 24))
    assert c[RISE_RULE]["blocking"] and c[RISE_RULE]["ok"] and c[RISE_P90]["blocking"] and c[RISE_P90]["ok"]
    assert v["passed"] and v["cmd_pause"] is True
    # a capped family over 2 %: reported (not met), not blocking (the calibration: falls are not scored, the duck
    # gets up once the command pauses; the rise rules gate)
    set_walk_falls(rows, {"walk_vy+0.3": (6, 6)})
    v = G.gate_verdict(rows, limits=CAP_03)
    assert by_name(v)[CAP_RULE]["ok"] is False and by_name(v)[CAP_RULE]["blocking"] is False and v["passed"]
    # the caps come from the limits passed (TWIST_LIMITS by default): with a 0.4 cap vx 0.4 counts too
    wide = by_name(G.gate_verdict(rows, limits=(0.4, 0.3, 1.0)))
    name = next(k for k in wide if k.startswith("walking falls <= 2% within"))
    assert "|vx| <= 0.4" in name and "walk_vx0.4" not in wide[name]["detail"].split("outside the caps:")[1]


def test_verdict_rise_after_walking_falls():
    rows = passing_rows()
    set_walk_falls(rows, {"walk_vx0.4": (10, 5), "walk_vx0.3": (2, 2)})   # 7/12 rose
    v = G.gate_verdict(rows)
    assert by_name(v)[RISE_RULE]["blocking"] and not by_name(v)[RISE_RULE]["ok"] and not v["passed"]
    # slow rises: p90 over 5 s fails the second half of the rule
    set_walk_falls(rows, {"walk_vx0.4": (10, 10)})
    for r in rows:
        if r["family"] == "walk_vx0.4":
            r["t_rise"] = [6.0] * 10
    v = G.gate_verdict(rows)
    assert by_name(v)[RISE_RULE]["ok"] and not by_name(v)[RISE_P90]["ok"] and not v["passed"]
    # fewer than WALK_RISE_MIN_FALLS falls: INFO, whatever the rate
    rows = passing_rows()
    set_walk_falls(rows, {"walk_vx0.4": (G.WALK_RISE_MIN_FALLS - 1, 0)})
    v = G.gate_verdict(rows)
    assert by_name(v)[RISE_RULE]["blocking"] is False and "fewer than" in by_name(v)[RISE_RULE]["detail"]
    assert v["passed"]
    # no fall at all: INFO (no value)
    v = G.gate_verdict(passing_rows())
    assert by_name(v)[RISE_RULE]["blocking"] is False and by_name(v)[RISE_RULE]["value"] is None and v["passed"]
    # a --no-cmd-pause run (the first G1 run's behaviour): INFO, recorded in the verdict
    rows = passing_rows()
    set_walk_falls(rows, {"walk_vx0.4": (12, 0)})
    v = G.gate_verdict(rows, cmd_pause=False)
    assert by_name(v)[RISE_RULE]["blocking"] is False and "--no-cmd-pause" in by_name(v)[RISE_RULE]["detail"]
    assert v["cmd_pause"] is False


def test_verdict_walk_rules():
    rows = passing_rows()
    for r in rows:
        if r["family"] == "walk_wz-1":
            r["wz"] = -0.4
        if r["family"] == "walk_vx0.4":
            r["vx"] = 0.1
    v = G.gate_verdict(rows)
    failed = {c["name"] for c in v["checks"] if not c["ok"]}
    assert "in-place wz at -1.0 >= 0.6 rad/s" in failed and "vx at a 0.4 command >= 0.12 m/s" in failed
    assert "in-place wz at +1.0 >= 0.6 rad/s" not in failed


KW_RULE = "rise: kicked while walking at 0.30 m/s (command paused) >= 90%"
KW_P90 = "kicked while walking (command paused) t_rise p90 <= 5 s"
KW_CTRL = "rise: kicked while walking at 0.30 m/s, command kept while down (control, no pause) >= 90%"
FLOOR_RULE = "no env left the floor (harness: such envs are left out of every rate)"


def _set(rows, name, **kw):
    for r in rows:
        if r["family"] == name:
            r.update(kw)


def test_verdict_kicked_while_walking_rules():
    """The pause's premise tested directly: the paused kickwalk family gates (rise >= 90 %, p90 <= 5 s); the
    no-pause control is INFO whatever its rate."""
    rows = passing_rows()
    v = G.gate_verdict(rows)
    c = by_name(v)
    assert c[KW_RULE]["blocking"] and c[KW_RULE]["ok"] and c[KW_P90]["blocking"] and c[KW_P90]["ok"]
    assert c[KW_CTRL]["blocking"] is False and v["passed"]
    _set(rows, "kickwalk_vx0.3_k1.2_nopause", rose=0, rise_rate=0.0, t_rise=[])
    v = G.gate_verdict(rows)
    assert by_name(v)[KW_CTRL]["ok"] is False and by_name(v)[KW_CTRL]["value"] == 0.0 and v["passed"]
    _set(rows, "kickwalk_vx0.3_k1.2", rose=15, rise_rate=0.75, t_rise=[1.0] * 15)
    v = G.gate_verdict(rows)
    assert by_name(v)[KW_RULE]["ok"] is False and not v["passed"]
    assert by_name(v)[KW_RULE]["value"] == pytest.approx(15 / 20)
    # not paused (--no-cmd-pause): INFO; fewer than WALK_RISE_MIN_FALLS scored falls: INFO
    assert by_name(G.gate_verdict(rows, cmd_pause=False))[KW_RULE]["blocking"] is False
    _set(rows, "kickwalk_vx0.3_k1.2", fell=12, rose=4, rise_den=G.WALK_RISE_MIN_FALLS - 1, t_rise=[1.0] * 4)
    assert by_name(G.gate_verdict(rows))[KW_RULE]["blocking"] is False


def test_verdict_counts_on_floor_envs_and_scored_falls():
    """Off-floor envs are out of the walking-fall rates and reported (INFO); censored falls are out of the rise
    rates (rows' rise_den) and named in the detail."""
    rows = passing_rows()
    v = G.gate_verdict(rows, limits=CAP_03)
    assert by_name(v)[FLOOR_RULE]["ok"] and by_name(v)[FLOOR_RULE]["blocking"] is False
    # the first run's picture on v1's floor: 10 vx-0.4 walkers off the edge (and never "rose")
    _set(rows, "walk_vx0.4", n_valid=14, off_floor=10, fell=0, rose=0, rise_den=0, t_rise=[])
    _set(rows, "walk_vx0.3", n_valid=23, off_floor=1, fell=1, rose=1, rise_den=1, censored=0, t_rise=[1.0])
    v = G.gate_verdict(rows, limits=CAP_03)
    c = by_name(v)
    assert c[FLOOR_RULE]["ok"] is False and c[FLOOR_RULE]["value"] == 11.0 and "walk_vx0.4" in c[FLOOR_RULE]["detail"]
    assert c[ORIG_RULE]["value"] == pytest.approx(1 / (19 * 24 - 11))
    assert c[CAP_RULE]["value"] == pytest.approx(1 / (18 * 24 - 1))
    assert v["passed"]   # reported, not blocking
    # censored falls are not failures: 12 walking falls, 10 scored and risen, 2 censored
    _set(rows, "walk_vx-0.3", fell=12, rose=10, rise_den=10, censored=2, t_rise=[1.0] * 10)
    c = by_name(G.gate_verdict(rows, limits=CAP_03))
    assert c[RISE_RULE]["blocking"] and c[RISE_RULE]["ok"] and c[RISE_RULE]["value"] == pytest.approx(11 / 11)
    assert "2 later falls censored" in c[RISE_RULE]["detail"]


def test_probe_summary_and_compare():
    rows = [row("walk_vx0.2", "walk", fell=1, rose=0, den=1, lin_err=0.1, steady_steps=100.0),
            row("walk_vx0.4", "walk", fell=0, rose=0, den=0, lin_err=0.3, steady_steps=300.0),
            row("prone_face_up_home", "prone", rose=23)]
    s = G.probe_summary(rows)
    assert s["walk_lin_err"] == pytest.approx((0.1 * 100 + 0.3 * 300) / 400)
    assert s["walk_fall_rate"] == pytest.approx(1 / 48)
    assert s["prone_rise"] == {"prone_face_up_home": pytest.approx(23 / 24)}
    worse = dict(s, walk_lin_err=s["walk_lin_err"] * 1.2, prone_rise={"prone_face_up_home": 0.8})
    out = {c["name"]: c["ok"] for c in G.probe_compare(s, worse)}
    assert out == {"probe walking: lin-vel error <= 1.10 x baseline": False,
                   "probe walking: falls <= baseline + 2 points": True,
                   "probe get-up: prone_face_up_home >= baseline - 5 points": False}
    assert all(c["ok"] for c in G.probe_compare(s, s))


# --- the step loop on the fake env ------------------------------------------------------------------------------


class GateFakeEnv(FakeEnv):
    """FakeEnv whose physics stands in for VelStand: walkers move at their command, prone robots get up at step
    50, kicked robots fall at the kick and get up 1 s later."""

    def __init__(self, n, layout, **kw):
        super().__init__(n, **kw)
        self.layout = layout
        self.t = 0
        self.kicked_v = None

    def step(self, action=None, physics=None, terminate=None):
        return super().step(action, physics=self._physics, terminate=terminate)

    def _physics(self, env):
        self.t += 1
        lay = self.layout
        robot = env.scene["robot"]
        twist, _ = lay.commands(self.t - 1)
        walk = lay.kind == G.KIND_WALK
        rows = torch.nonzero(walk).flatten()
        if rows.numel():
            q = robot.data.root_link_quat_w[rows]
            from fakes import quat_apply
            robot.data.root_link_lin_vel_w[rows] = quat_apply(q, torch.cat((twist[rows, :2],
                                                                            torch.zeros(rows.numel(), 1)), -1))
            robot.data.refresh_derived(rows)
        prone = lay.starts_fallen
        push = lay.kind == G.KIND_PUSH
        if self.t == G.KICK_STEP + 1:   # the kick was written after step 50: record it, then knock them over
            self.kicked_v = robot.data.root_link_lin_vel_w.clone()
        if self.t == G.KICK_STEP + 1:
            env.set_pose("robot", z=0.05, tilt_deg=90.0, env_ids=torch.nonzero(push).flatten())
        if self.t == G.KICK_STEP + 51:
            env.set_pose("robot", z=0.12, tilt_deg=0.0, env_ids=torch.nonzero(push).flatten())
        if self.t == 50:
            env.set_pose("robot", z=0.12, tilt_deg=0.0, env_ids=torch.nonzero(prone).flatten())


def actor_obs(env):
    d = env.scene["robot"].data
    am = env.action_manager.action
    return torch.cat((d.root_link_ang_vel_b, d.projected_gravity_b, d.joint_pos - d.default_joint_pos, d.joint_vel,
                      am[:, :14], torch.zeros(env.num_envs, 13)), dim=-1)


def test_run_gate_end_to_end_on_the_fake_env():
    fams = (G.family_spec("prone_face_up_home"), G.family_spec("push_stand_k1"), G.family_spec("walk_vx0.3"),
            G.family_spec("walk_vx0.3_head+0.8"), G.family_spec("push_walk_k0.8@s0.3"))
    n = 10
    lay = G.FamilyLayout(fams, n)
    env = GateFakeEnv(n, lay, max_episode_length=450)   # long enough that the kick's falls are not censored
    env.observation_manager.add("actor_obs", actor_obs, group="actor")
    names = tuple(f.name for f in fams)
    env.event_manager.add("reset_base", G.GetupSpawnEvent(SimpleNamespace(params={"families": names}), env),
                          families=names)

    def fake_prone(env_, env_ids):   # stands in for GetupProneEvent (the installed helper)
        ids = env_ids[lay.starts_fallen[env_ids]]
        if ids.numel():
            env_.set_pose("robot", z=0.06, tilt_deg=90.0, env_ids=ids)

    env.event_manager.add("getup_prone", fake_prone)
    seen = []

    def policy(obs61):
        assert obs61.shape == (n, 61)
        seen.append(obs61.clone())
        return torch.zeros(n, 14)

    metrics = G.run_gate(env, policy, lay)
    steps = G.gate_steps(450 * C.CTRL_DT)
    assert len(seen) == steps == 449 and metrics.steps == 449
    assert int(env.episode_length_buf.max()) == 449 and int(env.episode_length_buf.min()) == 449   # never reset
    # the policy saw the family inputs: push twist zeroed after the kick, head yaw command in column 53
    assert torch.allclose(seen[0][:, 48:51], lay.twist_pre) and torch.allclose(seen[-1][:, 48:51], lay.twist_post)
    assert torch.allclose(seen[10][:, 53], lay.head_yaw)
    assert seen[10][3, 53].item() == pytest.approx(0.8)
    # the kick: horizontal speed of the kicked envs = their family's kick (the fake physics only moves walkers)
    kick_speed = env.kicked_v[lay.kick_ids, :2].norm(dim=-1)
    assert torch.allclose(kick_speed, lay.kick[lay.kick_ids], atol=1e-4)
    rows = {r["family"]: r for r in metrics.summary()}
    assert rows["prone_face_up_home"]["rose"] == 2 and rows["prone_face_up_home"]["t_rise_p50"] == pytest.approx(
        50 * C.CTRL_DT)
    assert rows["push_stand_k1"]["fell"] == 2 and rows["push_stand_k1"]["rose"] == 2
    assert rows["push_stand_k1"]["t_rise_p50"] == pytest.approx(50 * C.CTRL_DT)
    assert rows["walk_vx0.3"]["vx"] == pytest.approx(0.3, abs=1e-5) and rows["walk_vx0.3"]["fell"] == 0
    assert rows["walk_vx0.3_head+0.8"]["head_err"] == pytest.approx(0.8, abs=1e-5)   # the fake head never turns
    assert all(r["nan"] == 0 for r in rows.values())


class PauseFakeEnv(FakeEnv):
    """FakeEnv whose physics stands in for VelStand's G1 behaviour: every robot falls at FALL_AT (tilted 90 deg,
    trunk low) and gets up only after the policy has seen a zero twist for RISE_AFTER consecutive steps (G1: 0/14
    walking falls rose with the twist kept, 96 % of push falls with it zeroed)."""

    FALL_AT, RISE_AFTER = 120, 20

    def __init__(self, n, **kw):
        super().__init__(n, **kw)
        self.t = 0
        self.last_twist = torch.zeros(n, 3)
        self.zero_run = torch.zeros(n, dtype=torch.long)
        self.down = torch.zeros(n, dtype=torch.bool)

    def step(self, action=None, physics=None, terminate=None):
        return super().step(action, physics=self._physics, terminate=terminate)

    def _physics(self, env):
        self.t += 1
        zero = self.last_twist.abs().amax(-1) == 0
        self.zero_run = torch.where(zero, self.zero_run + 1, torch.zeros_like(self.zero_run))
        if self.t == self.FALL_AT:
            env.set_pose("robot", z=0.05, tilt_deg=90.0)
            self.down[:] = True
        rise = self.down & (self.zero_run >= self.RISE_AFTER)
        if bool(rise.any()):
            env.set_pose("robot", z=0.12, tilt_deg=0.0, env_ids=torch.nonzero(rise).flatten())
            self.down &= ~rise


PAUSE_RUN_LEN = 450   # 449 steps: the fall at 120 leaves the 5 s rise window + the hold, so it is scored


def _pause_run(cmd_pause):
    fams = (G.family_spec("walk_vx0.3"), G.family_spec("walk_vx0.3_head+0.8"))
    n = 4
    lay = G.FamilyLayout(fams, n)
    env = PauseFakeEnv(n, max_episode_length=PAUSE_RUN_LEN)
    env.observation_manager.add("actor_obs", actor_obs, group="actor")
    names = tuple(f.name for f in fams)
    env.event_manager.add("reset_base", G.GetupSpawnEvent(SimpleNamespace(params={"families": names}), env),
                          families=names)
    seen = []

    def policy(obs61):
        env.last_twist = obs61[:, 48:51].clone()
        seen.append(obs61.clone())
        return torch.zeros(n, 14)

    metrics = G.run_gate(env, policy, lay, cmd_pause=cmd_pause)
    return lay, metrics, seen


def test_run_gate_pauses_the_family_command_after_a_walking_fall():
    """cmd_pause (default): the fall at step 120 pauses the command from the next step on (twist and head yaw 0),
    the fake rises after 20 zero-twist steps (step 140), the command resumes once 5 raw-up steps are counted (the
    command for step 145), the rise is counted, and paused steps stay out of the walking means."""
    lay, metrics, seen = _pause_run(True)
    F = PauseFakeEnv.FALL_AT
    up = F + PauseFakeEnv.RISE_AFTER                           # first raw-up step after the fall (140)
    resume = up + C.CMD_RESUME_UP_STEPS - 1                    # the step whose up count reaches 5 (144)
    for i in range(len(seen)):                                 # seen[i]: the command for step i + 1
        tw, hy = seen[i][:, 48:51], seen[i][:, 53]
        if F <= i < resume:
            assert bool((tw == 0).all()) and bool((hy == 0).all()), i
        else:
            assert torch.allclose(tw, lay.twist_pre) and torch.allclose(hy, lay.head_yaw), i
    rows = {r["family"]: r for r in metrics.summary()}
    for name in ("walk_vx0.3", "walk_vx0.3_head+0.8"):
        r = rows[name]
        assert r["fell"] == 2 and r["rose"] == 2 and r["rise_rate"] == 1.0
        assert r["t_rise_p50"] == pytest.approx((up - F) * C.CTRL_DT)
        assert r["paused_steps"] == 2 * (resume - F)            # steps 121..144 ran paused
        # steady: steps 101..449 minus the fallen step 120 and the paused steps 121..144
        assert r["steady_steps"] == pytest.approx(2 * (PAUSE_RUN_LEN - 1 - G.WARMUP_STEPS - 1 - (resume - F)))
        assert r["censored"] == 0 and r["off_floor"] == 0 and r["n_valid"] == 2


def test_run_gate_no_cmd_pause_reproduces_the_first_g1_run():
    lay, metrics, seen = _pause_run(False)
    assert all(torch.allclose(o[:, 48:51], lay.twist_pre) for o in seen), "the family twist is never paused"
    rows = {r["family"]: r for r in metrics.summary()}
    assert all(r["fell"] == 2 and r["rose"] == 0 and r["paused_steps"] == 0 for r in rows.values())
    # never rises: steady only on steps 101..119
    assert rows["walk_vx0.3"]["steady_steps"] == pytest.approx(2 * (PauseFakeEnv.FALL_AT - 1 - G.WARMUP_STEPS))


def test_run_gate_kickwalk_control_keeps_its_twist_while_down():
    """The kickwalk pair on the fake that rises only after 20 zero-twist steps: the paused family's command goes to
    zero after its fall and it rises; the `_nopause` control keeps its twist while down and never rises (the
    fake's stand-in for the first run's claim, which the GPU re-check now measures on VelStand)."""
    fams = G.kickwalk_families()
    n = 4
    lay = G.FamilyLayout(fams, n)
    env = PauseFakeEnv(n, max_episode_length=PAUSE_RUN_LEN)
    env.observation_manager.add("actor_obs", actor_obs, group="actor")
    names = tuple(f.name for f in fams)
    env.event_manager.add("reset_base", G.GetupSpawnEvent(SimpleNamespace(params={"families": names}), env),
                          families=names)
    seen = []

    def policy(obs61):
        env.last_twist = obs61[:, 48:51].clone()
        seen.append(obs61.clone())
        return torch.zeros(n, 14)

    metrics = G.run_gate(env, policy, lay)
    F = PauseFakeEnv.FALL_AT
    ctrl = lay.pausable.logical_not()
    assert ctrl.tolist() == [False, True, False, True]
    for i in range(F, F + 10):   # down: the paused family runs zero, the control keeps the kickwalk twist
        tw = seen[i][:, 48:51]
        assert bool((tw[~ctrl] == 0).all()) and torch.allclose(tw[ctrl], lay.twist_pre[ctrl]), i
    rows = {r["family"]: r for r in metrics.summary()}
    paused, nopause = rows["kickwalk_vx0.3_k1.2"], rows["kickwalk_vx0.3_k1.2_nopause"]
    assert paused["fell"] == 2 and paused["rose"] == 2 and paused["paused_steps"] > 0
    assert nopause["fell"] == 2 and nopause["rose"] == 0 and nopause["paused_steps"] == 0


# --- server: the mjlab part ----------------------------------------------------------------------------------------


V1_STATE_MODULES = ("duck_sumo.referee", "duck_sumo.pilot", "duck_sumo.opponent", "duck_sumo.state",
                    "duck_sumo.perception", "duck_sumo.brain", "duck_sumo.aware", "duck_sumo.runner")


def _mj():
    pytest.importorskip("mjlab")
    pytest.importorskip("microduck_challenges")
    import mjlab.tasks  # noqa: F401  load order (WP0 note)

    import duck_sumo.v2.getup_gate as real
    return real


def _module_of(obj) -> str:
    target = obj if isinstance(obj, type) or callable(obj) else type(obj)
    return getattr(target, "__module__", "") or ""


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_gate_cfg_terms(variant):
    real = _mj()
    cfg = real.make_getup_gate_cfg(variant, 4)
    assert cfg.scene.num_envs == 4 and cfg.episode_length_s == real.GATE_EPISODE_S
    assert list(cfg.actions) == ["joint_pos", "opponent"]
    assert isinstance(cfg.actions["opponent"], real.VelStandDuckActionCfg)
    assert tuple(cfg.actions["opponent"].command) == (0.0,) * 13 and cfg.actions["opponent"].entity_name == "opponent"
    assert list(cfg.commands) == ["twist", "head_pose", "body_pose"]
    tw = cfg.commands["twist"]
    assert tw.entity_name == "robot" and tw.ranges.lin_vel_x == (0.0, 0.0) and tw.ranges.ang_vel_z == (0.0, 0.0)
    assert tuple(cfg.commands["head_pose"].ranges[2]) == (0.0, 0.0)
    assert all(tuple(r) == (0.0, 0.0) for r in cfg.commands["body_pose"].ranges)
    assert list(cfg.observations) == ["actor"]
    terms = cfg.observations["actor"].terms
    assert list(terms)[:8] == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
                               "head_command", "body_command"]
    for t in terms.values():   # every observation term names a command that exists
        name = (t.params or {}).get("command_name")
        assert name is None or name in cfg.commands
    assert list(cfg.rewards) == ["upright"]
    assert list(cfg.terminations) == ["time_out", "nan_state", "opponent_nan_state"]
    sensors = {s.name for s in cfg.scene.sensors}
    assert set(cfg.terminations["nan_state"].params.get("sensor_names", ())) <= sensors
    assert not cfg.curriculum and not cfg.metrics and not cfg.recorders
    ev = list(cfg.events)
    assert ev[0] == "reset_base" and cfg.events["reset_base"].func is real.GetupSpawnEvent
    assert "reset_opponent_base" not in ev and ev[-1] == "getup_prone"
    assert ev.index("reset_robot_joints") < ev.index("getup_prone")
    assert ev.index("reset_opponent_joints") < ev.index("getup_prone")
    for key in ("foot_friction", "encoder_bias", "randomize_mass_inertia", "randomize_com"):
        assert key in ev   # the learner's DR is kept
    collision, solver = real.VARIANTS[variant]
    assert (cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations) == solver
    assert cfg.sim.mujoco.jacobian == "dense"
    from mjlab_microduck.robot.microduck_constants import get_allcollisions_spec, get_standup_spec
    want = get_allcollisions_spec if collision == "allcollisions" else get_standup_spec
    assert cfg.scene.entities["robot"].spec_fn is want and cfg.scene.entities["opponent"].spec_fn is want


@pytest.mark.parametrize("variant", ["A", "B"])
def test_gate_cfg_creates_no_v1_state(variant):
    """No term of the harness comes from a v1 module that creates or reads env._sumo (state.py:57), so the first-
    creator trap (plan 3) cannot fire; nothing names a removed term either."""
    real = _mj()
    cfg = real.make_getup_gate_cfg(variant, 4)
    objs = list(cfg.actions.values()) + list(cfg.commands.values())
    objs += [t.func for t in cfg.observations["actor"].terms.values()]
    objs += [t.func for t in cfg.rewards.values()] + [t.func for t in cfg.terminations.values()]
    objs += [t.func for t in cfg.events.values()]
    bad = [(o, _module_of(o)) for o in objs if _module_of(o).startswith(V1_STATE_MODULES)]
    assert not bad, bad


def test_variant_keeps_actuators_and_v1_untouched():
    real = _mj()
    from mjlab_microduck.robot.microduck_constants import (MICRODUCK_ALLCOLLISIONS_ROBOT_CFG,
                                                           MICRODUCK_STANDUP_ROBOT_CFG, get_standup_spec)

    from duck_sumo.env import make_sumo_env_cfg
    a = real.make_getup_gate_cfg("A", 4)
    b = real.make_getup_gate_cfg("C", 4)
    for name in ("robot", "opponent"):
        assert b.scene.entities[name].articulation == a.scene.entities[name].articulation
        assert b.scene.entities[name].init_state == a.scene.entities[name].init_state
    vin = [act.vin_range for act in b.scene.entities["opponent"].articulation.actuators]
    assert vin == [(7.35, 7.35)]   # the Arena's nominal battery (tug env.py:197-201) survives the swap
    # the swap equals the installed all-collisions robot cfg in everything but the deep copy
    assert MICRODUCK_ALLCOLLISIONS_ROBOT_CFG.articulation == MICRODUCK_STANDUP_ROBOT_CFG.articulation
    assert MICRODUCK_STANDUP_ROBOT_CFG.spec_fn is get_standup_spec
    v1 = make_sumo_env_cfg(False)
    assert v1.scene.entities["robot"].spec_fn is get_standup_spec
    assert (v1.sim.mujoco.iterations, v1.sim.mujoco.ls_iterations) == (10, 20)
    assert "reset_opponent_base" in v1.events and "twist_opp" in v1.commands and "referee" in v1.terminations
    with pytest.raises(ValueError):
        real.make_getup_gate_cfg("D", 4)
    with pytest.raises(KeyError):
        real.make_getup_gate_cfg("A", 4, families=(real.FamilySpec("bogus", real.KIND_WALK),))
    assert real.parse_solver("30/50") == (30, 50)


@pytest.mark.parametrize("variant", ["A", "B"])
def test_scene_compiles_with_the_robot_first(variant):
    real = _mj()
    stats = real.scene_stats(real.make_getup_gate_cfg(variant, 4))
    assert stats["nv"] == 40 and stats["nq"] == 42 and stats["nv"] <= 60
    assert stats["first_free_body"].startswith("robot/")
    assert stats["entities"][0] == "robot"
    # groundcontact: 11 colliding geoms per duck; allcollisions: 70 (microduck_constants.py:17-25)
    want = 70 if variant == "B" else 11
    assert stats["colliding"] == {"robot": want, "opponent": want}


def _compiled(cfg):
    from mjlab.scene import Scene

    scfg = deepcopy(cfg.scene)
    scfg.num_envs = 1
    return Scene(scfg, "cpu").compile()


@pytest.mark.parametrize("variant", ["A", "B"])
def test_gate_floor_extends_v1s_floor_past_every_family(variant):
    """G1 review: the first run stood on v1's +-1.5 m floor and its walkers left it. The gate's scene keeps v1's
    four tiles and adds a frame of <= TILE_M tiles in the same `terrain` body out to +-G1_FLOOR_HALF_EXTENT_M;
    v1's own scene is untouched."""
    real = _mj()
    import mujoco
    from duck_sumo.constants import FLOOR_HALF_EXTENT_M
    from duck_sumo.env import make_sumo_env_cfg, sumo_scene

    cfg = real.make_getup_gate_cfg(variant, 4)
    assert cfg.scene.spec_fn is real.getup_gate_scene
    fl = real.scene_stats(cfg)["floor"]
    assert fl["half_extent"] == pytest.approx(C.G1_FLOOR_HALF_EXTENT_M) and fl["max_tile_m"] <= real.TILE_M + 1e-9
    assert fl["top_z"] == pytest.approx(0.0, abs=1e-9) and fl["tiles"] == 4 + 32
    assert max(real.family_reach_m(f) for f in real.g1_families()) <= fl["half_extent"] - real.OFF_FLOOR_MARGIN_M
    v1 = make_sumo_env_cfg(False)
    assert v1.scene.spec_fn is sumo_scene
    v1_fl = real.scene_stats(v1)["floor"]
    assert v1_fl["half_extent"] == pytest.approx(FLOOR_HALF_EXTENT_M) and v1_fl["tiles"] == 4
    # v1's tiles are in the gate's model unchanged (name, pos, size), every floor geom in the terrain body
    gate_m, v1_m = _compiled(cfg), _compiled(v1)
    names = lambda m: {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(m.ngeom)}  # noqa: E731
    gn, vn = names(gate_m), names(v1_m)
    for name in ("floor_0_0", "floor_0_1", "floor_1_0", "floor_1_1"):
        assert (gate_m.geom_pos[gn[name]] == v1_m.geom_pos[vn[name]]).all()
        assert (gate_m.geom_size[gn[name]] == v1_m.geom_size[vn[name]]).all()
    terrain = mujoco.mj_name2id(gate_m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    frame = [g for n, g in gn.items() if n and n.startswith("gate_floor_")]
    assert len(frame) == 32 and all(int(gate_m.geom_bodyid[g]) == terrain for g in frame)
    # the frame tiles collide like v1's (the same defaults)
    ref = gn["floor_0_0"]
    for g in frame:
        assert gate_m.geom_contype[g] == gate_m.geom_contype[ref]
        assert gate_m.geom_conaffinity[g] == gate_m.geom_conaffinity[ref]
        assert (gate_m.geom_friction[g] == gate_m.geom_friction[ref]).all()


def test_prone_event_calls_the_installed_helper_per_family():
    real = _mj()
    fams = (real.family_spec("prone_face_down_home"), real.family_spec("prone_side_rand"),
            real.family_spec("walk_vx0.2"), real.family_spec("pileup"), real.family_spec("prone_face_up_home@s0.3"))
    names = tuple(f.name for f in fams)
    env = FakeEnv(10)
    ev = real.GetupProneEvent(SimpleNamespace(params={"families": names}), env)
    calls = []

    def stub(env_, env_ids, prone_prob, face_down_prob, side_prob, joint_random_prob, prone_z_min, prone_z_max):
        calls.append((env_ids.tolist(), prone_prob, face_down_prob, side_prob, joint_random_prob, prone_z_min,
                      prone_z_max))
        yaw = torch.full((env_ids.numel(),), 0.7)
        pos = env_.scene["robot"].data.root_link_pos_w[env_ids].clone()
        pos[:, 2] = env_.scene.env_origins[env_ids, 2] + 0.06
        env_.scene["robot"].write_root_link_pose_to_sim(torch.cat((pos, real.face_down_quat(yaw)), -1), env_ids)

    ev.prone_fn = stub
    ev(env, torch.arange(10), families=names)
    by_ids = {tuple(c[0]): c[1:] for c in calls}
    # env % 5: 0, 5 face-down home (with the pile-up's face-down robots 3, 8 in the same group); 1, 6 side rand;
    # 4, 9 face-up home; walkers 2, 7 untouched
    assert by_ids[(0, 3, 5, 8)] == (1.0, 1.0, 0.0, 0.0, 0.05, 0.09)
    assert by_ids[(4, 9)] == (1.0, 0.0, 0.0, 0.0, 0.05, 0.09)
    assert by_ids[(1, 6)] == (1.0, 0.5, 1.0, 1.0, 0.05, 0.09)
    assert len(calls) == 3
    opp = env.scene["opponent"].data
    robot = env.scene["robot"].data
    for e in (3, 8):   # the pile-up opponent lies across its robot, 12 cm above it
        assert torch.allclose(opp.root_link_pos_w[e, :2], robot.root_link_pos_w[e, :2], atol=1e-6)
        assert opp.root_link_pos_w[e, 2].item() == pytest.approx(robot.root_link_pos_w[e, 2].item() + 0.12, abs=1e-6)
        turn = real.lying_heading(opp.root_link_quat_w[e:e + 1]) - 0.7
        assert abs(math.cos(turn.item())) < 1e-5


def test_probe_policy_from_a_checkpoint(tmp_path):
    real = _mj()
    from duck_sumo.v2.actor import ActorMean

    torch.manual_seed(0)
    state = {"mlp.0.weight": torch.randn(32, 71), "mlp.0.bias": torch.randn(32), "mlp.2.weight": torch.randn(14, 32),
             "mlp.2.bias": torch.randn(14), "obs_normalizer._mean": torch.randn(1, 71),
             "obs_normalizer._std": torch.rand(1, 71) + 0.1, "obs_normalizer._var": torch.rand(1, 71),
             "obs_normalizer.count": torch.tensor(5), "distribution.std_param": torch.full((14,), 0.3)}
    path = tmp_path / "model_7.pt"
    torch.save({"actor_state_dict": state, "iter": 7}, path)
    policy, desc = real.make_probe_policy(str(path), "cpu")
    assert "71 inputs" in desc and "it 7" in desc
    obs61 = torch.randn(6, 61)
    ref = ActorMean(state)(torch.cat((obs61, torch.tensor(real.NO_TRACK_PERCEPT).expand(6, 10)), -1))
    assert torch.allclose(policy(obs61), ref, atol=1e-6)
    narrow = {k: (v[:, :61] if k in ("mlp.0.weight", "obs_normalizer._mean", "obs_normalizer._std",
                                     "obs_normalizer._var") else v) for k, v in state.items()}
    torch.save({"actor_state_dict": narrow, "iter": 3}, tmp_path / "model_3.pt")
    p61, _ = real.make_probe_policy(str(tmp_path / "model_3.pt"), "cpu")
    assert torch.allclose(p61(obs61), ActorMean(narrow)(obs61), atol=1e-6)
