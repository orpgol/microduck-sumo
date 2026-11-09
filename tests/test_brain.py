"""The brain's command law (duck_sumo/brain.py, the part above its mjlab marker): the action -> twist
mapping, the 10 Hz hold, robotd's EMA, the settle gate, the reset, and the scripted percept pilot.

Plain torch, no mjlab: the test executes only brain.py's head (constants and pure functions), so it runs
locally (Python 3.9, torch 2.5) and on the server alike. From the repo root:
    python -m pytest -q tests/test_brain.py
One extra test imports the whole module where mjlab is installed and checks it carries the same law.
"""

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BRAIN_PY = ROOT / "duck_sumo" / "brain.py"
MARKER = "\n# >>> mjlab part <<<"
ATOL = 1e-6


def _load_head() -> dict:
    """brain.py up to its mjlab marker, executed as a module namespace."""
    src = BRAIN_PY.read_text()
    assert src.count(MARKER) == 1, "brain.py must hold exactly one mjlab marker line"
    head = src.split(MARKER, 1)[0]
    ns = {"__name__": "duck_sumo_brain_head", "__file__": str(BRAIN_PY)}
    exec(compile(head, str(BRAIN_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


B = _load_head()
LIMITS = torch.tensor(B["TWIST_LIMITS"])
PERIOD = B["BRAIN_PERIOD_STEPS"]
ALPHA = B["CMD_ALPHA"]


def make_state(n: int = 4, phase=0, squash: str = "tanh"):
    state = B["BrainCommandState"](n, "cpu", PERIOD, B["TWIST_LIMITS"], ALPHA, squash)
    state.reset(phase=torch.full((n,), phase, dtype=torch.long) if isinstance(phase, int) else phase)
    return state


# --- Constants the design fixes ------------------------------------------------------------------


def test_constants():
    assert PERIOD == 5  # 10 Hz at 50 Hz control
    assert ALPHA == pytest.approx(0.2)  # robotd's cmd_alpha
    assert B["TWIST_LIMITS"] == (0.4, 0.3, 1.0)  # walk-4096-v1's trained ranges = the pad's
    assert B["BRAIN_OBS_DIM"] == 20
    slices = B["actor_slices"]()
    assert [(s.start, s.stop) for s in slices.values()] == [(0, 8), (8, 11), (11, 14), (14, 17), (17, 20)]
    assert list(slices) == ["percept", "projected_gravity", "base_ang_vel", "twist", "odom_vel"]


# --- Action -> twist ------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tanh", "clip"])
def test_squash_stays_within_limits(mode):
    torch.manual_seed(0)
    a = torch.randn(1000, 3) * 50.0
    t = B["squash_action"](a, LIMITS, mode)
    assert bool((t.abs() <= LIMITS + ATOL).all())
    assert torch.allclose(B["squash_action"](torch.zeros(2, 3), LIMITS, mode), torch.zeros(2, 3))
    big = B["squash_action"](torch.tensor([[1e6, -1e6, 1e6]]), LIMITS, mode)
    assert torch.allclose(big, torch.tensor([[0.4, -0.3, 1.0]]), atol=ATOL)


def test_squash_tanh_is_smooth_and_clip_is_linear():
    a = torch.tensor([[0.5, -0.5, 0.25]])
    assert torch.allclose(B["squash_action"](a, LIMITS, "tanh"), torch.tanh(a) * LIMITS, atol=ATOL)
    assert torch.allclose(B["squash_action"](a, LIMITS, "clip"), a * LIMITS, atol=ATOL)


def test_squash_nan_is_zero_and_inf_saturates():
    a = torch.tensor([[float("nan"), float("inf"), -float("inf")]])
    for mode in ("tanh", "clip"):
        t = B["squash_action"](a, LIMITS, mode)
        assert bool(torch.isfinite(t).all())
        assert torch.allclose(t, torch.tensor([[0.0, 0.3, -1.0]]), atol=ATOL)


def test_squash_rejects_unknown_mode():
    with pytest.raises(ValueError):
        B["squash_action"](torch.zeros(1, 3), LIMITS, "sigmoid")
    with pytest.raises(ValueError):
        B["BrainCommandState"](1, "cpu", PERIOD, B["TWIST_LIMITS"], ALPHA, "sigmoid")


@pytest.mark.parametrize("mode", ["tanh", "clip"])
def test_twist_to_action_inverts_squash(mode):
    torch.manual_seed(1)
    t = (torch.rand(500, 3) * 2.0 - 1.0) * LIMITS * 0.99
    back = B["squash_action"](B["twist_to_action"](t, LIMITS, mode), LIMITS, mode)
    assert torch.allclose(back, t, atol=1e-5)
    # Beyond the limits it saturates (finite), never inf.
    over = B["twist_to_action"](LIMITS.unsqueeze(0) * 3.0, LIMITS, mode)
    assert bool(torch.isfinite(over).all())


# --- The hold ---------------------------------------------------------------------------------------


def test_decision_mask():
    tick = torch.tensor([0, 1, 4, 5, 3, 7, 7])
    phase = torch.tensor([0, 0, 1, 0, 2, 2, 3])
    assert B["decision_mask"](tick, phase, PERIOD).tolist() == [True, False, True, True, True, False, True]


def test_hold_for_five_steps():
    """A new action every step; the held target changes only on ticks 0, 5, 10, ..."""
    state = make_state(n=1, phase=0)
    targets = []
    for k in range(16):
        state.step(torch.full((1, 3), 0.1 * (k + 1)))
        targets.append(state.target[0].clone())
    for k in range(16):
        expect = B["squash_action"](torch.full((1, 3), 0.1 * (k - k % PERIOD + 1)), LIMITS)[0]
        assert torch.allclose(targets[k], expect, atol=ATOL), k
    changes = [k for k in range(1, 16) if not torch.equal(targets[k], targets[k - 1])]
    assert changes == [5, 10, 15]


def test_hold_follows_each_envs_phase():
    phase = torch.tensor([0, 1, 2, 3, 4])
    state = make_state(n=5, phase=phase)
    prev = state.target.clone()
    for k in range(20):
        state.step(torch.full((5, 3), float(k + 1)) * 0.01)
        changed = (state.target != prev).any(-1)
        assert changed.tolist() == ((k + phase) % PERIOD == 0).tolist(), k
        assert state.decided.tolist() == changed.tolist()
        prev = state.target.clone()


def test_ticks_to_decision_predicts_the_next_decision():
    state = make_state(n=5, phase=torch.tensor([0, 1, 2, 3, 4]))
    for _ in range(12):
        nxt = state.ticks_to_decision() == 0
        state.step(torch.randn(5, 3))
        assert state.decided.tolist() == nxt.tolist()


# --- robotd's EMA --------------------------------------------------------------------------------


def test_ema_step():
    s, t = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])
    assert torch.allclose(B["ema_step"](s, t, 0.2), torch.tensor([0.2, 0.8]))


def test_ema_converges_to_the_held_target():
    """A constant action: twist_k = T (1 - (1 - alpha)^k), monotone, no overshoot, within 1e-4 by 60 ticks."""
    state = make_state(n=2, phase=0)
    a = torch.tensor([[0.8, -0.6, 1.5], [-2.0, 2.0, -0.3]])
    target = B["squash_action"](a, LIMITS)
    prev_err = (target - state.twist).abs()
    for k in range(1, 61):
        state.step(a)
        assert torch.allclose(state.twist, target * (1.0 - (1.0 - ALPHA) ** k), atol=1e-6), k
        err = (target - state.twist).abs()
        assert bool((err <= prev_err + 1e-7).all())
        assert bool((state.twist.abs() <= target.abs() + 1e-7).all())
        prev_err = err
    assert torch.allclose(state.twist, target, atol=1e-4)


def test_ema_moves_between_decisions():
    """The smoothed twist keeps closing on the held target on the four ticks the action is ignored."""
    state = make_state(n=1, phase=0)
    state.step(torch.full((1, 3), 1.0))
    held = state.target.clone()
    for _ in range(PERIOD - 1):
        before = state.twist.clone()
        state.step(torch.full((1, 3), -5.0))  # ignored
        assert torch.equal(state.target, held)
        assert bool(((held - state.twist).abs() < (held - before).abs()).all())


def test_twist_never_leaves_the_limits():
    torch.manual_seed(2)
    state = make_state(n=64, phase=torch.randint(0, PERIOD, (64,)))
    for _ in range(200):
        state.step(torch.randn(64, 3) * 100.0)
        assert bool((state.twist.abs() <= LIMITS + ATOL).all())
        assert bool((state.target.abs() <= LIMITS + ATOL).all())


# --- The settle gate and the change cost -----------------------------------------------------------


def test_not_live_holds_zero_and_waits_for_a_decision():
    state = make_state(n=1, phase=0)
    a = torch.full((1, 3), 1.0)
    dead, live = torch.tensor([False]), torch.tensor([True])
    for _ in range(7):  # ticks 0..6 in the settle: nothing held, nothing smoothed
        state.step(a, dead)
        assert torch.equal(state.target, torch.zeros(1, 3)) and torch.equal(state.twist, torch.zeros(1, 3))
        assert not bool(state.decided[0])
    state.step(a, live)  # tick 7: live, but no decision until tick 10
    state.step(a, live)  # tick 8
    state.step(a, live)  # tick 9
    assert torch.equal(state.target, torch.zeros(1, 3))
    state.step(a, live)  # tick 10
    assert torch.allclose(state.target, B["squash_action"](a, LIMITS)) and bool(state.decided[0])


def test_delta_and_change_cost():
    state = make_state(n=1, phase=0)
    a1, a2 = torch.tensor([[0.3, 0.0, -0.2]]), torch.tensor([[-0.3, 0.1, 0.4]])
    state.step(a1)
    first = B["squash_action"](a1, LIMITS)
    assert torch.allclose(state.delta, first)  # from zero
    for _ in range(PERIOD - 1):
        state.step(a2)
        assert torch.equal(state.delta, torch.zeros(1, 3))
    state.step(a2)
    d = B["squash_action"](a2, LIMITS) - first
    assert torch.allclose(state.delta, d, atol=ATOL)
    cost = B["twist_change_cost"](state.delta, LIMITS)
    assert cost.shape == (1,)
    assert float(cost[0]) == pytest.approx(float(((d / LIMITS) ** 2).sum()), rel=1e-5)
    # The largest change: a full reversal of all three axes costs 3 * 2^2.
    assert float(B["twist_change_cost"](2.0 * LIMITS.unsqueeze(0), LIMITS)[0]) == pytest.approx(12.0)


# --- Reset ---------------------------------------------------------------------------------------------


def _drive(state, steps: int = 7):
    torch.manual_seed(3)
    for _ in range(steps):
        state.step(torch.randn(state.tick.numel(), 3))


def test_reset_clears_only_the_given_envs():
    state = make_state(n=4, phase=torch.tensor([0, 1, 2, 3]))
    _drive(state)
    keep = {k: getattr(state, k).clone() for k in ("tick", "phase", "target", "twist", "delta")}
    ids = torch.tensor([1, 3])
    state.reset(ids, phase=torch.tensor([4, 2]))
    for k in ("target", "twist", "delta"):
        assert torch.equal(getattr(state, k)[ids], torch.zeros(2, 3))
        assert torch.equal(getattr(state, k)[[0, 2]], keep[k][[0, 2]])
    assert state.tick.tolist() == [keep["tick"][0], 0, keep["tick"][2], 0]
    assert state.phase.tolist() == [0, 4, 2, 2]
    assert not bool(state.decided[ids].any())


def test_reset_draws_phases_in_range_and_accepts_slices():
    torch.manual_seed(4)
    state = make_state(n=1000, phase=0)
    _drive(state, 3)
    state.reset()  # all envs, random phases
    assert int(state.tick.abs().sum()) == 0 and float(state.twist.abs().sum()) == 0.0
    assert int(state.phase.min()) >= 0 and int(state.phase.max()) < PERIOD
    assert len(set(state.phase.tolist())) == PERIOD  # every phase drawn
    _drive(state, 3)
    state.reset(slice(0, 10), phase=0)
    assert state.tick[:10].tolist() == [0] * 10 and state.phase[:10].tolist() == [0] * 10
    assert bool((state.tick[10:] == 3).all())


def test_first_decision_after_reset_uses_the_phase():
    """phase p: the first decision lands on tick (period - p) % period."""
    for p in range(PERIOD):
        state = make_state(n=1, phase=p)
        first = None
        for k in range(PERIOD):
            state.step(torch.ones(1, 3))
            if bool(state.decided[0]) and first is None:
                first = k
        assert first == (PERIOD - p) % PERIOD


def test_state_rejects_bad_settings():
    with pytest.raises(ValueError):
        B["BrainCommandState"](1, "cpu", 0)
    with pytest.raises(ValueError):
        B["BrainCommandState"](1, "cpu", PERIOD, B["TWIST_LIMITS"], 0.0)
    with pytest.raises(ValueError):
        B["BrainCommandState"](1, "cpu", PERIOD, (0.4, 0.3))


# --- The scripted brain ------------------------------------------------------------------------------


def percept_row(beta: float, valid: bool = True, age_steps: int = 0) -> torch.Tensor:
    v = 1.0 if valid else 0.0
    timeout = 50.0  # constants.TRACK_TIMEOUT_STEPS
    return torch.tensor([[v, v * math.sin(beta), v * math.cos(beta), v * 0.3, v * age_steps / timeout,
                          0.3, 0.0, 1.0]])


def test_percept_pilot_law():
    z = torch.zeros(1)
    ahead = B["percept_pilot_twist"](percept_row(0.0), z, speed=0.4, gain=2.0)[0]
    assert torch.allclose(ahead, torch.tensor([0.4, 0.0, 0.0]), atol=1e-6)
    left = B["percept_pilot_twist"](percept_row(0.3), z, speed=0.4, gain=2.0)[0]
    right = B["percept_pilot_twist"](percept_row(-0.3), z, speed=0.4, gain=2.0)[0]
    assert float(left[2]) == pytest.approx(0.6, abs=1e-5) and float(right[2]) == pytest.approx(-0.6, abs=1e-5)
    behind = B["percept_pilot_twist"](percept_row(math.pi - 0.01), z, speed=0.4, gain=2.0)[0]
    assert float(behind[0]) == pytest.approx(0.4 * B["PILOT_MIN_COS"], abs=1e-5)
    assert abs(float(behind[2])) == pytest.approx(B["PILOT_MAX_YAW_RATE"], abs=1e-5)
    lost = B["percept_pilot_twist"](percept_row(0.5, valid=False), z, search_yaw_rate=0.6)[0]
    assert torch.allclose(lost, torch.tensor([0.0, 0.0, 0.6]), atol=1e-6)


def test_percept_pilot_compensates_its_own_turn():
    """A bearing of 0.3 rad held while the duck has since turned 0.3 rad toward it: steer straight."""
    t = B["percept_pilot_twist"](percept_row(0.3, age_steps=10), torch.tensor([0.3]), speed=0.4, gain=2.0)[0]
    assert abs(float(t[2])) < 1e-5 and float(t[0]) == pytest.approx(0.4, abs=1e-5)


def test_track_yaw_since():
    y = torch.tensor([0.5, 0.5, 0.5])
    p = torch.cat([percept_row(0.1, age_steps=0), percept_row(0.1, age_steps=3), percept_row(0.0, valid=False)])
    out = B["track_yaw_since"](y, p, torch.tensor([1.0, 1.0, -1.0]), 0.02)
    assert torch.allclose(out, torch.tensor([0.0, 0.52, 0.48]), atol=1e-6)


# --- The whole module (server only) -------------------------------------------------------------------


def test_module_carries_the_same_law():
    pytest.importorskip("mjlab", reason="the mjlab part of brain.py needs mjlab")
    brain = pytest.importorskip("duck_sumo.brain")
    for name in ("BRAIN_PERIOD_STEPS", "CMD_ALPHA", "TWIST_LIMITS", "BRAIN_OBS_DIM", "ACTOR_LAYOUT"):
        assert getattr(brain, name) == B[name], name
    a = torch.randn(32, 3) * 3.0
    assert torch.equal(brain.squash_action(a, LIMITS), B["squash_action"](a, LIMITS))
    assert brain.BrainTwistActionCfg().period_steps == PERIOD
