"""Round-3 stalling fixes (user 2026-11-08, "both A and B"): a v1 pusher start (SUMO_V2_X_INIT_FROM) and a faded
pushing reward (SUMO_V2_X_PUSH_EXPLORE). Laptop: the switches, the pure reward step and the v1-start state dict."""

import math
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2 import experiment as X  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"


def load_head(rel: str, name: str) -> types.ModuleType:
    """The part of a v2 module above its mjlab marker (the laptop has no mjlab / rsl_rl)."""
    path = ROOT / rel
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{rel} must hold exactly one mjlab marker line"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


A = load_head("duck_sumo/v2/actor.py", "duck_sumo_v2_actor_head_r3")
R = load_head("duck_sumo/v2/rewards.py", "duck_sumo_v2_rewards_head_r3")


def test_switch_defaults_are_todays_behaviour():
    assert X.init_from({}) is None and X.push_explore({}) is None
    line = X.describe(0.005, {})
    assert "start VelStand" in line and "push explore off" in line and "overridden: none" in line, line


def test_switch_values():
    env = {X.X_INIT_FROM: "r4:250", X.X_PUSH_EXPLORE: "60,250"}
    assert X.init_from(env) == ("r4", 250) and X.push_explore(env) == (60.0, 250)
    assert X.init_from({X.X_INIT_FROM: " R3:1850 "}) == ("r3", 1850)
    line = X.describe(0.005, env)
    assert "start r4 it250" in line and "push explore 60 fading to 0 at it 250" in line, line
    assert X.X_INIT_FROM in line and X.X_PUSH_EXPLORE in line


@pytest.mark.parametrize("env", [{X.X_INIT_FROM: "aware1:700"}, {X.X_INIT_FROM: "r4"}, {X.X_INIT_FROM: "r4:x"},
                                 {X.X_INIT_FROM: "r4:-1"}, {X.X_PUSH_EXPLORE: "60"}, {X.X_PUSH_EXPLORE: "60,0"},
                                 {X.X_PUSH_EXPLORE: "600,10"}, {X.X_PUSH_EXPLORE: "-1,10"},
                                 {X.X_PUSH_EXPLORE: "60,10,3"}, {X.X_PUSH_EXPLORE: "a,b"}])
def test_bad_switch_values_raise(env):
    with pytest.raises(ValueError):
        X.init_from(env) if X.X_INIT_FROM in env else X.push_explore(env)
    with pytest.raises(ValueError):
        X.describe(0.005, env)


def test_push_explore_step_pays_outward_motion_in_contact_only():
    nan = float("nan")
    prev = torch.tensor([0.20, 0.20, 0.20, 0.20, nan, 0.20])
    r = torch.tensor([0.21, 0.21, 0.19, 0.21, 0.30, 0.40])
    contact = torch.tensor([True, False, True, True, True, True])
    up = torch.tensor([True, True, True, False, True, True])
    v = R.push_explore_step(prev, r, contact, up, dt=0.02)
    assert v[0] == pytest.approx(0.5)            # 0.01 m outward in 0.02 s, touching, learner up
    assert v[1] == 0 and v[3] == 0               # no recent contact / learner down
    assert v[2] == 0                             # inward motion is not paid (and not charged)
    assert v[4] == 0                             # first step after a reset
    assert v[5] == pytest.approx(R.PUSH_EXPLORE_MAX_SPEED)   # a 10 m/s jump is clipped
    assert torch.isfinite(v).all()


def test_fade_factor():
    assert R.fade_factor(0, 250) == 1.0
    assert R.fade_factor(125 * C.NUM_STEPS_PER_ENV, 250) == pytest.approx(0.5)
    assert R.fade_factor(250 * C.NUM_STEPS_PER_ENV, 250) == 0.0
    assert R.fade_factor(10 ** 9, 250) == 0.0


def _fake_v1_state(width=C.OBS_DIM, seed=0):
    g = torch.Generator().manual_seed(seed)
    dims = (width, *C.HIDDEN_DIMS, C.ACT_DIM)
    s = {}
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        s[f"mlp.{2 * i}.weight"] = torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)
        s[f"mlp.{2 * i}.bias"] = torch.randn(d_out, generator=g) * 0.05
    std = torch.rand(1, width, generator=g) + 0.5
    s.update({"obs_normalizer._mean": torch.randn(1, width, generator=g) * 0.1, "obs_normalizer._std": std,
              "obs_normalizer._var": std ** 2, "obs_normalizer.count": torch.tensor(1000),
              "distribution.std_param": torch.full((C.ACT_DIM,), 0.42)})
    return s


def test_actor_state_from_v1_widens_and_keeps_the_v1_forward():
    v1 = _fake_v1_state()
    out = A.actor_state_from_v1(v1, C.V2_OBS_DIM, init_std=0.15)
    assert out[A.FIRST_WEIGHT_KEY].shape == (C.HIDDEN_DIMS[0], C.V2_OBS_DIM)
    assert torch.all(out[A.FIRST_WEIGHT_KEY][:, C.OBS_DIM:] == 0)
    assert torch.allclose(out[A.ACTION_STD_KEY], torch.full((C.ACT_DIM,), 0.15))
    extra = C.V2_OBS_DIM - C.OBS_DIM
    assert out[A.MEAN_KEY][0, C.OBS_DIM:].tolist() == pytest.approx(list(C.PERCEPT_V2_NORM_MEAN[:extra]))
    assert v1["distribution.std_param"][0] == pytest.approx(0.42) and v1[A.FIRST_WEIGHT_KEY].shape[1] == C.OBS_DIM
    x = torch.randn(32, C.V2_OBS_DIM) * 3.0      # camera columns of any size change nothing at the start
    assert torch.allclose(A.ActorMean(out)(x), A.ActorMean(v1)(x[:, :C.OBS_DIM]), atol=1e-5)


def test_actor_state_from_v1_refuses_aware1_width():
    with pytest.raises(ValueError, match="61-input"):
        A.actor_state_from_v1(_fake_v1_state(width=69))
