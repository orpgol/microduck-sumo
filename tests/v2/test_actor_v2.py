"""duck_sumo/v2/actor.py: widening with measured stats, the VelStand actor state, ActorMean, and (server)
SumoV2Actor == VelStand at iteration 0.

The pure part runs on the laptop (Python 3.9) against a synthetic VelStand built like the tug's load_actor output
(Normalize with eps in its std, then Linear/ELU). The rsl_rl / real-ONNX tests skip without them. From the repo
root:
    python3 -I -m pytest -q tests/v2/test_actor_v2.py
"""

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from duck_sumo.v2 import constants as C  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"
TOL = 1e-5


def load_head(rel: str, name: str) -> types.ModuleType:
    path = ROOT / rel
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{rel} must hold exactly one mjlab marker line"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


A = load_head("duck_sumo/v2/actor.py", "duck_sumo_v2_actor_head")


class Normalize(torch.nn.Module):
    """The tug's Normalize (tug opponent.py:35-44): (x - mean) / std, eps already in std, buffers (1, 61)."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std


def fake_velstand(seed: int = 0) -> torch.nn.Sequential:
    """A VelStand-shaped network: Normalize (std >= eps, as an rsl_rl export's always is), 61-512-256-128-14 ELU."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(1, 61, generator=g) * 0.3
    std = torch.rand(1, 61, generator=g) * 0.8 + 0.0126
    layers = [Normalize(mean, std)]
    dims = (61, 512, 256, 128, 14)
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        lin = torch.nn.Linear(a, b)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(b, a, generator=g) / a ** 0.5)
            lin.bias.copy_(torch.randn(b, generator=g) * 0.1)
        layers.append(lin)
        if i < 3:
            layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()


def state_of(seq: torch.nn.Sequential, width: int = 71, init_std: float = C.INIT_ACTION_STD):
    normalize, *layers = list(seq)
    linears = [(m.weight, m.bias) for m in layers if isinstance(m, torch.nn.Linear)]
    return A.actor_state_from_velstand(normalize.mean, normalize.std, linears, width, init_std)


def obs_like(seq, n: int, width: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    normalize = seq[0]
    x61 = normalize.mean + normalize.std * torch.randn(n, 61, generator=g)
    cam = 5.0 * torch.randn(n, width - 61, generator=g)
    return torch.cat((x61, cam), dim=-1)


# --- widen_with_stats -------------------------------------------------------------------------------------------


def small_state(k: int = 61):
    return {
        "mlp.0.weight": torch.randn(8, k), "mlp.0.bias": torch.randn(8),
        "obs_normalizer._mean": torch.randn(1, k), "obs_normalizer._var": torch.rand(1, k) + 0.1,
        "obs_normalizer._std": torch.rand(1, k) + 0.1, "obs_normalizer.count": torch.tensor(123, dtype=torch.long),
        "distribution.std_param": torch.full((14,), 0.3),
    }


def test_widen_with_stats_zero_columns_and_given_stats():
    s = small_state()
    before = {k: v.clone() for k, v in s.items()}
    mean_new, std_new = C.PERCEPT_V2_NORM_MEAN, C.PERCEPT_V2_NORM_STD
    out = A.widen_with_stats(s, 71, mean_new, std_new)
    assert out["mlp.0.weight"].shape == (8, 71)
    assert torch.equal(out["mlp.0.weight"][:, :61], s["mlp.0.weight"])
    assert bool((out["mlp.0.weight"][:, 61:] == 0).all())
    assert torch.allclose(out["obs_normalizer._mean"][0, 61:], torch.tensor(mean_new))
    assert torch.allclose(out["obs_normalizer._std"][0, 61:], torch.tensor(std_new))
    assert torch.allclose(out["obs_normalizer._var"][0, 61:], torch.tensor(std_new) ** 2)
    assert torch.equal(out["obs_normalizer._mean"][:, :61], s["obs_normalizer._mean"])
    assert out["obs_normalizer.count"] is s["obs_normalizer.count"] and out["mlp.0.bias"] is s["mlp.0.bias"]
    for k, v in before.items():   # the input is not modified
        assert torch.equal(s[k], v), k
    # not widen.py's 0/1/1 padding (the aware1 muting): the stats are the given ones
    assert not torch.allclose(out["obs_normalizer._std"][0, 61:], torch.ones(10))


def test_widen_with_stats_same_width_is_a_copy():
    s = small_state(71)
    out = A.widen_with_stats(s, 71, (), ())
    assert out is not s and all(out[k] is s[k] for k in s)


@pytest.mark.parametrize("width,mean,std,err", [
    (60, (), (), ValueError),                         # narrower: inputs are only added
    (71, (0.0,) * 9, (1.0,) * 9, ValueError),         # stats for 9 of 10 new columns
    (71, (0.0,) * 10, (1.0,) * 9 + (0.005,), ValueError),   # a std below eps
    (71, (0.0,) * 10, (1.0,) * 9 + (float("nan"),), ValueError),
])
def test_widen_with_stats_refuses(width, mean, std, err):
    with pytest.raises(err):
        A.widen_with_stats(small_state(), width, mean, std)


def test_widen_with_stats_needs_a_normalizer():
    s = small_state()
    del s["obs_normalizer._std"]
    with pytest.raises(KeyError, match="obs_normalization"):
        A.widen_with_stats(s, 71, C.PERCEPT_V2_NORM_MEAN, C.PERCEPT_V2_NORM_STD)


# --- actor_state_from_velstand + ActorMean ------------------------------------------------------------------------


@pytest.mark.parametrize("width", [61, 66, 71])
def test_velstand_state_acts_as_velstand(width):
    seq = fake_velstand()
    state = state_of(seq, width)
    x = obs_like(seq, 256, width)
    with torch.no_grad():
        ours = A.ActorMean(state)(x)
        ref = seq(x[:, :61])
    assert float((ours - ref).abs().max()) <= TOL
    # the camera columns change nothing, whatever their values
    x2 = x.clone()
    x2[:, 61:] = -x2[:, 61:] * 3.0
    with torch.no_grad():
        assert float((A.ActorMean(state)(x2) - ref).abs().max()) <= TOL


def test_velstand_state_fields():
    seq = fake_velstand()
    state = state_of(seq, 71, init_std=0.3)
    onnx_std = seq[0].std
    assert torch.allclose(state["obs_normalizer._std"][:, :61], onnx_std - C.NORMALIZER_EPS)
    assert torch.allclose(state["obs_normalizer._var"], state["obs_normalizer._std"] ** 2)
    assert torch.equal(state["obs_normalizer._mean"][:, :61], seq[0].mean)
    assert int(state["obs_normalizer.count"]) == 10 ** 8 and state["obs_normalizer.count"].dtype == torch.long
    assert torch.equal(state["distribution.std_param"], torch.full((14,), 0.3))
    assert sorted(state) == sorted(["obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std",
                                    "obs_normalizer.count", "distribution.std_param"]
                                   + [f"mlp.{i}.{p}" for i in (0, 2, 4, 6) for p in ("weight", "bias")])
    assert state["obs_normalizer._mean"].shape == (1, 71) and state["mlp.0.weight"].shape == (512, 71)
    # copies, not views of the source network
    state["mlp.2.weight"].add_(1.0)
    assert not torch.equal(state["mlp.2.weight"], seq[3].weight)


@pytest.mark.parametrize("width", [60, 72])
def test_velstand_state_width_range(width):
    with pytest.raises(ValueError):
        state_of(fake_velstand(), width)


def test_actor_mean_without_normalizer_and_bad_layers():
    s = {"mlp.0.weight": torch.randn(4, 3), "mlp.0.bias": torch.zeros(4), "mlp.2.weight": torch.randn(2, 4),
         "mlp.2.bias": torch.zeros(2)}
    m = A.ActorMean(s)
    x = torch.randn(5, 3)
    ref = torch.nn.functional.linear(torch.nn.functional.elu(torch.nn.functional.linear(x, s["mlp.0.weight"])),
                                     s["mlp.2.weight"])
    assert torch.allclose(m(x), ref, atol=1e-6)
    assert not any(p.requires_grad for p in m.parameters())
    with pytest.raises(ValueError):
        A.ActorMean({"mlp.1.weight": torch.randn(2, 2), "mlp.1.bias": torch.zeros(2)})


# --- server: rsl_rl and the real VelStand -------------------------------------------------------------------------


def _rsl():
    pytest.importorskip("rsl_rl")
    pytest.importorskip("mjlab")
    from tensordict import TensorDict
    return TensorDict


def _velstand_or_skip():
    pytest.importorskip("microduck_challenges")
    try:
        from duck_sumo.v2.velstand import velstand_path
        velstand_path()
    except FileNotFoundError as e:
        pytest.skip(str(e))


def make_actor(width: int = 71):
    TensorDict = _rsl()
    import mjlab.tasks  # noqa: F401  load order (WP0 note)

    from duck_sumo.env import RL_CFG
    from duck_sumo.v2.actor import SumoV2Actor

    obs = TensorDict({"actor": torch.zeros(2, width), "critic": torch.zeros(2, 9)}, batch_size=[2])
    a = RL_CFG.actor
    dist = dict(a.distribution_cfg)
    actor = SumoV2Actor(obs, {"actor": ["actor"], "critic": ["critic"]}, "actor", 14, hidden_dims=tuple(a.hidden_dims),
                        activation=a.activation, obs_normalization=a.obs_normalization, distribution_cfg=dist)
    assert dist == dict(a.distribution_cfg)   # the cfg's dict is not consumed (MLPModel pops class_name)
    return actor, TensorDict


@pytest.mark.parametrize("width", [71, 61])
def test_sumo_v2_actor_is_velstand_at_it0(width):
    _rsl()
    _velstand_or_skip()
    from duck_sumo.v2.velstand import load_velstand

    actor, TensorDict = make_actor(width)
    seq = load_velstand("cpu")
    x = obs_like(seq, 256, width) if width > 61 else obs_like(seq, 256, 62)[:, :61]
    with torch.no_grad():
        ours = actor(TensorDict({"actor": x}, batch_size=[256]))
        ref = seq(x[:, :61])
    assert float((ours - ref).abs().max()) <= TOL
    std = actor.distribution.std_param.detach()
    assert torch.allclose(std, torch.full_like(std, C.INIT_ACTION_STD))
    with torch.no_grad():   # ActorMean on the live state dict is the same forward
        assert float((A.ActorMean(actor.state_dict())(x) - ours).abs().max()) <= 1e-6


def test_sumo_v2_actor_init_std_switch(monkeypatch):
    """SUMO_V2_X_INIT_STD (stalling-fix round 2) sets the fresh learner's std; the mean actions stay VelStand's."""
    _rsl()
    _velstand_or_skip()
    monkeypatch.setenv("SUMO_V2_X_INIT_STD", "0.15")
    actor, _ = make_actor()
    std = actor.distribution.std_param.detach()
    assert torch.allclose(std, torch.full_like(std, 0.15))
    monkeypatch.delenv("SUMO_V2_X_INIT_STD")
    plain, _ = make_actor()
    assert torch.allclose(plain.distribution.std_param.detach(), torch.full_like(std, C.INIT_ACTION_STD))
    for (name, a), (_, b) in zip(actor.state_dict().items(), plain.state_dict().items()):
        if not name.endswith("std_param"):
            assert torch.equal(a, b), name


def test_sumo_v2_actor_normalizer_is_frozen():
    _rsl()
    _velstand_or_skip()
    actor, TensorDict = make_actor()
    actor.train()
    before = {k: v.clone() for k, v in actor.obs_normalizer.state_dict().items()}
    actor.update_normalization(TensorDict({"actor": 7.0 * torch.randn(64, 71)}, batch_size=[64]))
    after = actor.obs_normalizer.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert torch.allclose(after["_mean"][0, 61:], torch.tensor(C.PERCEPT_V2_NORM_MEAN))
    assert torch.allclose(after["_std"][0, 61:], torch.tensor(C.PERCEPT_V2_NORM_STD))
    assert bool((actor.mlp[0].weight[:, 61:] == 0).all())


def test_velstand_actor_state_matches_the_model_keys():
    _rsl()
    _velstand_or_skip()
    from duck_sumo.v2.actor import velstand_actor_state

    actor, _ = make_actor()
    state = velstand_actor_state(71)
    assert sorted(state) == sorted(actor.state_dict())
    for k, v in actor.state_dict().items():
        assert v.shape == state[k].shape and v.dtype == state[k].dtype, k


def test_class_path_resolves():
    _rsl()
    from rsl_rl.utils import resolve_callable

    from duck_sumo.v2.actor import SumoV2Actor
    assert resolve_callable("duck_sumo.v2.actor:SumoV2Actor") is SumoV2Actor
