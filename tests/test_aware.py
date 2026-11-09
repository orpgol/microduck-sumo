"""The aware fighter's warm start and the widened opponent pool (duck_sumo/widen.py).

    python -m pytest -q tests/test_aware.py        # from the repo root, server or laptop

The core is pure torch (duck_sumo.widen and duck_sumo.constants import nothing else), so it runs with
plain pytest anywhere (python 3.9 + torch 2.5 on a laptop). It re-implements the two forwards the
widening must preserve, rsl_rl's MLPModel (EmpiricalNormalization eps 1e-2, Linear/ELU at mlp.0..6)
and SlotPool.act, from the server sources (rsl_rl 5.0.1, duck_sumo/opponent.py).
The last section runs the same checks on the real classes (rsl_rl's MLPModel, SlotPool, AwareActor)
and skips where they cannot be imported (rsl_rl / mjlab / microduck_challenges not installed).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duck_sumo.constants import ACT_DIM, HIDDEN_DIMS, MAX_ACTION_STD, OBS_DIM, PERCEPT_DIM, POOL_SIZE  # noqa: E402
from duck_sumo.widen import (  # noqa: E402
    PAD_MEAN,
    PAD_STD,
    PAD_VAR,
    can_widen,
    pad_last_dim,
    widen_actor_state_dict,
    widen_input,
    widen_pool_state,
)

WIDE = OBS_DIM + PERCEPT_DIM          # 69, the aware actor's input
TOL = 1e-5                            # = smoke.py's PARITY_TOL
NORMALIZER_EPS = 1e-2                 # rsl_rl EmpiricalNormalization's default eps
CHECKPOINT_COUNT = 2000 * 24 * 2048   # a long run's normalizer count, kept by the warm start
ABOVE_CAP_STD = 0.8                   # a checkpoint std above MAX_ACTION_STD: the warm start clamps it
N_OBS = 256
# Values the 8 extra inputs may take: none of them may change the action (finite values: the percept
# is always finite).
EXTRAS = {
    "zeros": lambda n, g: torch.zeros(n, PERCEPT_DIM),
    "unit": lambda n, g: torch.randn(n, PERCEPT_DIM, generator=g),
    "large": lambda n, g: 1e3 * torch.randn(n, PERCEPT_DIM, generator=g),
    "constant": lambda n, g: torch.full((n, PERCEPT_DIM), -7.5),
}


# --- Stand-ins built from the server sources --------------------------------------------------------


def actor_state(width: int, seed: int) -> dict:
    """An rsl_rl 5 actor_state_dict (MLPModel, hidden 512-256-128 ELU, normalizer, scalar-std
    Gaussian) with random weights and non-trivial normalizer statistics."""
    g = torch.Generator().manual_seed(seed)
    dims = (width, *HIDDEN_DIMS, ACT_DIM)
    state = {}
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        state[f"mlp.{2 * i}.weight"] = torch.randn(d_out, d_in, generator=g) / d_in**0.5
        state[f"mlp.{2 * i}.bias"] = 0.1 * torch.randn(d_out, generator=g)
    std = torch.rand(1, width, generator=g) * 1.8 + 0.2
    state["obs_normalizer._mean"] = torch.randn(1, width, generator=g)
    state["obs_normalizer._var"] = std**2
    state["obs_normalizer._std"] = std
    state["obs_normalizer.count"] = torch.tensor(CHECKPOINT_COUNT)
    state["distribution.std_param"] = torch.full((ACT_DIM,), ABOVE_CAP_STD)
    return state


def actor_forward(state: dict, x: torch.Tensor) -> torch.Tensor:
    """rsl_rl MLPModel's deterministic output: (x - _mean) / (_std + eps), then Linear/ELU x3, Linear."""
    h = (x - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + NORMALIZER_EPS)
    n_layers = len(HIDDEN_DIMS) + 1
    for i in range(n_layers):
        h = F.linear(h, state[f"mlp.{2 * i}.weight"], state[f"mlp.{2 * i}.bias"])
        if i < n_layers - 1:
            h = F.elu(h)
    return h


def pool_state(width: int, seed: int, slots: int = POOL_SIZE) -> dict:
    """A SlotPool.state_dict() (opponent.py) with random slots; std carries the eps (> 0)."""
    g = torch.Generator().manual_seed(seed)
    dims = (width, *HIDDEN_DIMS, ACT_DIM)
    return {
        "version": 1,
        "dims": list(dims),
        "W": [torch.randn(slots, o, i, generator=g) / i**0.5 for i, o in zip(dims[:-1], dims[1:])],
        "b": [0.1 * torch.randn(slots, o, generator=g) for o in dims[1:]],
        "mean": torch.randn(slots, width, generator=g),
        "std": torch.rand(slots, width, generator=g) + 0.3,
        "slot_iter": torch.arange(slots, dtype=torch.long) * 50 - 1,
        "slot_filled": torch.ones(slots, dtype=torch.bool),
        "names": [f"s{s}" for s in range(slots)],
        "age": list(range(slots)),
        "clock": slots,
    }


def pool_forward(state: dict, obs: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    """SlotPool.act: every slot on every env ((x - mean) / std, then baddbmm/ELU), row slot[e] kept."""
    x = (obs.unsqueeze(0) - state["mean"].unsqueeze(1)) / state["std"].unsqueeze(1)
    last = len(state["W"]) - 1
    for l, (w, b) in enumerate(zip(state["W"], state["b"])):
        x = torch.baddbmm(b.unsqueeze(1), x, w.transpose(1, 2))
        if l < last:
            x = F.elu(x)
    return x.gather(0, slot.view(1, -1, 1).expand(1, -1, x.shape[-1])).squeeze(0)


def base_obs(state: dict, n: int, g: torch.Generator) -> torch.Tensor:
    """61 numbers at the checkpoint's own scale (mean + std * noise)."""
    mean = state["obs_normalizer._mean"][0, :OBS_DIM]
    std = state["obs_normalizer._std"][0, :OBS_DIM]
    return mean + std * torch.randn(n, OBS_DIM, generator=g)


# --- pad_last_dim / widen_input ---------------------------------------------------------------------


def test_pad_last_dim_pads_returns_as_is_and_refuses_narrowing():
    t = torch.arange(6.0).reshape(2, 3)
    padded = pad_last_dim(t, 5, -1.0)
    assert padded.shape == (2, 5)
    assert torch.equal(padded[:, :3], t) and (padded[:, 3:] == -1.0).all()
    assert pad_last_dim(t, 3, 0.0) is t  # already that wide: the very same tensor, no copy
    with pytest.raises(ValueError):
        pad_last_dim(t, 2, 0.0)


def test_widen_input_values_and_pool_shapes():
    w, mean, std = torch.randn(4, 512, OBS_DIM), torch.randn(4, OBS_DIM), torch.rand(4, OBS_DIM) + 0.5
    w2, mean2, std2 = widen_input(w, mean, std, WIDE)
    assert w2.shape == (4, 512, WIDE) and mean2.shape == std2.shape == (4, WIDE)
    assert torch.equal(w2[..., :OBS_DIM], w) and (w2[..., OBS_DIM:] == 0).all()
    assert torch.equal(mean2[:, :OBS_DIM], mean) and (mean2[:, OBS_DIM:] == PAD_MEAN).all()
    assert torch.equal(std2[:, :OBS_DIM], std) and (std2[:, OBS_DIM:] == PAD_STD).all()
    same = widen_input(w, mean, std, OBS_DIM)
    assert all(a is b for a, b in zip(same, (w, mean, std)))


def test_can_widen():
    base = (OBS_DIM, *HIDDEN_DIMS, ACT_DIM)
    wide = (WIDE, *HIDDEN_DIMS, ACT_DIM)
    assert can_widen(base, wide) and can_widen(wide, wide) and can_widen(base, base)
    assert not can_widen(wide, base)                                      # never cut inputs off
    assert not can_widen((OBS_DIM, 256, 256, 128, ACT_DIM), wide)         # another hidden size
    assert not can_widen((OBS_DIM, *HIDDEN_DIMS, ACT_DIM + 1), wide)      # another action size
    assert not can_widen((OBS_DIM, 512, 256, ACT_DIM), wide)              # another depth


# --- The aware actor's warm start (widen_actor_state_dict) -------------------------------------------


@pytest.mark.parametrize("extra", sorted(EXTRAS))
def test_widened_actor_acts_as_the_61_input_actor(extra):
    """The 69-input actor at iteration 0 equals the 61-input checkpoint for any percept values."""
    narrow = actor_state(OBS_DIM, seed=0)
    wide = widen_actor_state_dict(narrow, WIDE, MAX_ACTION_STD)
    g = torch.Generator().manual_seed(1)
    x61 = base_obs(narrow, N_OBS, g)
    x69 = torch.cat((x61, EXTRAS[extra](N_OBS, g)), dim=-1)
    want, got = actor_forward(narrow, x61), actor_forward(wide, x69)
    assert got.shape == (N_OBS, ACT_DIM)
    assert torch.allclose(got, want, atol=TOL, rtol=TOL), float((got - want).abs().max())


def test_widened_actor_differs_once_the_new_columns_grow():
    """The new columns are live weights (PPO trains them), not a mask: non-zero ones change the action."""
    wide = widen_actor_state_dict(actor_state(OBS_DIM, seed=0), WIDE, MAX_ACTION_STD)
    wide["mlp.0.weight"] = wide["mlp.0.weight"].clone()
    wide["mlp.0.weight"][:, OBS_DIM:] = 0.1
    g = torch.Generator().manual_seed(2)
    x = torch.cat((base_obs(wide, N_OBS, g), torch.ones(N_OBS, PERCEPT_DIM)), dim=-1)
    x_zero = torch.cat((x[:, :OBS_DIM], torch.zeros(N_OBS, PERCEPT_DIM)), dim=-1)
    assert (actor_forward(wide, x) - actor_forward(wide, x_zero)).abs().max() > TOL


def test_warm_start_normalizer_and_std_values():
    narrow = actor_state(OBS_DIM, seed=3)
    snapshot = {k: v.clone() for k, v in narrow.items()}
    wide = widen_actor_state_dict(narrow, WIDE, MAX_ACTION_STD)

    assert wide["mlp.0.weight"].shape == (HIDDEN_DIMS[0], WIDE)
    assert torch.equal(wide["mlp.0.weight"][:, :OBS_DIM], narrow["mlp.0.weight"])
    assert (wide["mlp.0.weight"][:, OBS_DIM:] == 0).all()
    for key, pad in (("_mean", PAD_MEAN), ("_var", PAD_VAR), ("_std", PAD_STD)):
        t = wide[f"obs_normalizer.{key}"]
        assert t.shape == (1, WIDE)
        assert torch.equal(t[:, :OBS_DIM], narrow[f"obs_normalizer.{key}"])  # the 61 keep their statistics
        assert (t[:, OBS_DIM:] == pad).all()
    assert int(wide["obs_normalizer.count"]) == CHECKPOINT_COUNT  # count kept
    assert torch.allclose(wide["distribution.std_param"], torch.full((ACT_DIM,), MAX_ACTION_STD))  # clamped
    for i in (1, 2, 3):  # deeper layers untouched
        assert wide[f"mlp.{2 * i}.weight"] is narrow[f"mlp.{2 * i}.weight"]
    assert all(torch.equal(narrow[k], snapshot[k]) for k in snapshot)  # the input dict is not modified
    assert set(wide) == set(narrow)


def test_std_below_the_cap_is_copied_and_no_cap_leaves_it():
    narrow = actor_state(OBS_DIM, seed=4)
    narrow["distribution.std_param"] = torch.linspace(0.1, 0.45, ACT_DIM)
    assert torch.equal(widen_actor_state_dict(narrow, WIDE, MAX_ACTION_STD)["distribution.std_param"],
                       narrow["distribution.std_param"])
    narrow["distribution.std_param"] = torch.full((ACT_DIM,), ABOVE_CAP_STD)
    assert torch.equal(widen_actor_state_dict(narrow, WIDE)["distribution.std_param"], narrow["distribution.std_param"])


def test_full_width_checkpoint_loads_as_is_and_wider_is_refused():
    wide_ckpt = actor_state(WIDE, seed=5)  # e.g. restarting from an earlier aware run
    again = widen_actor_state_dict(wide_ckpt, WIDE, MAX_ACTION_STD)
    assert again["mlp.0.weight"] is wide_ckpt["mlp.0.weight"]
    with pytest.raises(ValueError):
        widen_actor_state_dict(wide_ckpt, OBS_DIM, MAX_ACTION_STD)
    with pytest.raises(KeyError):
        widen_actor_state_dict({"actor.0.weight": torch.zeros(1, 1)}, WIDE)


# --- The pool file (widen_pool_state) ----------------------------------------------------------------


def test_pool_file_widening_round_trip(tmp_path):
    """A 61-wide pool_it*.pt, saved and reloaded as SumoRunner/SumoOpponentAction do, widened to 69:
    every slot acts on the first 61 numbers exactly as before, whatever the percept."""
    narrow = pool_state(OBS_DIM, seed=6)
    path = tmp_path / "pool_it2000.pt"
    torch.save(narrow, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)  # opponent.load_pool's call
    wide = widen_pool_state(loaded, (WIDE, *HIDDEN_DIMS, ACT_DIM))

    assert wide["dims"] == [WIDE, *HIDDEN_DIMS, ACT_DIM]
    assert wide["W"][0].shape == (POOL_SIZE, HIDDEN_DIMS[0], WIDE)
    assert wide["mean"].shape == wide["std"].shape == (POOL_SIZE, WIDE)
    assert (wide["W"][0][..., OBS_DIM:] == 0).all() and (wide["mean"][:, OBS_DIM:] == PAD_MEAN).all()
    assert (wide["std"][:, OBS_DIM:] == PAD_STD).all()
    for key in ("b", "slot_iter", "slot_filled", "names", "age", "clock", "version"):
        assert wide[key] is loaded[key]
    assert all(a is b for a, b in zip(wide["W"][1:], loaded["W"][1:]))

    g = torch.Generator().manual_seed(7)
    x61 = 2.0 * torch.randn(N_OBS, OBS_DIM, generator=g)
    slot = torch.randint(0, POOL_SIZE, (N_OBS,), generator=g)
    want = pool_forward(narrow, x61, slot)
    for extra in sorted(EXTRAS):
        x69 = torch.cat((x61, EXTRAS[extra](N_OBS, g)), dim=-1)
        got = pool_forward(wide, x69, slot)
        assert torch.allclose(got, want, atol=TOL, rtol=TOL), (extra, float((got - want).abs().max()))

    # The widened state saves and loads again (what a 69-wide pool_it*.pt holds).
    torch.save(wide, tmp_path / "pool_wide.pt")
    back = torch.load(tmp_path / "pool_wide.pt", map_location="cpu", weights_only=True)
    assert widen_pool_state(back, back["dims"]) is back  # already the pool's width: the same dict
    assert torch.equal(pool_forward(back, torch.cat((x61, torch.zeros(N_OBS, PERCEPT_DIM)), -1), slot),
                       pool_forward(wide, torch.cat((x61, torch.zeros(N_OBS, PERCEPT_DIM)), -1), slot))


def test_pool_file_refusals():
    wide = pool_state(WIDE, seed=8, slots=3)
    with pytest.raises(ValueError):
        widen_pool_state(wide, (OBS_DIM, *HIDDEN_DIMS, ACT_DIM))  # a 69-wide file into a 61-wide pool
    with pytest.raises(ValueError):
        widen_pool_state(pool_state(OBS_DIM, seed=9, slots=3), (WIDE, 256, 256, 128, ACT_DIM))


# --- The real classes (server only: skipped where rsl_rl / mjlab are missing) -------------------------


def _mlp_model(width: int):
    """rsl_rl's MLPModel as the learner's actor (Gaussian, scalar std, normalizer on)."""
    models = pytest.importorskip("rsl_rl.models")
    TensorDict = pytest.importorskip("tensordict").TensorDict
    obs = TensorDict({"actor": torch.zeros(2, width)}, batch_size=[2])
    return models.MLPModel(
        obs, {"actor": ["actor"]}, "actor", ACT_DIM, hidden_dims=HIDDEN_DIMS, activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )


def _run(model, x: torch.Tensor) -> torch.Tensor:
    TensorDict = pytest.importorskip("tensordict").TensorDict
    with torch.no_grad():
        return model(TensorDict({"actor": x}, batch_size=[x.shape[0]]))


def test_rsl_rl_mlpmodel_takes_the_widened_state_strictly():
    narrow = _mlp_model(OBS_DIM)
    narrow.load_state_dict(actor_state(OBS_DIM, seed=10))
    wide = _mlp_model(WIDE)
    wide.load_state_dict(widen_actor_state_dict(narrow.state_dict(), WIDE, MAX_ACTION_STD))  # strict
    narrow.eval(), wide.eval()
    g = torch.Generator().manual_seed(11)
    x61 = base_obs(actor_state(OBS_DIM, seed=10), N_OBS, g)
    x69 = torch.cat((x61, EXTRAS["large"](N_OBS, g)), dim=-1)
    assert torch.allclose(_run(wide, x69), _run(narrow, x61), atol=TOL, rtol=TOL)
    assert float(wide.distribution.std_param.max()) <= MAX_ACTION_STD


def test_slot_pool_widens_actors_and_files():
    opp = pytest.importorskip("duck_sumo.opponent")
    narrow = _mlp_model(OBS_DIM)
    narrow.load_state_dict(actor_state(OBS_DIM, seed=12))
    wide_model = _mlp_model(WIDE)
    wide_model.load_state_dict(actor_state(WIDE, seed=13))
    narrow.eval(), wide_model.eval()

    def pool(width: int):
        return opp.SlotPool(POOL_SIZE, "cpu", torch.zeros(POOL_SIZE, dtype=torch.long),
                            torch.zeros(POOL_SIZE, dtype=torch.bool), obs_dim=width)

    g = torch.Generator().manual_seed(14)
    x61 = base_obs(actor_state(OBS_DIM, seed=12), N_OBS, g)
    x69 = torch.cat((x61, EXTRAS["large"](N_OBS, g)), dim=-1)
    every = torch.full((N_OBS,), 2, dtype=torch.long)

    p69 = pool(WIDE)
    p69.load_mlp_model(2, narrow, 0, "r4")                  # a 61-input snapshot in a 69-wide pool
    assert torch.allclose(p69.act(x69, every), _run(narrow, x61), atol=TOL, rtol=TOL)
    p69.push(wide_model, 50)                                # a 69-input aware snapshot
    s = int((p69.slot_iter == 50).nonzero()[0])
    assert torch.allclose(p69.act(x69, torch.full((N_OBS,), s, dtype=torch.long)), _run(wide_model, x69),
                          atol=TOL, rtol=TOL)
    with pytest.raises(ValueError):
        pool(OBS_DIM).load_mlp_model(2, wide_model, 0, "too wide")

    p61 = pool(OBS_DIM)
    p61.load_mlp_model(2, narrow, 0, "r4")
    p69b = pool(WIDE)
    p69b.load_state_dict(p61.state_dict())                  # a base-task pool file into a perception pool
    assert p69b.dims[0] == WIDE and p69b.state_dict()["dims"][0] == WIDE
    assert torch.allclose(p69b.act(x69, every), p61.act(x61, every), atol=TOL, rtol=TOL)
    with pytest.raises(ValueError):
        pool(OBS_DIM).load_state_dict(p69.state_dict())     # a perception pool file into a base pool


def test_aware_actor_warm_start(tmp_path, monkeypatch):
    aware = pytest.importorskip("duck_sumo.aware")
    TensorDict = pytest.importorskip("tensordict").TensorDict
    narrow = _mlp_model(OBS_DIM)
    narrow.load_state_dict(actor_state(OBS_DIM, seed=15))
    narrow.eval()
    ckpt = tmp_path / "model_2000.pt"
    torch.save({"actor_state_dict": narrow.state_dict(), "iter": 2000, "infos": {}}, ckpt)
    monkeypatch.setattr(aware, "AWARE_INIT_CHECKPOINT", str(ckpt))
    dist = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
    obs = TensorDict({"actor": torch.zeros(2, WIDE)}, batch_size=[2])
    actor = aware.AwareActor(obs, {"actor": ["actor"]}, "actor", ACT_DIM, hidden_dims=HIDDEN_DIMS,
                             activation="elu", obs_normalization=True, distribution_cfg=dist)
    assert dist["class_name"] == "GaussianDistribution"  # the caller's dict is not consumed
    actor.eval()
    g = torch.Generator().manual_seed(16)
    x61 = base_obs(actor_state(OBS_DIM, seed=15), N_OBS, g)
    x69 = torch.cat((x61, EXTRAS["unit"](N_OBS, g)), dim=-1)
    assert torch.allclose(_run(actor, x69), _run(narrow, x61), atol=TOL, rtol=TOL)
    assert int(actor.obs_normalizer.count) == int(narrow.obs_normalizer.count)
    assert float(actor.distribution.std_param.max()) <= MAX_ACTION_STD

    monkeypatch.setattr(aware, "AWARE_INIT_CHECKPOINT", str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        aware.AwareActor(obs, {"actor": ["actor"]}, "actor", ACT_DIM, hidden_dims=HIDDEN_DIMS,
                         activation="elu", obs_normalization=True, distribution_cfg=dist)
