"""SlotPool unit tests: CPU only, no env. On the server, from the repo root:
    PYTHONPATH=$PWD python -m pytest -q tests/test_pool.py
Skips where mjlab / microduck_challenges are not installed (importing duck_sumo.opponent imports the
tug's opponent module, which registers every challenge task: a few seconds).
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("microduck_challenges.tug_of_war.opponent")
TensorDict = pytest.importorskip("tensordict").TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microduck_challenges.sock_heist_6m.walker import WALKER  # noqa: E402
from microduck_challenges.tug_of_war.opponent import Normalize, load_actor  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402

from duck_sumo import opponent as opp  # noqa: E402
from duck_sumo.constants import (  # noqa: E402
    ACT_DIM,
    HIDDEN_DIMS,
    OBS_DIM,
    POOL_SIZE,
    RING_SLOTS,
    SLOT_ANCHOR_MINE,
    SLOT_ANCHOR_WALKER,
    SLOT_PROBS,
)

TOL = 1e-5


def make_pool(num_slots: int = POOL_SIZE) -> "opp.SlotPool":
    """A pool on fresh stand-ins for env._sumo.slot_iter / slot_filled."""
    return opp.SlotPool(
        num_slots, "cpu", torch.zeros(num_slots, dtype=torch.long), torch.zeros(num_slots, dtype=torch.bool)
    )


def make_model(seed: int, output_dim: int = ACT_DIM) -> MLPModel:
    """An rsl_rl actor as the learner's (61 -> 512/256/128 ELU -> 14, normalizer on) with random
    weights and non-trivial normalizer statistics. No distribution: forward() is the deterministic mean."""
    torch.manual_seed(seed)
    obs = TensorDict({"actor": torch.zeros(2, OBS_DIM)}, batch_size=[2])
    model = MLPModel(
        obs, {"actor": ["actor"]}, "actor", output_dim, hidden_dims=HIDDEN_DIMS, activation="elu", obs_normalization=True
    )
    with torch.no_grad():
        std = torch.rand(1, OBS_DIM) * 1.8 + 0.2
        model.obs_normalizer._mean.copy_(torch.randn(1, OBS_DIM))
        model.obs_normalizer._std.copy_(std)
        model.obs_normalizer._var.copy_(std**2)
    return model.eval()


def model_out(model: MLPModel, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(TensorDict({"actor": x}, batch_size=[x.shape[0]]))


def make_sequential(seed: int) -> torch.nn.Sequential:
    """What load_actor() returns: Normalize (eps folded into std), Linear/ELU x3, Linear."""
    torch.manual_seed(seed)
    dims = (OBS_DIM, *HIDDEN_DIMS, ACT_DIM)
    modules: list[torch.nn.Module] = [Normalize(torch.randn(OBS_DIM), torch.rand(OBS_DIM) + 0.3)]
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        modules.append(torch.nn.Linear(d_in, d_out))
        if i < len(dims) - 2:
            modules.append(torch.nn.ELU())
    return torch.nn.Sequential(*modules).eval()


def obs_batch(n: int = 64, seed: int = 123) -> torch.Tensor:
    return torch.randn(n, OBS_DIM, generator=torch.Generator().manual_seed(seed)) * 2.0


# --- construction --------------------------------------------------------------------------------


def test_fresh_pool_is_empty_and_owns_the_state_tensors():
    slot_iter, slot_filled = torch.zeros(POOL_SIZE, dtype=torch.long), torch.ones(POOL_SIZE, dtype=torch.bool)
    pool = opp.SlotPool(POOL_SIZE, "cpu", slot_iter, slot_filled)
    assert pool.slot_iter is slot_iter and pool.slot_filled is slot_filled
    assert (slot_iter == opp.SLOT_ITER_EMPTY).all() and not slot_filled.any()
    assert [tuple(w.shape) for w in pool.W] == [(POOL_SIZE, 512, 61), (POOL_SIZE, 256, 512), (POOL_SIZE, 128, 256), (POOL_SIZE, 14, 128)]
    assert pool.ring == RING_SLOTS
    assert torch.isfinite(pool.act(obs_batch(), torch.zeros(64, dtype=torch.long))).all()  # empty rows stay finite


# --- forward parity ------------------------------------------------------------------------------


def test_snapshot_acts_as_the_live_actor():
    model, pool, x = make_model(0), make_pool(), obs_batch()
    pool.load_mlp_model(3, model, 7, "snap_it7")
    got = pool.act(x, torch.full((x.shape[0],), 3, dtype=torch.long))
    assert torch.allclose(got, model_out(model, x), atol=TOL, rtol=TOL)
    assert pool.slot_iter[3] == 7 and bool(pool.slot_filled[3]) and pool.names[3] == "snap_it7"


def test_each_env_gets_its_own_slot():
    models = {0: make_model(1), 2: make_model(2), 5: make_model(3)}
    pool, x = make_pool(), obs_batch(96)
    for slot, model in models.items():
        pool.load_mlp_model(slot, model, slot, f"m{slot}")
    choice = torch.tensor(list(models))[torch.randint(0, 3, (x.shape[0],), generator=torch.Generator().manual_seed(5))]
    got = pool.act(x, choice)
    for slot, model in models.items():
        rows = choice == slot
        assert rows.any()
        assert torch.allclose(got[rows], model_out(model, x[rows]), atol=TOL, rtol=TOL)


def test_load_sequential_matches_the_sequential():
    seq, pool, x = make_sequential(4), make_pool(), obs_batch()
    pool.load_sequential(SLOT_ANCHOR_MINE, seq, opp.SLOT_ITER_SEED, "anchor_mine:test")
    got = pool.act(x, torch.full((x.shape[0],), SLOT_ANCHOR_MINE, dtype=torch.long))
    with torch.no_grad():
        assert torch.allclose(got, seq(x), atol=TOL, rtol=TOL)


@pytest.mark.skipif(not WALKER.is_file(), reason="walker.onnx not installed")
def test_walker_onnx_parity():
    seq, pool, x = load_actor(WALKER), make_pool(), obs_batch()
    pool.load_sequential(SLOT_ANCHOR_WALKER, seq, opp.SLOT_ITER_SEED, "anchor_walker")
    got = pool.act(x, torch.zeros(x.shape[0], dtype=torch.long))
    with torch.no_grad():
        assert torch.allclose(got, seq(x), atol=TOL, rtol=TOL)


def test_refused_network_leaves_the_slot_untouched():
    pool = make_pool()
    with pytest.raises(ValueError):
        pool.load_mlp_model(4, make_model(0, output_dim=12), 0, "wrong")
    bad = make_sequential(0)
    bad[2] = torch.nn.ReLU()
    with pytest.raises(ValueError):
        pool.load_sequential(4, bad, 0, "relu")
    assert not bool(pool.slot_filled[4]) and pool.slot_iter[4] == opp.SLOT_ITER_EMPTY
    assert (pool.W[0][4] == 0).all()


# --- ring ----------------------------------------------------------------------------------------


def test_push_fills_the_ring_then_overwrites_the_oldest():
    pool, model = make_pool(), make_model(0)
    seed = make_sequential(9)
    for slot in (SLOT_ANCHOR_WALKER, SLOT_ANCHOR_MINE, RING_SLOTS[0]):
        pool.load_sequential(slot, seed, opp.SLOT_ITER_SEED, f"seed{slot}")
    pushed = [pool.push(model, it) for it in range(0, 350, 50)]
    # 3..7 take 0..200, then the walker seed (iter -1) in slot 2 goes first, then the oldest snapshot.
    assert pushed == [3, 4, 5, 6, 7, 2, 3]
    assert pool.slot_iter.tolist() == [-1, -1, 250, 300, 50, 100, 150, 200]
    assert pool.names[3] == "snap_it300" and pool.names[0] == "seed0"


def test_push_of_the_same_iteration_reuses_its_slot():
    pool = make_pool()
    first = pool.push(make_model(0), 100)
    again = pool.push(make_model(1), 100)
    assert first == again == RING_SLOTS[0]
    assert int(pool.slot_filled.sum()) == 1
    x = obs_batch()
    assert torch.allclose(pool.act(x, torch.full((64,), first, dtype=torch.long)), model_out(make_model(1), x), atol=TOL, rtol=TOL)


def test_warm_start_overwrites_by_write_order_not_iteration():
    """MICRODUCK_WARM_START restarts the iteration at 0 under a restored pool holding 650..900: every new
    push must take the oldest write, so the old run's snapshots leave in 6 pushes, oldest first."""
    src, model = make_pool(), make_model(0)
    seed = make_sequential(9)
    for slot in (SLOT_ANCHOR_WALKER, SLOT_ANCHOR_MINE, RING_SLOTS[0]):
        src.load_sequential(slot, seed, opp.SLOT_ITER_SEED, f"seed{slot}")
    for it in range(0, 950, 50):  # a long source run: the ring ends as 650..900 (900 the newest write)
        src.push(model, it)
    assert sorted(src.slot_iter[list(RING_SLOTS)].tolist()) == list(range(650, 950, 50))

    pool = make_pool()
    pool.load_state_dict(src.state_dict())  # what SumoRunner.load restores with the warm-start checkpoint
    oldest_first = sorted(RING_SLOTS, key=lambda s: int(pool.slot_iter[s]))
    pushed = [pool.push(model, it) for it in range(0, 300, 50)]
    assert pushed == oldest_first  # 650's slot first ... 900's last, never the fresh 0 again
    assert sorted(pool.slot_iter[list(RING_SLOTS)].tolist()) == list(range(0, 300, 50))
    assert pool.push(model, 250) == pushed[-1]  # the re-save of the newest write reuses its slot


def test_same_iteration_in_an_older_slot_is_not_a_resave():
    pool, model = make_pool(), make_model(0)
    first = pool.push(model, 0)
    pool.push(model, 50)
    assert pool.push(model, 0) != first  # 0 is not the newest write: a new snapshot, not a re-save


def test_age_survives_the_pool_file_and_old_files_fall_back_to_iterations():
    a, model = make_pool(), make_model(0)
    for it in (0, 50, 100):
        a.push(model, it)
    b = make_pool()
    b.load_state_dict(a.state_dict())
    assert b.age == a.age and b._clock == a._clock
    old = {k: v for k, v in a.state_dict().items() if k not in ("age", "clock")}
    c = make_pool()
    c.load_state_dict(old)
    assert c.age == c.slot_iter.tolist() and c._clock == 101


# --- sampling ------------------------------------------------------------------------------------


def _freq(slots: torch.Tensor) -> list[float]:
    return (torch.bincount(slots, minlength=POOL_SIZE).float() / slots.numel()).tolist()


def test_sample_follows_slot_probs_over_filled_slots():
    pool, seq = make_pool(), make_sequential(0)
    for slot in (SLOT_ANCHOR_WALKER, SLOT_ANCHOR_MINE, RING_SLOTS[0]):
        pool.load_sequential(slot, seq, opp.SLOT_ITER_SEED, "s")
    torch.manual_seed(0)
    f = _freq(pool.sample(200_000))
    assert abs(f[SLOT_ANCHOR_WALKER] - SLOT_PROBS[0]) < 0.01
    assert abs(f[SLOT_ANCHOR_MINE] - SLOT_PROBS[1]) < 0.01
    assert abs(f[RING_SLOTS[0]] - SLOT_PROBS[2]) < 0.01
    assert sum(f[s] for s in RING_SLOTS[1:]) == 0.0  # empty slots are never drawn

    for slot in RING_SLOTS[1:]:
        pool.load_sequential(slot, seq, slot, "s")
    f = _freq(pool.sample(200_000))
    for slot in RING_SLOTS:
        assert abs(f[slot] - SLOT_PROBS[2] / len(RING_SLOTS)) < 0.01


def test_sample_renormalises_without_an_anchor():
    pool, seq = make_pool(), make_sequential(0)
    for slot in (SLOT_ANCHOR_WALKER, RING_SLOTS[0], RING_SLOTS[1]):
        pool.load_sequential(slot, seq, 0, "s")
    torch.manual_seed(1)
    f = _freq(pool.sample(200_000))
    assert f[SLOT_ANCHOR_MINE] == 0.0
    total = SLOT_PROBS[0] + SLOT_PROBS[2]
    assert abs(f[SLOT_ANCHOR_WALKER] - SLOT_PROBS[0] / total) < 0.01
    assert abs(f[RING_SLOTS[0]] - SLOT_PROBS[2] / total / 2) < 0.01
    assert pool.sample(0).shape == (0,)


# --- persistence and modes -----------------------------------------------------------------------


def test_state_dict_round_trip(tmp_path):
    a = make_pool()
    a.load_sequential(SLOT_ANCHOR_WALKER, make_sequential(0), opp.SLOT_ITER_SEED, "anchor_walker")
    a.push(make_model(1), 0)
    a.push(make_model(2), 50)
    path = tmp_path / "pool_it50.pt"
    torch.save(a.state_dict(), path)

    b = make_pool()
    slot_iter = b.slot_iter
    b.load_state_dict(torch.load(path, weights_only=True))
    assert b.slot_iter is slot_iter  # restored in place: env._sumo keeps its tensor
    assert b.table() == a.table()
    x, slots = obs_batch(), torch.tensor([0, 2, 3] * 21 + [0])
    assert torch.equal(a.act(x, slots), b.act(x, slots))

    with pytest.raises(ValueError):
        make_pool(POOL_SIZE - 1).load_state_dict(a.state_dict())


def test_writes_and_forward_inside_inference_mode():
    pool, x = make_pool(), obs_batch()
    with torch.inference_mode():  # a viewer reload / the rollout
        slot = pool.push(make_model(0), 0)
        out = pool.act(x, torch.full((64,), slot, dtype=torch.long))
    slot2 = pool.push(make_model(1), 50)  # and again outside: no "inplace update to inference tensor"
    assert slot2 != slot and torch.isfinite(out).all()


def test_table_rows():
    pool = make_pool()
    pool.push(make_model(0), 0)
    rows = pool.table()
    assert len(rows) == POOL_SIZE
    assert rows[RING_SLOTS[0]] == {"slot": RING_SLOTS[0], "name": "snap_it0", "iter": 0, "filled": True}
    assert rows[0] == {"slot": 0, "name": "empty", "iter": opp.SLOT_ITER_EMPTY, "filled": False}


def test_find_pool_file(tmp_path):
    run = tmp_path / "run"
    (run / "pool").mkdir(parents=True)
    for name in ("pool_it0.pt", "pool_it50.pt", "pool_it100.pt", "pool_it150.pt.tmp", "notes.txt"):
        (run / "pool" / name).write_bytes(b"")
    assert opp.find_pool_file(run).name == "pool_it100.pt"
    assert opp.find_pool_file(run, max_it=60).name == "pool_it50.pt"
    assert opp.find_pool_file(run / "pool", max_it=49).name == "pool_it0.pt"
    assert opp.find_pool_file(run / "pool" / "pool_it50.pt").name == "pool_it50.pt"
    assert opp.find_pool_file(tmp_path / "missing") is None
    assert opp.pool_file_iter("pool_it250.pt") == 250 and opp.pool_file_iter("pool_itx.pt") is None


def test_runner_picks_the_pool_saved_with_the_checkpoint(tmp_path):
    runner = pytest.importorskip("duck_sumo.runner")
    for name in ("pool_it0.pt", "pool_it50.pt", "pool_it100.pt"):
        (tmp_path / name).write_bytes(b"")
    assert runner.newest_pool_file(tmp_path, 75).name == "pool_it50.pt"
    assert runner.newest_pool_file(tmp_path, None).name == "pool_it100.pt"
    assert runner.newest_pool_file(tmp_path / "nope", 10) is None
