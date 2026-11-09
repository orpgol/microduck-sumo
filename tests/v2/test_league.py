"""duck_sumo/v2/league.py: PFSP, group sampling, the recent ring, chunked act (pure part, laptop) and LeaguePool
on v1's SlotPool (server: mjlab / microduck_challenges / rsl_rl) (plan 5.8, 9.1 test_league).

The pure tests execute only league.py's text above its mjlab marker (the tests/test_brain.py:27-32 pattern), so
they run on the laptop's Python 3.9 + torch 2.5:
    python3 -I -m pytest -q tests/v2/test_league.py
"""

import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import SumoStateV2, default_slot_groups  # noqa: E402

LEAGUE_PY = ROOT / "duck_sumo" / "v2" / "league.py"
MARKER = "\n# >>> mjlab part <<<"
P, NS = C.LEAGUE_SLOTS, C.NUM_SCRIPTED


def _load_head() -> dict:
    src = LEAGUE_PY.read_text()
    assert src.count(MARKER) == 1, "league.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_league_head", "__file__": str(LEAGUE_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(LEAGUE_PY), "exec"), ns)  # noqa: S102 - our own source
    return ns


L = _load_head()


def tables(sampleable_slots=(), groups=None):
    """slot_group (P,) int8, sampleable (P,) bool, pfsp_wdl (41, 3) zeros."""
    slot_group = torch.tensor(groups or default_slot_groups(P), dtype=torch.int8)
    sampleable = torch.zeros(P, dtype=torch.bool)
    sampleable[list(sampleable_slots)] = True
    return slot_group, sampleable, torch.zeros(C.PFSP_ROWS, 3)


GP = torch.tensor(C.GROUP_PROBS)
SP = torch.tensor(C.STYLE_PROBS)
ALL_LEARNED = (1, 2, 4) + tuple(range(6, 11)) + tuple(range(12, 22))   # hof r4/aware1/run-best, recent, bank 0


def within(count, n, p, sigmas=3.0):
    return abs(count / n - p) <= sigmas * math.sqrt(max(p * (1 - p), 1e-12) / n) + 1e-9


# --- PFSP ------------------------------------------------------------------------------------------------------


def test_pfsp_weights_formula_and_floor():
    wdl = torch.tensor([[0, 0, 0], [10, 0, 0], [0, 0, 10], [5, 4, 3], [1000, 0, 0], [0, 6, 0]], dtype=torch.float32)
    w = L["pfsp_weights"](wdl)
    a, p, f = C.PFSP_PRIOR_A, C.PFSP_POWER, C.PFSP_FLOOR
    for row, got in zip(wdl.tolist(), w.tolist()):
        W, D, Lo = row
        w_hat = (W + D / 2 + a / 2) / (W + D + Lo + a)
        assert got == pytest.approx(max((1 - w_hat) ** p, f), rel=1e-6)
    assert w[0] == pytest.approx(0.5 ** p)                       # unseen = w_hat 0.5, no hard min-N switch
    assert w[4] == pytest.approx(f)                              # beaten -> the floor
    assert w[2] > w[0] > w[1]                                    # the learner losing -> drawn more
    assert w[5] == pytest.approx(w[0])                           # all draws = coin flip
    # smooth: a few results move the weight a little, never a jump to/from the floor
    one = L["pfsp_weights"](torch.tensor([[1.0, 0, 0]]))[0]
    assert 0.25 < one < w[0]


def _beaten_trajectory(bouts_per_it: float, iters: int = 600, n_other: int = 9):
    """Iterate the PFSP loop for one history slot the learner beats every bout, beside n_other unseen slots:
    each iteration its decayed W is multiplied by the 25-it half-life decay and gets its share of the bouts."""
    decay = 0.5 ** (1.0 / 25)
    wins = 0.0
    traj = []
    for _ in range(iters):
        wdl = torch.tensor([[wins, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * n_other)
        w = L["pfsp_weights"](wdl)
        share = float(w[0] / w.sum())
        traj.append(float(w[0]))
        wins = wins * decay + bouts_per_it * share
    return traj


@pytest.mark.parametrize("bouts_per_it", [0.5, 5.0, 57.0, 400.0])
def test_pfsp_stationary_under_decay(bouts_per_it):
    traj = _beaten_trajectory(bouts_per_it)
    tail = traj[-150:]
    assert max(tail) - min(tail) <= 1e-3 * max(tail)            # converged, no floor <-> prior oscillation
    flips = sum((b - a) * (c - b) < -1e-12 for a, b, c in zip(tail, tail[1:], tail[2:]))
    assert flips == 0
    assert C.PFSP_FLOOR <= tail[-1] <= 0.5 ** C.PFSP_POWER


# --- categorical draws -----------------------------------------------------------------------------------------


def test_sample_categorical_rows_never_picks_zero_weight():
    weights = torch.tensor([[0.0, 1.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0, 0, 0, 0, 1e-8]])
    rows = torch.tensor([0, 0, 0, 0, 0, 1, 2, 2])
    u = torch.tensor([0.0, 0.3, 0.34, 0.9999999, 1.0, 0.5, 0.999999999, 0.0])
    got = L["sample_categorical_rows"](weights, rows, u=u).tolist()
    assert got[:5] == [1, 1, 3, 3, 3]                            # u = 1.0 still lands on the last positive column
    assert got[5] == 5                                           # an all-zero row: in range (index safety only)
    assert got[6] in (0, 5) and got[7] == 0
    big = L["sample_categorical_rows"](weights[:1].expand(4, 6), torch.arange(4), u=torch.full((4,), 1.0 - 1e-7))
    assert set(big.tolist()) == {3}


def test_candidate_weights_layout():
    slot_group, sampleable, wdl = tables(ALL_LEARNED + (0, 3))   # 0 (VelStand) and 3 (bench) flagged too
    wdl[12] = torch.tensor([20.0, 0, 0])
    w = L["candidate_weights"](slot_group, sampleable, wdl, SP)
    assert tuple(w.shape) == (C.NUM_SAMPLED_GROUPS, P + NS)      # the sink row 40 is not a column
    pf = L["pfsp_weights"](wdl)
    assert torch.all(w[:, 0] == 0) and torch.all(w[:, 3] == 0)   # never group-sampled
    assert torch.allclose(w[C.GROUP_SCRIPTED, P:], SP * pf[P:P + NS]) and torch.all(w[C.GROUP_SCRIPTED, :P] == 0)
    for g, members in ((C.GROUP_HISTORY, range(12, 22)), (C.GROUP_RECENT, range(6, 11)), (C.GROUP_HOF, (1, 2, 4))):
        expect = torch.zeros(P)
        expect[list(members)] = pf[list(members)]
        assert torch.allclose(w[g, :P], expect) and torch.all(w[g, P:] == 0)
    assert w[C.GROUP_HISTORY, 12] < w[C.GROUP_HISTORY, 13]      # the beaten slot weighs less


def test_group_shares_and_masking():
    torch.manual_seed(0)
    n = 100_000
    slot_group, sampleable, wdl = tables(ALL_LEARNED)
    slot, group, style = L["sample_league"](n, slot_group, sampleable, wdl, GP, SP)
    for g, p in enumerate(C.GROUP_PROBS):
        assert within(int((group == g).sum()), n, p)
    scripted = group == C.GROUP_SCRIPTED
    assert torch.all(slot[scripted] == C.SLOT_VELSTAND) and torch.all(style[scripted] < NS)
    assert torch.all(style[~scripted] == C.STYLE_LEARNED)
    assert torch.all(slot_group.long()[slot[~scripted]] == group[~scripted])
    assert torch.all(sampleable[slot[~scripted]])
    assert not torch.any((slot == 3) | ((slot == 0) & ~scripted))
    # no recent slot sampleable: the recent share is renormalised over the others
    slot_group, sampleable, wdl = tables((1, 2) + tuple(range(12, 22)))
    slot, group, style = L["sample_league"](n, slot_group, sampleable, wdl, GP, SP)
    assert int((group == C.GROUP_RECENT).sum()) == 0
    rest = C.GROUP_PROBS[0] + C.GROUP_PROBS[1] + C.GROUP_PROBS[3]
    for g in (C.GROUP_SCRIPTED, C.GROUP_HISTORY, C.GROUP_HOF):
        assert within(int((group == g).sum()), n, C.GROUP_PROBS[g] / rest)
    # only scripted left: every draw scripted, styles by STYLE_PROBS (pfsp all equal)
    slot_group, sampleable, wdl = tables(())
    slot, group, style = L["sample_league"](n, slot_group, sampleable, wdl, GP, SP)
    assert torch.all(group == C.GROUP_SCRIPTED) and torch.all(slot == 0)
    for j, p in enumerate(C.STYLE_PROBS):
        assert within(int((style == j).sum()), n, p)


def test_in_group_pfsp_proportions():
    torch.manual_seed(1)
    n = 200_000
    slot_group, sampleable, wdl = tables(ALL_LEARNED)
    wdl[12] = torch.tensor([30.0, 0, 0])      # beaten
    wdl[13] = torch.tensor([0.0, 0, 30.0])    # the learner loses
    wdl[14] = torch.tensor([5.0, 10.0, 5.0])
    wdl[C.LEAGUE_SLOTS + C.STYLE_MATADOR] = torch.tensor([0.0, 0, 40.0])
    pf = L["pfsp_weights"](wdl)
    slot, group, style = L["sample_league"](n, slot_group, sampleable, wdl, GP, SP)
    hist = slot[group == C.GROUP_HISTORY]
    total = float(pf[12:22].sum())
    for s in range(12, 22):
        assert within(int((hist == s).sum()), hist.numel(), float(pf[s]) / total)
    scr = style[group == C.GROUP_SCRIPTED]
    sw = SP * pf[P:P + NS]
    for j in range(NS):
        assert within(int((scr == j).sum()), scr.numel(), float(sw[j] / sw.sum()))


# --- chunked act ---------------------------------------------------------------------------------------------


def random_stack(num_slots=P, dims=(C.V2_OBS_DIM, *C.HIDDEN_DIMS, C.ACT_DIM), seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [torch.randn(num_slots, o, i, generator=g) / math.sqrt(i) for i, o in zip(dims[:-1], dims[1:])]
    b = [torch.randn(num_slots, o, generator=g) * 0.1 for o in dims[1:]]
    mean = torch.randn(num_slots, dims[0], generator=g)
    std = torch.rand(num_slots, dims[0], generator=g) + 0.3
    return W, b, mean, std


def reference_act(W, b, mean, std, obs, slot):
    """SlotPool.act's math (duck_sumo/opponent.py:313-323), unchunked."""
    x = (obs.unsqueeze(0) - mean.unsqueeze(1)) / std.unsqueeze(1)
    for layer, (w, bb) in enumerate(zip(W, b)):
        x = torch.baddbmm(bb.unsqueeze(1), x, w.transpose(1, 2))
        if layer < len(W) - 1:
            x = torch.nn.functional.elu(x)
    return x.gather(0, slot.view(1, -1, 1).expand(1, -1, x.shape[-1])).squeeze(0)


def test_chunked_act_equals_unchunked():
    W, b, mean, std = random_stack()
    g = torch.Generator().manual_seed(5)
    obs = torch.randn(300, C.V2_OBS_DIM, generator=g) * 2
    slot = torch.randint(0, P, (300,), generator=g)
    ref = reference_act(W, b, mean, std, obs, slot)
    for chunk in (8, 5, 32, 1):
        got = L["chunked_act"](W, b, mean, std, obs, slot, chunk=chunk)
        assert torch.allclose(got, ref, atol=1e-6), (chunk, (got - ref).abs().max())
    # skipped chunks only zero the rows of slots inside them
    live = (True, False, True, True)
    got = L["chunked_act"](W, b, mean, std, obs, slot, chunk=8, live=live)
    dead = (slot >= 8) & (slot < 16)
    assert torch.allclose(got[~dead], ref[~dead], atol=1e-6) and torch.all(got[dead] == 0)


# --- recent ring -----------------------------------------------------------------------------------------------


def test_recent_ring_retire_then_reuse():
    ring = L["RecentRing"]()
    written, live_before = [], []
    for k in range(14):
        it = 50 * k
        live_before.append(set(ring.sampleable_slots()))
        slot, retire, resave = ring.plan(it)
        assert not resave
        ring.commit((slot, retire, resave), it)
        written.append(slot)
        live = ring.sampleable_slots()
        assert len(live) == min(k + 1, C.RECENT_SAMPLEABLE)
        assert live[-1] == slot and ring.iters[slot] == it
        if k >= C.RECENT_SAMPLEABLE:
            assert ring.retired is not None and ring.retired not in live
    assert written[:6] == list(C.SLOTS_RECENT)                       # empty slots first
    for k in range(6, 14):
        assert written[k] not in live_before[k]                      # drain: never a sampleable slot
        assert written[k] == written[k - 6]                          # reuse the one retired a push ago
    live = ring.sampleable_slots()
    assert [ring.iters[s] for s in live] == [50 * k for k in range(9, 14)]   # the newest 5, oldest first


def test_recent_ring_resave_overwrites_newest():
    ring = L["RecentRing"]()
    for it in (0, 50, 100):
        ring.commit(ring.plan(it), it)
    slot, retire, resave = ring.plan(100)
    assert resave and retire is None and slot == ring.order[-1]
    before = (list(ring.order), ring.retired)
    ring.commit((slot, retire, resave), 100)
    assert (ring.order, ring.retired) == before
    assert ring.plan(150)[2] is False


# --- LeaguePool (server) ---------------------------------------------------------------------------------------


def test_v1_source_is_a_v1_width_checkpoint_not_this_runs_own():
    """F2 (user 2026-11-02): a slot is a v1 fighter iff its network is a checkpoint of a v1 run (R3/R4/aware1:
    history members, HOF R4/aware1, the bench r4_pusher), never VelStand (ONNX) nor this run's own snapshots.
    Reviewer: "any tag but self" also flagged 71-input v2 actors, e.g. an eval_v2 `/x/model_1200.pt` entry (tag
    "path") or a v2 run given as an archive root; the rule now reads the network's input width (61 R3/R4, 69 aware1,
    71 every v2 actor)."""
    v1 = L["v1_source"]
    for tag in ("r3", "r4", "aware1", "other_v1_run", "path"):
        for width in (C.OBS_DIM, C.OBS_DIM + C.PERCEPT_DIM):
            assert v1({"kind": "ckpt", "path": "/x", "tag": tag, "it": 50}, width) is True, (tag, width)
    for tag in ("path", "runA", "r4", "self"):                 # a v2 actor is never v1, whatever its tag
        assert v1({"kind": "ckpt", "path": "/x/model_1200.pt", "tag": tag, "it": 1200}, C.V2_OBS_DIM) is False, tag
    assert not v1({"kind": "ckpt", "path": "/x", "tag": "self", "it": 50}, C.OBS_DIM)
    assert not v1({"kind": "onnx", "path": "/x", "tag": "velstand", "it": -1}, C.OBS_DIM)
    assert not v1(None, C.OBS_DIM) and not v1({}, C.OBS_DIM) and not v1({"kind": "ckpt", "tag": None}, C.OBS_DIM)
    assert v1({"kind": "ckpt", "tag": "mine"}, C.OBS_DIM, self_tag="mine") is False


@pytest.fixture(scope="module")
def mj():
    """The mjlab side: import mjlab.tasks first (WP0 note: importing mjlab_microduck first makes mjlab skip
    microduck_challenges' tasks), then the v1 pool and the v2 league."""
    pytest.importorskip("mjlab.tasks")
    pytest.importorskip("microduck_challenges.tug_of_war.opponent")
    pytest.importorskip("rsl_rl")
    td = pytest.importorskip("tensordict")
    import importlib
    from rsl_rl.models import MLPModel

    league = importlib.import_module("duck_sumo.v2.league")
    v1 = importlib.import_module("duck_sumo.opponent")
    archive = importlib.import_module("duck_sumo.v2.archive")
    return {"league": league, "v1": v1, "archive": archive, "MLPModel": MLPModel, "TensorDict": td.TensorDict}


def make_state(n=16):
    return SumoStateV2.create(n, "cpu", bench_mode="off")


def make_model(mj, width, seed):
    torch.manual_seed(seed)
    obs = mj["TensorDict"]({"actor": torch.zeros(2, width)}, batch_size=[2])
    model = mj["MLPModel"](obs, {"actor": ["actor"]}, "actor", C.ACT_DIM, hidden_dims=C.HIDDEN_DIMS,
                           activation="elu", obs_normalization=True)
    with torch.no_grad():
        std = torch.rand(1, width) * 1.5 + 0.3
        model.obs_normalizer._mean.copy_(torch.randn(1, width))
        model.obs_normalizer._std.copy_(std)
        model.obs_normalizer._var.copy_(std ** 2)
    return model.eval()


def model_out(mj, model, x):
    with torch.no_grad():
        return model(mj["TensorDict"]({"actor": x}, batch_size=[x.shape[0]]))


def entry(mj, tag, it, path="/x"):
    return mj["archive"].ArchiveEntry(path=f"{path}/model_{it}.pt", tag=tag, it=it, era=0)


def src(tag, it, path=None):
    return {"kind": "ckpt", "path": path or f"/x/{tag}/model_{it}.pt", "tag": tag, "it": it}


def test_write_bumps_gen_zeroes_row_sets_servo(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    st.pfsp_wdl[:] = 7.0
    model = make_model(mj, C.V2_OBS_DIM, 0)
    state = model.state_dict()
    r4_state = make_model(mj, C.OBS_DIM, 1).state_dict()          # R4's actor: v1's 61 inputs
    pool.load_actor_state(1, r4_state, 1850, "r4_it1850", C.GROUP_HOF, src("r4", 1850))
    assert int(st.slot_gen[1]) == 1 and torch.all(st.pfsp_wdl[1] == 0) and torch.all(st.pfsp_wdl[2] == 7)
    assert not bool(st.slot_servo[1]) and int(st.slot_group[1]) == C.GROUP_HOF and not bool(st.sampleable[1])
    assert bool(st.slot_filled[1]) and int(st.slot_iter[1]) == 1850
    assert bool(st.slot_v1[1]) and pool.table()[1]["v1"]           # an R4 checkpoint: the crouch gate (F2)
    pool.load_actor_state(1, state, 900, "self_it900", C.GROUP_HOF, src("self", 900))
    assert int(st.slot_gen[1]) == 2 and bool(st.slot_servo[1])
    assert not bool(st.slot_v1[1]) and not pool.table()[1]["v1"]   # this run's own: VelStand's gates
    assert pool.name_of(1, 1) == "r4_it1850" and pool.name_of(1, 2) == "self_it900"
    with pytest.raises(RuntimeError, match="written through"):
        pool._write(5, [], torch.zeros(1), torch.ones(1), 0, "x")
    # a refused network leaves the slot as it was
    bad = {k: v for k, v in state.items()}
    bad["mlp.2.weight"] = torch.zeros(64, 512)
    with pytest.raises(ValueError):
        pool.load_actor_state(1, bad, 1, "bad", C.GROUP_HOF, src("r4", 1))
    assert int(st.slot_gen[1]) == 2 and pool.names[1] == "self_it900"
    assert not bool(st.slot_v1[1])                                 # a refused write leaves the flag too
    pool.load_actor_state(1, r4_state, 1850, "r4_it1850", C.GROUP_HOF, src("r4", 1850))
    assert bool(st.slot_v1[1])
    pool._clear(1)
    assert not bool(st.slot_v1[1]) and not pool.table()[1]["v1"]


def test_v1_flag_follows_the_network_not_the_tag(mj, tmp_path):
    """Reviewer finding (league.py:90): any non-"self" tag made a slot a v1 fighter, so a v2 checkpoint loaded by
    path (eval_v2 tags it "path") or a v2 run given as an archive root (SUMO_V2_ARCHIVE "runA=...") got the v1
    crouch gate. The flag now comes from the loaded network: 61/69 inputs (R3/R4, aware1) yes, 71 (v2) no; the
    manifest, the table and a restore follow it."""
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    v2 = make_model(mj, C.V2_OBS_DIM, 3).state_dict()
    r4 = make_model(mj, C.OBS_DIM, 4).state_dict()
    aware = make_model(mj, C.OBS_DIM + C.PERCEPT_DIM, 5).state_dict()
    arch = tmp_path / "arch"
    arch.mkdir()
    for name, state in (("v2", v2), ("r4", r4)):
        torch.save({"actor_state_dict": state}, arch / f"model_{name}_1.pt")
    pool.load_actor_state(3, v2, 1200, "runA_it1200", C.GROUP_BENCH, src("path", 1200, str(arch / "model_v2_1.pt")))
    pool.load_actor_state(1, r4, 250, "r4_it250", C.GROUP_HOF, src("path", 250, str(arch / "model_r4_1.pt")))
    pool.load_actor_state(2, aware, 1500, "aware1_it1500", C.GROUP_HOF, src("aware1", 1500))
    assert [bool(st.slot_v1[s]) for s in (1, 2, 3)] == [True, True, False]
    pool.rotate_history([(v2, entry(mj, "runA", 300)), (r4, entry(mj, "r4", 400)), (v2, entry(mj, "r4", 500))])
    bank = C.HISTORY_BANKS[pool.active_bank]
    assert [bool(st.slot_v1[s]) for s in bank[:3]] == [False, True, False]   # a v2 run's members keep VelStand's
    rows = {r["slot"]: r for r in json.loads(json.dumps(pool.manifest()))["slots"]}
    assert [rows[s]["v1"] for s in (1, 2, 3, *bank[:3])] == [True, True, False, False, True, False]
    assert [pool.table()[s]["v1"] for s in (1, 2, 3)] == [True, True, False]
    st2 = make_state()
    pool2 = mj["league"].LeaguePool("cpu", st2)
    pool2.restore({**pool.manifest(), "slots": [r for r in pool.manifest()["slots"] if r["slot"] in (1, 3)]},
                  tmp_path, mj["archive"].read_actor_state)
    assert [bool(st2.slot_v1[s]) for s in (1, 3)] == [True, False]
    assert [r["v1"] for r in pool2.manifest()["slots"] if r["slot"] in (1, 3)] == [True, False]


def test_velstand_onnx_slot(mj):
    from microduck_challenges.tug_of_war.opponent import load_actor
    from duck_sumo.v2.opponent import DEFAULT_VELSTAND_ONNX

    path = Path(DEFAULT_VELSTAND_ONNX).expanduser()
    if not path.is_file():
        pytest.skip("velstand.onnx not on this machine")
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    pool.load_onnx(0, str(path), C.GROUP_SCRIPTED, C.VELSTAND_NAME)
    assert bool(st.slot_servo[0]) and int(st.slot_iter[0]) == -1 and pool.source[0]["kind"] == "onnx"
    assert not bool(st.slot_v1[0])
    obs = torch.randn(64, C.V2_OBS_DIM)
    ref = load_actor(path)(obs[:, :C.OBS_DIM]).detach()
    got = pool.act(obs, torch.zeros(64, dtype=torch.long))
    assert torch.allclose(got, ref, atol=1e-5)


def test_load_actor_state_parity_widths(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    obs = torch.randn(128, C.V2_OBS_DIM) * 2
    for slot, width in ((12, C.OBS_DIM), (13, C.OBS_DIM + C.PERCEPT_DIM), (14, C.V2_OBS_DIM)):
        model = make_model(mj, width, slot)
        pool.load_actor_state(slot, model.state_dict(), 100, f"w{width}", C.GROUP_HISTORY, src("r4", 100))
        got = pool.act(obs, torch.full((128,), slot, dtype=torch.long))
        ref = model_out(mj, model, obs[:, :width])
        assert torch.allclose(got, ref, atol=1e-5), (width, (got - ref).abs().max())


def test_act_equals_slotpool_act(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    for slot in (1, 2, 6, 7, 9, 12, 20, 22, 31):
        pool.load_actor_state(slot, make_model(mj, C.V2_OBS_DIM, slot).state_dict(), 50, f"s{slot}",
                              C.GROUP_HISTORY, src("r4", 50))
    ref_pool = mj["v1"].SlotPool(P, "cpu", torch.zeros(P, dtype=torch.long), torch.zeros(P, dtype=torch.bool),
                                 obs_dim=C.V2_OBS_DIM)
    for dst, s in zip(ref_pool.W + ref_pool.b + [ref_pool.mean, ref_pool.std],
                      pool.W + pool.b + [pool.mean, pool.std]):
        dst.copy_(s)
    g = torch.Generator().manual_seed(3)
    obs = torch.randn(500, C.V2_OBS_DIM, generator=g)
    slot = torch.tensor([1, 2, 6, 7, 9, 12, 20, 22, 31])[torch.randint(0, 9, (500,), generator=g)]
    assert torch.allclose(pool.act(obs, slot), ref_pool.act(obs, slot), atol=1e-6)
    assert pool._live == (True, True, True, True)
    with torch.inference_mode():
        assert torch.allclose(pool.act(obs, slot), ref_pool.act(obs, slot), atol=1e-6)


def test_push_recent_ring_and_stragglers(mj):
    st = make_state(16)
    pool = mj["league"].LeaguePool("cpu", st)
    model = make_model(mj, C.V2_OBS_DIM, 0)
    seen = []
    for k in range(9):
        it = 50 * k
        slot, tainted = pool.push_recent(model, it, src("self", it))
        seen.append(slot)
        assert tainted == 0
        live = [s for s in C.SLOTS_RECENT if bool(st.sampleable[s])]
        assert live == sorted(pool.recent.sampleable_slots()) and len(live) == min(k + 1, 5)
        assert int(st.slot_group[slot]) == C.GROUP_RECENT and bool(st.slot_servo[slot])
        assert not bool(st.slot_v1[slot])
    assert seen == [6, 7, 8, 9, 10, 11, 6, 7, 8]
    # a re-save of the newest (it 400 in slot 8): envs fighting it are tainted
    st.style[:] = C.STYLE_LEARNED
    st.slot[:4] = 8
    st.slot[4:] = 9
    st.tainted[:] = False
    slot, tainted = pool.push_recent(model, 400, src("self", 400))
    assert slot == 8 and tainted == 4 and st.tainted[:4].all() and not st.tainted[4:].any()
    # scripted bouts on slot 0 are never stragglers
    st.style[:] = C.STYLE_CHARGER
    assert not pool.stragglers(8, st.slot, st.style == C.STYLE_LEARNED).any()


def test_rotate_history_bank_flip(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    assert pool.active_bank == 1
    state = make_model(mj, C.OBS_DIM, 0).state_dict()
    members = [(state, entry(mj, "r4", 50 * (k + 1))) for k in range(10)]
    written = pool.rotate_history(members)
    assert written == list(C.HISTORY_BANKS[0]) and pool.active_bank == 0
    assert all(bool(st.sampleable[s]) for s in C.HISTORY_BANKS[0])
    assert not any(bool(st.sampleable[s]) for s in C.HISTORY_BANKS[1])
    assert all(not bool(st.slot_servo[s]) for s in written)
    assert all(bool(st.slot_v1[s]) for s in written)            # R4 archive members: v1 fighters
    self_members = [(state, entry(mj, "self", 400)), (state, entry(mj, "aware1", 700))]
    pool.rotate_history(self_members)
    assert [bool(st.slot_v1[s]) for s in C.HISTORY_BANKS[1][:3]] == [False, True, False]   # self, aware1, empty
    pool.rotate_history(members)                                # back to bank 0 (all R4), bank 1 drains
    assert pool.active_bank == 0
    written = pool.rotate_history(members[:7])                  # a short draw: 3 slots stay empty
    assert written == list(C.HISTORY_BANKS[1][:7]) and pool.active_bank == 1
    assert [bool(st.sampleable[s]) for s in C.HISTORY_BANKS[1]] == [True] * 7 + [False] * 3
    assert [bool(st.slot_filled[s]) for s in C.HISTORY_BANKS[1]] == [True] * 7 + [False] * 3
    assert not any(bool(st.sampleable[s]) for s in C.HISTORY_BANKS[0])   # draining, still filled
    assert all(bool(st.slot_filled[s]) for s in C.HISTORY_BANKS[0])
    assert pool.rotate_history([]) == [] and pool.active_bank == 1       # nothing loaded: no flip
    assert sum(bool(st.sampleable[s]) for s in C.HISTORY_BANKS[1]) == 7
    gens = st.slot_gen.clone()
    pool.rotate_history(members)                                         # writes bank 0 again
    assert torch.all(st.slot_gen[list(C.HISTORY_BANKS[0])] == gens[list(C.HISTORY_BANKS[0])] + 1)


def test_set_run_best_flip(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    model = make_model(mj, C.V2_OBS_DIM, 1)
    assert pool.set_run_best(model, 100, src("self", 100), 0.6) == 4
    assert bool(st.sampleable[4]) and not bool(st.sampleable[5])
    assert pool.set_run_best(model, 300, src("self", 300), 0.7) == 5
    assert bool(st.sampleable[5]) and not bool(st.sampleable[4]) and bool(st.slot_filled[4])
    assert pool.set_run_best(model, 500, src("self", 500), 0.8) == 4
    assert pool.run_best == {"slot": 4, "it": 500, "score": 0.8}
    assert int(st.slot_group[4]) == C.GROUP_HOF and bool(st.slot_servo[4]) and not bool(st.slot_v1[4])


def _build_pool(mj, tmp_path, st):
    league = mj["league"]
    pool = league.LeaguePool("cpu", st)
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    arch = tmp_path / "arch"
    arch.mkdir(exist_ok=True)
    for slot, width in ((1, C.OBS_DIM), (2, C.OBS_DIM + C.PERCEPT_DIM), (3, C.OBS_DIM)):
        path = arch / f"model_{slot * 100}.pt"
        torch.save({"actor_state_dict": make_model(mj, width, slot).state_dict()}, path)
        pool.load_actor_state(slot, mj["archive"].read_actor_state(path), slot * 100, f"fixed{slot}",
                              C.GROUP_HOF if slot < 3 else C.GROUP_BENCH, src("r4", slot * 100, str(path)))
    pool._set_sampleable([1, 2], True)
    members = []
    for k in range(10):
        path = arch / f"model_{1000 + 50 * k}.pt"
        torch.save({"actor_state_dict": make_model(mj, C.OBS_DIM, 50 + k).state_dict()}, path)
        members.append((mj["archive"].read_actor_state(path), entry(mj, "r4", 1000 + 50 * k, str(arch))))
    pool.rotate_history(members)
    for it in (0, 50, 100):
        model = make_model(mj, C.V2_OBS_DIM, 200 + it)
        torch.save({"actor_state_dict": model.state_dict()}, run / f"model_{it}.pt")
        pool.push_recent(model, it, src("self", it, str(run / f"model_{it}.pt")))
    # promoted at the it-100 bench report: the same actor (and file) as the it-100 recent snapshot
    pool.set_run_best(model, 100, src("self", 100, str(run / "model_100.pt")), 0.55)
    return pool, run


def test_manifest_round_trip(mj, tmp_path):
    st = make_state()
    pool, run = _build_pool(mj, tmp_path, st)
    man = json.loads(json.dumps(pool.manifest(rel_to=run)))
    rows = {r["slot"]: r for r in man["slots"]}
    assert rows[6]["path"] == "model_0.pt" and rows[4]["path"] == "model_100.pt"   # this run's files: relative
    assert Path(rows[12]["path"]).is_absolute() and rows[12]["bank"] == 0 and rows[22]["bank"] == 1
    assert man["active_bank"] == 0 and man["recent_order"] == [6, 7, 8] and man["run_best"]["slot"] == 4
    st2 = make_state()
    pool2 = mj["league"].LeaguePool("cpu", st2)
    pool2.restore(man, run, mj["archive"].read_actor_state)
    filled = [s for s in range(P) if pool._filled[s]]
    assert [s for s in range(P) if pool2._filled[s]] == filled
    for s in filled:
        for a, b in zip(pool.W + pool.b + [pool.mean, pool.std], pool2.W + pool2.b + [pool2.mean, pool2.std]):
            assert torch.equal(a[s], b[s]), s
    for name in ("sampleable", "slot_group", "slot_servo", "slot_v1", "slot_filled", "slot_iter"):
        assert torch.equal(getattr(st, name), getattr(st2, name)), name
    assert [rows[s]["v1"] for s in (1, 2, 3, 4, 6, 12)] == [True, True, True, False, False, True]
    assert rows[0]["v1"] is False and all(isinstance(r["v1"], bool) for r in rows.values())
    assert pool2.recent.order == pool.recent.order and pool2.recent.retired == pool.recent.retired
    assert pool2.active_bank == pool.active_bank and pool2.run_best == pool.run_best
    assert pool2.manifest(rel_to=run)["slots"][6]["path"] == "model_0.pt"
    # restoring the same manifest again keeps every slot (same files): no gen bump
    gens = st2.slot_gen.clone()
    pool2.restore(man, run, mj["archive"].read_actor_state)
    assert torch.equal(st2.slot_gen, gens)
    # the next push continues the ring where it was
    slot, _ = pool2.push_recent(make_model(mj, C.V2_OBS_DIM, 5), 150, src("self", 150))
    assert slot == 9
    # a lost file empties its slot, VelStand excepted
    (run / "model_0.pt").unlink()
    pool3 = mj["league"].LeaguePool("cpu", make_state())
    mj["archive"].clear_cache()
    pool3.restore(man, run, mj["archive"].read_actor_state)
    assert not pool3._filled[6] and pool3._filled[7] and 6 not in pool3.recent.order


def test_relative_resume_dir_never_reaches_the_next_manifest(mj, tmp_path, monkeypatch):
    """mjlab's resume path is cwd-relative (logs/rsl_rl/sumo_v2/R1/model_N.pt). Restoring R1's manifest with that
    relative dir used to leave relative slot paths, which R2's manifest kept verbatim, so the next restore (a second
    resume, or eval/play of R2) joined them to R2 and emptied this run's slots (run-best, recent ring)."""
    st = make_state()
    pool, run = _build_pool(mj, tmp_path, st)
    man1 = json.loads(json.dumps(pool.manifest(rel_to=run)))
    monkeypatch.chdir(tmp_path)
    pool2 = mj["league"].LeaguePool("cpu", make_state())
    pool2.restore(man1, Path("run"), mj["archive"].read_actor_state)    # the relative resume dir
    assert all(Path(pool2.source[s]["path"]).is_absolute() for s in range(P) if pool2._filled[s])
    r2 = tmp_path / "R2"
    r2.mkdir()
    man2 = json.loads(json.dumps(pool2.manifest(rel_to=r2)))
    rows = {r["slot"]: r for r in man2["slots"]}
    assert rows[4]["path"] == str((run / "model_100.pt").resolve()), "R1's run-best: absolute in R2's manifest"
    assert all(Path(r["path"]).is_absolute() for r in man2["slots"] if r.get("path"))
    pool3 = mj["league"].LeaguePool("cpu", make_state())
    pool3.restore(man2, r2, mj["archive"].read_actor_state)              # a second resume from R2
    assert pool3._filled[4] and pool3.run_best["slot"] == 4 and pool3.recent.order == pool.recent.order


def test_sample_on_pool_tables(mj):
    st = make_state()
    pool = mj["league"].LeaguePool("cpu", st)
    state = make_model(mj, C.OBS_DIM, 0).state_dict()
    for slot in (0, 1, 2, 3):
        pool.load_actor_state(slot, state, 1, f"f{slot}", default_slot_groups()[slot], src("r4", 1))
    pool._set_sampleable([1, 2], True)
    slot, group, style = pool.sample(20000)
    assert not torch.any(slot == 3)
    assert torch.all((slot == 0) == (group == C.GROUP_SCRIPTED))
    assert set(group.unique().tolist()) == {C.GROUP_SCRIPTED, C.GROUP_HOF}
    with torch.inference_mode():
        slot, group, style = pool.sample(7)
    assert slot.shape == (7,)
    table = pool.table()
    assert len(table) == P and table[1]["group"] == "hof" and table[3]["group"] == "bench"
    assert "1:f1*" in pool.describe() and "3:f3," in pool.describe() + ","
