"""duck_sumo/v2/archive.py: the history archive (plan 5.8 `ArchiveIndex`, 9.1 test_archive).

Pure: runs on the laptop (Python 3.9, torch 2.5) and on the server alike, on synthetic run trees in tmp_path
(scan/draw only need the file names; read_actor_state gets real actor-shaped checkpoints, about 0.8 MB each).
One test scans the real R3/R4/aware1 runs and skips where they are not on disk.
    python3 -I -m pytest -q tests/v2/test_archive.py
"""

import math
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import archive as A  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402

R3_ITS = list(range(0, 451, 50))                # 0..450, as on disk
R4_ITS = list(range(0, 1851, 50))               # 0..1850
AWARE_ITS = list(range(0, 1951, 50)) + [1999]   # 0..1950 + 1999


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(C.ENV_ARCHIVE, raising=False)
    A.clear_cache(blacklist=True)
    yield
    A.clear_cache(blacklist=True)


def touch_run(root: Path, its, extra=()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for it in its:
        (root / f"model_{it}.pt").write_bytes(b"")
    for name in extra:
        (root / name).write_bytes(b"")
    return root


def synthetic_roots(tmp_path: Path) -> dict:
    return {"r3": touch_run(tmp_path / "r3", R3_ITS, extra=("model_50.pt.tmp", "model_x.pt", "r3.onnx")),
            "r4": touch_run(tmp_path / "r4", R4_ITS),
            "aware1": touch_run(tmp_path / "aware1", AWARE_ITS)}


def actor_state(width=C.OBS_DIM, hidden=C.HIDDEN_DIMS, out=C.ACT_DIM, seed=0, normalizer=True) -> dict:
    g = torch.Generator().manual_seed(seed)
    dims = (width, *hidden, out)
    state = {}
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        state[f"mlp.{2 * i}.weight"] = torch.randn(d_out, d_in, generator=g) * 0.1
        state[f"mlp.{2 * i}.bias"] = torch.randn(d_out, generator=g) * 0.1
    if normalizer:
        std = torch.rand(1, width, generator=g) + 0.5
        state["obs_normalizer._mean"] = torch.randn(1, width, generator=g)
        state["obs_normalizer._std"] = std
        state["obs_normalizer._var"] = std ** 2
        state["obs_normalizer.count"] = torch.tensor(1000)
    state["distribution.std_param"] = torch.full((out,), 0.3)
    return state


def save_ckpt(path: Path, state: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor_state_dict": state, "critic_state_dict": {}, "iter": 0}, path)
    return path


# --- eras, roots, PFSP --------------------------------------------------------------------------------------


def test_era_of_fixed_tags():
    assert [A.era_of("r3", it) for it in (50, 249, 250, 450, 500, 10)] == [0, 0, 1, 1, 1, 0]
    assert [A.era_of("r4", it) for it in (50, 349, 350, 849, 850, 1399, 1400, 1850, 1900, 5000)] == \
        [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]
    assert [A.era_of("aware1", it) for it in (50, 699, 700, 1350, 1999)] == [0, 0, 1, 2, 2]
    assert {t: A.num_eras(t) for t in ("r3", "r4", "aware1", "self")} == {"r3": 2, "r4": 4, "aware1": 3, "self": 3}


def test_era_of_self_thirds():
    span = (50, 350)
    assert [A.era_of("self", it, self_range=span) for it in (50, 150, 200, 250, 300, 350)] == [0, 0, 1, 1, 2, 2]
    assert A.era_of("self", 400) == 0                          # no range
    assert A.era_of("self", 100, self_range=(100, 100)) == 0   # one file


def test_archive_roots(monkeypatch, tmp_path):
    roots = A.archive_roots({})
    assert set(roots) == {"r3", "r4", "aware1"}
    assert roots["r4"] == Path(C.R4_RUN).expanduser() and str(roots["r4"]).endswith("_r4_fixes")
    env = {C.ENV_ARCHIVE: os.pathsep.join([f"r4={tmp_path / 'a'}", f"extra={tmp_path / 'b'}"])}
    assert A.archive_roots(env) == {"r4": tmp_path / "a", "extra": tmp_path / "b"}
    with pytest.raises(ValueError, match="reserved"):
        A.archive_roots({C.ENV_ARCHIVE: f"self={tmp_path}"})
    with pytest.raises(ValueError, match="tag=run_dir"):
        A.archive_roots({C.ENV_ARCHIVE: str(tmp_path)})
    monkeypatch.setenv(C.ENV_ARCHIVE, f"r3={tmp_path}")
    assert A.archive_roots() == {"r3": tmp_path}


def test_pfsp_weight_formula():
    a = C.PFSP_PRIOR_A
    assert A.pfsp_weight(0, 0, 0) == pytest.approx(0.5 ** C.PFSP_POWER)      # unseen: w_hat 0.5
    w, d, l = 6.0, 2.0, 4.0
    w_hat = (w + d / 2 + a / 2) / (w + d + l + a)
    assert A.pfsp_weight(w, d, l) == pytest.approx(max((1 - w_hat) ** C.PFSP_POWER, C.PFSP_FLOOR))
    assert A.pfsp_weight(1000, 0, 0) == C.PFSP_FLOOR                         # beaten: the floor
    assert A.pfsp_weight(0, 0, 1000) > 0.9                                   # the learner loses: near 1


# --- scan ---------------------------------------------------------------------------------------------------


def test_scan_excludes_model0_low_its_and_strays(tmp_path):
    roots = synthetic_roots(tmp_path)
    touch_run(tmp_path / "r3", [25, 49])                       # below HISTORY_MIN_IT
    index = A.ArchiveIndex(roots)
    index.scan()
    its = {tag: [e.it for e in index.entries[tag]] for tag in ("r3", "r4", "aware1")}
    assert its["r3"] == list(range(50, 451, 50))               # 9: no model_0, 25, 49, .tmp or model_x
    assert len(its["r4"]) == 37 and its["r4"][0] == 50 and its["r4"][-1] == 1850
    assert len(its["aware1"]) == 40 and its["aware1"][-1] == 1999
    assert index.entries["self"] == []
    for tag in ("r3", "r4", "aware1"):
        for e in index.entries[tag]:
            assert e.era == A.era_of(tag, e.it) and e.tag == tag and Path(e.path).name == f"model_{e.it}.pt"
            assert e.key == f"{tag}:{e.it}"


def test_scan_self_dir_excludes_newest_250(tmp_path):
    own = touch_run(tmp_path / "run", range(0, 601, 50))
    index = A.ArchiveIndex({}, self_dir=own)
    index.scan(current_it=600)
    assert [e.it for e in index.entries["self"]] == [50, 100, 150, 200, 250, 300, 350]
    index.scan()                                               # ref = the newest self file (600)
    assert index.entries["self"][-1].it == 350
    index.scan(current_it=250)
    assert index.entries["self"] == []                         # 250 - 250 = 0 < HISTORY_MIN_IT
    index.scan(current_it=600)
    eras = [e.era for e in index.entries["self"]]
    assert eras == sorted(eras) and eras[0] == 0 and eras[-1] == 2


def test_scan_missing_dirs(tmp_path):
    index = A.ArchiveIndex({"r4": tmp_path / "nope"}, self_dir=tmp_path / "nope2")
    index.scan(current_it=1000)
    assert index.entries == {"r4": [], "self": []}
    assert index.draw(1000) == []


# --- quotas and draws ---------------------------------------------------------------------------------------


def test_allocate_quota_fallbacks():
    q = C.HISTORY_QUOTA
    assert A.allocate_quota(q, {"r3": 9, "r4": 37, "aware1": 40, "self": 10}, 10) == \
        {"r3": 1, "r4": 3, "aware1": 3, "self": 3}
    # self has nothing yet: its 3 go to r4 and aware1 (the top quota tier), not to r3
    assert A.allocate_quota(q, {"r3": 9, "r4": 37, "aware1": 40, "self": 0}, 10) == \
        {"r3": 1, "r4": 5, "aware1": 4, "self": 0}
    # r4 missing entirely (risk 20): aware1/self first, then r3
    got = A.allocate_quota(q, {"r3": 9, "aware1": 40, "self": 1}, 10)
    assert got["r4"] == 0 and got["self"] == 1 and sum(got.values()) == 10 and got["r3"] == 1
    # too few files overall: everything there is
    assert A.allocate_quota(q, {"r3": 2, "r4": 1}, 10) == {"r3": 2, "r4": 1, "aware1": 0, "self": 0}
    # a tag outside the quota only fills what the others cannot
    assert A.allocate_quota(q, {"r3": 1, "r4": 3, "aware1": 3, "self": 3, "r5": 5}, 10)["r5"] == 0
    assert A.allocate_quota(q, {"r5": 5}, 10) == {"r3": 0, "r4": 0, "aware1": 0, "self": 0, "r5": 5}


def test_draw_quotas_eras_and_determinism(tmp_path):
    index = A.ArchiveIndex(synthetic_roots(tmp_path), seed=3)
    draw = index.draw(0)
    assert len(draw) == 10 and len(set(draw)) == 10
    tags = [e.tag for e in draw]
    assert tags.count("r3") == 1 and tags.count("r4") == 5 and tags.count("aware1") == 4 and "self" not in tags
    r4_eras = {e.era for e in draw if e.tag == "r4"}
    assert r4_eras == {0, 1, 2, 3}                              # 5 >= 4 bins: every era
    aware_eras = [e.era for e in draw if e.tag == "aware1"]
    assert set(aware_eras) == {0, 1, 2}
    assert all(e.it >= C.HISTORY_MIN_IT for e in draw)
    assert index.draw(0) == draw                                # same seed + it -> same draw
    assert A.ArchiveIndex(synthetic_roots(tmp_path), seed=3).draw(0) == draw
    others = [A.ArchiveIndex(synthetic_roots(tmp_path), seed=3).draw(it) for it in (50, 100, 150, 200)]
    assert any(o != draw for o in others)


def test_draw_with_self_and_first_last_eras(tmp_path):
    own = touch_run(tmp_path / "run", range(0, 1001, 50))
    index = A.ArchiveIndex(synthetic_roots(tmp_path), self_dir=own, seed=0)
    for it in range(1000, 1400, 50):
        draw = index.draw(it)
        tags = [e.tag for e in draw]
        assert [tags.count(t) for t in ("r3", "r4", "aware1", "self")] == [1, 3, 3, 3]
        r4_eras = sorted(e.era for e in draw if e.tag == "r4")
        assert r4_eras[0] == 0 and r4_eras[-1] == 3 and len(set(r4_eras)) == 3   # 3 of 4 bins: first + last
        selfs = [e for e in draw if e.tag == "self"]
        assert all(e.it <= it - C.SELF_EXCLUDE_NEWEST_ITERS for e in selfs)
        assert sorted(e.era for e in selfs) == [0, 1, 2]


def test_draw_pfsp_within_era(tmp_path):
    # aware1 era 0 = its 50..650 (13 entries); the learner crushed it 50 -> drawn far less often than uniform.
    index = A.ArchiveIndex(synthetic_roots(tmp_path), seed=11)
    index.scan()
    beaten = next(e for e in index.entries["aware1"] if e.it == 50)
    era0 = [e for e in index.entries["aware1"] if e.era == 0]
    index.record(beaten.path, 500.0, 0.0, 0.0)
    assert index.results[beaten.key] == [500.0, 0.0, 0.0]
    hits = sum(any(e.key == beaten.key for e in index.draw(it)) for it in range(0, 4000, 10))
    p_uniform = 1.0 / len(era0)
    w_beaten = A.pfsp_weight(500, 0, 0)
    p_pfsp = w_beaten / (w_beaten + (len(era0) - 1) * A.pfsp_weight(0, 0, 0))
    assert hits / 400 < 0.5 * p_uniform
    assert abs(hits / 400 - p_pfsp) < 4 * math.sqrt(p_pfsp * (1 - p_pfsp) / 400) + 0.01


def test_record_by_tag_and_it(tmp_path):
    index = A.ArchiveIndex(synthetic_roots(tmp_path))
    index.record("/elsewhere/model_850.pt", 1, 2, 3, tag="r4", it=850)
    index.record("/elsewhere/model_850.pt", 1, 0, 0, tag="r4", it=850)
    assert index.results["r4:850"] == [2.0, 2.0, 3.0]
    index.scan()
    path = next(e.path for e in index.entries["r3"] if e.it == 100)
    index.record(path, 0.5, 0.0, 0.5)                          # path lookup
    assert index.results["r3:100"] == [0.5, 0.0, 0.5]


def test_json_round_trip(tmp_path):
    roots = synthetic_roots(tmp_path)
    index = A.ArchiveIndex(roots, seed=5)
    index.scan()
    index.record(index.entries["r4"][3].path, 3, 1, 2)
    index.blacklist(index.entries["r3"][0], "broken")
    d = index.to_json()
    import json
    d2 = json.loads(json.dumps(d))
    back = A.ArchiveIndex.from_json(d2, roots, self_dir=tmp_path / "run2")
    assert back.results == index.results and back.bad == index.bad and back.seed == 5
    assert back.self_dir == (tmp_path / "run2").resolve()
    assert back.draw(100) == index.draw(100)
    assert all(e.key != index.entries["r3"][0].key for e in back.draw(100))


# --- the self lineage across resumes (mjlab writes every launch into a new run dir) -----------------------------


def test_resume_keeps_this_runs_past_in_the_self_draws(tmp_path):
    """R1 trained to it 1000 (model_0..1000 every 50) and was resumed from model_1000 into R2, which so far holds
    only the re-saved model_1000. The restore (from_json with R1) and the launch (self_dir = R2) used to leave
    "self" scanning R2 alone: no eligible self entry until it 1250, then only it >= 1000. Now the lineage merges
    both dirs, so R1's early and middle eras stay drawable."""
    import json
    roots = synthetic_roots(tmp_path)
    r1 = touch_run(tmp_path / "R1", range(0, 1001, 50))
    index = A.ArchiveIndex(roots, self_dir=r1, seed=0)
    before = index.draw(1000)
    saved = json.loads(json.dumps(index.to_json()))
    assert saved["self_lineage"] == [[str(r1.resolve()), None]]
    r2 = touch_run(tmp_path / "R2", [1000])
    back = A.ArchiveIndex.from_json(saved, roots, self_dir=r1, upto=1000)   # runner.load -> opponent.restore
    back.self_dir = r2                                                     # runner.learn
    assert back.self_dir == r2.resolve()
    assert back.self_lineage == [(r1.resolve(), 1000), (r2.resolve(), None)]
    for it in (1000, 1050, 1200):
        draw = back.draw(it)
        own = [e for e in draw if e.tag == A.SELF_TAG]
        assert len(own) == 3, (it, [e.key for e in draw])
        assert len(back.eligible(A.SELF_TAG)) == len(range(50, it - C.SELF_EXCLUDE_NEWEST_ITERS + 1, 50))
        assert min(e.it for e in own) < 400 and max(e.it for e in own) >= 500, "early and late eras both appear"
    assert [e.tag for e in back.draw(1000)].count(A.SELF_TAG) == [e.tag for e in before].count(A.SELF_TAG)
    # R2's files win for an N both hold, and the merged range spans both dirs
    touch_run(r2, [1050, 1100, 1300])
    back.scan(current_it=1600)
    paths = {e.it: Path(e.path).parent for e in back.entries[A.SELF_TAG]}
    assert paths[1000] == r2.resolve() and paths[50] == r1.resolve() and paths[1300] == r2.resolve()
    # a second resume (from R2's model_1300 into R3) extends the lineage again, through the manifest
    saved2 = json.loads(json.dumps(back.to_json()))
    r3 = touch_run(tmp_path / "R3", [1300])
    third = A.ArchiveIndex.from_json(saved2, roots, self_dir=r2, upto=1300)
    third.self_dir = r3
    assert [d for d, _ in third.self_lineage] == [r1.resolve(), r2.resolve(), r3.resolve()]
    third.scan(current_it=1600)
    assert {e.it for e in third.entries[A.SELF_TAG]} == set(range(50, 1001, 50)) | {1050, 1100, 1300}


def test_lineage_drops_an_abandoned_branch_and_reads_old_manifests(tmp_path):
    """R1 went on to it 1200, but the run was resumed from model_1000: R1's 1050..1200 are another branch."""
    r1 = touch_run(tmp_path / "R1", range(0, 1201, 50))
    old = {"seed": 3, "self_dir": str(r1), "results": {"self:300": [1.0, 0.0, 0.0]}}   # before "self_lineage"
    r2 = touch_run(tmp_path / "R2", [1000, 1050])
    index = A.ArchiveIndex.from_json(old, {}, self_dir=r1, upto=1000)
    index.self_dir = r2
    files = dict(A.lineage_files(index.self_lineage))
    assert max(files) == 1050 and files[1050].parent == r2.resolve() and files[1000].parent == r2.resolve()
    assert files[950].parent == r1.resolve() and index.results["self:300"] == [1.0, 0.0, 0.0]
    # a relative run dir (mjlab's cwd-relative resume path) is stored resolved
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        rel = A.extend_lineage([], Path("R1"), 500)
    finally:
        os.chdir(cwd)
    assert rel == [(r1.resolve(), 500)] and rel[0][0].is_absolute()


# --- read_actor_state ------------------------------------------------------------------------------------------


def test_read_actor_state_valid_widths(tmp_path):
    for width in (C.OBS_DIM, C.OBS_DIM + C.PERCEPT_DIM, C.V2_OBS_DIM):
        state = actor_state(width, seed=width)
        path = save_ckpt(tmp_path / f"w{width}" / "model_100.pt", state)
        got = A.read_actor_state(path)
        assert set(got) == set(state)
        for k in state:
            assert torch.equal(got[k], state[k])
        assert A.actor_dims(got) == (width, *C.HIDDEN_DIMS, C.ACT_DIM)


def test_bad_checkpoints_blacklisted(tmp_path, capsys):
    tiny = save_ckpt(tmp_path / "brain" / "model_100.pt", actor_state(20, hidden=(64, 64)))   # brain-like
    wide = save_ckpt(tmp_path / "wide" / "model_100.pt", actor_state(C.V2_OBS_DIM + 1))
    nonorm = save_ckpt(tmp_path / "bad_norm" / "model_100.pt",
                       {**actor_state(61), "obs_normalizer._mean": torch.zeros(1, 60)})
    junk = tmp_path / "junk" / "model_100.pt"
    junk.parent.mkdir()
    junk.write_bytes(b"not a checkpoint")
    noactor = tmp_path / "noactor" / "model_100.pt"
    noactor.parent.mkdir()
    torch.save({"critic_state_dict": {}}, noactor)
    missing = tmp_path / "missing" / "model_100.pt"
    for path in (tiny, wide, nonorm, junk, noactor, missing):
        with pytest.raises(A.BadCheckpoint):
            A.read_actor_state(path)
        assert str(path.resolve()) in A.blacklisted()
    assert "blacklisted" in capsys.readouterr().out
    calls = []
    real_load = torch.load
    try:
        torch.load = lambda *a, **k: calls.append(a) or real_load(*a, **k)
        with pytest.raises(A.BadCheckpoint, match="blacklisted"):
            A.read_actor_state(tiny)
    finally:
        torch.load = real_load
    assert calls == []                                          # a blacklisted file is never read again
    # the index leaves process-wide blacklisted files out of its draws
    index = A.ArchiveIndex({"brain": tmp_path / "brain", "wide": tmp_path / "wide"})
    index.scan()
    assert index.counts() == {"brain": 0, "wide": 0, "self": 0}


def test_read_actor_state_lru(tmp_path, monkeypatch):
    paths = [save_ckpt(tmp_path / f"r{i}" / "model_100.pt", actor_state(61, seed=i)) for i in range(3)]
    calls = []
    real_load = torch.load

    def counting(*a, **k):
        calls.append(str(a[0]))
        return real_load(*a, **k)

    monkeypatch.setattr(A.torch, "load", counting)
    monkeypatch.setattr(A, "LRU_SIZE", 2)
    a0 = A.read_actor_state(paths[0])
    a0b = A.read_actor_state(paths[0])
    assert len(calls) == 1 and a0b is not a0 and all(a0b[k] is a0[k] for k in a0)   # cache hit, fresh dict
    a0b.pop("mlp.0.weight")
    assert "mlp.0.weight" in A.read_actor_state(paths[0])      # callers cannot damage the cache
    A.read_actor_state(paths[1])
    A.read_actor_state(paths[2])                                # evicts paths[0] (LRU 2)
    assert len(calls) == 3
    A.read_actor_state(paths[2])
    assert len(calls) == 3
    A.read_actor_state(paths[0])
    assert len(calls) == 4
    # a re-saved checkpoint (new mtime/size) is read again
    save_ckpt(paths[2], actor_state(61, seed=99))
    os.utime(paths[2], ns=(1, 1))
    got = A.read_actor_state(paths[2])
    assert len(calls) == 5 and torch.equal(got["mlp.0.weight"], actor_state(61, seed=99)["mlp.0.weight"])


def test_real_archive_scan_counts():
    roots = A.default_roots()
    if not all(p.is_dir() for p in roots.values()):
        pytest.skip("R3/R4/aware1 runs not on this machine (server only)")
    index = A.ArchiveIndex(roots)
    index.scan()
    counts = index.counts()
    assert counts["r3"] >= 9 and counts["r4"] >= 37 and counts["aware1"] >= 40
    assert all(e.it >= C.HISTORY_MIN_IT for tag in index.entries for e in index.entries[tag])
    draw = index.draw(0)
    assert len(draw) == 10
    for e in draw[:3]:
        state = A.read_actor_state(e.path)
        assert A.actor_dims(state)[0] in (C.OBS_DIM, C.OBS_DIM + C.PERCEPT_DIM)
