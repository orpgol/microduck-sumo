"""scripts/eval_v2.py (WP9, plan 5.13 "Eval"): the pure part, on the laptop's Python 3.9 + torch 2.5 (the mjlab part
is imported inside run_eval and runs in G2b / G5):
  - --entries specs, rounds over the three learned bench slots, envs per entry, the step cap
  - the device tally of ended bouts per bench entry against the stats term's outcome mix (index safety: sinks for
    first bouts, OV_NONE, ordinary envs and out-of-range codes), W/D/L/void/broken from it
  - bench.json's score, 90 % interval and win share against runner.py's own entry_score / promote (the same rule)
  - the sweep's checkpoint list, default output dirs, argument checks, strict-JSON outputs
    python3 -I -m pytest -q tests/v2/test_eval_v2.py
"""

import importlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import constants as C  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"


def _script():
    spec = importlib.util.spec_from_file_location("eval_v2_under_test", ROOT / "scripts" / "eval_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _head(rel: str) -> types.ModuleType:
    path = ROOT / rel
    src = path.read_text()
    mod = types.ModuleType(f"head_{path.stem}")
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


E = _script()
S = _head("duck_sumo/v2/stats.py")
R = _head("duck_sumo/v2/runner.py")


def test_script_imports_no_mjlab_at_module_level():
    assert not any(m.startswith(("mjlab", "rsl_rl", "microduck")) for m in sys.modules if m in E.__dict__)
    assert E.LEARNED_ENTRIES == (4, 5, 6)
    assert [C.BENCH_ENTRIES[e][2] for e in E.LEARNED_ENTRIES] == [C.SLOT_BENCH_PUSHER, C.SLOT_HOF_R4,
                                                                   C.SLOT_HOF_AWARE]


def test_parse_entries(tmp_path):
    roots = {"r3": tmp_path / "r3", "r4": tmp_path / "r4", "aware1": tmp_path / "a1"}
    got = E.parse_entries("r4:350, aware1:1500,r4:350,self:200," + str(tmp_path / "x" / "model_7.pt"), roots,
                          tmp_path / "run")
    assert [g["name"] for g in got] == ["r4_it350", "aware1_it1500", "self_it200", "x_it7"]
    assert got[0]["path"] == str(tmp_path / "r4" / "model_350.pt") and got[0]["it"] == 350
    assert got[2]["path"] == str(tmp_path / "run" / "model_200.pt")
    assert E.parse_entries("", roots) == []
    for bad in ("r4", "r4:x", "zz:10", "self:3", "/a/b.pt"):
        with pytest.raises(ValueError):
            E.parse_entries(bad, roots, None)


def test_rounds_envs_and_cap():
    ents = [{"name": f"e{i}"} for i in range(8)]
    rounds = E.plan_rounds(ents)
    assert [len(r) for r in rounds] == [3, 3, 2] and E.plan_rounds([]) == [[]]
    assert E.envs_per_entry(512) == [64] * 8 and E.envs_per_entry(13) == [2, 2, 2, 2, 2, 1, 1, 1]
    cap = E.step_cap(512, 64, range(8))
    assert cap == int(E.STEP_CAP_FACTOR * 2 * E.BOUT_STEPS_MAX)
    assert E.step_cap(64, 4, [0]) == int(E.STEP_CAP_FACTOR * 2 * E.BOUT_STEPS_MAX)
    assert E.step_cap(13, 5, [7]) == int(E.STEP_CAP_FACTOR * 6 * E.BOUT_STEPS_MAX)


@pytest.mark.parametrize("w,d,l,void", [(10, 4, 6, 3), (5, 0, 0, 0), (0, 0, 7, 1), (3, 3, 3, 0), (0, 0, 0, 4)])
def test_entry_summary_matches_runner(w, d, l, void):
    s = E.entry_summary(w, d, l, void)
    n, p, se2 = R.entry_score(w, d, l)
    assert s["n"] == n and s["counted"] == n + void
    if n == 0:
        assert s["score"] is None and s["score_ci90"] is None
    else:
        assert s["score"] == pytest.approx(p) and s["se"] == pytest.approx(math.sqrt(se2))
        lo, hi = s["score_ci90"]
        assert 0.0 <= lo <= p <= hi <= 1.0
        assert lo == pytest.approx(max(0.0, p - 1.645 * math.sqrt(se2)))
    assert s["win"] == (w / (n + void) if n + void else None)


def test_mean_and_lb_match_promote():
    window = {"a": (10, 4, 6, 3), "b": (2, 8, 1, 0), "c": (0, 0, 9, 2)}
    ents = {k: E.entry_summary(*v) for k, v in window.items()}
    ents["na"] = dict(E.entry_summary(5, 0, 0, 0), na=True)
    ents["empty"] = E.entry_summary(0, 0, 0, 3)
    mean, lb = E.mean_and_lb(ents)
    _, rmean, rlb = R.promote({k: {"w": v[0], "d": v[1], "l": v[2], "void": v[3]} for k, v in window.items()},
                              None, 1, C.BENCH_LB_Z)
    assert mean == pytest.approx(rmean) and lb == pytest.approx(rlb)
    assert E.mean_and_lb({}) == (None, None)


def _tally(n_entries=8):
    return E.BenchTally(n_entries, "cpu", S.mix_category, S.MIX_NAMES)


def test_tally_counts_by_mix_with_sinks():
    t = _tally()
    mix = list(S.MIX_NAMES)
    rows = [  # outcome, how, fallen, entry, first_bout, tainted
        (C.OV_WIN, C.HOW_PUSH, 0, 0, 0, 0), (C.OV_WIN, C.HOW_LED, 0, 0, 0, 1), (C.OV_WIN, C.HOW_DELAYED, 1, 0, 0, 0),
        (C.OV_LOSS, C.HOW_SELF, 0, 1, 0, 0), (C.OV_LOSS, C.HOW_PUSH, 1, 1, 0, 0),
        (C.OV_DRAW_TIME, 0, 0, 2, 0, 0), (C.OV_DRAW_STALL, 0, 0, 2, 0, 0), (C.OV_DRAW_BOTH_DOWN, 0, 0, 2, 0, 0),
        (C.OV_DRAW_PIN, 0, 0, 2, 0, 0),       # the pin rule (F2): a draw of its own
        (C.OV_VOID, C.HOW_SELF, 0, 3, 0, 0), (C.OV_BROKEN, 0, 0, 3, 0, 0),
        (C.OV_NONE, 0, 0, 4, 0, 0),           # nothing ended
        (C.OV_WIN, C.HOW_PUSH, 0, 5, 1, 0),   # first bout (training only; eval counts first bouts)
        (C.OV_WIN, C.HOW_PUSH, 0, -1, 0, 0),  # an ordinary (non-bench) env
        (12, 9, 1, 6, 0, 0),                  # out-of-range codes: counted nowhere, no index error
        (C.OV_WIN, 7, 3, 7, 0, 0),            # bad how / fallen codes on a real win: clamped into the table
    ]
    cols = list(zip(*rows))
    t.update(torch.tensor(cols[0], dtype=torch.int8), torch.tensor(cols[1], dtype=torch.int8),
             torch.tensor(cols[2], dtype=torch.bool), torch.tensor(cols[3], dtype=torch.int16),
             torch.tensor(cols[4], dtype=torch.bool), torch.tensor(cols[5], dtype=torch.bool))
    m = t.matrix()
    assert len(m) == 8 and all(len(r) == len(mix) for r in m)
    assert m[0][mix.index("win_push")] == 1 and m[0][mix.index("win_led")] == 1 and m[0][mix.index("win_fallen")] == 1
    assert m[1][mix.index("loss_self")] == 1 and m[1][mix.index("loss_fallen")] == 1
    assert [m[2][mix.index(k)] for k in ("draw_time", "draw_stall", "draw_both_down", "draw_pin")] == [1, 1, 1, 1]
    assert E.wdlv_from_mix(m[2], mix) == {"w": 0, "d": 4, "l": 0, "void": 0, "broken": 0}
    assert m[3][mix.index("void")] == 1 and m[3][mix.index("broken")] == 1
    assert sum(m[4]) == 0 and sum(m[5]) == 0 and sum(m[6]) == 0 and sum(m[7]) == 1
    assert t.counted() == [3, 2, 4, 1, 0, 0, 0, 1]      # broken is not counted (stats' "counted")
    assert t.tainted_counts()[0] == 1 and sum(t.tainted_counts()) == 1
    t.update(*(torch.tensor(c) for c in ([C.OV_WIN], [C.HOW_PUSH], [False], [0], [False], [False])))
    assert t.matrix()[0][mix.index("win_push")] == 2
    t.zero()
    assert sum(map(sum, t.matrix())) == 0 and t.tainted_counts() == [0] * 8


def test_tally_inside_inference_mode():
    t = _tally()
    with torch.inference_mode():
        t.update(*(torch.tensor(c) for c in ([C.OV_LOSS], [C.HOW_PUSH], [False], [3], [False], [False])))
    assert t.counted()[3] == 1


def test_tally_quota_first_k_bouts_per_env_and_finished():
    t = _tally()
    entry = torch.tensor([0, 0, 1, 1, 1, 2, -1, 7])      # entry 2: one env; -1: an ordinary env
    k = t.set_quota(entry, 3, active=[0, 1, 2])
    assert k == [2, 1, 3, 0, 0, 0, 0, 3]                   # ceil(3 / envs of the entry); 0 without envs
    win = [C.OV_WIN] * 8

    def step(ended_mask):
        oc = torch.tensor([o if m else C.OV_NONE for o, m in zip(win, ended_mask)])
        t.update(oc, torch.full((8,), C.HOW_PUSH), torch.zeros(8, dtype=torch.bool), entry,
                 torch.zeros(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool))

    step([1, 0, 1, 1, 0, 1, 1, 1])
    assert not t.finished()
    step([1, 1, 1, 1, 1, 1, 1, 1])                        # env 0's 2nd bout counts, env 2's 2nd does not
    assert not t.finished()                               # env 1 has 1 of 2, env 5 has 2 of 3
    step([1, 1, 0, 0, 0, 1, 0, 1])
    assert t.finished(), "entry 7 is not active: its env never holds the round"
    assert t.counted()[:3] == [4, 3, 3] and t.counted()[7] == 3   # counted, but the round never waits for it
    assert [sum(r) for r in t.matrix(every=True)][:3] == [5, 5, 3], "every ended bout (the stats cross-check)"
    t.zero()
    assert sum(map(sum, t.matrix(every=True))) == 0 and not t.finished()
    assert t.set_quota(entry, 3, active=[]) and t.finished(), "no active entry: nothing to wait for"


def test_tally_sample_is_not_biased_by_bout_length():
    """The reviewer's simulation (all envs start together; checks every 48 steps): 45 % wins at 4-8 s, 20 % losses at
    5-10 s, 20 % stall draws at 10.5-12.5 s, 15 % time-ups at 20.5 s; true score 0.625. Counting every bout until
    the entry had enough gave ~0.68 at 64 envs and ~0.73 at 8 envs with a draw share near 0.19 and 0.04 (true 0.35).
    Each env's first K bouts is unbiased."""
    gen = torch.Generator().manual_seed(7)
    dt = C.CTRL_DT

    def draw(n):
        u = torch.rand(n, generator=gen)
        r = torch.rand(n, generator=gen)
        kind = torch.where(u < 0.45, 0, torch.where(u < 0.65, 1, torch.where(u < 0.85, 2, 3)))
        length = torch.where(kind == 0, 4 + 4 * r, torch.where(kind == 1, 5 + 5 * r,
                                                               torch.where(kind == 2, 10.5 + 2 * r, 20.5 + 0 * r)))
        return kind, (length / dt).long().clamp(min=1)

    codes = torch.tensor([C.OV_WIN, C.OV_LOSS, C.OV_DRAW_STALL, C.OV_DRAW_TIME])
    scores = []
    for n_env, bpe in ((64, 64), (8, 4), (8, 64)):
        for rep in range(6):
            t = _tally(1)
            entry = torch.zeros(n_env, dtype=torch.long)
            t.set_quota(entry, bpe, active=[0])
            kind, left = draw(n_env)
            for step in range(1, 200000):
                left -= 1
                end = left <= 0
                oc = torch.where(end, codes[kind], torch.full_like(kind, C.OV_NONE))
                t.update(oc, torch.full((n_env,), C.HOW_PUSH), torch.zeros(n_env, dtype=torch.bool), entry,
                         torch.zeros(n_env, dtype=torch.bool), torch.zeros(n_env, dtype=torch.bool))
                k2, l2 = draw(n_env)
                kind, left = torch.where(end, k2, kind), torch.where(end, l2, left)
                if step % 48 == 0 and t.finished():
                    break
            w = E.wdlv_from_mix(t.matrix()[0], S.MIX_NAMES)
            assert w["w"] + w["d"] + w["l"] >= bpe
            scores.append(((w["w"] + 0.5 * w["d"]) / (w["w"] + w["d"] + w["l"]), w["d"] / (w["w"] + w["d"] + w["l"])))
    score = sum(sc for sc, _ in scores) / len(scores)
    draws = sum(d for _, d in scores) / len(scores)
    assert abs(score - 0.625) < 0.03 and abs(draws - 0.35) < 0.05, (score, draws)


def test_entry_record_and_report_are_strict_json():
    mix = list(S.MIX_NAMES)
    row = [0] * len(mix)
    for k, v in (("win_push", 3), ("win_led", 2), ("loss_fallen", 1), ("draw_time", 4), ("void", 2), ("broken", 1)):
        row[mix.index(k)] = v
    rec = E.entry_record(row, mix, tainted=1)
    assert (rec["w"], rec["d"], rec["l"], rec["void"], rec["broken"]) == (5, 4, 1, 2, 1)
    assert rec["n"] == 10 and rec["counted"] == 12 and rec["ended"] == 13 and rec["tainted"] == 1
    assert rec["score"] == pytest.approx(0.7) and rec["win"] == pytest.approx(5 / 12)
    assert rec["mix"]["win_led"] == 2 and rec["mix_share"]["draw_time"] == pytest.approx(4 / 13)
    empty = E.entry_record([0] * len(mix), mix)
    assert empty["score"] is None and empty["win"] is None and empty["mix_share"]["void"] is None
    report = E.bench_report({"charger": rec, "statue": empty}, {"checkpoint": None, "complete": True})
    text = json.dumps(report, allow_nan=False)
    assert report["score_mean"] == pytest.approx(0.7) and "score_lb" in report and json.loads(text)
    row = E.sweep_row(100, "/r/model_100.pt", "/r/eval_it100", report)
    assert row["it"] == 100 and set(row["entries"]["charger"]) == {"w", "d", "l", "void", "n", "score", "win"}
    json.dumps(row, allow_nan=False)


def test_sweep_checkpoints_and_outputs(tmp_path):
    for n in (0, 50, 100, 150, 200, 1999):
        (tmp_path / f"model_{n}.pt").write_bytes(b"")
    (tmp_path / "model_x.pt").write_bytes(b"")
    (tmp_path / "pool").mkdir()
    assert [n for n, _ in E.sweep_checkpoints(tmp_path, 100)] == [100, 200]
    assert [n for n, _ in E.sweep_checkpoints(tmp_path, 50)] == [50, 100, 150, 200]
    ck = tmp_path / "model_200.pt"
    assert E.default_out(ck, "", False) == tmp_path / "eval_it200"
    assert E.default_out(ck, "side_on", False) == tmp_path / "eval_it200_side_on"
    init = E.default_out(None, "", True)
    assert init.parent.name == C.V2_EXPERIMENT_NAME and init.name.startswith("eval_init_")
    assert E.replay_env_spec("all", 64) == "0-63" and E.replay_env_spec("none", 64) is None
    assert E.replay_env_spec("0-15", 64) == "0-15"


def test_parse_args():
    a = E.parse_args(["--init"])
    assert a.init and a.replay_envs == "all" and a.bouts_per_entry == C.EVAL_BOUTS_PER_ENTRY and a.seed == C.EVAL_SEED
    s = E.parse_args(["--sweep", "/r", "--every", "50"])
    assert s.replay_envs == E.SWEEP_REPLAY_ENVS and s.every == 50
    for bad in ([], ["--init", "--checkpoint", "x"], ["--sweep", "/r", "--out", "/o"], ["--init", "--num-envs", "4"],
                ["--init", "--scenario", "nope"]):
        with pytest.raises(SystemExit):
            E.parse_args(bad)


def _actor_state(width: int, seed: int) -> dict:
    """An rsl_rl MLPModel actor_state_dict of `width` inputs (mlp.0/2/4/6 + the normalizer), torch only."""
    g = torch.Generator().manual_seed(seed)
    dims = (width, *C.HIDDEN_DIMS, C.ACT_DIM)
    state = {}
    for i in range(len(dims) - 1):
        state[f"mlp.{2 * i}.weight"] = torch.randn(dims[i + 1], dims[i], generator=g) * 0.1
        state[f"mlp.{2 * i}.bias"] = torch.zeros(dims[i + 1])
    state["obs_normalizer._mean"] = torch.zeros(1, width)
    state["obs_normalizer._std"] = torch.ones(1, width)
    return state


def test_load_round_v1_flag_comes_from_the_checkpoint(tmp_path):
    """Reviewer finding (league.py:90, server): an --entries path is tagged "path" (parse_entries) and _load_round
    passes that tag into the slot's source, so "any tag but self" gave a v2 checkpoint given by path (run B against
    run A's model_1200.pt) the v1 crouch gate. The bench slot's flag now follows the loaded network: a 71-input v2
    actor by path is not v1, a 61-input R4 checkpoint is v1 by tag or by path."""
    pytest.importorskip("mjlab.tasks")
    pytest.importorskip("microduck_challenges.tug_of_war.opponent")
    pytest.importorskip("rsl_rl")
    league = importlib.import_module("duck_sumo.v2.league")
    from duck_sumo.v2.archive import clear_cache
    from duck_sumo.v2.state import SumoStateV2

    roots = {"r4": tmp_path / "r4"}
    for d in ("r4", "runA", "copy"):
        (tmp_path / d).mkdir()
    torch.save({"actor_state_dict": _actor_state(C.OBS_DIM, 1)}, tmp_path / "r4" / "model_250.pt")
    torch.save({"actor_state_dict": _actor_state(C.V2_OBS_DIM, 2)}, tmp_path / "runA" / "model_1200.pt")
    torch.save({"actor_state_dict": _actor_state(C.OBS_DIM, 3)}, tmp_path / "copy" / "model_7.pt")
    entries = E.parse_entries(f"r4:250,{tmp_path / 'runA' / 'model_1200.pt'},{tmp_path / 'copy' / 'model_7.pt'}",
                              roots)
    assert [e["tag"] for e in entries] == ["r4", "path", "path"]
    clear_cache()
    st = SumoStateV2.create(16, "cpu", bench_mode="off")
    pool = league.LeaguePool("cpu", st)
    ev = types.SimpleNamespace(opponent=types.SimpleNamespace(pool=pool))
    out = E.Evaluator._load_round(ev, entries)
    assert all("error" not in m for m in out.values()), out
    slots = [C.BENCH_ENTRIES[e][2] for e in E.LEARNED_ENTRIES]
    assert [bool(st.slot_v1[s]) for s in slots] == [True, False, True]
    rows = {r["slot"]: r for r in pool.manifest()["slots"]}
    assert [rows[s]["v1"] for s in slots] == [True, False, True]
