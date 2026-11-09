"""duck_sumo/v2/runner.py: the promotion rule, bench rows, manifest lookup, options and std cap (pure part, laptop),
and SumoRunnerV2 itself with fake terms (server): save order (manifest before model_N.pt), the same-iteration
re-save rule, bench reports and promotion, manifest restore picking M <= N, the update wrapper inside warm_update,
the v2 std clamp, the replay setup and flush, and the runner API of the packages that have landed (stats, league,
archive, replay, opponent).

The pure tests execute only runner.py's part above its mjlab marker (tests/test_brain.py:27-32 pattern), so they run
on the laptop's Python 3.9 + torch 2.5:
    python3 -I -m pytest -q tests/v2/test_runner_v2.py
The SumoRunnerV2 tests import the whole module (mjlab, mjlab_microduck, rsl_rl) and skip without them. The rsl_rl
rollout is replaced by a loop with on_policy_runner.py:77-133's update/save schedule; the opponent, stats and
recorder terms are fakes with the plan's signatures (5.9, 5.12, 5.13), and the API tests check those signatures
against the real modules once they exist.
"""

import ast
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import SumoStateV2  # noqa: E402

RUNNER_PY = ROOT / "duck_sumo" / "v2" / "runner.py"
MARKER = "\n# >>> mjlab part <<<"
NAMES = [name for name, _, _ in C.BENCH_ENTRIES]


def _load_head() -> dict:
    """runner.py up to its mjlab marker, executed as a module namespace."""
    src = RUNNER_PY.read_text()
    assert src.count(MARKER) == 1, "runner.py must hold exactly one mjlab marker line"
    head = src.split(MARKER, 1)[0]
    ns = {"__name__": "duck_sumo_v2_runner_head", "__file__": str(RUNNER_PY)}
    exec(compile(head, str(RUNNER_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


R = _load_head()


def window(w, d, l, void=0, names=NAMES):
    return {name: {"w": w, "d": d, "l": l, "void": void} for name in names}


def expected_lb(entries, z=C.BENCH_LB_Z):
    """The rule written out independently: per-bout variance of x in {1, 1/2, 0}, se of the mean of K scores."""
    ps, se2 = [], []
    for w, d, l in entries:
        n = w + d + l
        p = (w + d / 2) / n
        ex2 = (w * 1.0 + d * 0.25) / n
        ps.append(p)
        se2.append((ex2 - p * p) / n)
    mean = sum(ps) / len(ps)
    return mean, mean - z * math.sqrt(sum(se2)) / len(ps)


# === Pure part ========================================================================================================


def test_head_is_python39_pure():
    """Ground rule 6: above the marker only stdlib, torch, numpy, v2.constants and v2.geom are imported (ast.parse
    under the laptop's 3.9 also proves the syntax)."""
    head = RUNNER_PY.read_text().split(MARKER, 1)[0]
    allowed = ("__future__", "json", "math", "os", "re", "pathlib", "typing", "torch", "numpy",
               "duck_sumo.v2.constants", "duck_sumo.v2.geom")
    modules = []
    for node in ast.walk(ast.parse(head)):
        if isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module)
    assert modules and all(m in allowed for m in modules), modules
    assert "from __future__ import annotations" in head


def test_constants_match_v1():
    from duck_sumo import constants as V1  # stdlib only

    assert R["POOL_DIRNAME"] == V1.POOL_DIRNAME
    assert R["SELFPLAY_TABLE"] == V1.SELFPLAY_TABLE
    assert C.MANIFEST_FMT.format(it=30) == "pool_it30.json"
    assert R["V2_MAX_ACTION_STD"] <= V1.MAX_ACTION_STD


def test_promote_first_report_promotes():
    ok, mean, lb = R["promote"](window(10, 4, 6, 2), None, 16, C.BENCH_LB_Z)
    assert ok
    assert mean == pytest.approx(0.6)
    assert lb == pytest.approx(expected_lb([(10, 4, 6)] * 8)[1])
    assert lb < mean


def test_promote_needs_min_n_in_every_entry():
    win = window(30, 0, 0)
    win["statue"] = {"w": 15, "d": 0, "l": 0, "void": 9}  # 15 decided < 16; voids do not count
    ok, mean, _ = R["promote"](win, None, 16, C.BENCH_LB_Z)
    assert not ok and mean == pytest.approx(1.0)
    win["statue"]["w"] = 16
    assert R["promote"](win, None, 16, C.BENCH_LB_Z)[0]


def test_promote_noisy_tie_is_not_a_gain():
    incumbent = 0.60
    ok, mean, lb = R["promote"](window(22, 5, 13), incumbent, 16, C.BENCH_LB_Z)  # p = 0.6125 over 40 bouts
    assert mean == pytest.approx(0.6125)
    assert lb == pytest.approx(expected_lb([(22, 5, 13)] * 8)[1])
    assert mean > incumbent and lb < incumbent and not ok


def test_promote_clear_gain():
    ok, mean, lb = R["promote"](window(32, 4, 4), 0.60, 16, C.BENCH_LB_Z)  # p = 0.85
    assert mean == pytest.approx(0.85) and lb > 0.60 and ok


def test_promote_lb_formula_mixed_entries():
    counts = {"a": (12, 3, 5), "b": (30, 10, 0), "c": (2, 0, 18)}
    win = {k: {"w": w, "d": d, "l": l} for k, (w, d, l) in counts.items()}  # no void key: defaults to 0
    ok, mean, lb = R["promote"](win, 0.0, 1, 2.0)
    want_mean, want_lb = expected_lb(counts.values(), z=2.0)
    assert mean == pytest.approx(want_mean) and lb == pytest.approx(want_lb)
    assert ok == (want_lb > 0.0)


def test_promote_without_draws_is_binomial():
    _, p, s2 = R["entry_score"](15.0, 0.0, 25.0)
    assert p == pytest.approx(15 / 40)
    assert s2 == pytest.approx(p * (1 - p) / 40)


def test_promote_strictly_greater():
    win = window(20, 0, 0)  # every bout a win: score 1, variance 0, lb 1
    assert not R["promote"](win, 1.0, 16, C.BENCH_LB_Z)[0]
    assert R["promote"](win, 0.999, 16, C.BENCH_LB_Z)[0]


def test_promote_empty_and_undecided():
    ok, mean, lb = R["promote"]({}, None, 16, C.BENCH_LB_Z)
    assert not ok and math.isnan(mean) and math.isnan(lb)
    ok, mean, lb = R["promote"](window(0, 0, 0, 5), None, 1, C.BENCH_LB_Z)
    assert not ok and math.isnan(mean) and math.isnan(lb)
    mixed = window(20, 0, 0)
    mixed["charger"] = {"w": 0, "d": 0, "l": 0, "void": 3}
    ok, mean, _ = R["promote"](mixed, None, 0, C.BENCH_LB_Z)  # min_n 0 still needs a decided bout
    assert not ok and mean == pytest.approx(1.0)
    mixed["charger"] = None  # n/a entries must be dropped by the caller; left in, they block promotion
    assert not R["promote"](mixed, None, 1, C.BENCH_LB_Z)[0]


def test_window_counts():
    wc = R["window_counts"]
    assert wc({"w": 3, "d": 2, "l": 1, "void": 4}) == (3.0, 2.0, 1.0, 4.0)
    assert wc({"w": 3, "d": 2, "l": 1, "v": 4}) == (3.0, 2.0, 1.0, 4.0)
    assert wc({"w": 3, "d": 2, "l": 1}) == (3.0, 2.0, 1.0, 0.0)
    assert wc({"w": torch.tensor(3.0), "d": torch.tensor(1.0), "l": 0, "void": 0}) == (3.0, 1.0, 0.0, 0.0)
    assert wc((1, 2, 3)) == (1.0, 2.0, 3.0, 0.0)
    assert wc(torch.tensor([1.0, 2.0, 3.0, 4.0])) == (1.0, 2.0, 3.0, 4.0)
    assert wc(None) is None
    assert wc({"na": True, "w": 1, "d": 0, "l": 0}) is None
    with pytest.raises(ValueError):
        wc((1, 2))
    with pytest.raises(KeyError):
        wc({"wins": 1})


def test_bench_row_is_strict_json():
    win = window(10, 4, 6, 2)
    win["aware1_hof"] = {"w": 0, "d": 0, "l": 0, "void": 0}
    win["r4_pusher"] = None
    row = R["bench_row"](100, win, 0.6, 0.5, True, None, {"score": 0.6, "it": 100, "slot": 4}, na=["aware1_hof"])
    text = json.dumps(row, allow_nan=False)
    back = json.loads(text)
    assert back["it"] == 100 and back["promoted"] is True and back["incumbent"] is None
    assert back["score_mean"] == pytest.approx(0.6) and back["score_lb"] == pytest.approx(0.5)
    e = back["entries"]["charger"]
    assert e == {"w": 10, "d": 4, "l": 6, "void": 2, "n": 20, "score": pytest.approx(0.6),
                 "win": pytest.approx(10 / 22)}
    assert e["w"].__class__ is int
    assert back["entries"]["aware1_hof"]["na"] is True and back["entries"]["aware1_hof"]["score"] is None
    assert back["entries"]["r4_pusher"] == {"na": True}
    assert back["run_best"] == {"score": 0.6, "it": 100, "slot": 4}
    nan_row = R["bench_row"](7, {}, float("nan"), float("nan"), False, 0.5)
    assert nan_row["score_mean"] is None and nan_row["score_lb"] is None and nan_row["incumbent"] == 0.5


def test_newest_manifest(tmp_path):
    nm = R["newest_manifest"]
    pool = tmp_path / "pool"
    assert nm(pool) is None  # no dir
    pool.mkdir()
    assert nm(pool) is None
    for it in (0, 10, 20, 30):
        (pool / f"pool_it{it}.json").write_text("{}")
    (pool / "pool_it40.json.tmp").write_text("{}")
    (pool / "pool_it50.pt").write_text("")  # a v1 pool file
    (pool / "pool_itx.json").write_text("{}")
    (pool / "pool_it60.json").mkdir()  # not a file
    assert nm(pool).name == "pool_it30.json"
    assert nm(pool, 30).name == "pool_it30.json"
    assert nm(pool, 25).name == "pool_it20.json"
    assert nm(pool, 9).name == "pool_it0.json"
    assert nm(pool, -1) is None
    assert R["manifest_iteration"](pool / "pool_it20.json") == 20
    assert R["manifest_iteration"](pool / "pool_it20.json.tmp") is None


def test_checkpoint_iteration():
    ci = R["checkpoint_iteration"]
    assert ci("model_30.pt") == 30
    assert ci("/a/b/model_7.pt") == 7
    assert ci(Path("x") / "model_1999.pt") == 1999
    assert ci("policy.pt") is None and ci("model_30.pt.tmp") is None


def test_runner_options():
    ro = R["runner_options"]
    assert ro({}) == {"bench_every": C.BENCH_REPORT_EVERY, "bench_min_n": C.BENCH_MIN_N}
    assert ro({C.ENV_BENCH_EVERY: "10", C.ENV_BENCH_MIN_N: " 1 "}) == {"bench_every": 10, "bench_min_n": 1}
    for bad in ("x", "0", "-3", "1.5"):
        with pytest.raises(ValueError):
            ro({C.ENV_BENCH_EVERY: bad})


def test_runner_options_from_os_environ(monkeypatch):
    monkeypatch.setenv(C.ENV_BENCH_EVERY, "10")
    monkeypatch.delenv(C.ENV_BENCH_MIN_N, raising=False)
    assert R["runner_options"]() == {"bench_every": 10, "bench_min_n": C.BENCH_MIN_N}


def test_clamp_std():
    std = torch.nn.Parameter(torch.tensor([0.1, 0.4, 0.9]))
    log_std = torch.nn.Parameter(torch.log(torch.tensor([0.1, 0.9])))
    n = R["clamp_std_"]([("distribution.std_param", std), ("distribution.log_std_param", log_std)], 0.35)
    assert n == 2
    assert torch.allclose(std.detach(), torch.tensor([0.1, 0.35, 0.35]))
    assert torch.allclose(log_std.detach().exp(), torch.tensor([0.1, 0.35]), atol=1e-6)
    assert std.requires_grad and std.grad is None


def test_clamp_std_with_floor():
    """SUMO_V2_X_MIN_STD (experiment.min_std): a floor from below as well; None keeps the cap-only clamp."""
    std = torch.nn.Parameter(torch.tensor([0.01, 0.15, 0.9]))
    log_std = torch.nn.Parameter(torch.log(torch.tensor([0.01, 0.9])))
    n = R["clamp_std_"]([("distribution.std_param", std), ("distribution.log_std_param", log_std)], 0.2, 0.1)
    assert n == 2
    assert torch.allclose(std.detach(), torch.tensor([0.1, 0.15, 0.2]))
    assert torch.allclose(log_std.detach().exp(), torch.tensor([0.1, 0.2]), atol=1e-6)
    low = torch.nn.Parameter(torch.tensor([0.01]))
    R["clamp_std_"]([("distribution.std_param", low)], 0.2, None)
    assert float(low.detach()) == pytest.approx(0.01)


def test_write_json_atomic_and_jsonl(tmp_path):
    path = tmp_path / "pool" / "pool_it5.json"
    R["write_json_atomic"](path, {"t": torch.tensor([1, 2]), "p": Path("a/b"), "x": 1.5})
    assert json.loads(path.read_text()) == {"t": [1, 2], "p": "a/b", "x": 1.5}
    assert not list(path.parent.glob("*.tmp"))
    log = tmp_path / "bench.jsonl"
    R["append_jsonl"](log, {"it": 1})
    R["append_jsonl"](log, {"it": 2, "v": torch.tensor(0.5)})
    assert [json.loads(line) for line in log.read_text().splitlines()] == [{"it": 1}, {"it": 2, "v": 0.5}]
    with pytest.raises(ValueError):
        R["append_jsonl"](log, {"bad": float("nan")})


def fake_unwrapped(nq=42):
    """The unwrapped-env attributes the runner reads besides the terms: sim.mj_model (replay files)."""
    return SimpleNamespace(sim=SimpleNamespace(mj_model=SimpleNamespace(nq=nq)), step_dt=C.CTRL_DT)


def test_selfplay_from_log():
    log = {"SelfPlay/score/all": torch.tensor([0.25, 0.75]), "SelfPlay/x": 2, "Episode_Reward/win": 1.0,
           "SelfPlay/empty": torch.tensor([]), "SelfPlay/name": "a"}
    assert R["selfplay_from_log"](log) == {"SelfPlay/score/all": 0.5, "SelfPlay/x": 2.0}


# === SumoRunnerV2 with fake terms (server: mjlab, mjlab_microduck, rsl_rl) ============================================


@pytest.fixture(scope="module")
def rmod():
    pytest.importorskip("mjlab.tasks")  # first: see the runner's docstring (task plugin import order)
    pytest.importorskip("mjlab_microduck.tasks")
    pytest.importorskip("rsl_rl.runners")
    brain_before = "duck_sumo.brain" in sys.modules
    import duck_sumo.v2.runner as mod

    assert brain_before or "duck_sumo.brain" not in sys.modules  # ground rule 3
    return mod


class FakeActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(4, 3))
        self.distribution = torch.nn.Module()
        self.distribution.std_param = torch.nn.Parameter(torch.full((3,), C.INIT_ACTION_STD))


class FakeAlg:
    """PPO's runner-facing surface: actor, optimizer, learning_rate, schedule, update, get_policy, save, load."""

    def __init__(self, trace, run_dir):
        self.trace, self.run_dir = trace, Path(run_dir)
        self.actor = FakeActor()
        self.optimizer = torch.optim.SGD(self.actor.parameters(), lr=1e-4)
        self.learning_rate, self.schedule = 1e-4, "adaptive"
        self.std_after = None
        self.saves = []

    def update(self):
        frozen = not any(p.requires_grad for p in self.actor.mlp.parameters())
        self.trace.append(("update", frozen, self.learning_rate, self.schedule))
        if self.std_after is not None:
            with torch.no_grad():
                self.actor.distribution.std_param.fill_(self.std_after)
        return {"surrogate": 0.0}

    def get_policy(self):
        return self.actor

    def save(self):
        # Called by MjlabOnPolicyRunner.save right before torch.save(model_N.pt) (mjlab rl/runner.py:76-79).
        self.trace.append(("model_save",))
        self.saves.append(dict(manifests=sorted(p.name for p in (self.run_dir / "pool").glob("*.json")),
                               models=sorted(p.name for p in self.run_dir.glob("model_*.pt"))))
        return {"actor_state_dict": self.actor.state_dict()}

    def load(self, loaded_dict, load_cfg, strict):
        self.loaded = loaded_dict
        return True


class FakePool:
    def name_of(self, slot, gen):
        return f"s{slot}g{gen}"

    def table(self):
        return [{"slot": 0, "group": "scripted", "name": C.VELSTAND_NAME}]


class FakeOpponent:
    """SumoOpponentActionV2's runner API (plan 5.9)."""

    def __init__(self, trace):
        self.trace = trace
        self.pool = FakePool()
        self.archive = SimpleNamespace(self_dir=None)
        self.restored = []

    def push_snapshot(self, model, it):
        self.trace.append(("push", it))
        return 6 + it % 6

    def rotate_history(self, current_it):
        self.trace.append(("rotate", current_it))
        return [12, 13]

    def set_run_best(self, model, it, score):
        self.trace.append(("run_best", it, score))
        return 4 + (len([t for t in self.trace if t[0] == "run_best"]) + 1) % 2

    def manifest(self):
        self.trace.append(("manifest",))
        return {"slots": [{"slot": 0, "name": C.VELSTAND_NAME}], "active_bank": 0}

    def restore(self, manifest, run_dir, upto=None):
        self.trace.append(("restore",))
        self.restored.append((manifest, Path(run_dir)))
        self.upto = upto


class V1LikeOpponent:
    def push_snapshot(self, model, it):
        raise AssertionError("a v1 term must not be used as a v2 league")


class FakeStats:
    def __init__(self, trace):
        self.trace, self.windows = trace, []

    def bench_snapshot(self, clear=True):
        self.trace.append(("bench_snapshot", clear))
        return self.windows.pop(0) if self.windows else {}

    def table(self):
        return [{"slot": 0, "w": 1.0, "d": 0.0, "l": 0.0}]

    def scores(self):
        return {"SelfPlay/score/all": torch.tensor(0.5)}


class FakeRecorder:
    """SumoReplayRecorder's runner surface (plan 5.13 + WP7): out_dir, auto_flush, env_ids, source,
    flush(name_of) -> int, and prepare_dir(out_dir) with WP7's behaviour (meta.json from model_meta + env_ids +
    source, then model.mjb.gz; a model write failure only warns; then out_dir)."""

    def __init__(self, trace, alg, mj_model):
        self.trace, self.alg, self.mj_model = trace, alg, mj_model
        self.out_dir, self.auto_flush = "unset", True
        self.env_ids = list(C.REPLAY_ENV_IDS)
        self.source = "train"
        self.fail = False

    def prepare_dir(self, out_dir, write_model=True):
        from duck_sumo.v2 import replay_format as rf  # the test's stand-in (fake_replay_format)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = rf.model_meta(self.mj_model)
        meta["env_ids"], meta["source"] = list(self.env_ids), self.source
        rf.write_meta(out_dir, meta)
        if write_model:
            try:
                rf.save_model(self.mj_model, out_dir)
            except Exception as e:  # noqa: BLE001 - as WP7's prepare_dir: a warning only
                print(f"[replay-fake] model not written: {e!r}")
        self.out_dir = out_dir
        return out_dir

    def flush(self, name_of):
        frozen = not any(p.requires_grad for p in self.alg.actor.mlp.parameters())
        std = float(self.alg.actor.distribution.std_param.detach().max())
        self.trace.append(("flush", frozen, self.alg.learning_rate, self.alg.schedule, std, name_of(3, 2),
                           self.out_dir))
        if self.fail:
            raise RuntimeError("disk full")
        return 2


class PlainRecorder(FakeRecorder):
    """A recorder without prepare_dir: the runner writes the files with replay_format itself."""

    prepare_dir = None


class FakeWriter:
    def __init__(self):
        self.scalars = []

    def add_scalar(self, key, value, it):
        self.scalars.append((key, float(value), int(it)))


def make_runner(rmod, tmp_path, *, n=24, bench_min_envs=16, environ=None, opponent="v2", stats=True,
                recorder="prepare", save_interval=10):
    """A SumoRunnerV2 built without rsl_rl's __init__ (no real env or PPO): the attributes the runner and mjlab's
    save/load read, a real SumoStateV2 (WP0) and fake terms. n=24 with bench_min_envs=16 puts 8 bench envs last."""
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    trace = []
    st = SumoStateV2.create(n, "cpu", bench_mode="auto", bench_min_envs=bench_min_envs, bench_per_entry=1)
    st.slot_filled.fill_(True)
    alg = FakeAlg(trace, tmp_path)
    opp = FakeOpponent(trace) if opponent == "v2" else (V1LikeOpponent() if opponent == "v1" else None)
    terms = {} if opp is None else {"opponent": opp}
    unwrapped = fake_unwrapped()
    unwrapped.action_manager = SimpleNamespace(get_term=terms.__getitem__)
    unwrapped._sumo = st
    unwrapped.common_step_counter = 0
    unwrapped.extras = {"log": {"SelfPlay/score/all": torch.tensor(0.25)}}
    if stats:
        unwrapped._sumo_stats = FakeStats(trace)
    if recorder:
        cls = FakeRecorder if recorder == "prepare" else PlainRecorder
        unwrapped._sumo_replay = cls(trace, alg, unwrapped.sim.mj_model)
    runner = rmod.SumoRunnerV2.__new__(rmod.SumoRunnerV2)
    runner.env = SimpleNamespace(unwrapped=unwrapped)
    runner.alg = alg
    runner.cfg = {"upload_model": False, "save_interval": save_interval, "num_steps_per_env": 24}
    runner.logger = SimpleNamespace(log_dir=str(tmp_path), writer=FakeWriter(), logger_type="tensorboard",
                                    save_model=lambda *a: None)
    runner.current_learning_iteration = 0
    runner.export_policy_to_onnx = lambda *a, **k: None  # VelocityOnPolicyRunner.save's ONNX step: not tested here
    runner._init_v2(environ or {})
    return runner, trace, st


def save_at(runner, tmp_path, it):
    runner.current_learning_iteration = it
    runner.save(str(tmp_path / f"model_{it}.pt"))


def events(trace, *kinds):
    return [t for t in trace if t[0] in kinds]


@pytest.fixture
def fake_replay_format(monkeypatch):
    """A stand-in for duck_sumo.v2.replay_format (WP7): model_meta / write_meta / save_model record their calls and
    write the files under WP7's names."""
    import duck_sumo.v2 as v2pkg

    calls = {"save_model": [], "write_meta": [], "fail": False}
    mod = ModuleType("duck_sumo.v2.replay_format")
    mod.META_FILE, mod.MODEL_FILE = "meta.json", "model.mjb.gz"

    def model_meta(mj_model):
        return {"version": 1, "nq": int(mj_model.nq)}

    def save_model(mj_model, d):
        if calls["fail"]:
            raise OSError("no space left")
        calls["save_model"].append((mj_model, Path(d)))
        (Path(d) / mod.MODEL_FILE).write_bytes(b"x")

    def write_meta(d, meta):
        Path(d).mkdir(parents=True, exist_ok=True)
        calls["write_meta"].append((Path(d), dict(meta)))
        (Path(d) / mod.META_FILE).write_text(json.dumps(meta))

    mod.model_meta, mod.save_model, mod.write_meta = model_meta, save_model, write_meta
    monkeypatch.setitem(sys.modules, "duck_sumo.v2.replay_format", mod)
    monkeypatch.setattr(v2pkg, "replay_format", mod, raising=False)
    return calls


@pytest.fixture
def fake_rollout(monkeypatch, rmod):
    """rsl_rl's learn loop without the rollout: update every iteration, save at it % save_interval == 0 and after
    the last iteration (on_policy_runner.py:77-79, 108, 112, 128-133)."""
    from rsl_rl.runners import OnPolicyRunner

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        start = self.current_learning_iteration
        for it in range(start, start + num_learning_iterations):
            self.alg.update()
            self.current_learning_iteration = it
            if it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
        self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))

    monkeypatch.setattr(OnPolicyRunner, "learn", learn)


def test_server_module_matches_head(rmod):
    win = window(22, 5, 13)
    assert rmod.promote(win, 0.6, 16, C.BENCH_LB_Z) == R["promote"](win, 0.6, 16, C.BENCH_LB_Z)
    assert rmod.SumoRunnerV2.__mro__[1].__name__ == "SumoRunner"


def test_init_reads_env_overrides_once(rmod, monkeypatch):
    """__init__ passes everything to MicroduckOnPolicyRunner.__init__ (the rsl_rl constructor, stubbed here) and
    reads the bench overrides from os.environ once (plan section 2: env vars read at build time)."""
    seen = {}

    def base_init(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        seen.update(env=env, train_cfg=train_cfg, log_dir=log_dir, device=device, kwargs=kwargs)

    monkeypatch.setattr(rmod.MicroduckOnPolicyRunner, "__init__", base_init)
    monkeypatch.setenv(C.ENV_BENCH_EVERY, "7")
    monkeypatch.setenv(C.ENV_BENCH_MIN_N, "2")
    runner = rmod.SumoRunnerV2("env", {"a": 1}, "logs/x", "cpu")
    assert seen == {"env": "env", "train_cfg": {"a": 1}, "log_dir": "logs/x", "device": "cpu", "kwargs": {}}
    assert runner._v2_options == {"bench_every": 7, "bench_min_n": 2}
    monkeypatch.setenv(C.ENV_BENCH_EVERY, "9")
    assert runner._v2_options["bench_every"] == 7  # read once
    assert runner._run_best is None and runner._league_it is None


def test_save_order_manifest_before_model(rmod, tmp_path):
    runner, trace, _ = make_runner(rmod, tmp_path)
    save_at(runner, tmp_path, 10)
    kinds = [t[0] for t in trace]
    assert kinds == ["push", "rotate", "manifest", "model_save"]  # bench every 100: no report at 10
    assert runner.alg.saves[-1] == {"manifests": ["pool_it10.json"], "models": []}
    manifest = tmp_path / "pool" / "pool_it10.json"
    model = tmp_path / "model_10.pt"
    assert model.is_file() and manifest.stat().st_mtime <= model.stat().st_mtime
    data = json.loads(manifest.read_text())
    assert data["active_bank"] == 0
    assert data["runner"]["iteration"] == 10 and data["runner"]["pushed_slot"] == 10
    assert data["runner"]["rotated_slots"] == [12, 13] and data["runner"]["run_best"] is None
    assert data["runner"]["checkpoint"] == "model_10.pt"
    table = json.loads((tmp_path / "selfplay_table.json").read_text())
    assert table["iteration"] == 10 and table["pool_file"] == "pool/pool_it10.json"
    assert table["pool"][0]["name"] == C.VELSTAND_NAME and table["slots"][0]["slot"] == 0
    assert table["selfplay"] == {"SelfPlay/score/all": 0.5}  # stats.scores() wins over extras["log"]
    assert table["history"] == [{"iteration": 10, "selfplay": {"SelfPlay/score/all": 0.5}}]
    assert torch.load(model, weights_only=False)["iter"] == 10


def test_no_rotation_at_it0_and_same_iteration_twice(rmod, tmp_path):
    runner, trace, _ = make_runner(rmod, tmp_path, environ={C.ENV_BENCH_EVERY: "10", C.ENV_BENCH_MIN_N: "1"})
    runner.env.unwrapped._sumo_stats.windows = [window(5, 0, 0)]
    save_at(runner, tmp_path, 0)
    assert [t[0] for t in trace] == ["push", "manifest", "model_save"]  # no rotation, no bench at it 0
    trace.clear()
    save_at(runner, tmp_path, 10)
    save_at(runner, tmp_path, 10)  # rsl_rl's final save at the same iteration
    assert [t[0] for t in trace] == ["push", "rotate", "bench_snapshot", "run_best", "manifest", "model_save",
                                     "push", "manifest", "model_save"]
    rows = (tmp_path / C.BENCH_LOG).read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["it"] == 10


def test_bench_reports_and_promotion(rmod, tmp_path, capsys):
    runner, trace, _ = make_runner(rmod, tmp_path, environ={C.ENV_BENCH_EVERY: "10"})  # min_n 16 (default)
    stats = runner.env.unwrapped._sumo_stats
    stats.windows = [window(10, 4, 6, 2), window(22, 5, 13), window(9, 0, 0), window(32, 4, 4)]
    for it in (0, 10, 20, 30, 40):
        save_at(runner, tmp_path, it)
    assert events(trace, "bench_snapshot") == [("bench_snapshot", True)] * 4
    promotions = events(trace, "run_best")
    assert [(it, round(score, 4)) for _, it, score in promotions] == [(10, 0.6), (40, 0.85)]
    rows = [json.loads(line) for line in (tmp_path / C.BENCH_LOG).read_text().splitlines()]
    assert [r["it"] for r in rows] == [10, 20, 30, 40]
    assert [r["promoted"] for r in rows] == [True, False, False, True]  # 30: n = 9 < 16 although all wins
    assert rows[1]["incumbent"] == pytest.approx(0.6) and rows[1]["score_lb"] < 0.6 < rows[1]["score_mean"]
    assert rows[3]["run_best"]["score"] == pytest.approx(0.85) and rows[3]["run_best"]["it"] == 40
    assert set(rows[0]["entries"]) == set(NAMES)
    assert rows[0]["entries"]["charger"]["n"] == 20 and rows[0]["entries"]["charger"]["void"] == 2
    scalars = runner.logger.writer.scalars
    mean_at = {i: v for k, v, i in scalars if k == "Bench/mean"}
    assert set(mean_at) == {10, 20, 30, 40}
    assert mean_at[10] == pytest.approx(0.6) and mean_at[40] == pytest.approx(0.85)
    keys_at_20 = {k for k, _, i in scalars if i == 20}
    assert keys_at_20 == {f"Bench/{n}" for n in NAMES} | {"Bench/mean", "Bench/mean_lb", "Bench/run_best"}
    assert [v for k, v, i in scalars if k == "Bench/run_best"] == pytest.approx([0.6, 0.6, 0.6, 0.85])
    data = json.loads((tmp_path / "pool" / "pool_it40.json").read_text())
    assert data["runner"]["run_best"]["score"] == pytest.approx(0.85)
    # The promotion happens before the manifest of the same save (manifest records the new run-best).
    assert [t[0] for t in trace[-4:]] == ["bench_snapshot", "run_best", "manifest", "model_save"]
    table = json.loads((tmp_path / "selfplay_table.json").read_text())
    assert [h.get("promoted") for h in table["history"]] == [None, True, False, False, True]
    assert "bench mean" in capsys.readouterr().out


def test_bench_na_entries_are_left_out(rmod, tmp_path):
    runner, trace, st = make_runner(rmod, tmp_path, environ={C.ENV_BENCH_EVERY: "10"})
    st.slot_filled[C.SLOT_HOF_AWARE] = False  # aware1 HOF checkpoint missing at build time
    win = window(10, 4, 6)
    win["aware1_hof"] = {"w": 0, "d": 0, "l": 0, "void": 0}
    win["r4_pusher"] = None  # the snapshot itself says n/a
    runner.env.unwrapped._sumo_stats.windows = [win]
    save_at(runner, tmp_path, 10)
    row = json.loads((tmp_path / C.BENCH_LOG).read_text())
    assert row["promoted"] is True and row["score_mean"] == pytest.approx(0.6)
    assert row["entries"]["aware1_hof"]["na"] is True and row["entries"]["r4_pusher"] == {"na": True}
    assert "na" not in row["entries"]["charger"]
    assert all(k not in ("Bench/aware1_hof", "Bench/r4_pusher") for k, _, _ in runner.logger.writer.scalars)


def test_bench_na_from_opponent_bench_available(rmod, tmp_path):
    """WP4's bench_available() wins over st.slot_filled (here it marks a scripted entry, which slot_filled cannot)."""
    runner, trace, st = make_runner(rmod, tmp_path, environ={C.ENV_BENCH_EVERY: "10"})
    opp = runner.env.unwrapped.action_manager.get_term("opponent")
    opp.bench_available = lambda: [name != "matador" for name in NAMES]
    st.slot_filled[C.SLOT_HOF_AWARE] = False  # ignored: bench_available says aware1_hof is there
    win = window(10, 4, 6)
    win["matador"] = {"w": 0, "d": 0, "l": 0, "void": 0}
    runner.env.unwrapped._sumo_stats.windows = [win]
    save_at(runner, tmp_path, 10)
    row = json.loads((tmp_path / C.BENCH_LOG).read_text())
    assert row["promoted"] is True
    assert [name for name, e in row["entries"].items() if e.get("na")] == ["matador"]


def test_bench_off_means_no_report(rmod, tmp_path):
    runner, trace, _ = make_runner(rmod, tmp_path, n=8, bench_min_envs=512, environ={C.ENV_BENCH_EVERY: "10"})
    runner.env.unwrapped._sumo_stats.windows = [window(30, 0, 0)]
    save_at(runner, tmp_path, 10)
    assert not events(trace, "bench_snapshot", "run_best")
    assert not (tmp_path / C.BENCH_LOG).exists()


def test_bench_without_stats_reads_state(rmod, tmp_path):
    runner, trace, st = make_runner(rmod, tmp_path, stats=False, environ={C.ENV_BENCH_EVERY: "10"})
    st.bench_wdlv[:] = torch.tensor([20.0, 0.0, 0.0, 1.0])
    save_at(runner, tmp_path, 10)
    assert events(trace, "run_best") == [("run_best", 10, 1.0)]
    assert float(st.bench_wdlv.abs().sum()) == 0.0  # cleared at the report
    table = json.loads((tmp_path / "selfplay_table.json").read_text())
    assert table["selfplay"] == {"SelfPlay/score/all": 0.25} and table["slots"] == []  # extras["log"] fallback


def test_bench_window_failure_only_warns(rmod, tmp_path, capsys):
    runner, trace, _ = make_runner(rmod, tmp_path, environ={C.ENV_BENCH_EVERY: "10"})
    runner.env.unwrapped._sumo_stats.windows = [{"charger": {"wins": 3}}]  # malformed snapshot
    save_at(runner, tmp_path, 10)
    assert "bench report skipped" in capsys.readouterr().out
    assert (tmp_path / "model_10.pt").is_file() and not events(trace, "run_best")


def test_manifest_failure_raises_before_model(rmod, tmp_path):
    runner, trace, _ = make_runner(rmod, tmp_path)
    (tmp_path / "pool").write_text("a file where the pool dir should be")
    with pytest.raises(OSError):
        save_at(runner, tmp_path, 10)
    assert not (tmp_path / "model_10.pt").exists()


def write_manifests(run_dir, its, run_best_at=None):
    for it in its:
        best = {"score": 0.7, "it": it, "slot": 5} if run_best_at == it else None
        R["write_json_atomic"](run_dir / "pool" / f"pool_it{it}.json",
                               {"tag": f"m{it}", "runner": {"iteration": it, "run_best": best}})


def write_checkpoint(path, it):
    torch.save({"iter": it, "infos": {"env_state": {"common_step_counter": it * 24}},
                "actor_state_dict": {}, "critic_state_dict": {}}, path)


def test_load_restores_newest_manifest_at_or_below_n(rmod, tmp_path, capsys):
    run = tmp_path / "old_run"
    run.mkdir()
    write_manifests(run, (0, 10, 20, 30), run_best_at=20)
    for it in (5, 20, 25):
        write_checkpoint(run / f"model_{it}.pt", it)
    runner, trace, st = make_runner(rmod, tmp_path / "new_run")
    opp = runner.env.unwrapped.action_manager.get_term("opponent")
    infos = runner.load(str(run / "model_20.pt"))
    assert runner.current_learning_iteration == 20 and runner.env.unwrapped.common_step_counter == 480
    assert infos["env_state"]["common_step_counter"] == 480
    manifest, run_dir = opp.restored[-1]
    assert manifest == {"tag": "m20"} and run_dir == run.resolve()  # the runner section is not passed on
    assert opp.upto == 20, "the archive's self lineage caps this dir at the restored iteration"
    assert runner._run_best == {"score": 0.7, "it": 20, "slot": 5} and runner._league_it == 20
    assert bool(st.tainted.all())
    runner.load(str(run / "model_25.pt"))
    assert opp.restored[-1][0] == {"tag": "m20"}
    runner.load(str(run / "model_5.pt"))
    assert opp.restored[-1][0] == {"tag": "m0"} and runner._run_best is None and runner._league_it == 0
    assert "league <-" in capsys.readouterr().out


def test_load_warns_on_warm_start(rmod, tmp_path, capsys, monkeypatch):
    write_manifests(tmp_path, (10,))
    write_checkpoint(tmp_path / "model_10.pt", 10)
    runner, _, _ = make_runner(rmod, tmp_path)
    monkeypatch.setenv("MICRODUCK_WARM_START", "1")
    runner.load(str(tmp_path / "model_10.pt"))
    assert "MICRODUCK_WARM_START is set" in capsys.readouterr().out
    monkeypatch.setenv("MICRODUCK_WARM_START", "0")
    runner.load(str(tmp_path / "model_10.pt"))
    assert "MICRODUCK_WARM_START is set" not in capsys.readouterr().out


def test_load_without_manifest_keeps_league(rmod, tmp_path, capsys):
    write_checkpoint(tmp_path / "model_10.pt", 10)
    runner, trace, st = make_runner(rmod, tmp_path)
    runner.load(str(tmp_path / "model_10.pt"))
    assert not events(trace, "restore") and not bool(st.tainted.any())
    assert "keeping the build-time league" in capsys.readouterr().out


def test_load_falls_back_to_league_run_best(rmod, tmp_path):
    R["write_json_atomic"](tmp_path / "pool" / "pool_it10.json", {"run_best": {"slot": 4, "it": 10, "score": 0.66}})
    write_checkpoint(tmp_path / "model_10.pt", 10)
    runner, _, _ = make_runner(rmod, tmp_path)
    runner.load(str(tmp_path / "model_10.pt"))
    assert runner._run_best == {"score": 0.66, "it": 10, "slot": 4} and runner._league_it == 10


def test_load_with_a_relative_path_and_a_lost_run_best(rmod, tmp_path, capsys, monkeypatch):
    """mjlab's resume path is cwd-relative: the run dir reaches the opponent resolved. And when the run-best
    checkpoint did not load (LeaguePool.restore leaves run_best slot None), the restored incumbent score is dropped,
    so it cannot block every later promotion with no run-best opponent in the league."""
    run = tmp_path / "logs" / "R1"
    run.mkdir(parents=True)
    write_manifests(run, (20,), run_best_at=20)
    write_checkpoint(run / "model_20.pt", 20)
    runner, _, _ = make_runner(rmod, tmp_path / "R2")
    opp = runner.env.unwrapped.action_manager.get_term("opponent")
    opp.pool.run_best = {"slot": 5, "it": 20, "score": 0.7}                  # loaded: kept
    monkeypatch.chdir(tmp_path)
    runner.load("logs/R1/model_20.pt")
    assert opp.restored[-1][1] == run.resolve() and opp.restored[-1][1].is_absolute()
    assert runner._run_best == {"score": 0.7, "it": 20, "slot": 5}
    opp.pool.run_best = {"slot": None, "it": 20, "score": 0.7}               # its file was gone
    runner.load("logs/R1/model_20.pt")
    assert runner._run_best is None and "not in the restored league" in capsys.readouterr().out


def test_resume_resave_does_not_rotate_again(rmod, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_manifests(run, (100,), run_best_at=100)
    write_checkpoint(run / "model_100.pt", 100)
    runner, trace, _ = make_runner(rmod, tmp_path / "resumed", environ={C.ENV_BENCH_EVERY: "100"})
    runner.env.unwrapped._sumo_stats.windows = [window(30, 0, 0)]
    runner.load(str(run / "model_100.pt"))
    trace.clear()
    save_at(runner, tmp_path / "resumed", 100)  # the re-run of iteration 100
    assert [t[0] for t in trace] == ["push", "manifest", "model_save"]
    save_at(runner, tmp_path / "resumed", 150)
    assert events(trace, "rotate") == [("rotate", 150)]


def test_learn_wrapper_inside_warm_update_with_v2_std_cap(rmod, tmp_path, monkeypatch, fake_replay_format,
                                                          fake_rollout):
    from duck_sumo.constants import ACTOR_FREEZE_ITERS, CRITIC_WARMUP_LR, LEARNING_RATE

    monkeypatch.setattr(rmod, "V2_MAX_ACTION_STD", 0.35)  # the G1 fallback cap, below v1's 0.5
    runner, trace, _ = make_runner(rmod, tmp_path)
    original = runner.alg.update
    runner.alg.std_after = 0.9  # PPO pushes the std up every update
    runner.learn(30)
    updates, flushes = events(trace, "update"), events(trace, "flush")
    assert len(updates) == len(flushes) == 30
    seq = [t[0] for t in trace if t[0] in ("update", "flush")]
    assert seq == ["update", "flush"] * 30  # each flush right after its own update
    for i, (u, f) in enumerate(zip(updates, flushes)):
        frozen = i < ACTOR_FREEZE_ITERS
        assert u[1] == frozen and f[1] == frozen, i  # the flush runs inside warm_update's freeze
        lr = CRITIC_WARMUP_LR if frozen else LEARNING_RATE
        assert f[2] == pytest.approx(lr) and f[3] == ("fixed" if frozen else "adaptive"), i
        assert f[4] == pytest.approx(0.35), i  # the v2 clamp ran before the flush
        assert f[5] == "s3g2"  # the pool's name_of
    assert float(runner.alg.actor.distribution.std_param.detach().max()) == pytest.approx(0.35)
    assert runner.alg.update == original  # both wrappers removed after learn
    replay_dir = tmp_path.resolve() / C.REPLAY_DIRNAME
    rec = runner.env.unwrapped._sumo_replay
    assert rec.out_dir == replay_dir and rec.auto_flush is False
    assert [d for _, d in fake_replay_format["save_model"]] == [replay_dir]
    (meta_dir, meta), = fake_replay_format["write_meta"]
    assert meta_dir == replay_dir and meta == {"version": 1, "nq": 42, "env_ids": list(C.REPLAY_ENV_IDS),
                                               "source": "train"}
    assert runner.env.unwrapped.action_manager.get_term("opponent").archive.self_dir == tmp_path.resolve()
    for it in (0, 10, 20, 29):
        assert (tmp_path / f"model_{it}.pt").is_file() and (tmp_path / "pool" / f"pool_it{it}.json").is_file()
    assert events(trace, "rotate") == [("rotate", 10), ("rotate", 20), ("rotate", 29)]


def test_learn_default_cap_and_v1_clamp(rmod, tmp_path, fake_replay_format, fake_rollout):
    runner, trace, _ = make_runner(rmod, tmp_path)
    runner.alg.std_after = 0.9
    runner.learn(3)
    assert float(runner.alg.actor.distribution.std_param.detach().max()) == pytest.approx(min(C.V2_MAX_ACTION_STD, 0.5))


def test_learn_low_sigma_switches_cap_and_floor(rmod, tmp_path, monkeypatch, fake_replay_format, fake_rollout,
                                                capsys):
    """Stalling-fix round 2: SUMO_V2_X_MAX_STD 0.2 with SUMO_V2_X_INIT_STD 0.15, and the floor SUMO_V2_X_MIN_STD 0.1
    holds the std inside [0.1, 0.2] whichever way PPO pushes it."""
    monkeypatch.setenv("SUMO_V2_X_INIT_STD", "0.15")
    monkeypatch.setenv("SUMO_V2_X_MAX_STD", "0.2")
    monkeypatch.setenv("SUMO_V2_X_MIN_STD", "0.1")
    runner, trace, _ = make_runner(rmod, tmp_path)
    runner.alg.std_after = 0.01   # PPO pulls the std towards 0 every update
    runner.learn(3)
    std = runner.alg.actor.distribution.std_param.detach()
    assert torch.allclose(std, torch.full_like(std, 0.1))
    out = capsys.readouterr().out
    assert "action std capped at 0.2 and floored at 0.1" in out and "init std 0.15" in out, out


@pytest.mark.parametrize("kind", ["prepare", "plain"])
def test_replay_setup_failure_disables_but_flush_discards(rmod, tmp_path, capsys, fake_replay_format,
                                                          fake_rollout, kind):
    """prepare_dir only warns when the model cannot be written (WP7); without it save_model raises. Either way the
    runner disables the replay (plan 5.14 step 1) and the recorder's flush discards (out_dir None)."""
    fake_replay_format["fail"] = True
    runner, trace, _ = make_runner(rmod, tmp_path, recorder=kind)
    runner.learn(3)
    out = capsys.readouterr().out
    assert "replay disabled" in out and ("model.mjb.gz" in out) == (kind == "prepare")
    flushes = events(trace, "flush")
    assert len(flushes) == 3 and all(f[6] is None for f in flushes)
    assert runner.env.unwrapped._sumo_replay.auto_flush is False
    assert (tmp_path / "model_2.pt").is_file()


def test_replay_setup_without_prepare_dir(rmod, tmp_path, fake_replay_format, fake_rollout):
    runner, trace, _ = make_runner(rmod, tmp_path, recorder="plain")
    runner.learn(2)
    replay_dir = tmp_path.resolve() / C.REPLAY_DIRNAME
    assert runner.env.unwrapped._sumo_replay.out_dir == replay_dir
    assert [d for _, d in fake_replay_format["save_model"]] == [replay_dir]
    (meta_dir, meta), = fake_replay_format["write_meta"]
    assert meta == {"version": 1, "nq": 42, "env_ids": list(C.REPLAY_ENV_IDS), "source": "train"}
    assert all(f[6] == replay_dir for f in events(trace, "flush"))


def test_flush_failure_warns_once_and_training_goes_on(rmod, tmp_path, capsys, fake_replay_format, fake_rollout):
    runner, trace, _ = make_runner(rmod, tmp_path)
    runner.env.unwrapped._sumo_replay.fail = True
    runner.learn(30)
    out = capsys.readouterr().out
    assert out.count("replay flush failed") == 1
    assert len(events(trace, "update")) == 30 and (tmp_path / "model_29.pt").is_file()


def test_learn_without_recorder_or_log_dir(rmod, tmp_path, fake_replay_format, fake_rollout):
    runner, trace, _ = make_runner(rmod, tmp_path, recorder=False)
    runner.learn(2)
    assert not events(trace, "flush") and not fake_replay_format["save_model"]
    runner2, trace2, _ = make_runner(rmod, tmp_path / "x")
    runner2._setup_replay(None)
    assert runner2.env.unwrapped._sumo_replay.out_dir is None


def test_v1_opponent_term_is_not_a_league(rmod, tmp_path, capsys):
    runner, trace, _ = make_runner(rmod, tmp_path, opponent="v1")
    save_at(runner, tmp_path, 10)
    assert (tmp_path / "model_10.pt").is_file() and not (tmp_path / "pool").exists()
    write_checkpoint(tmp_path / "model_10.pt", 10)
    runner.load(str(tmp_path / "model_10.pt"))
    assert capsys.readouterr().out.count("keeps no league") == 1  # warned once


def test_no_opponent_term(rmod, tmp_path):
    runner, trace, _ = make_runner(rmod, tmp_path, opponent=None)
    save_at(runner, tmp_path, 0)
    assert (tmp_path / "model_0.pt").is_file() and [t[0] for t in trace] == ["model_save"]


# === The runner API of the packages it drives (server; every package has landed, so a missing one fails) ==========


def _params(fn):
    import inspect

    return list(inspect.signature(fn).parameters)


def test_api_replay(rmod):
    import duck_sumo.v2.replay as replay
    import duck_sumo.v2.replay_format as rf
    rec = replay.SumoReplayRecorder
    assert _params(rec.flush)[:2] == ["self", "name_of"]
    assert _params(rec.prepare_dir)[:2] == ["self", "out_dir"]
    assert isinstance(getattr(rec, "out_dir", None), property) and rec.out_dir.fset is not None
    for name in ("model_meta", "write_meta", "save_model"):
        assert callable(getattr(rf, name))
    assert (rf.META_FILE, rf.MODEL_FILE) == ("meta.json", "model.mjb.gz")


def test_api_league_and_archive(rmod, tmp_path):
    import duck_sumo.v2.archive as archive
    import duck_sumo.v2.league as league
    assert _params(league.LeaguePool.name_of) == ["self", "slot", "gen"]
    assert callable(league.LeaguePool.table) and callable(league.LeaguePool.manifest)
    index = archive.ArchiveIndex({}, None)
    assert index.self_dir is None
    index.self_dir = tmp_path  # what learn() does
    assert index.self_dir == tmp_path


def test_api_opponent(rmod):
    import duck_sumo.v2.opponent as opponent
    cls = opponent.SumoOpponentActionV2
    for name in rmod.OPPONENT_API:
        assert callable(getattr(cls, name, None)), name
    assert _params(cls.push_snapshot)[1:3] == ["model", "it"]
    assert _params(cls.rotate_history)[1:2] == ["current_it"]
    assert _params(cls.set_run_best)[1:4] == ["model", "it", "score"]
    assert _params(cls.restore)[1:3] == ["manifest", "run_dir"]


def test_real_stats_bench_snapshot_drives_promotion(rmod, tmp_path):
    """WP6's StatsCore.bench_snapshot output (its real format) through the runner's window, rule and row."""
    import duck_sumo.v2.stats as stats_mod
    runner, trace, st = make_runner(rmod, tmp_path, stats=False, environ={C.ENV_BENCH_EVERY: "10"})
    core = stats_mod.StatsCore(st, "cpu")
    runner.env.unwrapped._sumo_stats = SimpleNamespace(bench_snapshot=core.bench_snapshot, table=core.table,
                                                       scores=core.scores)
    st.bench_wdlv[:] = torch.tensor([12.0, 4.0, 4.0, 3.0])  # p = 0.7, n = 20 per entry
    st.slot_filled[C.SLOT_BENCH_PUSHER] = False  # r4_pusher n/a
    save_at(runner, tmp_path, 10)
    assert events(trace, "run_best") == [("run_best", 10, pytest.approx(0.7))]
    assert float(st.bench_wdlv.abs().sum()) == 0.0
    row = json.loads((tmp_path / C.BENCH_LOG).read_text())
    assert row["entries"]["charger"] == {"w": 12, "d": 4, "l": 4, "void": 3, "n": 20, "score": pytest.approx(0.7),
                                         "win": pytest.approx(12 / 23)}
    assert row["entries"]["r4_pusher"]["na"] is True
    table = json.loads((tmp_path / "selfplay_table.json").read_text())
    assert table["slots"] and all(isinstance(v, float) for v in table["selfplay"].values())
