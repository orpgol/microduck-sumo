"""The v2 scripts' own logic (laptop, Python 3.9; no mjlab): which tree they import from, how smoke_v2 reads a
pytest run, and how s1 finds and checks its G1 reference.
    python3 -I -m pytest -q tests/v2/test_scripts_v2.py
"""

import importlib.util
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2 import constants as C  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra)
    return env


@pytest.fixture
def other_tree(tmp_path):
    """A v2-shaped checkout elsewhere whose constants say V2_RUN_NAME = 'OTHER_TREE'."""
    v2 = tmp_path / "other" / "duck_sumo" / "v2"
    v2.mkdir(parents=True)
    (v2.parent / "__init__.py").write_text("")
    (v2 / "__init__.py").write_text("")
    (v2 / "constants.py").write_text("V2_RUN_NAME = 'OTHER_TREE'\nENV_ROOT = 'SUMO_ROOT'\n")
    return tmp_path / "other"


# --- $SUMO_ROOT never changes where the code comes from ------------------------------------------------------------


@pytest.mark.parametrize("script", ["eval_v2", "smoke_v2"])
def test_scripts_import_v2_from_their_own_tree(script, other_tree):
    """SUMO_ROOT used to be put on sys.path ahead of the script's tree: the v1 tree there hid duck_sumo.v2, another
    checkout's v2 code ran under this tree's checks."""
    code = (f"import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('m', {str(SCRIPTS / (script + '.py'))!r})\n"
            f"m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            f"print(m.C.__file__); print(m.C.V2_RUN_NAME); print(m.ROOT)\n")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         env=_env(SUMO_ROOT=str(other_tree)), timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    file, run_name, root = out.stdout.split()[:3]
    assert Path(file).resolve().is_relative_to(ROOT)          # Python >= 3.9 (laptop 3.9, server 3.12)
    assert run_name == C.V2_RUN_NAME != "OTHER_TREE" and Path(root) == ROOT


@pytest.mark.parametrize("script", ["eval_v2", "smoke_v2", "smoke_getup"])
def test_scripts_refuse_a_sumo_root_that_names_another_tree(script, other_tree):
    args = ["--help"] if script != "smoke_getup" else ["g0", "--out", str(other_tree / "x.json")]
    out = subprocess.run([sys.executable, "-I", str(SCRIPTS / f"{script}.py")] + args, capture_output=True,
                         text=True, env=_env(SUMO_ROOT=str(other_tree)), timeout=120)
    assert out.returncode != 0 and "is not this script's tree" in out.stderr, out.stderr[-2000:]
    assert not (other_tree / "x.json").exists() and not (other_tree / "logs").exists()


def test_eval_v2_runs_with_sumo_root_naming_its_tree():
    out = subprocess.run([sys.executable, "-I", str(SCRIPTS / "eval_v2.py"), "--help"], capture_output=True,
                         text=True, env=_env(SUMO_ROOT=str(ROOT)), timeout=120)
    assert out.returncode == 0 and "--bouts-per-entry" in out.stdout


def test_train_script_refuses_before_importing_mjlab(other_tree):
    out = subprocess.run([sys.executable, "-I", str(SCRIPTS / "train_sumo_v2.py")], capture_output=True, text=True,
                         env=_env(SUMO_ROOT=str(other_tree)), timeout=120)
    assert out.returncode != 0 and "is not this script's tree" in out.stderr


# --- smoke_v2: a skipped test is a test that never ran ---------------------------------------------------------------

S = _load("smoke_v2")


def test_pytest_counts_and_verdict():
    assert S.pytest_counts("....\n576 passed in 80.12s (0:01:20)\n") == {"passed": 576}
    text = ("..s\nSKIPPED [1] tests/v2/test_replay.py:1062: test port 8095 is busy\n"
            "433 passed, 2 skipped, 1 warning in 61.46s (0:01:01)\n")
    assert S.pytest_counts(text) == {"passed": 433, "skipped": 2, "warnings": 1}
    ok, detail = S.pytest_verdict(0, text)
    assert not ok and "never ran" in detail and "port 8095 is busy" in detail
    assert S.pytest_verdict(0, "1 passed in 9.0s\n", expect_passed=1)[0]
    assert not S.pytest_verdict(0, "1 skipped in 0.1s\n", expect_passed=1)[0], "s4's synthetic bout skipped = FAIL"
    assert not S.pytest_verdict(0, "2 passed in 1s\n", expect_passed=1)[0]
    assert not S.pytest_verdict(1, "3 failed, 5 passed in 1s\n")[0]
    assert not S.pytest_verdict(0, "1 passed, 1 error in 1s\n")[0]
    assert not S.pytest_verdict(0, "no tests ran in 0.01s\n")[0]
    assert S.pytest_verdict(0, "576 passed, 3 warnings in 80s\n")[0]


# --- s1's G1 reference -----------------------------------------------------------------------------------------------


def _g1_json(path: Path, variants=("A", "B"), passed=("A",), std=None, push=0.93, cmd_pause=True,
             floor=C.G1_FLOOR_HALF_EXTENT_M):
    std = C.V2_MAX_ACTION_STD if std is None else std
    out = {"stage": "g1", "variants": {}, "decision": "A passes: keep the defaults"}
    if cmd_pause is not None:
        out["cmd_pause"] = cmd_pause
    if floor is not None:
        out["floor_half_extent_m"] = floor
    solvers = {"A": ("groundcontact", [10, 20]), "B": ("allcollisions", [10, 20]), "C": ("allcollisions", [30, 50])}
    for v in variants:
        checks = [{"name": "rise: push falls >= 90%", "value": push}, {"name": "rise: sigma 0.3 families >= 85%",
                                                                         "value": 0.9},
                  {"name": "sigma 0.5 rise >= 80% (decides V2_MAX_ACTION_STD)", "value": 0.82}]
        out["variants"][v] = {"collision": solvers[v][0], "solver": solvers[v][1],
                              "verdict": {"checks": checks, "passed": v in passed, "max_action_std": std}}
    path.write_text(json.dumps(out))
    return path


def _args(**kw):
    base = dict(g1_json="", no_g1=False, g1_variant="A")
    base.update(kw)
    return Namespace(**base)


A_OPTS = {"collision": "groundcontact", "solver": (10, 20)}


def test_g1_reference_missing_is_a_fail_not_a_silent_skip(tmp_path, capsys):
    rep = S.Report()
    ok, ref = S._g1_reference(_args(), rep, A_OPTS, search_dir=tmp_path / "logs" / "getup_gate")
    assert not ok and ref is None and rep.failed and "--g1-json" in capsys.readouterr().out
    rep = S.Report()
    ok, ref = S._g1_reference(_args(no_g1=True), rep, A_OPTS, search_dir=tmp_path)
    assert ok and ref is None and not rep.failed
    assert "learner get-up >= G1 - 10 points" in capsys.readouterr().out, "--no-g1 names what it skips"
    rep = S.Report()
    ok, _ = S._g1_reference(_args(g1_json=str(tmp_path / "nope.json")), rep, A_OPTS)
    assert not ok and rep.failed


def test_g1_reference_found_and_checked(tmp_path):
    gate = tmp_path / "gate" / "logs" / "getup_gate"
    gate.mkdir(parents=True)
    path = _g1_json(gate / "g1_2026-11-01_10-00-00.json")
    rep = S.Report()
    ok, ref = S._g1_reference(_args(g1_json=str(path)), rep, A_OPTS)
    assert ok and not rep.failed and ref["push"] == pytest.approx(0.93) and ref["sigma0.3"] == pytest.approx(0.9)
    ok, ref2 = S._g1_reference(_args(), S.Report(), A_OPTS, search_dir=gate)   # the newest g1_*.json of a tree
    assert ok and ref2 == ref
    for kw, opts, why in ((dict(g1_variant="C"), A_OPTS, "not run"),
                          (dict(g1_variant="B"), {"collision": "allcollisions", "solver": (10, 20)}, "A passed"),
                          (dict(), {"collision": "allcollisions", "solver": (10, 20)}, "env differs"),
                          (dict(), {"collision": "groundcontact", "solver": (30, 50)}, "solver differs")):
        rep = S.Report()
        assert S._g1_reference(_args(g1_json=str(path), **kw), rep, opts) == (False, None), why
        assert rep.failed, why
    failed_a = _g1_json(tmp_path / "g1_fail.json", passed=("B",))
    assert S._g1_reference(_args(g1_json=str(failed_a)), S.Report(), A_OPTS)[0] is False   # A did not pass
    ok, _ = S._g1_reference(_args(g1_json=str(failed_a), g1_variant="B"), S.Report(),
                            {"collision": "allcollisions", "solver": [10, 20]})
    assert ok, "A failed and B passed: D1 may pick B"
    other_std = _g1_json(tmp_path / "g1_std.json", std=0.35 if C.V2_MAX_ACTION_STD != 0.35 else 0.5)
    assert S._g1_reference(_args(g1_json=str(other_std)), S.Report(), A_OPTS)[0] is False   # [g1] not written


def test_g1_reference_refuses_a_json_without_the_command_pause(tmp_path, capsys):
    """The run pauses the learner's command while it is down (G1 calibration), so a G1 JSON that ran without the
    pause (the first G1 run's, no cmd_pause key; or --no-cmd-pause, false) is not a reference: a clear FAIL."""
    for cmd_pause in (None, False):
        path = _g1_json(tmp_path / f"g1_{cmd_pause}.json", cmd_pause=cmd_pause)
        rep = S.Report()
        assert S._g1_reference(_args(g1_json=str(path)), rep, A_OPTS) == (False, None)
        out = capsys.readouterr().out
        assert rep.failed and "cmd_pause" in out and "smoke_getup.py g1 --variants A" in out
    ok, ref = S._g1_reference(_args(g1_json=str(_g1_json(tmp_path / "g1_ok.json"))), S.Report(), A_OPTS)
    assert ok and ref["push"] == pytest.approx(0.93)


def test_g1_reference_refuses_a_json_from_v1s_small_floor(tmp_path, capsys):
    """G1 review: on v1's +-1.5 m floor the gate's walkers left it and fell into the void, so a G1 JSON without
    floor_half_extent_m >= G1_FLOOR_HALF_EXTENT_M (the first run's, or one from a tree without the fix) is refused."""
    for floor in (None, 1.5, C.G1_FLOOR_HALF_EXTENT_M - 0.5):
        path = _g1_json(tmp_path / f"g1_floor_{floor}.json", floor=floor)
        rep = S.Report()
        assert S._g1_reference(_args(g1_json=str(path)), rep, A_OPTS) == (False, None), floor
        out = capsys.readouterr().out
        assert rep.failed and "floor" in out and "smoke_getup.py g1 --variants A" in out
    ok, _ = S._g1_reference(_args(g1_json=str(_g1_json(tmp_path / "g1_big.json"))), S.Report(), A_OPTS)
    assert ok


def _gate_head():
    """duck_sumo/v2/getup_gate.py above its mjlab marker (pure), as tests/v2/test_getup_gate.py loads it."""
    import types
    path = ROOT / "duck_sumo" / "v2" / "getup_gate.py"
    mod = types.ModuleType("duck_sumo_v2_getup_gate_head_scripts")
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    exec(compile(path.read_text().split("\n# >>> mjlab part <<<", 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102
    return mod


def _gate_rows(G, walk=None, kick=(21, 20), ctrl=(21, 15)):
    """Summary rows as GateMetrics.summary() writes them now (n_valid, off_floor, censored, pause). walk:
    {family: (fell, rose, off_floor)} for the sigma-0 walk families; kick / ctrl: (fell, rose) of the paused
    kickwalk family and its no-pause control."""
    walk = walk or {}
    rows = []
    for f in G.g1_families((0.3, 0.5)):
        kind = G.KINDS[f.kind]
        off = 0
        if kind == "walk":
            fell, rose, off = walk.get(f.name, (0, 0, 0))
            den = fell
        elif kind == "push":
            fell, rose, den = 20, 19, 20
        elif kind == "kickwalk":
            fell, rose = kick if f.pause else ctrl
            den = fell
        else:
            fell, rose, den = 24, 24, 24
        rows.append({"family": f.name, "kind": kind, "sigma": f.sigma, "pause": f.pause, "n": 24,
                     "n_valid": 24 - off, "off_floor": off, "censored": 0, "censored_rose": 0, "fell": fell,
                     "pre_kick_fell": 0, "rose": rose, "rise_den": den, "rise_rate": rose / den if den else None,
                     "rise_8s": rose, "t_rise": [1.0] * rose, "t_rise_p50": 1.0, "t_rise_p90": 1.0,
                     "twist": list(f.twist), "head_yaw": f.head_yaw, "vx": 0.18 if f.twist[0] else 0.0, "vy": 0.0,
                     "wz": f.twist[2] * 1.2, "lin_err": 0.2, "ang_err": 0.1, "head_err": 0.08,
                     "steady_steps": 1000.0, "nan": 0, "opp_fell": 0, "paused_steps": 0, "fall_steps": []})
    return rows


def _write_g1(path, verdict, rows):
    data = {"stage": "g1", "cmd_pause": True, "floor_half_extent_m": C.G1_FLOOR_HALF_EXTENT_M,
            "decision": "A passes" if verdict["passed"] else "no variant passes",
            "variants": {"A": {"collision": "groundcontact", "solver": [10, 20], "verdict": verdict, "rows": rows}}}
    path.write_text(json.dumps(data))
    return path


def test_g1_reference_reads_a_real_verdict_with_the_gating_rules(tmp_path):
    """Verdicts built by gate_verdict on rows as the fixed harness writes them. (1) The walkers that left the old
    1.5 m floor are off_floor (excluded, reported), one on-floor walking fall rose, the paused kickwalk family rose
    20/21 and the no-pause control 15/21 (INFO): `passed`, and s1 reads the push and sigma rates. (2) The paused
    kickwalk family rising 12/21 fails a gating rule: s1 refuses. (3) The old test's assumption, that the first run's
    14 walking falls all rose under the pause, is not data: had they been on-floor falls that did not rise (0/14,
    as measured), the gating walking rise rule fails and s1 refuses."""
    G = _gate_head()
    off = {"walk_vx0.4": (1, 1, 10), "walk_vx0.3": (0, 0, 1), "walk_vx0.3_head+0.8": (0, 0, 1),
           "walk_vx0.3_head-0.8": (0, 0, 2)}
    rows = _gate_rows(G, off)
    verdict = G.gate_verdict(rows, {"peak_world": 31, "peak_nefc": 155}, 200, 1500)
    names = {c["name"]: c for c in verdict["checks"]}
    assert verdict["passed"] is True, [c for c in verdict["checks"] if c["blocking"] and not c["ok"]]
    floor = next(c for k, c in names.items() if k.startswith("no env left the floor"))
    assert floor["blocking"] is False and floor["value"] == 14.0
    ctrl = next(c for k, c in names.items() if "control, no pause" in k)
    assert ctrl["blocking"] is False and ctrl["value"] == pytest.approx(15 / 21)
    ok, ref = S._g1_reference(_args(g1_json=str(_write_g1(tmp_path / "g1_real.json", verdict, rows))), S.Report(),
                              A_OPTS)
    assert ok and ref["push"] == pytest.approx(19 / 20) and ref["sigma0.3"] == pytest.approx(
        names["rise: sigma 0.3 families >= 85%"]["value"])
    rows = _gate_rows(G, off, kick=(21, 12))
    verdict = G.gate_verdict(rows, {"peak_world": 31, "peak_nefc": 155}, 200, 1500)
    assert verdict["passed"] is False
    assert S._g1_reference(_args(g1_json=str(_write_g1(tmp_path / "g1_kick.json", verdict, rows))), S.Report(),
                           A_OPTS)[0] is False
    first = {"walk_vx0.4": (10, 0, 0), "walk_vx0.3": (1, 0, 0), "walk_vx0.3_head+0.8": (1, 0, 0),
             "walk_vx0.3_head-0.8": (2, 0, 0)}
    rows = _gate_rows(G, first)
    verdict = G.gate_verdict(rows, {"peak_world": 31, "peak_nefc": 155}, 200, 1500)
    rise = {c["name"]: c for c in verdict["checks"]}["rise: walking falls (command paused) >= 90%"]
    assert rise["blocking"] and rise["value"] == 0.0 and verdict["passed"] is False
    assert S._g1_reference(_args(g1_json=str(_write_g1(tmp_path / "g1_first.json", verdict, rows))), S.Report(),
                           A_OPTS)[0] is False


def test_g1_relative_check_lines(capsys):
    rep = S.Report()
    S._g1_relative(rep, "[det]", "learner get-up >= G1 - 10 points", 9, 10, 0.95, "push")
    S._g1_relative(rep, "[det]", "learner get-up >= G1 - 10 points", 7, 10, 0.95, "push")
    S._g1_relative(rep, "[det]", "learner get-up >= G1 - 10 points", 0, 0, 0.95, "push")
    S._g1_relative(rep, "[s]", "learner get-up >= G1 - 10 points", 5, 5, None, "sigma0.35")
    out = capsys.readouterr().out
    assert len(rep.passed) == 1 and len(rep.failed) == 2 and "not applicable" in out and "no value" in out


# --- s1's check definitions (the s1 diagnosis, F4-F9): the pure helpers --------------------------------------------


def test_w_rule_is_a_floor_rounded_up_with_net_value_per_event():
    """F3 as corrected: the rule rounds UP (a floor), the current W fails only below it, and the value table says
    what ending a bout gives up (dense g^k / (1 - g)), plus the net per event with the forgone continuation."""
    w = S.w_outcome_rule(0.0489, w_now=2250.0)                  # s1_2026-11-02_06-59-04 det
    assert w["raw"] == pytest.approx(1467.0, abs=0.5) and w["floor"] == 1500.0 and w["ok"]
    assert w["margin"] == pytest.approx(2250 / 1467.0 - 1, rel=1e-3)       # 53 %
    assert w["continuation"] == pytest.approx(9.78)
    assert w["net_per_event"]["win"] == pytest.approx(35.22, abs=0.01)
    assert w["net_per_event"]["loss"] == pytest.approx(-54.78, abs=0.01)
    assert w["net_per_event_at_floor"]["win"] == pytest.approx(20.22, abs=0.01)
    assert w["net_per_event_at_floor"]["loss"] == pytest.approx(-39.78, abs=0.01)
    given_up = [w["value_table"][k]["dense_given_up_by_ending"] for k in ("2s", "5s", "10s")]
    assert given_up == pytest.approx([5.92, 2.79, 0.80], abs=0.01)
    before = [w["value_table"][k]["dense_collected_before"] for k in ("2s", "5s", "10s")]
    assert before == pytest.approx([3.86, 6.99, 8.98], abs=0.01)
    s3 = S.w_outcome_rule(0.04332, w_now=1250.0)               # sigma 0.3: raw 1299.5 -> floor 1500, not 1250
    assert s3["floor"] == 1500.0 and not s3["ok"], "round to nearest gave 1250, below its own raw value"
    assert S.w_outcome_rule(0.05, w_now=1500.0)["ok"]          # raw exactly 1500
    assert S.w_outcome_rule(0.02, w_now=1000.0)["floor"] == 1000.0     # clamped up to 1000
    big = S.w_outcome_rule(0.12, w_now=2250.0)
    assert big["above_clamp"] and big["floor"] == 3000.0 and not big["ok"]


def test_weighted_quantiles_and_histograms():
    assert S.weighted_quantile([3.0, 1.0, 2.0], [1, 1, 1], 0.5) == 2.0
    assert S.weighted_quantile([1.0, 2.0], [3.0, 1.0], 0.5) == 1.0
    assert S.weighted_quantile([1.0], [0.0], 0.5) is None
    # group 1 has 3 fast samples, group 0 one slow one: unweighted p25 is fast-heavy, GROUP_PROBS-weighted not
    vals, groups = [0.02, 0.2, 0.21, 0.22], [0, 1, 1, 1]
    q, counts = S.group_weighted_quantile(vals, groups, (0.5, 0.5), 0.25)
    assert q == 0.02 and counts == {0: 1, 1: 3}
    q, _ = S.group_weighted_quantile(vals, groups, (0.1, 0.9), 0.25)
    assert q == 0.2
    q, counts = S.group_weighted_quantile([0.1, 0.3], [0, 0], (0.25, 0.35, 0.30, 0.10), 0.5)
    assert q == 0.1 and counts == {0: 2, 1: 0, 2: 0, 3: 0}, "renormalised over the groups that have samples"
    counts = [0] * 10
    counts[2], counts[7] = 98, 2                                # bins of 0.1 over [0, 1)
    assert S.hist_quantile(counts, 0.0, 1.0, 0.98) == pytest.approx(0.25)
    assert S.hist_quantile(counts, 0.0, 1.0, 0.99) == pytest.approx(0.75)
    assert S.hist_quantile([0] * 10, 0.0, 1.0, 0.5) is None


def test_share_z_and_expected_style_draws():
    shares, z = S.share_z([25, 35, 30, 10], C.GROUP_PROBS)
    assert shares == pytest.approx([0.25, 0.35, 0.30, 0.10]) and max(z) == pytest.approx(0.0)
    _, z = S.share_z([36, 50, 0, 14], C.GROUP_PROBS)            # s1's old renormalised it-0 mix (no recent)
    assert max(z) > 3.0
    exp = S.expected_style_draws(100.0, 10.0, 300.0)
    assert len(exp) == C.STYLE_LEARNED + 1 and exp[C.STYLE_LEARNED] == 300.0
    assert exp[C.STYLE_CHARGER] == pytest.approx(100 * 0.20 + 10) and exp[C.STYLE_WANDER] == pytest.approx(5.0)
    assert sum(exp[:C.NUM_SCRIPTED]) == pytest.approx(110.0)


def _fall(env, bout, onset, rose, **kw):
    f = {"env": env, "bout_no": bout, "onset": onset, "rose": float(rose), "still": 0.0, "outcome": 0.0,
         "pin_steps": 0.0, "pre": 0.0, "contact_steps": 0.0}
    f.update(kw)
    return f


def test_g1_censored_getups_use_g1s_own_rule():
    """F7: G1's censoring (getup_gate.py:540-545) drops every fall whose onset is too late for a 5 s rise plus the
    0.5 s hold before the end, risen or not; s1 applies it per bout end."""
    assert S.G1_SCORED_TAIL_STEPS == 274
    ends = {(0, 1): 1000.0, (1, 1): 500.0}
    falls = [_fall(0, 1, 100, True), _fall(0, 1, 726, False),     # scored: 726 = 1000 - 274
             _fall(0, 1, 727, True), _fall(0, 1, 900, False),     # censored: one rose, one not
             _fall(1, 1, 300, False), _fall(5, 1, 10, True)]      # censored (500 - 274 = 226); no bout row
    g = S.g1_censored_getups(falls, ends)
    assert (g["scored"], g["rose"], g["censored"], g["censored_rose"], g["orphan"]) == (2, 1, 3, 1, 1)
    assert g["rate"] == 0.5 and [f["onset"] for f in g["failed"]] == [726]
    assert S.unrisen_cause(_fall(0, 1, 0, False, still=1.0)) == "statue"
    assert S.unrisen_cause(_fall(0, 1, 0, False, outcome=float(C.OV_LOSS), pin_steps=80.0)) == "ring-out while down"
    assert S.unrisen_cause(_fall(0, 1, 0, False, outcome=float(C.OV_DRAW_BOTH_DOWN), pin_steps=50.0)) == "pile-up/pin"
    assert S.unrisen_cause(_fall(0, 1, 0, False, outcome=float(C.OV_DRAW_TIME))) == "stall (no pin)"


def test_side_on_acquisition_population():
    """F8: gated over side-on bouts the camera alone decides: no contact and no learner fall before the acquisition,
    and the outcome known (acquired, or the bout lasted 5 s past the learner's release)."""
    def row(hit, end, contact=-1, fall=-1, release=0):
        return {"first_hit": hit, "bout_step": end, "first_contact_step": contact, "first_fall_raw": fall,
                "release_self": release}

    rows = [row(100, 600), row(-1, 600), row(300, 600),           # acquired; never; too late: 1 of 3
            row(-1, 120),                                          # ended early unacquired: unknown, dropped
            row(200, 600, contact=150),                            # contact before the acquisition: dropped
            row(-1, 600, fall=240),                                # fell inside the window, unacquired: dropped
            row(80, 90),                                           # acquired before an early end: counts
            row(120, 600, contact=130)]                            # contact after the acquisition: counts
    out = S.side_on_acquisition(rows)
    assert (out["acquired"], out["population"]) == (3, 5) and out["rate"] == pytest.approx(0.6)
    assert out["unconditional"] == pytest.approx(4 / 8) and out["rows"] == 8
    assert S.side_on_acquisition(rows, within=400)["acquired"] == 4


def test_side_on_window_starts_at_the_learners_release():
    """Verdict 14: the held learner cannot turn for its first 25-30 steps, so the 5 s (250-step) window runs from
    release_self, not from bout_step 0 (which left 4.4-4.5 s). The known / contact / fall cuts move with it."""
    def row(hit, end, fall=-1):
        return {"first_hit": hit, "bout_step": end, "first_contact_step": -1, "first_fall_raw": fall,
                "release_self": 30}

    rows = [row(270, 600),            # 240 steps after release: acquired (from bout start: 270 > 250, a miss)
            row(-1, 260),             # ended unacquired before release + 250 = 280: unknown, dropped
            row(-1, 600, fall=265),   # fell at 265 <= 280 with nothing seen yet: not the camera's job, dropped
            row(290, 600)]            # 260 steps after release: a miss
    out = S.side_on_acquisition(rows)
    assert (out["acquired"], out["population"], out["known"]) == (1, 2, 3) and out["rate"] == pytest.approx(0.5)
    assert out["unconditional"] == pytest.approx(0.25)
    assert S.side_on_acquisition(rows, within=S.S1_SIDE_ACQ8_STEPS)["acquired"] == 2


def _start(**kw):
    """A `starts` row (S1_START_FIELDS) of a bout with no fall, upright at bout_step 25; `kw` overrides."""
    r = {f: 0.0 for f in S.S1_START_FIELDS}
    r.update(scenario=float(C.SCEN_STD), style=float(C.STYLE_CHARGER), bench_entry=-1.0, release_self=25.0,
             release_opp=25.0, tilt25_ok=1.0, tilt25_opp_ok=1.0, first_fall_raw=-1.0, first_fall_pre=-1.0,
             first_fall_opp_raw=-1.0, first_fall_opp_pre=-1.0, first_contact_step=-1.0, bout_step=91.0)
    r.update({k: float(v) for k, v in kw.items()})
    return r


def test_start_hold_falls_cover_the_opponents_hold():
    """F1's verification ("untouched opponent falls during holds = 0"): an opponent whose fall raw-starts at or
    before release_opp with no duck contact before it is the hold tipping over; one pushed over by a learner released
    first is a contact knockdown (INFO); a fall after its release is neither; the statue is the statue check's."""
    lf = C.SCEN_LEARNER_FIRST
    starts = [_start(scenario=lf, release_opp=70, first_fall_opp_raw=54, first_fall_opp_pre=0),   # untouched
              _start(scenario=lf, release_opp=70, first_fall_opp_raw=60, first_fall_opp_pre=1),   # pushed over
              _start(scenario=lf, release_opp=70, first_fall_opp_raw=71, first_fall_opp_pre=0),   # after release
              _start(scenario=C.SCEN_STILL, still=1, release_opp=C.HOLD_FOREVER, first_fall_opp_raw=40,
                     first_fall_opp_pre=0),                                                        # the statue
              _start(style=C.STYLE_STATUE, first_fall_opp_raw=20, first_fall_opp_pre=0),          # bench statue
              _start(first_fall_raw=20, first_fall_pre=0),                                         # learner, held
              _start(scenario=C.SCEN_OPP_FIRST, release_self=60, first_fall_raw=50, first_fall_pre=1),  # knocked
              _start(first_fall_raw=26, first_fall_pre=0)]                                         # after release
    h = S.start_hold_falls(starts)
    assert [r["first_fall_raw"] for r in h["learner"]] == [20.0, 50.0]
    assert [r["first_fall_raw"] for r in h["learner_untouched"]] == [20.0]
    assert [r["first_fall_raw"] for r in h["learner_touched"]] == [50.0]
    assert [r["first_fall_opp_raw"] for r in h["opp_untouched"]] == [54.0]
    assert [r["first_fall_opp_raw"] for r in h["opp_touched"]] == [60.0]
    assert h["opp_population"] == 6
    assert S.per_scenario(h["opp_untouched"]) == {"learner_first": 1}


def _bout(**kw):
    """A bout row (S1_BOUT_STATE_FIELDS + S1_BOUT_EXTRA_FIELDS): an ended standard bout with nothing in it."""
    r = {f: 0.0 for f in S.S1_BOUT_STATE_FIELDS + S.S1_BOUT_EXTRA_FIELDS}
    r.update(outcome_v2=float(C.OV_DRAW_TIME), bench_entry=-1.0, first_contact_step=-1.0, release_self=25.0,
             release_opp=25.0, bout_step=1000.0, gap_fc=-1.0, sep1=-1.0, tilt25_ok=1.0, first_fall=-1.0,
             first_hit=-1.0, first_fall_raw=-1.0, first_fall_pre=-1.0, statue_eval=-1.0, zmin=0.1, zmax=0.13)
    r.update({k: float(v) for k, v in kw.items()})
    return r


def _analyse(capsys, sigma=0.0, starts=(), bouts=(), probe=None):
    """Run _s1_analyse on synthetic rows (no mjlab: the env is a stand-in for its reward_manager). Returns (report,
    printed text, {check name: passed})."""
    import collections
    from types import SimpleNamespace

    import torch

    terms = ["win", "loss", "draw", "push", "alive"]
    weights = {"win": 1.0, "loss": -1.0, "draw": -1.0, "push": 1.0, "alive": 1.0}
    env = SimpleNamespace(reward_manager=SimpleNamespace(get_term_cfg=lambda k: SimpleNamespace(weight=weights[k])))
    pa = collections.defaultdict(float)
    pa["hist"] = {k: [0.0] * S.S1_VEL_HIST[2] for k in ("walk_vy", "walk_vx", "settled_vy", "settled_vx")}
    pa["tv_group"] = {g: (0.0, 0.0) for g in C.GROUP_NAMES}
    pa.update(probe or {})
    acc = collections.defaultdict(float, steps=100.0)
    z = lambda k: torch.zeros(k)  # noqa: E731
    d = {"bouts": list(bouts), "starts": list(starts), "falls": [], "acc": acc, "probe": pa,
         "draw_gs": [0.0] * (C.NUM_GROUP_CODES * len(C.SCENARIO_NAMES)), "draw_style": [0.0] * len(C.STYLE_NAMES),
         "draw_mode": [0.0] * len(C.PILOT_NAMES), "family": {}, "terms": terms, "term_sum": z(len(terms)),
         "term_sum_fallen": z(len(terms)), "term_sum_up": z(len(terms)), "col_sum": z(C.PERCEPT_V2_DIM),
         "col_sq": z(C.PERCEPT_V2_DIM), "fallen_samples": [], "upright_z": [], "parity": None, "wall": 1.0}
    rep = S.Report()
    run = "det" if sigma == 0 else f"sigma{sigma}"
    S._s1_analyse(rep, run, sigma, d, SimpleNamespace(g1_ref=None, envs=4), env)
    checks = {**{n: True for n in rep.passed}, **{n: False for n in rep.failed}}
    return rep, capsys.readouterr().out, checks


def test_s1_straight_walk_false_positives_are_info_in_every_run(capsys):
    """Reviewer finding 1: plan 9.3 lists the SIDESTEP / BACKING false-positive rate as a measurement (INFO, for WP9);
    one 1300-step det run reads 0-10 % per seed at the same threshold (verdict 17), so s1 never gates on it."""
    walk = {"walk_n": 1000.0, "walk_fp_vy": 30.0, "walk_fp_vx": 50.0}         # 3 % / 5 %: one noisy run
    for sigma in (0.0, 0.3):
        _, out, checks = _analyse(capsys, sigma=sigma, probe=walk)
        assert not [n for n in checks if "SIDESTEP_VY_MPS" in n or "BACKING_VX_MPS" in n], sorted(checks)
        assert "[INFO] [" in out and "SIDESTEP_VY_MPS" in out and "vy 0.030, vx 0.050 over 1000 frames" in out


def test_s1_gates_only_untouched_learner_falls_during_its_start_line_hold(capsys):
    """Part 1's risk, resolved with F1: in opp_first the opponent moves first and may knock the held learner over;
    that is league pressure (INFO), while a held learner tipping over untouched FAILS (VelStand at a zero command
    must keep it up)."""
    name = "untouched learner falls starting during its start-line hold"
    knocked = [_start(scenario=C.SCEN_OPP_FIRST, release_self=60, first_fall_raw=50, first_fall_pre=1), _start()]
    _, out, checks = _analyse(capsys, starts=knocked, bouts=[_bout()])
    assert [checks[n] for n in checks if name in n] == [True]
    assert "held learners knocked down after a contact (opp_first: the opponent moves first): 1 of 2" in out
    tipped = [_start(scenario=C.SCEN_OPP_FIRST, release_self=60, first_fall_raw=40, first_fall_pre=0), _start()]
    _, out, checks = _analyse(capsys, starts=tipped, bouts=[_bout()])
    assert [checks[n] for n in checks if name in n] == [False]
    assert "1 of 2 bout starts; per scenario {'opp_first': 1}" in out


def test_unrisen_cause_names_the_pin_rule():
    f = {"still": 0.0, "outcome": float(C.OV_DRAW_PIN), "pin_steps": 0.0}
    assert S.unrisen_cause(f) == "pin rule (draw_pin)"


def test_s1_gates_untouched_opponent_falls_during_its_start_hold(capsys):
    """Reviewer finding 3: a held opponent that tips over untouched FAILS its own start-hold check (after F1 it must
    read 0); one pushed over after a contact is INFO; the opponent's tilt at bout_step 25 is reported."""
    lf = C.SCEN_LEARNER_FIRST
    name = "untouched opponent falls starting during its start-line hold"
    tipped = [_start(scenario=lf, release_opp=70, first_fall_opp_raw=54, first_fall_opp_pre=0, tilt25_opp_ok=0),
              _start()]
    _, out, checks = _analyse(capsys, starts=tipped, bouts=[_bout()])
    hit = [n for n in checks if name in n]
    assert len(hit) == 1 and checks[hit[0]] is False
    assert "1 of 2 bout starts; per scenario {'learner_first': 1}" in out
    assert "opponent tilt < 15 deg at bout_step 25: 0.500 over 2 non-still starts" in out
    pushed = [_start(scenario=lf, release_opp=70, first_fall_opp_raw=60, first_fall_opp_pre=1), _start()]
    _, out, checks = _analyse(capsys, starts=pushed, bouts=[_bout()])
    assert [checks[n] for n in checks if name in n] == [True]
    assert "knocked down after a contact (INFO): 1 {'learner_first': 1}" in out
