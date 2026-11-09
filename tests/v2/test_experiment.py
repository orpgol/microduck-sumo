"""The stalling-fix experiment switches (duck_sumo/v2/experiment.py): defaults are the plan's, overrides validated."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2 import experiment as X  # noqa: E402


def test_defaults_are_the_plans_values():
    env = {}
    assert X.draw_weight(env) == C.W_DRAW_V2
    assert X.max_std(env) == C.V2_MAX_ACTION_STD
    assert X.entropy_coef(0.005, env) == 0.005
    assert X.group_probs(env) == tuple(C.GROUP_PROBS)
    assert X.pfsp_power(env) == C.PFSP_POWER
    assert "overridden: none" in X.describe(0.005, env)


def test_round2_defaults_are_todays_behaviour():
    env = {}
    assert X.init_std(env) == C.INIT_ACTION_STD
    assert X.min_std(env) is None                       # no floor: the runner clamps the cap alone
    assert X.max_std(env, default=0.35) == 0.35          # the caller's cap still wins when the switch is unset
    assert X.oedge_prob(env) == 0.0 and not X.oedge_overridden(env)
    probs = X.scenario_probs(env)
    assert probs == tuple(C.SCENARIO_PROBS) and len(probs) == len(C.SCENARIO_NAMES)   # the same 7 numbers
    assert X.oedge_schedule(env) == X.OEDGE_DEFAULT == (0.33, 0.33, 0.40, 0, 0.0)
    assert X.OEDGE_DEFAULT[:3] == C.OEDGE_R_M and (C.OEDGE_R_M[0], C.OEDGE_R_M[2]) == C.EDGE_R_M
    line = X.describe(0.005, env)
    assert "init std 0.3" in line and "std floor none" in line and "opp_edge share 0," in line, line
    assert "overridden: none" in line


def test_overrides():
    env = {X.X_DRAW_FRAC: "0.5", X.X_MAX_STD: "0.35", X.X_ENTROPY: "0", X.X_GROUP_PROBS: "0.4,0.15,0.4,0.05",
           X.X_PFSP_POWER: "0"}
    assert X.draw_weight(env) == pytest.approx(-C.W_WIN_V2 / 2)
    assert X.max_std(env) == 0.35 and X.entropy_coef(0.005, env) == 0.0
    assert X.group_probs(env) == (0.4, 0.15, 0.4, 0.05) and X.pfsp_power(env) == 0.0
    assert all(n in X.describe(0.005, env) for n in env)


# The two GPU arms' switch values (logs/run_fixes2.sh): x4 = opp_edge + low sigma + early mix, x5 = without opp_edge.
X4 = {X.X_INIT_STD: "0.15", X.X_MAX_STD: "0.2", X.X_MIN_STD: "0.1", X.X_ENTROPY: "0",
      X.X_GROUP_PROBS: "0.60,0.25,0.05,0.10", X.X_PFSP_POWER: "0", X.X_OEDGE_PROB: "0.35",
      X.X_OEDGE_R: "0.38,0.20,0.42", X.X_OEDGE_ANNEAL_ITS: "300", X.X_OEDGE_STILL: "0.25"}
X5 = {k: v for k, v in X4.items() if k not in X.X_OEDGE_NAMES}


def test_round2_overrides_x4():
    env = X4
    assert X.init_std(env) == 0.15 and X.max_std(env) == 0.2 and X.min_std(env) == 0.1
    assert X.entropy_coef(0.005, env) == 0.0 and X.pfsp_power(env) == 0.0
    assert X.oedge_prob(env) == 0.35 and X.oedge_overridden(env)
    probs = X.scenario_probs(env)
    assert len(probs) == len(C.SCENARIO_LABELS) == 8 and probs[C.SCEN_OPP_EDGE] == 0.35
    assert sum(probs) == pytest.approx(1.0)
    assert all(a == pytest.approx(0.65 * b) for a, b in zip(probs, C.SCENARIO_PROBS))
    assert X.oedge_schedule(env) == (0.38, 0.20, 0.42, 300, 0.25)
    line = X.describe(0.005, env)
    assert all(n in line for n in env), line
    assert "r_lo 0.38 -> 0.2 over 300 its, r_hi 0.42, still 0.25" in line and "std floor 0.1" in line, line


def test_round2_overrides_x5_has_no_opp_edge():
    env = X5
    assert X.init_std(env) == 0.15 and X.max_std(env) == 0.2 and X.min_std(env) == 0.1
    assert not X.oedge_overridden(env) and X.scenario_probs(env) == tuple(C.SCENARIO_PROBS)
    assert X.oedge_schedule(env) == X.OEDGE_DEFAULT


def test_oedge_prob_zero_set_explicitly_keeps_seven_shares():
    env = {X.X_OEDGE_PROB: "0"}
    assert X.scenario_probs(env) == tuple(C.SCENARIO_PROBS) and X.oedge_overridden(env)


def test_static_oedge_radius_needs_no_anneal():
    assert X.oedge_schedule({X.X_OEDGE_R: "0.40,0.40,0.42"}) == (0.40, 0.40, 0.42, 0, 0.0)
    assert X.oedge_schedule({X.X_OEDGE_ANNEAL_ITS: "50"}) == (0.33, 0.33, 0.40, 50, 0.0)


def test_init_std_alone_below_the_default_cap_is_fine():
    assert X.max_std({X.X_INIT_STD: "0.15"}) == C.V2_MAX_ACTION_STD
    assert X.max_std({X.X_INIT_STD: "0.45"}) == C.V2_MAX_ACTION_STD
    with pytest.raises(ValueError, match="below the initial std"):
        X.max_std({X.X_INIT_STD: "0.45"}, default=0.35)     # a G1-fallback cap under a raised start


@pytest.mark.parametrize("name,value", [(X.X_DRAW_FRAC, "1.5"), (X.X_MAX_STD, "0.2"), (X.X_MAX_STD, "0.6"),
                                        (X.X_ENTROPY, "x"), (X.X_GROUP_PROBS, "1,2,3"), (X.X_GROUP_PROBS, "1,-1,0,0"),
                                        (X.X_PFSP_POWER, "-1")])
def test_bad_values_raise(name, value):
    with pytest.raises(ValueError):
        {X.X_DRAW_FRAC: X.draw_weight, X.X_MAX_STD: X.max_std, X.X_ENTROPY: lambda e: X.entropy_coef(0.005, e),
         X.X_GROUP_PROBS: X.group_probs, X.X_PFSP_POWER: X.pfsp_power}[name]({name: value})


@pytest.mark.parametrize("env,fn", [
    ({X.X_INIT_STD: "0.01"}, X.init_std),                                   # below STD_LOWER_BOUND
    ({X.X_INIT_STD: "0.6"}, X.init_std),                                    # above V2_MAX_ACTION_STD
    ({X.X_INIT_STD: "nan"}, X.init_std),
    ({X.X_INIT_STD: "0.25", X.X_MAX_STD: "0.2"}, X.max_std),                # cap below the start
    ({X.X_MIN_STD: "0.2", X.X_INIT_STD: "0.15", X.X_MAX_STD: "0.3"}, X.min_std),   # floor above the start
    ({X.X_MIN_STD: "0.3", X.X_MAX_STD: "0.3", X.X_INIT_STD: "0.3"}, None),  # fine (fixed std), checked below
    ({X.X_MIN_STD: "0.04"}, X.min_std),
    ({X.X_OEDGE_PROB: "0.7"}, X.oedge_prob),
    ({X.X_OEDGE_PROB: "-0.1"}, X.scenario_probs),
    ({X.X_OEDGE_R: "0.38,0.20"}, X.oedge_schedule),                         # 2 numbers
    ({X.X_OEDGE_R: "0.38,0.20,0.45", X.X_OEDGE_ANNEAL_ITS: "300"}, X.oedge_schedule),   # r_hi past 0.42
    ({X.X_OEDGE_R: "0.10,0.10,0.40"}, X.oedge_schedule),                    # r_lo under 0.15
    ({X.X_OEDGE_R: "0.40,0.20,0.38", X.X_OEDGE_ANNEAL_ITS: "300"}, X.oedge_schedule),   # r_lo_start > r_hi
    ({X.X_OEDGE_R: "0.38,0.20,0.42"}, X.oedge_schedule),                    # an anneal needs its length
    ({X.X_OEDGE_R: "a,b,c"}, X.oedge_schedule),
    ({X.X_OEDGE_ANNEAL_ITS: "1.5"}, X.oedge_schedule),
    ({X.X_OEDGE_ANNEAL_ITS: "-1"}, X.oedge_schedule),
    ({X.X_OEDGE_STILL: "1.2"}, X.oedge_schedule),
])
def test_round2_bad_values_raise(env, fn):
    if fn is None:
        assert X.min_std(env) == 0.3 and X.max_std(env) == 0.3
        return
    with pytest.raises(ValueError):
        fn(env)
    with pytest.raises(ValueError):
        X.describe(0.005, env)   # the runner's startup line refuses them too


def test_os_environ_is_the_default_source(monkeypatch):
    for name in X.X_NAMES:
        monkeypatch.delenv(name, raising=False)
    assert X.scenario_probs() == tuple(C.SCENARIO_PROBS) and X.init_std() == C.INIT_ACTION_STD
    monkeypatch.setenv(X.X_OEDGE_PROB, "0.3")
    monkeypatch.setenv(X.X_INIT_STD, "0.15")
    assert len(X.scenario_probs()) == 8 and X.init_std() == 0.15


def test_module_is_stdlib_and_v2_constants_only():
    """Pure parts import experiment (ground rule 6): it must stay importable without torch or mjlab."""
    tree = ast.parse((ROOT / "duck_sumo" / "v2" / "experiment.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module)
    assert mods <= {"__future__", "math", "os", "typing", "duck_sumo.v2.constants"}, mods
