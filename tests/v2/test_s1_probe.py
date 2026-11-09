"""s1's probe term (scripts/smoke_v2.py `_make_probe_term`) on a FakeEnv (server only: the probe subclasses mjlab's
ManagerTermBase and imports the v2 modules' mjlab parts; skips without mjlab, on the laptop).

The FakeEnv carries the real SumoStateV2 (sumo_state_v2); the learner's camera view, the twist command's dodge
flag, the stats' velocity EMA and the termination lookups are stand-ins. The tests write the referee's fields
directly and call the probe at the bout steps that matter, as the env's termination pass would.
    CUDA_VISIBLE_DEVICES= python -I -m pytest -q -rs tests/v2/test_s1_probe.py
"""

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):     # repo root (duck_sumo), tests/v2 (fakes)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duck_sumo.v2 import constants as C  # noqa: E402
from fakes import FakeCommandTerm, FakeEnv  # noqa: E402


def _load_smoke():
    spec = importlib.util.spec_from_file_location("smoke_v2_probe_under_test", HERE.parents[1] / "scripts" /
                                                  "smoke_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def probe_env():
    """(env, state, learner view stand-in, probe) on a 4-env FakeEnv."""
    pytest.importorskip("mjlab")
    importlib.import_module("mjlab.tasks")    # first (WP0's import-order pitfall)
    from duck_sumo.v2.state import sumo_state_v2

    S = _load_smoke()
    env = FakeEnv(4)
    st = sumo_state_v2(env)
    n = env.num_envs
    valid = torch.zeros(n, dtype=torch.bool)
    view = SimpleNamespace(first_hit_step=torch.full((n,), -1, dtype=torch.int32), track_valid=lambda: valid)
    env._sumo_percept_v2 = SimpleNamespace(views={"robot": view, "opponent": view})
    twist = FakeCommandTerm(env, 3)
    twist.dodge_kind = torch.zeros(n, dtype=torch.int8)
    env.command_manager.add_term("twist", twist)
    env._sumo_stats = SimpleNamespace(core=SimpleNamespace(_vel_ema=torch.zeros(n, 3)))
    nan = torch.zeros(n, dtype=torch.bool)
    env.termination_manager = SimpleNamespace(get_term=lambda name: nan)
    probe = S._make_probe_term()(None, env)
    return env, st, view, probe


def _at(env, st, probe, step: int) -> None:
    st.bout_step.fill_(step)
    probe(env)


def test_probe_records_the_opponents_fall_during_its_start_hold(probe_env):
    """Reviewer finding 3: the starts row carries the opponent's first fall (raw onset = latch step - 14, and
    whether a duck contact came in the 25 steps before its raw start) and its tilt at bout_step 25, and is written
    once BOTH ducks' early windows have closed (release_opp + 66 when later), never from the statue's
    HOLD_FOREVER (int32 max: adding to it would wrap)."""
    env, st, _, probe = probe_env
    st.scenario.fill_(C.SCEN_LEARNER_FIRST)
    st.release_self.fill_(25)
    st.release_opp.fill_(70)
    st.still[3] = True                                    # env 3: the statue, never released
    st.scenario[3] = C.SCEN_STILL
    st.release_opp[3] = C.HOLD_FOREVER
    o = env.scene["opponent"].data
    tilt = math.radians(30.0)
    o.projected_gravity_b[2] = torch.tensor([math.sin(tilt), 0.0, -math.cos(tilt)])
    _at(env, st, probe, C.SETTLE_STEPS)                   # env 2's held opponent already 30 deg over at step 25
    o.projected_gravity_b[2] = torch.tensor([0.0, 0.0, -1.0])
    st.contact_ever[1] = True                             # env 1: the learner (released at 25) touched it at 35
    st.steps_since_contact[1] = 5
    st.down_held_opp[:2] = 1                              # envs 0, 1: the held opponent's raw fall starts at 40
    _at(env, st, probe, 40)
    st.down_held_opp[:2] = C.FALLEN_HOLD_STEPS
    st.fallen_opp[:2] = True                              # ... and latches at 54 (the referee sets fall_start)
    st.fall_start_opp[:2] = 54
    _at(env, st, probe, 54)
    probe.drain()
    _at(env, st, probe, 25 + 66)                          # release_self + 66: only the statue's row is due
    _, starts, _ = probe.drain()
    assert [int(r["env"]) for r in starts] == [3]
    _at(env, st, probe, 70 + 66)                          # release_opp + 66: the others
    _, starts, _ = probe.drain()
    rows = {int(r["env"]): r for r in starts}
    assert sorted(rows) == [0, 1, 2]
    assert (rows[0]["first_fall_opp_raw"], rows[0]["first_fall_opp_pre"]) == (40.0, 0.0)   # untouched
    assert (rows[1]["first_fall_opp_raw"], rows[1]["first_fall_opp_pre"]) == (40.0, 1.0)   # after a contact
    assert rows[2]["first_fall_opp_raw"] == -1.0 and rows[2]["release_opp"] == 70.0
    assert [rows[e]["tilt25_opp_ok"] for e in (0, 1, 2)] == [1.0, 1.0, 0.0]


def test_flush_open_reads_first_hit_of_the_bout_now_running(probe_env):
    """Reviewer finding 4: an env whose bout ends on a run's last step starts a new bout (the env's reset, then the
    percept's pending reset at the observation compute); flush_open's `open` row for it must carry the NEW bout's
    first detection, not the value the last __call__ copied from the old bout (which a side-on row would count as
    an acquisition)."""
    env, st, view, probe = probe_env
    st.scenario.fill_(C.SCEN_SIDE_ON)
    view.first_hit_step.fill_(60)
    _at(env, st, probe, 100)                              # every env saw the opponent at bout_step 60
    st.outcome_v2[0] = C.OV_LOSS                          # env 0's bout ends on the run's last step
    _at(env, st, probe, 101)
    st.outcome_v2[0] = C.OV_NONE                          # the env's reset: a new bout, nothing seen yet
    st.bout_step[0] = 0
    view.first_hit_step[0] = -1
    probe.reset(torch.tensor([0]))
    probe.flush_open()
    bouts, _, _ = probe.drain()
    ended = [r for r in bouts if r["open"] < 0.5]
    open_rows = {int(r["env"]): r for r in bouts if r["open"] > 0.5}
    assert [(int(r["env"]), r["first_hit"]) for r in ended] == [(0, 60.0)]
    assert (open_rows[0]["bout_step"], open_rows[0]["first_hit"]) == (0.0, -1.0)
    assert [open_rows[e]["first_hit"] for e in (1, 2, 3)] == [60.0, 60.0, 60.0]
