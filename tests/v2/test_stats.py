"""duck_sumo/v2/stats.py: the ring-out game statistics (plan 5.12, 9.1 test_stats).

Two parts:
- The pure core: stats.py up to its mjlab marker, executed as a namespace (the tests/test_brain.py:27-32 pattern), on a
  real SumoStateV2 (pure, duck_sumo/v2/state.py) with a tiny scripted referee (`Harness`). Runs on the laptop
  (Python 3.9, torch 2.5) and on the server.
- The mjlab part (`SumoStatsV2`) on the FakeEnv (tests/v2/fakes.py), with the percept replaced by fakes. It skips
  without mjlab. Until WP3's duck_sumo/v2/perception.py exists, a stub module stands in for it while stats.py is
  imported, and is removed afterwards.

    python3 -I -m pytest -q tests/v2/test_stats.py
"""

import importlib
import inspect
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import HEAD_YAW_INDEX, FakeCommandTerm, FakeEnv  # noqa: E402

from duck_sumo.state import SumoState  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import SumoStateV2  # noqa: E402

STATS_PY = ROOT / "duck_sumo" / "v2" / "stats.py"
MARKER = "\n# >>> mjlab part <<<"
DT = C.CTRL_DT


def _load_head() -> dict:
    """stats.py up to its mjlab marker, executed as a module namespace."""
    src = STATS_PY.read_text()
    assert src.count(MARKER) == 1, "stats.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_stats_head", "__file__": str(STATS_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(STATS_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


H = _load_head()
StatsCore, StepInputs = H["StatsCore"], H["StepInputs"]
KEYS = H["stats_log_keys"]()


def _how_for(outcome: int) -> int:
    return {C.OV_WIN: C.HOW_PUSH, C.OV_LOSS: C.HOW_PUSH, C.OV_VOID: C.HOW_SELF}.get(outcome, C.HOW_NONE)


class Harness:
    """A StatsCore on a fresh SumoStateV2, with the referee's per-step writes scripted: `step()` advances every env's
    bout clock, contact and radii from `touch` and the positions in `x`, sets this step's verdict, runs the core, and
    clears the verdict (the referee rewrites it on every call). Envs start upright, released at SETTLE_STEPS, facing
    off 0.30 m apart. decay = 1.0, so the counters are plain counts."""

    def __init__(self, n=4, *, decay=1.0, bench_mode="off", count_first_bout=True, **create_kw):
        self.n = n
        self.st = SumoStateV2.create(n, "cpu", bench_mode=bench_mode, count_first_bout=count_first_bout,
                                     **create_kw)
        self.core = StatsCore(self.st, "cpu", decay=decay)
        self.x = {
            "p_self": torch.tensor([[-0.15, 0.0]]).repeat(n, 1), "p_opp": torch.tensor([[0.15, 0.0]]).repeat(n, 1),
            "v_self_w": torch.zeros(n, 2), "v_opp_w": torch.zeros(n, 2), "v_self_b": torch.zeros(n, 2),
            "cmd": torch.zeros(n, 3), "head_yaw": torch.zeros(n), "beta_cam": torch.zeros(n),
            "cam_dist": torch.full((n,), 0.3), "track_valid": torch.ones(n, dtype=torch.bool),
            "first_hit_step": torch.full((n,), -1, dtype=torch.int32),
        }
        self.touch = torch.zeros(n, dtype=torch.bool)
        self.st.up_held_self.fill_(1)

    def inputs(self):
        return StepInputs(**{k: v.clone() for k, v in self.x.items()})

    def step(self, outcome=None, how=None, fallen=None, hook=None):
        """One step. `hook(st)` runs after the clock moved and before the core, for the other writers' fields."""
        st = self.st
        st.bout_step.add_(1)
        if hook is not None:
            hook(st)
        st.contact_now.copy_(self.touch)
        st.steps_since_contact.add_(1).masked_fill_(self.touch, 0)
        st.first_contact_step.copy_(torch.where(self.touch & ~st.contact_ever, st.bout_step, st.first_contact_step))
        st.contact_ever.logical_or_(self.touch)
        st.r_self.copy_(self.x["p_self"].norm(dim=-1))
        st.r_opp.copy_(self.x["p_opp"].norm(dim=-1))
        if outcome is not None:
            outcome = [int(o) for o in outcome]
            how = [_how_for(o) for o in outcome] if how is None else [int(h) for h in how]
            st.outcome_v2.copy_(torch.tensor(outcome, dtype=torch.int8))
            st.exit_how.copy_(torch.tensor(how, dtype=torch.int8))
            st.exit_fallen.copy_(torch.tensor([bool(f) for f in fallen]) if fallen is not None
                                 else torch.zeros(self.n, dtype=torch.bool))
        self.core.step(self.inputs())
        st.outcome_v2.zero_()
        st.exit_how.zero_()
        st.exit_fallen.zero_()

    def run_until(self, bout_step: int) -> None:
        while int(self.st.bout_step[0]) < bout_step:
            self.step()

    def reset(self, ids=None) -> None:
        """The referee's bout reset (the fields these tests drive), then the core's."""
        st = self.st
        rows = slice(None) if ids is None else torch.as_tensor(ids, dtype=torch.long)
        for buf in (st.bout_step, st.steps_since_contact, st.falls_self, st.falls_opp, st.getups_self, st.getups_opp,
                    st.getup_steps_self, st.getup_steps_opp, st.down_steps_self, st.down_steps_opp,
                    st.down_held_self, st.down_held_opp):
            buf[rows] = 0
        for flag in (st.contact_now, st.contact_ever, st.fallen_self, st.fallen_opp, st.tainted):
            flag[rows] = False
        st.first_contact_step[rows] = -1
        self.core.reset(None if ids is None else rows)

    def log(self) -> dict:
        return self.core.scores()


def k(name: str) -> str:
    return "SelfPlay/" + name


# --- module shape -------------------------------------------------------------------------------------------------


def test_head_imports_only_pure_modules():
    head = STATS_PY.read_text().split(MARKER, 1)[0]
    imports = [ln.split()[1] for ln in head.splitlines() if ln.startswith(("import ", "from "))]
    allowed = {"__future__", "math", "typing", "torch", "duck_sumo.v2.constants", "duck_sumo.v2.experiment",
               "duck_sumo.v2.geom"}
    assert set(imports) <= allowed, set(imports) - allowed


def test_step_path_has_no_host_sync():
    """Ground rule 5: nothing on the step path (step, _count, reset, log values) syncs with the host."""
    for name in ("step", "_count", "_rows", "reset", "log_values", "_pool_values"):
        src = inspect.getsource(getattr(StatsCore, name))
        for bad in (".item()", ".tolist()", ".cpu()", "nonzero(", "print(", ".numpy()", ".any()", ".all()"):
            assert bad not in src, f"StatsCore.{name} contains {bad!r}"


def test_log_keys():
    assert len(KEYS) == len(set(KEYS)) == 118   # 116 + falls/cmd_paused_share_self (G1) + outcome/draw_pin (F2)
    assert len(KEYS) <= 120  # plan 9.1
    assert all(key.startswith("SelfPlay/") for key in KEYS)  # runner.py:167 picks them up by prefix
    expected = (
        ["score/all"] + [f"score/group/{g}" for g in ("scripted", "history", "recent", "hof")]
        + [f"score/style/{s}" for s in C.STYLE_NAMES[:8]] + [f"score/scenario/{s}" for s in C.SCENARIO_NAMES]
        + [f"score/pilot/{p}" for p in C.PILOT_NAMES]
        + [f"{w}/{b}/{c}" for w in ("win", "draw", "loss") for b, cs in
           (("group", C.GROUP_NAMES[:4]), ("scenario", C.SCENARIO_NAMES)) for c in cs]
        + [f"outcome/{o}" for o in ("win_push", "win_delayed", "win_led", "win_fallen", "win_fallen_led",
                                    "loss_push", "loss_delayed", "loss_led", "loss_self", "loss_fallen",
                                    "draw_both_down", "draw_stall", "draw_time", "draw_pin", "void", "broken",
                                    "win_kamikaze_share", "win_after_takeover_share")]
        + [f"still/{w}" for w in ("win", "draw", "loss", "void")]
        + ["dodge/near_miss_per_bout", "dodge/nm_then_out_share", "dodge/win_led_unprovoked_share",
           "edge/time_self", "edge/time_opp", "edge/threats_per_bout", "edge/escape_rate",
           "push/contact_share", "push/contacts_per_bout", "push/out_dist_per_contact"]
        + [f"falls/{f}" for f in ("self_per_bout", "opp_per_bout", "down_share_self", "down_share_opp",
                                  "getup_rate_self", "getup_rate_opp", "getup_s_self", "getup_s_opp",
                                  "takeover_share", "stuck_rate_self", "stuck_rate_opp", "refall_1s_opp",
                                  "cmd_paused_share_self")]
        + ["sense/in_view_share", "sense/track_valid_share", "sense/acquire_s", "sense/acquire_rate",
           "sense/blind_close_share", "walk/track_err_free"]
        + [f"move/{m}" for m in ("sidestep_share", "backing_share", "head_yaw_abs", "cmd_vy_abs", "vy_abs")]
        + ["bout_s", "first_contact_s", "engagement", "pool/newest_iter", "pool/history_mean_iter"]
    )
    assert sorted(KEYS) == sorted(k(e) for e in expected)
    h = Harness(2)
    assert h.core.keys == KEYS
    assert h.core.log_values().shape == (len(KEYS),)


def test_initial_values_are_neutral():
    v = Harness(3).log()
    assert v[k("score/all")] == 0.5 and v[k("score/group/hof")] == 0.5   # v1's "no decided bout yet"
    assert v[k("falls/getup_rate_self")] == 1.0 and v[k("falls/getup_rate_opp")] == 1.0   # nothing failed
    assert v[k("outcome/win_push")] == 0.0 and v[k("sense/in_view_share")] == 0.0
    assert v[k("pool/newest_iter")] == -1.0 and v[k("pool/history_mean_iter")] == -1.0
    assert all(math.isfinite(x) for x in v.values())


def test_mix_category_is_a_partition():
    cat, sink = H["mix_category"], H["MIX_SINK"]
    names = H["MIX_NAMES"]
    assert len(names) == 16 and sink == 16
    for how, fallen, want in ((C.HOW_PUSH, False, "win_push"), (C.HOW_DELAYED, False, "win_delayed"),
                              (C.HOW_LED, False, "win_led"), (C.HOW_PUSH, True, "win_fallen"),
                              (C.HOW_DELAYED, True, "win_fallen"), (C.HOW_LED, True, "win_fallen_led")):
        assert names[cat(C.OV_WIN, how, fallen)] == want
    for how, want in ((C.HOW_PUSH, "loss_push"), (C.HOW_DELAYED, "loss_delayed"), (C.HOW_LED, "loss_led"),
                      (C.HOW_SELF, "loss_self")):
        assert names[cat(C.OV_LOSS, how, False)] == want
        assert names[cat(C.OV_LOSS, how, True)] == "loss_fallen"
    for ov, want in ((C.OV_DRAW_BOTH_DOWN, "draw_both_down"), (C.OV_DRAW_STALL, "draw_stall"),
                     (C.OV_DRAW_TIME, "draw_time"), (C.OV_DRAW_PIN, "draw_pin"), (C.OV_VOID, "void"),
                     (C.OV_BROKEN, "broken")):
        assert names[cat(ov, C.HOW_SELF, False)] == want
        assert names[cat(ov, C.HOW_NONE, True)] == want
    assert cat(C.OV_NONE, C.HOW_NONE, False) == sink
    # every (outcome, how, fallen) maps into range; wins only to win_*, losses only to loss_*
    for o in range(len(C.OV_NAMES)):
        for hw in range(len(C.HOW_NAMES)):
            for f in (False, True):
                c = cat(o, hw, f)
                assert 0 <= c <= sink
                if o == C.OV_WIN:
                    assert names[c].startswith("win_")
                if o == C.OV_LOSS:
                    assert names[c].startswith("loss_")
    assert [H["wdlv_column"](o) for o in range(8)] == [3, 0, 2, 1, 1, 1, 3, 3]


def test_log_forms_spot_check():
    """A few rows of the two log matrices, by hand."""
    h = Harness(1)
    L, core = h.core.layout, h.core
    i = core.keys.index(k("bout_s"))
    assert core._num[i].nonzero().flatten().tolist() == [L.behav("bout_steps")]
    assert core._num[i, L.behav("bout_steps")].item() == pytest.approx(DT)
    assert core._den[i].nonzero().flatten().tolist() == [L.behav("bouts")]
    i = core.keys.index(k("score/style/matador"))
    w, d, lo, v = (L.wdlv("style", C.STYLE_MATADOR, c) for c in range(4))
    assert core._num[i, w].item() == 1.0 and core._num[i, d].item() == 0.5 and core._num[i].sum().item() == 1.5
    assert core._den[i, w].item() == core._den[i, d].item() == core._den[i, lo].item() == 1.0
    assert core._den[i, v].item() == 0.0
    i = core.keys.index(k("falls/stuck_rate_self"))
    assert core._num[i].nonzero().flatten().tolist() == sorted([L.behav("slow_getups_self"),
                                                                L.behav("stuck_open_self")])
    with pytest.raises(ValueError):
        L.wdlv("group", C.NUM_GROUP_CODES, 0)   # the sink row is never addressable by a key


# --- outcomes, scores, shares ----------------------------------------------------------------------------------


def _set_codes(st, env, group, style, scenario, pilot, pfsp_row=None):
    st.group[env], st.style[env], st.scenario[env], st.pilot_mode[env] = group, style, scenario, pilot
    if pfsp_row is not None:
        st.pfsp_row[env] = pfsp_row


def test_outcome_counts_scores_and_shares():
    h = Harness(6)
    st = h.st
    _set_codes(st, 0, C.GROUP_SCRIPTED, C.STYLE_CHARGER, C.SCEN_STD, C.PILOT_CHARGER)
    _set_codes(st, 1, C.GROUP_HISTORY, C.STYLE_LEARNED, C.SCEN_WIDE, C.PILOT_CIRCLER)
    _set_codes(st, 2, C.GROUP_RECENT, C.STYLE_LEARNED, C.SCEN_OPP_FIRST, C.PILOT_SIDESTEP)
    _set_codes(st, 3, C.GROUP_HOF, C.STYLE_LEARNED, C.SCEN_SIDE_ON, C.PILOT_RETREAT)
    _set_codes(st, 4, C.GROUP_SCRIPTED, C.STYLE_MATADOR, C.SCEN_STD, C.PILOT_CHARGER)
    _set_codes(st, 5, C.GROUP_SCRIPTED, C.STYLE_MATADOR, C.SCEN_BACK_EDGE, C.PILOT_CHARGER)
    h.run_until(99)
    h.step(outcome=[C.OV_WIN, C.OV_LOSS, C.OV_DRAW_STALL, C.OV_VOID, C.OV_WIN, C.OV_DRAW_TIME],
           how=[C.HOW_PUSH, C.HOW_SELF, 0, C.HOW_SELF, C.HOW_LED, 0])
    v = h.log()
    assert v[k("score/all")] == pytest.approx(3 / 5)          # W 2, D 2, L 1 (the void is not decided)
    assert v[k("score/group/scripted")] == pytest.approx(2.5 / 3)
    assert v[k("score/group/history")] == 0.0
    assert v[k("score/group/recent")] == 0.5
    assert v[k("score/group/hof")] == 0.5                      # a void only: no decided bout
    assert v[k("score/style/charger")] == 1.0
    assert v[k("score/style/matador")] == pytest.approx(0.75)
    assert v[k("score/style/flanker")] == 0.5
    assert v[k("score/scenario/standard")] == 1.0
    assert v[k("score/scenario/wide")] == 0.0
    assert v[k("score/pilot/charger")] == pytest.approx(2.5 / 3)
    assert v[k("score/pilot/circler")] == 0.0
    assert v[k("score/pilot/retreater")] == 0.5
    assert v[k("win/group/scripted")] == pytest.approx(2 / 3)
    assert v[k("draw/group/scripted")] == pytest.approx(1 / 3)
    assert v[k("loss/group/scripted")] == 0.0
    assert v[k("win/group/hof")] == v[k("draw/group/hof")] == v[k("loss/group/hof")] == 0.0   # void counts in N
    assert v[k("loss/group/history")] == 1.0 and v[k("draw/group/recent")] == 1.0
    assert v[k("loss/scenario/wide")] == 1.0 and v[k("draw/scenario/back_edge")] == 1.0
    assert v[k("draw/scenario/opp_first")] == 1.0 and v[k("win/scenario/side_on")] == 0.0
    for name in ("win_push", "win_led", "loss_self", "draw_stall", "draw_time", "void"):
        assert v[k(f"outcome/{name}")] == pytest.approx(1 / 6), name
    for name in ("win_delayed", "win_fallen", "win_fallen_led", "loss_push", "loss_fallen", "draw_both_down",
                 "broken"):
        assert v[k(f"outcome/{name}")] == 0.0, name
    assert sum(v[k(f"outcome/{n}")] for n in H["MIX_NAMES"]) == pytest.approx(1.0)
    assert v[k("bout_s")] == pytest.approx(100 * DT)


def test_default_scenario_rows_are_the_seven(monkeypatch):
    """Without the opp_edge switch the scenario block is the plan's 7 rows (118 keys, plan 9.1's <= 120): an
    opp_edge code (7) lands in the block's sink."""
    assert H["SCENARIO_ROWS"] == C.SCENARIO_NAMES
    assert not any("opp_edge" in key for key in KEYS)


def _oedge_head(monkeypatch):
    """stats.py's head executed with SUMO_V2_X_OEDGE_PROB set (read once at import, as in a training process)."""
    monkeypatch.setenv("SUMO_V2_X_OEDGE_PROB", "0.3")
    return _load_head()


def test_opp_edge_switch_adds_its_scenario_row(monkeypatch):
    H2 = _oedge_head(monkeypatch)
    assert H2["SCENARIO_ROWS"] == C.SCENARIO_LABELS
    keys = H2["stats_log_keys"]()
    extra = sorted(set(keys) - set(KEYS))
    assert extra == sorted(k(f"{w}/scenario/opp_edge") for w in ("score", "win", "draw", "loss")), extra
    assert len(keys) == len(KEYS) + 4


def test_opp_edge_bouts_count_only_in_their_scenario_row(monkeypatch):
    """The training-only opp_edge start counts ONLY in its scenario row: a scripted opp_edge bout (its near-edge
    wins are easy by construction), an edge statue (a learned draw turned statue by opponent.resolve_draw: style
    STATUE, group still, spawn's still False) and a spawn-still opp_edge statue all stay out of "all", the group /
    style / pilot rows, still/*, the outcome mix, every behaviour key and PFSP, so those keys stay the approved
    starts' and compare with run A and the arms without the switch (x4 vs x5). The standard-start bouts beside them
    count as before: the still-scenario statue in still/*, the scripted bout everywhere."""
    H2 = _oedge_head(monkeypatch)
    h = Harness(5)
    h.core = H2["StatsCore"](h.st, "cpu", decay=1.0)
    st = h.st
    _set_codes(st, 0, C.GROUP_SCRIPTED, C.STYLE_MATADOR, C.SCEN_OPP_EDGE, C.PILOT_CHARGER,
               pfsp_row=C.PFSP_SINK_ROW)
    _set_codes(st, 1, C.GROUP_STILL, C.STYLE_STATUE, C.SCEN_OPP_EDGE, C.PILOT_CHARGER, pfsp_row=C.PFSP_SINK_ROW)
    _set_codes(st, 2, C.GROUP_SCRIPTED, C.STYLE_MATADOR, C.SCEN_STD, C.PILOT_CHARGER, pfsp_row=32 + C.STYLE_MATADOR)
    _set_codes(st, 3, C.GROUP_STILL, C.STYLE_STATUE, C.SCEN_OPP_EDGE, C.PILOT_CHARGER, pfsp_row=C.PFSP_SINK_ROW)
    _set_codes(st, 4, C.GROUP_STILL, C.STYLE_STATUE, C.SCEN_STILL, C.PILOT_CHARGER, pfsp_row=C.PFSP_SINK_ROW)
    st.still[3] = True                                                  # spawn's opp_edge still draw
    st.still[4] = True                                                  # the approved still scenario
    h.touch[:] = True                                                   # every bout in contact: behaviour sums move
    h.run_until(99)
    h.step(outcome=[C.OV_WIN, C.OV_WIN, C.OV_LOSS, C.OV_WIN, C.OV_LOSS],
           how=[C.HOW_PUSH, C.HOW_PUSH, C.HOW_PUSH, C.HOW_PUSH, C.HOW_PUSH])
    v = h.log()
    # the three opp_edge bouts: their own scenario row only
    assert v[k("win/scenario/opp_edge")] == 1.0 and v[k("score/scenario/opp_edge")] == 1.0
    assert v[k("loss/scenario/standard")] == 1.0 and v[k("loss/scenario/still")] == 1.0
    # still/*: the approved still scenario only (a loss), not the two opp_edge statues (wins)
    assert v[k("still/loss")] == 1.0 and v[k("still/win")] == 0.0
    # all / group / style / pilot: the standard scripted bout only (a loss)
    assert v[k("score/all")] == 0.0
    assert v[k("score/group/scripted")] == 0.0 and v[k("win/group/scripted")] == 0.0
    assert v[k("score/style/matador")] == 0.0
    assert v[k("score/pilot/charger")] == 0.0
    # outcome mix and behaviour keys: one bout (env 2)
    assert v[k("outcome/loss_push")] == 1.0 and v[k("outcome/win_push")] == 0.0
    L = h.core.layout
    assert float(h.core._ema[L.behav("bouts")]) == 1.0                 # agg: env 2 only
    assert float(h.core._ema[L.behav("onsets")]) == 1.0
    assert v[k("push/contacts_per_bout")] == pytest.approx(1.0)        # one onset over one counted bout
    # PFSP: only the standard bout's style row
    assert st.pfsp_wdl[32 + C.STYLE_MATADOR].tolist() == [0, 0, 1]
    assert st.pfsp_wdl[:C.PFSP_SINK_ROW].sum().item() == 1.0


def test_draw_pin_is_a_draw_everywhere():
    """The pin rule's outcome (user 2026-11-02, F2): the D column of every W/D/L table and of PFSP, its own outcome
    mix key, and the bench's D count."""
    h = Harness(3)
    st = h.st
    st.bench_entry[2] = 5                                   # an r4_hof bench env
    for e in range(3):
        _set_codes(st, e, C.GROUP_HISTORY, C.STYLE_LEARNED, C.SCEN_STD, C.PILOT_CHARGER, pfsp_row=12 + e)
    st.pfsp_row[2] = C.PFSP_SINK_ROW
    h.run_until(199)
    h.step(outcome=[C.OV_DRAW_PIN, C.OV_WIN, C.OV_DRAW_PIN], how=[C.HOW_NONE, C.HOW_PUSH, C.HOW_NONE])
    v = h.log()
    assert v[k("outcome/draw_pin")] == pytest.approx(1 / 2) and v[k("outcome/win_push")] == pytest.approx(1 / 2)
    assert v[k("score/all")] == pytest.approx(1.5 / 2) and v[k("draw/group/history")] == pytest.approx(1 / 2)
    assert st.pfsp_wdl[12].tolist() == [0, 1, 0] and st.pfsp_wdl[13].tolist() == [1, 0, 0]
    assert st.bench_wdlv[5].tolist() == [0, 1, 0, 0]
    assert H["wdlv_column"](C.OV_DRAW_PIN) == 1


def test_first_bout_tainted_broken_and_draw_both_down():
    h = Harness(5, count_first_bout=False)       # training: every env's first bout is truncated
    st = h.st
    st.first_bout[1:] = False
    st.tainted[2] = True
    for e in range(5):
        _set_codes(st, e, C.GROUP_HISTORY, C.STYLE_LEARNED, C.SCEN_STD, C.PILOT_CHARGER, pfsp_row=12 + e)
    h.run_until(49)
    h.step(outcome=[C.OV_WIN, C.OV_WIN, C.OV_LOSS, C.OV_BROKEN, C.OV_DRAW_BOTH_DOWN],
           how=[C.HOW_PUSH, C.HOW_DELAYED, C.HOW_PUSH, 0, 0], fallen=[0, 1, 0, 0, 0])
    v = h.log()
    # env 0: first bout -> nowhere. env 2: tainted -> mix and behaviour, but no W/D/L and no PFSP. env 3: broken ->
    # mix only. Tables: env 1 (win) and env 4 (draw).
    assert v[k("score/all")] == pytest.approx(1.5 / 2)
    assert v[k("outcome/win_fallen")] == pytest.approx(1 / 4)      # env 1: delayed push while fallen
    assert v[k("outcome/loss_push")] == pytest.approx(1 / 4)       # env 2, tainted, still in the mix
    assert v[k("outcome/broken")] == pytest.approx(1 / 4)
    assert v[k("outcome/draw_both_down")] == pytest.approx(1 / 4)
    pf = st.pfsp_wdl
    assert pf[12].tolist() == [0, 0, 0] and pf[14].tolist() == [0, 0, 0] and pf[15].tolist() == [0, 0, 0]
    assert pf[13].tolist() == [1, 0, 0] and pf[16].tolist() == [0, 1, 0]
    # behaviour population = counted, not bench, not still: envs 1, 2, 4 (tainted kept, broken dropped)
    assert v[k("bout_s")] == pytest.approx(50 * DT)
    assert h.core._behav[h.core.layout.behav("bouts") - h.core.layout.start["behav"]].item() == 3.0


def test_still_bench_and_garbage_codes_are_index_safe():
    """Still and bench bouts, and codes out of range by a bug, go through every counter on CPU (an out-of-range
    index raises here; on CUDA it is a device-side assert)."""
    n = 32
    h = Harness(n, bench_mode="auto", bench_min_envs=16, bench_per_entry=2)
    st = h.st
    bench = st.bench_entry.tolist()
    assert bench[:16] == [-1] * 16 and bench[16:] == [i // 2 for i in range(16)]
    for e in range(16, 32):                       # bench: pinned group, style from the entry, sink PFSP row
        name, style, slot = C.BENCH_ENTRIES[bench[e]]
        _set_codes(st, e, C.GROUP_BENCH, style, C.SCEN_STD, C.PILOT_CHARGER, pfsp_row=C.PFSP_SINK_ROW)
        st.slot[e] = slot
        st.still[e] = style == C.STYLE_STATUE
    for e in range(0, 4):                         # still scenario: statue
        _set_codes(st, e, C.GROUP_STILL, C.STYLE_STATUE, C.SCEN_STILL, C.PILOT_CIRCLER, pfsp_row=C.PFSP_SINK_ROW)
        st.still[e] = True
    # (scenario 8, not 7: 7 is the real opp_edge code now, which only its own scenario row counts)
    garbage = [(100, -5, 50, -1, 200), (-3, 12, -2, 9, -7), (6, 10, 8, 4, 41), (127, 127, 127, 127, 32767)]
    for e, codes in zip(range(4, 8), garbage):    # codes out of range by a bug
        _set_codes(st, e, *codes)
    for e in range(8, 16):
        _set_codes(st, e, C.GROUP_HISTORY, C.STYLE_LEARNED, C.SCEN_WIDE, C.PILOT_SIDESTEP, pfsp_row=12)
    cycle = [C.OV_WIN, C.OV_LOSS, C.OV_DRAW_STALL, C.OV_VOID]
    outcome = [cycle[e % 4] for e in range(n)]
    h.run_until(59)
    h.step(outcome=outcome)
    v = h.log()
    for word in ("win", "draw", "loss", "void"):
        assert v[k(f"still/{word}")] == pytest.approx(0.25)
    # aggregates: envs 4..15 only (W 3, D 3, L 3, V 3); the garbage envs count in "all" but in no group/style row
    assert v[k("score/all")] == pytest.approx(0.5)
    wdlv, L = h.core._wdlv, h.core.layout
    all_row = wdlv[L.block_offset["all"]].tolist()
    assert all_row == [3, 3, 3, 3]
    for block in ("group", "style", "pilot"):
        off, width = L.block_offset[block], L.block_width[block]
        assert wdlv[off:off + width].sum().item() == 8.0, block      # envs 8..15 only
        assert wdlv[off:off + width + 1].sum().item() == n * 60, block  # every env lands once per step (sink incl.)
    off, width = L.block_offset["scenario"], L.block_width["scenario"]
    assert wdlv[off + C.SCEN_STILL].tolist() == [1, 1, 1, 1]           # still bouts keep their scenario row
    assert v[k("score/scenario/still")] == pytest.approx(0.5)
    assert wdlv[off:off + width].sum().item() == 12.0                  # still 4 + wide 8 (garbage scenarios sunk)
    # outcome mix excludes bench and still
    assert v[k("outcome/win_push")] == pytest.approx(3 / 12)
    # PFSP: envs 8..15 (row 12) scored W 2, D 2, L 2 (voids are not scored); garbage rows and the rest -> sink
    assert st.pfsp_wdl[12].tolist() == [2, 2, 2]
    assert st.pfsp_wdl[:C.PFSP_SINK_ROW].sum().item() == 6.0
    # bench: every counted bench bout, statue included, by entry
    for entry in range(8):
        e0, e1 = 16 + 2 * entry, 17 + 2 * entry
        want = [0.0] * 4
        for e in (e0, e1):
            want[H["wdlv_column"](outcome[e])] += 1
        assert st.bench_wdlv[entry].tolist() == want


def test_garbage_outcome_codes_are_not_counted():
    h = Harness(3)
    h.run_until(30)
    h.step(outcome=[12, -1, C.OV_WIN], how=[C.HOW_PUSH, C.HOW_PUSH, 9])
    v = h.log()
    sink = H["MIX_SINK"]
    assert h.core._mix[:sink].sum().item() == 0.0 and h.core._mix[sink].item() == 3 * 31   # all to the sink
    assert v[k("score/all")] == 0.5        # the only valid outcome had exit_how 9: dropped as a whole
    assert h.core._wdlv[0].sum().item() == 0.0


def test_pfsp_rows_only_for_scored_sampled_bouts():
    h = Harness(7)
    st = h.st
    rows = [7, C.LEAGUE_SLOTS + C.STYLE_FLANKER, 5, 6, 8, 10, 9]       # env 5: a still bout with a slot row (a bug)
    for e, r in enumerate(rows):
        st.pfsp_row[e] = r
    st.tainted[3] = True
    st.first_bout[4] = True
    st.still[5] = True
    outcome = [C.OV_WIN, C.OV_LOSS, C.OV_VOID, C.OV_WIN, C.OV_WIN, C.OV_WIN, C.OV_DRAW_TIME]
    h.run_until(40)
    h.step(outcome=outcome)
    pf = st.pfsp_wdl
    assert pf[7].tolist() == [1, 0, 0]
    assert pf[C.LEAGUE_SLOTS + C.STYLE_FLANKER].tolist() == [0, 0, 1]
    assert pf[9].tolist() == [0, 1, 0]
    assert pf[5].sum().item() == pf[6].sum().item() == pf[8].sum().item() == 0.0   # void, tainted, first bout
    assert pf[10].sum().item() == 0.0                                                 # still: never scored
    assert pf[:C.PFSP_SINK_ROW].sum().item() == 3.0
    assert pf.sum().item() == 7 * 41                     # every env lands once per step; the rest is the sink row


def test_bench_counters_and_snapshot():
    h = Harness(16, decay=C.SELFPLAY_DECAY_PER_STEP, bench_mode="auto", bench_min_envs=16, bench_per_entry=1)
    st = h.st
    assert st.bench_entry[8:].tolist() == list(range(8))
    st.still[15] = True                                                  # the statue entry
    outcome = [C.OV_NONE] * 8 + [C.OV_WIN, C.OV_WIN, C.OV_LOSS, C.OV_DRAW_STALL, C.OV_VOID, C.OV_BROKEN,
                                 C.OV_DRAW_TIME, C.OV_WIN]
    h.run_until(80)
    h.step(outcome=outcome)
    for _ in range(50):
        h.step()                                                         # not decayed
    snap = h.core.bench_snapshot(clear=False)
    assert list(snap) == [name for name, _, _ in C.BENCH_ENTRIES]
    assert snap["charger"] == {"w": 1, "d": 0, "l": 0, "void": 0, "n": 1, "score": 1.0, "win": 1.0}
    assert snap["matador"] == {"w": 0, "d": 0, "l": 1, "void": 0, "n": 1, "score": 0.0, "win": 0.0}
    assert snap["circler"]["d"] == 1 and snap["circler"]["score"] == 0.5
    assert snap["r4_pusher"] == {"w": 0, "d": 0, "l": 0, "void": 1, "n": 0, "score": None, "win": 0.0}
    assert snap["r4_hof"]["n"] == 0 and snap["r4_hof"]["score"] is None and snap["r4_hof"]["win"] is None  # broken
    assert snap["statue"]["w"] == 1
    assert all(isinstance(snap[n][c], int) for n in snap for c in ("w", "d", "l", "void", "n"))
    assert st.bench_wdlv.sum().item() == 7.0                             # 8 bench bouts, one broken
    h.core.bench_snapshot(clear=True)
    assert st.bench_wdlv.sum().item() == 0.0
    # bench bouts are in no aggregate
    assert h.log()[k("score/all")] == 0.5 and h.core._mix[:H["MIX_SINK"]].sum().item() == 0.0


# --- per-step behaviour ---------------------------------------------------------------------------------------------


def test_near_miss_one_sided_charge_with_sidestepping_learner():
    """A charger runs straight past a learner that sidesteps: a near miss on the OPPONENT's own approach speed.
    Controls: a learner that stands still (no lateral move), a pass with contact, and a learner walking past a still
    opponent (the opponent does not approach). Then env 0's opponent runs out within 1.5 s: nm_before_exit."""
    h = Harness(4)
    st = h.st
    h.run_until(30)
    v_opp = torch.tensor([[-0.3, 0.0], [-0.3, 0.0], [-0.3, 0.0], [0.0, 0.0]])
    v_self = torch.zeros(4, 2)
    p_opp0 = torch.tensor([[0.6, 0.0], [0.6, 0.1], [0.6, 0.0], [0.0, 0.1]])
    p_self = torch.zeros(4, 2)
    p_self[3] = torch.tensor([0.6, 0.0])
    h.x["v_opp_w"] = v_opp
    for step in range(150):
        p_opp = p_opp0 + v_opp * DT * step
        d0 = (p_opp[0] - p_self[0]).norm()
        side = torch.tensor([0.0, 0.12]) if d0 < 0.3 else torch.zeros(2)   # passes ~0.11 m off: inside NEAR_MISS_D_M
        v_self[0] = side
        v_self[2] = side
        v_self[3] = torch.tensor([-0.3, 0.0])
        h.x["p_opp"], h.x["p_self"], h.x["v_self_w"] = p_opp.clone(), p_self.clone(), v_self.clone()
        h.touch = torch.tensor([False, False, step == 90, False])
        h.step()
        p_self = p_self + v_self * DT
    assert st.near_misses.tolist() == [1, 0, 0, 0]
    assert not h.core._nm_armed.any()
    # env 0's opponent leaves the ring (a led win) 10 steps later: within NM_OUT_WINDOW_STEPS of the near miss
    for _ in range(9):
        h.step()
    h.step(outcome=[C.OV_WIN, C.OV_NONE, C.OV_NONE, C.OV_NONE], how=[C.HOW_LED, 0, 0, 0])
    assert st.nm_before_exit.tolist() == [True, False, False, False]   # held for the recorder until the reset
    v = h.log()
    assert v[k("dodge/near_miss_per_bout")] == 1.0
    assert v[k("dodge/nm_then_out_share")] == 1.0
    assert v[k("dodge/win_led_unprovoked_share")] == 0.0       # a near miss before the exit: not unprovoked


def test_nm_before_exit_is_written_on_the_exit_step():
    h = Harness(2)
    st = h.st
    h.run_until(200)
    h.core._last_nm[:] = torch.tensor([200 - 10, 200 - 100], dtype=torch.int32)
    seen = {}
    real_count = h.core._count

    def spy(x, outcome):
        seen["nm"] = st.nm_before_exit.clone()
        real_count(x, outcome)

    h.core._count = spy
    h.step(outcome=[C.OV_WIN, C.OV_WIN], how=[C.HOW_LED, C.HOW_LED])
    assert seen["nm"].tolist() == [True, False]                # within / beyond NM_OUT_WINDOW_STEPS


def test_win_extras_kamikaze_after_takeover_unprovoked():
    n = 9
    h = Harness(n)
    st = h.st
    st.style[6] = C.STYLE_FLANKER
    h.x["p_opp"][:] = torch.tensor([0.6, 0.0])
    h.run_until(150)
    h.x["v_self_w"][7] = torch.tensor([0.2, 0.0])              # env 7 approaches its opponent (+x) ...
    h.run_until(170)
    h.x["v_self_w"][7] = 0.0                                   # ... until step 170
    h.run_until(199)
    h.x["p_self"][0] = h.x["p_self"][1] = torch.tensor([0.47, 0.0])
    h.x["v_self_w"][0] = torch.tensor([0.2, 0.0])              # out of the ring itself, fast: kamikaze
    h.x["v_self_w"][1] = torch.tensor([-0.2, 0.0])             # near the edge but moving in: not
    st.down_held_self[2] = C.EXIT_FALLEN_STEPS                 # threw itself down: kamikaze
    st.takeover[3] = True                                       # VelStand still has the opponent
    st.takeover_end_step[4] = 200 - 30                          # handed back 0.6 s ago
    st.takeover_end_step[5] = 200 - 80                          # long ago: not
    h.core._last_nm[8] = 200 - 5                                # a near miss right before the exit
    how = [C.HOW_PUSH] * 6 + [C.HOW_LED] * 3
    h.step(outcome=[C.OV_WIN] * n, how=how)
    v = h.log()
    assert v[k("outcome/win_kamikaze_share")] == pytest.approx(2 / 9)
    assert v[k("outcome/win_after_takeover_share")] == pytest.approx(2 / 9)
    assert v[k("dodge/win_led_unprovoked_share")] == pytest.approx(1 / 9)   # env 6 only
    rows = {r["name"]: r for r in h.core.table() if r["kind"] == "style"}
    assert rows["flanker"]["win_led_unprovoked_share"] == 1.0 and rows["flanker"]["wins"] == 1.0
    assert rows["charger"]["win_led_unprovoked_share"] == 0.0 and rows["charger"]["wins"] == 8.0


def test_blind_close_share():
    h = Harness(5)
    st = h.st
    h.x["p_opp"][:] = torch.tensor([0.25, 0.0])                         # d = 0.40 < BLIND_CLOSE_D_M
    h.x["p_opp"][3] = torch.tensor([0.65, 0.0])                         # d = 0.80: not close
    h.x["track_valid"][:] = torch.tensor([False, False, True, False, False])
    h.x["head_yaw"][:] = torch.tensor([0.5, 0.1, 0.5, 0.5, 0.5])        # env 1: head nearly straight
    st.up_held_self[4] = 0                                               # env 4: not upright
    h.run_until(124)
    c = h.core._cnt
    blind, close = H["COUNT_COLS"].index("blind_close"), H["COUNT_COLS"].index("close_up")
    assert c[:, blind].tolist() == [99, 0, 0, 0, 0]                     # live steps 26..124
    assert c[:, close].tolist() == [99, 99, 99, 0, 0]
    h.step(outcome=[C.OV_DRAW_TIME] * 5)
    assert h.log()[k("sense/blind_close_share")] == pytest.approx(100 / 300)


def test_walk_track_error_uses_free_walking_frames_only():
    h = Harness(5)
    st = h.st
    h.x["p_opp"][:] = torch.tensor([0.45, 0.0])                         # d = 0.60 > FREE_WALK_D_M
    h.x["p_opp"][3] = torch.tensor([0.15, 0.0])                         # env 3: d = 0.30, engaged
    h.x["cmd"][:, 0] = 0.3
    good, bad = torch.tensor([0.2, 0.1]), torch.tensor([-0.7, 0.0])     # error 0.1414 vs 1.0
    h.x["v_self_b"][:] = bad
    h.x["v_self_b"][0] = good
    h.x["v_self_b"][2] = good
    st.release_self[1] = 1000                                           # env 1: held the whole bout
    st.up_held_self[4] = 0                                              # env 4: down
    for step in range(1, 101):
        h.touch = torch.tensor([False, False, step == 80, False, False])
        if step == 80:
            h.x["v_self_b"][2] = bad                                    # env 2 after contact: not free any more
        h.step()
    walk = H["COUNT_COLS"].index("walk")
    assert h.core._cnt[:, walk].tolist() == [51, 0, 30, 0, 0]           # quiet >= 50 steps; env 2 until contact
    h.step(outcome=[C.OV_DRAW_TIME] * 5)
    assert h.log()[k("walk/track_err_free")] == pytest.approx(math.hypot(0.1, 0.1), rel=1e-5)


def test_movement_ema():
    h = Harness(1)
    v_b = torch.tensor([[-0.2, 0.2]])   # past both [s1 measured] thresholds (0.07 / -0.10) once the EMA has risen
    ema = torch.zeros(1, 2)
    side = back = active = 0
    vy_sum = 0.0
    for step in range(1, 101):
        h.x["v_self_b"] = v_b.clone() if step >= 20 else torch.zeros(1, 2)
        h.x["head_yaw"][:] = 0.4
        h.x["cmd"][:, 1] = -0.2
        h.step()
        ema = ema + (h.x["v_self_b"] - ema) / C.MOVE_EMA_STEPS
        if step > C.SETTLE_STEPS:                                       # live and released (release = settle)
            active += 1
            side += int(ema[0, 1].abs() > C.SIDESTEP_VY_MPS)
            back += int(ema[0, 0] < C.BACKING_VX_MPS)
            vy_sum += float(ema[0, 1].abs())
    assert (active, side, back) == (75, 71, 65)   # vy_ema > 0.07 from step 30, vx_ema < -0.10 from step 36
    h.step(outcome=[C.OV_DRAW_TIME])
    v = h.log()
    cnt = h.core._behav
    L = h.core.layout
    b = {name: cnt[L.behav(name) - L.start["behav"]].item() for name in ("move", "sidestep", "backing")}
    assert b == {"move": 76.0, "sidestep": 72.0, "backing": 66.0}       # + the bout-end step itself
    assert v[k("move/sidestep_share")] == pytest.approx(72 / 76)
    assert v[k("move/backing_share")] == pytest.approx(66 / 76)
    assert v[k("move/head_yaw_abs")] == pytest.approx(0.4)
    assert v[k("move/cmd_vy_abs")] == pytest.approx(0.2)
    vy_last = float(((ema + (v_b - ema) / C.MOVE_EMA_STEPS)[0, 1]).abs())
    assert v[k("move/vy_abs")] == pytest.approx((vy_sum + vy_last) / 76, rel=1e-5)


def _latch(st, side: str, env: int, fallen_now: bool) -> None:
    """The referee's stats latch bookkeeping for one env, given the latch value this step (plan 5.1 item 5)."""
    fallen = getattr(st, f"fallen_{side}")
    bout = int(st.bout_step[env])
    was = bool(fallen[env])
    if fallen_now and not was:
        getattr(st, f"falls_{side}")[env] += 1
        getattr(st, f"fall_start_{side}")[env] = bout
    if was and not fallen_now:
        getattr(st, f"getups_{side}")[env] += 1
        getattr(st, f"getup_steps_{side}")[env] += bout - int(getattr(st, f"fall_start_{side}")[env])
    fallen[env] = fallen_now
    getattr(st, f"down_steps_{side}")[env] += int(fallen_now)


def test_getups_are_right_censored():
    h = Harness(4)
    st = h.st
    latch = {0: (100, 160), 1: (100, 400), 2: (100, 10**9), 3: (400, 10**9)}   # [set, clear) bout steps

    def referee(st):
        step = int(st.bout_step[0])
        for e, (a, b) in latch.items():
            _latch(st, "self", e, a <= step < b)

    for _ in range(499):
        h.step(hook=referee)
    h.step(hook=referee, outcome=[C.OV_DRAW_TIME] * 4)               # bout step 500
    assert st.getups_self.tolist() == [1, 1, 0, 0]
    assert st.getup_steps_self.tolist() == [60, 300, 0, 0]
    slow = H["COUNT_COLS"].index("slow_getups_self")
    assert h.core._cnt[:, slow].tolist() == [0, 1, 0, 0]
    down = st.down_steps_self.sum().item()
    v = h.log()
    # env 2's open fall (400 steps) is a failure; env 3's (100 steps) is censored; env 1 got up but slowly (stuck)
    assert v[k("falls/getup_rate_self")] == pytest.approx(2 / 3)
    assert v[k("falls/stuck_rate_self")] == pytest.approx(2 / 3)
    assert v[k("falls/getup_s_self")] == pytest.approx((60 + 300) / 2 * DT)
    assert v[k("falls/self_per_bout")] == 1.0
    assert v[k("falls/down_share_self")] == pytest.approx(down / (4 * 500))
    assert v[k("falls/getup_rate_opp")] == 1.0 and v[k("falls/stuck_rate_opp")] == 0.0   # no opponent falls


def test_refall_after_handback_and_takeover_share():
    h = Harness(2)
    start = (140, 131 + 60)                                                 # raw-fallen runs of the opponent

    def opponent_and_referee(st):
        step = int(st.bout_step[0])
        st.takeover[:] = 100 <= step <= 130                                 # handed back at step 131
        st.takeover_steps.add_(st.takeover.to(torch.int32))
        st.down_held_opp[:] = torch.tensor([max(0, step - s + 1) for s in start], dtype=torch.int32)

    for _ in range(240):
        h.step(hook=opponent_and_referee)
    hb, rf = H["COUNT_COLS"].index("handbacks"), H["COUNT_COLS"].index("refalls")
    assert h.core._cnt[:, hb].tolist() == [1, 1]
    assert h.core._cnt[:, rf].tolist() == [1, 0]                            # env 1's re-fall began 60 steps late
    h.step(outcome=[C.OV_DRAW_TIME] * 2)
    v = h.log()
    assert v[k("falls/refall_1s_opp")] == 0.5
    assert v[k("falls/takeover_share")] == pytest.approx(62 / (2 * (241 - C.SETTLE_STEPS)))


def test_cmd_paused_share_self():
    """falls/cmd_paused_share_self = live steps with the learner's command paused (st.cmd_paused_self, written by
    its pilot) over live steps; settle steps never count. Paused steps are not "active" (movement, walk quality)."""
    h = Harness(2)

    def pilot(st):
        step = int(st.bout_step[0])
        st.cmd_paused_self[:] = torch.tensor([150 <= step < 200, step <= C.SETTLE_STEPS])   # env 1: settle only

    for _ in range(240):
        h.step(hook=pilot)
    col = H["COUNT_COLS"].index("cmd_paused")
    assert h.core._cnt[:, col].tolist() == [50, 0]
    move = H["COUNT_COLS"].index("move")   # active steps: a paused step (zero command) is not one
    assert h.core._cnt[0, move].item() == h.core._cnt[1, move].item() - 50
    h.step(outcome=[C.OV_DRAW_TIME] * 2, hook=pilot)
    v = h.log()
    assert v[k("falls/cmd_paused_share_self")] == pytest.approx(50 / (2 * (241 - C.SETTLE_STEPS)))


def test_edge_threats_and_escapes():
    h = Harness(2)
    h.run_until(29)
    h.x["p_self"][:] = torch.tensor([0.45, 0.0])
    h.x["p_opp"][:] = torch.tensor([0.20, 0.0])                             # d = 0.25 < THREAT_GAP_M
    for step in range(30, 60):
        if step == 40:
            h.x["p_self"][0] = torch.tensor([0.25, 0.0])                    # env 0 escapes to the centre
            h.x["p_opp"][0] = torch.tensor([0.0, 0.0])
        h.step()
    h.step(outcome=[C.OV_DRAW_TIME] * 2)
    v = h.log()
    assert v[k("edge/threats_per_bout")] == 1.0
    assert v[k("edge/escape_rate")] == 0.5                                  # env 1's threat is still open
    assert v[k("edge/time_self")] == pytest.approx((10 + 31) / (2 * (60 - C.SETTLE_STEPS)))
    assert v[k("edge/time_opp")] == 0.0


def test_push_distance_and_contacts():
    h = Harness(1)
    r = 0.20
    for step in range(1, 81):
        if 40 <= step <= 49:
            r += 0.01                                                       # pushed out 10 cm in contact
        if 60 <= step <= 64:
            r -= 0.01                                                       # pushed back in: no credit
        if step == 70:
            r += 0.05                                                       # moves out without contact: no credit
        h.x["p_opp"][0] = torch.tensor([r, 0.0])
        h.touch = torch.tensor([40 <= step <= 49 or 60 <= step <= 64])
        h.step(outcome=[C.OV_DRAW_STALL] if step == 80 else None)
    v = h.log()
    assert v[k("push/contacts_per_bout")] == 2.0
    assert v[k("push/out_dist_per_contact")] == pytest.approx(0.10 / 2, rel=1e-4)
    assert v[k("push/contact_share")] == pytest.approx(15 / (80 - C.SETTLE_STEPS))
    assert v[k("engagement")] == pytest.approx(15 / 80)
    assert v[k("first_contact_s")] == pytest.approx(40 * DT)


def test_sensing_in_view_track_and_acquire():
    h = Harness(3)
    st = h.st
    st.start_unseen[:] = torch.tensor([True, True, False])
    h.x["first_hit_step"][:] = torch.tensor([50, -1, 10], dtype=torch.int32)
    h.x["beta_cam"][:] = torch.tensor([0.2, 0.7, 0.2])                     # half FOV = 0.5236 rad
    h.x["cam_dist"][:] = torch.tensor([0.3, 0.3, 2.0])                     # env 2 beyond CAM_MAX_RANGE_M
    h.x["track_valid"][:] = torch.tensor([True, False, True])
    h.run_until(99)
    h.step(outcome=[C.OV_DRAW_TIME] * 3)
    v = h.log()
    assert v[k("sense/in_view_share")] == pytest.approx(1 / 3)
    assert v[k("sense/track_valid_share")] == pytest.approx(2 / 3)
    assert v[k("sense/acquire_rate")] == 0.5
    assert v[k("sense/acquire_s")] == pytest.approx(50 * DT)


def test_reset_zeroes_own_buffers_and_state_fields():
    h = Harness(3)
    st = h.st
    h.run_until(60)
    st.near_misses[:] = 3
    st.nm_before_exit[:] = True
    h.core._threat[:] = True
    h.core._nm_armed[:] = True
    h.reset([1])
    assert h.core._cnt[1].abs().sum().item() == 0 and h.core._cnt[0].abs().sum().item() > 0
    assert st.near_misses.tolist() == [3, 0, 3] and st.nm_before_exit.tolist() == [True, False, True]
    assert h.core._threat.tolist() == [True, False, True] and h.core._nm_armed.tolist() == [True, False, True]
    assert torch.isnan(h.core._r_opp_prev[1]) and not torch.isnan(h.core._r_opp_prev[0])
    assert h.core._last_nm[1].item() == H["NEVER_STEP"]
    h.core.reset(None)
    assert h.core._cnt.abs().sum().item() == 0 and st.near_misses.abs().sum().item() == 0
    h.core.reset(slice(None))


def test_non_finite_inputs_do_not_poison_the_sums():
    h = Harness(2)
    h.run_until(30)
    h.x["v_self_w"][0] = float("nan")
    h.x["v_self_b"][0] = float("inf")
    h.x["head_yaw"][0] = float("nan")
    h.x["p_opp"][0] = float("nan")                                         # the radius the referee measures: NaN
    h.run_until(60)
    h.step(outcome=[C.OV_WIN, C.OV_WIN])
    assert torch.isfinite(h.core._ema).all()
    assert all(math.isfinite(x) for x in h.log().values())


def test_decay_halves_counts_every_half_life():
    h = Harness(1, decay=C.SELFPLAY_DECAY_PER_STEP)
    h.st.pfsp_row[0] = 12
    h.run_until(30)
    h.step(outcome=[C.OV_WIN])
    h.reset()
    for _ in range(25 * C.NUM_STEPS_PER_ENV):                             # the 25-it half-life, constants.py:145
        h.step()
    assert h.core._wdlv[0, 0].item() == pytest.approx(0.5, rel=1e-4)
    assert h.st.pfsp_wdl[12, 0].item() == pytest.approx(0.5, rel=1e-4)
    assert h.log()[k("score/all")] == 1.0                                  # ratios do not decay


def test_inference_mode():
    """Built outside inference mode (manager construction), stepped and reset inside it (the rollout, rsl_rl
    on_policy_runner.py:82); the persistent buffers stay normal tensors. Built inside, it refuses."""
    h = Harness(2)
    with torch.inference_mode():
        h.run_until(40)
        h.step(outcome=[C.OV_WIN, C.OV_LOSS])
        h.core.log_values()
        h.core.reset(torch.tensor([0]))
    assert not h.core._ema.is_inference() and not h.core._cnt.is_inference()
    assert not h.st.pfsp_wdl.is_inference()
    h.core._ema.add_(0.0)                                                  # still writable out of the mode
    st = SumoStateV2.create(2, "cpu")
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        StatsCore(st, "cpu")


def test_state_with_wrong_tables_is_refused():
    st = SumoStateV2.create(2, "cpu")
    st.pfsp_wdl = torch.zeros(10, 3)
    with pytest.raises(ValueError):
        StatsCore(st, "cpu")


def test_pool_values():
    h = Harness(1)
    st = h.st
    st.slot_filled[[1, 6, 7, 12, 13, 22]] = True
    st.slot_iter[:] = -2
    st.slot_iter[1], st.slot_iter[6], st.slot_iter[7] = 1850, 300, 350
    st.slot_iter[12], st.slot_iter[13], st.slot_iter[22] = 100, 200, 900
    st.sampleable[[12, 13]] = True                                         # bank 22.. is not active
    v = h.log()
    assert v[k("pool/newest_iter")] == 350.0                               # recent slots only (not the HOF's 1850)
    assert v[k("pool/history_mean_iter")] == 150.0


def test_scores_table_and_types():
    h = Harness(2)
    h.st.pfsp_row[:] = torch.tensor([7, 7], dtype=torch.int16)
    h.run_until(30)
    h.step(outcome=[C.OV_WIN, C.OV_DRAW_STALL])
    s = h.core.scores()
    assert list(s) == KEYS and all(isinstance(x, float) for x in s.values())
    rows = h.core.table()
    slots = [r for r in rows if r["kind"] == "slot"]
    styles = [r for r in rows if r["kind"] == "style"]
    assert len(slots) == C.LEAGUE_SLOTS and len(styles) == len(C.STYLE_NAMES)
    assert slots[7]["wins"] == 1.0 and slots[7]["draws"] == 1.0 and slots[7]["score"] == 0.75
    assert slots[0]["group"] == "scripted" and slots[3]["group"] == "bench" and slots[0]["score"] == 0.5
    assert "pfsp_wins" in styles[0] and "pfsp_wins" not in styles[C.STYLE_LEARNED]


# --- the mjlab part (server) ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stats_mod():
    """duck_sumo.v2.stats, imported for real. mjlab.tasks first (WP0's import-order pitfall). Until WP3's
    perception.py exists, a stub module stands in for it during the import, and both are removed afterwards."""
    pytest.importorskip("mjlab")
    importlib.import_module("mjlab.tasks")
    names = ("duck_sumo.v2.perception", "duck_sumo.v2.stats")
    saved = {name: sys.modules.get(name) for name in names}
    stubbed = False
    try:
        importlib.import_module(names[0])
    except ModuleNotFoundError as e:
        if e.name != names[0]:
            raise
        stub = types.ModuleType(names[0])

        def _patched_by_the_tests(*args, **kwargs):
            raise AssertionError("the stats tests patch this")

        stub.percept_v2 = stub.camera_truth = _patched_by_the_tests
        sys.modules[names[0]] = stub
        sys.modules.pop(names[1], None)
        stubbed = True
    try:
        yield importlib.import_module(names[1])
    finally:
        if stubbed:
            pkg = sys.modules["duck_sumo.v2"]
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                    if hasattr(pkg, name.rsplit(".", 1)[1]):
                        delattr(pkg, name.rsplit(".", 1)[1])
                else:
                    sys.modules[name] = mod


class FakeView:
    """The two buffers the stats term reads from the learner's _ViewV2 (plan 5.5)."""

    def __init__(self, n):
        self.valid = torch.ones(n, dtype=torch.bool)
        self.first_hit_step = torch.full((n,), -1, dtype=torch.int32)

    def track_valid(self):
        return self.valid


class FakePercept:
    def __init__(self, n):
        self.views = {"robot": FakeView(n), "opponent": FakeView(n)}
        self.view_calls = []

    def view(self, viewer):
        self.view_calls.append(viewer)
        return self.views[viewer]


@pytest.fixture
def wired(stats_mod, monkeypatch):
    """A FakeEnv with the twist command, the percept fakes patched into stats.py, and a SumoStatsV2 built on it."""
    env = FakeEnv(6)
    env.command_manager.add_term("twist", FakeCommandTerm(env, 3))
    percept = FakePercept(env.num_envs)
    truth = {"beta": torch.full((6,), 0.1), "dist": torch.full((6,), 0.3)}
    monkeypatch.setattr(stats_mod, "percept_v2", lambda e: percept)
    monkeypatch.setattr(stats_mod, "camera_truth", lambda e, viewer: (truth["beta"].clone(), truth["dist"].clone()))
    term = stats_mod.SumoStatsV2(SimpleNamespace(params={}), env)
    return SimpleNamespace(env=env, term=term, percept=percept, truth=truth)


def test_term_construction(wired):
    env, term = wired.env, wired.term
    assert isinstance(env._sumo, SumoStateV2)                   # the term creates the v2 state first
    assert env._sumo_stats is term
    assert term._head_yaw == HEAD_YAW_INDEX
    assert wired.percept.view_calls == []                       # it never advances the percept (views[...] only)
    assert term.log_keys() == KEYS
    out = term(env)
    assert out.dtype == torch.bool and out.shape == (6,) and not out.any()
    assert term(env) is out                                      # its own tensor, never written
    assert wired.percept.view_calls == []
    assert term._view is wired.percept.views["robot"]


def test_term_refuses_a_v1_state(stats_mod, monkeypatch):
    env = FakeEnv(2)
    env._sumo = SumoState.create(2, "cpu")
    monkeypatch.setattr(stats_mod, "percept_v2", lambda e: FakePercept(2))
    with pytest.raises(TypeError):
        stats_mod.SumoStatsV2(SimpleNamespace(params={}), env)


def test_term_gathers_its_inputs(wired):
    env, term = wired.env, wired.term
    env.set_pose("robot", xy=(0.10, -0.05), yaw=0.3)
    env.set_pose("opponent", xy=(-0.20, 0.15), yaw=1.0)
    env.set_velocity("robot", lin_w=(0.2, -0.1, 0.0))
    env.set_velocity("opponent", lin_w=(-0.3, 0.05, 0.0))
    env.set_joint_pos("robot", torch.linspace(-0.5, 0.5, 14))
    env.command_manager.get_term("twist")._command[:] = torch.tensor([0.3, -0.1, 0.4])
    view = wired.percept.views["robot"]
    view.valid[:] = torch.tensor([True, False, True, False, True, False])
    view.first_hit_step[:] = torch.arange(6, dtype=torch.int32)
    captured = []
    term.core.step = captured.append
    term(env)
    x = captured[0]
    assert torch.allclose(x.p_self, env.local_xy("robot")) and torch.allclose(x.p_opp, env.local_xy("opponent"))
    assert env.scene.env_origins[:, :2].abs().sum() > 0          # the 2 m grid: world != local
    robot, opp = env.scene["robot"].data, env.scene["opponent"].data
    assert torch.equal(x.v_self_w, robot.root_link_lin_vel_w[:, :2]) and torch.equal(x.v_opp_w,
                                                                                     opp.root_link_lin_vel_w[:, :2])
    assert torch.equal(x.v_self_b, robot.root_link_lin_vel_b[:, :2])
    assert not torch.allclose(x.v_self_b, x.v_self_w)            # yawed: the body frame differs
    assert torch.equal(x.cmd, env.command_manager.get_command("twist"))
    assert torch.equal(x.head_yaw, robot.joint_pos[:, HEAD_YAW_INDEX])
    assert torch.equal(x.beta_cam, wired.truth["beta"]) and torch.equal(x.cam_dist, wired.truth["dist"])
    assert torch.equal(x.track_valid, view.valid) and torch.equal(x.first_hit_step, view.first_hit_step)


class ScriptedReferee:
    """The referee's part the stats need, on the FakeEnv: bout clock, contact clock, radii, and a scripted verdict
    (env e's bout ends as `outcomes[e]` at bout step `ends[e]`). Returns the ended mask, so the env resets."""

    def __init__(self, env, ends, outcomes):
        from duck_sumo.v2.state import sumo_state_v2
        self.st = sumo_state_v2(env)
        self.env = env
        self.ends = torch.tensor(ends, dtype=torch.int32)
        self.outcomes = torch.tensor(outcomes, dtype=torch.int8)

    def __call__(self, env):
        st = self.st
        st.bout_step.add_(1)
        st.steps_since_contact.add_(1)
        st.up_held_self.fill_(1)
        st.r_self.copy_((env.local_xy("robot")).norm(dim=-1))
        st.r_opp.copy_((env.local_xy("opponent")).norm(dim=-1))
        ended = st.bout_step >= self.ends
        st.outcome_v2.copy_(torch.where(ended, self.outcomes, torch.zeros_like(self.outcomes)))
        st.exit_how.copy_(torch.where(ended & (self.outcomes == C.OV_WIN), C.HOW_PUSH, 0).to(torch.int8))
        return ended

    def reset(self, env_ids=None):
        st = self.st
        rows = slice(None) if env_ids is None else env_ids
        st.first_bout[rows] &= st.bout_step[rows] == 0
        st.bout_step[rows] = 0
        st.steps_since_contact[rows] = 0


def test_term_in_the_env_loop_writes_the_log(wired):
    env, term = wired.env, wired.term
    st = env._sumo
    st.first_bout[:] = False                                     # as in eval
    referee = ScriptedReferee(env, ends=[60, 60, 60, 80, 80, 10**6],
                              outcomes=[C.OV_WIN, C.OV_WIN, C.OV_LOSS, C.OV_DRAW_STALL, C.OV_VOID, C.OV_NONE])
    env.termination_manager.add("referee", referee)
    env.termination_manager.add("sumo_stats", term)
    env.reset()
    log = env.extras["log"]
    assert [key for key in log if key.startswith("SelfPlay/")] == KEYS
    with torch.inference_mode():
        for _ in range(59):
            env.step()
        assert all(key in env.extras["log"] for key in KEYS)     # no reset yet: the dict stands
        _, _, terminated, _, extras = env.step()                 # bout step 60: envs 0-2 end and reset
        assert terminated.tolist() == [True, True, True, False, False, False]
        assert all(torch.is_tensor(extras["log"][key]) and extras["log"][key].dim() == 0 for key in KEYS)
        assert extras["log"][k("score/all")].item() == pytest.approx(2 / 3)
        assert st.bout_step[:3].tolist() == [0, 0, 0]
    trace = env.trace
    i_ref, i_stats = trace.index("termination:referee"), trace.index("termination:sumo_stats")
    assert i_ref < i_stats                                        # the referee's verdict is there when stats reads it
    assert trace.index("reset:terminations:referee") < trace.index("reset:terminations:sumo_stats")
    s = term.scores()
    assert s[k("score/all")] == pytest.approx(2 / 3) and s[k("outcome/loss_self")] == pytest.approx(1 / 3)
    assert len(term.table()) == C.LEAGUE_SLOTS + len(C.STYLE_NAMES)
    assert set(term.bench_snapshot()) == {name for name, _, _ in C.BENCH_ENTRIES}


def test_term_with_the_real_percept(stats_mod):
    """No percept fakes: WP3's perception.py as it is. The term must find the
    learner's view under `views`, read `track_valid()` / `first_hit_step` without advancing it, and call
    `camera_truth(env, "robot")`: a standard face-off is in view on every live step."""
    perception = sys.modules["duck_sumo.v2.perception"]
    assert hasattr(perception, "PerceptV2"), "the real duck_sumo.v2.perception, not a stub"
    env = FakeEnv(4)
    env.command_manager.add_term("twist", FakeCommandTerm(env, 3))
    term = stats_mod.SumoStatsV2(SimpleNamespace(params={}), env)
    percept = env._sumo_percept_v2
    assert term._view is percept.views["robot"]
    key = percept._key
    env._sumo.first_bout[:] = False
    referee = ScriptedReferee(env, ends=[40] * 4, outcomes=[C.OV_DRAW_TIME] * 4)
    env.termination_manager.add("referee", referee)
    env.termination_manager.add("sumo_stats", term)
    with torch.inference_mode():
        for _ in range(40):
            env.step()
    assert percept._key == key                                   # the stats never stepped the views
    s = term.scores()
    assert s[k("sense/in_view_share")] == 1.0                    # face-off: beta_cam 0, 0.30 m
    assert s[k("bout_s")] == pytest.approx(40 * DT)
