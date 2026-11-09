"""duck_sumo/v2/opponent.py: the takeover, the draw overrides and pfsp_row (pure part, laptop) and the full
SumoOpponentActionV2 term on tests/v2/fakes.py's FakeEnv (server: mjlab, microduck_challenges, rsl_rl, onnx and
velstand.onnx) (plan 5.9, 9.1 test_opponent_v2).

The pure tests execute only opponent.py's text above its mjlab marker (tests/test_brain.py:27-32 pattern):
    python3 -I -m pytest -q tests/v2/test_opponent_v2.py
The term tests build VelStand from the real ONNX, the HOF / bench / history slots from a synthetic archive of
actor-shaped checkpoints (ENV_ARCHIVE), and replace percept_v2 (WP3) and OpponentPilotCommand (WP3) by fakes with
the plan's signatures (5.5: percept_v2(env).observe(viewer) -> (n, 10); 5.7: twist_opp term with `head_yaw_cmd`).
"""

import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import JOINT_NAMES, FakeCommandTerm, FakeEnv, ids  # noqa: E402

from duck_sumo.v2 import constants as C  # noqa: E402

OPPONENT_PY = ROOT / "duck_sumo" / "v2" / "opponent.py"
MARKER = "\n# >>> mjlab part <<<"


def _load_head() -> dict:
    src = OPPONENT_PY.read_text()
    assert src.count(MARKER) == 1, "opponent.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_opponent_head", "__file__": str(OPPONENT_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(OPPONENT_PY), "exec"), ns)  # noqa: S102 - our own source
    return ns


H = _load_head()


# --- takeover (pure) -------------------------------------------------------------------------------------------


class Tk:
    """The takeover buffers of n envs, stepped like process_actions steps them."""

    def __init__(self, n=3):
        self.takeover = torch.zeros(n, dtype=torch.bool)
        self.fallen_prev = torch.zeros(n, dtype=torch.bool)
        self.fallen = torch.zeros(n, dtype=torch.bool)
        self.down = torch.zeros(n, dtype=torch.int32)
        self.up = torch.zeros(n, dtype=torch.int32)
        self.statue = torch.zeros(n, dtype=torch.bool)
        self.bout_step = torch.zeros(n, dtype=torch.int32)
        self.takeovers = torch.zeros(n, dtype=torch.int32)
        self.steps = torch.zeros(n, dtype=torch.int32)
        self.end = torch.full((n,), -1, dtype=torch.int32)

    def step(self, fallen=None, down=None, up=None):
        if fallen is not None:
            self.fallen[:] = torch.as_tensor(fallen)
        if down is not None:
            self.down[:] = torch.as_tensor(down)
        if up is not None:
            self.up[:] = torch.as_tensor(up)
        self.bout_step += 1
        return H["update_takeover"](self.takeover, self.fallen_prev, self.fallen, self.down, self.up, self.statue,
                                    self.bout_step, self.takeovers, self.steps, self.end).clone()


def test_takeover_rise_hold_release_no_rearm():
    t = Tk(1)
    assert not t.step(fallen=[False], down=[3])[0]
    assert t.step(fallen=[True], down=[15])[0]                   # the latch rose last step
    assert t.takeovers.tolist() == [1] and t.steps.tolist() == [1]
    for k in range(10):                                          # down: stays VelStand's
        assert t.step(down=[16 + k])[0]
    assert t.steps.tolist() == [11]
    for k in range(1, 5):                                        # 1..4 raw-up steps: still VelStand's
        assert t.step(down=[0], up=[k])[0]
    end_step = int(t.bout_step) + 1
    assert not t.step(up=[5])[0]                                 # 0.1 s up: handed back
    assert t.end.tolist() == [end_step] and t.takeovers.tolist() == [1]
    for k in range(6, 25):                                       # the 25-step latch is still set: no re-arm
        assert not t.step(fallen=[True], down=[0], up=[k])[0]
    assert t.takeovers.tolist() == [1] and t.end.tolist() == [end_step]


def test_takeover_refall_before_latch_clears():
    t = Tk(1)
    t.step(fallen=[True], down=[15])
    t.step(down=[0], up=[5])                                     # handed back, latch still set
    for k in range(1, 15):
        assert not t.step(down=[k], up=[0])[0]                   # falling again, not yet 15 steps
    assert t.step(down=[15])[0]                                  # 15 raw-fallen steps: VelStand again
    assert t.takeovers.tolist() == [2]


def test_takeover_statue_exempt_and_counters_per_env():
    t = Tk(3)
    t.statue[1] = True
    out = t.step(fallen=[True, True, False], down=[15, 15, 0])
    assert out.tolist() == [True, False, False]
    assert t.takeovers.tolist() == [1, 0, 0] and t.end.tolist() == [-1, -1, -1]


# --- draw overrides and pfsp_row (pure) ------------------------------------------------------------------------


BENCH_STYLE = torch.tensor([e[1] for e in C.BENCH_ENTRIES])
BENCH_SLOT = torch.tensor([e[2] for e in C.BENCH_ENTRIES])


def resolve(slot, group, style, bench, still, scen):
    t = lambda v, dt=torch.long: torch.tensor(v, dtype=dt)  # noqa: E731
    return H["resolve_draw"](t(slot), t(group), t(style), t(bench, torch.int16), t(still, torch.bool),
                             t(scen, torch.int8), BENCH_STYLE, BENCH_SLOT)


def test_resolve_draw_overrides_and_rows():
    L, S = C.STYLE_LEARNED, C.STYLE_MATADOR
    cases = [  # (slot, group, style, bench, still, scenario) -> (slot, group, style, row, stand)
        ((12, C.GROUP_HISTORY, L, -1, False, C.SCEN_STD), (12, C.GROUP_HISTORY, L, 12, False)),
        ((0, C.GROUP_SCRIPTED, S, -1, False, C.SCEN_STD), (0, C.GROUP_SCRIPTED, S, 32 + S, False)),
        ((0, C.GROUP_SCRIPTED, C.STYLE_STANDER, -1, False, C.SCEN_WIDE),
         (0, C.GROUP_SCRIPTED, C.STYLE_STANDER, 32 + C.STYLE_STANDER, True)),
        ((0, C.GROUP_SCRIPTED, S, -1, False, C.SCEN_BACK_EDGE), (0, C.GROUP_SCRIPTED, C.STYLE_CHARGER, 40, False)),
        ((7, C.GROUP_RECENT, L, -1, False, C.SCEN_BACK_EDGE), (7, C.GROUP_RECENT, L, 7, False)),
        ((7, C.GROUP_RECENT, L, -1, True, C.SCEN_STILL), (0, C.GROUP_STILL, C.STYLE_STATUE, 40, True)),
        ((0, C.GROUP_SCRIPTED, S, -1, True, C.SCEN_STILL), (0, C.GROUP_STILL, C.STYLE_STATUE, 40, True)),
        ((12, C.GROUP_HISTORY, L, 0, False, C.SCEN_STD), (0, C.GROUP_BENCH, C.STYLE_CHARGER, 40, False)),
        ((12, C.GROUP_HISTORY, L, 1, False, C.SCEN_STD), (0, C.GROUP_BENCH, C.STYLE_STANDER, 40, True)),
        ((0, C.GROUP_SCRIPTED, S, 4, False, C.SCEN_STD), (C.SLOT_BENCH_PUSHER, C.GROUP_BENCH, L, 40, False)),
        ((0, C.GROUP_SCRIPTED, S, 5, False, C.SCEN_BACK_EDGE), (C.SLOT_HOF_R4, C.GROUP_BENCH, L, 40, False)),
        ((0, C.GROUP_SCRIPTED, S, 6, False, C.SCEN_STD), (C.SLOT_HOF_AWARE, C.GROUP_BENCH, L, 40, False)),
        ((0, C.GROUP_SCRIPTED, S, 2, False, C.SCEN_BACK_EDGE), (0, C.GROUP_BENCH, C.STYLE_MATADOR, 40, False)),
        ((5, C.GROUP_HOF, L, 7, True, C.SCEN_STILL), (0, C.GROUP_BENCH, C.STYLE_STATUE, 40, True)),
        ((5, C.GROUP_HOF, L, 7, False, C.SCEN_STD), (0, C.GROUP_BENCH, C.STYLE_STATUE, 40, False)),
    ]
    cols = list(zip(*[c[0] for c in cases]))
    slot, group, style, row, stand = resolve(*cols)
    for k, (_, want) in enumerate(cases):
        got = (int(slot[k]), int(group[k]), int(style[k]), int(row[k]), bool(stand[k]))
        assert got == want, (k, cases[k][0], got)
    assert row.min() >= 0 and row.max() <= C.PFSP_SINK_ROW and group.max() < C.NUM_GROUP_CODES


def test_resolve_draw_opp_edge_is_velstand_only_and_outside_pfsp():
    """opp_edge (the stalling-fix start): a learned draw becomes the statue (group still, slot 0, stand), a scripted
    draw keeps its style (no forced charger), and no opp_edge bout feeds a PFSP row. Bench envs (an eval pin) keep
    their entry."""
    L, S, E = C.STYLE_LEARNED, C.STYLE_MATADOR, C.SCEN_OPP_EDGE
    sink = C.PFSP_SINK_ROW
    cases = [  # (slot, group, style, bench, still, scenario) -> (slot, group, style, row, stand)
        ((12, C.GROUP_HISTORY, L, -1, False, E), (0, C.GROUP_STILL, C.STYLE_STATUE, sink, True)),
        ((7, C.GROUP_RECENT, L, -1, False, E), (0, C.GROUP_STILL, C.STYLE_STATUE, sink, True)),
        ((1, C.GROUP_HOF, L, -1, False, E), (0, C.GROUP_STILL, C.STYLE_STATUE, sink, True)),
        ((0, C.GROUP_SCRIPTED, S, -1, False, E), (0, C.GROUP_SCRIPTED, S, sink, False)),
        ((0, C.GROUP_SCRIPTED, C.STYLE_CHARGER, -1, False, E), (0, C.GROUP_SCRIPTED, C.STYLE_CHARGER, sink, False)),
        ((0, C.GROUP_SCRIPTED, C.STYLE_STANDER, -1, False, E), (0, C.GROUP_SCRIPTED, C.STYLE_STANDER, sink, True)),
        ((7, C.GROUP_RECENT, L, -1, True, E), (0, C.GROUP_STILL, C.STYLE_STATUE, sink, True)),
        ((0, C.GROUP_SCRIPTED, S, -1, True, E), (0, C.GROUP_STILL, C.STYLE_STATUE, sink, True)),
        ((12, C.GROUP_HISTORY, L, 4, False, E), (C.SLOT_BENCH_PUSHER, C.GROUP_BENCH, L, sink, False)),
        ((12, C.GROUP_HISTORY, L, 2, False, E), (0, C.GROUP_BENCH, C.STYLE_MATADOR, sink, False)),
        # the same draws at other starts are unchanged
        ((12, C.GROUP_HISTORY, L, -1, False, C.SCEN_STD), (12, C.GROUP_HISTORY, L, 12, False)),
        ((0, C.GROUP_SCRIPTED, S, -1, False, C.SCEN_WIDE), (0, C.GROUP_SCRIPTED, S, 32 + S, False)),
    ]
    cols = list(zip(*[c[0] for c in cases]))
    slot, group, style, row, stand = resolve(*cols)
    for k, (_, want) in enumerate(cases):
        got = (int(slot[k]), int(group[k]), int(style[k]), int(row[k]), bool(stand[k]))
        assert got == want, (k, cases[k][0], got)


def test_resolve_draw_opp_edge_random():
    g = torch.Generator().manual_seed(1)
    n = 5000
    style = torch.randint(0, 9, (n,), generator=g)
    slot = torch.where(style == C.STYLE_LEARNED, torch.randint(1, 32, (n,), generator=g), torch.zeros(n).long())
    group = torch.where(style == C.STYLE_LEARNED, torch.randint(1, 4, (n,), generator=g), torch.zeros(n).long())
    bench = torch.where(torch.rand(n, generator=g) < 0.8, torch.full((n,), -1), torch.randint(0, 8, (n,), generator=g))
    still = torch.rand(n, generator=g) < 0.2
    scen = torch.randint(0, 8, (n,), generator=g)
    s, gr, st, row, stand = H["resolve_draw"](slot, group, style, bench.short(), still, scen.char(),
                                              BENCH_STYLE, BENCH_SLOT)
    assert row.min() >= 0 and row.max() <= C.PFSP_SINK_ROW and gr.max() < C.NUM_GROUP_CODES
    edge = (scen == C.SCEN_OPP_EDGE) & (bench < 0)
    assert int(edge.sum()) > 300
    assert torch.all(row[edge] == C.PFSP_SINK_ROW)
    assert torch.all((st[edge] < C.NUM_SCRIPTED) | (st[edge] == C.STYLE_STATUE))      # VelStand bodies only
    assert torch.all(s[edge] == C.SLOT_VELSTAND)
    assert torch.all(gr[edge & (st == C.STYLE_STATUE)] == C.GROUP_STILL)
    assert torch.all(stand[edge & (st == C.STYLE_STATUE)])
    # every other row is resolved exactly as before opp_edge existed (the scenario only matters for back_edge)
    other = ~edge
    ref = H["resolve_draw"](slot, group, style, bench.short(), still,
                            torch.where(edge, torch.full_like(scen, C.SCEN_STD), scen).char(), BENCH_STYLE, BENCH_SLOT)
    for a, b in zip((s, gr, st, row, stand), ref):
        assert torch.equal(a[other], b[other])


def test_resolve_draw_index_safety_random():
    g = torch.Generator().manual_seed(0)
    n = 5000
    style = torch.randint(0, 9, (n,), generator=g)
    slot = torch.where(style == C.STYLE_LEARNED, torch.randint(1, 32, (n,), generator=g), torch.zeros(n).long())
    group = torch.where(style == C.STYLE_LEARNED, torch.randint(1, 4, (n,), generator=g), torch.zeros(n).long())
    bench = torch.randint(-1, 8, (n,), generator=g)
    bench = torch.where(torch.rand(n, generator=g) < 0.7, torch.full_like(bench, -1), bench)
    still = torch.rand(n, generator=g) < 0.1
    scen = torch.randint(0, 7, (n,), generator=g)
    s, gr, st, row, stand = H["resolve_draw"](slot, group, style, bench.short(), still, scen.char(),
                                              BENCH_STYLE, BENCH_SLOT)
    assert row.min() >= 0 and row.max() <= C.PFSP_SINK_ROW
    assert torch.all((st == C.STYLE_LEARNED) | (s == C.SLOT_VELSTAND))
    assert torch.all((row == C.PFSP_SINK_ROW) | ~(bench >= 0)) and torch.all(row[still] == C.PFSP_SINK_ROW)
    sampled = (bench < 0) & ~still
    learned = sampled & (st == C.STYLE_LEARNED)
    assert torch.equal(row[learned], s[learned])
    assert torch.all(gr[bench >= 0] == C.GROUP_BENCH) and torch.all(gr[still & (bench < 0)] == C.GROUP_STILL)
    assert torch.equal(stand, (st == C.STYLE_STANDER) | still)


def test_running_and_body_slots():
    style = torch.tensor([C.STYLE_LEARNED, C.STYLE_LEARNED, C.STYLE_CIRCLER, C.STYLE_STATUE, C.STYLE_LEARNED])
    still = torch.tensor([False, False, False, True, True])
    slot = torch.tensor([12, 7, 0, 0, 9])
    takeover = torch.tensor([False, True, False, False, False])
    assert H["running_slot"](takeover, style, still, slot).tolist() == [12, 0, 0, 0, 0]
    assert H["body_slot"](style, still, slot).tolist() == [12, 7, 0, 0, 0]


def test_standstill_mask_takeover_start_line_and_statue():
    """F1/F1b (user 2026-11-02): VelStand at a zero command under takeover, before release_opp, and for the statue
    all bout; with running_slot that is slot 0 for every such row, whatever the bout's slot."""
    takeover = torch.tensor([False, True, False, False, False, False])
    bout = torch.tensor([30, 30, 30, 30, 900, 31], dtype=torch.int32)
    release = torch.tensor([30, 30, 31, 80, C.HOLD_FOREVER, 30], dtype=torch.int32)
    statue = torch.tensor([False, False, False, False, True, True])
    stand = H["standstill_mask"](takeover, bout, release, statue)
    assert stand.tolist() == [False, True, True, True, True, True]
    style = torch.full((6,), C.STYLE_LEARNED)
    slot = torch.tensor([12, 1, 2, 7, 0, 0])
    assert H["running_slot"](stand, style, statue, slot).tolist() == [12, 0, 0, 0, 0, 0]


def test_proprio_columns_and_velstand_path(tmp_path):
    cols = H["proprio_columns"](14)
    assert cols == {"base_ang_vel": (0, 3), "projected_gravity": (3, 6), "joint_pos": (6, 20), "joint_vel": (20, 34)}
    f = tmp_path / "v.onnx"
    f.write_bytes(b"x")
    assert H["velstand_onnx_path"](str(f), {}) == f
    assert H["velstand_onnx_path"]("", {C.ENV_VELSTAND: str(f)}) == f
    with pytest.raises(FileNotFoundError, match=C.ENV_VELSTAND):
        H["velstand_onnx_path"](str(tmp_path / "none.onnx"), {})


# --- the term on FakeEnv (server) ------------------------------------------------------------------------------

ARCHIVE_ITS = {"r3": ((50, 61), (300, 61)),
               "r4": ((50, 61), (250, 61), (400, 61), (900, 61), (C.HOF_R4_IT, 61), (1850, 61)),   # HOF pick
               "aware1": ((50, 69), (800, 69), (C.HOF_AWARE_IT, 69))}   # the G2b HOF pick (aware1's final save)


def actor_state(width, seed):
    g = torch.Generator().manual_seed(seed)
    dims = (width, *C.HIDDEN_DIMS, C.ACT_DIM)
    state = {}
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        state[f"mlp.{2 * i}.weight"] = torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)
        state[f"mlp.{2 * i}.bias"] = torch.randn(d_out, generator=g) * 0.05
    std = torch.rand(1, width, generator=g) + 0.5
    state.update({"obs_normalizer._mean": torch.randn(1, width, generator=g) * 0.1, "obs_normalizer._std": std,
                  "obs_normalizer._var": std ** 2, "obs_normalizer.count": torch.tensor(10)})
    return state


@pytest.fixture(scope="module")
def archive_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("archive")
    seed = 0
    for tag, files in ARCHIVE_ITS.items():
        (root / tag).mkdir()
        for it, width in files:
            seed += 1
            torch.save({"actor_state_dict": actor_state(width, seed)}, root / tag / f"model_{it}.pt")
    return root


@pytest.fixture(scope="module")
def mjmods():
    pytest.importorskip("mjlab.tasks")          # first: see test_league.mj
    pytest.importorskip("microduck_challenges.tug_of_war.opponent")
    pytest.importorskip("rsl_rl")
    pytest.importorskip("onnx")
    path = Path("~/Developer/microduck_sims/official/microduck-policies/velstand.onnx").expanduser()
    if not path.is_file():
        pytest.skip("velstand.onnx not on this machine")
    return path


class FakePercept:
    def __init__(self, n):
        self.value = torch.zeros(n, C.PERCEPT_V2_DIM)
        self.calls = []
        self.advances = []

    def observe(self, viewer, advance=True):
        self.calls.append(viewer)
        self.advances.append(advance)
        return self.value


class FakeOppPilot(FakeCommandTerm):
    """OpponentPilotCommand's interface (plan 5.7): command (n, 3) twist, head_yaw_cmd (n,)."""

    def __init__(self, env):
        super().__init__(env, 3)
        self.head_yaw_cmd = torch.zeros(env.num_envs)


@pytest.fixture
def opp_mod(mjmods, monkeypatch):
    """duck_sumo.v2.opponent (and the real perception module it imports) with percept_v2 replaced by a fake."""
    importlib.import_module("duck_sumo.v2.perception")   # landed: a broken import must fail here, not be stubbed
    mod = importlib.import_module("duck_sumo.v2.opponent")
    percepts = {}
    monkeypatch.setattr(mod, "percept_v2", lambda env: percepts.setdefault(id(env), FakePercept(env.num_envs)))
    yield mod


NOISE = {"base_ang_vel": 0.03, "projected_gravity": 0.01, "joint_pos": 0.001, "joint_vel": 0.25}


def build(opp_mod, archive_dir, monkeypatch, n=8, bench=None, corrupt=True, **env_vars):
    from mjlab.utils.noise.noise_cfg import UniformNoiseCfg

    import duck_sumo.v2.archive as A
    A.clear_cache(blacklist=True)
    roots = ":".join(f"{tag}={archive_dir / tag}" for tag in ARCHIVE_ITS)
    monkeypatch.setenv(C.ENV_ARCHIVE, roots)
    for name in (C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL, C.ENV_VELSTAND):
        monkeypatch.delenv(name, raising=False)
    if bench:
        monkeypatch.setenv(C.ENV_BENCH, bench)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, str(v))
    env = FakeEnv(n)
    ent = env.scene["opponent"]
    ent.find_joints_by_actuator_names = lambda keys: (list(range(len(JOINT_NAMES))), list(JOINT_NAMES))
    ent.data.encoder_bias = torch.zeros(n, len(JOINT_NAMES))
    ent.set_joint_position_target = lambda target, joint_ids=None: setattr(ent, "target", target.clone())
    env.cfg.observations = {"actor": SimpleNamespace(enable_corruption=corrupt, terms={
        name: SimpleNamespace(noise=UniformNoiseCfg(n_min=-v, n_max=v)) for name, v in NOISE.items()})}
    pilot = FakeOppPilot(env)
    env.command_manager.add_term("twist_opp", pilot)
    term = opp_mod.SumoOpponentActionV2(opp_mod.SumoOpponentActionV2Cfg(), env)
    env.action_manager.set_term("opponent", term)
    return env, term, pilot


class ActSpy:
    def __init__(self, pool):
        self.pool, self.real, self.calls, self.outs = pool, pool.act, [], []
        pool.act = self

    def __call__(self, obs, slot):
        self.calls.append((obs.clone(), slot.clone()))
        out = self.real(obs, slot)
        self.outs.append(out.clone())
        return out


def live_bout(term, style, slot, still=False, bout_step=100, release=10):
    st = term._st
    st.style[:] = torch.as_tensor(style, dtype=torch.int8)
    st.slot[:] = torch.as_tensor(slot)
    st.still[:] = torch.as_tensor(still)
    st.bout_step[:] = bout_step
    st.release_opp[:] = release
    st.fallen_opp[:] = False
    st.down_held_opp[:] = 0
    st.up_held_opp[:] = 0


def test_build_slots_and_archive(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, _ = build(opp_mod, archive_dir, monkeypatch)
    st, pool = term._st, term.pool
    assert st is env._sumo and term.slot is st.slot and term.stand is st.stand
    assert pool.names[0] == C.VELSTAND_NAME and bool(st.slot_servo[0]) and not bool(st.sampleable[0])
    assert pool.names[1] == f"r4_it{C.HOF_R4_IT}" and bool(st.sampleable[1]) and not bool(st.slot_servo[1])
    assert pool.names[2] == f"aware1_it{C.HOF_AWARE_IT}" and bool(st.sampleable[2])
    assert pool.names[3] == f"r4_it{C.BENCH_PUSHER_IT}" and not bool(st.sampleable[3])
    assert int(st.slot_group[3]) == C.GROUP_BENCH
    bank0 = list(C.HISTORY_BANKS[0])
    assert pool.active_bank == 0 and all(bool(st.sampleable[s]) for s in bank0)
    tags = [pool.source[s]["tag"] for s in bank0]
    assert tags.count("r3") == 1 and tags.count("aware1") == 3 and tags.count("r4") == 6
    assert term.bench_available() == [True] * len(C.BENCH_ENTRIES)
    assert [z.name for z in term._noise] == list(NOISE)
    assert term.observe().shape == (8, C.V2_OBS_DIM)


def test_missing_hof_file_leaves_slot_empty(opp_mod, archive_dir, monkeypatch, mjmods, tmp_path):
    import shutil

    arch = tmp_path / "arch"
    shutil.copytree(archive_dir, arch)
    (arch / "r4" / f"model_{C.BENCH_PUSHER_IT}.pt").unlink()
    env, term, _ = build(opp_mod, arch, monkeypatch)
    assert not term.pool._filled[C.SLOT_BENCH_PUSHER]
    assert term.bench_available()[4] is False and sum(term.bench_available()) == 7


def test_takeover_zero_command_slot0_release(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, pilot = build(opp_mod, archive_dir, monkeypatch, n=2)
    st = term._st
    spy = ActSpy(term.pool)
    live_bout(term, [C.STYLE_LEARNED] * 2, [C.SLOT_HOF_R4] * 2)
    pilot.command[:] = torch.tensor([0.3, 0.0, 0.5])
    pilot.head_yaw_cmd[:] = 0.7
    term.process_actions(torch.zeros(2, 0))
    obs, slot = spy.calls[-1]
    assert slot.tolist() == [1, 1]
    assert torch.allclose(obs[:, 48:51], torch.tensor([0.3, 0.0, 0.5]).expand(2, 3))
    assert torch.all(obs[:, 53] == 0)                            # R4: no head-yaw servo
    st.fallen_opp[0] = True                                      # the referee latched env 0's fall
    st.down_held_opp[0] = 15
    term.process_actions(torch.zeros(2, 0))
    obs, slot = spy.calls[-1]
    assert slot.tolist() == [0, 1] and st.takeover.tolist() == [True, False]
    assert torch.all(obs[0, 48:61] == 0) and obs[1, 48] == pytest.approx(0.3)
    assert st.takeovers.tolist() == [1, 0] and st.takeover_steps.tolist() == [1, 0]
    for up in range(1, 5):
        st.down_held_opp[0], st.up_held_opp[0] = 0, up
        term.process_actions(torch.zeros(2, 0))
        assert spy.calls[-1][1].tolist() == [0, 1]
    st.bout_step[:] = 140
    st.up_held_opp[0] = 5
    term.process_actions(torch.zeros(2, 0))
    assert spy.calls[-1][1].tolist() == [1, 1] and not bool(st.takeover[0])
    assert st.takeover_end_step.tolist() == [140, -1] and st.takeover_steps.tolist() == [5, 0]
    for up in range(6, 25):                                      # the latch is still set: no re-arm
        st.up_held_opp[0] = up
        term.process_actions(torch.zeros(2, 0))
        assert spy.calls[-1][1].tolist() == [1, 1]
    assert st.takeovers.tolist() == [1, 0]


def test_statue_hold_and_head_servo(opp_mod, archive_dir, monkeypatch, mjmods):
    """F1/F1b (user 2026-11-02): the statue (all bout) and an opponent still held at the start line run VelStand
    (slot 0) at a zero command (no twist, no head servo), and the action is applied as is (HOME + VelStand), never
    a joint hold at HOME; a held learned opponent switches to its own network at release_opp."""
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    env, term, pilot = build(opp_mod, archive_dir, monkeypatch, n=5)
    st = term._st
    obs0 = TensorDict({"actor": torch.zeros(2, C.V2_OBS_DIM)}, batch_size=[2])
    model = MLPModel(obs0, {"actor": ["actor"]}, "actor", C.ACT_DIM, hidden_dims=C.HIDDEN_DIMS, activation="elu",
                     obs_normalization=True)
    slot_self = term.push_snapshot(model, 0)
    assert bool(st.slot_servo[slot_self]) and term.pool.source[slot_self]["tag"] == "self"
    spy = ActSpy(term.pool)
    # env 0: R4 (no servo); 1: scripted circler (VelStand body: servo); 2: this run's snapshot (servo);
    # 3: statue (still); 4: R4 still held before its release
    live_bout(term, [C.STYLE_LEARNED, C.STYLE_CIRCLER, C.STYLE_LEARNED, C.STYLE_STATUE, C.STYLE_LEARNED],
              [C.SLOT_HOF_R4, 0, slot_self, 0, C.SLOT_HOF_R4], still=[False, False, False, True, False])
    st.release_opp[3] = C.HOLD_FOREVER
    st.bout_step[4] = 20
    st.release_opp[4] = 40
    pilot.command[:] = torch.tensor([0.2, 0.0, 0.4])
    pilot.head_yaw_cmd[:] = torch.tensor([0.5, -0.6, 0.9, 0.3, 0.2])
    st.fallen_opp[3] = True                                      # the statue falls: no takeover
    st.down_held_opp[3] = 30
    term.process_actions(torch.zeros(5, 0))
    obs, slot = spy.calls[-1]
    act = spy.outs[-1]
    assert slot.tolist() == [1, 0, slot_self, 0, 0] and term.running_slots().tolist() == slot.tolist()
    assert obs[:, 53].tolist() == pytest.approx([0.0, -0.6, 0.9, 0.0, 0.0])
    assert torch.all(obs[3:, 48:61] == 0)                        # statue and held: zero command, no head servo
    assert torch.allclose(obs[1, 48:51], torch.tensor([0.2, 0.0, 0.4]))
    assert st.takeover.tolist() == [False] * 5
    assert term.standstill().tolist() == [False, False, False, True, True]
    assert term.standstill() is term._standstill and term.running_slots() is term._slot_eff
    home = term._offset
    processed = term._processed_actions
    assert torch.allclose(processed, home + act)                 # every row: HOME + its network's action
    assert not torch.allclose(processed[3], home[3]) and not torch.allclose(processed[4], home[4])
    assert torch.allclose(term.last_action, act)
    # VelStand at a zero command is the same network output as slot 0 on that observation
    assert torch.allclose(act[3:], spy.real(obs[3:], torch.zeros(2, dtype=torch.long)), atol=1e-5)
    # release: the held R4 switches to its own network with the twist command
    st.bout_step[4] = 40
    term.process_actions(torch.zeros(5, 0))
    obs, slot = spy.calls[-1]
    assert slot.tolist() == [1, 0, slot_self, 0, 1] and term.standstill().tolist() == [False] * 3 + [True, False]
    assert torch.allclose(obs[4, 48:51], torch.tensor([0.2, 0.0, 0.4])) and float(obs[4, 53]) == 0.0


def test_sensing_noise(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, _ = build(opp_mod, archive_dir, monkeypatch, n=64)
    a, b = term.observe(), term.observe()
    diff = (a - b).abs()
    for name, (lo, hi) in H["proprio_columns"](14).items():
        bound = NOISE[name]
        assert diff[:, lo:hi].max() > 0.2 * bound, name          # present
        assert diff[:, lo:hi].max() <= 2 * bound + 1e-6, name    # the learner's amplitude
    assert torch.equal(a[:, 34:], b[:, 34:])                     # last action, command, percept: clean
    assert a.shape == (64, C.V2_OBS_DIM)
    env2, term2, _ = build(opp_mod, archive_dir, monkeypatch, n=4, corrupt=False)
    assert term2._noise == [] and torch.equal(term2.observe(), term2.observe())


def test_observe_reads_the_percept_without_advancing(opp_mod, archive_dir, monkeypatch, mjmods):
    """process_actions runs before physics: the opponent's percept read never steps the views (a step key that
    jumped, as after runner.load restores common_step_counter, would step them twice in one control step)."""
    env, term, _ = build(opp_mod, archive_dir, monkeypatch, n=4)
    percept = term._percept
    percept.calls.clear()
    percept.advances.clear()
    term.observe()
    assert percept.calls == ["opponent"] and percept.advances == [False]


def test_reset_overrides_and_pfsp_row(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, _ = build(opp_mod, archive_dir, monkeypatch, n=32,
                         **{C.ENV_BENCH_MIN_ENVS: 16, C.ENV_BENCH_PER_ENTRY: 1})
    st = term._st
    assert st.bench_entry[:24].tolist() == [-1] * 24 and st.bench_entry[24:].tolist() == list(range(8))
    st.still[:] = False
    st.still[0:2] = True
    st.scenario[:] = C.SCEN_STD
    st.scenario[2:12] = C.SCEN_BACK_EDGE
    seen_scripted_back_edge = 0
    for rep in range(30):
        st.takeover[:] = True
        st.takeovers[:] = 3
        st.takeover_end_step[:] = 7
        term.reset(torch.arange(32))
        style, slot, group, row = st.style.long(), st.slot, st.group.long(), st.pfsp_row.long()
        assert row.min() >= 0 and row.max() <= C.PFSP_SINK_ROW
        assert torch.all(style[0:2] == C.STYLE_STATUE) and torch.all(group[0:2] == C.GROUP_STILL)
        assert torch.all(slot[0:2] == 0) and torch.all(row[0:2] == C.PFSP_SINK_ROW) and st.stand[0:2].all()
        for e in range(8):
            k = 24 + e
            name, sty, sl = C.BENCH_ENTRIES[e]
            assert int(style[k]) == sty and int(slot[k]) == (sl if sty == C.STYLE_LEARNED else 0), name
            assert int(group[k]) == C.GROUP_BENCH and int(row[k]) == C.PFSP_SINK_ROW
        for k in range(2, 24):
            if int(style[k]) == C.STYLE_LEARNED:
                assert int(row[k]) == int(slot[k]) and bool(st.sampleable[int(slot[k])])
            elif k < 12:
                assert int(style[k]) == C.STYLE_CHARGER and int(row[k]) == C.PFSP_SINK_ROW and int(slot[k]) == 0
                seen_scripted_back_edge += 1
            else:
                assert int(row[k]) == C.LEAGUE_SLOTS + int(style[k]) and int(slot[k]) == 0
        assert st.takeover.sum() == 0 and st.takeovers.sum() == 0 and torch.all(st.takeover_end_step == -1)
        assert torch.all((st.aggr >= 0) & (st.aggr < 1))
        assert torch.equal(st.stand, (style == C.STYLE_STANDER) | st.still)
    assert seen_scripted_back_edge > 0
    # a partial reset leaves the other envs' draws alone
    before = st.slot.clone(), st.style.clone()
    term.reset(ids(3, 5))
    keep = torch.ones(32, dtype=torch.bool)
    keep[[3, 5]] = False
    assert torch.equal(st.slot[keep], before[0][keep]) and torch.equal(st.style[keep], before[1][keep])


def test_env_step_and_reset_in_inference_mode(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, pilot = build(opp_mod, archive_dir, monkeypatch, n=6)
    env.reset()
    with torch.inference_mode():
        for _ in range(5):
            env.step()
        env._reset_idx(ids(1, 4))
        env.step()
    assert torch.isfinite(term._processed_actions).all()
    assert env.trace.count("process_action:opponent") == 6
    # persistent state stays writable out of inference mode (ground rule 4)
    st = term._st
    st.takeovers.add_(1)
    term._fallen_prev.fill_(False)
    term._command.zero_()


def test_rotate_history_records_from_pfsp_wdl(opp_mod, archive_dir, monkeypatch, mjmods):
    env, term, _ = build(opp_mod, archive_dir, monkeypatch, n=4)
    st, pool = term._st, term.pool
    bank0 = list(C.HISTORY_BANKS[0])
    for k, s in enumerate(bank0):
        st.pfsp_wdl[s] = torch.tensor([k + 1.0, 0.5, 2.0 * k])
    st.pfsp_wdl[C.SLOT_HOF_R4] = 99.0                            # not a history member: not recorded
    members = [(pool.source[s]["tag"], pool.source[s]["it"]) for s in bank0]
    written = term.rotate_history(50)
    assert written == list(C.HISTORY_BANKS[1]) and pool.active_bank == 1
    for k, (tag, it) in enumerate(members):
        assert term.archive.results[f"{tag}:{it}"] == pytest.approx([k + 1.0, 0.5, 2.0 * k])
    assert len(term.archive.results) == len(set(members))
    assert torch.all(st.pfsp_wdl[written] == 0)                  # new members start at the prior
    term.rotate_history(100)                                     # bank 1's (zero) results recorded, bank 0 rewritten
    assert pool.active_bank == 0


def test_manifest_restore_through_term(opp_mod, archive_dir, monkeypatch, mjmods, tmp_path):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    env, term, _ = build(opp_mod, archive_dir, monkeypatch, n=6)
    run = tmp_path / "run"
    run.mkdir()
    term.archive.self_dir = run
    obs0 = TensorDict({"actor": torch.zeros(2, C.V2_OBS_DIM)}, batch_size=[2])
    model = MLPModel(obs0, {"actor": ["actor"]}, "actor", C.ACT_DIM, hidden_dims=C.HIDDEN_DIMS, activation="elu",
                     obs_normalization=True)
    for it in (0, 50):
        slot = term.push_snapshot(model, it)
        assert term.pool.source[slot]["path"] == str(run.resolve() / f"model_{it}.pt")
        torch.save({"actor_state_dict": model.state_dict()}, run / f"model_{it}.pt")
    best = term.set_run_best(model, 50, 0.6)
    term.rotate_history(50)
    man = json.loads(json.dumps(term.manifest()))
    assert "archive" in man and man["slots"][6]["path"] == "model_0.pt" and man["slots"][best]["path"] == "model_50.pt"
    env2, term2, _ = build(opp_mod, archive_dir, monkeypatch, n=6)
    st2 = term2._st
    st2.style[:] = C.STYLE_LEARNED
    st2.slot[:] = 22                                              # bank 1 is empty in the fresh build
    term2.restore(man, run, upto=50)
    assert st2.tainted.all()
    assert torch.all(st2.slot_filled[st2.slot] | (st2.style != C.STYLE_LEARNED))   # nobody left on an empty slot
    for s in range(C.LEAGUE_SLOTS):
        assert term2.pool._filled[s] == term.pool._filled[s] and term2.pool._sampleable[s] == term.pool._sampleable[s]
    assert term2.pool.active_bank == term.pool.active_bank and term2.pool.run_best == term.pool.run_best
    assert term2.archive.self_dir == run.resolve() and term2.archive.results == term.archive.results
    assert term2.archive.self_lineage == [(run.resolve(), 50)]
    # the next launch (runner.learn) writes into a new dir: this run's earlier files stay in the self lineage
    term2.archive.self_dir = tmp_path / "run2"
    assert term2.archive.self_lineage == [(run.resolve(), 50), ((tmp_path / "run2").resolve(), None)]
    with pytest.raises(NotImplementedError):
        term2.save_pool(tmp_path / "x.pt")


def _mlp_forward(state, obs):
    """An rsl_rl actor_state_dict's deterministic forward (normalizer with eps, Linear/ELU), on its own width."""
    width = state["mlp.0.weight"].shape[1]
    x = (obs[:, :width] - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + C.NORMALIZER_EPS)
    for i in (0, 2, 4, 6):
        x = x @ state[f"mlp.{i}.weight"].T + state[f"mlp.{i}.bias"]
        if i < 6:
            x = torch.nn.functional.elu(x)
    return x


def test_real_archive_build_and_slot_parity(opp_mod, monkeypatch, mjmods):
    """The term on the real R3/R4/aware1 runs (read-only torch.load on CPU): fixed slots, the it-0 history draw
    (no self yet: r3 1, r4 5, aware1 4) and every filled slot's act against its checkpoint's own forward."""
    import duck_sumo.v2.archive as A

    roots = A.default_roots()
    if not all(p.is_dir() for p in roots.values()):
        pytest.skip("R3/R4/aware1 runs not on this machine (server only)")
    A.clear_cache(blacklist=True)
    for name in (C.ENV_ARCHIVE, C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL):
        monkeypatch.delenv(name, raising=False)
    env = FakeEnv(4)
    ent = env.scene["opponent"]
    ent.find_joints_by_actuator_names = lambda keys: (list(range(len(JOINT_NAMES))), list(JOINT_NAMES))
    ent.data.encoder_bias = torch.zeros(4, len(JOINT_NAMES))
    env.command_manager.add_term("twist_opp", FakeOppPilot(env))
    term = opp_mod.SumoOpponentActionV2(opp_mod.SumoOpponentActionV2Cfg(), env)
    pool = term.pool
    assert term.bench_available() == [True] * len(C.BENCH_ENTRIES)
    assert pool.source[C.SLOT_HOF_R4]["path"].endswith(f"_r4_fixes/model_{C.HOF_R4_IT}.pt")
    assert pool.source[C.SLOT_HOF_AWARE]["path"].endswith(f"_aware1/model_{C.HOF_AWARE_IT}.pt")
    bank = list(C.HISTORY_BANKS[0])
    tags = [pool.source[s]["tag"] for s in bank]
    assert [tags.count(t) for t in ("r3", "r4", "aware1")] == [1, 5, 4]
    assert all(pool.source[s]["it"] >= C.HISTORY_MIN_IT for s in bank)
    obs = torch.randn(32, C.V2_OBS_DIM)
    for s in [1, 2, 3] + bank:
        state = A.read_actor_state(pool.source[s]["path"])
        got = pool.act(obs, torch.full((32,), s, dtype=torch.long))
        assert torch.allclose(got, _mlp_forward(state, obs), atol=1e-5), (s, pool.names[s])
