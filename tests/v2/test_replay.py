"""WP7 replay: the bout file format (duck_sumo/v2/replay_format.py), the recorder (duck_sumo/v2/replay.py) and the
viewer's pure functions (scripts/replay_viewer.py), plan 5.13 and 9.1.

The recorder's core runs above replay.py's mjlab marker, so it is executed as a namespace (the
tests/test_brain.py:27-32 pattern) and driven through tests/v2/fakes.py's FakeEnv in mjlab's step order: windows
where most steps reset no env at all, planted stale pre-reset rows, flushes per iteration and self-flushes at
capacity, short and long bouts, eval-like 128 recorded envs and play-like 4. The viewer script imports mujoco /
viser only inside its viewer class, so its pure functions load on the laptop.

Laptop (Python 3.9, torch 2.5, numpy):
    python3 -I -m pytest -q tests/v2/test_replay.py
Server only (skips without them): save_model / load_model / model_meta on a small 42-qpos MjModel (mujoco), the
mjlab recorder term's wiring (mjlab), and the end-to-end viewer run on the real sumo model: a viewer process on
TEST port 8095 (never 8085) for at most 60 s under `timeout`, fetched with curl, its state checked against the
pure functions on a known bout, and the process confirmed gone (mujoco, viser, mjviser, mjlab).
"""

import importlib.util
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import DEFAULT_Z, HEAD_YAW_INDEX, FakeEnv  # noqa: E402

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2 import replay_format as rf  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402

REPLAY_PY = ROOT / "duck_sumo" / "v2" / "replay.py"
VIEWER_PY = ROOT / "scripts" / "replay_viewer.py"
MARKER = "\n# >>> mjlab part <<<"
TEST_PORT = 8095


def _load_head() -> dict:
    """replay.py up to its mjlab marker, executed as a module namespace."""
    src = REPLAY_PY.read_text()
    assert src.count(MARKER) == 1, "replay.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_replay_head", "__file__": str(REPLAY_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(REPLAY_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


def _load_viewer():
    spec = importlib.util.spec_from_file_location("replay_viewer_under_test", VIEWER_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_head()
V = _load_viewer()
Core = R["ReplayRecorderCore"]


# --- helpers ------------------------------------------------------------------------------------------------------


def label_values(**over):
    vals = {k: 0 for k in C.REPLAY_LABELS}
    vals["bench_entry"] = -1                                      # an ordinary (not benchmark) env
    vals.update(over)
    return [vals[k] for k in C.REPLAY_LABELS]


def make_bout(T=10, **label_over):
    qpos = np.zeros((T, rf.NQ), np.float32)
    qpos[:, 0] = np.linspace(-0.15, 0.0, T)
    qpos[:, 3] = 1.0
    qpos[:, rf.NQ_DUCK] = 0.15
    qpos[:, rf.NQ_DUCK + 3] = 1.0
    est = np.zeros((T, 3), np.float32)
    est[:, :2] = (0.16, 0.01)
    est[::2, 2] = 1.0
    flags = (np.arange(T) % 256).astype(np.uint8)
    labels = rf.make_labels(label_values(**label_over), opponent="r4:1850")
    return rf.Bout(qpos=qpos, est=est, flags=flags, labels=labels)


def quat_wxyz(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def frame(xy_r, yaw_r, xy_o, yaw_o, head_yaw=0.0, z=0.12):
    q = np.zeros(rf.NQ, np.float32)
    q[0:3] = (*xy_r, z)
    q[3:7] = quat_wxyz(yaw_r)
    q[rf.FREE_Q + rf.HEAD_YAW_JOINT] = head_yaw
    q[rf.NQ_DUCK:rf.NQ_DUCK + 3] = (*xy_o, z)
    q[rf.NQ_DUCK + 3:rf.NQ_DUCK + 7] = quat_wxyz(yaw_o)
    return q


# --- format -------------------------------------------------------------------------------------------------------


def test_bout_round_trip(tmp_path):
    bout = make_bout(T=37, outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, scenario=C.SCEN_OPP_FIRST, iteration=123)
    path = rf.write_bout(tmp_path, env=2, seq=45, bout=bout)
    assert path.name == "b000123_e0002_000045.npz" == rf.bout_file_name(123, 2, 45)
    assert rf.BOUT_FILE_RE.match(path.name)
    back = rf.read_bout(path)
    assert back.qpos.dtype == np.float32 and back.qpos.shape == (37, rf.NQ)
    assert back.est.dtype == np.float32 and back.flags.dtype == np.uint8
    np.testing.assert_array_equal(back.qpos, bout.qpos)
    np.testing.assert_array_equal(back.est, bout.est)
    np.testing.assert_array_equal(back.flags, bout.flags)
    assert back.labels == bout.labels
    assert back.labels["outcome_name"] == "win" and back.labels["how_name"] == "led"
    assert back.labels["scenario_name"] == "opp_first" and back.labels["opponent"] == "r4:1850"
    with np.load(path, allow_pickle=False) as z:  # loads without pickle
        assert set(z.files) >= {"qpos", "est", "flags", "labels", "version"}


def test_bout_shape_check():
    with pytest.raises(ValueError):
        rf.Bout(qpos=np.zeros((5, rf.NQ)), est=np.zeros((4, 3)), flags=np.zeros(5))
    with pytest.raises(ValueError):
        rf.Bout(qpos=np.zeros((5, rf.NQ)), est=np.zeros((5, 3)), flags=np.zeros((5, 1)))


def test_atomic_writes(tmp_path, monkeypatch):
    """Writes go to a temporary file in the same dir and are os.replace'd into place; a failed write leaves
    neither the target nor the temporary file."""
    calls = []
    real_replace = os.replace

    def spy(src, dst):
        calls.append((Path(src).name, Path(dst).name))
        assert Path(src).parent == Path(dst).parent and Path(src).exists() and not Path(dst).exists()
        real_replace(src, dst)

    monkeypatch.setattr(rf.os, "replace", spy)
    path = rf.write_bout(tmp_path, 0, 0, make_bout())
    rf.write_meta(tmp_path, rf.default_meta())
    rf.update_index(tmp_path, [rf.index_entry(path, 0, 0, make_bout())])
    assert [d for _, d in calls] == [path.name, rf.META_FILE, rf.INDEX_FILE]
    assert all(s.startswith(".") and s.endswith(".tmp") for s, _ in calls)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(rf.os, "replace", boom)
    with pytest.raises(OSError):
        rf.write_bout(tmp_path, 0, 1, make_bout())
    assert not (tmp_path / rf.bout_file_name(0, 0, 1)).exists()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def _write_n(dir_, n, start_seq=0, T=10):
    entries = []
    for s in range(start_seq, start_seq + n):
        b = make_bout(T=T, iteration=s)
        p = rf.write_bout(dir_, env=s % 4, seq=s, bout=b)
        entries.append(rf.index_entry(p, s % 4, s, b))
    return entries


def test_index_newest_first_and_keep_cap(tmp_path):
    rf.update_index(tmp_path, _write_n(tmp_path, 4, 0), keep=6)
    rf.update_index(tmp_path, _write_n(tmp_path, 4, 4), keep=6)
    idx = rf.read_index(tmp_path)
    assert [e["seq"] for e in idx] == [7, 6, 5, 4, 3, 2]       # newest first, the 2 oldest dropped
    files = sorted(p.name for p in tmp_path.glob("b*.npz"))
    assert files == sorted(e["file"] for e in idx)              # their files deleted
    assert not (tmp_path / rf.bout_file_name(0, 0, 0)).exists()
    e = idx[0]
    assert e["frames"] == 10 and e["bytes"] > 0 and e["env"] == 3 and e["outcome_name"] == "none"


def test_index_size_cap_and_orphans(tmp_path):
    entries = _write_n(tmp_path, 6, 0, T=50)
    size = entries[0]["bytes"]
    orphan = rf.write_bout(tmp_path, 9, 99, make_bout())       # written but never indexed (a crash)
    rf.update_index(tmp_path, entries, keep=100, max_mb=(2.5 * size) / 2 ** 20)
    idx = rf.read_index(tmp_path)
    assert [e["seq"] for e in idx] == [5, 4]                    # 2 files fit in 2.5 files' bytes
    assert not orphan.exists()
    assert len(list(tmp_path.glob("b*.npz"))) == 2
    rf.update_index(tmp_path, [], keep=100, max_mb=1e-9)        # the newest is always kept
    assert [e["seq"] for e in rf.read_index(tmp_path)] == [5]


def test_read_index_missing_or_corrupt(tmp_path):
    assert rf.read_index(tmp_path) == []
    (tmp_path / rf.INDEX_FILE).write_text("{not json")
    assert rf.read_index(tmp_path) == []
    assert rf.max_seq(tmp_path) == -1
    rf.write_bout(tmp_path, 0, 17, make_bout())
    assert rf.max_seq(tmp_path) == 17                          # from the file names when the index is unreadable


def test_meta_defaults_and_round_trip(tmp_path):
    m = rf.default_meta()
    assert m["nq"] == 42
    assert m["ducks"]["robot"]["head_yaw_q"] == 7 + HEAD_YAW_INDEX == 14
    assert m["ducks"]["opponent"]["free_q"] == 21 and m["ducks"]["opponent"]["head_yaw_q"] == 35
    assert m["cam_hfov_deg"] == C.CAM_HFOV_DEG and m["cam_max_range_m"] == C.CAM_MAX_RANGE_M
    assert m["labels"] == list(C.REPLAY_LABELS) and m["dt"] == C.CTRL_DT
    m["extra"] = 1
    rf.write_meta(tmp_path, m)
    assert rf.read_meta(tmp_path) == m
    assert rf.read_meta(tmp_path / "missing")["nq"] == 42


def test_labels_names_and_phrases():
    lab = rf.make_labels(label_values(outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, exit_fallen=0, nm_before_exit=1,
                                      style=C.STYLE_MATADOR, group=C.GROUP_SCRIPTED, pilot_mode=C.PILOT_SIDESTEP,
                                      bench_entry=-1))
    assert lab["opponent"] == f"{C.VELSTAND_NAME}/matador" and lab["style_name"] == "matador"
    assert lab["pilot_name"] == "sidestepper" and lab["group_name"] == "scripted" and lab["bench_name"] == ""
    assert rf.is_dodge(lab)
    assert rf.describe_outcome(lab) == "win, led out, upright (dodge)"
    pushed = dict(lab, exit_how=C.HOW_PUSH, exit_fallen=1)
    assert not rf.is_dodge(pushed) and rf.describe_outcome(pushed) == "win, pushed out, fallen"
    assert rf.describe_outcome(dict(lab, outcome_v2=C.OV_DRAW_STALL)) == "draw (stall)"
    assert rf.describe_outcome(dict(lab, outcome_v2=C.OV_DRAW_PIN)) == "draw (learner pinned)"
    assert rf.make_labels(label_values(outcome_v2=C.OV_DRAW_PIN))["outcome_name"] == "draw_pin"
    assert lab["opp_v1"] == 0 and C.REPLAY_LABELS[-1] == "opp_v1"
    assert rf.describe_outcome(dict(lab, outcome_v2=C.OV_VOID, exit_how=C.HOW_SELF)) == "void, walked out, upright"
    # out-of-range codes never index blindly
    odd = rf.names_of({"outcome_v2": 99, "scenario": -3, "bench_entry": 7})
    assert odd["outcome_name"] == "?99" and odd["scenario_name"] == "?-3" and odd["bench_name"] == "statue"
    # learned opponents are named by the league; a failing lookup falls back
    learned = {"style": C.STYLE_LEARNED, "slot": 6, "slot_gen": 3}
    assert rf.opponent_name(learned, lambda s, g: f"self:it{s * 100 + g}") == "self:it603"
    assert rf.opponent_name(learned, lambda s, g: 1 / 0) == "slot6"
    assert rf.opponent_name({"style": C.STYLE_STATUE}) == "statue"
    with pytest.raises(ValueError):
        rf.make_labels([0, 1])
    with pytest.raises(ValueError):
        rf.make_labels(label_values(), source="nope")


def test_find_replay_dir(tmp_path):
    run = tmp_path / "run"
    (run / "replay").mkdir(parents=True)
    assert rf.find_replay_dir(run) == run / "replay"
    rf.write_meta(run / "replay", rf.default_meta())
    assert rf.find_replay_dir(run / "replay") == run / "replay"


# --- env ids, in-view ---------------------------------------------------------------------------------------------


def test_parse_env_ids():
    assert R["parse_env_ids"]("0,1,2,3") == [0, 1, 2, 3]
    assert R["parse_env_ids"]("0-127") == list(range(128))
    assert R["parse_env_ids"](" 0-3, 8,2 ") == [0, 1, 2, 3, 8]
    for bad in ("", "a", "3-1", "-2", "1-x"):
        with pytest.raises(ValueError):
            R["parse_env_ids"](bad)


def test_env_var_wins_over_params():
    resolve = R["resolve_env_ids"]
    assert resolve(8, None, environ={}) == list(C.REPLAY_ENV_IDS)
    assert resolve(8, (5, 6), environ={}) == [5, 6]
    assert resolve(8, (5, 6), environ={C.ENV_REPLAY_ENVS: "0-2"}) == [0, 1, 2]
    assert resolve(8, (5, 6), environ={C.ENV_REPLAY_ENVS: "  "}) == [5, 6]
    with pytest.warns(UserWarning):
        assert resolve(2, None, environ={}) == [0, 1]          # ids >= num_envs dropped (index safety)
    with pytest.raises(ValueError), pytest.warns(UserWarning):
        resolve(2, (5,), environ={})


def test_replay_source():
    src = R["replay_source"]
    assert src({}) == "train"
    assert src({C.ENV_REPLAY_DIR: "/x"}) == "play"
    assert src({C.ENV_REPLAY_DIR: "/x", C.ENV_EVAL: "1"}) == "eval"


def test_in_view_rows_turns_with_head():
    q = torch.tensor(np.stack([
        frame((-0.15, 0.0), 0.0, (0.15, 0.0), math.pi),                    # dead ahead
        frame((-0.15, 0.0), 0.0, (0.15, 0.0), math.pi, head_yaw=0.8),      # head turned 46 deg: out
        frame((-0.15, 0.0), 0.8, (0.15, 0.0), math.pi, head_yaw=-0.8),     # trunk + head cancel: in
        frame((-0.15, 0.0), math.pi, (0.15, 0.0), 0.0),                    # facing away
        frame((-0.15, 0.0), 0.0, (1.5, 0.0), 0.0),                         # beyond 1.5 m
    ]))
    got = R["in_view_rows"](q, rf.FREE_Q + rf.HEAD_YAW_JOINT).tolist()
    assert got == [True, False, True, False, False]


# --- recorder core on the FakeEnv ---------------------------------------------------------------------------------


class FakeView:
    """The WP3 view surface the recorder reads: est_w (n, 2) world xy and track_valid() (n,) bool."""

    def __init__(self, n):
        self.est_w = torch.zeros(n, 2)
        self.valid = torch.zeros(n, dtype=torch.bool)

    def track_valid(self):
        return self.valid


class Referee:
    """A scripted termination term: advances bout_step, ends each env's bout after its scheduled length, and
    writes the ending bout's codes into the state; its reset clears the bout clock (as SumoRefereeV2 does)."""

    EST_OFF = (0.02, -0.01)

    def __init__(self, env, st, view, lengths, release_self=5):
        self.env, self.st, self.view = env, st, view
        self.lengths = lengths                       # per env: list of bout lengths, consumed in order
        self.bout = [0] * env.num_envs               # index of the env's current bout
        self.cur = torch.tensor([lengths[i][0] for i in range(env.num_envs)], dtype=torch.int32)
        self.release_self = release_self
        self.log = []                                # (env, bout, length, iteration label expected)
        st.slot_gen.copy_(torch.arange(st.slot_gen.shape[0]) * 10)
        st.slot_iter.copy_(torch.arange(st.slot_iter.shape[0]) * 50)
        st.slot_v1.copy_(torch.arange(st.slot_v1.shape[0]) % 3 == 1)   # the crouch-gate flag per slot (F2)
        st.release_self.fill_(release_self)
        st.release_opp.fill_(2)
        self._set_bout_fields(torch.arange(env.num_envs))

    def _set_bout_fields(self, ids):
        b = torch.tensor([self.bout[i] for i in ids.tolist()], dtype=torch.int32)
        st = self.st
        st.scenario[ids] = (b % 7).to(torch.int8)
        st.group[ids] = (b % 6).to(torch.int8)
        st.style[ids] = (b % 10).to(torch.int8)
        st.pilot_mode[ids] = (b % 4).to(torch.int8)
        st.slot[ids] = (ids + b).long() % 32
        st.aggr[ids] = 0.001 * (ids.float() + 100 * b.float())
        st.fallen_self[ids] = (b % 2 == 1)
        st.takeover[ids] = (b % 3 == 2)

    def physics(self, env):
        """The robot walks +1 mm per bout step and carries its bout index in z (frames are identifiable)."""
        k = (self.st.bout_step + 1).float()
        z = DEFAULT_Z + 0.001 * torch.tensor(self.bout, dtype=torch.float32)
        env.set_pose("robot", xy=torch.stack((-0.15 + 0.001 * k, torch.zeros_like(k)), -1), z=z)

    def __call__(self, env):
        st = self.st
        st.bout_step += 1
        done = st.bout_step >= self.cur
        b = torch.tensor(self.bout, dtype=torch.int32)
        st.contact_now.copy_(st.bout_step % 4 == 1)
        st.outcome_v2.copy_(torch.where(done, 1 + b % 7, torch.zeros_like(b)).to(torch.int8))
        st.exit_how.copy_(torch.where(done, b % 5, torch.zeros_like(b)).to(torch.int8))
        st.exit_fallen.copy_(done & (b % 2 == 0))
        st.near_misses.copy_(b.to(torch.int16))
        st.nm_before_exit.copy_(b % 2 == 1)
        st.falls_self.copy_(b + 1)
        st.getups_opp.copy_(b + 2)
        st.takeovers.copy_(b % 3)
        it = (env.common_step_counter - 1) // C.NUM_STEPS_PER_ENV
        for i in done.nonzero().flatten().tolist():
            self.log.append((i, self.bout[i], int(self.cur[i]), it, bool(st.first_bout[i])))
        return done

    def reset(self, env_ids=None):
        ids = torch.arange(self.env.num_envs) if env_ids is None else torch.as_tensor(env_ids)
        st = self.st
        st.first_bout[ids] = False
        st.bout_step[ids] = 0
        st.contact_now[ids] = False
        for i in ids.tolist():
            self.bout[i] += 1
            seq = self.lengths[i]
            self.cur[i] = seq[self.bout[i] % len(seq)]
        self._set_bout_fields(ids)

    def observe(self, env):
        """The percept's advance after the forward: est = opponent xy + EST_OFF, valid unless bout_step % 3 == 0."""
        opp = env.scene["opponent"].data.root_link_pos_w[:, :2]
        self.view.est_w.copy_(opp + torch.tensor(self.EST_OFF))
        self.view.valid.copy_(self.st.bout_step % 3 != 0)
        return torch.zeros(env.num_envs, 1)


def build(n, rec_ids, lengths, *, out_dir=None, auto_flush=False, capacity=C.REPLAY_CAPACITY, keep=10_000,
          env_reset=True, plant=True):
    env = FakeEnv(n)
    st = sumo_state_v2(env)
    view = FakeView(n)
    ref = Referee(env, st, view, [lengths[i % len(lengths)] for i in range(n)])
    env.termination_manager.add("referee", ref)
    env.event_manager.add("reset_base", lambda e, ids: e.face_off(env_ids=ids))
    env.observation_manager.add("percept_v2", ref.observe)
    core = Core(env, st, rec_ids, view_fn=lambda: view, capacity=capacity, out_dir=out_dir,
                auto_flush=auto_flush, keep=keep, max_mb=10_000)
    env.recorder_manager.add("replay", core)
    if plant:  # stale garbage in every row the hooks may leave unread
        for name in ("pre_qpos", "pre_est", "qpos", "est"):
            core.buffers()[name].fill_(99.0)
        core.buffers()["labels"].fill_(77)
        core.buffers()["pre_flags"].fill_(255)
    if env_reset:
        env.reset()                                              # the vecenv wrapper's first reset
    return env, st, ref, core


def bouts_by_env(out_dir):
    out = {}
    for e in reversed(rf.read_index(out_dir)):                  # oldest first
        out.setdefault(e["env"], []).append((e, rf.read_bout(Path(out_dir) / e["file"])))
    return out


def check_bouts(out_dir, ref, rec_ids, env_reset=True):
    """Every written bout against the referee's log: frames, terminal frame, labels, flags, est."""
    by_env = bouts_by_env(out_dir)
    ended = {}
    for (i, b, L, it, first) in ref.log:
        ended.setdefault(i, []).append((b, L, it, first))
    checked = 0
    for i in rec_ids:
        got = by_env.get(i, [])
        want = ended.get(i, [])
        assert len(got) == len(want), (i, len(got), len(want))
        for k, ((entry, bout), (b, L, it, first)) in enumerate(zip(got, want)):
            lab = bout.labels
            x = bout.qpos[:, 0]
            first_rec = k == 0      # running when recording began: its frame 0 (the reset pose) was not recorded
            if first_rec:
                # complete only if an env.reset() (record_post_reset) started it
                assert lab["complete"] is env_reset
                assert bout.num_frames == L
                np.testing.assert_allclose(x, -0.15 + 0.001 * np.arange(1, L + 1), atol=1e-5)
                np.testing.assert_allclose(bout.qpos[:, 2], DEFAULT_Z + 0.001 * b, atol=1e-5)
            else:
                assert lab["complete"] is True
                assert bout.num_frames == L + 1                  # post-reset frame + one per step (terminal last)
                np.testing.assert_allclose(x, -0.15 + 0.001 * np.arange(0, L + 1), atol=1e-5)
                assert abs(bout.qpos[0, 2] - DEFAULT_Z) < 1e-5   # frame 0 = the reset pose
                # the bout's own frames carry its bout index in z (a frame from another bout would not)
                np.testing.assert_allclose(bout.qpos[1:, 2], DEFAULT_Z + 0.001 * b, atol=1e-5)
            np.testing.assert_allclose(bout.qpos[:, rf.NQ_DUCK], 0.15, atol=1e-5)   # env-local (origin removed)
            assert lab["bout_step"] == L and lab["iteration"] == it and entry["iteration"] == it
            assert lab["env"] == i and lab["first_bout"] == int(first)
            assert lab["outcome_v2"] == 1 + b % 7 and lab["exit_how"] == b % 5
            assert lab["exit_fallen"] == int(b % 2 == 0)
            assert lab["scenario"] == b % 7 and lab["group"] == b % 6 and lab["style"] == b % 10
            assert lab["pilot_mode"] == b % 4
            slot = (i + b) % 32
            assert lab["slot"] == slot and lab["slot_gen"] == slot * 10 and lab["slot_iter"] == slot * 50
            assert lab["opp_v1"] == int(slot % 3 == 1)
            assert lab["aggr_milli"] == round(1000 * 0.001 * (i + 100 * b))
            assert lab["near_misses"] == b and lab["nm_before_exit"] == b % 2
            assert lab["falls_self"] == b + 1 and lab["getups_opp"] == b + 2 and lab["takeovers"] == b % 3
            assert lab["release_self"] == 5 and lab["release_opp"] == 2
            assert lab["scenario_name"] == C.SCENARIO_NAMES[b % 7] and lab["source"] == "train"
            # flags: held while bout_step <= 5 (the applied hold, decided before the referee's increment; release 5);
            # contact when bout_step % 4 == 1; latches of the bout; in view
            steps = np.arange(bout.num_frames) + (1 if first_rec else 0)
            fl = bout.flags.astype(int)
            np.testing.assert_array_equal((fl & C.FLAG_HELD_SELF) > 0, steps <= 5)
            np.testing.assert_array_equal((fl & C.FLAG_CONTACT) > 0, steps % 4 == 1)
            # every frame, the post-reset one and the pre-reset terminal one included, carries this bout's latches
            assert (((fl & C.FLAG_FALLEN_SELF) > 0) == (b % 2 == 1)).all()
            assert (((fl & C.FLAG_TAKEOVER) > 0) == (b % 3 == 2)).all()
            assert ((fl & C.FLAG_IN_VIEW) > 0).all()
            assert ((fl & C.FLAG_HELD_OPP) > 0).tolist() == (steps <= 2).tolist()
            # est: env-local opponent xy + offset; valid from the view (terminal frame: the last advance's value)
            np.testing.assert_allclose(bout.est[:, 0], 0.15 + Referee.EST_OFF[0], atol=1e-5)
            np.testing.assert_allclose(bout.est[:, 1], Referee.EST_OFF[1], atol=1e-5)
            valid_steps = steps.copy()
            valid_steps[-1] = L - 1
            np.testing.assert_array_equal(bout.est[:, 2] > 0.5, valid_steps % 3 != 0)
            np.testing.assert_array_equal(((fl & C.FLAG_TRACK_VALID) > 0), valid_steps % 3 != 0)
            checked += 1
    return checked


def random_lengths(n, seed, lo, hi, count=60):
    g = np.random.default_rng(seed)
    return [g.integers(lo, hi + 1, size=count).tolist() for _ in range(n)]


def test_training_like_flush_per_iteration(tmp_path):
    """8 envs, 4 recorded, random bouts of 3-70 steps, a flush every 24 steps (the runner's), bouts spanning
    several flushes and several bouts inside one window."""
    env, st, ref, core = build(8, [0, 1, 2, 3], random_lengths(8, 0, 3, 70), out_dir=tmp_path)
    for it in range(20):
        for _ in range(C.NUM_STEPS_PER_ENV):
            env.step(physics=ref.physics)
        core.flush()
    assert check_bouts(tmp_path, ref, [0, 1, 2, 3]) >= 20
    names = [p.name for p in tmp_path.glob("b*.npz")]
    assert all(rf.BOUT_FILE_RE.match(n) for n in names) and not list(tmp_path.glob("*.tmp"))


def test_rollout_under_inference_mode(tmp_path):
    """rsl_rl steps the env under torch.inference_mode() (on_policy_runner.py:82) and the runner flushes outside
    it: the hooks write in place into the preallocated buffers, which stay normal tensors."""
    env, st, ref, core = build(6, [0, 1, 2, 3], random_lengths(6, 4, 5, 40), out_dir=tmp_path)
    for it in range(6):
        with torch.inference_mode():
            for _ in range(C.NUM_STEPS_PER_ENV):
                env.step(physics=ref.physics)
        core.flush()
    assert not any(b.is_inference() for b in core.buffers().values())
    assert check_bouts(tmp_path, ref, [0, 1, 2, 3]) >= 8


def test_no_reset_steps_and_stale_rows(tmp_path):
    """Synchronised bouts: every env resets on the same few steps, so most steps (and whole flush windows) have
    no reset anywhere and record_pre_reset does not run; the planted stale pre_qpos / labels rows and the rows left
    over from earlier windows must never be read."""
    lengths = [[30, 50, 30, 70, 40] for _ in range(6)]
    env, st, ref, core = build(6, [0, 2, 5], lengths, out_dir=tmp_path)
    calls = {"pre": 0, "steps": 0}
    real_pre = core.record_pre_reset

    def counting_pre(ids):
        calls["pre"] += 1
        real_pre(ids)

    core.record_pre_reset = counting_pre
    for it in range(14):
        for _ in range(C.NUM_STEPS_PER_ENV):
            env.step(physics=ref.physics)
            calls["steps"] += 1
        core.flush()
    assert calls["pre"] <= 8 < calls["steps"]                 # resets on a handful of steps only
    assert check_bouts(tmp_path, ref, [0, 2, 5]) >= 9


def test_eval_like_self_flush_128_envs(tmp_path):
    """Eval: 128 recorded envs, self-flush whenever the 48 rows are full, no explicit flush; then close()."""
    env, st, ref, core = build(128, list(range(128)), random_lengths(128, 1, 20, 90), out_dir=tmp_path,
                               auto_flush=True)
    for _ in range(C.REPLAY_CAPACITY - 1):
        env.step(physics=ref.physics)
    assert core.t == C.REPLAY_CAPACITY - 1 and not list(tmp_path.glob("b*.npz"))
    env.step(physics=ref.physics)
    assert core.t == 0 and list(tmp_path.glob("b*.npz"))       # self-flushed at capacity
    for _ in range(170):
        env.step(physics=ref.physics)
    core.close()                                              # the last partial window
    assert core.t == 0
    assert check_bouts(tmp_path, ref, list(range(128))) > 128


def test_play_like_self_flush_4_envs(tmp_path):
    env, st, ref, core = build(4, [0, 1, 2, 3], random_lengths(4, 2, 3, 120), out_dir=tmp_path, auto_flush=True)
    for _ in range(400):
        env.step(physics=ref.physics)
    core.close()
    assert check_bouts(tmp_path, ref, [0, 1, 2, 3]) >= 8


def test_first_bout_without_env_reset_is_incomplete(tmp_path):
    env, st, ref, core = build(4, [1, 3], random_lengths(4, 3, 10, 40), out_dir=tmp_path, env_reset=False)
    for _ in range(5):
        for _ in range(C.NUM_STEPS_PER_ENV):
            env.step(physics=ref.physics)
        core.flush()
    assert check_bouts(tmp_path, ref, [1, 3], env_reset=False) >= 4


def test_capacity_overrun_warns_and_marks_incomplete(tmp_path):
    env, st, ref, core = build(2, [0, 1], [[200], [200]], out_dir=tmp_path, capacity=10)
    for _ in range(25):
        env.step(physics=ref.physics)
    with pytest.warns(UserWarning, match="overwritten"):
        core.flush()
    for _ in range(200):
        env.step(physics=ref.physics)
        if core.t == 10:
            core.flush()
    core.flush()
    by_env = bouts_by_env(tmp_path)
    assert by_env and all(not b.labels["complete"] for bouts in by_env.values() for _, b in bouts[:1])


def test_no_out_dir_discards(tmp_path):
    env, st, ref, core = build(2, [0, 1], [[5], [7]])
    for _ in range(30):
        env.step(physics=ref.physics)
    assert core.flush() == 0 and core.t == 0
    core.out_dir = tmp_path
    for _ in range(30):
        env.step(physics=ref.physics)
    assert core.flush() > 0
    # the bouts open across the discarded window lost frames: marked incomplete
    first = [bouts[0][1] for bouts in bouts_by_env(tmp_path).values()]
    assert all(not b.labels["complete"] for b in first)


def test_index_caps_through_the_recorder(tmp_path):
    env, st, ref, core = build(4, [0, 1, 2, 3], [[6], [7], [8], [9]], out_dir=tmp_path, keep=5)
    for _ in range(6):
        for _ in range(C.NUM_STEPS_PER_ENV):
            env.step(physics=ref.physics)
        core.flush()
    idx = rf.read_index(tmp_path)
    assert len(idx) == 5 and len(list(tmp_path.glob("b*.npz"))) == 5
    assert [e["seq"] for e in idx] == sorted((e["seq"] for e in idx), reverse=True)
    assert idx[0]["seq"] == core.bouts_written - 1


def test_seq_continues_after_restart(tmp_path):
    env, st, ref, core = build(2, [0, 1], [[5], [6]], out_dir=tmp_path)
    for _ in range(30):
        env.step(physics=ref.physics)
    n1 = core.flush()
    env2, st2, ref2, core2 = build(2, [0, 1], [[5], [6]], out_dir=tmp_path)   # a resume into the same dir
    for _ in range(30):
        env2.step(physics=ref2.physics)
    n2 = core2.flush()
    seqs = sorted(e["seq"] for e in rf.read_index(tmp_path))
    assert seqs == list(range(n1 + n2))                         # nothing overwritten


def test_name_of_used_for_learned_opponents(tmp_path):
    env, st, ref, core = build(2, [0], [[5]], out_dir=tmp_path)
    st.style.fill_(C.STYLE_LEARNED)
    ref._set_bout_fields = lambda ids: None                     # keep the learned style through resets
    for _ in range(12):
        env.step(physics=ref.physics)
    core.flush(lambda slot, gen: f"league:{slot}:{gen}")
    labs = [b.labels for bouts in bouts_by_env(tmp_path).values() for _, b in bouts]
    assert labs and all(lab["opponent"] == f"league:{lab['slot']}:{lab['slot_gen']}" for lab in labs)


def test_fixed_iteration_label(tmp_path):
    env, st, ref, core = build(1, [0], [[5]], out_dir=tmp_path)
    core.fixed_iteration = 850
    for _ in range(12):
        env.step(physics=ref.physics)
    core.flush()
    assert {e["iteration"] for e in rf.read_index(tmp_path)} == {850}
    assert all(e["file"].startswith("b000850_") for e in rf.read_index(tmp_path))


def test_buffers_preallocated_and_index_safe():
    env, st, ref, core = build(4, [0, 3], [[5]] * 4, plant=False)
    E, Cap = 2, C.REPLAY_CAPACITY
    shapes = {k: tuple(v.shape) for k, v in core.buffers().items()}
    assert shapes == {"qpos": (Cap, E, 42), "pre_qpos": (Cap, E, 42), "est": (Cap, E, 3), "pre_est": (Cap, E, 3),
                      "flags": (Cap, E), "pre_flags": (Cap, E), "done": (Cap, E), "opened": (Cap, E),
                      "labels": (Cap, E, len(C.REPLAY_LABELS))}
    ptrs = {k: v.data_ptr() for k, v in core.buffers().items()}
    st.slot.fill_(-5)                                            # out-of-range slot codes are clamped, not indexed
    st.bench_entry.fill_(-1)
    for _ in range(12):
        env.step(physics=ref.physics)
    assert {k: v.data_ptr() for k, v in core.buffers().items()} == ptrs   # written in place only
    with torch.inference_mode():
        with pytest.raises(RuntimeError):
            Core(env, st, [0], view_fn=None)
    with pytest.raises(ValueError):
        Core(env, st, [4], view_fn=None)


def test_hooks_do_not_sync_to_host(monkeypatch):
    """record_pre_reset / record_post_reset / record_post_step never pull a tensor value to the host."""
    env, st, ref, core = build(4, [0, 1, 2, 3], [[5]] * 4, plant=False)
    env.step(physics=ref.physics)

    def forbidden(*a, **k):
        raise AssertionError("host sync on the step path")

    for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__int__", "__float__", "nonzero"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    ids = torch.tensor([0, 2])
    core.record_pre_reset(ids)
    core.record_post_reset(ids)
    core.record_post_step()
    core.record_post_reset(None)
    core.record_post_step()


def test_records_wp3_percept_view(tmp_path):
    """Cross-check with WP3's real PerceptV2 (the part above perception.py's marker): the recorder reads
    `percept_v2(env).views["robot"]` (est_w world xy, track_valid()) without advancing it, and every recorded est
    row equals that view's values at the end of the step, env origin removed."""
    path = ROOT / "duck_sumo" / "v2" / "perception.py"
    src = path.read_text()
    mod = types.ModuleType("wp3_perception_head")                  # dataclasses need the module in sys.modules
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - repo source
    finally:
        sys.modules.pop(mod.__name__, None)
    ns = mod.__dict__
    env = FakeEnv(6)
    st = sumo_state_v2(env)
    percept = ns["percept_v2"](env)

    class Obs:                                                    # PerceptV2Obs's role: read, and mark resets
        def __call__(self, env):
            return percept.observe("robot")

        def reset(self, env_ids=None):
            percept.mark_reset(env_ids)

    env.observation_manager.add("percept_v2", Obs())
    env.event_manager.add("reset_base", lambda e, ids: e.face_off(env_ids=ids))
    rec = [0, 2, 5]
    core = Core(env, st, rec, view_fn=lambda: percept.views["robot"], out_dir=tmp_path)
    env.recorder_manager.add("replay", core)
    env.reset()
    view = percept.views["robot"]
    origins = env.scene.env_origins[rec, :2]
    valid_seen = set()
    for k in range(120):
        st.bout_step += 1
        env.step(physics=lambda e: e.set_pose("robot", xy=e.local_xy("robot") + torch.tensor([0.0005, 0.0])),
                 terminate=st.bout_step >= 40)
        st.bout_step[env.reset_buf] = 0
        row = (core.t - 1) % core.capacity
        est = core.buffers()["est"][row]
        np.testing.assert_allclose(est[:, :2].numpy(), (view.est_w[rec] - origins).numpy(), atol=1e-6)
        np.testing.assert_array_equal(est[:, 2].numpy() > 0.5, view.track_valid()[rec].numpy())
        valid_seen.update(bool(v) for v in view.track_valid()[rec])
        if core.t == core.capacity:
            core.flush()
    core.flush()
    assert True in valid_seen                                      # the camera did hold a track
    bouts = [b for bs in bouts_by_env(tmp_path).values() for _, b in bs]
    assert bouts and all(np.abs(b.est[b.est[:, 2] > 0.5, :2]).max() < 1.0 for b in bouts)   # env-local, in the ring


def test_view_none_records_invalid_est(tmp_path):
    env = FakeEnv(2)
    st = sumo_state_v2(env)
    core = Core(env, st, [0, 1], view_fn=None, out_dir=tmp_path)
    core.record_post_step()
    assert core.buffers()["est"][0].abs().sum().item() == 0.0


# --- viewer pure functions ----------------------------------------------------------------------------------------


def test_fov_segments_turn_with_the_head():
    meta = rf.default_meta()
    q = frame((0.1, -0.2), 0.3, (0.4, 0.1), 0.0, head_yaw=0.5, z=0.12)
    segs = V.fov_segments(q, meta)
    assert segs.shape == (2, 2, 3)
    half = math.radians(C.CAM_HFOV_DEG / 2)
    r = C.CAM_MAX_RANGE_M
    for seg, sign in zip(segs, (1, -1)):
        np.testing.assert_allclose(seg[0], (0.1, -0.2, V.OVERLAY_Z), atol=1e-6)
        a = 0.3 + 0.5 + sign * half                                # trunk yaw + head yaw +- 30 deg
        np.testing.assert_allclose(seg[1], (0.1 + r * math.cos(a), -0.2 + r * math.sin(a), V.OVERLAY_Z),
                                   atol=1e-5)
    arc = V.fov_segments(q, meta, arc_segments=8)
    assert arc.shape == (10, 2, 3)
    np.testing.assert_allclose(arc[2, 0], segs[0, 1], atol=1e-6)
    np.testing.assert_allclose(arc[-1, 1], segs[1, 1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(arc[2:, :, :2] - [0.1, -0.2], axis=-1), r, atol=1e-6)


def test_start_lines_through_first_frame_perpendicular():
    q0 = frame((-0.2, 0.1), 0.0, (0.1, 0.5), 0.0)
    lines = V.start_lines(q0)
    assert lines.shape == (2, 2, 3)
    axis = np.array([0.3, 0.4]) / 0.5
    for line, p in zip(lines, ((-0.2, 0.1), (0.1, 0.5))):
        np.testing.assert_allclose(line.mean(0)[:2], p, atol=1e-9)              # through the duck
        d = line[1, :2] - line[0, :2]
        assert abs(np.linalg.norm(d) - rf.START_LINE_WIDTH_M) < 1e-9
        assert abs(d @ axis) < 1e-9                                              # perpendicular to the pair axis
    same = V.start_lines(frame((0.0, 0.0), 0.0, (0.0, 0.0), 0.0), width=0.2)
    np.testing.assert_allclose(same[0, :, :2], [[0.0, -0.1], [0.0, 0.1]], atol=1e-9)


def test_frame_index_and_speed():
    assert V.frame_index(10.0, 1.0, 1000) == 500
    assert V.frame_index(10.0, 0.25, 1000) == 125
    assert V.frame_index(10.0, 2.0, 600) == 599
    assert V.frame_index(-1.0, 1.0, 10) == 0 and V.frame_index(1.0, 1.0, 0) == 0
    assert V.clamp_speed(0.1) == 0.25 and V.clamp_speed(3) == 2.0 and V.clamp_speed(1.5) == 1.5


def _entry(seq, **over):
    lab = rf.make_labels(label_values(**over))
    lab.update(file=rf.bout_file_name(lab["iteration"], 0, seq), seq=seq)
    return lab


def test_filters():
    dodge = _entry(5, outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, nm_before_exit=1, scenario=C.SCEN_OPP_FIRST)
    pushed = _entry(4, outcome_v2=C.OV_WIN, exit_how=C.HOW_PUSH, exit_fallen=1, scenario=C.SCEN_STD)
    loss = _entry(3, outcome_v2=C.OV_LOSS, exit_how=C.HOW_PUSH, group=C.GROUP_HOF, style=C.STYLE_LEARNED)
    first = _entry(2, outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, nm_before_exit=1, first_bout=1)
    partial = dict(_entry(1, outcome_v2=C.OV_DRAW_TIME), complete=False)
    pinned = _entry(6, outcome_v2=C.OV_DRAW_PIN)
    assert V.filter_entries([pinned, dodge], dict(V.default_filters(), outcome="draw_pin")) == [pinned]
    entries = [dodge, pushed, loss, first, partial]
    f = V.default_filters()
    assert V.filter_entries(entries, f) == [dodge, pushed, loss]
    assert V.filter_entries(entries, dict(f, hide_first=False)) == entries
    assert V.filter_entries(entries, dict(f, outcome="dodges")) == [dodge]
    assert V.filter_entries(entries, dict(f, outcome="win", fallen="fallen")) == [pushed]
    assert V.filter_entries(entries, dict(f, how="push")) == [pushed, loss]
    assert V.filter_entries(entries, dict(f, scenario="opp_first")) == [dodge]
    assert V.filter_entries(entries, dict(f, group="hof", style="learned")) == [loss]
    assert V.filter_entries(entries, dict(f, pilot="retreater")) == []
    assert set(V.FILTER_OPTIONS["outcome"]) >= {"any", "dodges"} | set(C.OV_NAMES[1:])
    # rows written without names (older files) are matched through their codes
    bare = {k: v for k, v in dodge.items() if not k.endswith("_name")}
    assert V.entry_matches(bare, dict(f, scenario="opp_first", outcome="dodges"))
    # the training-only opp_edge start (SUMO_V2_X_OEDGE_PROB, x4/x6): selectable, and its bouts match
    edge = _entry(7, outcome_v2=C.OV_WIN, exit_how=C.HOW_PUSH, scenario=C.SCEN_OPP_EDGE)
    assert "opp_edge" in V.FILTER_OPTIONS["scenario"]
    assert V.filter_entries([edge, dodge], dict(f, scenario="opp_edge")) == [edge]


def test_advance_index():
    assert V.advance_index(3, 10, follow=False) == 2              # next newer
    assert V.advance_index(0, 10, follow=True) is None            # at the newest: loop (follow) or stop
    assert V.advance_index(20, 30, follow=True) == 0              # a long backlog: jump to the newest
    assert V.advance_index(20, 30, follow=False) == 19
    assert V.advance_index(5, 0, follow=True) is None
    assert V.advance_index(9, 3, follow=False) == 2               # an index past the end (playlist shrank)


def test_label_text():
    lab = rf.make_labels(label_values(
        iteration=812, outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, nm_before_exit=1, near_misses=2,
        scenario=C.SCEN_OPP_FIRST, group=C.GROUP_SCRIPTED, style=C.STYLE_CHARGER, pilot_mode=C.PILOT_SIDESTEP,
        bout_step=620, falls_self=1, getups_self=1, falls_opp=2, getups_opp=1, takeovers=2, aggr_milli=420,
        release_self=50, release_opp=C.HOLD_FOREVER), env=2)
    flags = np.zeros(621, np.uint8)
    flags[100:160] = C.FLAG_TAKEOVER
    md = V.bout_markdown(lab, (0, 12), flags)
    for text in ("Bout** 1 of 12", "Iteration** 812", "env 2", f"{C.VELSTAND_NAME}/charger", "**scripted**",
                 "**charger**", "**opp_first**", "1.00 s", "never (statue)", "**sidestepper**",
                 "win, led out, upright (dodge)", "12.40 s (620 steps)", "learner 1 / 1", "opponent 2 / 1",
                 "VelStand takeovers** 2 (1.2 s with VelStand)", "Near misses** 2 (one before the exit)",
                 "aggression 0.42"):
        assert text in md, text
    assert "crouch gate" not in md
    v1 = dict(lab, opp_v1=1, style=C.STYLE_LEARNED, outcome_v2=C.OV_DRAW_PIN)
    md1 = V.bout_markdown(v1, (0, 12), flags)
    assert "opponent 2 / 1 (v1 crouch gate: fallen = tipped past 40 deg)" in md1
    assert "draw (learner pinned)" in md1
    line = V.frame_line(50, 621, C.FLAG_CONTACT | C.FLAG_TAKEOVER | C.FLAG_TRACK_VALID)
    assert line == "t = 1.00 / 12.40 s · contact · VelStand has the opponent · camera track valid"
    assert V.bout_option(0, dict(lab, seq=7)).endswith("#7")


def test_port_checks():
    assert V.effective_port(8085, {}) == 8085
    assert V.effective_port(8085, {"_VISER_PORT_OVERRIDE": "8095"}) == 8095
    assert V.effective_port(8085, {"_VISER_PORT_OVERRIDE": "x"}) == 8085
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy = s.getsockname()[1]
        assert not V.port_free("127.0.0.1", busy)
    assert V.port_free("127.0.0.1", busy)                          # released


def test_viewer_refuses_a_busy_port(tmp_path, monkeypatch):
    """main() exits 3 without starting anything when the port is taken (viser would move to the next one)."""
    monkeypatch.delenv("_VISER_PORT_OVERRIDE", raising=False)
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / rf.MODEL_FILE).write_bytes(b"")                      # never loaded: the port check comes first
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        assert V.main([str(replay), "--port", str(s.getsockname()[1]), "--exit-after", "1"]) == 3


def test_viewer_imports_nothing_heavy():
    """The viewer's module level needs only numpy and the replay format (no torch, mujoco, viser, warp)."""
    code = ("import sys, importlib.util; spec = importlib.util.spec_from_file_location('v', sys.argv[1]); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "bad = [k for k in ('torch', 'mujoco', 'viser', 'mjviser', 'warp', 'mjlab') if k in sys.modules]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(VIEWER_PY)], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


# --- server: mujoco model helpers ---------------------------------------------------------------------------------

JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch",
          "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")


def tiny_model_xml() -> str:
    """Two free bodies of 14 hinges each, named like mjlab's attached entities: nq = 42, robot first."""
    def duck(name, x):
        hinges = "".join(f'<body name="{name}/b{i}"><joint name="{name}/{j}" type="hinge"/>'
                         f'<geom type="sphere" size="0.01" mass="0.01"/></body>' for i, j in enumerate(JOINTS))
        return (f'<body name="{name}/trunk_base" pos="{x} 0 0.12"><freejoint name="{name}/trunk_base_freejoint"/>'
                f'<geom type="box" size="0.05 0.04 0.03" material="{name}/shell"/>{hinges}</body>')
    return (f'<mujoco><asset><material name="robot/shell" rgba="1 1 1 1"/><material name="opponent/shell" '
            f'rgba="1 1 1 1"/></asset><worldbody><geom name="floor" type="plane" size="2 2 0.1"/>'
            f'<geom name="sumo_mark_west" type="box" size="0.004 0.05 0.0005" pos="-0.15 0 0.0025" '
            f'rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0" group="2"/>'
            f'{duck("robot", -0.15)}{duck("opponent", 0.15)}</worldbody></mujoco>')


def test_save_load_model_and_meta(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(tiny_model_xml())
    assert m.nq == 42
    path = rf.save_model(m, tmp_path)
    assert path.name == rf.MODEL_FILE and path.stat().st_size > 0
    assert not list(tmp_path.glob("*.tmp"))
    back = rf.load_model(tmp_path)
    assert (back.nq, back.ngeom, back.nbody) == (m.nq, m.ngeom, m.nbody)
    np.testing.assert_array_equal(back.qpos0, m.qpos0)
    meta = rf.model_meta(m)
    assert meta["ducks"]["robot"]["free_q"] == 0 and meta["ducks"]["opponent"]["free_q"] == 21
    assert meta["ducks"]["robot"]["head_yaw_q"] == 14 and meta["ducks"]["opponent"]["head_yaw_q"] == 35
    assert meta["ducks"]["opponent"]["root_body"] == "opponent/trunk_base"
    assert meta["joint_names"] == list(JOINTS) and meta["mujoco_version"] == mujoco.__version__
    swapped = mujoco.MjModel.from_xml_string(tiny_model_xml().replace("robot/", "tmp/").replace(
        "opponent/", "robot/").replace("tmp/", "opponent/"))
    with pytest.raises(ValueError):
        rf.model_meta(swapped)                                     # opponent first: the recorder's layout breaks


def test_viewer_prepare_model_tints_and_hides_marks():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(tiny_model_xml())
    done = V.prepare_model(m, rf.model_meta(m))
    assert done == {"robot": 1, "opponent": 1}
    rob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "robot/shell")
    opp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "opponent/shell")
    assert m.mat_rgba[opp, 0] > m.mat_rgba[opp, 2] and m.mat_rgba[rob, 2] > m.mat_rgba[rob, 0]   # red vs blue
    mark = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sumo_mark_west")
    assert m.geom_rgba[mark, 3] == 0.0


# --- server: the mjlab recorder term ------------------------------------------------------------------------------


def test_mjlab_recorder_term_wiring(tmp_path, monkeypatch):
    """SumoReplayRecorder on a FakeEnv dressed with mjlab's entity indexing and a real 42-qpos model:
    ENV_REPLAY_ENVS wins over params, ENV_REPLAY_DIR turns on the self-flush and writes model + meta, the term
    installs itself as env._sumo_replay."""
    pytest.importorskip("mjlab")
    mujoco = pytest.importorskip("mujoco")
    from types import SimpleNamespace

    import mjlab.tasks  # noqa: F401  (import order: before any microduck task package, WP0's note)
    from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

    from duck_sumo.v2.replay import SumoReplayRecorder

    env = FakeEnv(6)
    env.sim.mj_model = mujoco.MjModel.from_xml_string(tiny_model_xml())
    for name, q0 in (("robot", 0), ("opponent", 21)):
        env.scene[name].indexing = SimpleNamespace(free_joint_q_adr=torch.arange(q0, q0 + 7, dtype=torch.int32),
                                                   joint_q_adr=torch.arange(q0 + 7, q0 + 21, dtype=torch.int32))
    out = tmp_path / "eval" / "replay"
    monkeypatch.setenv(C.ENV_REPLAY_DIR, str(out))
    monkeypatch.setenv(C.ENV_REPLAY_ENVS, "1-3")
    monkeypatch.setenv(C.ENV_EVAL, "1")
    cfg = RecorderTermCfg(func=SumoReplayRecorder, params={"env_ids": (0,)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                             # no WP3 percept on a FakeEnv
        term = SumoReplayRecorder(cfg, env)
    assert isinstance(term, RecorderTerm) and env._sumo_replay is term
    assert term.env_ids == [1, 2, 3] and term.auto_flush and term.out_dir == out and term.source == "eval"
    assert (out / rf.MODEL_FILE).is_file() and rf.read_meta(out)["env_ids"] == [1, 2, 3]
    assert rf.load_model(out).nq == 42
    env.recorder_manager.add("replay", term)
    st = env._sumo
    st.release_self.fill_(0)
    for k in range(60):
        st.bout_step += 1
        env.step(terminate=(st.bout_step >= 10))
        st.bout_step[env.reset_buf] = 0
    term.close()
    idx = rf.read_index(out)
    assert idx and {e["env"] for e in idx} == {1, 2, 3} and all(e["source"] == "eval" for e in idx)
    monkeypatch.delenv(C.ENV_REPLAY_DIR)
    monkeypatch.delenv(C.ENV_REPLAY_ENVS)
    env2 = FakeEnv(6)
    env2.sim.mj_model = env.sim.mj_model
    for name in ("robot", "opponent"):
        env2.scene[name].indexing = env.scene[name].indexing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        term2 = SumoReplayRecorder(RecorderTermCfg(func=SumoReplayRecorder, params={"env_ids": (4, 5)}), env2)
    assert term2.env_ids == [4, 5] and not term2.auto_flush and term2.out_dir is None and term2.source == "eval"
    term2.prepare_dir(tmp_path / "run" / "replay")                  # the runner's call
    assert term2.out_dir == tmp_path / "run" / "replay" and (term2.out_dir / rf.META_FILE).is_file()


# --- server: the viewer end to end on the real model --------------------------------------------------------------


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _curl(url: str) -> str:
    out = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "5", url],
                         capture_output=True, text=True, timeout=15)
    return out.stdout.strip()


def _real_model():
    """The compiled sumo scene on CPU (v1 cfg: same two ducks, ring paint and qpos layout as v2)."""
    import mjlab.tasks  # noqa: F401  (WP0: import mjlab.tasks before duck_sumo modules)
    from mjlab.scene import Scene

    from duck_sumo.env import make_sumo_env_cfg

    cfg = make_sumo_env_cfg(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(m)
    return m


def known_bout(T: int, scenario: int, head_amp: float) -> rf.Bout:
    """A bout with known poses: the learner walks +x and turns its head, the opponent circles; est valid on
    alternating 25-frame blocks; takeover flagged on frames 200-260."""
    t = np.arange(T)
    qpos = np.zeros((T, rf.NQ), np.float32)
    qpos[:, 0] = -0.15 + 0.0004 * t
    qpos[:, 2] = 0.12
    yaw_r = 0.2 * np.sin(t / 60.0)
    qpos[:, 3], qpos[:, 6] = np.cos(yaw_r / 2), np.sin(yaw_r / 2)
    qpos[:, rf.FREE_Q + rf.HEAD_YAW_JOINT] = head_amp * np.sin(t / 40.0)
    ang = np.pi * t / T
    qpos[:, rf.NQ_DUCK] = 0.15 * np.cos(ang)
    qpos[:, rf.NQ_DUCK + 1] = 0.15 * np.sin(ang)
    qpos[:, rf.NQ_DUCK + 2] = 0.12
    qpos[:, rf.NQ_DUCK + 3] = 1.0
    est = np.zeros((T, 3), np.float32)
    est[:, 0] = qpos[:, rf.NQ_DUCK] + 0.03
    est[:, 1] = qpos[:, rf.NQ_DUCK + 1] - 0.02
    est[:, 2] = ((t // 25) % 2 == 0).astype(np.float32)
    flags = np.where(est[:, 2] > 0.5, C.FLAG_TRACK_VALID, 0).astype(np.uint8)
    flags[200:260] |= C.FLAG_TAKEOVER
    labels = rf.make_labels(label_values(
        iteration=812, outcome_v2=C.OV_WIN, exit_how=C.HOW_LED, nm_before_exit=1, scenario=scenario,
        group=C.GROUP_SCRIPTED, style=C.STYLE_CHARGER, pilot_mode=C.PILOT_SIDESTEP, bout_step=T - 1,
        takeovers=1, release_self=50, release_opp=10), env=1)
    return rf.Bout(qpos=qpos, est=est, flags=flags, labels=labels)


def test_viewer_end_to_end_on_the_real_model(tmp_path):
    """Synthesised bouts with the real sumo model; the viewer runs on TEST port 8095 under `timeout 60`; curl
    reaches the page; the viewer's own state matches the pure functions on the known bout; 500 frames at 1x take
    10 s +- 5 %; the process exits by itself and the port is free afterwards."""
    pytest.importorskip("mujoco")
    pytest.importorskip("viser")
    pytest.importorskip("mjviser")
    pytest.importorskip("mjlab")
    if shutil.which("curl") is None or shutil.which("timeout") is None:
        pytest.skip("needs curl and timeout")
    if not _port_free(TEST_PORT):
        pytest.skip(f"test port {TEST_PORT} is busy")
    replay = tmp_path / "run" / "replay"
    m = _real_model()
    rf.save_model(m, replay)
    meta = rf.model_meta(m)
    rf.write_meta(replay, meta)
    entries = []
    bouts = {}
    for seq, (scen, T) in enumerate(((C.SCEN_STD, 300), (C.SCEN_OPP_FIRST, 650), (C.SCEN_WIDE, 200))):
        b = known_bout(T, scen, head_amp=0.6)
        p = rf.write_bout(replay, env=1, seq=seq, bout=b)
        entries.append(rf.index_entry(p, 1, seq, b))
        bouts[p.name] = b
    rf.update_index(replay, entries)
    target = rf.bout_file_name(812, 1, 1)                          # the opp_first bout, picked by the CLI filter
    status = tmp_path / "status.json"
    env = {k: v for k, v in os.environ.items() if k != "_VISER_PORT_OVERRIDE"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = ["timeout", "60", sys.executable, "-I", str(VIEWER_PY), str(tmp_path / "run"), "--port", str(TEST_PORT),
           "--no-follow", "--scenario", "opp_first", "--exit-after", "16", "--status-json", str(status)]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 45
        code = ""
        while time.monotonic() < deadline and proc.poll() is None:
            code = _curl(f"http://127.0.0.1:{TEST_PORT}")
            if code == "200":
                break
            time.sleep(0.5)
        assert code == "200", f"viewer page not reachable (last code {code!r})"
        assert _curl(f"http://localhost:{TEST_PORT}") == "200"
        out, _ = proc.communicate(timeout=58)
    finally:
        if proc.poll() is None:                                      # our own process only
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)
    assert proc.returncode == 0, out
    assert _port_free(TEST_PORT), "the viewer left the port open"
    s = json.loads(status.read_text())
    assert s["errors"] == [], s["errors"]
    assert s["port"] == TEST_PORT and s["entries"] == 3 and s["playlist"] == 1
    cur = s["current"]
    assert cur["file"] == target and cur["frames"] == 650
    md = cur["labels_md"]
    for text in ("win, led out, upright (dodge)", "**opp_first**", "**scripted**", "**charger**",
                 "**sidestepper**", "Iteration** 812"):
        assert text in md, (text, md)
    bout = bouts[target]
    f = s["overlay"]["frame"]
    assert 0 <= f < 650
    np.testing.assert_allclose(s["overlay"]["fov"], V.fov_segments(bout.qpos[f], meta, V.FOV_ARC_SEGMENTS),
                               atol=1e-5)
    np.testing.assert_allclose(s["overlay"]["start_lines"], V.start_lines(bout.qpos[0], meta), atol=1e-5)
    np.testing.assert_allclose(s["overlay"]["true_opponent"], bout.qpos[f, rf.NQ_DUCK:rf.NQ_DUCK + 2], atol=1e-5)
    if bout.est[f, 2] > 0.5:
        assert s["overlay"]["est_visible"] and np.allclose(s["overlay"]["est_pos"], bout.est[f, :2], atol=1e-5)
    else:
        assert not s["overlay"]["est_visible"] and s["overlay"]["est_pos"] is None
    timing = s["timing"]
    assert timing["file"] == target and timing["speed"] == 1.0
    dt500 = timing["t500"] - timing["t0"]
    assert abs(dt500 - 10.0) <= 0.5, dt500                         # 500 frames at 1x: 10 s +- 5 %
    assert s["renders"] >= 15                                      # pushed at the 2 Hz idle rate (no browser here)
