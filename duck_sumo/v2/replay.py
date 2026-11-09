"""SumoReplayRecorder: both ducks' poses, the learner camera's estimate and the bout labels of a few envs, every
step, written as replay bouts (plan section 5.13, spec section 7).

It is an mjlab recorder term (RecorderTermCfg, mjlab recorder_manager.py:19-23; RecorderTerm :27-136), with the
hooks called at manager_based_rl_env.py:439 (`record_pre_reset`, only when some env resets, :438), :460
(`record_post_reset`) and :464 (`record_post_step`). The manager exists only when `cfg.recorders` is non-empty
(:338-341), so v1 envs never build one. The term is a class (the manager instantiates it with (cfg, env),
manager_base.py:138-139), and it installs itself as `env._sumo_replay`, where the runner finds it.

Per step, on the device, with no host sync (ground rule 5): about a dozen small gathers and in-place copies into
preallocated ring buffers of C = REPLAY_CAPACITY (48) rows by E recorded envs:
  qpos [C, E, 42], pre_qpos [C, E, 42]        sim.data.qpos rows, env origin subtracted (env-local, as the viewer's
                                              model has the ring at 0; the sumo's origins are zeros anyway, mjlab
                                              scene.py:103-108, 157)
  est [C, E, 3], pre_est [C, E, 3]            the learner view's est_w (x, y) and track_valid (WP3 PerceptV2)
  flags [C, E], pre_flags [C, E]              uint8 FLAG_* bits
  done [C, E]                                 env.reset_buf, written EVERY step: the only segmentation signal
  opened [C, E]                               a reset outside env.step (env.reset()) happened before this frame
  labels [C, E, len(REPLAY_LABELS)] int32     the ending bout's labels, gathered in record_pre_reset
`record_pre_reset` writes its rows unconditionally for all E envs (no intersection with the resetting ids, which
would need a host sync); a row's pre_* and labels are read only where done[row] is True. Whenever done[row] is
True for a recorded env, that env reset on that step, so `len(reset_env_ids) > 0` and the pre-reset hook ran on
the same step and row (rows advance only in record_post_step). A `pre_done` written in record_pre_reset would
not work: that hook does not run on steps without a reset (manager_based_rl_env.py:438), and rows are reused
from t = 0 after every flush, so it could keep a stale True (critique C1-2).

`flush(name_of)` is the host part: one `.cpu()` per buffer over the rows written since the last flush, then per
recorded env, row by row in time order:
  not done: append the frame (qpos, est, flags of the row) to the env's open bout
  done:     append the terminal frame (pre_qpos, pre_est, pre_flags of the row), close the bout with labels[row],
            and open the next bout with the row's frame (its post-reset first frame)
  opened:   drop the open bout (cut by an explicit env.reset(), it has no labels) and open a complete one
Closed bouts are written oldest first (seq order = time order) and index.json is updated once with the caps.
In training the runner flushes once per iteration (24 steps < C) from its update wrapper (plan 5.14). With
ENV_REPLAY_DIR set (play, eval) the recorder flushes itself whenever its C rows are full (a host sync, allowed in
play and eval only) and on `close()`, and writes the model and meta files at construction.

Frames per bout = bout_step + 1: the post-reset first frame, one per step, and the terminal pre-reset frame. The
first bout of each env is labelled `first_bout` (training starts envs at random episode lengths); a bout whose
start the recorder did not see is labelled complete = False. The viewer can hide both.

The pure part (env-id parsing, the in-view test, the label sources and `ReplayRecorderCore`, which holds all of
the above) sits above the marker and runs on the laptop against tests/v2/fakes.py. `SumoReplayRecorder` below the
marker only wires it to mjlab: the state, the head_yaw qpos address, the layout check, WP3's percept view.

CONTRACT DEVIATIONS (all additive):
- pre_est / pre_flags buffers (the plan lists pre_qpos only): the terminal frame's estimate and flags are the
  ending bout's, not the new bout's post-reset values.
- opened[C, E] and `record_post_reset`: an explicit env.reset() (the vecenv wrapper's first reset, an eval's own
  resets) starts a bout without a done; without it the first bout of every eval env would be glued to its reset.
- FLAG_IN_VIEW is computed from the recorded qpos rows (learner trunk, yaw, head_yaw; opponent trunk), with the
  camera_truth math of perception.py:77-83, for the E recorded rows only instead of all n envs.
- The pure part imports duck_sumo.v2.replay_format (numpy-only, pure throughout) besides constants and geom.
- Extras: `prepare_dir(out_dir)` (mkdir, model.mjb.gz, meta.json, then out_dir), `fixed_iteration` (eval pins the
  iteration label to the checkpoint), `close()` flushes when self-flushing, the env-id parser accepts "a-b" ranges
  mixed with single ids ("0-3,8").
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from duck_sumo.v2 import replay_format as rf
from duck_sumo.v2.constants import (
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    ENV_EVAL,
    ENV_REPLAY_DIR,
    ENV_REPLAY_ENVS,
    EPISODE_STEPS,
    FLAG_CONTACT,
    FLAG_FALLEN_OPP,
    FLAG_FALLEN_SELF,
    FLAG_HELD_OPP,
    FLAG_HELD_SELF,
    FLAG_IN_VIEW,
    FLAG_TAKEOVER,
    FLAG_TRACK_VALID,
    LEAD_STEPS,
    NUM_STEPS_PER_ENV,
    REPLAY_CAPACITY,
    REPLAY_ENV_IDS,
    REPLAY_KEEP_BOUTS,
    REPLAY_LABELS,
    REPLAY_MAX_MB,
    START_JITTER_STEPS,
)
from duck_sumo.v2.geom import bearing, wrap_to_pi, yaw_of

Tensor = torch.Tensor
NameOf = Callable[[int, int], str]

_HALF_FOV = math.radians(CAM_HFOV_DEG) / 2.0
_OPP_Q0 = rf.NQ_DUCK                    # the opponent's free joint starts at qpos 21
# An open bout longer than this lost its start somewhere (it cannot happen with resets at time-up); its oldest
# frames are dropped and it is marked incomplete, so host memory stays bounded.
MAX_OPEN_FRAMES = 2 * (EPISODE_STEPS + LEAD_STEPS[1] + START_JITTER_STEPS[1])

# How each REPLAY_LABELS entry is gathered in record_pre_reset: (kind, state field). Kinds: "env" = field[ids];
# "slot" = field[clamped slot of the env] (per-slot table, index-safe); "milli" = round(1000 * field[ids]);
# "iteration" = the host counter (no tensor read).
LABEL_SOURCES = {
    "iteration": ("iteration", ""),
    "outcome_v2": ("env", "outcome_v2"), "exit_how": ("env", "exit_how"), "exit_fallen": ("env", "exit_fallen"),
    "scenario": ("env", "scenario"), "group": ("env", "group"), "style": ("env", "style"),
    "pilot_mode": ("env", "pilot_mode"), "slot": ("env", "slot"),
    "slot_iter": ("slot", "slot_iter"), "slot_gen": ("slot", "slot_gen"),
    "bout_step": ("env", "bout_step"), "first_bout": ("env", "first_bout"), "tainted": ("env", "tainted"),
    "falls_self": ("env", "falls_self"), "falls_opp": ("env", "falls_opp"),
    "getups_self": ("env", "getups_self"), "getups_opp": ("env", "getups_opp"),
    "takeovers": ("env", "takeovers"), "near_misses": ("env", "near_misses"),
    "nm_before_exit": ("env", "nm_before_exit"), "bench_entry": ("env", "bench_entry"),
    "aggr_milli": ("milli", "aggr"), "release_self": ("env", "release_self"), "release_opp": ("env", "release_opp"),
    "opp_v1": ("slot", "slot_v1"),   # the crouch gate (referee.crouch_gate: non-learned bouts sit on slot 0, not v1)
}
assert tuple(LABEL_SOURCES) == REPLAY_LABELS, "LABEL_SOURCES must list REPLAY_LABELS in order"


def parse_env_ids(spec: str) -> List[int]:
    """"0,1,2,3" -> [0, 1, 2, 3]; "0-127" -> 0..127; "0-3,8" -> [0, 1, 2, 3, 8]. Duplicates are dropped, first
    occurrence kept. Raises ValueError on anything else (an empty spec included)."""
    out: List[int] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            a = int(lo)
            b = int(hi) if sep else a
        except ValueError:
            raise ValueError(f"bad env id spec {spec!r}: {part!r} is not an int or an a-b range") from None
        if a < 0 or b < a:
            raise ValueError(f"bad env id spec {spec!r}: {part!r}")
        out.extend(range(a, b + 1))
    if not out:
        raise ValueError(f"empty env id spec {spec!r}")
    return list(dict.fromkeys(out))


def resolve_env_ids(num_envs: int, params_env_ids: Optional[Sequence[int]] = None,
                    environ: Optional[Mapping[str, str]] = None) -> List[int]:
    """The recorded env ids: ENV_REPLAY_ENVS when set and non-empty (it WINS over the cfg), else the cfg's
    params["env_ids"], else REPLAY_ENV_IDS. Ids >= num_envs are dropped with a warning (every index stays in range,
    ground rule 10); none left raises ValueError."""
    environ = os.environ if environ is None else environ
    spec = environ.get(ENV_REPLAY_ENVS, "").strip()
    if spec:
        wanted = parse_env_ids(spec)
    else:
        wanted = list(dict.fromkeys(int(i) for i in (REPLAY_ENV_IDS if params_env_ids is None else params_env_ids)))
    ids = [i for i in wanted if 0 <= i < num_envs]
    if len(ids) < len(wanted):
        warnings.warn(f"[replay] env ids {sorted(set(wanted) - set(ids))} are not below num_envs {num_envs}; "
                      f"recording {ids}", stacklevel=2)
    if not ids:
        raise ValueError(f"no recorded env id below num_envs {num_envs} (wanted {wanted})")
    return ids


def in_view_rows(qpos: Tensor, head_yaw_q: int, half_fov: float = _HALF_FOV,
                 max_range: float = CAM_MAX_RANGE_M) -> Tensor:
    """(E,) bool: the opponent's trunk is inside the learner camera's field of view and range, from qpos rows
    (E, 42). The camera_truth math (perception.py:77-83): bearing of the opponent from the learner's trunk heading,
    minus the head_yaw joint (the FOV turns with the head), against half the HFOV; trunk-to-trunk distance."""
    p_me, p_opp = qpos[:, 0:2], qpos[:, _OPP_Q0:_OPP_Q0 + 2]
    beta_cam = wrap_to_pi(bearing(p_me, yaw_of(qpos[:, 3:7]), p_opp) - qpos[:, head_yaw_q])
    return (beta_cam.abs() < half_fov) & ((p_opp - p_me).norm(dim=-1) < max_range)


def replay_source(environ: Optional[Mapping[str, str]] = None) -> str:
    """"eval" when ENV_EVAL == "1", "play" when only ENV_REPLAY_DIR is set, else "train"."""
    environ = os.environ if environ is None else environ
    if environ.get(ENV_EVAL, "").strip() == "1":
        return "eval"
    return "play" if environ.get(ENV_REPLAY_DIR, "").strip() else "train"


class _OpenBout:
    """The frames of one env's bout so far, on the host, in chunks (concatenated when the bout closes)."""

    __slots__ = ("qpos", "est", "flags", "frames", "complete")

    def __init__(self, complete: bool):
        self.qpos: List[np.ndarray] = []
        self.est: List[np.ndarray] = []
        self.flags: List[np.ndarray] = []
        self.frames = 0
        self.complete = complete

    def add(self, qpos: np.ndarray, est: np.ndarray, flags: np.ndarray) -> None:
        if len(qpos) == 0:
            return
        # copies: the slices are strided views into a whole flush window, which they would keep alive
        self.qpos.append(np.array(qpos, dtype=np.float32))
        self.est.append(np.array(est, dtype=np.float32))
        self.flags.append(np.array(flags, dtype=np.uint8))
        self.frames += len(qpos)
        if self.frames > MAX_OPEN_FRAMES:
            q, e, f = self.arrays()
            self.qpos, self.est, self.flags = [q[-MAX_OPEN_FRAMES:]], [e[-MAX_OPEN_FRAMES:]], [f[-MAX_OPEN_FRAMES:]]
            self.frames = MAX_OPEN_FRAMES
            self.complete = False

    def arrays(self):
        if not self.qpos:
            return (np.zeros((0, rf.NQ), np.float32), np.zeros((0, rf.EST_DIM), np.float32),
                    np.zeros((0,), np.uint8))
        return np.concatenate(self.qpos), np.concatenate(self.est), np.concatenate(self.flags)


class ReplayRecorderCore:
    """The recorder's buffers, hooks and flush, written against a duck-typed env (see the module docstring).

    The env needs `num_envs`, `device`, `sim.data.qpos` (n, 42), `reset_buf` (n,) bool, `common_step_counter`
    (int) and `scene.env_origins` (n, 3); `st` is the SumoStateV2. `view_fn()` returns the learner's percept view
    (an object with `est_w` (n, 2) world xy and `track_valid()` (n,) bool); None records est as invalid.
    `name_of(slot, gen)` names league slots at flush time (`default_name_of` when flush gets none)."""

    def __init__(self, env, st, env_ids: Sequence[int], *, view_fn: Optional[Callable[[], object]] = None,
                 head_yaw_q: int = rf.FREE_Q + rf.HEAD_YAW_JOINT, capacity: int = REPLAY_CAPACITY,
                 out_dir: Optional[Path] = None, auto_flush: bool = False, source: str = "train",
                 keep: int = REPLAY_KEEP_BOUTS, max_mb: int = REPLAY_MAX_MB,
                 default_name_of: Optional[Callable[[], Optional[NameOf]]] = None):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("ReplayRecorderCore built inside torch.inference_mode(): its buffers would be "
                               "inference tensors (plan ground rule 4)")
        if source not in rf.SOURCES:
            raise ValueError(f"source must be one of {rf.SOURCES}, got {source!r}")
        n, dev = int(env.num_envs), env.device
        ids = [int(i) for i in env_ids]
        if not ids or min(ids) < 0 or max(ids) >= n:
            raise ValueError(f"recorded env ids {ids} must be non-empty and below num_envs {n}")
        self._env, self._st = env, st
        self.env_ids = ids
        self._ids = torch.tensor(ids, dtype=torch.long, device=dev)
        self._view_fn = view_fn
        self._head_yaw_q = int(head_yaw_q)
        self._default_name_of = default_name_of
        self.capacity = C = int(capacity)
        E, L, nq = len(ids), len(REPLAY_LABELS), rf.NQ
        f32 = dict(dtype=torch.float32, device=dev)
        self._qpos = torch.zeros(C, E, nq, **f32)
        self._pre_qpos = torch.zeros(C, E, nq, **f32)
        self._est = torch.zeros(C, E, rf.EST_DIM, **f32)
        self._pre_est = torch.zeros(C, E, rf.EST_DIM, **f32)
        self._flags = torch.zeros(C, E, dtype=torch.uint8, device=dev)
        self._pre_flags = torch.zeros(C, E, dtype=torch.uint8, device=dev)
        self._done = torch.zeros(C, E, dtype=torch.bool, device=dev)
        self._opened = torch.zeros(C, E, dtype=torch.bool, device=dev)
        self._labels = torch.zeros(C, E, L, dtype=torch.int32, device=dev)
        self._pending_open = torch.zeros(E, dtype=torch.bool, device=dev)
        # qpos -= offset puts both free joints' xy into env-local coordinates. The origins are static (zeros in
        # the sumo, terrain None: mjlab scene.py:157), so the offset is built once.
        origins = env.scene.env_origins.index_select(0, self._ids)[:, :2].to(torch.float32)
        self._qpos_offset = torch.zeros(E, nq, **f32)
        self._qpos_offset[:, 0:2] = origins
        self._qpos_offset[:, _OPP_Q0:_OPP_Q0 + 2] = origins
        self._origin_xy = origins.clone()
        self._sources = [(k,) + LABEL_SOURCES[k] for k in REPLAY_LABELS]
        num_slots = int(st.slot_iter.shape[0])
        self._max_slot = num_slots - 1
        # host side
        self.t = 0
        self._out_dir: Optional[Path] = None
        self._seq: Optional[int] = None
        self.out_dir = out_dir
        self.auto_flush = bool(auto_flush)
        self.source = source
        self.keep, self.max_mb = int(keep), int(max_mb)
        self.fixed_iteration: Optional[int] = None
        self.bouts_written = 0
        self._open: List[_OpenBout] = [_OpenBout(complete=False) for _ in ids]

    # --- host settings ---------------------------------------------------------------------------------------

    @property
    def out_dir(self) -> Optional[Path]:
        return self._out_dir

    @out_dir.setter
    def out_dir(self, value) -> None:
        self._out_dir = None if value is None or str(value) == "" else Path(value)
        self._seq = None  # re-read the directory's newest seq at the next flush

    # --- per-step hooks (device only, no host sync) ----------------------------------------------------------

    def _gather(self, field: Tensor) -> Tensor:
        return field.index_select(0, self._ids)

    def _est_now(self) -> Tensor:
        """(E, 3): the learner view's est_w (env-local) and track_valid as 1.0 / 0.0."""
        view = self._view_fn() if self._view_fn is not None else None
        if view is None:
            return torch.zeros(len(self.env_ids), rf.EST_DIM, dtype=torch.float32, device=self._ids.device)
        xy = self._gather(view.est_w)[:, :2].to(torch.float32) - self._origin_xy
        valid = self._gather(view.track_valid()).to(torch.float32)
        return torch.cat((xy, valid[:, None]), dim=-1)

    def _flags_now(self, qpos_rows: Tensor, track_valid: Tensor) -> Tensor:
        """(E,) uint8 FLAG_* bits of the recorded envs, from the state and the given qpos rows.

        HELD_* mark the frame whose action was the start-pose hold. The hold is decided in process_action, BEFORE
        the referee's bout_step += 1 (hold.py `bout_step < release_self`; the opponent term the same with
        release_opp), and both hooks run after that increment, so the applied hold is `bout_step <= release` here,
        the convention of stats.py ("held"). A post-reset frame (bout_step 0) is held either way."""
        st, g = self._st, self._gather
        bout_step = g(st.bout_step)
        bits = (g(st.contact_now).to(torch.int32) * FLAG_CONTACT
                + g(st.fallen_self).to(torch.int32) * FLAG_FALLEN_SELF
                + g(st.fallen_opp).to(torch.int32) * FLAG_FALLEN_OPP
                + g(st.takeover).to(torch.int32) * FLAG_TAKEOVER
                + in_view_rows(qpos_rows, self._head_yaw_q).to(torch.int32) * FLAG_IN_VIEW
                + track_valid.to(torch.int32) * FLAG_TRACK_VALID
                + (bout_step <= g(st.release_self)).to(torch.int32) * FLAG_HELD_SELF
                + ((bout_step <= g(st.release_opp)) | g(st.still)).to(torch.int32) * FLAG_HELD_OPP)
        return bits.to(torch.uint8)

    def _write_frame(self, qpos_buf: Tensor, est_buf: Tensor, flags_buf: Tensor, row: int) -> None:
        q = self._gather(self._env.sim.data.qpos).to(torch.float32)
        torch.sub(q, self._qpos_offset, out=qpos_buf[row])
        est = self._est_now()
        est_buf[row] = est
        flags_buf[row] = self._flags_now(qpos_buf[row], est[:, 2] > 0.5)

    def _iteration(self) -> int:
        """The training iteration whose rollout holds this step: the counter is incremented before the
        terminations (manager_based_rl_env.py:424), so steps it*24+1 .. it*24+24 belong to iteration it. mjlab's
        runner restores the counter on load (mjlab rl/runner.py:140), so the label survives a resume."""
        if self.fixed_iteration is not None:
            return int(self.fixed_iteration)
        return max(int(self._env.common_step_counter) - 1, 0) // NUM_STEPS_PER_ENV

    def record_pre_reset(self, env_ids: Tensor) -> None:
        """Before _reset_idx (manager_based_rl_env.py:439): the terminal frame and the ending bout's labels of
        every recorded env, written unconditionally into this step's row (validity comes from done[row])."""
        del env_ids  # rows are written for all recorded envs; no intersection, no host sync
        row = self.t % self.capacity
        self._write_frame(self._pre_qpos, self._pre_est, self._pre_flags, row)
        st, g, lab = self._st, self._gather, self._labels[row]
        slot = g(st.slot).long().clamp(0, self._max_slot)  # index-safe slot for the per-slot tables
        for k, (_, kind, name) in enumerate(self._sources):
            if kind == "iteration":
                lab[:, k] = self._iteration()
            elif kind == "env":
                lab[:, k] = g(getattr(st, name))
            elif kind == "slot":
                lab[:, k] = getattr(st, name).index_select(0, slot)
            else:  # "milli"
                lab[:, k] = (g(getattr(st, name)).to(torch.float32) * 1000.0).round()

    def record_post_reset(self, env_ids) -> None:
        """After a reset completes (manager_based_rl_env.py:369 in env.reset(), :460 in env.step()): mark the
        recorded envs among `env_ids` so the next frame opens a bout. Inside env.step the same step's done row
        already does that; this matters for resets outside env.step. Device op only (torch.isin)."""
        if env_ids is None or isinstance(env_ids, slice):
            self._pending_open.fill_(True)
            return
        ids = torch.as_tensor(env_ids, device=self._ids.device).long()
        self._pending_open |= torch.isin(self._ids, ids)

    def record_post_step(self) -> None:
        """End of env.step (manager_based_rl_env.py:464): this step's frame (post-reset for envs that reset), and
        done = reset_buf. Self-flushes (host sync) when the C rows are full and auto_flush is on (play/eval)."""
        row = self.t % self.capacity
        self._write_frame(self._qpos, self._est, self._flags, row)
        done = self._gather(self._env.reset_buf).bool()
        self._done[row] = done
        self._opened[row] = self._pending_open & ~done
        self._pending_open.zero_()
        self.t += 1
        if self.auto_flush and self.t >= self.capacity:
            try:
                self.flush()
            except Exception as e:  # noqa: BLE001 - the replay is a report; play/eval goes on
                warnings.warn(f"[replay] self-flush failed (recording continues): {e!r}", stacklevel=2)

    # --- host: flush and close -------------------------------------------------------------------------------

    def _discard(self) -> None:
        self._open = [_OpenBout(complete=False) for _ in self.env_ids]

    def flush(self, name_of: Optional[NameOf] = None) -> int:
        """Write every bout that closed since the last flush; returns how many were written (module docstring).
        With no out_dir the rows are discarded and the open bouts dropped (they lost frames)."""
        t, C = self.t, self.capacity
        self.t = 0
        if t == 0:
            return 0
        if self._out_dir is None:
            self._discard()
            return 0
        wrapped = t > C
        if wrapped:
            warnings.warn(f"[replay] {t} steps since the last flush > capacity {C}: the oldest {t - C} rows were "
                          "overwritten; open bouts are marked incomplete", stacklevel=2)
            order = np.r_[np.arange(t % C, C), np.arange(0, t % C)]
            take = slice(0, C)
        else:
            order = np.arange(t)
            take = slice(0, t)

        def host(buf: Tensor) -> np.ndarray:
            return buf[take].cpu().numpy()[order]

        qpos, pre_qpos = host(self._qpos), host(self._pre_qpos)
        est, pre_est = host(self._est), host(self._pre_est)
        flags, pre_flags = host(self._flags), host(self._pre_flags)
        done, opened, labels = host(self._done), host(self._opened), host(self._labels)

        closed = []  # (row, j, open bout, label row)
        for j in range(len(self.env_ids)):
            ob = self._open[j]
            if wrapped:
                ob.complete = False
            start = 0
            for r in np.flatnonzero(done[:, j] | opened[:, j]):
                ob.add(qpos[start:r, j], est[start:r, j], flags[start:r, j])
                if done[r, j]:
                    ob.add(pre_qpos[r:r + 1, j], pre_est[r:r + 1, j], pre_flags[r:r + 1, j])
                    closed.append((int(r), j, ob, labels[r, j]))
                ob = _OpenBout(complete=True)
                start = int(r)
            ob.add(qpos[start:, j], est[start:, j], flags[start:, j])
            self._open[j] = ob
        if not closed:
            return 0
        return self._write(closed, name_of)

    def _write(self, closed, name_of: Optional[NameOf]) -> int:
        out = self._out_dir
        out.mkdir(parents=True, exist_ok=True)
        if self._seq is None:
            self._seq = rf.max_seq(out) + 1
        if name_of is None and self._default_name_of is not None:
            try:
                name_of = self._default_name_of()
            except Exception:  # noqa: BLE001 - names are cosmetic
                name_of = None
        entries = []
        for _, j, ob, lab in sorted(closed, key=lambda c: (c[0], c[1])):
            if ob.frames < 2:  # a bout the recorder saw only the terminal frame of
                continue
            env_id = self.env_ids[j]
            labels = rf.make_labels(lab.tolist(), source=self.source, complete=ob.complete, env=env_id)
            labels["opponent"] = rf.opponent_name(labels, name_of)
            q, e, f = ob.arrays()
            bout = rf.Bout(qpos=q, est=e, flags=f, labels=labels)
            path = rf.write_bout(out, env_id, self._seq, bout)
            entries.append(rf.index_entry(path, env_id, self._seq, bout))
            self._seq += 1
        if entries:
            rf.update_index(out, entries, keep=self.keep, max_mb=self.max_mb)
        self.bouts_written += len(entries)
        return len(entries)

    def close(self) -> None:
        """Env close (manager_based_rl_env.py:494 -> recorder_manager.py:185-188): a self-flushing recorder writes
        its last rows."""
        if self.auto_flush and self.t > 0:
            try:
                self.flush()
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"[replay] final flush failed: {e!r}", stacklevel=2)

    def buffers(self) -> Dict[str, Tensor]:
        """The device buffers by name (tests, G4 memory accounting)."""
        return {"qpos": self._qpos, "pre_qpos": self._pre_qpos, "est": self._est, "pre_est": self._pre_est,
                "flags": self._flags, "pre_flags": self._pre_flags, "done": self._done, "opened": self._opened,
                "labels": self._labels}


# >>> mjlab part <<<

from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg  # noqa: E402

from duck_sumo.v2.state import sumo_state_v2  # noqa: E402


class SumoReplayRecorder(ReplayRecorderCore, RecorderTerm):
    """The mjlab recorder term (module docstring). cfg: `RecorderTermCfg(func=SumoReplayRecorder,
    params={"env_ids": REPLAY_ENV_IDS})` (plan 5.15 step 10). ENV_REPLAY_ENVS wins over params["env_ids"];
    ENV_REPLAY_DIR turns on the self-flush and writes the model and meta files at construction (play, eval).
    In training the runner sets `out_dir` (or calls `prepare_dir`) and flushes once per iteration."""

    def __init__(self, cfg: RecorderTermCfg, env):
        RecorderTerm.__init__(self, cfg, env)  # self._env and self.cfg (recorder_manager.py:65-67)
        st = sumo_state_v2(env)                 # before anything else (plan section 3, first-creator trap)
        params = dict(getattr(cfg, "params", {}) or {})
        env_ids = resolve_env_ids(env.num_envs, params.get("env_ids"))
        robot, opponent = env.scene["robot"], env.scene["opponent"]
        free_r = robot.indexing.free_joint_q_adr.tolist()
        free_o = opponent.indexing.free_joint_q_adr.tolist()
        nq = int(env.sim.mj_model.nq)
        if (nq, free_r[:1], free_o[:1]) != (rf.NQ, [0], [_OPP_Q0]):
            raise ValueError(f"[replay] needs nq {rf.NQ} with robot qpos 0:21 and opponent 21:42 (entity order, "
                             f"plan 5.13); got nq {nq}, free joints at {free_r[:1]} / {free_o[:1]}")
        head_joint = robot.find_joints(".*head_yaw.*")[0][0]
        head_yaw_q = int(robot.indexing.joint_q_adr[head_joint])
        view_fn = _robot_view_fn(env)
        replay_dir = os.environ.get(ENV_REPLAY_DIR, "").strip()

        def pool_name_of() -> Optional[NameOf]:  # the league's names, looked up at flush time (host)
            try:
                return env.action_manager.get_term("opponent").pool.name_of
            except Exception:  # noqa: BLE001
                return None

        ReplayRecorderCore.__init__(self, env, st, env_ids, view_fn=view_fn, head_yaw_q=head_yaw_q,
                                    out_dir=None, auto_flush=bool(replay_dir), source=replay_source(),
                                    default_name_of=pool_name_of)
        env._sumo_replay = self
        if replay_dir:
            self.prepare_dir(Path(replay_dir).expanduser())

    def prepare_dir(self, out_dir: Path, write_model: bool = True) -> Path:
        """mkdir `out_dir`, write model.mjb.gz (env.sim.mj_model) and meta.json, then record into it. A failure
        writing the model is a warning (bouts are still written; the viewer needs the model to show them)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mj_model = self._env.sim.mj_model
        try:
            meta = rf.model_meta(mj_model)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[replay] model meta from defaults ({e!r})", stacklevel=2)
            meta = rf.default_meta()
        meta["env_ids"] = list(self.env_ids)
        meta["source"] = self.source
        rf.write_meta(out_dir, meta)
        if write_model:
            try:
                rf.save_model(mj_model, out_dir)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"[replay] {rf.MODEL_FILE} not written: {e!r}", stacklevel=2)
        self.out_dir = out_dir
        return out_dir

    def record_pre_reset(self, env_ids: Tensor) -> None:
        ReplayRecorderCore.record_pre_reset(self, env_ids)

    def record_post_reset(self, env_ids: Tensor) -> None:
        ReplayRecorderCore.record_post_reset(self, env_ids)

    def record_post_step(self) -> None:
        ReplayRecorderCore.record_post_step(self)

    def close(self) -> None:
        ReplayRecorderCore.close(self)


def _robot_view_fn(env) -> Optional[Callable[[], object]]:
    """WP3's learner view object, `percept_v2(env).views["robot"]` (the v1 Percept layout, perception.py:144),
    resolved once here, outside inference mode. Its buffers are mutated in place every step, so the recorder reads
    them without calling `view()`: in record_pre_reset `view()` would advance the percept before the reset and the
    forward, which only the first read after the forward may do (plan 5.5 `_advance`). Missing perception module
    or views: est recorded as invalid, with a warning."""
    try:
        from duck_sumo.v2.perception import percept_v2
        view = percept_v2(env).views["robot"]
        view.est_w, view.track_valid  # noqa: B018 - fail here, not in the first step
    except Exception as e:  # noqa: BLE001 - the replay is diagnostic; the env must still build
        warnings.warn(f"[replay] learner percept view unavailable ({e!r}): est recorded as invalid", stacklevel=2)
        return None
    return lambda: view
