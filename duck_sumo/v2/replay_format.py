"""Duck Sumo v2's replay files: one compressed numpy file per bout, an index, a meta file and the model.

The trainer's recorder (duck_sumo/v2/replay.py) and the deterministic eval (scripts/eval_v2.py) write this format.
The CPU replay viewer (scripts/replay_viewer.py) reads it (plan section 5.13, spec section 7). Pure throughout
(no mjlab marker): stdlib, numpy and duck_sumo.v2.constants, Python 3.9 safe. `mujoco` is imported lazily, only
by the model helpers (`save_model`, `load_model`, `model_meta`), so the viewer's filters and tests run without it.

A replay directory (`<run>/replay` in training, `<out>/replay` in eval) holds:
  model.mjb.gz   the compiled CPU model, gzipped, written once (`save_model`). It comes from `env.sim.mj_model`
                 with cfg.mujoco applied (mjlab sim.py:191-195). `scene.write` / `export_spec` cannot be used: the
                 export is not self-contained (spec.assets is empty, so the reload fails on assets/neck.stl). The
                 raw mjb of the sumo scene is 154 MB; gzip level 4 makes it 63 MB in 2.5 s on the server (level
                 6: 63.1 MB in 4.2 s). The binary is tied to the MuJoCo version (3.10.0), so meta.json records the
                 version and the viewer runs in the `duck-sumo` env.
  meta.json      layout and drawing constants (`write_meta`, `model_meta`).
  index.json     one summary row per bout, NEWEST FIRST (`update_index`). The viewer filters on these rows and
                 never opens a bout file to filter.
  b{iteration:06d}_e{env:04d}_{seq:06d}.npz   one bout each (`write_bout`).

Bout arrays (`Bout`):
  qpos   float32 [T, 42]: robot 0:21 (free joint 0:7: xyz, quat wxyz), opponent 21:42 (free joint 21:28). The
         layout is mjlab's entity order: robot first (checked on the compiled model by `model_meta`). Positions are
         ENV-LOCAL: the recorder subtracts env.scene.env_origins, which are zeros in the sumo (terrain None, mjlab
         scene.py:103-108, 157). The ring sits at the origin of the saved model.
  est    float32 [T, 3]: the learner camera's perceived opponent x, y (env-local) and valid (1.0 / 0.0)
  flags  uint8 [T]: FLAG_* bits of constants.py (contact, fallen self/opp, takeover, in view, track valid,
         held self/opp)
  labels dict: every REPLAY_LABELS entry as an int, plus names (`make_labels`): opponent, group_name,
         style_name, scenario_name, pilot_name, outcome_name, how_name, bench_name; source "train" | "eval" |
         "play"; complete (the recorder saw the bout from its start); env. opp_v1 = 1: the opponent was a v1
         fighter, so its fallen flag, falls / get-ups and both-down follow the crouch gate (tipped past 40 deg);
         bouts recorded before that label existed read 0 (`labels.get`).

Every write is atomic (temporary file + os.replace), so a reader polling the directory (the viewer) never sees a
half-written file. Each replay directory has ONE writer: `update_index` deletes bout files that the index does not
list (orphans of a crash between a bout write and its index update).

CONTRACT DEVIATION: none in names or signatures. Additions beyond the plan's list: `make_labels`, `names_of`,
`opponent_name`, `describe_outcome`, `is_dodge`, `flag_names` (label helpers shared by the recorder, the viewer and
the eval summary), `index_entry`, `max_seq`, `read_meta`, `default_meta`, `model_meta` (builds the meta dict from a
compiled model, so the runner and the eval write the same meta), `find_replay_dir`, `iter_bouts`, and the
FORMAT_VERSION / *_FILE names.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from duck_sumo.v2.constants import (
    BENCH_ENTRIES,
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    CTRL_DT,
    FLAG_CONTACT,
    FLAG_FALLEN_OPP,
    FLAG_FALLEN_SELF,
    FLAG_HELD_OPP,
    FLAG_HELD_SELF,
    FLAG_IN_VIEW,
    FLAG_TAKEOVER,
    FLAG_TRACK_VALID,
    GROUP_NAMES,
    HOW_DELAYED,
    HOW_LED,
    HOW_NAMES,
    HOW_PUSH,
    HOW_SELF,
    NUM_SCRIPTED,
    OV_BROKEN,
    OV_DRAW_BOTH_DOWN,
    OV_DRAW_PIN,
    OV_DRAW_STALL,
    OV_DRAW_TIME,
    OV_LOSS,
    OV_NAMES,
    OV_NONE,
    OV_VOID,
    OV_WIN,
    PILOT_NAMES,
    REPLAY_KEEP_BOUTS,
    REPLAY_LABELS,
    REPLAY_MAX_MB,
    RING_RADIUS_M,
    SCENARIO_LABELS,
    STYLE_NAMES,
    STYLE_STATUE,
    VELSTAND_NAME,
)

PathLike = Union[str, Path]

FORMAT_VERSION = 1
BOUT_FILE_FMT = "b{iteration:06d}_e{env:04d}_{seq:06d}.npz"
BOUT_FILE_RE = re.compile(r"^b(\d{6,})_e(\d{4,})_(\d{6,})\.npz$")
INDEX_FILE, META_FILE, MODEL_FILE = "index.json", "meta.json", "model.mjb.gz"
MODEL_GZIP_LEVEL = 4                    # see the module docstring for the measured trade-off
_MODEL_VFS_NAME = "sumo_v2_replay.mjb"  # the name the gunzipped binary gets in MuJoCo's in-memory VFS

NQ_DUCK = 21                            # free joint (7) + the 14 hinge joints of one microduck
NQ = 2 * NQ_DUCK                        # robot 0:21, opponent 21:42
FREE_Q = 7
HEAD_YAW_JOINT = 7                      # head_yaw's index among the 14 joints (the duck's joint order; model_meta
                                        # reads the real address from the compiled model)
EST_DIM = 3
START_LINE_WIDTH_M = 0.10               # = the v1 start marks' length (duck_sumo/env.py:129, 2 x 0.05 m)
SOURCES = ("train", "eval", "play")
FLAG_BITS = (("contact", FLAG_CONTACT), ("fallen_self", FLAG_FALLEN_SELF), ("fallen_opp", FLAG_FALLEN_OPP),
             ("takeover", FLAG_TAKEOVER), ("in_view", FLAG_IN_VIEW), ("track_valid", FLAG_TRACK_VALID),
             ("held_self", FLAG_HELD_SELF), ("held_opp", FLAG_HELD_OPP))

# Phrases for the labels panel and the eval summary (spec section 7 wording).
_OUTCOME_PHRASE = {OV_NONE: "unfinished", OV_WIN: "win", OV_LOSS: "loss", OV_DRAW_BOTH_DOWN: "draw (both down)",
                   OV_DRAW_STALL: "draw (stall)", OV_DRAW_TIME: "draw (time-up)", OV_VOID: "void",
                   OV_BROKEN: "broken (physics)", OV_DRAW_PIN: "draw (learner pinned)"}
_HOW_PHRASE = {HOW_PUSH: "pushed out", HOW_DELAYED: "pushed out (delayed)", HOW_LED: "led out",
               HOW_SELF: "walked out"}


# --- Bouts ------------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Bout:
    """One recorded bout. Arrays are cast to their file dtypes on construction; shapes are checked."""

    qpos: np.ndarray                    # float32 [T, 42]
    est: np.ndarray                     # float32 [T, 3]: perceived opponent x, y, valid
    flags: np.ndarray                   # uint8 [T]
    labels: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.qpos = np.ascontiguousarray(self.qpos, dtype=np.float32)
        self.est = np.ascontiguousarray(self.est, dtype=np.float32)
        self.flags = np.ascontiguousarray(self.flags, dtype=np.uint8)
        t = self.qpos.shape[0] if self.qpos.ndim == 2 else -1
        if t < 0 or self.est.shape != (t, EST_DIM) or self.flags.shape != (t,):
            raise ValueError(f"bout arrays disagree: qpos {self.qpos.shape}, est {self.est.shape}, "
                             f"flags {self.flags.shape} (want [T, nq], [T, {EST_DIM}], [T])")
        self.labels = dict(self.labels)

    @property
    def num_frames(self) -> int:
        return int(self.qpos.shape[0])


def bout_file_name(iteration: int, env: int, seq: int) -> str:
    return BOUT_FILE_FMT.format(iteration=max(int(iteration), 0), env=int(env), seq=int(seq))


def _atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to a temporary file next to `path`, then os.replace it into place (atomic on POSIX)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json(path: Path, obj) -> None:
    _atomic_write(path, json.dumps(obj, indent=1, sort_keys=False).encode("utf-8"))


def write_bout(dir: PathLike, env: int, seq: int, bout: Bout) -> Path:
    """np.savez_compressed into memory, then an atomic write of `bout_file_name(labels["iteration"], env, seq)`.
    Labels go in as one JSON string (a 0-d unicode array), so `read_bout` loads with allow_pickle=False."""
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / bout_file_name(int(bout.labels.get("iteration", 0)), env, seq)
    buf = io.BytesIO()
    np.savez_compressed(buf, qpos=bout.qpos, est=bout.est, flags=bout.flags,
                        labels=np.array(json.dumps(bout.labels, sort_keys=True)),
                        version=np.array(FORMAT_VERSION, dtype=np.int32))
    _atomic_write(path, buf.getvalue())
    return path


def read_bout(path: PathLike) -> Bout:
    with np.load(Path(path), allow_pickle=False) as z:
        labels = json.loads(str(z["labels"].item())) if "labels" in z.files else {}
        return Bout(qpos=z["qpos"], est=z["est"], flags=z["flags"], labels=labels)


# --- Labels -----------------------------------------------------------------------------------------------------


def _name(table: Sequence[str], code) -> str:
    """table[code] for an in-range code, else "?<code>" (a label is data: never index blindly, ground rule 10)."""
    try:
        i = int(code)
    except (TypeError, ValueError):
        return f"?{code}"
    return table[i] if 0 <= i < len(table) else f"?{i}"


def names_of(labels: dict) -> Dict[str, str]:
    """The names of a bout's codes: outcome, exit how, scenario, group, style, learner pilot mode, bench entry."""
    bench = int(labels.get("bench_entry", -1))
    return {
        "outcome_name": _name(OV_NAMES, labels.get("outcome_v2", OV_NONE)),
        "how_name": _name(HOW_NAMES, labels.get("exit_how", 0)),
        "scenario_name": _name(SCENARIO_LABELS, labels.get("scenario", 0)),
        "group_name": _name(GROUP_NAMES, labels.get("group", 0)),
        "style_name": _name(STYLE_NAMES, labels.get("style", 0)),
        "pilot_name": _name(PILOT_NAMES, labels.get("pilot_mode", 0)),
        "bench_name": _name([e[0] for e in BENCH_ENTRIES], bench) if bench >= 0 else "",
    }


def opponent_name(labels: dict, name_of: Optional[Callable[[int, int], str]] = None) -> str:
    """Who the opponent was: the statue, a scripted style on VelStand's body, or the league slot's name from
    `name_of(slot, gen)` (LeaguePool.name_of, plan 5.8). Falls back to "slot<s>" when the lookup fails."""
    style = int(labels.get("style", -1))
    if style == STYLE_STATUE:
        return "statue"
    if 0 <= style < NUM_SCRIPTED:
        return f"{VELSTAND_NAME}/{_name(STYLE_NAMES, style)}"
    slot, gen = int(labels.get("slot", -1)), int(labels.get("slot_gen", 0))
    if name_of is not None:
        try:
            name = name_of(slot, gen)
            if name:
                return str(name)
        except Exception:  # noqa: BLE001 - a missing name never loses a bout
            pass
    return f"slot{slot}"


def make_labels(values: Sequence[int], *, opponent: str = "", source: str = "train", complete: bool = True,
                **extra) -> dict:
    """The labels dict of one bout from its REPLAY_LABELS values (ints, in REPLAY_LABELS order), plus the names,
    the opponent name, the source and the completeness flag; `extra` keys are added as given."""
    if len(values) != len(REPLAY_LABELS):
        raise ValueError(f"{len(values)} label values for {len(REPLAY_LABELS)} REPLAY_LABELS")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    labels = {k: int(v) for k, v in zip(REPLAY_LABELS, values)}
    labels["exit_fallen"] = int(bool(labels["exit_fallen"]))
    labels.update(names_of(labels))
    labels["opponent"] = opponent or opponent_name(labels)
    labels["source"] = source
    labels["complete"] = bool(complete)
    labels.update(extra)
    return labels


def is_dodge(labels: dict) -> bool:
    """A "dodge" (plan 5.13 viewer filter): a win, led out (no contact in 2 s, the close gate held), the opponent
    upright at the exit, with a near miss before the exit."""
    return (int(labels.get("outcome_v2", -1)) == OV_WIN and int(labels.get("exit_how", -1)) == HOW_LED
            and not int(labels.get("exit_fallen", 0)) and bool(int(labels.get("nm_before_exit", 0))))


def describe_outcome(labels: dict) -> str:
    """"win, led out, upright" (plan 5.13): the outcome, then for ring-outs and voids how the exit happened and
    whether the exiting duck was fallen; "(dodge)" is appended for dodges."""
    ov = int(labels.get("outcome_v2", OV_NONE))
    text = _OUTCOME_PHRASE.get(ov, _name(OV_NAMES, ov))
    if ov in (OV_WIN, OV_LOSS, OV_VOID):
        how = int(labels.get("exit_how", 0))
        text += ", " + _HOW_PHRASE.get(how, _name(HOW_NAMES, how))
        text += ", fallen" if int(labels.get("exit_fallen", 0)) else ", upright"
    if is_dodge(labels):
        text += " (dodge)"
    return text


# --- Index ------------------------------------------------------------------------------------------------------


def _jsonable(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def index_entry(path: PathLike, env: int, seq: int, bout: Bout) -> dict:
    """The index row of one written bout: file, env, seq, frames, bytes, wall-clock time, plus every label."""
    p = Path(path)
    entry = {"file": p.name, "env": int(env), "seq": int(seq), "frames": bout.num_frames,
             "bytes": p.stat().st_size if p.exists() else 0, "written": round(time.time(), 3)}
    for k, v in bout.labels.items():
        entry.setdefault(k, _jsonable(v))
    return entry


def read_index(dir: PathLike) -> List[dict]:
    """index.json's rows, newest first; [] if the file is missing or unreadable (a reader never raises here)."""
    path = Path(dir) / INDEX_FILE
    try:
        obj = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    rows = obj.get("bouts", []) if isinstance(obj, dict) else obj
    return [r for r in rows if isinstance(r, dict) and "file" in r] if isinstance(rows, list) else []


def update_index(dir: PathLike, entries: List[dict], keep: int = REPLAY_KEEP_BOUTS,
                 max_mb: int = REPLAY_MAX_MB) -> None:
    """Prepend `entries` (sorted by seq, newest first) to index.json, then apply the caps: at most `keep` bouts
    and at most `max_mb` MiB of bout files (the newest bout is always kept). Everything older than the first
    bout past either cap is dropped. index.json is written first (atomically), then the dropped files and any
    unlisted bout file (orphans) are deleted, so the index never lists a file this call deleted."""
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    new = sorted(entries, key=lambda e: int(e.get("seq", 0)), reverse=True)
    new_names = {e["file"] for e in new}
    merged = new + [e for e in read_index(d) if e.get("file") not in new_names]
    budget = float(max_mb) * 2 ** 20
    kept: List[dict] = []
    total = 0
    for e in merged:
        size = int(e.get("bytes", 0) or 0)
        if len(kept) >= keep or (kept and total + size > budget):
            break
        kept.append(e)
        total += size
    _write_json(d / INDEX_FILE, {"version": FORMAT_VERSION, "updated": round(time.time(), 3),
                                 "total_bytes": total, "bouts": kept})
    kept_names = {e["file"] for e in kept}
    for p in d.iterdir():
        if BOUT_FILE_RE.match(p.name) and p.name not in kept_names:
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def max_seq(dir: PathLike) -> int:
    """The largest seq among the index rows and the bout file names in `dir` (-1 if none): a writer that restarts
    (a resume) continues after it, so a re-run iteration never overwrites an older bout file."""
    d = Path(dir)
    best = max((int(e.get("seq", -1)) for e in read_index(d)), default=-1)
    if d.is_dir():
        for p in d.iterdir():
            m = BOUT_FILE_RE.match(p.name)
            if m:
                best = max(best, int(m.group(3)))
    return best


# --- Meta -------------------------------------------------------------------------------------------------------


def default_meta() -> dict:
    """meta.json for the standard sumo layout without a model at hand: robot 0:21, opponent 21:42, head_yaw at
    free joint + 7 + HEAD_YAW_JOINT. `model_meta` overwrites the layout from a compiled model."""
    ducks = {}
    for i, duck in enumerate(("robot", "opponent")):
        q0 = i * NQ_DUCK
        ducks[duck] = {"prefix": f"{duck}/", "qpos": [q0, q0 + NQ_DUCK], "free_q": q0,
                       "head_yaw_q": q0 + FREE_Q + HEAD_YAW_JOINT}
    return {
        "version": FORMAT_VERSION,
        "nq": NQ,
        "ducks": ducks,
        "joint_names": [],
        "coords": "env-local (env origin subtracted)",
        "ring_radius_m": RING_RADIUS_M,
        "start_line_width_m": START_LINE_WIDTH_M,
        "cam_hfov_deg": CAM_HFOV_DEG,
        "cam_max_range_m": CAM_MAX_RANGE_M,
        "dt": CTRL_DT,
        "labels": list(REPLAY_LABELS),
        "flags": {name: bit for name, bit in FLAG_BITS},
        "names": {"outcome": list(OV_NAMES), "how": list(HOW_NAMES), "scenario": list(SCENARIO_LABELS),
                  "group": list(GROUP_NAMES), "style": list(STYLE_NAMES), "pilot": list(PILOT_NAMES),
                  "bench": [e[0] for e in BENCH_ENTRIES]},
    }


def model_meta(mj_model) -> dict:
    """`default_meta()` with the layout read from a compiled model: each duck's free-joint and head_yaw qpos
    addresses (joints named "<entity>/...", mjlab's attach prefix), its root body, the 14 joint names and the
    MuJoCo version. Raises ValueError if the model does not have the 42-wide robot-then-opponent layout the
    recorder relies on."""
    import mujoco  # lazy: only the model helpers need it

    meta = default_meta()
    meta["nq"] = int(mj_model.nq)
    meta["mujoco_version"] = mujoco.__version__
    joints = []
    for j in range(mj_model.njnt):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        joints.append((name, int(mj_model.jnt_type[j]), int(mj_model.jnt_qposadr[j]), int(mj_model.jnt_bodyid[j])))
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    for duck, info in meta["ducks"].items():
        prefix = info["prefix"]
        free = [(q, b) for n, t, q, b in joints if t == free_type and n.startswith(prefix)]
        head = [q for n, t, q, _ in joints if n.startswith(prefix) and n.endswith("head_yaw")]
        if not free or not head:
            raise ValueError(f"model has no {prefix!r} free joint or head_yaw joint")
        q0, body = free[0]
        info.update(free_q=q0, qpos=[q0, q0 + NQ_DUCK], head_yaw_q=head[0],
                    root_body=mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body) or "")
    meta["joint_names"] = [n.split("/", 1)[1] for n, t, _, _ in joints
                           if n.startswith("robot/") and t != free_type]
    if (meta["nq"], meta["ducks"]["robot"]["free_q"], meta["ducks"]["opponent"]["free_q"]) != (NQ, 0, NQ_DUCK):
        raise ValueError(f"replay layout needs nq {NQ} with robot at qpos 0 and opponent at {NQ_DUCK}, got nq "
                         f"{meta['nq']}, {meta['ducks']['robot']['free_q']}, {meta['ducks']['opponent']['free_q']}")
    return meta


def write_meta(dir: PathLike, meta: dict) -> None:
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / META_FILE, meta)


def read_meta(dir: PathLike) -> dict:
    """`default_meta()` updated with meta.json (missing or unreadable file: the defaults)."""
    meta = default_meta()
    try:
        meta.update(json.loads((Path(dir) / META_FILE).read_text()))
    except (OSError, ValueError):
        pass
    return meta


# --- Model ------------------------------------------------------------------------------------------------------


def save_model(mj_model, dir: PathLike) -> Path:
    """mujoco.mj_saveModel into a buffer of mj_sizeModel bytes, gzip-streamed to model.mjb.gz (atomic). The model
    is the one the env simulates (env.sim.mj_model, cfg.mujoco applied, mjlab sim.py:191-195)."""
    import mujoco  # lazy

    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    buf = np.empty(int(mujoco.mj_sizeModel(mj_model)), dtype=np.uint8)
    mujoco.mj_saveModel(mj_model, None, buf)
    path = d / MODEL_FILE
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=MODEL_GZIP_LEVEL,
                                                   mtime=0) as gz:
            gz.write(memoryview(buf))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_model(dir: PathLike):
    """gunzip model.mjb.gz and load it through MjModel.from_binary_path with an in-memory assets dict (the binary
    never touches the disk uncompressed)."""
    import mujoco  # lazy

    raw = gzip.decompress((Path(dir) / MODEL_FILE).read_bytes())
    return mujoco.MjModel.from_binary_path(_MODEL_VFS_NAME, {_MODEL_VFS_NAME: raw})


def find_replay_dir(path: PathLike) -> Path:
    """The replay directory for a path the user gives: the replay dir itself (holds index.json, meta.json or
    model.mjb.gz), or a run / eval output dir with a `replay` subdirectory."""
    p = Path(path).expanduser()
    if any((p / name).exists() for name in (INDEX_FILE, META_FILE, MODEL_FILE)):
        return p
    sub = p / "replay"
    if sub.is_dir():
        return sub
    return p


def flag_names(flags: int) -> List[str]:
    return [name for name, bit in FLAG_BITS if int(flags) & bit]


def iter_bouts(dir: PathLike, entries: Optional[Iterable[dict]] = None) -> Iterable[Bout]:
    """Every readable bout listed in the index (or in `entries`), newest first; files deleted meanwhile are
    skipped (the trainer's caps may remove the oldest while a reader iterates)."""
    d = Path(dir)
    for e in (read_index(d) if entries is None else entries):
        try:
            yield read_bout(d / e["file"])
        except (OSError, KeyError, ValueError):
            continue
