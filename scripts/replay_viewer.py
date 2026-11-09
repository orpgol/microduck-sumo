"""Duck Sumo v2 replay viewer: a CPU-only viser page that replays the recorded bouts of a run (or an eval).

    cd ~/Developer/microduck_sumo_v2 && CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/replay_viewer.py \\
        logs/rsl_rl/sumo_v2/<run> --port 8085 [--speed 1.0] [--no-follow] [--scenario opp_first] [--outcome dodges]

The path is a run dir, an eval output dir (both hold `replay/`) or the replay dir itself. The page is served on
127.0.0.1 (the laptop's `microduck-view` tunnel forwards 8085 to 127.0.0.1:8085); `--host 0.0.0.0` exposes it.
viser lets `_VISER_PORT_OVERRIDE` win over `--port` (viser _viser.py:1135-1142), and when that port is busy it
silently binds the next free one (infra/_infra.py:877-879). The viewer refuses that instead: it checks the port
before it starts the server and compares `server.get_port()` afterwards, then exits with code 3 and a message.
An old viewer still holding 8085 must be stopped by whoever started it (plan risk 15); this script never stops
other processes.

What it shows (spec section 7, plan 5.13):
- The bouts in index.json, newest first, filtered by outcome (any OV_NAMES entry, or "dodges" = win, led out,
  upright, near miss before the exit), exit how, exit fallen/upright, learner pilot mode, scenario, opponent
  group and style; first and incomplete bouts hidden by default. "Follow newest" polls index.json every 2 s and
  picks up the bouts the trainer flushes; auto-advance plays the next newer bout when one ends (or loops the
  newest while waiting for more).
- Playback at 0.25x-2x by the wall clock (frame = elapsed x speed / 0.02 s), rendered at up to 30 Hz:
  play/pause, restart, +-1 frame while paused, a seek slider, previous / next / newest bout, a bout dropdown.
- A labels panel (iteration, opponent name / group / style, scenario, pilot mode, outcome with exit how and
  fallen, length, falls and get-ups, VelStand takeovers, near misses) and a live line per frame (contact, fallen,
  "VelStand has the opponent", in view, track valid, held). For a v1 fighter (label opp_v1) the panel says that its
  "fallen" is the crouch gate (tipped past 40 deg), which the opponent-fallen flag, its falls / get-ups and
  both-down already follow (user 2026-11-02, F2). The outcome filter lists every OV_NAMES entry, draw_pin
  included.
- Overlays: the ring edge and disk are in the model (paint geoms, group 2, duck_sumo/env.py:152-161; the v1 static
  start marks are hidden because v2 starts vary); this viewer adds the real start lines through each duck's first
  frame, perpendicular to the pair axis; the learner's camera FOV (two rays at trunk yaw + head_yaw +- HFOV/2,
  CAM_MAX_RANGE_M long, and an arc) that turns with the head; the perceived opponent position (`est`, when the
  camera track is valid) next to a marker under the true opponent, joined by a line; name tags above the ducks.
  The opponent is tinted red-orange and the learner blue through `mat_rgba` before the scene is built, because
  mjviser prefers the material colour over geom_rgba (mjviser conversions.py:43-53).

It runs its own loop instead of mjviser.Viewer (whose GUI has physics sliders): each frame sets d.qpos, runs
mj_kinematics and `ViserMujocoScene.update_from_mjdata` (mjviser scene.py:871-899) with camera tracking off
(scene.py:153, 887-889), plus the overlays. Callbacks run on viser's threads; one RLock guards the viewer state,
and programmatic GUI updates (which viser delivers synchronously with client=None, _gui_handles.py:284-297) are
ignored by the handlers.

Imports: numpy, duck_sumo.v2.replay_format (numpy-only; its constants are stdlib) at module level; mujoco, viser
and mjviser inside `ReplayViewer`, so the pure functions at the top (geometry, filters, label text, playlist
stepping) are unit-tested without them (tests/v2/test_replay.py). No torch, no warp, no GPU.

While no browser is connected the scene is pushed at IDLE_RENDER_HZ (2 Hz) instead of 30 Hz; the playback clock,
the follow logic and the timing marks run at full rate either way, and a connecting browser gets the current
frame at once.

Test hooks: `--exit-after S` stops the loop S seconds after the scene is ready and `--status-json PATH` writes the
viewer's state (current bout, frame, label text, overlay geometry, playback timing marks) once a second and at
exit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from duck_sumo.v2 import replay_format as rf  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    CTRL_DT,
    FALLEN_TILT_DEG,
    FLAG_TAKEOVER,
    GROUP_NAMES,
    HOLD_FOREVER,
    HOW_NAMES,
    OV_NAMES,
    PILOT_NAMES,
    REPLAY_PORT,
    SCENARIO_LABELS,
    STYLE_NAMES,
)

# --- Look ---------------------------------------------------------------------------------------------------------
OVERLAY_Z = 0.004                       # just above the ring paint (top of the v1 paint stack: 6 x 0.5 mm)
LEARNER_RGB = (40, 110, 235)
OPPONENT_RGB = (235, 75, 35)
FOV_RGB = (250, 200, 30)
EST_RGB = (225, 40, 225)
LEARNER_TINT, OPPONENT_TINT = (0.20, 0.45, 0.95), (0.95, 0.30, 0.12)
LEARNER_TINT_MIX, OPPONENT_TINT_MIX = 0.35, 0.65
FOV_ARC_SEGMENTS = 8
TAG_HEIGHT_M = 0.24
CAMERA_POSITION, CAMERA_LOOK_AT = (0.0, -1.15, 0.95), (0.0, 0.0, 0.05)
STATIC_MARKS = ("sumo_mark_west", "sumo_mark_east")   # the v1 fixed start marks (duck_sumo/env.py:159-161)

# --- Playback -----------------------------------------------------------------------------------------------------
SPEED_RANGE, SPEED_STEP = (0.25, 2.0), 0.25
RENDER_HZ = 30.0
IDLE_RENDER_HZ = 2.0                    # scene pushes per second while no browser is connected (prod box CPU:
                                        # 9 % of a core at 30 Hz measured on the server, idle or not)
POLL_S = 2.0
END_HOLD_S = 0.75                       # the last frame stays this long before auto-advance
BACKLOG_JUMP = 8                        # following, more unseen bouts than this: jump to the newest
SLIDER_PUSH_S = 0.1                     # seek-slider updates to the browser at most every 0.1 s
BOUT_BUTTONS = ("Prev (older)", "Next (newer)", "Newest")
TIMING_MARKS = tuple(range(0, 1001, 100))

# --- Filters ------------------------------------------------------------------------------------------------------
ANY = "any"
FILTER_OPTIONS: Dict[str, tuple] = {
    "outcome": (ANY, "dodges") + tuple(OV_NAMES[1:]),
    "how": (ANY,) + tuple(HOW_NAMES[1:]),
    "fallen": (ANY, "upright", "fallen"),
    "pilot": (ANY,) + tuple(PILOT_NAMES),
    "scenario": (ANY,) + tuple(SCENARIO_LABELS),   # + opp_edge (training-only stalling-fix start)
    "group": (ANY,) + tuple(GROUP_NAMES),
    "style": (ANY,) + tuple(STYLE_NAMES),
}
FILTER_LABELS = {"outcome": "Outcome", "how": "Exit how", "fallen": "Exit fallen", "pilot": "Learner pilot",
                 "scenario": "Scenario", "group": "Opp. group", "style": "Opp. style"}
_FILTER_NAME_KEY = {"outcome": "outcome_name", "how": "how_name", "pilot": "pilot_name",
                    "scenario": "scenario_name", "group": "group_name", "style": "style_name"}
FRAME_FLAG_TEXT = {"contact": "contact", "fallen_self": "learner fallen", "fallen_opp": "opponent fallen",
                   "takeover": "VelStand has the opponent", "in_view": "opponent in view",
                   "track_valid": "camera track valid", "held_self": "learner held", "held_opp": "opponent held"}


def default_filters() -> dict:
    f = {k: ANY for k in FILTER_OPTIONS}
    f["hide_first"] = True
    return f


# --- Pure geometry (unit-tested) ----------------------------------------------------------------------------------


def quat_yaw(q: Sequence[float]) -> float:
    """The yaw of a wxyz quaternion (the formula of duck_sumo/v2/geom.py:yaw_of, in numpy)."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def duck_pose(qpos: np.ndarray, meta: dict, duck: str):
    """(xy (2,), yaw, z) of a duck's trunk from one qpos frame."""
    q0 = int(meta["ducks"][duck]["free_q"])
    return np.asarray(qpos[q0:q0 + 2], dtype=np.float64), quat_yaw(qpos[q0 + 3:q0 + 7]), float(qpos[q0 + 2])


def fov_segments(qpos: np.ndarray, meta: dict, arc_segments: int = 0, z: float = OVERLAY_Z) -> np.ndarray:
    """(2 + arc_segments, 2, 3) line segments of the learner's camera field of view in one frame.

    Rows 0 and 1 run from the learner's trunk xy (the camera model's position, perception.py:77-83) at height z to
    CAM_MAX_RANGE_M along trunk yaw + head_yaw + HFOV/2 (left edge) and - HFOV/2 (right edge); the head_yaw joint
    turns the cone. The remaining rows are an arc between the two ray ends."""
    xy, yaw, _ = duck_pose(qpos, meta, "robot")
    heading = yaw + float(qpos[int(meta["ducks"]["robot"]["head_yaw_q"])])
    half = math.radians(float(meta["cam_hfov_deg"])) / 2.0
    r = float(meta["cam_max_range_m"])
    apex = np.array([xy[0], xy[1], z])

    def at(angle: float) -> np.ndarray:
        return np.array([xy[0] + r * math.cos(angle), xy[1] + r * math.sin(angle), z])

    segs = [[apex, at(heading + half)], [apex, at(heading - half)]]
    angles = np.linspace(heading + half, heading - half, arc_segments + 1) if arc_segments > 0 else []
    for a, b in zip(angles[:-1], angles[1:]):
        segs.append([at(float(a)), at(float(b))])
    return np.asarray(segs, dtype=np.float64)


def start_lines(qpos0: np.ndarray, meta: Optional[dict] = None, width: Optional[float] = None,
                z: float = OVERLAY_Z) -> np.ndarray:
    """(2, 2, 3): a start line through each duck's first-frame trunk xy (row 0 learner, row 1 opponent), `width`
    long (meta start_line_width_m, 0.10 m), perpendicular to the axis between the two ducks (the x axis if they
    coincide)."""
    meta = rf.default_meta() if meta is None else meta
    w = float(meta.get("start_line_width_m", rf.START_LINE_WIDTH_M) if width is None else width)
    p_r, _, _ = duck_pose(qpos0, meta, "robot")
    p_o, _, _ = duck_pose(qpos0, meta, "opponent")
    axis = p_o - p_r
    norm = float(np.hypot(axis[0], axis[1]))
    axis = np.array([1.0, 0.0]) if norm < 1e-6 else axis / norm
    perp = np.array([-axis[1], axis[0]]) * (w / 2.0)
    return np.asarray([[[*(p - perp), z], [*(p + perp), z]] for p in (p_r, p_o)], dtype=np.float64)


def frame_index(elapsed_s: float, speed: float, num_frames: int, dt: float = CTRL_DT) -> int:
    """The frame to show after `elapsed_s` wall seconds of playback at `speed` (1x = one frame per dt)."""
    if num_frames <= 0:
        return 0
    return int(min(max(math.floor(elapsed_s * speed / dt + 1e-9), 0), num_frames - 1))


def clamp_speed(speed: float) -> float:
    return float(min(max(float(speed), SPEED_RANGE[0]), SPEED_RANGE[1]))


def effective_port(port: int, environ=None) -> int:
    """The port viser will try: `_VISER_PORT_OVERRIDE` when it is an integer, else `port`."""
    environ = os.environ if environ is None else environ
    override = str(environ.get("_VISER_PORT_OVERRIDE", "")).strip()
    return int(override) if override.isdigit() else int(port)


def port_free(host: str, port: int) -> bool:
    """Can a server bind (host, port) now? SO_REUSEADDR as asyncio's create_server sets it, so a port held only by
    TIME_WAIT connections of an earlier viewer counts as free, and a listening one does not."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, int(port)))
        except OSError:
            return False
    return True


class PortBusy(RuntimeError):
    """The requested port is taken; viser would have moved to another one."""


# --- Pure playlist logic (unit-tested) ----------------------------------------------------------------------------


def entry_matches(entry: dict, filters: dict) -> bool:
    """Does one index row pass the filters (default_filters() keys)? Names missing from a row are derived from
    its codes (rf.names_of)."""
    if filters.get("hide_first", True) and (int(entry.get("first_bout", 0)) or not entry.get("complete", True)):
        return False
    names = rf.names_of(entry)
    for key, want in filters.items():
        if key == "hide_first" or want == ANY:
            continue
        if key == "outcome" and want == "dodges":
            if not rf.is_dodge(entry):
                return False
        elif key == "fallen":
            if bool(int(entry.get("exit_fallen", 0))) != (want == "fallen"):
                return False
        elif key in _FILTER_NAME_KEY:
            name_key = _FILTER_NAME_KEY[key]
            if entry.get(name_key, names.get(name_key)) != want:
                return False
    return True


def filter_entries(entries: Sequence[dict], filters: dict) -> List[dict]:
    """The rows that pass, in index order (newest first)."""
    return [e for e in entries if entry_matches(e, filters)]


def advance_index(idx: int, n: int, follow: bool, backlog_jump: int = BACKLOG_JUMP) -> Optional[int]:
    """Where auto-advance goes when playlist bout `idx` (newest first) ends: the next newer bout (idx - 1); when
    following with more than `backlog_jump` newer bouts waiting, the newest (0). None at the newest bout (the
    viewer then loops it while following, or pauses)."""
    if n <= 0 or idx <= 0:
        return None
    if follow and idx > backlog_jump:
        return 0
    return min(idx, n) - 1


def bout_option(i: int, entry: dict) -> str:
    """The bout dropdown's text for playlist row i (unique: it carries the file's seq)."""
    return (f"{i + 1}. it{int(entry.get('iteration', 0))} e{int(entry.get('env', 0))} "
            f"{entry.get('outcome_name', '?')} / {entry.get('scenario_name', '?')} vs {entry.get('opponent', '?')}"
            f" #{int(entry.get('seq', 0))}")


# --- Pure label text (unit-tested) --------------------------------------------------------------------------------


def _seconds(steps: int, dt: float = CTRL_DT) -> str:
    return f"{steps * dt:.2f} s"


def bout_markdown(labels: dict, position: Optional[tuple] = None, flags: Optional[np.ndarray] = None,
                  dt: float = CTRL_DT) -> str:
    """The labels panel of one bout (markdown): iteration, opponent, group / style, scenario, pilot mode, outcome
    with exit how and fallen, length, falls and get-ups, VelStand takeovers (with their time from the flags),
    near misses. `position` = (index, count) in the playlist."""
    L = dict(rf.names_of(labels))
    L.update(labels)
    head = "**Bout**"
    if position is not None:
        head += f" {position[0] + 1} of {position[1]}"
    if L.get("file"):
        head += f" · `{L['file']}`"
    tags = [str(L.get("source", "train"))]
    if int(L.get("first_bout", 0)):
        tags.append("first bout")
    if not L.get("complete", True):
        tags.append("incomplete")
    if int(L.get("tainted", 0)):
        tags.append("tainted")
    rel_opp = int(L.get("release_opp", 0))
    opp_go = "never (statue)" if rel_opp >= HOLD_FOREVER else _seconds(rel_opp, dt)
    bench = f" · bench entry **{L['bench_name']}**" if L.get("bench_name") else ""
    steps = int(L.get("bout_step", 0))
    takeover = f"**VelStand takeovers** {int(L.get('takeovers', 0))}"
    if flags is not None and len(flags):
        takeover += f" ({int((np.asarray(flags) & FLAG_TAKEOVER).astype(bool).sum()) * dt:.1f} s with VelStand)"
    nm = f"**Near misses** {int(L.get('near_misses', 0))}"
    if int(L.get("nm_before_exit", 0)):
        nm += " (one before the exit)"
    lines = [
        head,
        f"**Iteration** {int(L.get('iteration', 0))} · env {int(L.get('env', 0))} · {', '.join(tags)}",
        f"**Opponent** {L.get('opponent', '?')} · group **{L['group_name']}** · style **{L['style_name']}**"
        f" · aggression {int(L.get('aggr_milli', 0)) / 1000:.2f}{bench}",
        f"**Scenario** **{L['scenario_name']}** · learner released at {_seconds(int(L.get('release_self', 0)), dt)}"
        f", opponent at {opp_go}",
        f"**Learner pilot** **{L['pilot_name']}**",
        f"**Outcome** **{rf.describe_outcome(L)}**",
        f"**Length** {_seconds(steps, dt)} ({steps} steps)",
        f"**Falls / get-ups** learner {int(L.get('falls_self', 0))} / {int(L.get('getups_self', 0))}"
        f" · opponent {int(L.get('falls_opp', 0))} / {int(L.get('getups_opp', 0))}"
        + (f" (v1 crouch gate: fallen = tipped past {FALLEN_TILT_DEG:g} deg)" if int(L.get("opp_v1", 0)) else ""),
        takeover,
        nm,
    ]
    return "  \n".join(lines)


def frame_line(frame: int, num_frames: int, flags: int, dt: float = CTRL_DT) -> str:
    """The live line under the labels: time, then every flag set on this frame in words."""
    parts = [f"t = {frame * dt:.2f} / {max(num_frames - 1, 0) * dt:.2f} s"]
    parts += [FRAME_FLAG_TEXT[name] for name in rf.flag_names(int(flags))]
    return " · ".join(parts)


# --- The viewer (mujoco, viser, mjviser) --------------------------------------------------------------------------


def prepare_model(model, meta: dict) -> dict:
    """Tint both ducks (materials, or geom_rgba for geoms without one) and hide the v1 static start marks, in
    place, BEFORE the scene is built. Returns {duck: number of materials tinted}."""
    import mujoco

    body_name = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
    tints = {"robot": (LEARNER_TINT, LEARNER_TINT_MIX), "opponent": (OPPONENT_TINT, OPPONENT_TINT_MIX)}
    done = {}
    for duck, (tint, mix) in tints.items():
        prefix = meta["ducks"][duck].get("prefix", f"{duck}/")
        geoms = [g for g in range(model.ngeom) if body_name[model.geom_bodyid[g]].startswith(prefix)]
        mats = sorted({int(model.geom_matid[g]) for g in geoms if model.geom_matid[g] >= 0})
        for m in mats:
            model.mat_rgba[m, :3] = (1 - mix) * model.mat_rgba[m, :3] + mix * np.asarray(tint)
        for g in geoms:
            if model.geom_matid[g] < 0:
                model.geom_rgba[g, :3] = (1 - mix) * model.geom_rgba[g, :3] + mix * np.asarray(tint)
        done[duck] = len(mats)
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") in STATIC_MARKS:
            model.geom_rgba[g, 3] = 0.0
    return done


class ReplayViewer:
    """The page: scene, GUI, overlays and the playback loop (module docstring)."""

    def __init__(self, replay_dir: Path, port: int = REPLAY_PORT, host: str = "127.0.0.1", speed: float = 1.0,
                 follow: bool = True, filters: Optional[dict] = None, status_path: Optional[Path] = None):
        import mujoco
        import viser
        from mjviser import ViserMujocoScene

        self._mujoco = mujoco
        self.dir = Path(replay_dir)
        self.meta = rf.read_meta(self.dir)
        self.model = rf.load_model(self.dir)
        recorded = self.meta.get("mujoco_version")
        if recorded and recorded != mujoco.__version__:
            print(f"[replay] WARNING: model saved with MuJoCo {recorded}, loaded with {mujoco.__version__}",
                  flush=True)
        prepare_model(self.model, self.meta)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)

        want = effective_port(port)
        if want != int(port):
            print(f"[replay] _VISER_PORT_OVERRIDE={want} wins over --port {port} (viser _viser.py:1135-1142)",
                  flush=True)
        if not port_free(host, want):
            raise PortBusy(f"port {want} on {host} is busy (an old viewer?); stop it or pass another --port")
        self.server = viser.ViserServer(host=host, port=port, label="Duck Sumo v2 replay", verbose=False)
        self.port = int(self.server.get_port())
        if self.port != want:
            self.server.stop()
            raise PortBusy(f"port {want} was taken while starting (viser moved to {self.port}); not serving")
        self.server.initial_camera.position = CAMERA_POSITION
        self.server.initial_camera.look_at = CAMERA_LOOK_AT
        self.scene = ViserMujocoScene(self.server, self.model, 1)
        self.scene.camera_tracking_enabled = False

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.status_path = status_path
        self.speed = clamp_speed(speed)
        self.follow = bool(follow)
        self.auto_advance = True
        self.playing = True
        self.filters = default_filters()
        self.filters.update(filters or {})
        self.entries: List[dict] = []
        self.playlist: List[dict] = []
        self.idx = 0
        self.entry: Optional[dict] = None
        self.bout: Optional[rf.Bout] = None
        self.frame_f = 0.0
        self.shown = -1
        self.dirty = True
        self._end_since: Optional[float] = None
        self._index_sig = None
        self._last_poll = -1e9
        self._slider_pushed = 0.0
        self._last_push = -1e9
        self._cache: "OrderedDict[str, rf.Bout]" = OrderedDict()
        self.renders = 0
        self.errors: List[str] = []
        self.timing: Dict[str, float] = {}
        self._timing_file: Optional[str] = None
        self._overlay_state: dict = {}

        self._build_gui()
        self._build_overlays()

        @self.server.on_client_connect
        def _(client) -> None:  # a new browser gets the current frame at once, not at the idle rate
            with self._lock:
                self.dirty = True

    # --- GUI -------------------------------------------------------------------------------------------------

    def _build_gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Playback"):
            self.g_play = gui.add_button("Pause")
            row = gui.add_button_group("Frame", ("Restart", "-1 frame", "+1 frame"))
            self.g_speed = gui.add_slider("Speed (x)", min=SPEED_RANGE[0], max=SPEED_RANGE[1], step=SPEED_STEP,
                                          initial_value=self.speed)
            self.g_seek = gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
            bouts = gui.add_button_group("Bout", BOUT_BUTTONS)
            self.g_auto = gui.add_checkbox("Auto-advance", initial_value=self.auto_advance)
            self.g_follow = gui.add_checkbox("Follow newest", initial_value=self.follow)
            self.g_bout = gui.add_dropdown("Bout list", ("(waiting for bouts)",))
        with gui.add_folder("Filters"):
            self.g_filters = {}
            for key, options in FILTER_OPTIONS.items():
                value = self.filters.get(key, ANY)
                self.g_filters[key] = gui.add_dropdown(FILTER_LABELS[key], options,
                                                       initial_value=value if value in options else ANY)
            self.g_hide_first = gui.add_checkbox("Hide first / incomplete", initial_value=self.filters["hide_first"])
            self.g_count = gui.add_markdown("")
        with gui.add_folder("Overlays"):
            self.g_show = {name: gui.add_checkbox(text, initial_value=True) for name, text in (
                ("fov", "Camera FOV"), ("est", "Perceived opponent"), ("start", "Start lines"), ("tags", "Name tags"))}
            cam = gui.add_button("Reset camera")
        self.g_labels = gui.add_markdown("Waiting for bouts ...")
        self.g_now = gui.add_markdown("")

        def user(fn):
            """A handler that ignores programmatic updates (viser calls them with client None) and holds the lock."""
            def handler(event) -> None:
                if getattr(event, "client", None) is None:
                    return
                with self._lock:
                    try:
                        fn(event)
                    except Exception:  # noqa: BLE001 - a GUI action never kills the viewer
                        self._error(traceback.format_exc(limit=3))
            return handler

        self.g_play.on_click(user(lambda e: self._set_playing(not self.playing)))
        row.on_click(user(lambda e: self._frame_button(e.target.value)))
        self.g_speed.on_update(user(lambda e: setattr(self, "speed", clamp_speed(self.g_speed.value))))
        self.g_seek.on_update(user(lambda e: self._seek(int(self.g_seek.value))))
        bouts.on_click(user(lambda e: self._bout_button(e.target.value)))
        self.g_auto.on_update(user(lambda e: setattr(self, "auto_advance", bool(self.g_auto.value))))
        self.g_follow.on_update(user(lambda e: setattr(self, "follow", bool(self.g_follow.value))))
        self.g_bout.on_update(user(lambda e: self._pick(self.g_bout.value)))
        for key, handle in self.g_filters.items():
            handle.on_update(user(lambda e, k=key: self._set_filter(k, e.target.value)))
        self.g_hide_first.on_update(user(lambda e: self._set_filter("hide_first", bool(self.g_hide_first.value))))
        for handle in self.g_show.values():
            handle.on_update(user(lambda e: setattr(self, "dirty", True)))
        cam.on_click(user(lambda e: self._reset_camera()))

    def _build_overlays(self) -> None:
        sc = self.server.scene
        zero_seg = np.zeros((1, 2, 3))
        self.h_start = sc.add_line_segments("/overlay/start_lines", np.zeros((2, 2, 3)),
                                            np.array([[LEARNER_RGB] * 2, [OPPONENT_RGB] * 2]), thickness=0.008)
        self.h_fov = sc.add_line_segments("/overlay/fov", np.zeros((2 + FOV_ARC_SEGMENTS, 2, 3)), FOV_RGB,
                                          thickness=0.004)
        self.h_est = sc.add_icosphere("/overlay/est", radius=0.035, color=EST_RGB, scale=(1.0, 1.0, 0.25),
                                      opacity=0.85, cast_shadow=False, receive_shadow=False, visible=False)
        self.h_est_link = sc.add_line_segments("/overlay/est_link", zero_seg, EST_RGB, thickness=0.003,
                                               visible=False)
        self.h_true = sc.add_icosphere("/overlay/true_opponent", radius=0.022, color=OPPONENT_RGB,
                                       scale=(1.0, 1.0, 0.25), cast_shadow=False, receive_shadow=False)
        self.h_tag_learner = sc.add_label("/overlay/tag_learner", "learner", anchor="bottom-center")
        self.h_tag_opp = sc.add_label("/overlay/tag_opponent", "opponent", anchor="bottom-center")
        self.h_tag_est = sc.add_label("/overlay/tag_est", "camera", anchor="bottom-center", visible=False)

    def _reset_camera(self) -> None:
        for client in self.server.get_clients().values():
            client.camera.position = CAMERA_POSITION
            client.camera.look_at = CAMERA_LOOK_AT

    # --- state changes (called with the lock held) ------------------------------------------------------------

    def _error(self, text: str) -> None:
        self.errors.append(text)
        print(f"[replay] error: {text}", flush=True)

    def _set_playing(self, playing: bool) -> None:
        self.playing = bool(playing)
        if self.playing and self.bout is not None and self.frame_f >= self.bout.num_frames - 1:
            self.frame_f = 0.0
        self._end_since = None
        self.g_play.label = "Pause" if self.playing else "Play"

    def _frame_button(self, which: str) -> None:
        if which == "Restart":
            self.frame_f = 0.0
            self._set_playing(True)
        elif not self.playing and self.bout is not None:
            step = -1 if which == "-1 frame" else 1
            self.frame_f = float(min(max(int(self.frame_f) + step, 0), self.bout.num_frames - 1))
        self.dirty = True

    def _seek(self, frame: int) -> None:
        if self.bout is not None:
            self.frame_f = float(min(max(frame, 0), self.bout.num_frames - 1))
            self._end_since = None
            self.dirty = True

    def _bout_button(self, which: str) -> None:
        if not self.playlist:
            return
        if which == BOUT_BUTTONS[0]:      # older: further down the newest-first list
            self._load(min(self.idx + 1, len(self.playlist) - 1))
        elif which == BOUT_BUTTONS[1]:    # newer
            self._load(max(self.idx - 1, 0))
        else:
            self._load(0)

    def _pick(self, option: str) -> None:
        for i, e in enumerate(self.playlist):
            if bout_option(i, e) == option:
                self._load(i)
                return

    def _set_filter(self, key: str, value) -> None:
        self.filters[key] = value
        self._refilter(keep_current=True)

    # --- index and playlist ---------------------------------------------------------------------------------

    def poll_index(self, force: bool = False) -> bool:
        """Re-read index.json when its mtime or size changed. True if the entries changed."""
        path = self.dir / rf.INDEX_FILE
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig == self._index_sig and not force:
            return False
        self._index_sig = sig
        self.entries = rf.read_index(self.dir)
        self._refilter(keep_current=True)
        return True

    def _refilter(self, keep_current: bool) -> None:
        current = self.entry["file"] if (keep_current and self.entry is not None) else None
        self.playlist = filter_entries(self.entries, self.filters)
        files = [e["file"] for e in self.playlist]
        options = [bout_option(i, e) for i, e in enumerate(self.playlist)] or ["(no bouts match)"]
        self.g_bout.options = options
        self.g_count.content = f"{len(self.playlist)} of {len(self.entries)} bouts match"
        if current in files:
            self.idx = files.index(current)
            self.g_bout.value = options[self.idx]
        elif self.playlist:
            self._load(0)
        else:
            self.entry, self.bout, self.idx = None, None, 0
            self.g_labels.content = ("No bouts match the filters." if self.entries else
                                     f"Waiting for bouts in `{self.dir}` ...")
            self.g_now.content = ""
            self.dirty = True

    def _read(self, entry: dict) -> rf.Bout:
        name = entry["file"]
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        bout = rf.read_bout(self.dir / name)
        self._cache[name] = bout
        while len(self._cache) > 8:
            self._cache.popitem(last=False)
        return bout

    def _load(self, idx: int) -> None:
        """Show playlist bout idx from its first frame; an unreadable file (deleted by the caps meanwhile) is
        dropped from the playlist and the next one tried."""
        while self.playlist:
            idx = min(max(idx, 0), len(self.playlist) - 1)
            entry = self.playlist[idx]
            try:
                bout = self._read(entry)
            except (OSError, KeyError, ValueError) as e:
                self._error(f"cannot read {entry.get('file')}: {e!r}; skipped")
                self.playlist.pop(idx)
                continue
            self.idx, self.entry, self.bout = idx, entry, bout
            self.frame_f, self.shown, self.dirty, self._end_since = 0.0, -1, True, None
            labels = dict(entry)
            labels.update(bout.labels)
            labels["file"] = entry["file"]
            self.g_labels.content = bout_markdown(labels, (idx, len(self.playlist)), bout.flags)
            self.g_seek.max = max(bout.num_frames - 1, 1)
            self.g_seek.value = 0
            options = self.g_bout.options
            if idx < len(options):
                self.g_bout.value = options[idx]
            self.h_start.points = start_lines(bout.qpos[0], self.meta)
            self._overlay_state["start_lines"] = self.h_start.points.tolist()
            return
        self.entry, self.bout = None, None

    # --- playback --------------------------------------------------------------------------------------------

    def tick(self, dt_wall: float, now: float) -> None:
        """Advance the playback clock and render (lock held)."""
        if self.bout is None:
            if self.playlist:
                self._load(self.idx)
            return
        n = self.bout.num_frames
        if self.playing and self.shown >= 0:   # a fresh bout first shows frame 0 (no jump by its load time)
            self.frame_f += dt_wall * self.speed / CTRL_DT
        if self.frame_f >= n - 1:
            self.frame_f = float(n - 1)
            if self.playing:
                if self._end_since is None:
                    self._end_since = now
                elif now - self._end_since >= END_HOLD_S:
                    self._end_of_bout()
        frame = int(self.frame_f)
        if frame != self.shown or self.dirty:
            self._mark_timing(frame, now)
            watched = bool(self.server.get_clients())
            if watched or self.dirty or now - self._last_push >= 1.0 / IDLE_RENDER_HZ:
                self.render(frame)
                self._last_push = now
        if now - self._slider_pushed >= SLIDER_PUSH_S:
            self.g_seek.value = int(self.frame_f)
            self._slider_pushed = now

    def _end_of_bout(self) -> None:
        self._end_since = None
        if not self.auto_advance:
            self._set_playing(False)
            return
        nxt = advance_index(self.idx, len(self.playlist), self.follow)
        if nxt is not None:
            self._load(nxt)
        elif self.follow:
            self.frame_f, self.dirty = 0.0, True   # loop the newest while waiting for the trainer
        else:
            self._set_playing(False)

    def _mark_timing(self, frame: int, now: float) -> None:
        """Wall time at which playback first reached each TIMING_MARKS frame of the first bout played (the G5
        "500 frames at 1x in 10 s" check)."""
        if self.entry is None:
            return
        if self._timing_file is None:
            self._timing_file = self.entry["file"]
            self.timing = {"file": self._timing_file, "speed": self.speed}
        if self.entry["file"] != self._timing_file:
            return
        for mark in TIMING_MARKS:
            key = f"t{mark}"
            if frame >= mark and key not in self.timing:
                self.timing[key] = now

    def render(self, frame: int) -> None:
        """Pose the model at `frame` and update the overlays (lock held)."""
        mj, bout, meta = self._mujoco, self.bout, self.meta
        q = bout.qpos[frame]
        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        self.scene.update_from_mjdata(self.data)
        show = {k: bool(h.value) for k, h in self.g_show.items()}
        xy_r, _, z_r = duck_pose(q, meta, "robot")
        xy_o, _, z_o = duck_pose(q, meta, "opponent")
        est = bout.est[frame]
        valid = bool(est[2] > 0.5)
        flags = int(bout.flags[frame])
        fov = fov_segments(q, meta, FOV_ARC_SEGMENTS)
        with self.server.atomic():
            self.h_fov.points = fov
            self.h_fov.visible = show["fov"]
            self.h_start.visible = show["start"]
            self.h_true.position = (xy_o[0], xy_o[1], OVERLAY_Z)
            self.h_true.visible = show["est"]
            est_on = show["est"] and valid
            self.h_est.visible = est_on
            self.h_est_link.visible = est_on
            self.h_tag_est.visible = est_on and show["tags"]
            if valid:
                self.h_est.position = (float(est[0]), float(est[1]), OVERLAY_Z)
                self.h_est_link.points = np.array([[[est[0], est[1], OVERLAY_Z], [xy_o[0], xy_o[1], OVERLAY_Z]]])
                self.h_tag_est.position = (float(est[0]), float(est[1]), OVERLAY_Z + 0.03)
            self.h_tag_learner.position = (xy_r[0], xy_r[1], z_r + TAG_HEIGHT_M)
            self.h_tag_opp.position = (xy_o[0], xy_o[1], z_o + TAG_HEIGHT_M)
            self.h_tag_opp.text = "opponent · VelStand" if flags & FLAG_TAKEOVER else "opponent"
            self.h_tag_learner.visible = show["tags"]
            self.h_tag_opp.visible = show["tags"]
        self.server.flush()
        self.g_now.content = frame_line(frame, bout.num_frames, flags)
        self.shown, self.dirty = frame, False
        self.renders += 1
        self._overlay_state.update(frame=frame, fov=fov.tolist(), est_visible=bool(est_on),
                                   est_pos=[float(est[0]), float(est[1])] if valid else None,
                                   true_opponent=[float(xy_o[0]), float(xy_o[1])],
                                   tag_opponent=self.h_tag_opp.text)

    # --- loop and status -------------------------------------------------------------------------------------

    def status(self) -> dict:
        with self._lock:
            cur = None
            if self.entry is not None and self.bout is not None:
                cur = {"file": self.entry["file"], "index": self.idx, "frames": self.bout.num_frames,
                       "frame": self.shown, "labels_md": self.g_labels.content, "frame_line": self.g_now.content}
            return {"port": self.port, "entries": len(self.entries), "playlist": len(self.playlist),
                    "filters": dict(self.filters), "speed": self.speed, "follow": self.follow,
                    "playing": self.playing, "current": cur, "overlay": dict(self._overlay_state),
                    "timing": dict(self.timing), "renders": self.renders, "errors": list(self.errors)}

    def write_status(self) -> None:
        if self.status_path is None:
            return
        tmp = self.status_path.with_name(self.status_path.name + ".tmp")
        tmp.write_text(json.dumps(self.status(), indent=1))
        os.replace(tmp, self.status_path)

    def stop(self) -> None:
        self._stop.set()

    def run(self, exit_after: Optional[float] = None) -> None:
        start = last = time.monotonic()
        last_status = 0.0
        print(f"[replay] serving {self.dir} at http://localhost:{self.port} (speed {self.speed}x, follow "
              f"{'on' if self.follow else 'off'})", flush=True)
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if exit_after is not None and now - start >= exit_after:
                    break
                with self._lock:
                    try:
                        if now - self._last_poll >= POLL_S:
                            self._last_poll = now
                            self.poll_index()
                        self.tick(now - last, now)
                    except Exception:  # noqa: BLE001 - keep serving; the bad bout leaves the playlist
                        self._error(traceback.format_exc(limit=4))
                        if self.entry is not None and self.entry in self.playlist:
                            self.playlist.remove(self.entry)
                        self.bout, self.entry, self.idx = None, None, 0
                last = now
                if self.status_path is not None and now - last_status >= 1.0:
                    self.write_status()
                    last_status = now
                time.sleep(max(0.0, 1.0 / RENDER_HZ - (time.monotonic() - now)))
        finally:
            self.write_status()
            self.server.stop()


def wait_for_model(replay_dir: Path, timeout: Optional[float]) -> bool:
    """Wait (polling every 2 s) until the replay dir holds model.mjb.gz; the trainer writes it when learn starts."""
    start = time.monotonic()
    said = False
    while not (replay_dir / rf.MODEL_FILE).is_file():
        if timeout is not None and time.monotonic() - start >= timeout:
            return False
        if not said:
            print(f"[replay] waiting for {replay_dir / rf.MODEL_FILE} ...", flush=True)
            said = True
        time.sleep(POLL_S)
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Duck Sumo v2 replay viewer (CPU, viser).")
    ap.add_argument("path", help="run dir, eval output dir, or the replay dir itself")
    ap.add_argument("--port", type=int, default=REPLAY_PORT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, 0.25-2")
    ap.add_argument("--no-follow", action="store_true", help="do not jump to newly flushed bouts")
    for key, options in FILTER_OPTIONS.items():
        ap.add_argument(f"--{key}", default=ANY, choices=options, help=f"start with this {FILTER_LABELS[key]} filter")
    ap.add_argument("--show-first", action="store_true", help="also list first and incomplete bouts")
    ap.add_argument("--exit-after", type=float, default=None, help="stop after this many seconds (tests)")
    ap.add_argument("--status-json", type=Path, default=None, help="write the viewer state here (tests)")
    args = ap.parse_args(argv)

    replay_dir = rf.find_replay_dir(args.path)
    if not wait_for_model(replay_dir, args.exit_after):
        print(f"[replay] no {rf.MODEL_FILE} in {replay_dir}", flush=True)
        return 2
    filters = {key: getattr(args, key) for key in FILTER_OPTIONS}
    filters["hide_first"] = not args.show_first
    want = effective_port(args.port)
    if not port_free(args.host, want):
        print(f"[replay] port {want} on {args.host} is busy (an old viewer?); stop it or pass another --port",
              flush=True)
        return 3
    try:
        viewer = ReplayViewer(replay_dir, port=args.port, host=args.host, speed=args.speed,
                              follow=not args.no_follow, filters=filters, status_path=args.status_json)
    except PortBusy as e:
        print(f"[replay] {e}", flush=True)
        return 3
    try:
        viewer.run(exit_after=args.exit_after)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
