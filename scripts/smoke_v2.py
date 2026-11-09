"""Duck Sumo v2 smoke tests (plans/sumo_v2_impl_plan.md 9.2, 9.3). Run from the repo root on the server:

    cd ~/Developer/microduck_sumo_v2 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate duck-sumo
    CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/smoke_v2.py s0      # CPU only (forces CUDA_VISIBLE_DEVICES="")
    nice -n 19 python -I scripts/smoke_v2.py s1     # G2  env sanity: 256 envs x 1300 steps x 3 runs, no PPO
    nice -n 19 python -I scripts/smoke_v2.py s2b    # G2b hall-of-fame pick: eval_v2 --init over the R4/aware1 eras
    nice -n 19 python -I scripts/smoke_v2.py s3     # G3  64 envs x 31 its training, then a 4-it resume
    nice -n 19 python -I scripts/smoke_v2.py s3b    # G3b BC trust-region gate: 256 envs x 65 its forced BC + probes
    nice -n 19 python -I scripts/smoke_v2.py perf   # G4  2048 envs: s/it with and without the recorder, memory
    nice -n 19 python -I scripts/smoke_v2.py s4     # G5  replay viewer round trip on 8085 + a 64-env eval

Every GPU stage needs the user's approval, runs one GPU job at a time and checks the GPU budget first (v1
smoke.gpu_budget plus the contact scratch; --force-gpu skips the refusal). The get-up gate G1 is smoke_getup.py g1.

Every check prints one `[PASS]` or `[FAIL]` line; `[INFO]` lines are measurements. The exit code is 0 only when every
check passed. Report, gpu_budget, _ContactPeak, _stream, _tags and _new_run come from the v1 scripts/smoke.py and the
g0 helpers from scripts/smoke_getup.py (imported by path, never edited).

s0 (plan 9.2), CPU only, about 5 min (the first run compiles the mujoco_warp CPU kernels, ~2 min):
  1 imports of every duck_sumo.v2 module; duck_sumo.brain stays out of sys.modules
  2 registration: both v2 ids with SumoRunnerV2, a second register() is a no-op, the v1 ids keep their runners
  3 v1 golden: md5s, and `dump_v1_golden.py --import-v2` (registers and builds v2 first) equal to the golden cfgs
  4 the v2 train and play cfgs: action, command, termination, reward, curriculum, event, observation and recorder
    wiring (plan 5.15), the RL cfg (gamma once, getup_cfg, actor class), the env switches, and the G1 calibration
    (the learner's command pause while down: constants, state field, wiring in both learner command terms, the pure
    rule; the G1 re-check support in getup_gate; the restored speed limits; the stats key)
  5 scene: compiles with MuJoCo for groundcontact and allcollisions (nq 42, nv <= 60, robot first, foot geoms)
  6 VelStand: contract, onnxruntime parity, SumoV2Actor at it 0, a synthetic BC pass (smoke_getup g0 helpers)
  4 the user's 2026-11-02 decisions (F1/F1b/F2): the start line and the statue under VelStand at a zero command
    (hold and opponent wiring, the same ONNX as slot 0), the v1 crouch gate (constants, slot_v1, the referee's
    gates), the pin rule (constants, sumo_pin, OV_DRAW_PIN in every outcome table), on pure tensors
  7 league, 8 G1 harness, 10 real env: a 4-env v2 env on CPU (short bouts) with SumoRunnerV2 built the rsl_rl way:
    VelStand parity of the learner at it 0, the start-line hold (buffer identity, held() rows, held rows' raw action
    = VelStand's at a zero command on the observation the policy saw, target = HOME + it), the opponent's held and
    statue rows on slot 0 at a zero command, slot_v1 on the v1 slots only, the head servo
    bound to the learner's pause flag and paused rows' commands at 0, every reward
    term (n,) and finite (GatedTerm around the class term `pose` included), curricula resolving their keys, the
    head joints, the percept columns, the SelfPlay keys, the recorder writing readable bouts, the league slots'
    act parity (VelStand, HOF, bench, history, a 71-wide snapshot), archive counts and the seeded bank quotas;
    then the G1 harness env stepped 10 times
  9 pytest of tests/v2 (pytest's temp dir inside the tree)
The warp kernel cache goes to <tree>/.warp_cache unless WARP_CACHE_PATH is set, so s0 writes only inside the
tree (the prod rule); logs/smoke_v2/ holds its replay check.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import math
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

HERE_ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(HERE_ROOT)]:
    sys.path.insert(0, str(HERE_ROOT))   # only this tree: the v2 code always comes from the script's own checkout
ROOT = HERE_ROOT                         # outputs go here too; $SUMO_ROOT, when set, must name this tree (main)

from duck_sumo.v2 import constants as C  # noqa: E402  stdlib only


def _load_script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1 = _load_script("duck_sumo_v1_smoke", "smoke.py")   # stdlib + duck_sumo.constants at import (frozen file)
Report = V1.Report

# --- What the checks expect -----------------------------------------------------------------------------------------
EXPECTED_ACTIONS = ["joint_pos", "opponent"]
V1_TASKS = ("Mjlab-Sumo-MicroDuck", "Mjlab-Sumo-MicroDuck-Play", "Mjlab-Sumo-Aware-MicroDuck",
            "Mjlab-Sumo-Aware-MicroDuck-Play")   # brain's ids are checked through the subprocess dump (rule 3)
PARITY_TOL = 1e-5
LEARNER_PARITY_TOL = 1e-4
WARP_CACHE_DIRNAME = ".warp_cache"
SMOKE_DIRNAME = "smoke_v2"
S0_ENVS, S0_EPISODE_S, S0_STEPS = 4, 2.0, 230      # short bouts (100 steps) so bouts end, the recorder writes
S1_ENVS, S1_STEPS, S1_DRAIN = 256, 1300, 24
# s1 check definitions (plan 9.3 as corrected by the s1 diagnosis, F4-F9; see _s1_analyse)
S1_EARLY_STEPS = 50                 # F6: "within 1 s after release"
S1_PRE_CONTACT_STEPS = 25           # F6/F7: duck contact in the 25 steps before a raw fall start = a contact fall
S1_START_ROW_STEPS = S1_EARLY_STEPS + C.FALLEN_HOLD_STEPS + 1   # 66: a fall raw-starting by release + 50 has latched
S1_RETAKE_STEPS = 50                # F7: a takeover starting within 1 s of a hand-back is a re-takeover
S1_TAKEOVER_LONG_STEPS = C.GETUP_STUCK_STEPS    # 250: a takeover still open after 5 s at the bout end = no rise
S1_PIN_GAP_M, S1_PIN_STEPS = 0.20, 50           # F7 INFO: pile-up / pin = >= 1 s of contact within 0.20 m while down
S1_STATUE_EVAL_STEP = 150           # F9: the statue's posture at its first contact or at 3 s, whichever first
S1_SIDE_ACQ_STEPS, S1_SIDE_ACQ8_STEPS = 250, 400   # F8: side-on acquisition within 5 s (gating) / 8 s (INFO) of
                                                   # the learner's release (diagnosis verdict 14)
S1_SETTLED_STEPS = 50               # F9 INFO: >= 1 s since a pause, a dodge, the release or a not-up step
S1_VEL_HIST = (-0.6, 0.6, 480)      # F9: velocity-EMA histograms (lo, hi, bins): 2.5 mm/s bins, on the device
# S1_WALK_FP_TARGET is plan 9.3's target for SIDESTEP_VY_MPS / BACKING_VX_MPS, reported (INFO), never gated: one run's
# straight-walk tail is a few envs' drift (diagnosis verdict 17: per-seed FP 0-10 % at the same threshold)
# S1_RETAKE_MAX 0.20 (was 0.10): after the F2 crouch gate the re-takeovers are real contact re-falls (part-2 CPU
# probe: 6/67 pooled, det 5/37, every one with duck contact in the window; 0 of 98 v1 latch starts z-only). Flapping
# itself is gated by "takeovers == latch rising edges" and S1_ZONLY_MAX (the backstop alone starting v1 latches).
S1_TRACK_VALID_MIN, S1_SIDE_ACQ_MIN, S1_WALK_FP_TARGET, S1_RETAKE_MAX = 0.60, 0.80, 0.02, 0.20
S1_ZONLY_MAX = 0.05
# The release-jerk gate applies below S1_JERK_GATE_SIGMA: at sigma 0.5 the noisy learner falls without contact at
# 4-10 % per 50 steps all bout long (part-2 probe), so the release window measures that background, not a transient.
S1_JERK_MAX, S1_JERK_GATE_SIGMA, S1_STYLE_MIN_EXPECTED, S1_W_ROUND = 0.02, 0.5, 5.0, 250.0
# The probe's row fields (one dict per row after the drain; module level so the laptop tests build rows from them).
# bout rows: SumoStateV2 fields at the row's write, then the probe's own per-bout values
S1_BOUT_STATE_FIELDS = (
    "outcome_v2", "exit_how", "exit_fallen", "scenario", "group", "style", "pilot_mode", "still", "bench_entry",
    "first_bout", "broken", "bout_step", "first_contact_step", "falls_self", "falls_opp", "getups_self", "getups_opp",
    "getup_steps_self", "getup_steps_opp", "takeovers", "start_unseen", "tainted", "release_self", "release_opp",
    "contact_ever", "steps_since_contact", "steps_since_close", "close_armed", "up_held_opp", "slot")
S1_BOUT_EXTRA_FIELDS = (
    "nan", "vmax", "wmax", "zmin", "zmax", "gap_fc", "appr_fc", "sep1", "tv1", "tilt25_ok", "first_fall", "first_hit",
    "env", "bout_no", "open", "first_fall_raw", "first_fall_pre", "statue_eval")
# start rows: written once both ducks' early windows have closed (the later release + S1_START_ROW_STEPS; the
# statue's never-released opponent does not count) or at the bout's end; *_opp_* = the opponent's first fall / tilt
S1_START_FIELDS = (
    "env", "bout_no", "scenario", "group", "style", "slot", "still", "bench_entry", "pilot_mode", "release_self",
    "release_opp", "tilt25_ok", "first_fall_raw", "first_fall_pre", "first_contact_step", "bout_step", "ended",
    "tilt25_opp_ok", "first_fall_opp_raw", "first_fall_opp_pre")
S1_FALL_FIELDS = (
    "env", "bout_no", "onset", "latch", "close", "rose", "rise_step", "pre", "contact_steps", "pin_steps", "still",
    "group", "slot", "style", "scenario", "outcome", "open")
# getup_gate.GateMetrics.last_observable_fall_step: a fall is scored when a rise within RISE_WINDOW_S (5 s) plus
# the UP_HOLD_STEPS (0.5 s) hold still fits before the end; G1's own censoring rule (getup_gate.py:540-545)
G1_SCORED_TAIL_STEPS = C.GETUP_STUCK_STEPS + C.UP_HOLD_STEPS - 1   # 274
S1_NEED_GB, S3_NEED_GB, S3B_NEED_GB, PERF_NEED_GB, S4_NEED_GB = 3.0, 2.5, 4.0, 9.5, 1.5
S3_ENVS, S3_SAVE, S3_ITERS, S3_RESUME_ITERS, S3_EPISODE_S = 64, 10, 31, 4, 5.0
S3_ENV = {C.ENV_BENCH_MIN_ENVS: "64", C.ENV_BENCH_PER_ENTRY: "4", C.ENV_BENCH_EVERY: "10", C.ENV_BENCH_MIN_N: "1",
          C.ENV_BC_MIN_FALLEN: "16"}
S3B_ENVS, S3B_SAVE, S3B_ITERS, S3B_RESUME_ITERS = 256, 5, 66, 3
S3B_ENV = {C.ENV_PRONE_PROB: "0.5", C.ENV_PUSH_MPS: "1.0", C.ENV_BC_FORCE: "1"}
PERF_ENVS, PERF_ON_ITERS, PERF_OFF_ITERS = C.V2_NUM_ENVS, 10, 5
S2B_ENTRIES = "r4:350,r4:850,r4:1400,r4:1850,r4:250,aware1:700,aware1:1500,aware1:1999"
S4_PORT, S4_VIEWER_S = C.REPLAY_PORT, 30
CONTACT_BYTES, EFC_ROW_FLOATS = 256, 56            # gpu_budget's contact scratch estimate per contact slot / efc row
TIMEOUT_S = 6 * 3600


def check_root(tag: str) -> None:
    """$SUMO_ROOT, when set, must name this script's own tree (plan ground rules 8-9): the code imported, the checks
    and the outputs then all come from one checkout. A v1 tree or another v2 checkout there would mix trees (the
    v1 tree's duck_sumo has no v2 package; another checkout's v2 code would run under this tree's checks)."""
    value = os.environ.get("SUMO_ROOT", "").strip()
    if value and Path(value).expanduser().resolve() != HERE_ROOT:
        sys.exit(f"[{tag}] SUMO_ROOT={value} is not this script's tree {HERE_ROOT}: unset it, or run the scripts of "
                 "the tree it names")


def _warp_cache() -> None:
    """Keep warp's kernel cache inside the tree unless WARP_CACHE_PATH says otherwise (before warp is imported)."""
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / WARP_CACHE_DIRNAME))


def _smoke_dir(stage: str) -> Path:
    d = ROOT / "logs" / SMOKE_DIRNAME / f"{stage}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _getup():
    return _load_script("duck_sumo_v2_smoke_getup", "smoke_getup.py")


def _eq(a, b, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


class _Obj(list):
    """A JSON object as its ordered (key, value) pairs: term order is execution order, so it must compare."""


def _ordered(text: str):
    return json.loads(text, object_pairs_hook=_Obj)


def _diff(a, b, obj=_Obj, path="", out=None, limit=12) -> list:
    """The first paths where two order-kept JSON trees differ (test_v1_golden's comparison)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, obj) and isinstance(b, obj):
        ka, kb = [k for k, _ in a], [k for k, _ in b]
        if ka != kb:
            out.append(f"{path}: keys {ka[:6]}... != {kb[:6]}...")
            return out
        for (k, va), (_, vb) in zip(a, b):
            _diff(va, vb, obj, f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and not isinstance(a, obj) and not isinstance(b, obj):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return out
        for i, (va, vb) in enumerate(zip(a, b)):
            _diff(va, vb, obj, f"{path}[{i}]", out, limit)
    elif a != b or type(a) is not type(b):
        out.append(f"{path}: {str(a)[:100]} != {str(b)[:100]}")
    return out


def gpu_budget(rep: Report, need_gb: float, num_envs: int, force: bool) -> bool:
    """v1 gpu_budget with the contact scratch added (plan 5.16): nconmax contacts and njmax constraint rows per world
    (a dense row of nv + 16 floats), an estimate."""
    scratch = num_envs * (200 * CONTACT_BYTES + 1500 * EFC_ROW_FLOATS * 4) / 2**30
    rep.info("contact scratch estimate", f"{scratch:.2f} GB at {num_envs} envs (nconmax 200, njmax 1500)")
    return V1.gpu_budget(rep, need_gb + scratch, force)


def _child_env(extra: Optional[Dict[str, str]] = None, cpu: bool = False) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_V2_")}
    env.update({"PYTHONUNBUFFERED": "1", "SUMO_ROOT": str(ROOT)})
    env.pop("MICRODUCK_WARM_START", None)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra or {})
    return env


# =====================================================================================================================
# s0: CPU
# =====================================================================================================================


def s0(args, rep: Report) -> None:
    import torch

    rep.check("CPU only", not torch.cuda.is_available(),
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
              f"WARP_CACHE_PATH={os.environ.get('WARP_CACHE_PATH')}")
    with rep.guard("1 imports"):
        _s0_imports(rep)
    with rep.guard("2 registration"):
        _s0_registration(rep)
    with rep.guard("3 v1 golden"):
        _s0_golden(rep, args)
    for play in (False, True):
        with rep.guard(f"4 v2 cfg ({'play' if play else 'train'})"):
            _s0_cfg(rep, play)
    with rep.guard("4 env switches"):
        _s0_switches(rep)
    with rep.guard("4 RL cfg"):
        _s0_rl_cfg(rep)
    with rep.guard("4 G1 calibration: command pause and speed caps"):
        _s0_cmd_pause(rep)
    with rep.guard("4 user decisions 2026-11-02: start line, statue, v1 crouch gate, pin rule"):
        _s0_decisions(rep)
    with rep.guard("5 scene"):
        _s0_scene(rep)
    g = _getup()
    with rep.guard("6 VelStand contract"):
        g._g0_contract(rep)
    with rep.guard("6 load_velstand vs onnxruntime"):
        g._g0_onnx_parity(rep, args.seed)
    with rep.guard("6 SumoV2Actor at it 0"):
        g._g0_actor(rep, args.seed)
    with rep.guard("6 get-up BC pass"):
        g._g0_bc(rep, args.seed)
    with rep.guard("8 G1 harness cfg"):
        g._g0_harness_cfg(rep, "A")
    if args.no_env:
        rep.info("7/8/10 real CPU envs", "skipped (--no-env)")
    else:
        with rep.guard("7/10 real v2 env on CPU"):
            _s0_real_env(rep, args)
        with rep.guard("8 G1 harness env steps on CPU"):
            g._g0_step_env(rep)
    if args.skip_pytest:
        rep.info("9 pytest", "skipped (--skip-pytest)")
    else:
        with rep.guard("9 pytest tests/v2"):
            _s0_pytest(rep, args)


def _s0_imports(rep: Report) -> None:
    import mjlab.tasks  # noqa: F401  first (WP0 import-order finding)

    names = sorted(m.name for m in pkgutil.iter_modules([str(HERE_ROOT / "duck_sumo" / "v2")]))
    bad = []
    for name in names:
        try:
            importlib.import_module(f"duck_sumo.v2.{name}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name}: {type(e).__name__}: {e}")
    rep.check(f"import every duck_sumo.v2 module ({len(names)})", not bad, "; ".join(bad) if bad else ", ".join(names))
    rep.check("duck_sumo.brain not imported", "duck_sumo.brain" not in sys.modules)
    from duck_sumo.v2 import referee

    rep.check("v2_bout_obs is 38 wide", referee.BOUT_OBS_DIM == 38, str(referee.BOUT_OBS_DIM))


def _s0_registration(rep: Report) -> None:
    from mjlab.tasks.registry import list_tasks, load_runner_cls

    from duck_sumo.runner import SumoRunner
    from duck_sumo.v2 import tasks
    from duck_sumo.v2.runner import SumoRunnerV2

    before = set(list_tasks())
    new = tasks.register()
    after = set(list_tasks())
    for tid in tasks.V2_TASK_IDS:
        rep.check(f"registered {tid} with SumoRunnerV2", tid in after and load_runner_cls(tid) is SumoRunnerV2,
                  str(load_runner_cls(tid)) if tid in after else "missing")
    rep.check("v2 ids came only from register()", not (before & set(tasks.V2_TASK_IDS)) and set(new) == set(
        tasks.V2_TASK_IDS), f"before {sorted(before & set(tasks.V2_TASK_IDS))}, new {new}")
    rep.check("a second register() is a no-op", tasks.register() == [])
    from duck_sumo import aware
    from duck_sumo import tasks as v1_tasks  # registers the v1 base ids at import (duck_sumo/tasks.py)

    aware.register()
    tasks_now = set(list_tasks())
    for tid in V1_TASKS:
        rep.check(f"v1 {tid} registered with SumoRunner", tid in tasks_now and load_runner_cls(tid) is SumoRunner,
                  str(load_runner_cls(tid)) if tid in tasks_now else "missing")
    rep.check("duck_sumo.brain still not imported", "duck_sumo.brain" not in sys.modules, v1_tasks.__name__)


def _s0_golden(rep: Report, args) -> None:
    import hashlib

    golden_dir = HERE_ROOT / "tests" / "v2" / "golden"
    md5 = json.loads((golden_dir / "v1_md5.json").read_text())["files"]
    changed = [rel for rel, h in md5.items() if not (HERE_ROOT / rel).is_file()
               or hashlib.md5((HERE_ROOT / rel).read_bytes()).hexdigest() != h]
    rep.check(f"v1 files unchanged ({len(md5)} md5s)", not changed, str(changed) if changed else "all equal")
    if args.skip_golden:
        rep.info("v1 cfgs after v2", "skipped (--skip-golden)")
        return
    t0 = time.time()
    out = subprocess.run([sys.executable, "-I", str(HERE_ROOT / "scripts" / "dump_v1_golden.py"), str(HERE_ROOT),
                          "--import-v2"], capture_output=True, text=True, timeout=900,
                         env={k: v for k, v in _child_env(cpu=True).items() if not k.startswith("SUMO_")})
    if not rep.check("dump_v1_golden --import-v2 exits 0", out.returncode == 0, out.stderr[-800:] if out.returncode
                     else f"{time.time() - t0:.0f} s"):
        return
    now = _ordered(out.stdout)
    golden = _ordered((golden_dir / "v1_cfgs.json").read_text())
    v2 = dict(dict(dict(now)["_meta"])["import_v2"])
    builds = _load_script("duck_sumo_v2_dump_golden", "dump_v1_golden.py").V2_BUILDS
    rep.check("the dump imported, registered and built v2 first (every switch set, the G1 harness A/B/C)",
              v2.get("registered") is True and v2.get("built") == builds,
              f"built {v2.get('built')}, {len(v2.get('modules', []))} modules")
    a, b = dict(golden)["cfgs"], dict(now)["cfgs"]
    differences = _diff(a, b)
    rep.check("v1 cfgs and registry entries equal the golden file after v2", not differences,
              "\n".join(differences) if differences else f"{len(a)} cfgs compared, order kept")


def _s0_cfg(rep: Report, play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    from duck_sumo.env import make_sumo_env_cfg
    from duck_sumo.v2 import env as V
    from duck_sumo.v2.hold import HeldJointPositionActionCfg
    from duck_sumo.v2.opponent import SumoOpponentActionV2Cfg
    from duck_sumo.v2.perception import PerceptV2Obs
    from duck_sumo.v2.pilots import CameraPilotCommandCfg, HeadServoPoseCommandCfg, OpponentPilotCommandCfg
    from duck_sumo.v2.referee import SumoRefereeV2, sumo_broken, sumo_pin, v2_bout_obs
    from duck_sumo.v2.replay import SumoReplayRecorder
    from duck_sumo.v2.rewards import (FallenTax, GatedTerm, HeadPoseBiasNoYaw, PushPotentialV2,
                                      head_pose_tracking_no_yaw, head_yaw_soft_limit, opponent_in_view)
    from duck_sumo.v2.spawn import StartScenarioEvent
    from duck_sumo.v2.stats import SumoStatsV2
    from duck_sumo.v2.velstand import OBS_TERM_NAMES

    tag = "play" if play else "train"
    cfg = load_env_cfg(C.V2_TASK_ID, play=play)
    v1 = make_sumo_env_cfg(play)

    acts = list(cfg.actions)
    rep.check(f"[{tag}] actions {EXPECTED_ACTIONS} with v2 types", acts == EXPECTED_ACTIONS
              and type(cfg.actions["joint_pos"]) is HeldJointPositionActionCfg
              and type(cfg.actions["opponent"]) is SumoOpponentActionV2Cfg, str([type(a).__name__ for a in
                                                                                  cfg.actions.values()]))
    cm = cfg.commands
    tw, hp, bp, to = (cm.get(k) for k in ("twist", "head_pose", "body_pose", "twist_opp"))
    rep.check(f"[{tag}] commands twist, head_pose, body_pose, twist_opp",
              list(cm) == ["twist", "head_pose", "body_pose", "twist_opp"] and type(tw) is CameraPilotCommandCfg
              and type(hp) is HeadServoPoseCommandCfg and type(to) is OpponentPilotCommandCfg,
              str([type(c).__name__ for c in cm.values()]))
    rep.check(f"[{tag}] pilots: learner robot->opponent, camera ranges, TWIST_LIMITS; opponent opponent->robot",
              (tw.entity_name, tw.target_name, to.entity_name, to.target_name) == ("robot", "opponent", "opponent",
                                                                                  "robot")
              and tuple(tw.speed_range) == C.CAM_SPEED_RANGE and tuple(tw.twist_limits) == C.TWIST_LIMITS
              and _eq(tw.max_yaw_rate, C.TWIST_LIMITS[2]) and tuple(tw.resampling_time_range) == tuple(
                  v1.commands["twist"].resampling_time_range) and tw.ranges is not to.ranges,
              f"speed {tw.speed_range}, gain {tw.gain_range}, yaw {tw.max_yaw_rate}, "
              f"resample {tw.resampling_time_range}")
    rep.check(f"[{tag}] head_pose: servo on, head_yaw range 0, others the tug's",
              hp.servo is True and tuple(hp.ranges[2]) == (0.0, 0.0) and [tuple(r) for i, r in enumerate(hp.ranges)
                                                                          if i != 2]
              == [tuple(r) for i, r in enumerate(v1.commands["head_pose"].ranges) if i != 2] and to.head_servo is True,
              f"ranges {hp.ranges}")
    rep.check(f"[{tag}] body_pose ranges all 0", all(tuple(r) == (0.0, 0.0) for r in bp.ranges), str(bp.ranges))

    terms = list(cfg.terminations)
    rep.check(f"[{tag}] terminations in the 5.15 order", tuple(terms) == V.TERMINATION_ORDER, str(terms))
    ref = cfg.terminations["referee"]
    rep.check(f"[{tag}] referee: SumoRefereeV2 with exactly its four params",
              ref.func is SumoRefereeV2 and ref.params == {"ring_radius": C.RING_RADIUS_M, "settle_steps":
                                                           C.SETTLE_STEPS, "contact_sensor": "duck_contact",
                                                           "log_bouts": play}, str(ref.params))
    rep.check(f"[{tag}] sumo_stats / sumo_pin / sumo_broken terms (not time-outs)",
              cfg.terminations["sumo_stats"].func is SumoStatsV2 and cfg.terminations["sumo_broken"].func is sumo_broken
              and cfg.terminations["sumo_pin"].func is sumo_pin and cfg.terminations["sumo_pin"].time_out is False)
    hold = cfg.actions["joint_pos"]
    rep.check(f"[{tag}] start-line hold cfg: VelStand from the opponent's resolution (velstand_onnx, '' = "
              "SUMO_V2_VELSTAND or the default), reading the actor group, HOME offset",
              hold.velstand_onnx == cfg.actions["opponent"].velstand_onnx == "" and hold.obs_group == "actor"
              and hold.use_default_offset is True and "actor" in cfg.observations,
              f"velstand_onnx {hold.velstand_onnx!r}, obs_group {hold.obs_group!r}")
    rep.check(f"[{tag}] only time_out is a time-out (finite horizon)",
              [k for k, t in cfg.terminations.items() if t.time_out] == ["time_out"] and cfg.is_finite_horizon is True)

    rw = cfg.rewards
    bad = []
    for k in V.GATED_POSITIVE + V.GATED_PENALTY:
        t = rw.get(k)
        want_scale = 0.0 if k in V.GATED_POSITIVE else C.FALLEN_PENALTY_SCALE
        if (t is None or t.func is not GatedTerm or t.params["inner_func"] is not v1.rewards[k].func
                or not _eq(t.params["fallen_scale"], want_scale) or t.params["camera_gate"] != (k in V.CAMERA_GATED)
                or not _eq(t.weight, v1.rewards[k].weight)):
            bad.append(k)
    ht, hb = rw.get("head_pose_tracking"), rw.get("head_pose_bias")
    if not (ht is not None and ht.func is GatedTerm and ht.params["inner_func"] is head_pose_tracking_no_yaw
            and _eq(ht.weight, C.W_HEAD_TRACK_V2) and _eq(ht.params["fallen_scale"], 0.0)):
        bad.append("head_pose_tracking")
    if not (hb is not None and hb.func is HeadPoseBiasNoYaw and _eq(hb.weight, 0.0)):
        bad.append("head_pose_bias")
    for k in V.UNGATED:
        if rw[k].func is not v1.rewards[k].func or not _eq(rw[k].weight, v1.rewards[k].weight):
            bad.append(k)
    rep.check(f"[{tag}] reward gating per the 5.2 table (keys and weights kept)", not bad,
              f"wrong: {bad}" if bad else f"{len(rw)} terms")
    want = {"win": C.W_WIN_V2, "loss": C.W_LOSS_V2, "draw": C.W_DRAW_V2, "push": C.W_PUSH,
            "fallen_tax": C.W_FALLEN_TAX, "in_view": C.W_IN_VIEW, "head_yaw_limit": C.W_HEAD_YAW_LIMIT}
    wrong = {k: rw[k].weight if k in rw else None for k, w in want.items() if k not in rw or not _eq(rw[k].weight, w)}
    rep.check(f"[{tag}] outcome / push / new reward weights", not wrong and rw["push"].func is PushPotentialV2
              and rw["push"].params == {"scale": C.PUSH_SCALE_M, "gamma": C.V2_GAMMA} and rw["fallen_tax"].func is
              FallenTax and rw["in_view"].func is opponent_in_view and rw["head_yaw_limit"].func is
              head_yaw_soft_limit, str(wrong) if wrong else "W_WIN_V2 / W_LOSS_V2 / W_DRAW_V2 / W_PUSH ...")

    cur = cfg.curriculum
    unresolved = [f"{k}->{t.params.get('reward_name') or t.params.get('event_name')}" for k, t in cur.items()
                  if ("reward_name" in t.params and t.params["reward_name"] not in rw)
                  or ("event_name" in t.params and t.params["event_name"] not in cfg.events)]
    rep.check(f"[{tag}] curriculum term names resolve", not unresolved, str(unresolved) if unresolved else
              ", ".join(f"{k}->{t.params.get('reward_name') or t.params.get('event_name')}" for k, t in cur.items()))
    ar = [s["weight"] for s in cur["action_rate_weight"].params["weight_stages"]]
    hbw = [s["weight"] for s in cur["head_pose_bias_weight"].params["weight_stages"]]
    rep.check(f"[{tag}] curricula caps: action_rate max -0.3, head bias max 1.0",
              _eq(min(ar), -0.3) and _eq(max(hbw), 1.0) and cur["action_rate_weight"].params[
                  "weight_stages"] == V.ACTION_RATE_WEIGHT_STAGES, f"action_rate {ar}, head bias {hbw}")

    ev = list(cfg.events)
    rep.check(f"[{tag}] events: reset_base = StartScenarioEvent at its v1 index, no reset_opponent_base",
              cfg.events["reset_base"].func is StartScenarioEvent and ev.index("reset_base") == list(
                  v1.events).index("reset_base") and "reset_opponent_base" not in ev
              and tuple(cfg.events["reset_base"].params["probs"]) == C.SCENARIO_PROBS, str(ev))
    ff, mi = cfg.events.get("foot_friction_opp"), cfg.events.get("randomize_mass_inertia_opp")
    rep.check(f"[{tag}] opponent DR: foot friction and trunk mass",
              ff is not None and mi is not None and ff.params["asset_cfg"].name == "opponent"
              and tuple(ff.params["asset_cfg"].geom_names) == V.OPP_FOOT_GEOMS and ff.mode == "startup"
              and mi.params["asset_cfg"].name == "opponent" and tuple(mi.params["asset_cfg"].body_names) ==
              V.OPP_MASS_BODIES and ff.func is v1.events["foot_friction"].func, f"{ff and ff.params}")
    rep.check(f"[{tag}] no prone / push events by default", V.PRONE_EVENT not in ev and V.PUSH_EVENT not in ev)

    actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
    rep.check(f"[{tag}] actor terms: v1's 8 (= velstand observation_names) + percept_v2",
              list(actor)[:8] == list(OBS_TERM_NAMES) and list(actor) == list(v1.observations["actor"].terms) +
              [V.PERCEPT_TERM] and actor[V.PERCEPT_TERM].func is PerceptV2Obs, str(list(actor)))
    rep.check(f"[{tag}] critic: no opp_slot; percept_v2 and v2_bout appended",
              "opp_slot" not in critic and list(critic)[-2:] == [V.PERCEPT_TERM, V.BOUT_TERM]
              and critic[V.BOUT_TERM].func is v2_bout_obs, str(list(critic)))
    rec = cfg.recorders.get(V.RECORDER_KEY)
    rep.check(f"[{tag}] recorder: SumoReplayRecorder on REPLAY_ENV_IDS", rec is not None and rec.func is
              SumoReplayRecorder and tuple(rec.params["env_ids"]) == C.REPLAY_ENV_IDS, str(cfg.recorders))
    rep.check(f"[{tag}] episode {C.V2_EPISODE_S} s, num_envs {C.V2_PLAY_NUM_ENVS if play else C.V2_NUM_ENVS}",
              _eq(cfg.episode_length_s, C.V2_EPISODE_S) and cfg.scene.num_envs == (C.V2_PLAY_NUM_ENVS if play else
                                                                                  C.V2_NUM_ENVS),
              f"{cfg.episode_length_s} s, {cfg.scene.num_envs} envs")
    mj = cfg.sim.mujoco
    rep.check(f"[{tag}] default collision/solver: standup model, 10/20, nconmax/njmax 200/1500, dense",
              cfg.scene.entities["robot"].spec_fn is v1.scene.entities["robot"].spec_fn
              and (mj.iterations, mj.ls_iterations) == (10, 20) and (cfg.sim.nconmax, cfg.sim.njmax) == (200, 1500)
              and mj.jacobian == "dense", f"{mj.iterations}/{mj.ls_iterations}, {cfg.sim.nconmax}/{cfg.sim.njmax}")


def _s0_switches(rep: Report) -> None:
    from duck_sumo.v2 import env as V
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG

    off = V.make_sumo_v2_env_cfg(False, environ={C.ENV_RECORDER: "off", C.ENV_HEAD_SERVO: "off"})
    rep.check("SUMO_V2_RECORDER=off: no recorders; SUMO_V2_HEAD_SERVO=off: both servos off",
              off.recorders == {} and off.commands["head_pose"].servo is False
              and off.commands["twist_opp"].head_servo is False)
    s3b = V.make_sumo_v2_env_cfg(False, environ={C.ENV_PRONE_PROB: "0.5", C.ENV_PUSH_MPS: "1.0"})
    ev = list(s3b.events)
    prone, push = s3b.events.get(V.PRONE_EVENT), s3b.events.get(V.PUSH_EVENT)
    rep.check("s3b: prone event LAST of the reset events (after both joint resets), push interval event",
              prone is not None and push is not None and ev.index(V.PRONE_EVENT) > max(
                  ev.index("reset_robot_joints"), ev.index("reset_opponent_joints"))
              and all(s3b.events[k].mode != "reset" for k in ev[ev.index(V.PRONE_EVENT) + 1:])
              and _eq(prone.params["prone_prob"], 0.5) and push.mode == "interval"
              and tuple(push.interval_range_s) == V.PUSH_INTERVAL_S and push.params["velocity_range"]["x"] == (-1.0,
                                                                                                             1.0),
              str(ev[-4:]))
    allc = V.make_sumo_v2_env_cfg(False, environ={C.ENV_COLLISION: "allcollisions", C.ENV_SOLVER: "30/50"})
    rep.check("SUMO_V2_COLLISION=allcollisions / SUMO_V2_SOLVER=30/50",
              all(allc.scene.entities[k].spec_fn is MICRODUCK_ALLCOLLISIONS_ROBOT_CFG.spec_fn for k in ("robot",
                                                                                                         "opponent"))
              and (allc.sim.mujoco.iterations, allc.sim.mujoco.ls_iterations) == (30, 50))
    try:
        V.env_options({C.ENV_COLLISION: "nope"})
        refused = False
    except ValueError:
        refused = True
    rep.check("a bad switch value is refused", refused)
    # Stalling-fix round 2 (experiment.py): the opp_edge start reaches the start event only through its switches.
    from duck_sumo.v2 import experiment as X

    plain = V.make_sumo_v2_env_cfg(False, environ={}).events["reset_base"].params
    rep.check("no SUMO_V2_X_OEDGE_* switch: the start event's params are exactly {probs: SCENARIO_PROBS}",
              plain == {"probs": tuple(C.SCENARIO_PROBS)}, str(plain))
    oe = V.make_sumo_v2_env_cfg(False, environ={X.X_OEDGE_PROB: "0.3", X.X_OEDGE_R: "0.38,0.20,0.42",
                                                X.X_OEDGE_ANNEAL_ITS: "300", X.X_OEDGE_STILL: "0.25"})
    op = oe.events["reset_base"].params
    probs = tuple(op.get("probs", ()))
    rep.check("SUMO_V2_X_OEDGE_*: 8 shares (opp_edge 0.3, the seven x 0.7) and the opp_edge schedule in the start "
              "event", len(probs) == len(C.SCENARIO_LABELS) and _eq(probs[C.SCEN_OPP_EDGE], 0.3)
              and all(_eq(a, 0.7 * b) for a, b in zip(probs, C.SCENARIO_PROBS))
              and tuple(op.get("oedge", ())) == (0.38, 0.20, 0.42, 300, 0.25), str(op))
    try:
        V.make_sumo_v2_env_cfg(False, environ={X.X_OEDGE_PROB: "0.3", X.X_OEDGE_R: "0.38,0.20,0.42"})
        refused = False
    except ValueError:
        refused = True
    rep.check("an opp_edge anneal without SUMO_V2_X_OEDGE_ANNEAL_ITS is refused", refused)


def _s0_cmd_pause(rep: Report) -> None:
    """The G1 calibration's static wiring (plans/sumo_v2_g1_calibration.md): the pause constants and state field,
    the rule in both learner command terms, the pure rule on a few rows, the G1 harness's re-check support, the
    restored speed limits and the stats key. The real-env part is in `_s0_real_env`; the tip-over test in tests/v2."""
    import inspect
    from dataclasses import fields

    import torch

    from duck_sumo.v2 import getup_gate as G
    from duck_sumo.v2.camera_pilot import update_cmd_pause
    from duck_sumo.v2.pilots import CameraPilotCommand, HeadServoPoseCommand
    from duck_sumo.v2.state import SumoStateV2
    from duck_sumo.v2.stats import stats_log_keys

    rep.check("pause constants: true tilt > 35 deg (= BC_TILT_DEG), resume after 5 raw-up steps (= the takeover's)",
              C.CMD_PAUSE_TILT_DEG == C.BC_TILT_DEG == 35.0
              and _eq(C.CMD_PAUSE_GRAVITY_Z, -math.cos(math.radians(35.0)), 1e-12)
              and C.CMD_RESUME_UP_STEPS == C.TAKEOVER_RELEASE_UP_STEPS == 5
              and C.UP_GRAVITY_Z < C.CMD_PAUSE_GRAVITY_Z < C.FALLEN_GRAVITY_Z,
              f"g_z > {C.CMD_PAUSE_GRAVITY_Z:.4f}, resume at {C.CMD_RESUME_UP_STEPS}")
    st = SumoStateV2.create(3, "cpu")
    rep.check("SumoStateV2.cmd_paused_self: bool (n,), starts False",
              "cmd_paused_self" in [f.name for f in fields(SumoStateV2)] and st.cmd_paused_self.dtype == torch.bool
              and tuple(st.cmd_paused_self.shape) == (3,) and not bool(st.cmd_paused_self.any()))
    up, rs = (inspect.getsource(f) for f in (CameraPilotCommand._update_command, CameraPilotCommand._resample_command))
    hu, hi = (inspect.getsource(f) for f in (HeadServoPoseCommand._update_command, HeadServoPoseCommand.__init__))
    rep.check("pause wired: the learner's pilot writes it (update_cmd_pause on projected gravity and up_held_self), "
              "zeroes held | paused, cancels dodges; its resample clears it; the head servo zeroes head yaw for the "
              "learner's view only",
              "update_cmd_pause(st.cmd_paused_self" in up and "projected_gravity_b" in up and "st.up_held_self" in up
              and "(held | paused)" in up and "paused=paused" in up and "cmd_paused_self[env_ids] = False" in rs
              and "masked_fill_(self._paused" in hu and "cmd_paused_self if cfg.viewer == LEARNER_ENTITY" in hi)
    paused = torch.tensor([False, True, True])
    update_cmd_pause(paused, torch.tensor([-0.5, -0.9, -1.0]), torch.tensor([0, 2, 5], dtype=torch.int32))
    rep.check("update_cmd_pause: tilt > 35 deg pauses, a pause holds below 5 up steps and ends at 5",
              paused.tolist() == [True, True, False], str(paused.tolist()))
    sig = inspect.signature(G.run_gate).parameters
    fams = G.g1_families((0.3, 0.5))
    checks = {c["name"]: c for c in G.gate_verdict([])["checks"]}
    capped = [c for k, c in checks.items() if k.startswith("walking falls <= 2% within the run's command caps")]
    rep.check("G1 re-check: run_gate(cmd_pause=True) by default; 54 families x 24 = 1296 envs (with the kickwalk "
              "pause / no-pause pair); the within-caps walking-fall rule INFO (calibration), the rise rules after "
              "walking and kicked-while-walking falls",
              "cmd_pause" in sig and sig["cmd_pause"].default is True and len(fams) * G.GATE_PER_FAMILY == 1296
              and set(G.RECHECK_WALK_FAMILIES) <= {f.name for f in fams}
              and set(G.KICKWALK_FAMILIES) <= {f.name for f in fams}
              and len(capped) == 1 and capped[0]["blocking"] is False
              and "rise: walking falls (command paused) >= 90%" in checks
              and "rise: kicked while walking at 0.30 m/s (command paused) >= 90%" in checks,
              f"{len(fams)} families, new {list(G.RECHECK_WALK_FAMILIES) + list(G.KICKWALK_FAMILIES)}")
    reach = max(G.family_reach_m(f) for f in fams)
    rep.check(f"G1 harness floor +-{C.G1_FLOOR_HALF_EXTENT_M} m outlasts every family's reach (commanded speed x "
              f"{G.GATE_EPISODE_S} s, + {G.PUSH_TRAVEL_M} m when kicked) with the off-floor margin",
              reach <= C.G1_FLOOR_HALF_EXTENT_M - G.OFF_FLOOR_MARGIN_M,
              f"max reach {reach:.2f} m, edge {C.G1_FLOOR_HALF_EXTENT_M - G.OFF_FLOOR_MARGIN_M:.2f} m")
    vx = C.TWIST_LIMITS[0]
    rep.check("speed limits: TWIST_LIMITS (0.4, 0.3, 1.0) = VelStand's trained ranges (the G1 0.30 cap reverted); "
              "camera, aggression, bench, retreat and backpedal speeds inside", C.TWIST_LIMITS == (0.4, 0.3, 1.0)
              and C.CAM_SPEED_RANGE == (0.25, 0.40) and C.CAM_SPEED_RANGE[1] <= vx
              and C.AGGR_SPEED[0] + C.AGGR_SPEED[1] <= vx + 1e-12 and C.BENCH_SPEED <= vx
              and max(abs(C.RETREAT_VX), abs(C.BACKPEDAL_VX)) <= vx,
              f"cam {C.CAM_SPEED_RANGE}, aggr {C.AGGR_SPEED}, bench {C.BENCH_SPEED}")
    keys = stats_log_keys()
    rep.check("stats: SelfPlay/falls/cmd_paused_share_self logged, 100-120 SelfPlay keys",
              "SelfPlay/falls/cmd_paused_share_self" in keys and 100 <= len(keys) <= 120, f"{len(keys)} keys")


def _s0_decisions(rep: Report) -> None:
    """The user's 2026-11-02 decisions (spec sections 1-3; diagnosis F1/F1b/F2) on pure tensors and source text: the
    real-env behaviour is in _s0_real_env and tests/v2 (test_start_line_real_env.py runs a real CPU env)."""
    import inspect
    from dataclasses import fields

    import torch

    from duck_sumo.v2 import referee as R
    from duck_sumo.v2 import replay as RP
    from duck_sumo.v2 import replay_format as rf
    from duck_sumo.v2 import stats as S
    from duck_sumo.v2.hold import HeldJointPositionAction, standstill_input
    from duck_sumo.v2.league import LeaguePool, v1_source
    from duck_sumo.v2.opponent import SumoOpponentActionV2, standstill_mask
    from duck_sumo.v2.state import SumoStateV2

    # F1 / F1b: VelStand at a zero walk command at the start line and for the statue
    obs = torch.randn(3, C.V2_OBS_DIM)
    x = standstill_input(obs)
    rep.check("F1 standstill input: obs[:, :61] with the twist 48:51 and the head-yaw command 53 zeroed",
              x.shape == (3, C.OBS_DIM) and float(x[:, [48, 49, 50, 53]].abs().sum()) == 0.0
              and torch.equal(x[:, :48], obs[:, :48]) and torch.equal(x[:, 54:], obs[:, 54:C.OBS_DIM]))
    hp = inspect.getsource(HeldJointPositionAction.process_actions)
    hi = inspect.getsource(HeldJointPositionAction.__init__)
    rep.check("F1 learner hold: VelStand (velstand_onnx_path, as slot 0) on env.obs_buf's actor group, its action "
              "into the parent's map and both raw buffers",
              "load_velstand(self.device, self.velstand_path)" in hi and "velstand_onnx_path(cfg.velstand_onnx)" in hi
              and "standstill_input(self._actor_obs()" in hp and "super().process_actions(hold_actions(" in hp
              and "write_hold_raw(manager.action[:, self._slice], held, self._vs_action)" in hp)
    op = inspect.getsource(SumoOpponentActionV2.process_actions)
    stand = standstill_mask(torch.tensor([True, False, False, False]),
                            torch.tensor([30, 10, 900, 60], dtype=torch.int32),
                            torch.tensor([30, 40, C.HOLD_FOREVER, 40], dtype=torch.int32),
                            torch.tensor([False, False, True, False]))
    rep.check("F1/F1b opponent: takeover, held (bout_step < release_opp) and statue rows zero the whole command "
              "and run slot 0; no joint hold at HOME left", stand.tolist() == [True, True, True, False]
              and "standstill_mask(takeover, st.bout_step, st.release_opp, statue)" in op
              and "running_slot(standing," in op and "zeros_like(action)" not in op, str(stand.tolist()))
    # F2: the v1 fighters' crouch gate
    names = {f.name for f in fields(SumoStateV2)}
    rep.check("F2 constants: crouch backstop 0.045 < crouch up gate 0.05 < VelStand's 0.08 / 0.09; pin 3 s with "
              "contact within 0.5 s", C.V1_FALLEN_HEIGHT_M == 0.045 and C.V1_UP_HEIGHT_M == 0.05
              and C.V1_UP_HEIGHT_M < C.FALLEN_HEIGHT_M < C.UP_HEIGHT_M and C.PIN_STEPS == 150
              and C.PIN_CONTACT_GAP_STEPS == 25,
              f"{C.V1_FALLEN_HEIGHT_M} / {C.V1_UP_HEIGHT_M}; pin {C.PIN_STEPS} steps, gap {C.PIN_CONTACT_GAP_STEPS}")
    rep.check("F2 state: slot_v1 (P,), up_held_latch_opp, pin_steps, pin",
              {"slot_v1", "up_held_latch_opp", "pin_steps", "pin"} <= names
              and SumoStateV2.create(2, "cpu").slot_v1.shape == (C.LEAGUE_SLOTS,))
    w61, w69, w71 = C.OBS_DIM, C.OBS_DIM + C.PERCEPT_DIM, C.V2_OBS_DIM
    v1 = [v1_source({"kind": "ckpt", "tag": t}, w) for t, w in (("r3", w61), ("r4", w61), ("aware1", w69),
                                                                 ("path", w61), ("self", w71), ("path", w71),
                                                                 ("runA", w71), ("r4", w71))] + [
        v1_source({"kind": "onnx", "tag": "velstand"}, w61)]
    wr = inspect.getsource(LeaguePool._write)
    rep.check("F2 slot_v1 from the slot's network: a checkpoint with v1's input (61 R3/R4, 69 aware1) yes, by tag or "
              "by path; a 71-input v2 actor (this run's own, an eval path entry, a v2 archive root) and VelStand no; "
              "written by every slot write and clear, recorded in the manifest",
              v1 == [True] * 4 + [False] * 5 and "v1_source(source, int(linears[0].weight.shape[1]), SELF_TAG)" in wr
              and "self.slot_v1[slot] = v1" in wr and "slot_v1[slot] = False" in inspect.getsource(LeaguePool._clear)
              and '"v1": bool(self._filled[s] and self._v1[s])' in inspect.getsource(LeaguePool.manifest), str(v1))
    st = SumoStateV2.create(3, "cpu")
    st.slot_v1[C.SLOT_HOF_AWARE] = True
    st.slot.copy_(torch.tensor([C.SLOT_HOF_AWARE, C.SLOT_VELSTAND, C.SLOT_HOF_AWARE]))
    st.style.copy_(torch.tensor([C.STYLE_LEARNED, C.STYLE_CHARGER, C.STYLE_STATUE], dtype=torch.int8))
    crouch = R.crouch_gate(st.slot_v1, st.slot, st.style)
    gz = torch.full((3,), -math.cos(math.radians(10.0)))
    fh, uh = R.gate_heights(crouch)
    f, u = R.raw_masks(gz, torch.full((3,), 0.075), fallen_height=fh, up_height=uh)
    rep.check("F2 referee: a v1 crouch (z 0.075, tilt 10 deg) is neither fallen nor short of the latch's up gate; "
              "a VelStand body there is fallen", crouch.tolist() == [True, False, False]
              and f.tolist() == [False, True, True] and u.tolist() == [True, False, False],
              f"crouch {crouch.tolist()}, fallen {f.tolist()}, up {u.tolist()}")
    rs = inspect.getsource(R.referee_step)
    rep.check("F2 referee wiring: the opponent's down/latch by crouch_gate, up_held_opp (takeover hand-back) by "
              "VelStand's raw up, the pin count from the learner's latch and contact",
              "crouch_gate(st.slot_v1, st.slot, st.style)" in rs and "latch_up_held = st.up_held_latch_opp" in rs
              and "up_held.add_(1).mul_(raw_up)" in rs and "update_pin(st.pin_steps, st.fallen_self" in rs)
    v = R.judge(torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.int32), C.STALL_STEPS, torch.ones(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool), torch.tensor([True, False]))
    code = R.outcome_code(v, torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    rep.check("F2 pin: judge's pin beats a time-up, pays as a draw, code OV_DRAW_PIN (appended, coarse stall)",
              v["pin"].tolist() == [True, False] and v["draw"].tolist() == [True, True]
              and code.tolist() == [C.OV_DRAW_PIN, C.OV_DRAW_BOTH_DOWN] and C.OV_NAMES[-1] == "draw_pin"
              and C.OV_TO_V1[C.OV_DRAW_PIN] == C.OUT_DRAW_STALL, str(code.tolist()))
    mix = S.MIX_NAMES[S.mix_category(C.OV_DRAW_PIN, C.HOW_NONE, False)]
    viewer = _load_script("duck_sumo_v2_replay_viewer_s0", "replay_viewer.py")
    rep.check("F2 draw_pin in the stats mix and the D column (eval's tallies too), the replay phrase, the viewer's "
              "outcome filter; the opp_v1 replay label from slot_v1",
              mix == "draw_pin" and S.wdlv_column(C.OV_DRAW_PIN) == 1
              and rf.describe_outcome({"outcome_v2": C.OV_DRAW_PIN}) == "draw (learner pinned)"
              and "SelfPlay/outcome/draw_pin" in S.stats_log_keys() and "draw_pin" in viewer.FILTER_OPTIONS["outcome"]
              and RP.LABEL_SOURCES["opp_v1"] == ("slot", "slot_v1"), f"mix {mix}")


def _s0_rl_cfg(rep: Report) -> None:
    from dataclasses import asdict

    from mjlab.tasks.registry import load_rl_cfg

    from duck_sumo.env import RL_CFG
    from duck_sumo.v2.getup import PpoWithGetupBcCfg

    rl = load_rl_cfg(C.V2_TASK_ID)
    alg = rl.algorithm
    gc = alg.getup_cfg or {}
    got = {"actor": rl.actor.class_name, "algorithm": alg.class_name, "gamma": alg.gamma, "exp": rl.experiment_name,
           "save": rl.save_interval, "iters": rl.max_iterations, "steps": rl.num_steps_per_env, "lr":
               alg.learning_rate, "entropy": alg.entropy_coef, "logger": rl.logger}
    want = {"actor": "duck_sumo.v2.actor:SumoV2Actor", "algorithm": "duck_sumo.v2.getup:PpoWithGetupBc",
            "gamma": C.V2_GAMMA, "exp": C.V2_EXPERIMENT_NAME, "save": C.V2_SAVE_INTERVAL, "iters": C.V2_MAX_ITERATIONS,
            "steps": RL_CFG.num_steps_per_env, "lr": RL_CFG.algorithm.learning_rate, "entropy":
                RL_CFG.algorithm.entropy_coef, "logger": "tensorboard"}
    rep.check("V2_RL_CFG", got == want and isinstance(alg, PpoWithGetupBcCfg), str(got))
    want_gc = dict(coef=C.BC_COEF, trust_coef=C.BC_TRUST_COEF, lr=C.BC_LR, epochs=C.BC_EPOCHS,
                   mini_batches=C.BC_MINI_BATCHES, min_fallen=C.BC_MIN_FALLEN, min_minibatch=C.BC_MIN_MINIBATCH,
                   upright_sample=C.BC_UPRIGHT_SAMPLE, tilt_deg=C.BC_TILT_DEG, anchor_tilt_deg=C.BC_ANCHOR_TILT_DEG,
                   twist_slice=tuple(C.BC_TWIST_SLICE), force=False)
    rep.check("getup_cfg values (BC_TRUST_COEF 10)", gc == want_gc and _eq(gc.get("trust_coef"), 10.0), str(gc))
    rep.check("v1 RL_CFG untouched by V2_RL_CFG", RL_CFG.algorithm.gamma != C.V2_GAMMA and RL_CFG.actor.class_name
              != rl.actor.class_name and asdict(RL_CFG)["experiment_name"] == "sumo")


def _s0_scene(rep: Report) -> None:
    import mujoco
    from mjlab.scene import Scene

    from duck_sumo.constants import MAX_DENSE_NV
    from duck_sumo.v2 import env as V
    from duck_sumo.v2.getup_gate import scene_stats

    for collision in ("groundcontact", "allcollisions"):
        cfg = V.make_sumo_v2_env_cfg(False, environ={C.ENV_COLLISION: collision})
        st = scene_stats(cfg)
        detail = (f"nq {st['nq']}, nv {st['nv']}, ngeom {st['ngeom']}, colliding geoms {st['colliding']}, "
                  f"qpos 0:7 = {st['first_free_body']}")
        if collision == "groundcontact":
            rep.check(f"scene compiles ({collision}): nq 42, nv 40 <= {MAX_DENSE_NV}, robot owns qpos 0:21",
                      st["nq"] == 42 and st["nv"] == 40 and st["nv"] <= MAX_DENSE_NV
                      and st["first_free_body"].startswith("robot/"), detail)
            scfg = cfg.scene
            scfg.num_envs = 1
            model = Scene(scfg, "cpu").compile()
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
            feet = [n for n in names if n.startswith("opponent") and n.endswith(V.OPP_FOOT_GEOMS)]
            rep.check("opponent foot geoms present (foot_friction_opp)", len(feet) == 2, str(feet))
        else:
            rep.check(f"scene compiles ({collision})", st["nv"] <= MAX_DENSE_NV, detail)


def _velstand_ref():
    from duck_sumo.v2.velstand import load_velstand

    return load_velstand("cpu")


def _s0_real_env(rep: Report, args) -> None:
    """A 4-env v2 env on CPU: what the FakeEnv tests could not show (module docstring items 7 and 10)."""
    import torch
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from duck_sumo.v2 import env as V
    from duck_sumo.v2 import replay_format as rf
    from duck_sumo.v2 import rewards as R
    from duck_sumo.v2.actor import SumoV2Actor
    from duck_sumo.v2.getup import PpoWithGetupBc
    from duck_sumo.v2.rewards import GatedTerm
    from duck_sumo.v2.runner import SumoRunnerV2
    from duck_sumo.v2.spawn import StartScenarioEvent
    from duck_sumo.v2.state import SumoStateV2
    from duck_sumo.v2.stats import stats_log_keys

    cfg = V.make_sumo_v2_env_cfg(play=False)
    cfg.scene.num_envs = S0_ENVS
    cfg.episode_length_s = S0_EPISODE_S
    cfg.seed = args.seed
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    rep.info("v2 CPU env built", f"{S0_ENVS} envs in {time.time() - t0:.0f} s")
    try:
        st = env._sumo
        rep.check("env._sumo is a SumoStateV2 with 32 slots", isinstance(st, SumoStateV2)
                  and st.slot_gen.shape[0] == C.LEAGUE_SLOTS, type(st).__name__)
        rep.check("reset_base instance is StartScenarioEvent (the state's creator)",
                  isinstance(env.event_manager.get_term_cfg("reset_base").func, StartScenarioEvent))
        rep.check("robot is the first entity", list(env.scene.entities)[0] == "robot", str(list(env.scene.entities)))
        out = _smoke_dir("s0")
        rec = getattr(env, "_sumo_replay", None)
        rep.check("recorder installed as env._sumo_replay on REPLAY_ENV_IDS", rec is not None and list(
            rec.env_ids) == list(C.REPLAY_ENV_IDS), str(getattr(rec, "env_ids", None)))
        if rec is not None:
            rec.prepare_dir(out / C.REPLAY_DIRNAME, write_model=False)
            rec.auto_flush = False
        vec = RslRlVecEnvWrapper(env)
        runner = SumoRunnerV2(vec, asdict(V.V2_RL_CFG), log_dir=None, device="cpu")
        alg = runner.alg
        rep.check("SumoRunnerV2 builds V2_RL_CFG the rsl_rl way: SumoV2Actor + PpoWithGetupBc, gamma 0.995",
                  isinstance(alg, PpoWithGetupBc) and isinstance(alg.actor, SumoV2Actor) and _eq(alg.gamma, C.V2_GAMMA)
                  and alg.getup_cfg is not None and _eq(alg.getup_cfg["trust_coef"], C.BC_TRUST_COEF),
                  f"{type(alg).__name__}, {type(alg.actor).__name__}, gamma {alg.gamma}")
        policy = runner.get_inference_policy("cpu")
        obs = vec.get_observations()
        a_obs, c_obs = obs["actor"], obs["critic"]
        rep.check("actor obs 71 wide, critic obs present, finite", a_obs.shape == (S0_ENVS, C.V2_OBS_DIM)
                  and bool(torch.isfinite(a_obs).all()) and bool(torch.isfinite(c_obs).all()),
                  f"actor {tuple(a_obs.shape)}, critic {tuple(c_obs.shape)}")
        with torch.inference_mode():
            act = policy(obs)
            ref = _velstand_ref()(a_obs[:, :C.OBS_DIM])
        diff = float((act - ref).abs().max())
        rep.check(f"learner at it 0 == VelStand(obs[:, :61]) to {LEARNER_PARITY_TOL:g}", diff <= LEARNER_PARITY_TOL,
                  f"max |diff| {diff:.2e}")
        joints = R._head_joints(env)
        names = env.scene["robot"].joint_names
        got = [names[i] for i in joints.ids.tolist()] + [names[joints.yaw]]
        rep.check("head joints on the real entity: neck_pitch, head_pitch, head_roll + head_yaw",
                  len(got) == 4 and all(k in g for g, k in zip(got, ("neck_pitch", "head_pitch", "head_roll",
                                                                     "head_yaw"))), str(got))
        ptr = env.action_manager.action.data_ptr()
        jp = env.action_manager.get_term("joint_pos")
        opp = env.action_manager.get_term("opponent")
        held_bad = vs_bad = ptr_bad = 0
        held_steps = ended = 0
        opp_still_steps = opp_still_bad = 0
        vel = _velstand_ref()
        from duck_sumo.v2.hold import standstill_input
        from duck_sumo.v2.opponent import velstand_onnx_path
        rep.check("start-line hold and opponent slot 0 load the same VelStand ONNX (the BC teacher's too)",
                  Path(jp.velstand_path) == velstand_onnx_path(opp.cfg.velstand_onnx), str(jp.velstand_path))
        head_term = env.command_manager.get_term("head_pose")
        rep.check("learner command pause: the head servo holds st.cmd_paused_self (the learner's view)",
                  getattr(head_term, "_paused", None) is st.cmd_paused_self and head_term.cfg.viewer == "robot")
        paused_steps = paused_bad = 0
        log_keys = set()
        p61_ok = True
        with torch.inference_mode():
            for _ in range(S0_STEPS):
                before = st.bout_step.clone()
                rel = st.release_self.clone()
                opp_held = (before < st.release_opp) | st.still | (st.style == C.STYLE_STATUE)
                vs_ref = vel(standstill_input(env.obs_buf["actor"]))   # what the policy saw, zero command
                obs, _, dones, extras = vec.step(policy(obs))
                dones = dones.bool()
                held = jp.held()
                held_bad += int((held != (before < rel)).sum())
                raw = env.action_manager.action[:, :C.ACT_DIM]          # rows that reset were zeroed by the reset
                want_target = vs_ref * jp._scale + jp._offset
                vs_bad += int(((raw - vs_ref).abs().amax(-1) > PARITY_TOL)[held & ~dones].sum())
                vs_bad += int(((jp._processed_actions - want_target).abs().amax(-1) > PARITY_TOL)[held].sum())
                ptr_bad += int(env.action_manager.action.data_ptr() != ptr)
                held_steps += int(held.sum())
                still = opp.standstill()
                opp_still_steps += int((opp_held & ~dones).sum())
                opp_still_bad += int(((still != (opp_held | st.takeover)) & ~dones).sum())
                opp_still_bad += int((still & ((opp.running_slots() != C.SLOT_VELSTAND)
                                               | (opp._command.abs().amax(-1) > 0))).sum())
                ended += int(dones.sum())
                pz = st.cmd_paused_self
                paused_steps += int(pz.sum())
                paused_bad += int((pz & ((env.command_manager.get_command("twist").abs().amax(-1) > 0)
                                         | (env.command_manager.get_command("head_pose")[:, 2].abs() > 0))).sum())
                log_keys |= {k for k in extras.get("log", {}) if str(k).startswith("SelfPlay/")}
                p61_ok = p61_ok and bool(torch.isfinite(obs["actor"][:, C.OBS_DIM:]).all())
                if rec is not None and env.common_step_counter % C.NUM_STEPS_PER_ENV == 0:
                    rec.flush()
        rep.check("hold: held() == (bout_step < release_self) on every step; held rows run VelStand at a zero "
                  "command (raw action = VelStand(obs[:, :61], twist and head yaw 0) to 1e-5 in the manager buffer, "
                  "target = HOME + scale * it); buffer kept",
                  held_bad == 0 and vs_bad == 0 and ptr_bad == 0 and held_steps > 0,
                  f"{held_steps} held env-steps; mismatches {held_bad}, not VelStand's {vs_bad}, ptr changes {ptr_bad}")
        rep.check("opponent: held (bout_step < release_opp), statue and takeover rows stand still on slot 0 with the "
                  "whole command 0, every step", opp_still_bad == 0 and opp_still_steps > 0,
                  f"{opp_still_steps} held / statue env-steps, {opp_still_bad} bad")
        rep.check("percept columns 61-70 finite on every step", p61_ok)
        rep.check("paused rows: twist and head-yaw commands 0 on every step", paused_bad == 0,
                  f"{paused_steps} paused env-steps (the learner rarely falls in 230 steps; tests/v2 tips it over), "
                  f"{paused_bad} bad")
        # after steps: PushPotentialV2 reads env.reset_buf, which env.step() assigns (manager_based_rl_env.py:429)
        rm = env.reward_manager
        bad, gated = [], []
        for name in rm.active_terms:
            tc = rm.get_term_cfg(name)
            with torch.inference_mode():   # as in the rollout (rsl_rl on_policy_runner.py:82)
                value = tc.func(env, **tc.params)
            ok = isinstance(value, torch.Tensor) and value.shape == (S0_ENVS,)
            if not (ok and bool(torch.isfinite(value).all())):
                bad.append(f"{name}: {getattr(value, 'shape', value)}")
            if isinstance(tc.func, GatedTerm):
                gated.append(name)
        pose = rm.get_term_cfg("pose").func
        rep.check("every reward term returns (n,) finite on the real env", not bad, "; ".join(bad) if bad else
                  f"{len(rm.active_terms)} terms; GatedTerm: {gated}")
        rep.check("GatedTerm around the class term `pose` holds a variable_posture instance",
                  isinstance(pose, GatedTerm) and not isinstance(pose.inner, type)
                  and type(pose.inner).__name__ == "variable_posture", type(getattr(pose, "inner", None)).__name__)
        cm = env.curriculum_manager
        with torch.inference_mode():
            cm.compute(env_ids=torch.arange(S0_ENVS))
        rep.check("curricula resolve action_rate_l2 / head_pose_bias on the live reward manager",
                  _eq(rm.get_term_cfg("action_rate_l2").weight, C.ACTION_RATE_STAGES[0][1])
                  and _eq(rm.get_term_cfg("head_pose_bias").weight, 0.0),
                  f"terms {cm.active_terms}; action_rate {rm.get_term_cfg('action_rate_l2').weight}")

        want = set(stats_log_keys())
        rep.check("bouts ended; SelfPlay/* keys reached extras['log']", ended > 0 and want <= log_keys,
                  f"{ended} bouts ended, {len(log_keys)} SelfPlay keys (want {len(want)})")
        if rec is not None:
            rec.flush()
            rd = out / C.REPLAY_DIRNAME
            idx = rf.read_index(rd)
            bouts = [rf.read_bout(rd / e["file"]) for e in idx]
            ok = bool(bouts) and all(b.qpos.shape[1] == rf.NQ and b.labels.get("source") == "train"
                                     and b.labels.get("outcome_v2") is not None for b in bouts)
            first = ({k: bouts[0].labels.get(k) for k in ("outcome_name", "scenario_name", "opponent")}
                     if bouts else None)
            rep.check("recorder wrote readable bouts with labels (real env)", ok,
                      f"{len(bouts)} bouts in {rd}; first labels {first}")
        _s0_league(rep, env, runner)
    finally:
        env.close()


def _s0_league(rep: Report, env, runner) -> None:
    """Plan 9.2 item 7 on the real opponent term: per-slot act parity, archive counts, the seeded bank's quotas."""
    import torch
    from tensordict import TensorDict

    from duck_sumo.v2.actor import ActorMean
    from duck_sumo.v2.archive import read_actor_state

    opp = env.action_manager.get_term("opponent")
    pool = opp.pool
    n = env.num_envs
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(n, C.V2_OBS_DIM, generator=g)
    vel = _velstand_ref()
    checked, bad = [], []
    for slot in range(C.LEAGUE_SLOTS):
        if not pool._filled[slot]:
            continue
        src = pool.source[slot] or {}
        with torch.inference_mode():
            got = pool.act(obs, torch.full((n,), slot, dtype=torch.long))
        if slot == C.SLOT_VELSTAND:
            ref = vel(obs[:, :C.OBS_DIM])
        elif src.get("kind") == "ckpt":
            mean = ActorMean(read_actor_state(src["path"]))
            ref = mean(obs[:, :mean.width])
        else:
            continue
        diff = float((got - ref).abs().max())
        checked.append(f"{slot}:{pool.name_of(slot, int(env._sumo.slot_gen[slot]))}")
        if diff > PARITY_TOL:
            bad.append(f"slot {slot} {diff:.1e}")
    fixed = all(pool._filled[s] for s in (C.SLOT_VELSTAND, C.SLOT_HOF_R4, C.SLOT_HOF_AWARE, C.SLOT_BENCH_PUSHER))
    rep.check(f"league slots act == reference forward to {PARITY_TOL:g} (VelStand, HOF, bench, history)",
              fixed and not bad and len(checked) >= 5, f"bad {bad}; checked {checked}")
    policy = runner.alg.get_policy()
    slot = int(opp.push_snapshot(policy, 0))
    with torch.inference_mode():
        got = pool.act(obs, torch.full((n,), slot, dtype=torch.long))
        ref = policy(TensorDict({"actor": obs}, batch_size=[n]))
    diff = float((got - ref).abs().max())
    rep.check(f"a 71-wide snapshot (the learner) in recent slot {slot} acts as the learner", diff <= PARITY_TOL,
              f"max |diff| {diff:.2e}")
    counts = opp.archive.counts()
    zero = [e for tag in ("r3", "r4", "aware1") for e in opp.archive.eligible(tag) if e.it == 0]
    rep.check("archive scan: r3 >= 9, r4 >= 37, aware1 >= 40, none at model_0",
              counts.get("r3", 0) >= 9 and counts.get("r4", 0) >= 37 and counts.get("aware1", 0) >= 40 and not zero,
              str(counts))
    bank = C.HISTORY_BANKS[pool.active_bank]
    tags = [(pool.source[s] or {}).get("tag") for s in bank if pool._filled[s]]
    have = {t: tags.count(t) for t in set(tags)}
    flags = env._sumo.slot_v1.tolist()
    want = [bool(pool._filled[s] and (pool.source[s] or {}).get("kind") == "ckpt"
                 and (pool.source[s] or {}).get("tag") in ("r3", "r4", "aware1")) for s in range(C.LEAGUE_SLOTS)]
    rows = {r["slot"]: r for r in opp.manifest()["slots"]}
    rep.check("F2 slot_v1: set on the v1 slots (HOF R4/aware1, bench r4_pusher, the history's R3/R4/aware1), not on "
              "VelStand or this run's snapshot; the manifest records it",
              flags == want and all(flags[s] for s in (C.SLOT_HOF_R4, C.SLOT_HOF_AWARE, C.SLOT_BENCH_PUSHER))
              and not flags[C.SLOT_VELSTAND] and not flags[slot]
              and all(rows[s]["v1"] == flags[s] for s in range(C.LEAGUE_SLOTS)),
              f"v1 slots {[s for s in range(C.LEAGUE_SLOTS) if flags[s]]}")
    rep.check("the seeded history bank holds 10 with the quotas (self's 3 go to r4/aware1 at it 0)",
              len(tags) == 10 and have.get("r3", 0) == 1 and have.get("r4", 0) + have.get("aware1", 0) == 9, str(have))


_PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)\b")


def pytest_counts(stdout: str) -> Dict[str, int]:
    """The counts on pytest's final summary line ("576 passed, 2 skipped, 1 warning in 80.1s"); {} without one."""
    lines = [ln for ln in str(stdout).strip().splitlines() if ln.strip()]
    last = next((ln for ln in reversed(lines) if re.search(r"\d+ (passed|failed|skipped|errors?|deselected)\b", ln)),
                "")
    out: Dict[str, int] = {}
    for n, k in _PYTEST_COUNT.findall(last):
        k = {"error": "errors", "warning": "warnings"}.get(k, k)
        out[k] = out.get(k, 0) + int(n)
    return out


def pytest_verdict(returncode: int, stdout: str, expect_passed: Optional[int] = None) -> Tuple[bool, str]:
    """(ok, detail) of a pytest run on the server, where every test must RUN: exit 0, at least one test passed, none
    skipped, failed or errored (a skip is a test that never ran: a missing module, a busy port), and exactly
    `expect_passed` passed when given. Run pytest with -rs so the skip reasons are in `stdout`."""
    c = pytest_counts(stdout)
    bad = {k: c[k] for k in ("skipped", "failed", "errors", "xpassed") if c.get(k)}
    ok = (returncode == 0 and c.get("passed", 0) > 0 and not bad
          and (expect_passed is None or c.get("passed") == expect_passed))
    detail = ", ".join(f"{v} {k}" for k, v in c.items()) or "(no pytest summary line)"
    if bad.get("skipped"):
        reasons = [ln.strip() for ln in str(stdout).splitlines() if ln.startswith("SKIPPED")]
        detail += "; skips are tests that never ran: " + " | ".join(reasons[:8])
    if expect_passed is not None and c.get("passed") != expect_passed:
        detail += f"; expected {expect_passed} passed"
    return ok, detail


def _s0_pytest(rep: Report, args) -> None:
    base = ROOT / ".pytest_tmp"
    cmd = [sys.executable, "-I", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--basetemp={base}",
           str(HERE_ROOT / "tests" / "v2")]
    t0 = time.time()
    out = subprocess.run(cmd, cwd=HERE_ROOT, capture_output=True, text=True, timeout=3600, env=_child_env(cpu=True))
    shutil.rmtree(base, ignore_errors=True)
    ok, detail = pytest_verdict(out.returncode, out.stdout)
    rep.check("pytest tests/v2: every test ran and passed (0 skipped)", ok, f"{detail} ({time.time() - t0:.0f} s)")
    if not ok:
        print(out.stdout[-6000:], flush=True)


# =====================================================================================================================
# GPU stages (each needs the user's approval; one GPU job at a time)
# =====================================================================================================================


def _cuda(rep: Report, args, need_gb: float, num_envs: int) -> bool:
    import torch

    if str(args.device).startswith("cpu"):
        rep.info("device", "cpu: a dry run of the code path (no GPU budget check)")
        return True
    os.environ.setdefault("MUJOCO_GL", "egl")
    if not rep.check("CUDA available", torch.cuda.is_available(), f"device {args.device}"):
        return False
    return gpu_budget(rep, need_gb, num_envs, args.force_gpu)


# --- s1's pure helpers (stdlib only: tests/v2/test_scripts_v2.py runs them on the laptop) --------------------------


def w_outcome_rule(dense_pos: float, w_now: float = C.W_WIN_V2, gamma: float = C.V2_GAMMA, dt: float = C.CTRL_DT,
                   clamp: Tuple[float, float] = C.W_OUTCOME_CLAMP, draw_ratio: float = C.W_DRAW_V2 / C.W_WIN_V2,
                   round_to: float = S1_W_ROUND) -> dict:
    """The outcome-weight rule (v1 constants.py:107, plan 9.3) as the FLOOR it is: W * dt >= 3 dense_pos / (1 - gamma).

    raw = 3 dense_pos / (1 - gamma) / dt; floor = raw rounded UP to `round_to`, clamped to `clamp` (a raw above the
    top is decision D4); ok = the current `w_now` >= floor. Per event, an outcome also ends the bout and so forgoes
    the dense continuation V = dense_pos / (1 - gamma): a win nets W dt - V, a loss -W dt - V, a draw W_draw dt - V
    (at the floor and at `w_now`). The value table, at 2 / 5 / 10 s: the discounted win / loss / stall, the dense
    reward collected before (dense (1 - g^k) / (1 - g)) and what ending then gives up (dense g^k / (1 - g))."""
    raw = 3.0 * dense_pos / (1.0 - gamma) / dt
    floor = min(max(math.ceil(raw / round_to - 1e-9) * round_to, clamp[0]), clamp[1])
    cont = dense_pos / (1.0 - gamma)

    def net(w: float) -> Dict[str, float]:
        return {"win": w * dt - cont, "loss": -w * dt - cont, "draw": draw_ratio * w * dt - cont}

    table = {}
    for s in (2.0, 5.0, 10.0):
        disc = gamma ** (s / dt)
        table[f"{s:g}s"] = {"win": w_now * dt * disc, "loss": -w_now * dt * disc,
                            "stall": draw_ratio * w_now * dt * disc,
                            "dense_collected_before": dense_pos * (1.0 - disc) / (1.0 - gamma),
                            "dense_given_up_by_ending": dense_pos * disc / (1.0 - gamma)}
    return {"raw": raw, "floor": floor, "w": float(w_now), "ok": float(w_now) >= floor and raw <= clamp[1],
            "margin": (float(w_now) / raw - 1.0) if raw > 0 else None, "above_clamp": raw > clamp[1],
            "continuation": cont, "net_per_event": net(float(w_now)), "net_per_event_at_floor": net(floor),
            "value_table": table}


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> Optional[float]:
    """The q-quantile (0..1) of `values` with sample `weights` (the smallest value whose cumulative weight reaches
    q of the total); None without a positive weight."""
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights) if w > 0 and math.isfinite(float(v)))
    total = sum(w for _, w in pairs)
    if total <= 0:
        return None
    target, acc = q * total, 0.0
    for v, w in pairs:
        acc += w
        if acc >= target - 1e-12:
            return v
    return pairs[-1][0]


def group_weighted_quantile(values: Sequence[float], groups: Sequence[int], probs: Sequence[float],
                            q: float) -> Tuple[Optional[float], Dict[int, int]]:
    """The q-quantile of `values` reweighted so each group g (an index into `probs`) weighs probs[g] in total, over
    the groups that have samples (renormalised over those; the others are reported by their count 0). Returns
    (quantile, {group: sample count})."""
    counts = {g: 0 for g in range(len(probs))}
    for g in groups:
        if 0 <= int(g) < len(probs):
            counts[int(g)] += 1
    w = [probs[int(g)] / counts[int(g)] if 0 <= int(g) < len(probs) and counts[int(g)] else 0.0 for g in groups]
    return weighted_quantile(values, w, q), counts


def hist_quantile(counts: Sequence[float], lo: float, hi: float, q: float) -> Optional[float]:
    """The q-quantile (0..1) of a histogram of `len(counts)` equal bins over [lo, hi) (the bin's centre)."""
    total = float(sum(counts))
    if total <= 0:
        return None
    width = (hi - lo) / len(counts)
    acc = 0.0
    for i, c in enumerate(counts):
        acc += float(c)
        if acc >= q * total - 1e-9:
            return lo + (i + 0.5) * width
    return hi - 0.5 * width


def share_z(counts: Sequence[float], probs: Sequence[float]) -> Tuple[List[float], List[float]]:
    """(shares, |z|) of draw `counts` against `probs` (binomial sigma per code; a probability of 0 or 1 gives z 0)."""
    k = float(sum(counts))
    shares = [float(c) / k if k else 0.0 for c in counts]
    z = [abs(s - p) / math.sqrt(p * (1 - p) / k) if k and 0 < p < 1 else 0.0 for s, p in zip(shares, probs)]
    return shares, z


def expected_style_draws(scripted_free: float, scripted_forced: float, learned: float,
                         probs: Sequence[float] = C.STYLE_PROBS) -> List[float]:
    """Expected draws per style code 0..STYLE_LEARNED given the draw counts: scripted draws at non-back-edge starts
    spread over STYLE_PROBS (PFSP is flat at it 0), back-edge scripted draws all become chargers (resolve_draw), and
    every learned-group draw plays STYLE_LEARNED."""
    total = float(sum(probs))
    exp = [scripted_free * p / total for p in probs]
    exp[C.STYLE_CHARGER] += scripted_forced
    return exp + [float(learned)]


def g1_censored_getups(falls: Sequence[Mapping[str, float]],
                       bout_end: Mapping[Tuple[int, int], float]) -> Dict[str, object]:
    """The learner's get-up rate as G1 censors it (getup_gate.py:540-545): a fall counts only when its raw onset is
    at least G1_SCORED_TAIL_STEPS (5 s to rise + the 0.5 s hold) before its bout's end (`bout_end[(env, bout_no)]`:
    the bout's last bout_step, or the step s1 stopped at for a bout still open), risen or not. Falls whose bout has
    no row (a NaN reset) are dropped as `orphan`. Returns scored / rose / rate, censored / censored_rose, orphan, and
    the scored unrisen fall rows (`failed`)."""
    scored, rose, cens, cens_rose, orphan, failed = 0, 0, 0, 0, 0, []
    for f in falls:
        key = (int(f["env"]), int(f["bout_no"]))
        if key not in bout_end:
            orphan += 1
            continue
        risen = f["rose"] > 0.5
        if f["onset"] <= bout_end[key] - G1_SCORED_TAIL_STEPS:
            scored += 1
            rose += int(risen)
            if not risen:
                failed.append(f)
        else:
            cens += 1
            cens_rose += int(risen)
    return {"scored": scored, "rose": rose, "rate": rose / scored if scored else None, "censored": cens,
            "censored_rose": cens_rose, "orphan": orphan, "failed": failed}


RING_OUTS = (C.OV_WIN, C.OV_LOSS, C.OV_VOID)


def unrisen_cause(f: Mapping[str, float]) -> str:
    """Why a scored learner fall never rose (s1 INFO): the statue bout, a ring-out while down, the pin rule's draw
    (OV_DRAW_PIN: 3 s down in contact, user 2026-11-02), a pile-up or pin (>= S1_PIN_STEPS of contact within
    S1_PIN_GAP_M while down), else a stall (time-up, stall, both-down, or s1's end)."""
    if f["still"] > 0.5:
        return "statue"
    if int(f["outcome"]) in RING_OUTS:
        return "ring-out while down"
    if int(f["outcome"]) == C.OV_DRAW_PIN:
        return "pin rule (draw_pin)"
    if f["pin_steps"] >= S1_PIN_STEPS:
        return "pile-up/pin"
    return "stall (no pin)"


def side_on_acquisition(rows: Sequence[Mapping[str, float]], within: int = S1_SIDE_ACQ_STEPS) -> Dict[str, object]:
    """Side-on acquisition (F8) over bout rows (ended and still open): acquired = first detection by `within` steps
    after the learner's release (bout_step release_self + within: the held learner cannot turn for its first 25-30
    steps, so the window starts at its release; diagnosis verdict 14). The gated population drops bouts whose
    outcome is unknown (ended or cut before release + within without a detection) and bouts with a duck contact or
    a learner fall (raw start) before the acquisition (or before release + within when there was none): the
    camera's own job. Also the unconditional share (every row)."""
    known, pop, ok, every = 0, 0, 0, 0
    for r in rows:
        hit, end = r["first_hit"], r["release_self"] + within
        acq = 0 <= hit <= end
        every += int(acq)
        if not acq and r["bout_step"] < end:
            continue
        known += 1
        cut = hit if acq else end
        contact = 0 <= r["first_contact_step"] <= cut
        fell = 0 <= r["first_fall_raw"] <= cut
        if contact or fell:
            continue
        pop += 1
        ok += int(acq)
    return {"rate": ok / pop if pop else None, "acquired": ok, "population": pop, "known": known,
            "unconditional": every / len(rows) if rows else None, "rows": len(rows)}


def start_hold_falls(starts: Sequence[Mapping[str, float]]) -> Dict[str, object]:
    """Falls that start during a duck's own start-line hold (raw onset <= its release; VelStand at a zero command,
    F1), over the `starts` rows, each split by duck contact in the S1_PRE_CONTACT_STEPS before the raw start.

    learner_untouched  the learner's with no contact: the hold itself tipped over (F6 (a), gated at 0);
    learner_touched    the learner's after a contact (an opponent released first knocked the held learner over in
                       opp_first: INFO, designed league pressure);
    learner            both (the row list, for per-scenario detail);
    opp_untouched      the opponent's with no contact (F1's verification: "untouched opponent falls during holds =
                       0", gated);
    opp_touched        the opponent's after a contact (a learner released first pushed the held opponent: INFO).
    The opponent's population leaves out the statue (a still bout, or the statue style): it stands under VelStand
    for the whole bout and the statue check covers it. opp_population counts the bout starts in that population."""
    def statue(r) -> bool:
        return r["still"] > 0.5 or int(r["style"]) == C.STYLE_STATUE

    learner = [r for r in starts if 0 <= r["first_fall_raw"] <= r["release_self"]]
    opp = [r for r in starts if not statue(r) and 0 <= r["first_fall_opp_raw"] <= r["release_opp"]]
    return {"learner": learner, "learner_untouched": [r for r in learner if r["first_fall_pre"] < 0.5],
            "learner_touched": [r for r in learner if r["first_fall_pre"] > 0.5],
            "opp_untouched": [r for r in opp if r["first_fall_opp_pre"] < 0.5],
            "opp_touched": [r for r in opp if r["first_fall_opp_pre"] > 0.5],
            "opp_population": sum(1 for r in starts if not statue(r))}


def per_scenario(rows: Sequence[Mapping[str, float]]) -> Dict[str, int]:
    """{scenario name: row count}, the scenarios with rows only."""
    out: Dict[str, int] = {}
    for r in rows:
        name = C.SCENARIO_NAMES[int(r["scenario"])]
        out[name] = out.get(name, 0) + 1
    return out


# --- s1's probe term ----------------------------------------------------------------------------------------------


def _make_probe_term():
    """s1's probe (appended LAST to the terminations, so the referee, the stats and the NaN guards of this step have
    all run, and the command / pause flag / percept it reads are the ones this step ran with, as the stats see them).
    Per-env bookkeeping on the device, and three device rings the host drains every S1_DRAIN steps (smoke only:
    host syncs at drain time):

      bouts   one row per ended bout (F4: s1 never randomises episode lengths, so first bouts count), plus one
              `open` row per env when the host calls flush_open() at the end of a run;
      starts  one row per bout start, at bout_step == the later release + S1_START_ROW_STEPS (release_self, or
              release_opp when later and the opponent is not the still statue) or at the bout's end if earlier (F4:
              not only bouts that end in the window), with both ducks' tilt at bout_step 25 and first fall (raw
              onset, contact before it), so a fall during either duck's start hold is seen;
      falls   one row per learner fall (the stats latch), written when it closes: its rise (the latch clearing) or
              its bout's end (or flush_open), with its raw onset and the contact / pin steps while down (F6, F7).

    Run accumulators (`acc`, ACC names) for the opponent takeover (F7), the track-valid shares (F8) and the
    straight-walk velocity-EMA frames (F9, with device histograms), zeroed by begin_run(). reset(env_ids) starts a
    new bout for those envs (the old probe's reset did nothing, so a run's first bouts inherited the previous run's
    first fall)."""
    import torch
    from mjlab.managers import ManagerTermBase

    from duck_sumo.v2.perception import percept_v2
    from duck_sumo.v2.referee import crouch_gate, raw_masks
    from duck_sumo.v2.state import sumo_state_v2
    from duck_sumo.v2.stats import APPROACH_EMA_STEPS

    fields, extra = S1_BOUT_STATE_FIELDS, S1_BOUT_EXTRA_FIELDS
    acc_names = ("takeover_starts", "latch_rising", "handbacks", "tk_open_long", "tk_open_short", "retake",
                 "retake_clean", "tv_vs_num", "tv_vs_den", "tv_all_num", "tv_all_den", "learned_live",
                 "learned_takeover", "walk_n", "walk_fp_vy", "walk_fp_vx", "settled_n", "settled_fp_vy",
                 "settled_fp_vx", "v1_live", "v1_zonly_steps", "v1_latch_rising", "v1_zonly_rising",
                 "v1_takeover")
    hist_names = ("walk_vy", "walk_vx", "settled_vy", "settled_vx")
    lo, hi, bins = S1_VEL_HIST

    class _Ring:
        """Rows (k, len(fields)) on the device, written with a mask (a sink row R takes the masked-out rows)."""

        def __init__(self, names, cap: int, dev):
            self.fields, self.R = tuple(names), int(cap)
            self.rows = torch.zeros(self.R + 1, len(self.fields), device=dev)
            self.ptr = torch.zeros((), dtype=torch.long, device=dev)

        def write(self, mask, vals) -> None:
            idx = self.ptr + torch.cumsum(mask.long(), 0) - 1
            idx = torch.where(mask, idx.clamp(0, self.R - 1), torch.full_like(idx, self.R))
            self.rows[idx] = vals
            self.ptr += mask.long().sum()

        def drain(self, what: str) -> list:
            k = int(self.ptr)
            out = self.rows[:min(k, self.R)].cpu().tolist()
            self.ptr.zero_()
            if k > self.R:
                print(f"[WARN] probe {what} ring overflow: {k - self.R} rows lost", flush=True)
            return [dict(zip(self.fields, row)) for row in out]

    class SmokeV2Probe(ManagerTermBase):
        FIELDS = fields + extra
        ACC = acc_names
        HISTS = hist_names

        def __init__(self, cfg, env):
            self._st = sumo_state_v2(env)
            super().__init__(env)
            n, dev = env.num_envs, env.device
            self.bouts = _Ring(self.FIELDS, 8 * n, dev)
            self.starts = _Ring(S1_START_FIELDS, 8 * n, dev)
            self.falls = _Ring(S1_FALL_FIELDS, 8 * n, dev)
            z = lambda: torch.zeros(n, device=dev)  # noqa: E731
            b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
            self.env_id = torch.arange(n, device=dev, dtype=torch.float32)
            self.bout_no = z()
            self.vmax, self.wmax, self.zmin, self.zmax = z(), z(), z(), z()
            self.gap_fc, self.appr_fc, self.sep1, self.tv1, self.appr = z(), z(), z(), z(), z()
            self.tilt25_ok, self.first_fall, self.first_fall_raw, self.first_fall_pre = z(), z(), z(), z()
            self.first_hit, self.statue_eval = z(), z()
            self.tilt25_opp_ok, self.first_fall_opp_raw, self.first_fall_opp_pre = z(), z(), z()
            self.f_onset, self.f_latch, self.f_contact, self.f_pin = z(), z(), z(), z()
            self.tk_start, self.hb_since, self.unsettled = z(), z(), z()
            self.start_done, self.pre_contact, self.f_open, self.f_pre = b(), b(), b(), b()
            self.tk_prev, self.hb_open, self.fo_prev, self.pre_contact_opp = b(), b(), b(), b()
            self.zonly = b()   # F2: the opponent's current raw-fallen run has never been tipped past 40 deg
            self._mask, self._never, self._all = b(), b(), torch.ones(n, dtype=torch.bool, device=dev)
            self._starts = ((self.vmax, 0.0), (self.wmax, 0.0), (self.zmin, 9.0), (self.zmax, 0.0),
                            (self.gap_fc, -1.0), (self.appr_fc, 0.0), (self.sep1, -1.0), (self.tv1, 0.0),
                            (self.appr, 0.0), (self.tilt25_ok, -1.0), (self.first_fall, -1.0),
                            (self.first_fall_raw, -1.0), (self.first_fall_pre, -1.0), (self.statue_eval, -1.0),
                            (self.first_hit, -1.0), (self.tilt25_opp_ok, -1.0), (self.first_fall_opp_raw, -1.0),
                            (self.first_fall_opp_pre, -1.0),
                            (self.f_onset, -1.0), (self.f_latch, -1.0), (self.f_contact, 0.0), (self.f_pin, 0.0),
                            (self.tk_start, -1.0), (self.hb_since, 0.0), (self.unsettled, 0.0),
                            (self.start_done, False), (self.pre_contact, False), (self.f_open, False),
                            (self.f_pre, False), (self.tk_prev, False), (self.hb_open, False),
                            (self.fo_prev, False), (self.pre_contact_opp, False))
            self.acc = torch.zeros(len(self.ACC), device=dev)
            self.hist = torch.zeros(len(self.HISTS), bins, device=dev)
            self.tv_g = torch.zeros(2, C.NUM_GROUP_CODES, device=dev)   # [valid, live] per group (stats' live)
            self._ai = {k: i for i, k in enumerate(self.ACC)}
            self._view = percept_v2(env).views["robot"]
            self._twist = env.command_manager.get_term("twist")
            self._stats = getattr(env, "_sumo_stats", None)
            if self._stats is None:
                raise RuntimeError("s1's probe needs the sumo_stats term before it (its velocity EMA, F9)")
            self._alpha = 1.0 / APPROACH_EMA_STEPS
            self._clear(self._all)
            env._smoke_v2_probe = self

        # --- helpers -------------------------------------------------------------------------------------------

        def _clear(self, mask) -> None:
            for buf, start in self._starts:
                buf.masked_fill_(mask, start)

        def _add(self, name: str, mask) -> None:
            self.acc[self._ai[name]] += mask.float().sum()

        def _hist(self, k: int, v, mask) -> None:
            idx = ((v - lo) / ((hi - lo) / bins)).floor().long().clamp(0, bins - 1)
            self.hist[k].index_add_(0, idx, mask.float())

        def _bout_vals(self, nan, open_flag: float):
            st = self._st
            cols = [getattr(st, f).float() for f in fields] + [
                nan.float(), self.vmax, self.wmax, self.zmin, self.zmax, self.gap_fc, self.appr_fc, self.sep1,
                self.tv1, self.tilt25_ok, self.first_fall, self.first_hit, self.env_id, self.bout_no,
                torch.full_like(self.vmax, open_flag), self.first_fall_raw, self.first_fall_pre, self.statue_eval]
            return torch.stack(cols, dim=-1)

        def _fall_vals(self, rose, rise_step, outcome, open_flag: float):
            st = self._st
            return torch.stack((self.env_id, self.bout_no, self.f_onset, self.f_latch, st.bout_step.float(),
                                rose.float(), rise_step, self.f_pre.float(), self.f_contact, self.f_pin,
                                st.still.float(), st.group.float(), st.slot.float(), st.style.float(),
                                st.scenario.float(), outcome, torch.full_like(self.f_onset, open_flag)), dim=-1)

        # --- the step --------------------------------------------------------------------------------------------

        def __call__(self, env) -> torch.Tensor:
            st, r, o = self._st, env.scene["robot"].data, env.scene["opponent"].data
            org = env.scene.env_origins
            bout = st.bout_step.float()
            ps, po = r.root_link_pos_w[:, :2] - org[:, :2], o.root_link_pos_w[:, :2] - org[:, :2]
            for d in (r, o):
                torch.maximum(self.vmax, d.root_link_lin_vel_w.norm(dim=-1), out=self.vmax)
                torch.maximum(self.wmax, d.root_link_ang_vel_b.norm(dim=-1), out=self.wmax)
                zz = d.root_link_pos_w[:, 2] - org[:, 2]
                torch.minimum(self.zmin, zz, out=self.zmin)
                torch.maximum(self.zmax, zz, out=self.zmax)
            gap = (po - ps).norm(dim=-1)
            u = (ps - po) / gap.clamp(min=1e-6)[:, None]
            self.appr.add_(self._alpha * ((o.root_link_lin_vel_w[:, :2] * u).sum(-1) - self.appr))
            touch = st.contact_now
            first = touch & (st.first_contact_step == st.bout_step)
            self.gap_fc.copy_(torch.where(first, gap, self.gap_fc))
            self.appr_fc.copy_(torch.where(first, self.appr, self.appr_fc))
            one = st.bout_step == 1
            valid = self._view.track_valid()
            self.sep1.copy_(torch.where(one, gap, self.sep1))
            self.tv1.copy_(torch.where(one, valid.float(), self.tv1))
            cos15 = -math.cos(math.radians(15.0))
            at25 = st.bout_step == C.SETTLE_STEPS
            self.tilt25_ok.copy_(torch.where(at25, (r.projected_gravity_b[:, 2] < cos15).float(), self.tilt25_ok))
            self.tilt25_opp_ok.copy_(torch.where(at25, (o.projected_gravity_b[:, 2] < cos15).float(),
                                                 self.tilt25_opp_ok))
            self.first_hit.copy_(self._view.first_hit_step.float())
            ended = st.outcome_v2 != C.OV_NONE

            # F9: the statue's posture at its first contact or at 3 s (raw up: tilt < 25 deg and z > 0.09 m)
            _, opp_up = raw_masks(o.projected_gravity_b[:, 2], o.root_link_pos_w[:, 2] - org[:, 2])
            due = st.still & (self.statue_eval < 0) & (first | (st.bout_step == S1_STATUE_EVAL_STEP))
            self.statue_eval.copy_(torch.where(due, opp_up.float(), self.statue_eval))

            # F6 / F7: the learner's falls (the stats latch), with the contact before and during each
            raw_start = st.down_held_self == 1
            recent = st.contact_ever & (st.steps_since_contact <= S1_PRE_CONTACT_STEPS)
            self.pre_contact.copy_(torch.where(raw_start, recent, self.pre_contact))
            self.pre_contact_opp.copy_(torch.where(st.down_held_opp == 1, recent, self.pre_contact_opp))
            opened = st.fallen_self & ~self.f_open
            onset = (st.fall_start_self - (C.FALLEN_HOLD_STEPS - 1)).float()
            self.f_onset.copy_(torch.where(opened, onset, self.f_onset))
            self.f_latch.copy_(torch.where(opened, bout, self.f_latch))
            self.f_pre.copy_(torch.where(opened, self.pre_contact, self.f_pre))
            self.f_contact.masked_fill_(opened, 0.0)
            self.f_pin.masked_fill_(opened, 0.0)
            firstf = opened & (self.first_fall < 0)
            self.first_fall.copy_(torch.where(firstf, bout, self.first_fall))
            self.first_fall_raw.copy_(torch.where(firstf, onset, self.first_fall_raw))
            self.first_fall_pre.copy_(torch.where(firstf, self.pre_contact.float(), self.first_fall_pre))
            self.f_open.logical_or_(opened)
            self.f_contact.add_((self.f_open & touch).float())
            self.f_pin.add_((self.f_open & touch & (gap < S1_PIN_GAP_M)).float())
            risen = self.f_open & ~st.fallen_self
            close = self.f_open & (risen | ended)
            rise_step = torch.where(risen, bout - (C.UP_HOLD_STEPS - 1), torch.full_like(bout, -1.0))
            outcome = torch.where(risen, torch.zeros_like(bout), st.outcome_v2.float())
            self.falls.write(close, self._fall_vals(risen, rise_step, outcome, 0.0))
            self.f_open.logical_and_(~close)

            # F7: the opponent's takeovers, hand-backs, re-takeovers within 1 s, latch rising edges
            tk = st.takeover
            start = tk & ~self.tk_prev
            hand = self.tk_prev & ~tk
            self._add("takeover_starts", start)
            self._add("handbacks", hand)
            self.tk_start.copy_(torch.where(start, bout, self.tk_start))
            self.hb_since.add_(1.0)
            self._add("retake", start & self.hb_open)
            self.hb_open.logical_and_(~start)
            clean = self.hb_open & (self.hb_since >= S1_RETAKE_STEPS)
            self._add("retake_clean", clean)
            self.hb_open.logical_and_(~clean).logical_or_(hand)
            self.hb_since.masked_fill_(hand, 0.0)
            open_tk = ended & tk
            longer = (bout - self.tk_start + 1.0) >= S1_TAKEOVER_LONG_STEPS
            self._add("tk_open_long", open_tk & longer)
            self._add("tk_open_short", open_tk & ~longer)
            self.tk_prev.copy_(tk)
            self._add("latch_rising", st.fallen_opp & ~self.fo_prev & ~st.still & ~ended)
            # F2: the v1 fighters' crouch gate: how often its low-trunk backstop alone (z < V1_FALLEN_HEIGHT_M, tilt
            # <= 40 deg) holds a step, or starts a latch (the whole raw-fallen run never tipped)
            v1 = crouch_gate(st.slot_v1, st.slot, st.style)
            live_v1 = v1 & (st.bout_step > C.SETTLE_STEPS)
            tipped = o.projected_gravity_b[:, 2] > C.FALLEN_GRAVITY_Z
            low = (o.root_link_pos_w[:, 2] - org[:, 2]) < C.V1_FALLEN_HEIGHT_M
            self.zonly.copy_(torch.where(st.down_held_opp == 1, ~tipped, self.zonly & ~tipped))
            rise_o = st.fallen_opp & ~self.fo_prev & ~ended
            self._add("v1_live", live_v1)
            self._add("v1_zonly_steps", live_v1 & low & ~tipped)
            self._add("v1_latch_rising", rise_o & v1)
            self._add("v1_zonly_rising", rise_o & v1 & self.zonly)
            self._add("v1_takeover", live_v1 & tk)
            # the opponent's first fall of the bout (raw onset, contact before it): a fall during its start hold
            first_o = st.fallen_opp & ~self.fo_prev & (self.first_fall_opp_raw < 0)
            onset_o = (st.fall_start_opp - (C.FALLEN_HOLD_STEPS - 1)).float()
            self.first_fall_opp_raw.copy_(torch.where(first_o, onset_o, self.first_fall_opp_raw))
            self.first_fall_opp_pre.copy_(torch.where(first_o, self.pre_contact_opp.float(), self.first_fall_opp_pre))
            self.fo_prev.copy_(st.fallen_opp)

            # F8: track valid over the stats' live steps, per group; gated on VelStand-bodied opponents
            live = st.bout_step > C.SETTLE_STEPS
            released = st.bout_step > st.release_self
            paused = st.cmd_paused_self
            g = st.group.long().clamp(0, C.NUM_GROUP_CODES - 1)
            self.tv_g[0].index_add_(0, g, (live & valid).float())
            self.tv_g[1].index_add_(0, g, live.float())
            vs_body = (st.group == C.GROUP_SCRIPTED) | (st.group == C.GROUP_RECENT)
            gate = live & released & ~paused & vs_body
            self._add("tv_vs_num", gate & valid)
            self._add("tv_vs_den", gate)
            self._add("tv_all_num", live & valid)
            self._add("tv_all_den", live)
            learned = (st.group == C.GROUP_HISTORY) | (st.group == C.GROUP_RECENT) | (st.group == C.GROUP_HOF)
            self._add("learned_live", live & learned)
            self._add("learned_takeover", live & learned & tk)

            # F9: straight-walk frames of the stats' own set (stats.py `active`) and the EMA the stats count on
            up = st.up_held_self > 0
            active = live & released & up & ~paused
            cmd = env.command_manager.get_command("twist")
            dodging = self._twist.dodge_kind != 0
            straight = active & (cmd[:, 1].abs() < 1e-6) & (cmd[:, 0] >= 0.0) & ~dodging & (gap > 0.5)
            self.unsettled.copy_(torch.where(paused | dodging | ~released | ~up, bout, self.unsettled))
            settled = straight & (bout - self.unsettled >= S1_SETTLED_STEPS)
            ema = self._stats.core._vel_ema
            vx, vy = ema[:, 0], ema[:, 1].abs()
            fp_vy, fp_vx = vy > C.SIDESTEP_VY_MPS, vx < C.BACKING_VX_MPS
            for name, m in (("walk", straight), ("settled", settled)):
                self._add(f"{name}_n", m)
                self._add(f"{name}_fp_vy", m & fp_vy)
                self._add(f"{name}_fp_vx", m & fp_vx)
            self._hist(0, vy, straight)
            self._hist(1, vx, straight)
            self._hist(2, vy, settled)
            self._hist(3, vx, settled)

            # F4: one row per bout start, once both ducks' early windows have closed (or at its end); the still
            # statue's release_opp is HOLD_FOREVER (int32 max), so it is never added to
            last = torch.where(st.still, st.release_self, torch.maximum(st.release_self, st.release_opp))
            due = ~self.start_done & ((st.bout_step == last + S1_START_ROW_STEPS) | ended)
            self.starts.write(due, torch.stack((
                self.env_id, self.bout_no, st.scenario.float(), st.group.float(), st.style.float(), st.slot.float(),
                st.still.float(), st.bench_entry.float(), st.pilot_mode.float(), st.release_self.float(),
                st.release_opp.float(), self.tilt25_ok, self.first_fall_raw, self.first_fall_pre,
                st.first_contact_step.float(), bout, ended.float(), self.tilt25_opp_ok, self.first_fall_opp_raw,
                self.first_fall_opp_pre), dim=-1))
            self.start_done.logical_or_(due)

            # one row per ended bout, then the ended envs' per-bout buffers back to their start values
            nan = env.termination_manager.get_term("nan_state") | env.termination_manager.get_term(
                "opponent_nan_state")
            self.bouts.write(ended, self._bout_vals(nan, 0.0))
            self._clear(ended)
            return self._never

        # --- host side (between steps, smoke only) ----------------------------------------------------------------

        def reset(self, env_ids=None) -> None:
            """A new bout for `env_ids` (None = all): per-bout buffers back to their start values and a new bout
            number (also after a NaN reset or the host's vec.reset(), which end a bout without a row)."""
            m = self._mask
            m.zero_()
            if env_ids is None:
                m.fill_(True)
            else:
                m[env_ids] = True
            self._clear(m)
            self.bout_no.add_(m.float())

        def begin_run(self) -> None:
            """A run starts (after the host's vec.reset()): accumulators, histograms and rings emptied."""
            self.acc.zero_()
            self.hist.zero_()
            self.tv_g.zero_()
            for ring in (self.bouts, self.starts, self.falls):
                ring.ptr.zero_()

        def flush_open(self) -> None:
            """The run stops (bouts still running): an `open` bout row per env (bout_step = the steps it ran), an
            open row for each learner fall still down (not risen; G1 censors it by its onset), and the takeovers
            still running counted as long (>= 5 s: no rise) or censored, like at a bout's end. first_hit is read
            again from the view: an env that reset on the run's last step starts a new bout, and the value the
            last __call__ copied is the old bout's."""
            st = self._st
            bout = st.bout_step.float()
            self.first_hit.copy_(self._view.first_hit_step.float())
            none = torch.zeros_like(bout)
            self.falls.write(self.f_open, self._fall_vals(self._never, none - 1.0, none, 1.0))
            longer = (bout - self.tk_start + 1.0) >= S1_TAKEOVER_LONG_STEPS
            self._add("tk_open_long", self.tk_prev & longer)
            self._add("tk_open_short", self.tk_prev & ~longer)
            self.bouts.write(self._all, self._bout_vals(self._never, 1.0))

        def drain(self) -> Tuple[list, list, list]:
            return self.bouts.drain("bout"), self.starts.drain("start"), self.falls.drain("fall")

        def read(self) -> dict:
            """The run's accumulators (one host sync): ACC values, histograms and per-group track-valid sums."""
            out = dict(zip(self.ACC, self.acc.cpu().tolist()))
            out["hist"] = dict(zip(self.HISTS, self.hist.cpu().tolist()))
            tv = self.tv_g.cpu().tolist()
            out["tv_group"] = {C.GROUP_NAMES[g]: (tv[0][g], tv[1][g]) for g in range(C.NUM_GROUP_CODES)}
            return out

    return SmokeV2Probe


def _pct(values, q: float) -> Optional[float]:
    import numpy as np

    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    return float(np.percentile(v, q)) if v.size else None


def _share(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def _fmt(x: Optional[float], spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def _slot_family(pool, slot: int) -> str:
    """A league slot's family for the per-family INFO lines: its source tag (r3, r4, aware1, self), else velstand."""
    src = pool.source[slot] if 0 <= slot < len(pool.source) else None
    return str((src or {}).get("tag") or ("velstand" if slot == C.SLOT_VELSTAND else f"slot{slot}"))


def s1(args, rep: Report) -> None:
    """G2 env sanity (plan 9.3): one env, three runs (learner deterministic, sigma 0.3, sigma = V2_MAX_ACTION_STD).
    Needs G1's JSON for the relative get-up checks (--g1-json, or --no-g1 to skip them): checked before any GPU
    work. The check definitions follow the s1 diagnosis (F4-F9): _s1_analyse."""
    from duck_sumo.v2.env import env_options

    ok, args.g1_ref = _g1_reference(args, rep, env_options())
    if not ok:
        return
    if not _cuda(rep, args, S1_NEED_GB, args.envs):
        return
    import torch
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import TerminationTermCfg
    from mjlab.rl import RslRlVecEnvWrapper

    from duck_sumo.v2 import env as V
    from duck_sumo.v2 import replay_format as rf
    from duck_sumo.v2 import rewards as R
    from duck_sumo.v2.runner import SumoRunnerV2

    out_dir = _smoke_dir("s1")
    cfg = V.make_sumo_v2_env_cfg(play=False)
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    cfg.terminations = {**cfg.terminations, "smoke_probe": TerminationTermCfg(func=_make_probe_term(),
                                                                               time_out=False)}
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rep.info("env built", f"{args.envs} envs in {time.time() - t0:.0f} s")
    vec = RslRlVecEnvWrapper(env)
    runner = SumoRunnerV2(vec, asdict(V.V2_RL_CFG), log_dir=None, device=args.device)
    policy = runner.get_inference_policy(args.device)
    probe, st = env._smoke_v2_probe, env._sumo
    rec = env._sumo_replay
    rec.prepare_dir(out_dir / C.REPLAY_DIRNAME, write_model=False)
    rec.auto_flush = False
    jp, opp = env.action_manager.get_term("joint_pos"), env.action_manager.get_term("opponent")
    from duck_sumo.v2.hold import standstill_input
    from duck_sumo.v2.velstand import load_velstand
    vel_ref = load_velstand(env.device, Path(jp.velstand_path))   # the F1 check's own copy of the same ONNX
    twist = env.command_manager.get_term("twist")
    peak = V1._ContactPeak(env)
    terms = list(env.reward_manager.active_terms)
    outcome_terms = {"win", "loss", "draw"}
    # "dense" for the fallen economics: everything but the outcomes and the push potential (policy-invariant
    # shaping whose bout sum is -Phi(start), plan 5.2; it moves with the opponent, not with lying down)
    dense_idx = [i for i, k in enumerate(terms) if k not in outcome_terms | {"push"}]
    lim = torch.tensor(C.TWIST_LIMITS, device=env.device)
    report: Dict[str, object] = {"envs": args.envs, "steps": args.steps, "runs": {}}
    views = env._sumo_percept_v2.views
    dev, n = env.device, args.envs

    # F5: the trainer's it-0 save pushes the learner into the recent ring (rsl_rl on_policy_runner.py:128-129 ->
    # SumoRunnerV2._save_league -> push_snapshot, runner.py:512), so the raw GROUP_PROBS apply from iteration 1.
    # s1 does the same before its runs (s0's league check too); every run's vec.reset() then redraws every env.
    slot0 = int(opp.push_snapshot(runner.alg.get_policy(), 0))
    rep.info("league: the it-0 snapshot pushed before the runs (as the trainer's it-0 save)",
             f"recent slot {slot0} ({opp.pool.name_of(slot0, int(st.slot_gen[slot0]))})")
    family = {s: _slot_family(opp.pool, s) for s in range(C.LEAGUE_SLOTS)}
    # F5: draws counted when they happen (every env after vec.reset(), then the envs a step reset), on the device
    ng, nsc, nsty, npil = C.NUM_GROUP_CODES, len(C.SCENARIO_NAMES), len(C.STYLE_NAMES), len(C.PILOT_NAMES)
    draw_gs = torch.zeros(ng * nsc, device=dev)     # group x scenario of non-bench draws
    draw_style = torch.zeros(nsty, device=dev)      # non-bench, non-still draws
    draw_mode = torch.zeros(npil, device=dev)       # non-bench draws
    every = torch.ones(n, dtype=torch.bool, device=dev)

    def count_draws(mask) -> None:
        ok_ = mask & (st.bench_entry < 0)
        gs = st.group.long().clamp(0, ng - 1) * nsc + st.scenario.long().clamp(0, nsc - 1)
        draw_gs.index_add_(0, gs, ok_.float())
        draw_style.index_add_(0, st.style.long().clamp(0, nsty - 1), (ok_ & ~st.still).float())
        draw_mode.index_add_(0, st.pilot_mode.long().clamp(0, npil - 1), ok_.float())

    for run, sigma in (("det", 0.0), ("sigma0.3", 0.3), (f"sigma{C.V2_MAX_ACTION_STD}", C.V2_MAX_ACTION_STD)):
        env.seed(args.seed)
        with torch.inference_mode():   # mjlab's actuator delay buffers became inference tensors in the last run
            obs, _ = vec.reset()       # every env starts a bout at episode 0 (the probe's reset clears its buffers)
            probe.begin_run()
            for t in (draw_gs, draw_style, draw_mode):
                t.zero_()
            count_draws(every)
        bouts: List[dict] = []
        starts: List[dict] = []
        falls: List[dict] = []
        acc = {k: 0.0 for k in ("steps", "held_target_bad", "opp_held_bad", "opp_held_steps", "learner_held_steps",
                                "code_bad", "cmd_bad", "held_cmd_bad",
                                "opp_cmd_bad", "paused_head_bad", "paused_live", "live", "live_unpaused",
                                "vy_live", "takeover_late", "burst_starts", "col_bad", "fallen_frames",
                                "upright_frames", "dense_fallen", "dense_up", "dodge_side", "dodge_back",
                                "false_fallen", "not_latched")}
        term_sum = torch.zeros(len(terms), device=env.device)
        term_sum_fallen = torch.zeros(len(terms), device=env.device)
        term_sum_up = torch.zeros(len(terms), device=env.device)
        col_sum = torch.zeros(C.PERCEPT_V2_DIM, device=env.device)
        col_sq = torch.zeros(C.PERCEPT_V2_DIM, device=env.device)
        fallen_samples, upright_z = [], []
        prev_burst = [views[v].burst_left.clone() for v in ("robot", "opponent")]
        parity = None
        t_run = time.time()
        with torch.inference_mode():
            for step in range(args.steps):
                mean = policy(obs)
                if step == 0 and sigma == 0.0:
                    parity = float((mean - _velstand_ref().to(env.device)(obs["actor"][:, :C.OBS_DIM])).abs().max())
                act = mean + sigma * torch.randn_like(mean) if sigma > 0 else mean
                # F1: what the start-line hold must apply: VelStand at a zero command on the observation the
                # policy saw (env.obs_buf, the one process_actions reads), and the opponent rows standing still
                vs_ref = vel_ref(standstill_input(env.obs_buf["actor"]))
                opp_held = (st.bout_step < st.release_opp) | st.still | (st.style == C.STYLE_STATUE)
                obs, _, dones, _ = vec.step(act)
                dones = dones.bool()   # the rsl_rl wrapper returns long dones: ~long would be a bitwise NOT
                count_draws(dones)     # the envs this step reset drew their next bout's opponent and pilot
                acc["steps"] += 1
                held = jp.held()
                raw = env.action_manager.action[:, :C.ACT_DIM]      # rows that reset were zeroed by the reset
                target = vs_ref * jp._scale + jp._offset
                acc["held_target_bad"] += float((((raw - vs_ref).abs().amax(-1) > PARITY_TOL) & held & ~dones).sum()
                                                + (((jp._processed_actions - target).abs().amax(-1) > PARITY_TOL)
                                                   & held).sum())
                acc["learner_held_steps"] += float(held.sum())
                still = opp.standstill()
                acc["opp_held_bad"] += float((((still != (opp_held | st.takeover)) & ~dones)
                                              | (still & ((opp.running_slots() != C.SLOT_VELSTAND)
                                                          | (opp._command.abs().amax(-1) > 0)))).sum())
                acc["opp_held_steps"] += float((opp_held & ~dones).sum())
                acc["code_bad"] += float(((st.group < 0) | (st.group >= C.NUM_GROUP_CODES) | (st.style < 0)
                                          | (st.style >= len(C.STYLE_NAMES)) | (st.scenario < 0)
                                          | (st.scenario >= len(C.SCENARIO_LABELS)) | (st.pilot_mode < 0)
                                          | (st.pilot_mode >= len(C.PILOT_NAMES)) | (st.pfsp_row < 0)
                                          | (st.pfsp_row >= C.PFSP_ROWS)).sum())
                cmd = env.command_manager.get_command("twist")
                acc["cmd_bad"] += float((cmd.abs() > lim + 1e-5).any(-1).sum())
                cmd_opp = env.command_manager.get_command("twist_opp")[:, :3]   # styles + edge guard (plan 5.7)
                acc["opp_cmd_bad"] += float((cmd_opp.abs() > lim + 1e-5).any(-1).sum())
                # the command computed at the end of this step drives the NEXT action, held iff bout_step <
                # release_self now (the pilot zeroes it with that same mask after the referee's increment), and
                # paused iff st.cmd_paused_self, which the pilot wrote in the same compute (G1 calibration)
                paused = st.cmd_paused_self
                acc["held_cmd_bad"] += float((((st.bout_step < st.release_self) | paused)
                                              & (cmd.abs().amax(-1) > 0)).sum())
                head_yaw_cmd = env.command_manager.get_command("head_pose")[:, 2]
                acc["paused_head_bad"] += float((paused & (head_yaw_cmd.abs() > 0)).sum())
                live = (st.bout_step > C.SETTLE_STEPS) & ~held & ~dones
                acc["live"] += float(live.sum())
                acc["paused_live"] += float((live & paused).sum())
                # F8: the vy share over live steps whose command is not paused (a paused command is 0 by design)
                acc["live_unpaused"] += float((live & ~paused).sum())
                acc["vy_live"] += float((live & ~paused & (cmd[:, 1].abs() > 1e-6)).sum())
                kind = twist.dodge_kind.long()
                acc["dodge_side"] += float(((kind == 1) | (kind == 2)).sum())
                acc["dodge_back"] += float(((kind == 3) | (kind == 4)).sum())
                acc["takeover_late"] += float((st.takeover & (st.up_held_opp >= C.TAKEOVER_RELEASE_UP_STEPS + 6)).sum())
                for i, v in enumerate(("robot", "opponent")):
                    b = views[v].burst_left
                    acc["burst_starts"] += float(((prev_burst[i] == 0) & (b > 0)).sum())
                    prev_burst[i] = b.clone()
                p = obs["actor"][:, C.OBS_DIM:]
                acc["col_bad"] += float((~torch.isfinite(p)).sum())
                col_sum += p[live].sum(0)
                col_sq += (p[live] ** 2).sum(0)
                sr = env.reward_manager._step_reward * env.step_dt
                fallen = R.raw_fallen(env) & ~dones
                up = ~R.raw_fallen(env) & ~dones & (st.bout_step > C.SETTLE_STEPS)
                term_sum += sr[~dones].sum(0)
                term_sum_fallen += sr[fallen].sum(0)
                term_sum_up += sr[up].sum(0)
                acc["fallen_frames"] += float(fallen.sum())
                acc["upright_frames"] += float(up.sum())
                dense = sr[:, dense_idx].sum(-1)
                acc["dense_fallen"] += float(dense[fallen].sum())
                acc["dense_up"] += float(dense[up].sum())
                if step % 4 == 0 and bool(fallen.any()):
                    pen = sr[:, [i for i, k in enumerate(terms) if env.reward_manager.get_term_cfg(k).weight < 0
                                 and k not in outcome_terms]].sum(-1)
                    jv = env.scene["robot"].data.joint_vel.abs().mean(-1)
                    fallen_samples += list(zip(pen[fallen].tolist(), jv[fallen].tolist()))
                stable = live & ~st.fallen_self
                acc["not_latched"] += float(stable.sum())
                acc["false_fallen"] += float((stable & R.raw_fallen(env)).sum())
                if step % 8 == 0 and bool(stable.any()):
                    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                    upright_z += z[stable].tolist()
                if step % 10 == 0 and peak.ok:
                    peak.update()
                if (step + 1) % S1_DRAIN == 0:
                    b_, s_, f_ = probe.drain()
                    bouts += b_
                    starts += s_
                    falls += f_
                    rec.flush(opp.pool.name_of)
            probe.flush_open()      # the bouts still running: open rows (s1 stops mid-bout)
            b_, s_, f_ = probe.drain()
        bouts += b_
        starts += s_
        falls += f_
        rec.flush(opp.pool.name_of)
        data = {"bouts": bouts, "starts": starts, "falls": falls, "acc": acc, "probe": probe.read(),
                "draw_gs": draw_gs.cpu().tolist(), "draw_style": draw_style.cpu().tolist(),
                "draw_mode": draw_mode.cpu().tolist(), "family": family, "terms": terms, "term_sum": term_sum,
                "term_sum_fallen": term_sum_fallen, "term_sum_up": term_sum_up, "col_sum": col_sum,
                "col_sq": col_sq, "fallen_samples": fallen_samples, "upright_z": upright_z, "parity": parity,
                "wall": time.time() - t_run}
        report["runs"][run] = _s1_analyse(rep, run, sigma, data, args, env)
    rep.check("contacts: peak per world < 0.8 nconmax, nefc < 0.8 njmax", (not peak.ok) or (
        peak.peak_world < 0.8 * env.cfg.sim.nconmax and peak.peak_nefc < 0.8 * env.cfg.sim.njmax),
        f"peak/world {peak.peak_world}, total {peak.peak_total}, nefc {peak.peak_nefc}" if peak.ok else peak.why)
    idx = rf.read_index(out_dir / C.REPLAY_DIRNAME)
    ok = bool(idx) and all("outcome_v2" in rf.read_bout(out_dir / C.REPLAY_DIRNAME / e["file"]).labels
                           for e in idx[:5])
    rep.check("recorder: bout files with labels", ok, f"{len(idx)} bouts in {out_dir / C.REPLAY_DIRNAME}")
    report["contacts"] = {"peak_world": peak.peak_world, "peak_total": peak.peak_total, "peak_nefc": peak.peak_nefc}
    path = Path(args.out).expanduser() if args.out else out_dir / "s1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=str))
    rep.info("s1 JSON", f"{path} (measured values for the [s1] constants: apply them, then run s0 again)")
    env.close()


def _s1_analyse(rep, run, sigma, d: dict, args, env) -> dict:
    """One run's checks and measurements (plan 9.3 G2, with the s1 diagnosis' corrections F4-F9):

      F4  bout starts: one `starts` row per bout start (tilt at bout_step 25, the first fall); bout rows count first
          bouts (s1 starts every env at episode 0, nothing randomises episode lengths);
      F5  group / style / scenario / pilot-mode shares counted at draw time, after the it-0 snapshot push, so the
          raw GROUP_PROBS apply; a style or pilot mode is required only when its expected draw count is >= 5;
      F1  the start line: held learner rows run VelStand at a zero command on the observation the policy saw
          (to 1e-5), held / statue / takeover opponent rows run slot 0 with the whole command 0;
      F6  untouched learner falls and untouched opponent falls during their start-line hold (0 each, F1: VelStand
          at a zero command; contact-before falls are INFO), no-contact falls within 1 s after release (the release
          jerk, <= 2 %), contact knockdowns within 1 s (INFO per group and family), the opponent's tilt at
          bout_step 25 (INFO);
      F7  learner get-up with G1's own censoring (onset >= 5.5 s before the bout's end) vs G1 - 10 points, with the
          causes of the scored non-rises (INFO); the opponent's VelStand rise under takeover (hand-backs vs
          takeovers open >= 5 s) vs G1 push - 10 (det); the plan's flapping check (takeovers == latch rising
          edges) and re-takeover within 1 s of a hand-back < 10 % (F2: the v1 crouch gate); INFO: the takeover
          share of v1 fighters' live steps and how often the crouch gate's low-trunk backstop alone fires (steps
          and latch starts never tipped past 40 deg); the pin rule's draws are in the outcome mix (draw_pin);
      F8  track valid = summed valid / summed live, gated on VelStand-bodied opponents (scripted + recent) with the
          learner released and not paused; side-on acquisition within 5 s of the learner's release over bouts
          the camera alone decides (verdict 14); the vy share over unpaused live steps;
      F9  SIDESTEP / BACKING measured on the stats' own straight-walk frames (their false-positive rates against
          plan 9.3's 2 % target: INFO in every run, as the plan lists them; verdict 17: one run's tail is noisy),
          NEAR_MISS_CLOSING_MPS as the GROUP_PROBS-weighted approach p25, the statue posture at first contact or
          3 s; W_WIN_V2 against the rule's floor (rounded up), with the net value per event."""
    import numpy as np

    tag = f"[{run}]"
    bouts, starts, falls, acc, pa = d["bouts"], d["starts"], d["falls"], d["acc"], d["probe"]
    terms, family = d["terms"], d["family"]
    ended = [r for r in bouts if r["open"] < 0.5]
    counted = [r for r in ended if r["broken"] < 0.5]       # F4: first bouts count (s1 starts at episode 0)
    n_rows = max(len(ended), 1)
    nan_bouts = sum(r["nan"] > 0.5 for r in ended)
    broken = [r for r in ended if r["broken"] > 0.5]
    rep.check(f"{tag} NaN and broken bouts <= 0.1 %; no broken bout under 3 m/s",
              nan_bouts <= 0.001 * n_rows and len(broken) <= 0.001 * n_rows and all(r["vmax"] >= 3.0 for r in broken),
              f"{len(ended)} bouts: NaN {nan_bouts}, broken {len(broken)}")
    rep.check(f"{tag} codes in range on every step", acc["code_bad"] == 0, f"{acc['code_bad']:.0f} bad env-steps")
    rep.check(f"{tag} start line (F1): held learner rows run VelStand at a zero command (raw action = VelStand on "
              "the observation the policy saw, twist and head yaw 0; target = HOME + scale * it); held, statue and "
              "takeover opponent rows run slot 0 with the whole command 0",
              acc["held_target_bad"] == 0 and acc["opp_held_bad"] == 0 and acc["learner_held_steps"] > 0
              and acc["opp_held_steps"] > 0,
              f"learner {acc['held_target_bad']:.0f} bad of {acc['learner_held_steps']:.0f}, opponent "
              f"{acc['opp_held_bad']:.0f} bad ({acc['opp_held_steps']:.0f} held / statue env-steps)")

    # --- F4 / F6: per bout start -------------------------------------------------------------------------------
    nst = len(starts)
    t25 = [r["tilt25_ok"] for r in starts if r["tilt25_ok"] >= 0]
    rep.check(f"{tag} tilt < 15 deg at bout_step 25 in >= 99 % of bout starts", bool(t25) and np.mean(t25) >= 0.99,
              f"{_fmt(float(np.mean(t25)) if t25 else None)} over {len(t25)} starts")
    hold = start_hold_falls(starts)
    held_falls, opp_un, opp_touched = hold["learner"], hold["opp_untouched"], hold["opp_touched"]
    held_un, held_touched = hold["learner_untouched"], hold["learner_touched"]
    rep.check(f"{tag} untouched learner falls starting during its start-line hold (raw start <= release, no duck "
              f"contact in the {S1_PRE_CONTACT_STEPS} steps before): 0 (F1: VelStand at a zero command)",
              not held_un and nst > 0, f"{len(held_un)} of {nst} bout starts; per scenario {per_scenario(held_un)}")
    rep.info(f"{tag} held learners knocked down after a contact (opp_first: the opponent moves first)",
             f"{len(held_touched)} of {nst} bout starts; per scenario {per_scenario(held_touched)}")
    rep.check(f"{tag} untouched opponent falls starting during its start-line hold (raw start <= release_opp, no "
              f"duck contact in the {S1_PRE_CONTACT_STEPS} steps before; statues excluded): 0 (F1)",
              not opp_un and hold["opp_population"] > 0,
              f"{len(opp_un)} of {hold['opp_population']} bout starts; per scenario {per_scenario(opp_un)}; held "
              f"opponents knocked down after a contact (INFO): {len(opp_touched)} {per_scenario(opp_touched)}")
    t25o = [r["tilt25_opp_ok"] for r in starts if r["tilt25_opp_ok"] >= 0 and r["still"] < 0.5]
    t25s = [r["tilt25_opp_ok"] for r in starts if r["tilt25_opp_ok"] >= 0 and r["still"] > 0.5]
    rep.info(f"{tag} opponent tilt < 15 deg at bout_step 25", f"{_fmt(float(np.mean(t25o)) if t25o else None)} over "
             f"{len(t25o)} non-still starts; statue {_fmt(float(np.mean(t25s)) if t25s else None)} over {len(t25s)}")
    early = [r for r in starts if r["release_self"] < r["first_fall_raw"] <= r["release_self"] + S1_EARLY_STEPS]
    jerk = [r for r in early if r["first_fall_pre"] < 0.5]
    knock = [r for r in early if r["first_fall_pre"] > 0.5]
    jerk_name = f"{tag} release jerk: no-contact learner falls starting within 1 s after release <= 2 % of bout starts"
    jerk_detail = f"{len(jerk)} of {nst} (no duck contact in the {S1_PRE_CONTACT_STEPS} steps before the raw fall start)"
    if sigma < S1_JERK_GATE_SIGMA:
        rep.check(jerk_name, nst > 0 and len(jerk) <= S1_JERK_MAX * nst, jerk_detail)
    else:
        rep.info(jerk_name, f"{jerk_detail}; not gated at sigma {sigma}: the noisy learner's no-contact fall "
                 f"background is several % per 50 steps all bout long")

    def fam_of(r) -> str:
        if int(r["style"]) < C.NUM_SCRIPTED:
            return "scripted:" + C.STYLE_NAMES[int(r["style"])]
        return family.get(int(r["slot"]), "?") if int(r["style"]) == C.STYLE_LEARNED else C.STYLE_NAMES[
            int(r["style"])]

    for key, name in ((lambda r: C.GROUP_NAMES[int(r["group"])], "group"), (fam_of, "family")):
        tot: Dict[str, int] = {}
        hit: Dict[str, int] = {}
        for r in starts:
            tot[key(r)] = tot.get(key(r), 0) + 1
        for r in knock:
            hit[key(r)] = hit.get(key(r), 0) + 1
        rep.info(f"{tag} contact knockdowns within 1 s after release, per {name}",
                 ", ".join(f"{k} {hit.get(k, 0)}/{v}" for k, v in sorted(tot.items())))

    # --- F9: the statue at its first contact or at 3 s (bouts still open included) ------------------------------
    statue = [r for r in bouts if r["still"] > 0.5 and r["statue_eval"] >= 0]
    up_share = float(np.mean([r["statue_eval"] > 0.5 for r in statue])) if statue else None
    rep.check(f"{tag} statues upright at their first contact or at 3 s in >= 95 % of still bouts (F1b: VelStand "
              "at a zero command)",
              up_share is not None and up_share >= 0.95, f"{_fmt(up_share)} over {len(statue)} still bouts "
              f"(evaluated at min(first contact, bout_step {S1_STATUE_EVAL_STEP}))")

    # --- F5: draws, counted when drawn ---------------------------------------------------------------------------
    ng, nsc = C.NUM_GROUP_CODES, len(C.SCENARIO_NAMES)
    gs = np.asarray(d["draw_gs"], dtype=float).reshape(ng, nsc)
    scen = gs.sum(0)
    sh, z = share_z(scen.tolist(), C.SCENARIO_PROBS)
    rep.check(f"{tag} scenario shares within 3 sigma (at draw time)", scen.sum() > 0 and max(z) <= 3.0,
              f"{np.round(sh, 3).tolist()} over {scen.sum():.0f} draws (z max {max(z):.1f})")
    grp = gs[:C.NUM_SAMPLED_GROUPS].sum(1)
    shg, zg = share_z(grp.tolist(), C.GROUP_PROBS)
    rep.check(f"{tag} group shares within 3 sigma of GROUP_PROBS (at draw time, it-0 snapshot pushed)",
              grp.sum() > 0 and max(zg) <= 3.0, f"{np.round(shg, 3).tolist()} over {grp.sum():.0f} draws "
              f"(z max {max(zg):.1f})")
    edge = C.SCEN_BACK_EDGE
    free = gs[C.GROUP_SCRIPTED].sum() - gs[C.GROUP_SCRIPTED, edge]
    learned = gs[[C.GROUP_HISTORY, C.GROUP_RECENT, C.GROUP_HOF]].sum()
    exp = expected_style_draws(free, gs[C.GROUP_SCRIPTED, edge], learned)
    drawn = d["draw_style"]
    need = [s for s, e in enumerate(exp) if e >= S1_STYLE_MIN_EXPECTED]
    missing = [C.STYLE_NAMES[s] for s in need if drawn[s] < 1]
    modes = d["draw_mode"]
    exp_m = [float(sum(modes)) * p / sum(C.PILOT_PROBS) for p in C.PILOT_PROBS]
    missing += [C.PILOT_NAMES[m] for m, e in enumerate(exp_m) if e >= S1_STYLE_MIN_EXPECTED and modes[m] < 1]
    rep.check(f"{tag} every style and pilot mode expected >= {S1_STYLE_MIN_EXPECTED:g} times was drawn",
              not missing, f"styles drawn {[int(x) for x in drawn[:C.STYLE_LEARNED + 1]]} (expected "
              f"{[round(float(e), 1) for e in exp]}); modes drawn {[int(m) for m in modes]} (expected "
              f"{[round(e, 1) for e in exp_m]}); missing {missing}")

    bad_sep = [r for r in bouts if r["sep1"] >= 0 and not _sep_ok(int(r["scenario"]), r["sep1"])]
    rep.check(f"{tag} separation at bout_step 1 within the scenario's range +- 2 cm", not bad_sep,
              f"{len(bad_sep)} outside")
    side_all = [r for r in bouts if int(r["scenario"]) == C.SCEN_SIDE_ON and r["sep1"] >= 0]
    rep.check(f"{tag} side-on: track invalid at step 1 in >= 95 %", not side_all or np.mean(
        [r["tv1"] < 0.5 for r in side_all]) >= 0.95, f"{len(side_all)} side-on bouts")
    if d["parity"] is not None:
        rep.check(f"{tag} learner at it 0 == VelStand to 1e-4", d["parity"] <= LEARNER_PARITY_TOL,
                  f"{d['parity']:.2e}")

    # --- F7: the opponent's takeovers ------------------------------------------------------------------------------
    tk, rising = pa["takeover_starts"], pa["latch_rising"]
    # 5 %: a real re-fall before the latch clears also starts a takeover without a new rising edge (WP4); s1 round 3
    # had +3 / +4 over 138 / 152 edges with 3 / 5 re-takeovers within 1 s. Flapping was 2040 vs 445 (4.6x).
    rep.check(f"{tag} takeovers == non-still fallen_opp latch rising edges (within 5 % or 2; plan 9.3, risk 17 "
              "flapping; F2 crouch gate)", abs(tk - rising) <= max(2.0, 0.05 * rising),
              f"takeovers {tk:.0f}, latch rising edges {rising:.0f}")
    rt, cl = pa["retake"], pa["retake_clean"]
    rate = _share(rt, rt + cl)
    zr, vr = pa["v1_zonly_rising"], pa["v1_latch_rising"]
    rep.check(f"{tag} F2 crouch gate: v1 latch starts by the low-trunk backstop alone <= {S1_ZONLY_MAX:.0%} "
              "(a crouch must not count as a fall)", zr <= max(1.0, S1_ZONLY_MAX * vr),
              f"{zr:.0f} of {vr:.0f} v1 latch starts never tipped")
    rep.check(f"{tag} re-takeover within 1 s of a hand-back < {S1_RETAKE_MAX:.0%} (F2 crouch gate; real contact "
              "re-falls remain)",
              rate is None or rate < S1_RETAKE_MAX,
              f"{_fmt(rate)} ({rt:.0f} of {rt + cl:.0f} hand-backs with 1 s of bout after them)"
              if rate is not None else "no hand-back in this run")
    rep.check(f"{tag} every takeover ends within 6 steps after up_held_opp reaches 5", acc["takeover_late"] == 0,
              f"{acc['takeover_late']:.0f} late env-steps")
    rep.info(f"{tag} takeover share of learned opponents' live steps",
             f"{_fmt(_share(pa['learned_takeover'], pa['learned_live']))} ({pa['learned_takeover']:.0f} of "
             f"{pa['learned_live']:.0f}; history + recent + hof); v1 fighters only "
             f"{_fmt(_share(pa['v1_takeover'], pa['v1_live']))} ({pa['v1_takeover']:.0f} of {pa['v1_live']:.0f})")
    rep.info(f"{tag} F2 crouch gate: the low-trunk backstop alone (z < {C.V1_FALLEN_HEIGHT_M} m, tilt <= "
             f"{C.FALLEN_TILT_DEG:g} deg) on v1 fighters",
             f"{pa['v1_zonly_rising']:.0f} of {pa['v1_latch_rising']:.0f} v1 latch starts never tipped; "
             f"{pa['v1_zonly_steps']:.0f} of {pa['v1_live']:.0f} v1 live steps "
             f"({_fmt(_share(pa['v1_zonly_steps'], pa['v1_live']), '.4f')})")
    hb, long_, short = pa["handbacks"], pa["tk_open_long"], pa["tk_open_short"]
    g1 = getattr(args, "g1_ref", None)    # None only with --no-g1 (s1 refuses to start without it otherwise)
    vel_name = "opponent: VelStand rises under takeover (hand-backs vs takeovers open >= 5 s) >= G1 push falls - 10"
    if g1 is not None and sigma == 0:
        _g1_relative(rep, tag, vel_name, hb, hb + long_, g1.get("push"), "push")
    else:
        rep.info(f"{tag} {vel_name}", f"{_fmt(_share(hb, hb + long_))} ({hb:.0f} hand-backs, {long_:.0f} open >= 5 s,"
                 f" {short:.0f} open < 5 s censored){'' if g1 is not None else ' (--no-g1)'}")
    per_g = {}
    for r in ended:
        g = C.GROUP_NAMES[int(r["group"])]
        f_, u_ = per_g.get(g, (0.0, 0.0))
        per_g[g] = (f_ + r["falls_opp"], u_ + r["getups_opp"])
    rep.info(f"{tag} opponent 25-step latch get-up per group (uncensored, ended bouts)",
             ", ".join(f"{g} {u:.0f}/{f:.0f}" for g, (f, u) in sorted(per_g.items()) if f))

    # --- F7: the learner's get-up ------------------------------------------------------------------------------------
    ends = {(int(r["env"]), int(r["bout_no"])): r["bout_step"] for r in bouts}
    gu = g1_censored_getups(falls, ends)
    rose_all = [f for f in falls if f["rose"] > 0.5]
    rise = [(f["rise_step"] - f["onset"]) * C.CTRL_DT for f in rose_all]
    falls_s, ups_s = sum(r["falls_self"] for r in ended), sum(r["getups_self"] for r in ended)
    falls_o, ups_o = sum(r["falls_opp"] for r in ended), sum(r["getups_opp"] for r in ended)
    rep.info(f"{tag} get-up (uncensored, per bout end)", f"learner {ups_s:.0f}/{falls_s:.0f} = "
             f"{_fmt(_share(ups_s, falls_s))}, opponent {ups_o:.0f}/{falls_o:.0f} = {_fmt(_share(ups_o, falls_o))}")
    fam = "push" if sigma == 0 else f"sigma{sigma}"
    name = "learner get-up, G1's censoring (onset >= 5.5 s before the bout's end) >= G1 - 10 points"
    if g1 is not None:
        _g1_relative(rep, tag, name, gu["rose"], gu["scored"], g1.get(fam), fam)
    else:
        rep.info(f"{tag} {name}", f"{_fmt(gu['rate'])} (--no-g1)")
    causes: Dict[str, int] = {}
    for f in gu["failed"]:
        causes[unrisen_cause(f)] = causes.get(unrisen_cause(f), 0) + 1
    free_t = [(f["rise_step"] - f["onset"]) * C.CTRL_DT for f in rose_all
              if f["pre"] < 0.5 and f["contact_steps"] < 0.5]
    g1_p90 = g1.get("push_t_rise_p90") if g1 is not None else None
    rep.info(f"{tag} learner get-up breakdown", f"scored {gu['scored']}, rose {gu['rose']} ({_fmt(gu['rate'])}); "
             f"censored {gu['censored']} ({gu['censored_rose']} rose), no bout row {gu['orphan']}; scored non-rises by "
             f"cause {causes}; contact-free rises {len(free_t)}: p50 {_fmt(_pct(free_t, 50), '.2f')} s, p90 "
             f"{_fmt(_pct(free_t, 90), '.2f')} s vs G1 push p90 {_fmt(g1_p90, '.2f')} s")
    pinned = [f for f in falls if int(f["outcome"]) == C.OV_DRAW_PIN and f["rose"] < 0.5]
    strict_den = gu["scored"] + len([f for f in pinned if (int(f["env"]), int(f["bout_no"])) in ends
                                     and f["onset"] > ends[(int(f["env"]), int(f["bout_no"]))] - G1_SCORED_TAIL_STEPS])
    rep.info(f"{tag} learner get-up with pinned falls counted as failures (the pin ends a bout ~3.3 s after the fall, "
             "inside G1's censoring tail, so the gated rate cannot see pins)",
             f"{gu['rose']}/{strict_den} = {_fmt(_share(gu['rose'], strict_den))}; {len(pinned)} falls ended in a pin")
    rep.check(f"{tag} time to rise p90 <= 5 s (per get-up, G1's t_rise)", not rise or _pct(rise, 90) <= 5.0,
              f"p90 {_fmt(_pct(rise, 90), '.2f')} over {len(rise)} get-ups")

    # --- fallen economics, rules, pilots (unchanged definitions) -----------------------------------------------------
    term_sum, term_sum_fallen, term_sum_up = d["term_sum"], d["term_sum_fallen"], d["term_sum_up"]
    fd = _share(acc["dense_fallen"], acc["fallen_frames"])
    ud = _share(acc["dense_up"], acc["upright_frames"])
    gaps = sorted(((float(term_sum_fallen[i]) / max(acc["fallen_frames"], 1) - float(term_sum_up[i])
                    / max(acc["upright_frames"], 1)), k) for i, k in enumerate(terms))
    top = ", ".join(f"{k} {g:+.4f}" for g, k in gaps[::-1][:3])
    rep.check(f"{tag} fallen economics: dense per step fallen <= upright - 0.005 (outcomes and push excluded)",
              fd is None or ud is None or fd <= ud - 0.005,
              f"fallen {fd} ({acc['fallen_frames']:.0f} frames), upright {ud}; largest fallen-upright: {top}")
    if len(d["fallen_samples"]) >= 40:
        pen, jv = np.asarray(d["fallen_samples"]).T
        lo_q, hi_q = np.percentile(jv, 25), np.percentile(jv, 75)
        diff = float(pen[jv <= lo_q].mean() - pen[jv >= hi_q].mean())
        rep.check(f"{tag} trying costs no more than lying: penalty gap (still - active quartile) <= 0.01/step",
                  diff <= 0.01, f"{diff:.4f}")
    dec = sum(r["outcome_v2"] in (C.OV_WIN, C.OV_LOSS) for r in counted)
    outcomes = {nm: sum(int(r["outcome_v2"]) == i for r in counted) for i, nm in enumerate(C.OV_NAMES)}
    rep.check(f"{tag} rules: ring-out win, loss, void and draw all observed",
              outcomes["win"] and outcomes["loss"] and outcomes["void"] and (outcomes["draw_stall"]
                                                                            + outcomes["draw_time"]), str(outcomes))
    cont = [r for r in bouts if r["first_fall"] >= 0 and r["bout_step"] - r["first_fall"] >= 100]
    rep.check(f"{tag} some bout continues >= 2 s after a fall", bool(cont), f"{len(cont)} bouts")
    wins = [r for r in counted if int(r["outcome_v2"]) == C.OV_WIN]
    bad_credit = [r for r in wins if not ((r["contact_ever"] > 0.5 and r["steps_since_contact"]
                                           < C.CONTACT_CREDIT_STEPS) or (r["steps_since_close"] < C.CLOSE_WINDOW_STEPS
                                                                         and r["close_armed"] > 0.5))]
    rep.check(f"{tag} every credited win had contact < 2 s or an armed close pass", not bad_credit,
              f"{len(bad_credit)} of {len(wins)}")
    rep.check(f"{tag} pilots: commands within TWIST_LIMITS {C.TWIST_LIMITS}, zero while held or paused (down)",
              acc["cmd_bad"] == 0 and acc["held_cmd_bad"] == 0,
              f"{acc['cmd_bad']:.0f} / {acc['held_cmd_bad']:.0f} bad env-steps")
    rep.check(f"{tag} learner head-yaw command 0 while its command is paused", acc["paused_head_bad"] == 0,
              f"{acc['paused_head_bad']:.0f} bad env-steps")
    rep.info(f"{tag} learner command paused (down)", f"{_fmt(_share(acc['paused_live'], acc['live']))} of live steps "
             f"({acc['paused_live']:.0f} of {acc['live']:.0f})")
    rep.check(f"{tag} opponent twist_opp within TWIST_LIMITS (styles, edge guard)", acc["opp_cmd_bad"] == 0,
              f"{acc['opp_cmd_bad']:.0f} bad env-steps")
    vy_share = _share(acc["vy_live"], acc["live_unpaused"])
    rep.check(f"{tag} sidestep and retreat triggers fire; |cmd vy| > 0 on >= 5 % of unpaused live steps",
              acc["dodge_side"] > 0 and acc["dodge_back"] > 0 and vy_share is not None and vy_share >= 0.05,
              f"side {acc['dodge_side']:.0f}, back {acc['dodge_back']:.0f}, vy share {_fmt(vy_share)} "
              f"({acc['vy_live']:.0f} of {acc['live_unpaused']:.0f})")
    rate_b = acc["burst_starts"] / max(2 * acc["steps"] * args.envs, 1) / C.CTRL_DT
    rep.check(f"{tag} camera bursts at 0.05 Hz +- 50 %; columns 61-70 finite",
              0.5 * C.BURST_RATE_HZ <= rate_b <= 1.5 * C.BURST_RATE_HZ and acc["col_bad"] == 0, f"{rate_b:.4f} Hz")

    # --- F8: camera ----------------------------------------------------------------------------------------------------
    tv_vs = _share(pa["tv_vs_num"], pa["tv_vs_den"])
    tv_all = _share(pa["tv_all_num"], pa["tv_all_den"])
    rep.info(f"{tag} track valid (summed valid / summed live)", f"overall {_fmt(tv_all)}; VelStand-bodied opponents "
             f"(scripted + recent), learner released and not paused {_fmt(tv_vs)}; per group "
             + ", ".join(f"{g} {_fmt(_share(v, l))}" for g, (v, l) in pa["tv_group"].items() if l) + "; learner "
             f"paused on {_fmt(_share(acc['paused_live'], acc['live']))} of live steps")
    side = side_on_acquisition([r for r in bouts if int(r["scenario"]) == C.SCEN_SIDE_ON and r["bench_entry"] < 0])
    side8 = side_on_acquisition([r for r in bouts if int(r["scenario"]) == C.SCEN_SIDE_ON and r["bench_entry"] < 0],
                                within=S1_SIDE_ACQ8_STEPS)
    rep.info(f"{tag} side-on acquisition (windows from the learner's release)", f"within 5 s, no contact and no "
             f"fall before it: {_fmt(side['rate'])} ({side['acquired']}/{side['population']}); unconditional "
             f"{_fmt(side['unconditional'])} over {side['rows']} side-on bouts; within 8 s {_fmt(side8['rate'])} "
             f"({side8['acquired']}/{side8['population']})")
    if run == "det":
        std_ = [r for r in bouts if int(r["scenario"]) == C.SCEN_STD and r["bench_entry"] < 0
                and (r["open"] < 0.5 or r["bout_step"] > C.SETTLE_STEPS + 250 or r["first_contact_step"] >= 0)]
        fc = [0 <= r["first_contact_step"] <= C.SETTLE_STEPS + 250 for r in std_]
        dec_share = _share(dec, len(counted))
        checks = {"decided >= 10 %": (dec_share is not None and dec_share >= 0.10, f"{_fmt(dec_share)}"),
                  "first contact within 5 s in >= 70 % of standard starts": (
                      bool(fc) and np.mean(fc) >= 0.70, f"{_fmt(float(np.mean(fc)) if fc else None)} of {len(fc)}"),
                  "track valid >= 60 % vs VelStand-bodied opponents (learner released, not paused)": (
                      tv_vs is not None and tv_vs >= S1_TRACK_VALID_MIN, f"{_fmt(tv_vs)} (overall {_fmt(tv_all)})"),
                  "side-on acquire within 5 s of release >= 80 % (no contact or fall before it; acquired, or "
                  "lasted to release + 5 s)": (
                      side["rate"] is not None and side["rate"] >= S1_SIDE_ACQ_MIN,
                      f"{_fmt(side['rate'])} ({side['acquired']}/{side['population']})")}
        for nm, (ok_, detail) in checks.items():
            rep.check(f"{tag} game-breaking at it 0: {nm}", ok_, detail)

    # --- F9: measurements for the [s1] constants -------------------------------------------------------------------
    h = pa["hist"]
    lo_v, hi_v, _ = S1_VEL_HIST
    walk = {"p98_vy": hist_quantile(h["walk_vy"], lo_v, hi_v, 0.98), "p2_vx": hist_quantile(h["walk_vx"], lo_v, hi_v,
                                                                                               0.02),
            "fp_vy": _share(pa["walk_fp_vy"], pa["walk_n"]), "fp_vx": _share(pa["walk_fp_vx"], pa["walk_n"]),
            "n": pa["walk_n"]}
    settled = {"p98_vy": hist_quantile(h["settled_vy"], lo_v, hi_v, 0.98),
               "p2_vx": hist_quantile(h["settled_vx"], lo_v, hi_v, 0.02),
               "fp_vy": _share(pa["settled_fp_vy"], pa["settled_n"]),
               "fp_vx": _share(pa["settled_fp_vx"], pa["settled_n"]), "n": pa["settled_n"]}
    # plan 9.3 lists this under "Measured ... (INFO, for WP9 to apply)": never a gate. One run's tail is a few
    # envs' drift (verdict 17: 0-10 % per 64-env seed at one threshold over this 1300-step window); pool seeds
    # before changing the constants
    rep.info(f"{tag} SIDESTEP_VY_MPS {C.SIDESTEP_VY_MPS} / BACKING_VX_MPS {C.BACKING_VX_MPS}: false positives on the "
             f"stats' straight-walk frames (target <= {100 * S1_WALK_FP_TARGET:.0f} %; a measurement, pool seeds "
             f"before changing them{'' if sigma == 0 else '; a stochastic learner'})",
             f"vy {_fmt(walk['fp_vy'])}, vx {_fmt(walk['fp_vx'])} over {walk['n']:.0f} frames (p98 |vy_ema| "
             f"{_fmt(walk['p98_vy'])}, p2 vx_ema {_fmt(walk['p2_vx'])}); settled (>= 1 s from a pause, dodge, release, "
             f"not-up step): vy {_fmt(settled['fp_vy'])}, vx {_fmt(settled['fp_vx'])} over {settled['n']:.0f} "
             f"(p98 {_fmt(settled['p98_vy'])}, p2 {_fmt(settled['p2_vx'])})")
    ok_rows = [r for r in bouts if r["gap_fc"] > 0 and r["still"] < 0.5 and r["bench_entry"] < 0
               and int(r["group"]) < C.NUM_SAMPLED_GROUPS]
    gaps_fc = [r["gap_fc"] for r in bouts if r["gap_fc"] > 0]
    appr = [r["appr_fc"] for r in ok_rows]
    nm_w, nm_n = group_weighted_quantile(appr, [int(r["group"]) for r in ok_rows], C.GROUP_PROBS, 0.25)
    per_grp = {C.GROUP_NAMES[g]: _pct([r["appr_fc"] for r in ok_rows if int(r["group"]) == g], 25)
               for g in range(C.NUM_SAMPLED_GROUPS)}
    rep.info(f"{tag} NEAR_MISS_CLOSING_MPS: approach p25 before first contacts, GROUP_PROBS-weighted",
             f"{_fmt(nm_w)} (constant {C.NEAR_MISS_CLOSING_MPS}); raw {_fmt(_pct(appr, 25))}; per group "
             f"{ {k: (round(v, 3) if v is not None else None) for k, v in per_grp.items()} } over "
             f"{ {C.GROUP_NAMES[g]: c for g, c in nm_n.items()} } first contacts")

    # --- W rule: a floor ------------------------------------------------------------------------------------------------
    nl = max(acc["live"], 1)
    col_sum, col_sq = d["col_sum"], d["col_sq"]
    mean = (col_sum / nl).tolist()
    std = ((col_sq / nl - (col_sum / nl) ** 2).clamp(min=0).sqrt()).tolist()
    dense_pos_terms = [i for i, k in enumerate(terms) if k not in ("win", "loss", "draw")
                       and env.reward_manager.get_term_cfg(k).weight > 0]
    dense_pos = float(term_sum_up[dense_pos_terms].sum()) / max(acc["upright_frames"], 1)
    w = w_outcome_rule(dense_pos)
    net, net_f = w["net_per_event"], w["net_per_event_at_floor"]
    rep.check(f"{tag} W_WIN_V2 >= the outcome-weight floor (3 x dense_pos / (1 - gamma) / CTRL_DT, rounded up to "
              f"{S1_W_ROUND:g})", w["ok"],
              f"floor {w['raw']:.0f} (rounded up {w['floor']:.0f}), current W_WIN_V2 {w['w']:.0f}, margin "
              f"{_fmt(None if w['margin'] is None else 100 * w['margin'], '.0f')} %; per event (dense continuation "
              f"{w['continuation']:.2f} forgone): win {net['win']:+.1f}, loss {net['loss']:+.1f}, draw "
              f"{net['draw']:+.1f} (at the floor: {net_f['win']:+.1f} / {net_f['loss']:+.1f})")
    if w["above_clamp"]:
        rep.info(f"{tag} D4", f"the ratio rule asks for W_WIN_V2 {w['raw']:.0f} > {C.W_OUTCOME_CLAMP[1]:.0f}: decision "
                 "D4 for the user")
    rep.info(f"{tag} value table at W_WIN_V2 {w['w']:.0f}", json.dumps(
        {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in w["value_table"].items()}))
    rows_for = bouts
    measured = {
        "PERCEPT_V2_NORM_MEAN": [round(x, 4) for x in mean], "PERCEPT_V2_NORM_STD": [round(max(x, 1e-3), 4)
                                                                                  for x in std],
        "gap_first_contact_p10_p50": [_pct(gaps_fc, 10), _pct(gaps_fc, 50)],
        "NEAR_MISS_D_M": max((_pct(gaps_fc, 10) or 0.10) + 0.02, 0.12),
        "NEAR_MISS_CLOSING_MPS (approach p25, GROUP_PROBS-weighted)": nm_w,
        "approach_p25_raw": _pct(appr, 25), "approach_p25_per_group": per_grp,
        "SIDESTEP_VY_MPS (p98 |vy_ema| straight walks, stats frames)": walk["p98_vy"],
        "BACKING_VX_MPS (p2 vx_ema straight walks, stats frames)": walk["p2_vx"],
        "straight_walk": walk, "straight_walk_settled": settled,
        "false_raw_fallen_share_unlatched": _share(acc["false_fallen"], acc["not_latched"]),
        "upright_z_p1_p50": [_pct(d["upright_z"], 1), _pct(d["upright_z"], 50)],
        "vmax_p99.9": _pct([r["vmax"] for r in ended], 99.9), "wmax_p99.9": _pct([r["wmax"] for r in ended], 99.9),
        "zmin_p0.1": _pct([r["zmin"] for r in ended], 0.1), "zmax_p99.9": _pct([r["zmax"] for r in ended], 99.9),
        "reward_per_step": {k: float(term_sum[i]) / max(acc["steps"] * args.envs, 1) for i, k in enumerate(terms)},
        "reward_per_step_fallen": {k: float(term_sum_fallen[i]) / max(acc["fallen_frames"], 1)
                                   for i, k in enumerate(terms)},
        "reward_per_step_upright": {k: float(term_sum_up[i]) / max(acc["upright_frames"], 1)
                                    for i, k in enumerate(terms)},
        "dense_pos_per_step": dense_pos, "W_WIN_V2 floor (rounded up, clamped)": w["floor"],
        "W_WIN_V2 rule raw": w["raw"], "W_WIN_V2": w["w"], "W_WIN_V2 margin": w["margin"],
        "net_per_event": net, "net_per_event_at_floor": net_f, "dense_continuation": w["continuation"],
        "value_table": w["value_table"], "s_per_step": d["wall"] / max(acc["steps"], 1),
        "outcomes": outcomes, "bouts": len(ended), "open_bouts": len(rows_for) - len(ended), "bout_starts": nst,
        "learner_getup_g1_censored": {k: v for k, v in gu.items() if k != "failed"}, "unrisen_causes": causes,
        "takeovers": {"starts": tk, "latch_rising": rising, "handbacks": hb, "open_long": long_,
                      "open_short": short, "retake_1s": rt, "retake_clean": cl},
        "v1_gate": {"live": pa["v1_live"], "takeover_steps": pa["v1_takeover"], "zonly_steps": pa["v1_zonly_steps"],
                    "latch_rising": pa["v1_latch_rising"], "zonly_rising": pa["v1_zonly_rising"]},
        "track_valid": {"overall": tv_all, "velstand_bodied": tv_vs}, "side_on": side, "side_on_8s": side8,
        "statue_upright": up_share, "early_falls": {"held": len(held_falls), "held_untouched": len(held_un),
                                                    "held_contact": len(held_touched), "jerk": len(jerk),
                                                    "knockdowns": len(knock), "starts": nst,
                                                    "opp_held_untouched": len(opp_un),
                                                    "opp_held_contact": len(opp_touched),
                                                    "opp_starts": hold["opp_population"]},
        "opp_tilt25_ok": float(np.mean(t25o)) if t25o else None,
        "draws": {"group_scenario": d["draw_gs"], "style": d["draw_style"], "mode": d["draw_mode"]},
    }
    rep.info(f"{tag} measured", json.dumps({k: measured[k] for k in (
        "PERCEPT_V2_NORM_MEAN", "PERCEPT_V2_NORM_STD", "NEAR_MISS_D_M",
        "NEAR_MISS_CLOSING_MPS (approach p25, GROUP_PROBS-weighted)",
        "SIDESTEP_VY_MPS (p98 |vy_ema| straight walks, stats frames)",
        "BACKING_VX_MPS (p2 vx_ema straight walks, stats frames)", "W_WIN_V2 rule raw", "s_per_step")}, default=str))
    return measured


def _sep_ok(scenario: int, sep: float, tol: float = 0.02) -> bool:
    """The trunk gap at bout_step 1 inside its scenario's sampled range (spawn.py, plan 5.3) +- tol."""
    std = (C.START_SEP_M - C.START_SEP_JITTER_M, C.START_SEP_M + C.START_SEP_JITTER_M)
    lo, hi = {C.SCEN_WIDE: C.WIDE_SEP_M, C.SCEN_SIDE_ON: C.SIDE_SEP_M, C.SCEN_BACK_EDGE: C.EDGE_OPP_SEP_M}.get(scenario,
                                                                                                         std)
    return lo - tol <= sep <= hi + tol


def _g1_relative(rep: Report, tag: str, name: str, ups: float, falls: float, ref: Optional[float],
                 family: str) -> None:
    """One get-up rate relative to G1's: a PASS/FAIL line, or a FAIL when G1's JSON lacks the family, or an INFO when
    this run had no fall to rate (never a silent skip)."""
    if ref is None:
        rep.check(f"{tag} {name}", False, f"G1's JSON has no value for the {family} family (rerun G1 with it)")
    elif not falls:
        rep.info(f"{tag} {name}", f"not applicable: no fall in this run (G1 {ref:.3f})")
    else:
        rep.check(f"{tag} {name}", ups / falls >= ref - 0.10, f"{ups / falls:.3f} vs G1 {ref:.3f}")


G1_SKIPPED = ("learner get-up >= G1 - 10 points", "opponent get-up >= G1 push falls - 10 points")


def _g1_reference(args, rep: Report, opts: Mapping[str, object],
                  search_dir: Optional[Path] = None) -> Tuple[bool, Optional[dict]]:
    """G1's get-up rates for s1's relative checks (smoke_getup g1 JSON: variants[V].verdict.checks values): "push" =
    push falls at sigma 0, "sigma0.3" / "sigma0.5" / "sigma0.35" = the action-noise families; "push_t_rise_p90" =
    the push falls' t_rise p90 (s), for s1's contact-free rise INFO line. From --g1-json, else
    the newest <this tree>/logs/getup_gate/g1_*.json (`search_dir`). smoke_getup writes into the tree it ran from, so
    a G1 run in another checkout (the gate tree) needs --g1-json <that tree>/logs/getup_gate/g1_<stamp>.json.

    Returns (ok, ref). ok False means a FAIL line was printed and s1 must not start: no reference (and no --no-g1),
    an unreadable file, a JSON without `cmd_pause: true` (G1 ran without the learner's command pause, which the run
    has since the G1 calibration: the first G1 run's JSON predates it), a JSON without `floor_half_extent_m` >=
    G1_FLOOR_HALF_EXTENT_M (G1 ran on v1's 1.5 m floor, which its walkers left), a --g1-variant G1 did not run or did not
    pass (the gating rules, getup_gate.gate_verdict), a variant other than A when A passed (G1's decision keeps A
    then), the env's collision/solver (`opts`, env.env_options()) other than that variant's, or V2_MAX_ACTION_STD
    other than G1's pick. --no-g1 returns (True, None) with an INFO naming the skipped checks."""
    if getattr(args, "no_g1", False):
        rep.info("G1 reference", f"--no-g1: s1 skips {list(G1_SKIPPED)}")
        return True, None
    name = "G1 reference for the relative get-up checks"
    search = Path(search_dir) if search_dir is not None else ROOT / "logs" / "getup_gate"
    path = Path(args.g1_json).expanduser() if args.g1_json else None
    if path is None:
        found = sorted(search.glob("g1_*.json"))
        path = found[-1] if found else None
    if path is None:
        rep.check(name, False, f"no --g1-json and no {search}/g1_*.json. G1 writes its JSON into the tree it ran from: "
                  "pass --g1-json <that tree>/logs/getup_gate/g1_<stamp>.json, or --no-g1 to run without "
                  f"{list(G1_SKIPPED)}")
        return False, None
    try:
        data = json.loads(path.read_text())
        variants = data["variants"]
    except Exception as e:  # noqa: BLE001
        rep.check(name, False, f"{path} unreadable ({type(e).__name__}: {e})")
        return False, None
    if data.get("cmd_pause") is not True:
        rep.check(name, False, f"{path} has no cmd_pause true: G1 ran without the learner's command pause while down "
                  "(the first G1 run predates it), but the run pauses the learner's command, so its get-up rates "
                  "are not this run's reference. Re-run G1 with the pause: scripts/smoke_getup.py g1 --variants A")
        return False, None
    floor = data.get("floor_half_extent_m")
    if not isinstance(floor, (int, float)) or float(floor) < C.G1_FLOOR_HALF_EXTENT_M - 1e-6:
        rep.check(name, False, f"{path} ran on a floor of half extent {floor} m (need >= {C.G1_FLOOR_HALF_EXTENT_M}): "
                  "on v1's 1.5 m floor the walkers leave it and fall into the void, so its walking falls and rises "
                  "are artifacts (G1 review). Re-run G1 from this tree: scripts/smoke_getup.py g1 --variants A")
        return False, None
    v = str(args.g1_variant).strip().upper()
    if v not in variants:
        rep.check(name, False, f"{path}: G1 did not run variant {v} (it ran {sorted(variants)}); pass --g1-variant")
        return False, None
    var = variants[v]
    verdict = var.get("verdict") or {}
    if verdict.get("passed") is not True:
        rep.check(name, False, f"{path}: variant {v} did not pass G1 (decision: {data.get('decision')})")
        return False, None
    a_passed = (variants.get("A", {}).get("verdict") or {}).get("passed") is True
    if a_passed and v != "A":
        rep.check(name, False, f"{path}: A passed, so G1's decision keeps A (groundcontact, 10/20); --g1-variant {v} "
                  "compares with a variant the run will not use")
        return False, None
    want = (str(var.get("collision")), tuple(int(x) for x in (var.get("solver") or ())))
    have = (str(opts.get("collision")), tuple(int(x) for x in (opts.get("solver") or ())))
    if want != have:
        rep.check(name, False, f"G1 variant {v} is {want[0]} {want[1][0]}/{want[1][1]} but this env builds {have[0]} "
                  f"{have[1][0]}/{have[1][1]}: set {C.ENV_COLLISION} / {C.ENV_SOLVER} (or --g1-variant)")
        return False, None
    std = verdict.get("max_action_std")
    if std is not None and abs(float(std) - C.V2_MAX_ACTION_STD) > 1e-9:
        rep.check(name, False, f"G1 picked max action std {std}, constants say V2_MAX_ACTION_STD "
                  f"{C.V2_MAX_ACTION_STD}: write the [g1] constant first")
        return False, None
    checks = {c["name"]: c.get("value") for c in verdict.get("checks", [])}

    def find(prefix: str) -> Optional[float]:
        return next((float(x) for k, x in checks.items() if k.startswith(prefix) and x is not None), None)

    ref = {"push": find("rise: push falls"), "sigma0.3": find("rise: sigma 0.3"),
           "sigma0.5": find("sigma 0.5 rise"), "sigma0.35": find("sigma 0.35 rise"),
           "push_t_rise_p90": find("push falls t_rec p90")}
    rep.check(name, True, f"{path} variant {v} ({want[0]} {want[1][0]}/{want[1][1]}, std {std}): {ref}")
    return True, ref


# --- s2b ----------------------------------------------------------------------------------------------------------


def s2b(args, rep: Report) -> None:
    """G2b (plan 9.3): eval_v2 --init over the R4/aware1 eras; HOF_R4_IT / HOF_AWARE_IT = the entry the VelStand init
    scores lowest against (ties -> the later iteration). R4 it250 is reported for reference."""
    if not _cuda(rep, args, S4_NEED_GB + 2.0, args.eval_envs):
        return
    smoke = _smoke_dir("s2b")
    out = smoke / "eval"   # eval_v2 refuses a non-empty --out; the log lives beside it
    cmd = [sys.executable, "-I", str(HERE_ROOT / "scripts" / "eval_v2.py"), "--init", "--entries", args.entries,
           "--bouts-per-entry", str(args.bouts_per_entry), "--num-envs", str(args.eval_envs), "--out", str(out),
           "--replay-envs", "0-15", "--device", args.device] + (["--force-gpu"] if args.force_gpu else [])
    rc, _ = V1._stream(cmd, _child_env(), smoke / "eval.log", TIMEOUT_S)
    if not rep.check("eval_v2 --init exits 0", rc == 0, f"rc {rc}"):
        return
    bench = json.loads((out / "bench.json").read_text())
    rep.check("bench.json complete", bench.get("complete") is True, f"steps {bench.get('steps')}")
    picks = {}
    for tag in ("r4", "aware1"):
        rows = [(e["score"], int(name.split("_it")[1]), name) for name, e in bench["entries"].items()
                if name.startswith(f"{tag}_it") and e.get("score") is not None and not e.get("na")
                and not (tag == "r4" and int(name.split("_it")[1]) == C.BENCH_PUSHER_IT)]   # reference only
        if rows:
            score, it, name = min(rows, key=lambda r: (r[0], -r[1]))
            picks[tag] = it
            rep.info(f"{tag} entries (init's score)", ", ".join(f"{n} {s:.3f}" for s, _, n in sorted(rows,
                                                                                                   key=lambda r: r[1])))
    rep.check("HOF picks found for r4 and aware1", set(picks) == {"r4", "aware1"},
              f"HOF_R4_IT = {picks.get('r4')}, HOF_AWARE_IT = {picks.get('aware1')} (write them in constants.py, "
              f"then run s0 again)")


# --- s3 / s3b (training subprocesses) -------------------------------------------------------------------------------


def _scalars(run_dir: Path) -> Dict[str, Dict[int, float]]:
    """tag -> {step: value} from the run's TensorBoard event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out: Dict[str, Dict[int, float]] = {}
    for f in sorted(run_dir.glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            out.setdefault(tag, {}).update({int(e.step): float(e.value) for e in acc.Scalars(tag)})
    return out


def _actor(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def _train(args, extra_env: Dict[str, str], train_args: List[str], log: Path) -> tuple:
    cmd = [sys.executable, "-I", str(HERE_ROOT / "scripts" / "train_sumo_v2.py"), C.V2_TASK_ID] + train_args
    if str(args.device).startswith("cpu"):
        return V1._stream(cmd, _child_env(extra_env, cpu=True), log, TIMEOUT_S)
    return V1._stream(cmd, _child_env(extra_env), log, TIMEOUT_S)


def _check_saves(rep, tag, run: Path, saves: List[int]) -> None:
    models = [run / f"model_{i}.pt" for i in saves]
    pools = [run / "pool" / C.MANIFEST_FMT.format(it=i) for i in saves]
    rep.check(f"{tag} model_N.pt and pool/pool_itN.json for N in {saves}", all(p.is_file() for p in models + pools),
              f"missing {[p.name for p in models + pools if not p.is_file()]}")
    order = [p.name for p, m in zip(pools, models) if p.is_file() and m.is_file()
             and p.stat().st_mtime > m.stat().st_mtime]
    rep.check(f"{tag} every manifest written before its model (mtime)", not order, str(order))


def s3(args, rep: Report) -> None:
    """G3 (plan 9.3) with WP8's adjustments: 31 iterations (so model_30.pt exists), 4 bench envs per entry and 5 s
    bouts in the smoke (so 10-iteration bench windows hold decided bouts); then a 4-it resume from model_30."""
    if not _cuda(rep, args, S3_NEED_GB, args.envs or S3_ENVS):
        return
    from duck_sumo.v2 import replay_format as rf

    envs = args.envs or S3_ENVS
    iters = args.iters or S3_ITERS
    log_root = ROOT / "logs" / "rsl_rl" / C.V2_EXPERIMENT_NAME
    smoke = _smoke_dir("s3")
    base = ["--env.scene.num-envs", str(envs), "--agent.save-interval", str(S3_SAVE),
            "--env.episode-length-s", str(args.episode_s or S3_EPISODE_S)]
    before = {p.name for p in log_root.iterdir()} if log_root.is_dir() else set()
    rc, out = _train(args, S3_ENV, base + ["--agent.max-iterations", str(iters), "--agent.run-name", "s3"],
                     smoke / "train.log")
    rep.check("s3 train exits 0", rc == 0, f"rc {rc}")
    run = V1._new_run(log_root, before, "s3")
    if not rep.check("s3 run dir", run is not None, str(run)):
        return
    last = iters - 1
    saves = sorted({*range(0, iters, S3_SAVE), last})
    _check_saves(rep, "s3", run, saves)
    rep.check("selfplay_table.json", (run / "selfplay_table.json").is_file())
    with rep.guard("s3 actor frozen through it 24"):
        ck = {i: _actor(run / f"model_{i}.pt")["actor_state_dict"] for i in saves}
        keys = [k for k in ck[0] if k.startswith("mlp.")]
        same = [i for i in saves if i < 25 and all(bool((ck[i][k] == ck[0][k]).all()) for k in keys)]
        moved = [i for i in saves if i >= 25 and any(bool((ck[i][k] != ck[0][k]).any()) for k in keys)]
        rep.check("actor MLP identical in model_0/10/20, different from it 25 on", same == [i for i in saves if i < 25]
                  and moved == [i for i in saves if i >= 25], f"same {same}, moved {moved}")
        stds = {i: float(ck[i]["distribution.std_param"].max()) for i in saves if "distribution.std_param" in ck[i]}
        rep.check(f"std <= {C.V2_MAX_ACTION_STD} at every save", all(v <= C.V2_MAX_ACTION_STD + 1e-6 for v in
                                                                      stds.values()), str(stds))
    with rep.guard("s3 TensorBoard"):
        sc = _scalars(run)
        fr, sk = sc.get("Loss/getup_bc_frozen", {}), sc.get("Loss/getup_bc_skipped", {})
        early = all(fr.get(i) == 1.0 and sk.get(i) == 1.0 for i in range(min(25, iters)))
        late = [i for i in range(25, iters) if fr.get(i) == 0.0]
        ran = [i for i in range(25, iters) if sk.get(i) == 0.0 and math.isfinite(sc.get("Loss/getup_bc", {}).get(
            i, math.nan)) and math.isfinite(sc.get("Loss/bc_upright_delta", {}).get(i, math.nan))]
        rep.check("getup_bc_frozen/skipped = 1 before it 25, frozen 0 after, one real BC step", early and late == list(
            range(25, iters)) and bool(ran), f"BC ran at {ran}" if ran else
            "no BC step: repeat with SUMO_V2_PRONE_PROB=0.2 (plan 9.3)")
        sp = [t for t in sc if t.startswith("SelfPlay/")]
        rep.check("100-120 SelfPlay/* keys in TensorBoard", 100 <= len(sp) <= 120, f"{len(sp)}")
        bench_tags = [t for t in sc if t.startswith("Bench/")]
        rep.check("Bench/* scalars exist", bool(bench_tags), str(bench_tags[:10]))
    with rep.guard("s3 bench rows and promotion"):
        log = run / C.BENCH_LOG
        rows = [json.loads(ln) for ln in log.read_text().splitlines()] if log.is_file() else []
        want_its = [i for i in saves if i > 0 and i % 10 == 0]
        rep.check("bench.jsonl rows at it 10, 20, 30", bool(want_its) and [r["it"] for r in rows] == want_its,
                  str([r["it"] for r in rows]))
        manifest = json.loads((run / "pool" / C.MANIFEST_FMT.format(it=last)).read_text())
        promoted = any(r.get("promoted") for r in rows)
        best = manifest.get("runner", {}).get("run_best") or {}
        rep.check("at least one run-best promotion; slot 4/5 in the manifest", promoted and best.get("slot") in
                  C.SLOTS_RUN_BEST, f"promoted {[r['it'] for r in rows if r.get('promoted')]}, run_best {best}")
    pushes = re.findall(r"\[sumo v2\] it (\d+): learner -> slot (\d+); (history -> \[[^\]]*\]|no rotation)", out)
    rot = {int(i) for i, _, h in pushes if h.startswith("history")}
    rep.check("a push at every save, a rotation at every save after 0", {int(i) for i, _, _ in pushes} >= set(saves)
              and rot >= {i for i in saves if i > 0}, str(pushes))
    rep.info("straggler note", "save interval 10 < 50: the runner says so" if "outpace the drain" in out else
             "no straggler line seen")
    rd = run / C.REPLAY_DIRNAME
    idx = rf.read_index(rd) if rd.is_dir() else []
    readable = all(rf.read_bout(rd / e["file"]).num_frames > 1 for e in idx)
    rep.check("replay/model.mjb.gz, meta.json, index.json and >= 5 readable bouts",
              all((rd / f).is_file() for f in ("model.mjb.gz", "meta.json", "index.json")) and len(idx) >= 5
              and readable, f"{len(idx)} bouts")
    # --- resume ---------------------------------------------------------------------------------------------------
    before = {p.name for p in log_root.iterdir()}
    rc, out = _train(args, S3_ENV, base + ["--agent.max-iterations", str(S3_RESUME_ITERS), "--agent.run-name",
                                           "s3_resume", "--agent.resume", "True", "--agent.load-run",
                                           f"{re.escape(run.name)}$", "--agent.load-checkpoint",
                                           rf"model_{last}\.pt$"], smoke / "resume.log")
    rep.check("resume exits 0", rc == 0, f"rc {rc}")
    res = V1._new_run(log_root, before, "s3_resume")
    if not rep.check("resume run dir", res is not None, str(res)):
        return
    _check_saves(rep, "resume", res, [last, last + S3_RESUME_ITERS - 1])
    rep.check("resume printed the league restore", "[sumo v2] league <-" in out)
    with rep.guard("resume league names and BC state"):
        old = json.loads((run / "pool" / C.MANIFEST_FMT.format(it=last)).read_text())
        new = json.loads((res / "pool" / C.MANIFEST_FMT.format(it=last)).read_text())
        names = lambda m: [s.get("name") for s in m.get("slots", [])]  # noqa: E731
        rep.check("resume restored the league (slot names of the re-saved manifest equal)",
                  names(old) == names(new) and bool(names(old)), f"{len(names(old))} slots")
        ck = _actor(res / f"model_{last}.pt")
        state = (ck.get("getup_optimizer_state_dict") or {}).get("state", {})
        rep.check("resume: a non-empty BC optimizer state saved again", bool(state), f"{len(state)} param states")


def s3b(args, rep: Report) -> None:
    """G3b (plan 9.3): 256 envs x 65 its (25 frozen + 40 with BC), prone spawns and pushes, forced BC; probes on
    model_20 and model_65 (smoke_getup.py probe); a 3-it resume."""
    envs = args.envs or S3B_ENVS
    if not _cuda(rep, args, S3B_NEED_GB, envs):
        return
    iters = args.iters or S3B_ITERS
    log_root = ROOT / "logs" / "rsl_rl" / C.V2_EXPERIMENT_NAME
    smoke = _smoke_dir("s3b")
    base = ["--env.scene.num-envs", str(envs), "--agent.save-interval", str(S3B_SAVE)]
    before = {p.name for p in log_root.iterdir()} if log_root.is_dir() else set()
    rc, _ = _train(args, S3B_ENV, base + ["--agent.max-iterations", str(iters), "--agent.run-name", "s3b"],
                   smoke / "train.log")
    rep.check("s3b train exits 0", rc == 0, f"rc {rc}")
    run = V1._new_run(log_root, before, "s3b")
    if not rep.check("s3b run dir", run is not None, str(run)):
        return
    last = iters - 1
    sc = _scalars(run)
    sk, delta = sc.get("Loss/getup_bc_skipped", {}), sc.get("Loss/bc_upright_delta", {})
    post = [i for i in range(25, iters)]
    ran = [i for i in post if sk.get(i) == 0.0]
    rep.check("BC ran on >= 35 of the 40 post-freeze its", len(ran) >= min(35, len(post) - 5), f"{len(ran)}")
    deltas = [delta[i] for i in post if i in delta]
    rep.check(f"Loss/bc_upright_delta <= BC_UPRIGHT_DELTA_MAX ({C.BC_UPRIGHT_DELTA_MAX}) on every it",
              bool(deltas) and max(deltas) <= C.BC_UPRIGHT_DELTA_MAX, f"max {max(deltas) if deltas else None}, "
              f"p99 {_pct(deltas, 99)} (the bound's new value)")
    falls = sc.get("SelfPlay/falls/self_per_bout", {})
    a = [falls[i] for i in range(25, 45) if i in falls]
    b = [falls[i] for i in range(45, iters) if i in falls]
    rep.check("falls/self_per_bout over its 45-65 <= 1.2 x its 25-45", a and b and sum(b) / len(b) <= 1.2 * sum(a)
              / len(a), f"{sum(a) / len(a) if a else None} -> {sum(b) / len(b) if b else None}")
    probes = {}
    for it in (20, last):
        path = smoke / f"probe_it{it}.json"
        cmd = [sys.executable, "-I", str(HERE_ROOT / "scripts" / "smoke_getup.py"), "probe", "--checkpoint",
               str(run / f"model_{it}.pt"), "--out", str(path), "--device", args.device]
        if it == last and (smoke / "probe_it20.json").is_file():
            cmd += ["--baseline", str(smoke / "probe_it20.json")]
        rc, out = V1._stream(cmd, _child_env(cpu=str(args.device).startswith("cpu")), smoke / f"probe_it{it}.log",
                             TIMEOUT_S)
        probes[it] = rc
        rep.check(f"probe model_{it} exits 0 (items 1-2 compare with model_20)", rc == 0, f"rc {rc}")
    before = {p.name for p in log_root.iterdir()}
    rc, _ = _train(args, S3B_ENV, base + ["--agent.max-iterations", str(S3B_RESUME_ITERS), "--agent.run-name",
                                          "s3b_resume", "--agent.resume", "True", "--agent.load-run",
                                          f"{re.escape(run.name)}$", "--agent.load-checkpoint",
                                          rf"model_{last}\.pt$"], smoke / "resume.log")
    res = V1._new_run(log_root, before, "s3b_resume")
    state = {}
    if res is not None and (res / f"model_{last}.pt").is_file():
        state = (_actor(res / f"model_{last}.pt").get("getup_optimizer_state_dict") or {}).get("state", {})
    rep.check("resume: BC optimizer state non-empty and saved again", rc == 0 and bool(state), f"rc {rc}, "
              f"{len(state)} param states")
    rep.info("if a probe check fails", "lower BC_LR to 1e-4 and repeat once (plan 9.3); then the user decides")


# --- perf -------------------------------------------------------------------------------------------------------------


def perf(args, rep: Report) -> None:
    """G4 (plan 9.3): one 2048-env env and runner; PERF_ON_ITERS its with the recorder, then PERF_OFF_ITERS with the
    recorder detached (the in-process equivalent of SUMO_V2_RECORDER=off); memory; pool act and record costs."""
    envs = args.envs or PERF_ENVS
    if not _cuda(rep, args, PERF_NEED_GB, envs):
        return
    import torch
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.recorder_manager import NullRecorderManager
    from mjlab.rl import RslRlVecEnvWrapper

    from duck_sumo.v2 import env as V
    from duck_sumo.v2.runner import SumoRunnerV2

    out = _smoke_dir("perf")
    cfg = V.make_sumo_v2_env_cfg(play=False)
    cfg.scene.num_envs = envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    vec = RslRlVecEnvWrapper(env)
    agent = asdict(V.V2_RL_CFG)
    runner = SumoRunnerV2(vec, agent, log_dir=str(out / "run"), device=args.device)
    times: List[float] = []
    upd = runner.alg.update

    def timed_update():
        r = upd()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time())
        return r

    runner.alg.update = timed_update
    smi = _SmiPeak()
    runner.learn(PERF_ON_ITERS, init_at_random_ep_len=True)
    on = [b - a for a, b in zip(times[1:], times[2:])]
    times.clear()
    env.recorder_manager = NullRecorderManager()   # what SUMO_V2_RECORDER=off builds (manager_based_rl_env.py:338-341)
    env._sumo_replay = None
    runner.learn(PERF_OFF_ITERS, init_at_random_ep_len=False)
    off = [b - a for a, b in zip(times[1:], times[2:])]
    s_on, s_off = (sum(on) / len(on) if on else None), (sum(off) / len(off) if off else None)
    rep.info("s/it", f"recorder on {s_on}, off {s_off} (expected 3-6; run-A budget = 2 x s/it x 2000 + sweep)")
    if s_on and s_off:
        rep.check("replay overhead < 2 % of s/it", (s_on - s_off) / s_off < 0.02,
                  f"{100 * (s_on - s_off) / s_off:.2f} %")
        rep.info("run-A time budget", f"{2 * s_on * C.V2_MAX_ITERATIONS / 3600:.1f} h + the eval sweep (20-40 min)")
    alloc = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    rep.info("memory", f"torch max allocated {alloc:.2f} GiB; nvidia-smi peak of this process {smi.peak_gb():.2f} GB")
    rep.check("memory fits gpu_budget with the Ollama reserve", smi.peak_gb() + V1.OLLAMA_GB <= V1.GPU_LIMIT_GB,
              f"{smi.peak_gb():.1f} + {V1.OLLAMA_GB} vs {V1.GPU_LIMIT_GB} GB (else run A uses 1536 envs)")
    peak = V1._ContactPeak(env)
    opp = env.action_manager.get_term("opponent")
    act = opp.pool.act
    t_act: List[float] = []

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def timed_act(*a, **k):
        sync()
        t = time.time()
        r = act(*a, **k)
        sync()
        t_act.append(time.time() - t)
        return r

    opp.pool.act = timed_act
    policy = runner.get_inference_policy(args.device)
    obs = vec.get_observations()
    with torch.inference_mode():
        for _ in range(50):
            obs, _, _, _ = vec.step(policy(obs))
            if peak.ok:
                peak.update()
    opp.pool.act = act
    rep.info("pool act per step", f"{1000 * sum(t_act) / max(len(t_act), 1):.2f} ms")
    rep.check("contacts < 0.8 nconmax at 2048", (not peak.ok) or peak.peak_world < 0.8 * env.cfg.sim.nconmax,
              f"peak/world {peak.peak_world}, nefc {peak.peak_nefc}" if peak.ok else peak.why)
    smi.stop()
    env.close()


class _SmiPeak:
    """nvidia-smi's used memory of this process, polled every 2 s on a thread (best effort)."""

    def __init__(self):
        self._peak, self._stop = 0.0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        pid = str(os.getpid())
        while not self._stop.wait(2.0):
            with contextlib.suppress(Exception):
                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,"
                                    "nounits"], capture_output=True, text=True, timeout=20).stdout
                for line in q.splitlines():
                    p, mb = (x.strip() for x in line.split(","))
                    if p == pid:
                        self._peak = max(self._peak, float(mb) / 1024.0)

    def peak_gb(self) -> float:
        return self._peak

    def stop(self):
        self._stop.set()


# --- s4 ---------------------------------------------------------------------------------------------------------------


def _viewer(path: Path, port: int, seconds: float, status: Path, extra: List[str]) -> subprocess.Popen:
    cmd = ["timeout", str(int(seconds + 60)), sys.executable, "-I", str(HERE_ROOT / "scripts" / "replay_viewer.py"),
           str(path), "--port", str(port), "--exit-after", str(seconds), "--status-json", str(status)] + extra
    env = _child_env(cpu=True)
    env.pop("_VISER_PORT_OVERRIDE", None)
    return subprocess.Popen(cmd, cwd=HERE_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _http_ok(port: int, tries: int = 40) -> bool:
    import urllib.request

    for _ in range(tries):
        with contextlib.suppress(Exception):
            with urllib.request.urlopen(f"http://localhost:{port}", timeout=3) as r:
                if r.status == 200:
                    return True
        time.sleep(1.0)
    return False


def s4(args, rep: Report) -> None:
    """G5 (plan 9.3): the viewer (CPU) on the G3 run's replay on 8085, the synthetic-bout viewer test, a 64-env eval
    of the G3 checkpoint (GPU, ~2 min) written by the recorder's self-flush, and the side-on pin."""
    from duck_sumo.v2 import replay_format as rf

    log_root = ROOT / "logs" / "rsl_rl" / C.V2_EXPERIMENT_NAME
    runs = sorted(p for p in log_root.glob("*_s3") if (p / C.REPLAY_DIRNAME).is_dir()) if log_root.is_dir() else []
    run = Path(args.run).expanduser() if args.run else (runs[-1] if runs else None)
    if not rep.check("a G3 run with replay/", run is not None and (run / C.REPLAY_DIRNAME).is_dir(), str(run)):
        return
    smoke = _smoke_dir("s4")
    status = smoke / "viewer_run.json"
    proc = _viewer(run, S4_PORT, S4_VIEWER_S, status, [])
    ok = _http_ok(S4_PORT)
    text, _ = proc.communicate(timeout=S4_VIEWER_S + 90)
    rep.check(f"viewer on the G3 run: curl http://localhost:{S4_PORT} -> 200", ok and proc.returncode == 0,
              f"rc {proc.returncode}" + ("" if proc.returncode == 0 else f": {text[-400:]}"))
    if status.is_file():
        s = json.loads(status.read_text())
        rep.check("viewer loaded the run's bouts and played", s.get("entries", 0) > 0 and not s.get("errors"),
                  f"entries {s.get('entries')}, renders {s.get('renders')}")
    t = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                        f"--basetemp={ROOT / '.pytest_tmp'}",
                        str(HERE_ROOT / "tests" / "v2" / "test_replay.py")
                        + "::test_viewer_end_to_end_on_the_real_model"],
                       cwd=HERE_ROOT, capture_output=True, text=True, timeout=600, env=_child_env(cpu=True))
    shutil.rmtree(ROOT / ".pytest_tmp", ignore_errors=True)
    ok, detail = pytest_verdict(t.returncode, t.stdout, expect_passed=1)   # a skip (busy port, no curl) never ran
    rep.check("synthetic bout: FOV, perceived marker, start lines, labels, 500 frames in 10 s +- 5 %", ok, detail)
    if not _cuda(rep, args, S4_NEED_GB, 64):
        return
    ckpt = run / "model_30.pt"
    for scenario in ("", "side_on"):
        out = smoke / f"eval{'_' + scenario if scenario else ''}"
        cmd = [sys.executable, "-I", str(HERE_ROOT / "scripts" / "eval_v2.py"), "--checkpoint", str(ckpt),
               "--bouts-per-entry", "4", "--num-envs", "64", "--out", str(out), "--device", args.device]
        cmd += (["--scenario", scenario] if scenario else []) + (["--force-gpu"] if args.force_gpu else [])
        rc, _ = V1._stream(cmd, _child_env(cpu=str(args.device).startswith("cpu")), out.with_suffix(".log"), 3600)
        tag = f"eval{' --scenario ' + scenario if scenario else ''}"
        if not rep.check(f"{tag} exits 0", rc == 0, f"rc {rc}"):
            continue
        bench = json.loads((out / "bench.json").read_text())
        ents = bench["entries"]
        rep.check(f"{tag}: 8 entries with >= 4 counted bouts", len(ents) == 8 and all(
            (e.get("counted") or 0) >= 4 for e in ents.values() if not e.get("na")),
            str({k: e.get("counted") for k, e in ents.items()}))
        idx = rf.read_index(out / C.REPLAY_DIRNAME)
        bouts = [rf.read_bout(out / C.REPLAY_DIRNAME / e["file"]) for e in idx]
        rep.check(f"{tag}: self-flushed eval bouts, first bouts counted", bool(bouts) and all(
            b.labels.get("source") == "eval" for b in bouts) and any(b.labels.get("first_bout") == 0 for b in bouts),
            f"{len(bouts)} bouts")
        if scenario:
            rep.check("side_on pin: every bout's scenario is side_on (bench envs included)", bool(bouts) and all(
                b.labels.get("scenario_name") == "side_on" for b in bouts))
        else:
            st2 = smoke / "viewer_eval.json"
            p2 = _viewer(out, S4_PORT, 8, st2, ["--no-follow"])
            p2.communicate(timeout=120)
            rep.check("the viewer opens the eval output", p2.returncode == 0 and st2.is_file() and json.loads(
                st2.read_text()).get("entries", 0) > 0)
    rep.info("laptop check (by hand)", f"with the microduck-view tunnel up: curl -sI http://localhost:{S4_PORT} -> 200 "
             "while a viewer runs on the server (the user stops any old viewer holding 8085)")


# =====================================================================================================================


def main(argv=None) -> int:
    check_root("smoke_v2")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("s0", "s1", "s2b", "s3", "s3b", "perf", "s4"))
    p.add_argument("--device", default="cuda:0", help="GPU stages: cuda:0, or cpu for a dry run of the code path")
    p.add_argument("--force-gpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-pytest", action="store_true", help="s0: no pytest run")
    p.add_argument("--skip-golden", action="store_true", help="s0: no dump --import-v2 subprocess")
    p.add_argument("--no-env", action="store_true", help="s0: no real CPU env (no warp kernels)")
    p.add_argument("--envs", type=int, default=0, help="s1/s3/s3b/perf: env count (default per stage)")
    p.add_argument("--steps", type=int, default=S1_STEPS, help="s1: steps per run")
    p.add_argument("--iters", type=int, default=0, help="s3/s3b: training iterations")
    p.add_argument("--episode-s", type=float, default=0.0, help=f"s3: bout length (default {S3_EPISODE_S})")
    p.add_argument("--out", default="", help="s1: JSON output")
    g1 = p.add_mutually_exclusive_group()
    g1.add_argument("--g1-json", default="", help="s1: smoke_getup g1 JSON for the relative get-up checks (default: "
                    "the newest logs/getup_gate/g1_*.json of this tree; G1 run in another tree needs this flag)")
    g1.add_argument("--no-g1", action="store_true", help="s1: run without a G1 reference (skips the two checks "
                    "relative to G1; s1 refuses to start without a reference otherwise)")
    p.add_argument("--g1-variant", default="A", help="s1: the G1 variant this run uses (A unless D1 chose B or C)")
    p.add_argument("--entries", default=S2B_ENTRIES, help="s2b: the checkpoints to rank")
    p.add_argument("--bouts-per-entry", type=int, default=C.EVAL_BOUTS_PER_ENTRY, help="s2b")
    p.add_argument("--eval-envs", type=int, default=512, help="s2b")
    p.add_argument("--run", default="", help="s4: the G3 run dir (default: the newest *_s3 run)")
    args = p.parse_args(argv)
    if args.stage == "s0":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.device = "cpu"
    if args.stage == "s1" and not args.envs:
        args.envs = S1_ENVS
    if args.stage == "s0" or str(args.device).startswith("cpu"):
        _warp_cache()   # CPU kernels into the tree (the GPU stages keep warp's own cache and its CUDA kernels)
    rep = Report()
    {"s0": s0, "s1": s1, "s2b": s2b, "s3": s3, "s3b": s3b, "perf": perf, "s4": s4}[args.stage](args, rep)
    return rep.summary(args.stage)


if __name__ == "__main__":
    sys.exit(main())
