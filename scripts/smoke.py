"""Duck Sumo smoke tests. Run from the repo root on the server:

    cd ~/Developer/microduck_sumo; conda activate duck-sumo; export PYTHONPATH=$PWD
    python scripts/smoke.py s0      # CPU only (forces CUDA_VISIBLE_DEVICES=""): imports, registration,
                                    # env cfg, scene nv, pilot law, load_actor, pool parity
    python scripts/smoke.py s1      # GPU, 16 envs x 300 steps, walker learner vs the pool, no PPO
    python scripts/smoke.py s3      # GPU, train_sumo.py 64 envs x 6 iterations, then a 2-iteration resume

Every check prints one `[PASS]` or `[FAIL]` line with its detail; `[INFO]` lines are measurements,
never failures. The exit code is 0 only when every check passed. s1 and s3 first check the GPU
budget (memory used without Ollama + OLLAMA_GB + the test's need <= GPU_LIMIT_GB, the production
rule); `--force-gpu` skips that refusal.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo import constants as C  # noqa: E402  stdlib only

# --- What the checks expect ------------------------------------------------------------------------
EXPECTED_ACTIONS = ["joint_pos", "opponent"]
EXPECTED_TERMINATIONS = ["referee", "sumo_loss", "sumo_win", "sumo_void", "stall", "time_out", "nan_state",
                         "opponent_nan_state"]
TUG_ONLY = {
    "terminations": ("in_pit", "opponent_in_pit", "fell", "down", "fell_over", "out_of_terrain_bounds"),
    "rewards": ("heading_hold", "marker_ground", "pit_margin_reward", "out", "down"),
    "events": ("reset_string", "push_robot"),
    "critic": ("heading_error", "pit_margin", "string_length", "marker_x"),
    "sensors": ("body_ground_contact",),
}
NEW_SENSORS = ("duck_contact", "learner_body_ground", "opp_body_ground")
NEW_CRITIC = ("sumo_state", "opp_twist", "opp_slot")
WALKER_ACTOR = "microduck_challenges.sock_heist_6m.walker:WalkerActor"
PARITY_TOL = 1e-5

# GPU budget (sumo_build_constraints.md): production Ollama can claim OLLAMA_GB at any moment.
OLLAMA_GB = 15.4
GPU_LIMIT_GB = 23.0
S1_NEED_GB = 1.5
S3_NEED_GB = 2.5

# s1 thresholds (fast design section 13)
GAP_WINDOW_S = 2.0
GAP_SHRINK_M = 0.02      # "shrinks" = at least 2 cm below the env's starting trunk gap
GAP_PASS_FRAC = 0.80
CONTACT_WINDOW_S = 5.0
CONTACT_PASS_FRAC = 0.50

# s3 run shape
S3_ENVS, S3_ITERS, S3_SAVE, S3_RESUME_ITERS = 64, 6, 2, 2


# --- Reporting -------------------------------------------------------------------------------------


class Report:
    """PASS/FAIL lines and the tally behind the exit code."""

    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failed: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        (self.passed if ok else self.failed).append(name)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    @staticmethod
    def info(name: str, detail: str) -> None:
        print(f"[INFO] {name}: {detail}", flush=True)

    @contextlib.contextmanager
    def guard(self, name: str):
        """Run a block; an exception in it is one FAIL named `name` (with the traceback's tail)."""
        try:
            yield
        except Exception as e:  # noqa: BLE001 - every failure must become a FAIL line, not a crash
            tail = "".join(traceback.format_exception(type(e), e, e.__traceback__)[-3:]).strip().replace("\n", " | ")
            self.check(name, False, f"{type(e).__name__}: {e} [{tail[-600:]}]")

    def summary(self, stage: str) -> int:
        n_ok, n_bad = len(self.passed), len(self.failed)
        print(f"\n== smoke {stage}: {n_ok} passed, {n_bad} failed ==", flush=True)
        for name in self.failed:
            print(f"   FAILED: {name}", flush=True)
        return 0 if n_bad == 0 else 1


def _eq(a, b, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


# --- GPU budget ------------------------------------------------------------------------------------


def gpu_budget(rep: Report, need_gb: float, force: bool) -> bool:
    """used (without Ollama's processes) + OLLAMA_GB + need <= GPU_LIMIT_GB, from nvidia-smi."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, check=True).stdout.strip().splitlines()[0]
        used_mb, total_mb = (float(x) for x in q.split(","))
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        ollama_mb = 0.0
        for line in apps.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and "ollama" in parts[1].lower():
                with contextlib.suppress(ValueError):
                    ollama_mb += float(parts[2])
    except Exception as e:  # noqa: BLE001
        return rep.check("GPU budget", force, f"nvidia-smi unreadable ({e!r})" + (" -- forced" if force else
                         "; rerun with --force-gpu to skip this check"))
    other_gb = (used_mb - ollama_mb) / 1024.0
    total = other_gb + OLLAMA_GB + need_gb
    detail = (f"used {used_mb / 1024:.1f} GB of {total_mb / 1024:.1f} (Ollama {ollama_mb / 1024:.1f}); "
              f"{other_gb:.1f} + Ollama reserve {OLLAMA_GB} + need {need_gb} = {total:.1f} GB vs limit {GPU_LIMIT_GB}")
    ok = total <= GPU_LIMIT_GB
    if not ok and force:
        return rep.check("GPU budget", True, detail + " -- OVER, forced")
    return rep.check("GPU budget", ok, detail)


# === S0: CPU ======================================================================================


def s0(args, rep: Report) -> None:
    import importlib

    for mod in ("state", "pilot", "opponent", "referee", "env", "runner", "tasks"):
        with rep.guard(f"import duck_sumo.{mod}"):
            importlib.import_module(f"duck_sumo.{mod}")
            rep.check(f"import duck_sumo.{mod}", True)

    import torch

    rep.info("torch", f"{torch.__version__}, cuda visible: {torch.cuda.is_available()} "
                      f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")

    with rep.guard("task registration"):
        from mjlab.tasks.registry import list_tasks, load_runner_cls

        from duck_sumo.runner import SumoRunner

        tasks = list_tasks()
        for tid in (C.TASK_ID, C.PLAY_TASK_ID):
            rep.check(f"registered {tid}", tid in tasks, f"{len(tasks)} tasks registered")
            if tid in tasks:
                rep.check(f"{tid} runner is SumoRunner", load_runner_cls(tid) is SumoRunner,
                          str(load_runner_cls(tid)))
        # A second import must not raise "already registered".
        import duck_sumo.tasks as t
        importlib.reload(t)
        rep.check("re-import of duck_sumo.tasks is a no-op", True)

    with rep.guard("train env cfg"):
        _check_env_cfg(rep, play=False)
    with rep.guard("play env cfg"):
        _check_env_cfg(rep, play=True)
    with rep.guard("rl cfg"):
        _check_rl_cfg(rep)
    with rep.guard("scene compiles on CPU"):
        _check_scene(rep)
    with rep.guard("pilot law"):
        _check_pilot(rep)
    with rep.guard("load_actor"):
        _check_load_actor(rep)
    with rep.guard("pool parity"):
        _check_pool(rep)
    with rep.guard("runner helpers"):
        _check_runner_helpers(rep)


def _check_env_cfg(rep: Report, play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    from duck_sumo.env import sumo_scene
    from duck_sumo.opponent import SumoOpponentActionCfg
    from duck_sumo.pilot import SumoPilotCommandCfg
    from duck_sumo.referee import SumoReferee

    tag = "play" if play else "train"
    cfg = load_env_cfg(C.TASK_ID, play=play)

    actions = list(cfg.actions)
    rep.check(f"[{tag}] actions == {EXPECTED_ACTIONS}", actions == EXPECTED_ACTIONS, str(actions))
    opp = cfg.actions.get("opponent")
    rep.check(f"[{tag}] opponent action is SumoOpponentActionCfg on twist_opp",
              isinstance(opp, SumoOpponentActionCfg) and opp.twist_command_name == "twist_opp"
              and len(opp.command) == C.COMMAND_DIM, f"{type(opp).__name__}")

    terms = list(cfg.terminations)
    rep.check(f"[{tag}] referee is the first termination", terms[:1] == ["referee"], str(terms))
    rep.check(f"[{tag}] terminations in order", terms == EXPECTED_TERMINATIONS, str(terms))
    ref = cfg.terminations.get("referee")
    if ref is not None:
        rep.check(f"[{tag}] referee term", ref.func is SumoReferee and ref.time_out is False
                  and ref.params.get("log_bouts") is play and ref.params.get("settle_steps") == C.SETTLE_STEPS
                  and _eq(ref.params.get("ring_radius"), C.RING_RADIUS_M),
                  f"log_bouts={ref.params.get('log_bouts')}, settle={ref.params.get('settle_steps')}")
    rep.check(f"[{tag}] outcome terms are not time-outs",
              all(not cfg.terminations[k].time_out for k in ("referee", "sumo_loss", "sumo_win", "sumo_void", "stall")
                  if k in cfg.terminations))

    rep.check(f"[{tag}] dense jacobian", cfg.sim.mujoco.jacobian == "dense", str(cfg.sim.mujoco.jacobian))
    rep.check(f"[{tag}] nconmax/njmax", cfg.sim.nconmax == C.NCONMAX and cfg.sim.njmax == C.NJMAX,
              f"{cfg.sim.nconmax}/{cfg.sim.njmax}")
    rep.check(f"[{tag}] finite horizon", cfg.is_finite_horizon is True, str(cfg.is_finite_horizon))
    want_s = C.PLAY_EPISODE_S if play else C.EPISODE_S
    steps = round(cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation))
    rep.check(f"[{tag}] episode {want_s} s", _eq(cfg.episode_length_s, want_s, 1e-6)
              and steps == C.steps(want_s), f"{cfg.episode_length_s} s = {steps} steps, decimation {cfg.decimation}")
    want_n = C.PLAY_NUM_ENVS if play else C.NUM_ENVS
    rep.check(f"[{tag}] default num_envs {want_n}", cfg.scene.num_envs == want_n, str(cfg.scene.num_envs))
    rep.check(f"[{tag}] spec_fn is sumo_scene", cfg.scene.spec_fn is sumo_scene, str(cfg.scene.spec_fn))

    critic = cfg.observations["critic"].terms
    sensors = [s.name for s in cfg.scene.sensors]
    present = {
        "terminations": [k for k in TUG_ONLY["terminations"] if k in cfg.terminations],
        "rewards": [k for k in TUG_ONLY["rewards"] if k in cfg.rewards],
        "events": [k for k in TUG_ONLY["events"] if k in cfg.events],
        "critic": [k for k in TUG_ONLY["critic"] if k in critic],
        "sensors": [k for k in TUG_ONLY["sensors"] if k in sensors],
    }
    leftovers = {k: v for k, v in present.items() if v}
    rep.check(f"[{tag}] no tug-only terms", not leftovers, str(leftovers) if leftovers else "none left")
    rep.check(f"[{tag}] sumo sensors present", all(s in sensors for s in NEW_SENSORS), str(sensors))
    rep.check(f"[{tag}] sumo critic terms present", all(k in critic for k in NEW_CRITIC), str(list(critic)))

    from microduck_challenges.tug_of_war.env import make_env_cfg
    tug_actor = list(make_env_cfg(play=play).observations["actor"].terms)
    actor = list(cfg.observations["actor"].terms)
    rep.check(f"[{tag}] actor obs terms are the tug's", actor == tug_actor, str(actor))

    want_rewards = {"win": C.W_WIN, "loss": C.W_LOSS, "draw": C.W_DRAW, "push": C.W_PUSH,
                    "track_linear_velocity": C.W_TRACK_LIN, "track_angular_velocity": C.W_TRACK_ANG,
                    "upright": C.W_UPRIGHT, "pose": C.W_POSE, "air_time": C.W_AIR_TIME,
                    "head_pose_tracking": C.W_HEAD_POSE_TRACKING}
    wrong = {k: (cfg.rewards[k].weight if k in cfg.rewards else None) for k, w in want_rewards.items()
             if k not in cfg.rewards or not _eq(cfg.rewards[k].weight, w)}
    rep.check(f"[{tag}] reward weights", not wrong, str(wrong) if wrong else "win/loss/draw/push + walking terms")
    rep.check(f"[{tag}] win/loss read sumo_win/sumo_loss",
              cfg.rewards["win"].params.get("terms") == ("sumo_win",)
              and cfg.rewards["loss"].params.get("terms") == ("sumo_loss",))

    tw, to = cfg.commands.get("twist"), cfg.commands.get("twist_opp")
    rep.check(f"[{tag}] pilots", isinstance(tw, SumoPilotCommandCfg) and isinstance(to, SumoPilotCommandCfg)
              and (tw.entity_name, tw.target_name, tw.stand_gated) == ("robot", "opponent", False)
              and (to.entity_name, to.target_name, to.stand_gated) == ("opponent", "robot", True),
              f"twist {type(tw).__name__}, twist_opp {type(to).__name__}")
    for name, c in (("twist", tw), ("twist_opp", to)):
        if not isinstance(c, SumoPilotCommandCfg):
            continue
        zero = (c.rel_standing_envs, c.rel_heading_envs, c.rel_world_envs, c.rel_forward_envs,
                c.rel_turn_in_place_envs, c.init_velocity_prob)
        rep.check(f"[{tag}] {name} base draw neutralised",
                  not c.heading_command and all(z == 0 for z in zero)
                  and tuple(c.ranges.lin_vel_y) == (0.0, 0.0) and tuple(c.ranges.ang_vel_z) == (0.0, 0.0)
                  and tuple(c.resampling_time_range) == tuple(C.PILOT_RESAMPLE_S)
                  and tuple(c.speed_range) == tuple(C.PILOT_SPEED_RANGE)
                  and c.ranges is not (to.ranges if c is tw else tw.ranges),
                  f"rel={zero}, y={c.ranges.lin_vel_y}, wz={c.ranges.ang_vel_z}")

    xb = cfg.events["reset_base"].params["pose_range"]["x"]
    xo = cfg.events["reset_opponent_base"].params["pose_range"]["x"]
    yo = cfg.events["reset_opponent_base"].params["pose_range"]["yaw"]
    rep.check(f"[{tag}] facing starts", xb[1] < 0 < xo[0] and _eq(sum(yo) / 2, math.pi, 1e-6),
              f"learner x {xb}, opponent x {xo}, opponent yaw {tuple(round(v, 3) for v in yo)}")


def _check_rl_cfg(rep: Report) -> None:
    from mjlab.tasks.registry import load_rl_cfg

    rl = load_rl_cfg(C.TASK_ID)
    got = {"actor": rl.actor.class_name, "experiment": rl.experiment_name, "save_interval": rl.save_interval,
           "steps": rl.num_steps_per_env, "gamma": rl.algorithm.gamma, "logger": rl.logger,
           "max_iterations": rl.max_iterations}
    want = {"actor": WALKER_ACTOR, "experiment": C.EXPERIMENT_NAME, "save_interval": C.SNAPSHOT_INTERVAL,
            "steps": C.NUM_STEPS_PER_ENV, "gamma": C.GAMMA, "logger": "tensorboard",
            "max_iterations": C.MAX_ITERATIONS}
    rep.check("RL cfg", got == want, str(got))


def _check_scene(rep: Report) -> None:
    import mujoco
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(C.TASK_ID)
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, "cpu").compile()
    rep.check(f"nv <= {C.MAX_DENSE_NV} (dense jacobian valid)", model.nv <= C.MAX_DENSE_NV,
              f"nv {model.nv}, nq {model.nq}, nbody {model.nbody}, ngeom {model.ngeom}")
    terrain = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, C.FLOOR_BODY)
    rep.check(f"floor body '{C.FLOOR_BODY}' exists", terrain >= 0, f"id {terrain}")
    paint = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in
             ("sumo_ring_edge", "sumo_ring_clay", "sumo_mark_west", "sumo_mark_east")]
    rep.check("ring is paint (contype = conaffinity = 0)",
              all(g >= 0 for g in paint) and all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
                                                 for g in paint), f"geom ids {paint}")
    names = {model.sensor(i).name for i in range(model.nsensor)}
    rep.info("scene sensors", ", ".join(sorted(names)) or "none")


def _check_pilot(rep: Report) -> None:
    import torch

    from duck_sumo.pilot import bearing, pilot_twist, wrap_to_pi, yaw_of

    v, k = 0.4, 2.0
    z2 = torch.zeros(1, 2)
    yaw0 = torch.zeros(1)

    def tw(target, yaw=0.0, me=(0.0, 0.0)):
        return pilot_twist(torch.tensor([me]), torch.tensor([yaw]), torch.tensor([target]),
                           torch.tensor([v]), torch.tensor([k]))[0]

    ahead = tw((1.0, 0.0))
    rep.check("pilot: target ahead -> wz 0, vx v", abs(ahead[2]) < 1e-6 and abs(ahead[0] - v) < 1e-6
              and ahead[1] == 0, str(ahead.tolist()))
    left, right = tw((0.0, 1.0)), tw((0.0, -1.0))
    rep.check("pilot: target left -> wz > 0, right -> wz < 0", left[2] > 0 > right[2],
              f"left {left.tolist()}, right {right.tolist()}")
    behind = tw((-1.0, 0.0))
    rep.check("pilot: target behind -> vx 0.25 v, |wz| 1",
              abs(behind[0] - C.PILOT_MIN_COS * v) < 1e-6 and abs(abs(behind[2]) - C.PILOT_MAX_YAW_RATE) < 1e-6,
              str(behind.tolist()))
    small = tw((math.cos(0.1), math.sin(0.1)))
    rep.check("pilot: proportional at small bearing", abs(small[2] - k * 0.1) < 1e-5, f"wz {float(small[2]):.5f}")
    across = tw((math.cos(-math.pi + 0.1), math.sin(-math.pi + 0.1)), yaw=math.pi - 0.1)
    rep.check("pilot: bearing wraps across +-pi", abs(across[2] - k * 0.2) < 1e-4, f"wz {float(across[2]):.5f}")
    a = torch.linspace(-10, 10, 101)
    w = wrap_to_pi(a)
    rep.check("wrap_to_pi range", bool(((w >= -math.pi) & (w < math.pi)).all()))
    yaw = 0.7
    q = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
    rep.check("yaw_of round trip", abs(float(yaw_of(q)[0]) - yaw) < 1e-6, f"{float(yaw_of(q)[0]):.6f}")
    rep.check("bearing sign", float(bearing(z2, yaw0, torch.tensor([[0.0, 1.0]]))[0]) > 0)
    x0 = sum(C.SPAWN_X_RANGE_M) / 2
    me_t, opp_t = tw((x0, 0.0), 0.0, (-x0, 0.0)), tw((-x0, 0.0), math.pi, (x0, 0.0))
    rep.check("pilot: spawned ducks both get [v, 0, 0]",
              all(abs(t[0] - v) < 1e-5 and abs(t[2]) < 1e-5 for t in (me_t, opp_t)),
              f"learner {me_t.tolist()}, opponent {opp_t.tolist()}")


def _check_load_actor(rep: Report) -> None:
    import torch
    from microduck_challenges.sock_heist_6m.walker import WALKER
    from microduck_challenges.tug_of_war.opponent import load_actor

    walker = load_actor(WALKER).eval()
    with torch.no_grad():
        out = walker(torch.zeros(4, C.OBS_DIM))
    rep.check("load_actor(walker.onnx)", tuple(out.shape) == (4, C.ACT_DIM) and bool(torch.isfinite(out).all()),
              f"{WALKER} -> {len(walker)} modules, out {tuple(out.shape)}")
    path = C.WALK_4096_ONNX
    try:
        mine = load_actor(path).eval()
        with torch.no_grad():
            o = mine(torch.zeros(4, C.OBS_DIM))
        ok = tuple(o.shape) == (4, C.ACT_DIM)
        rep.check("anchor_mine (walk-4096-v1) usable", ok,
                  f"{path} loads, out {tuple(o.shape)}" + ("" if ok else " (wrong shape: slot 1 falls back to walker)"))
    except Exception as e:  # noqa: BLE001
        # Not a failure: the opponent term logs it and fills slot 1 with the walker.
        rep.check("anchor_mine (walk-4096-v1) usable or falls back", True,
                  f"NOT loadable ({type(e).__name__}: {str(e)[:160]}) -> slot 1 = walker at build time")


def _check_pool(rep: Report) -> None:
    import torch
    from microduck_challenges.sock_heist_6m.walker import WALKER, WalkerActor
    from microduck_challenges.tug_of_war.opponent import load_actor
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from duck_sumo.opponent import SLOT_ITER_SEED, SlotPool
    from duck_sumo.state import SumoState

    torch.manual_seed(0)
    st = SumoState.create(8, "cpu")
    pool = SlotPool(C.POOL_SIZE, "cpu", st.slot_iter, st.slot_filled)
    rep.check("pool owns env._sumo's slot tensors", pool.slot_iter is st.slot_iter and pool.slot_filled is st.slot_filled)
    walker = load_actor(WALKER).eval()
    for slot, name in ((C.SLOT_ANCHOR_WALKER, "anchor_walker"), (C.SLOT_ANCHOR_MINE, "anchor_mine=walker"),
                       (C.RING_SLOTS[0], "seed_walker")):
        pool.load_sequential(slot, walker, SLOT_ITER_SEED, name)

    norm = walker[0]
    x = norm.mean + norm.std * torch.randn(512, C.OBS_DIM)  # observations at the walker's own scale
    with torch.no_grad():
        ref = walker(x)
    got = pool.act(x, torch.zeros(len(x), dtype=torch.long))
    err = float((got - ref).abs().max())
    rep.check(f"pool slot 0 == load_actor(walker) within {PARITY_TOL}", err <= PARITY_TOL, f"max |diff| {err:.2e}")

    obs = TensorDict({"actor": torch.zeros(2, C.OBS_DIM)}, batch_size=[2])
    actor = WalkerActor(obs, {"actor": ["actor"]}, "actor", C.ACT_DIM, hidden_dims=C.HIDDEN_DIMS, activation="elu",
                        obs_normalization=True,
                        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    actor.eval()
    slot = pool.push(actor, 0)
    got = pool.act(x, torch.full((len(x),), slot, dtype=torch.long))
    err = float((got - ref).abs().max())
    rep.check(f"fresh WalkerActor snapshot == walker within {PARITY_TOL}", err <= PARITY_TOL and slot == C.RING_SLOTS[1],
              f"pushed to slot {slot}, max |diff| {err:.2e}")

    rand = MLPModel(obs, {"actor": ["actor"]}, "actor", C.ACT_DIM, hidden_dims=C.HIDDEN_DIMS, activation="elu",
                    obs_normalization=True)
    with torch.no_grad():
        s = torch.rand(1, C.OBS_DIM) + 0.3
        rand.obs_normalizer._mean.copy_(torch.randn(1, C.OBS_DIM))
        rand.obs_normalizer._std.copy_(s)
        rand.obs_normalizer._var.copy_(s ** 2)
    rand.eval()
    s2 = pool.push(rand, 50)
    choice = torch.tensor([0, slot, s2])[torch.randint(0, 3, (len(x),))]
    got = pool.act(x, choice)
    with torch.no_grad():
        ref_rand = rand(TensorDict({"actor": x}, batch_size=[len(x)]))
    want = torch.where((choice == s2)[:, None], ref_rand, ref)
    err = float((got - want).abs().max())
    rep.check("per-env slot selection", err <= PARITY_TOL, f"slots {sorted(set(choice.tolist()))}, max |diff| {err:.2e}")

    pool2 = SlotPool(C.POOL_SIZE, "cpu", torch.zeros(C.POOL_SIZE, dtype=torch.long),
                     torch.zeros(C.POOL_SIZE, dtype=torch.bool))
    pool2.load_state_dict(pool.state_dict())
    err = float((pool2.act(x, choice) - got).abs().max())
    rep.check("pool state_dict round trip", err == 0.0 and pool2.names == pool.names
              and pool2.slot_iter.tolist() == pool.slot_iter.tolist(), f"slots {pool2.describe()}")

    draws = pool.sample(20000)
    f0, f1 = float((draws == 0).float().mean()), float((draws == 1).float().mean())
    ring = float(((draws >= C.RING_SLOTS[0])).float().mean())
    filled_ok = bool(pool.slot_filled[draws].all())
    rep.check("pool sampling ~ SLOT_PROBS over filled slots",
              abs(f0 - C.SLOT_PROBS[0]) < 0.02 and abs(f1 - C.SLOT_PROBS[1]) < 0.02
              and abs(ring - C.SLOT_PROBS[2]) < 0.02 and filled_ok,
              f"slot0 {f0:.3f}, slot1 {f1:.3f}, ring {ring:.3f}, only filled slots: {filled_ok}")


def _check_runner_helpers(rep: Report) -> None:
    from duck_sumo.opponent import find_pool_file
    from duck_sumo.runner import newest_pool_file

    with tempfile.TemporaryDirectory() as d:
        pool_dir = Path(d) / C.POOL_DIRNAME
        pool_dir.mkdir()
        for it in (0, 5, 10):
            (pool_dir / C.POOL_FILE_FMT.format(it=it)).write_bytes(b"")
        (pool_dir / "pool_it7.pt.tmp").write_bytes(b"")
        a = newest_pool_file(pool_dir, 7)
        b = find_pool_file(d)
        rep.check("newest_pool_file / find_pool_file", a is not None and a.name == "pool_it5.pt"
                  and b is not None and b.name == "pool_it10.pt", f"<=7: {a and a.name}, run dir: {b and b.name}")


# === S1: GPU, a short rollout =====================================================================


def _probe_cls():
    """A termination term appended after the referee (s1 only): sees env._sumo before any reset clears it."""
    import torch
    from mjlab.managers import ManagerTermBase

    class SmokeProbe(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(env)
            n = env.num_envs
            self.first_touch = torch.full((n,), -1, dtype=torch.long, device=env.device)
            self.outcomes = torch.zeros(len(C.OUTCOME_NAMES), dtype=torch.long, device=env.device)
            self.never = torch.zeros(n, dtype=torch.bool, device=env.device)

        def __call__(self, env):
            st = env._sumo
            t = int(env.common_step_counter)
            self.first_touch.copy_(torch.where((self.first_touch < 0) & st.contact_now,
                                               torch.full_like(self.first_touch, t), self.first_touch))
            self.outcomes.index_add_(0, st.outcome.long(), torch.ones_like(st.outcome, dtype=torch.long))
            return self.never

        def reset(self, env_ids=None):
            del env_ids

    return SmokeProbe


class _ContactPeak:
    """Peak contacts per world and constraint rows per world, from mujoco_warp's Data (best effort)."""

    def __init__(self, env):
        self.ok = False
        self.peak_world = self.peak_total = self.peak_nefc = 0
        self.why = ""
        try:
            import warp as wp

            self._wp = wp
            self._d = env.sim.wp_data
            self._n = env.num_envs
            self.update()
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.why = f"{type(e).__name__}: {e}"

    def update(self) -> None:
        import torch

        wp, d = self._wp, self._d
        nacon = int(wp.to_torch(d.nacon)[0])
        self.peak_total = max(self.peak_total, nacon)
        if nacon > 0:
            wid = wp.to_torch(d.contact.worldid)[:nacon].long()
            wid = wid[(wid >= 0) & (wid < self._n)]
            if wid.numel():
                self.peak_world = max(self.peak_world, int(torch.bincount(wid, minlength=self._n).max()))
        self.peak_nefc = max(self.peak_nefc, int(wp.to_torch(d.nefc).max()))


def s1(args, rep: Report) -> None:
    if not gpu_budget(rep, S1_NEED_GB, args.force_gpu):
        return
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch

    if not rep.check("CUDA available", torch.cuda.is_available(), f"device {args.device}"):
        return

    import duck_sumo.tasks  # noqa: F401
    from microduck_challenges.sock_heist_6m.walker import WALKER
    from microduck_challenges.tug_of_war.opponent import load_actor
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import TerminationTermCfg
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(C.TASK_ID)
    cfg.scene.num_envs = args.num_envs
    cfg.terminations["smoke_probe"] = TerminationTermCfg(func=_probe_cls(), time_out=False)
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rep.info("env built", f"{args.num_envs} envs in {time.time() - t0:.0f} s")
    n, dt = env.num_envs, env.step_dt
    obs, _ = env.reset()

    am = env.action_manager
    opp_term = am.get_term("opponent")
    actor_shape = tuple(obs["actor"].shape)
    rep.check("shapes: actor obs 61, action 14, opponent action 0",
              actor_shape == (n, C.OBS_DIM) and am.total_action_dim == C.ACT_DIM and opp_term.action_dim == 0,
              f"actor {actor_shape}, critic {tuple(obs['critic'].shape)}, action {am.total_action_dim}, "
              f"terms {am.active_terms} dims {am.action_term_dim}")
    rep.check("env._sumo present", hasattr(env, "_sumo"))
    rep.info("opponent pool", opp_term.pool.describe())
    st = env._sumo
    tm = env.termination_manager
    rep.check("referee is the first termination term built", tm.active_terms[:1] == ["referee"], str(tm.active_terms))
    probe = tm._term_cfgs[tm.active_terms.index("smoke_probe")].func
    robot, opp = env.scene["robot"], env.scene["opponent"]

    def gap():
        return (robot.data.root_link_pos_w[:, :2] - opp.data.root_link_pos_w[:, :2]).norm(dim=-1)

    policy = None
    if args.learner == "walker":
        policy = load_actor(WALKER).to(env.device).eval()  # the learner's deterministic mean action at iteration 0
    zeros = torch.zeros(n, C.ACT_DIM, device=env.device)

    gap_steps = C.steps(GAP_WINDOW_S)
    contact_steps = C.steps(CONTACT_WINDOW_S)
    g0 = gap().clone()
    first_done = torch.full((n,), -1, dtype=torch.long, device=env.device)
    shrunk = torch.zeros(n, dtype=torch.bool, device=env.device)
    min_gap = g0.clone()
    bad_steps, cmd_err, obs_cmd_err, learner_cmd_err = 0, 0.0, 0.0, 0.0
    settle_zero_ok, live_ok, stand_ok = True, None, True
    peaks = _ContactPeak(env)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        for t in range(1, args.steps + 1):
            cmd_before = env.command_manager.get_command("twist_opp").clone()
            action = policy(obs["actor"]) if policy is not None else zeros
            obs, rew, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            first_done = torch.where((first_done < 0) & done, torch.full_like(first_done, t), first_done)
            # S2: the opponent observed the pilot's twist_opp of the previous step, in slots 48:51.
            cmd_err = max(cmd_err, float((opp_term._command[:, :3] - cmd_before).abs().max()))
            obs_cmd_err = max(obs_cmd_err, float((opp_term.observe()[:, 48:51] - opp_term._command[:, :3]).abs().max()))
            learner_cmd_err = max(learner_cmd_err, float(
                (obs["actor"][:, 48:51] - env.command_manager.get_command("twist")).abs().max()))
            finite = all(bool(torch.isfinite(v).all()) for v in (obs["actor"], obs["critic"], rew))
            bad_steps += 0 if finite else 1
            twist = env.command_manager.get_command("twist")
            twist_opp = env.command_manager.get_command("twist_opp")
            if t < C.SETTLE_STEPS:
                settle_zero_ok &= bool((twist == 0).all()) and bool((twist_opp == 0).all())
            if t == C.SETTLE_STEPS + 5:
                running = first_done < 0
                live_ok = (int((twist[:, 0] > 0)[running].sum()), int(running.sum()))
            if t > C.SETTLE_STEPS:
                stand_ok &= bool((twist_opp[st.stand] == 0).all())
            g = gap()
            in_first = first_done < 0
            if t <= gap_steps:
                min_gap = torch.where(in_first, torch.minimum(min_gap, g), min_gap)
                shrunk |= in_first & (g < g0 - GAP_SHRINK_M)
            if peaks.ok:
                peaks.update()
    torch.cuda.synchronize()
    rep.info("rollout", f"{args.steps} steps x {n} envs in {time.time() - t0:.1f} s, learner = {args.learner}")

    rep.check("no NaN/inf in obs or reward", bad_steps == 0, f"{bad_steps} bad steps of {args.steps}")
    rep.check("S2: opponent command = previous twist_opp", cmd_err < 1e-6, f"max |diff| {cmd_err:.2e}")
    rep.check("S2: opponent obs[48:51] = its command twist", obs_cmd_err < 1e-6, f"max |diff| {obs_cmd_err:.2e}")
    rep.check("learner obs[48:51] = twist", learner_cmd_err < 1e-5, f"max |diff| {learner_cmd_err:.2e}")
    rep.check("pilots zero through the settle", settle_zero_ok, f"steps 1..{C.SETTLE_STEPS - 1}")
    if live_ok is not None:
        rep.check("learner pilot pushes forward after the settle", live_ok[0] == live_ok[1] and live_ok[1] > 0,
                  f"vx > 0 in {live_ok[0]}/{live_ok[1]} running envs at step {C.SETTLE_STEPS + 5}")
    rep.check("stand opponents get a zero twist", stand_ok, f"{int(st.stand.sum())} stand envs now")

    frac_gap = float(shrunk.float().mean())
    rep.check(f"gap shrinks in >= {GAP_PASS_FRAC:.0%} of envs within {GAP_WINDOW_S} s", frac_gap >= GAP_PASS_FRAC,
              f"{int(shrunk.sum())}/{n} ({frac_gap:.0%}); start gap {g0.mean():.3f} m, "
              f"min gap in window {min_gap.mean():.3f} m (mean)")
    if args.steps >= contact_steps:
        touched = (probe.first_touch >= 1) & (probe.first_touch <= contact_steps)
        frac_c = float(touched.float().mean())
        ft = probe.first_touch[touched].float() * dt
        rep.check(f"duck_contact fires in >= {CONTACT_PASS_FRAC:.0%} of envs within {CONTACT_WINDOW_S} s",
                  frac_c >= CONTACT_PASS_FRAC,
                  f"{int(touched.sum())}/{n} ({frac_c:.0%})" + (f"; first contact mean {ft.mean():.2f} s" if ft.numel() else ""))
    else:
        rep.check("duck_contact window covered", False, f"--steps {args.steps} < {contact_steps}")

    counts = {C.OUTCOME_NAMES[i]: int(c) for i, c in enumerate(probe.outcomes.tolist()) if i != C.OUT_NONE and c}
    rep.info("outcomes (all bouts, first bouts included)", json.dumps(counts) if counts else "none ended")
    term_counts = {k: int(v.sum()) for k, v in env.termination_manager._term_dones.items()}
    rep.info("terminations on the last step", json.dumps(term_counts))
    if peaks.ok:
        rep.info("peak contacts", f"{peaks.peak_world}/world (nconmax {C.NCONMAX}), {peaks.peak_total} total, "
                                  f"nefc max {peaks.peak_nefc}/world (njmax {C.NJMAX})")
        rep.check("contacts per world < nconmax", peaks.peak_world < C.NCONMAX, f"{peaks.peak_world} < {C.NCONMAX}")
        rep.check("constraint rows per world < njmax", peaks.peak_nefc < C.NJMAX, f"{peaks.peak_nefc} < {C.NJMAX}")
    else:
        rep.info("peak contacts", f"unavailable ({peaks.why})")
    rep.info("cuda memory", f"max reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB, "
                            f"max allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB (torch only; warp not counted)")
    env.close()


# === S3: GPU, the training path through train_sumo.py =============================================


def _stream(cmd: list[str], env: dict, log_path: Path, timeout: float) -> tuple[int, str]:
    """Run `cmd` from the repo root, echoing its output and keeping a copy in `log_path`."""
    print(f"[run] {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    with open(log_path, "w") as log, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                                      stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        assert proc.stdout is not None
        watchdog = threading.Timer(timeout, proc.kill)  # a silent hang is killed too
        watchdog.start()
        try:
            for line in proc.stdout:
                sys.stdout.write("    | " + line)
                log.write(line)
                lines.append(line)
            rc = proc.wait()
        finally:
            watchdog.cancel()
    if rc < 0:
        lines.append(f"[smoke] killed (signal {-rc}); timeout {timeout:.0f} s\n")
        print(lines[-1], end="", flush=True)
    return rc, "".join(lines)


def _tags(run_dir: Path) -> tuple[set[str], str]:
    """Scalar tags in the run's TensorBoard event files (EventAccumulator, or a byte scan without it)."""
    files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not files:
        return set(), "no event file"
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        tags: set[str] = set()
        for f in files:
            acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
            acc.Reload()
            tags |= set(acc.Tags().get("scalars", []))
        return tags, f"{len(files)} event file(s), EventAccumulator"
    except Exception as e:  # noqa: BLE001
        tags = set()
        for f in files:
            tags |= {m.decode() for m in re.findall(rb"[A-Za-z_]+/[A-Za-z0-9_/\.]+", f.read_bytes())}
        return tags, f"{len(files)} event file(s), byte scan ({type(e).__name__})"


def _new_run(log_root: Path, before: set[str], run_name: str) -> Path | None:
    if not log_root.is_dir():
        return None
    new = sorted(p for p in log_root.iterdir() if p.is_dir() and p.name not in before and p.name.endswith("_" + run_name))
    return new[-1] if new else None


def _pool_iters(path: Path) -> list[int] | None:
    import torch

    try:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return [int(i) for i, f in zip(d["slot_iter"].tolist(), d["slot_filled"].tolist()) if f]
    except Exception:  # noqa: BLE001
        return None


def s3(args, rep: Report) -> None:
    if not gpu_budget(rep, S3_NEED_GB, args.force_gpu):
        return
    exp = args.experiment
    log_root = ROOT / "logs" / "rsl_rl" / exp
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("MICRODUCK_WARM_START", None)  # a warm start would zero the resumed iteration
    train = [sys.executable, str(ROOT / "scripts" / "train_sumo.py"), C.TASK_ID,
             "--env.scene.num-envs", str(S3_ENVS), "--agent.save-interval", str(S3_SAVE),
             "--agent.logger", "tensorboard", "--agent.experiment-name", exp]
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # --- 1) a fresh run -------------------------------------------------------------------------
    before = {p.name for p in log_root.iterdir()} if log_root.is_dir() else set()
    rc, out = _stream(train + ["--agent.max-iterations", str(S3_ITERS), "--agent.run-name", "s3"], env,
                      ROOT / "logs" / f"smoke_s3_{stamp}.log", args.timeout)
    rep.check("s3 train exits 0", rc == 0, f"rc {rc}")
    run = _new_run(log_root, before, "s3")
    if not rep.check("s3 run dir created", run is not None, str(run)):
        return
    last = S3_ITERS - 1
    saves = sorted({*range(0, S3_ITERS, S3_SAVE), last})
    ckpts = [run / f"model_{i}.pt" for i in saves]
    missing = [p.name for p in ckpts if not p.is_file()]
    rep.check(f"checkpoints model_{{{','.join(map(str, saves))}}}.pt", not missing,
              f"missing {missing}" if missing else f"{len(ckpts)} files in {run.name}")
    pools = [run / C.POOL_DIRNAME / C.POOL_FILE_FMT.format(it=i) for i in saves]
    missing = [p.name for p in pools if not p.is_file()]
    rep.check("pool files pool_it{N}.pt", not missing, f"missing {missing}" if missing else
              f"{[p.name for p in pools]}")
    iters = _pool_iters(pools[-1]) if pools[-1].is_file() else None
    rep.check(f"pool_it{last}.pt holds every snapshot", iters is not None and set(saves) <= set(iters),
              f"filled slot iterations {iters}")
    table = run / C.SELFPLAY_TABLE
    with rep.guard("selfplay_table.json"):
        data = json.loads(table.read_text())
        rep.check("selfplay_table.json", data.get("iteration") == last and len(data.get("pool", [])) == C.POOL_SIZE
                  and any(k.startswith("SelfPlay/") for k in data.get("selfplay", {})),
                  f"iteration {data.get('iteration')}, {len(data.get('history', []))} history rows")
    tags, how = _tags(run)
    sp = sorted(t for t in tags if t.startswith("SelfPlay/"))
    want = ("SelfPlay/score/all", "SelfPlay/score/anchor_walker", "SelfPlay/outcome/void", "SelfPlay/engagement",
            "SelfPlay/pool/size", "SelfPlay/pool/newest_iter")
    rep.check("SelfPlay/* in the event file", all(w in tags for w in want), f"{len(sp)} SelfPlay tags ({how})")
    et = sorted(t for t in tags if t.startswith("Episode_Termination/"))
    rep.check("Episode_Termination/* in the event file",
              all(f"Episode_Termination/{k}" in tags for k in EXPECTED_TERMINATIONS), ", ".join(et)[:400])
    rep.info("reward tags", ", ".join(sorted(t for t in tags if t.startswith("Episode_Reward/")))[:400])
    pushes = re.findall(r"\[sumo\] it (\d+): learner -> pool slot (\d+)", out)
    rep.check("runner pushed a snapshot on every save", {int(i) for i, _ in pushes} >= set(saves), str(pushes))
    overflow = [ln.strip() for ln in out.splitlines() if "overflow" in ln.lower()]
    rep.check("no overflow warnings", not overflow, "; ".join(overflow[:3]))

    # --- 2) a short resume from the last checkpoint ------------------------------------------------
    before = {p.name for p in log_root.iterdir()}
    resume = train + ["--agent.max-iterations", str(S3_RESUME_ITERS), "--agent.run-name", "s3_resume",
                      "--agent.resume", "True", "--agent.load-run", f"{re.escape(run.name)}$",
                      "--agent.load-checkpoint", rf"model_{last}\.pt$"]
    rc, out = _stream(resume, env, ROOT / "logs" / f"smoke_s3_resume_{stamp}.log", args.timeout)
    rep.check("s3 resume exits 0", rc == 0, f"rc {rc}")
    rep.check("resume loaded the checkpoint", f"model_{last}.pt" in out and "Loading model checkpoint" in out)
    rep.check("resume restored the pool", "opponent pool <-" in out and C.POOL_FILE_FMT.format(it=last) in out)
    run2 = _new_run(log_root, before, "s3_resume")
    if not rep.check("resume run dir created", run2 is not None, str(run2)):
        return
    # rsl_rl resumes at the loaded iteration (start_it = 5 re-runs index 5), so 2 more end at 6.
    end = last + S3_RESUME_ITERS - 1
    saves2 = sorted({*(i for i in range(last, end + 1) if i % S3_SAVE == 0), end})
    missing = [f"model_{i}.pt" for i in saves2 if not (run2 / f"model_{i}.pt").is_file()]
    rep.check("resume checkpoints continue the iteration count", not missing,
              f"missing {missing}" if missing else f"{[f'model_{i}.pt' for i in saves2]}")
    p_end = run2 / C.POOL_DIRNAME / C.POOL_FILE_FMT.format(it=end)
    iters2 = _pool_iters(p_end) if p_end.is_file() else None
    rep.check("resumed pool kept the first run's snapshots", iters2 is not None and (set(saves) | {end}) <= set(iters2),
              f"{p_end.name}: filled slot iterations {iters2}")
    tags2, how2 = _tags(run2)
    rep.check("SelfPlay/* in the resumed event file", "SelfPlay/score/all" in tags2, how2)
    rep.info("s3 logs", f"{run} and {run2}; console copies in {ROOT / 'logs'}/smoke_s3_*{stamp}.log")


# --- CLI -----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smoke.py", description="Duck Sumo smoke tests (s0 CPU, s1/s3 GPU).")
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("s0", help="CPU: imports, registration, env cfg, scene, pilot, load_actor, pool parity")
    a1 = sub.add_parser("s1", help="GPU: 16 envs x 300 steps, no PPO")
    a1.add_argument("--num-envs", type=int, default=16)
    a1.add_argument("--steps", type=int, default=300)
    a1.add_argument("--device", default="cuda:0")
    a1.add_argument("--learner", choices=("walker", "zero"), default="walker",
                    help="learner action: the walker's deterministic mean action (default) or zeros (default pose)")
    a1.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    a3 = sub.add_parser("s3", help="GPU: train_sumo.py 64 envs x 6 iterations + a 2-iteration resume")
    a3.add_argument("--experiment", default="sumo_smoke")
    a3.add_argument("--timeout", type=float, default=2400.0, help="seconds per training subprocess")
    a3.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    args = p.parse_args(argv)

    if args.stage == "s0":
        # CPU only, whatever the shell exports: nothing in s0 may touch the production GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(ROOT)
    rep = Report()
    print(f"== smoke {args.stage} ({C.TASK_ID}) from {ROOT} ==", flush=True)
    with rep.guard(f"{args.stage} crashed"):
        {"s0": s0, "s1": s1, "s3": s3}[args.stage](args, rep)
    return rep.summary(args.stage)


if __name__ == "__main__":
    sys.exit(main())
