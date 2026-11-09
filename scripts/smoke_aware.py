"""Smoke tests of the aware fighter (docs/aware.md, duck_sumo/aware.py). Run from the repo root on the server:

    cd ~/Developer/microduck_sumo; conda activate duck-sumo; export PYTHONPATH=$PWD
    python scripts/smoke_aware.py s0      # CPU only (forces CUDA_VISIBLE_DEVICES=""): registration, cfgs,
                                          # warm start on the real init checkpoint, widened pool parity
    python scripts/smoke_aware.py s1      # GPU, 16 envs x 300 steps, the aware learner vs the pool, no PPO
    python scripts/smoke_aware.py s3      # GPU, train_sumo_aware.py 64 envs x 6 iterations, then a 2-iteration resume

The same conventions as scripts/smoke.py, whose Report, GPU budget rule (memory used without Ollama +
OLLAMA_GB + the test's need <= GPU_LIMIT_GB; `--force-gpu` skips the refusal), outcome probe and
subprocess helpers are imported from it: one `[PASS]`/`[FAIL]` line per check, `[INFO]` lines never
fail, exit code 0 only when every check passed. SUMO_AWARE_INIT / SUMO_AWARE_POOL are honoured (and
passed on to s3's training runs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import smoke as base  # noqa: E402  scripts/smoke.py: helpers only, nothing runs on import
from duck_sumo import constants as C  # noqa: E402  stdlib only

Report = base.Report
PARITY_TOL = base.PARITY_TOL          # 1e-5 on CPU
GPU_PARITY_TOL = 1e-4                 # the same parity on the GPU rollout's own observations (cuBLAS sums
                                      # 61 and 69 columns in different orders)
WIDE = C.OBS_DIM + C.PERCEPT_DIM      # 69
PERCEPT = slice(C.OBS_DIM, WIDE)      # the actor's percept columns 61:69
PERCEPT_TERM = "opponent_percept"
AWARE_ACTOR = "duck_sumo.aware:AwareActor"
EXTRA_SCALE = 5.0                     # random percept values at several times their real range
N_PARITY = 512

# s1
S1_NEED_GB = base.S1_NEED_GB
VALID_AFTER_S = 1.0                   # the first detection lands within one 2 Hz period + lag
VALID_PASS_FRAC = 0.5
UNIT_TOL = 1e-4                       # sin^2 + cos^2 = 1

# s3
S3_NEED_GB = base.S3_NEED_GB
S3_ENVS, S3_ITERS, S3_SAVE, S3_RESUME_ITERS = base.S3_ENVS, base.S3_ITERS, base.S3_SAVE, base.S3_RESUME_ITERS


def _actor_kwargs() -> dict:
    """AWARE_RL_CFG's actor arguments as rsl_rl passes them (a fresh distribution dict each call:
    MLPModel pops its class_name)."""
    from duck_sumo.aware import AWARE_RL_CFG

    a = AWARE_RL_CFG.actor
    return {"hidden_dims": tuple(a.hidden_dims), "activation": a.activation,
            "obs_normalization": a.obs_normalization, "distribution_cfg": dict(a.distribution_cfg)}


def _build(cls, width: int):
    import torch
    from tensordict import TensorDict

    obs = TensorDict({"actor": torch.zeros(2, width)}, batch_size=[2])
    return cls(obs, {"actor": ["actor"]}, "actor", C.ACT_DIM, **_actor_kwargs()).eval()


def _run(model, x):
    import torch
    from tensordict import TensorDict

    with torch.no_grad():
        return model(TensorDict({"actor": x}, batch_size=[x.shape[0]]))


def _init_models():
    """(AwareActor on AWARE_INIT_CHECKPOINT, the checkpoint as a plain 61-input MLPModel, its state dict)."""
    import torch
    from rsl_rl.models import MLPModel

    from duck_sumo import aware

    path = Path(aware.AWARE_INIT_CHECKPOINT).expanduser()
    state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    ref = _build(MLPModel, int(state["mlp.0.weight"].shape[1]))
    ref.load_state_dict(state)  # strict
    return _build(aware.AwareActor, WIDE), ref.eval(), state


# === S0: CPU ======================================================================================


def s0(args, rep: Report) -> None:
    import importlib

    for mod in ("widen", "perception", "opponent", "aware", "tasks"):
        with rep.guard(f"import duck_sumo.{mod}"):
            importlib.import_module(f"duck_sumo.{mod}")
            rep.check(f"import duck_sumo.{mod}", True)

    import torch

    rep.info("torch", f"{torch.__version__}, cuda visible: {torch.cuda.is_available()}")
    from duck_sumo import aware

    rep.info("paths", f"AWARE_INIT_CHECKPOINT={aware.AWARE_INIT_CHECKPOINT}, AWARE_POOL_DIR={aware.AWARE_POOL_DIR}")

    with rep.guard("task registration"):
        from mjlab.tasks.registry import list_tasks, load_runner_cls

        from duck_sumo.runner import SumoRunner

        aware.register()
        aware.register()  # a second call must be a no-op, not mjlab's "already registered"
        tasks = list_tasks()
        for tid in (aware.AWARE_TASK_ID, aware.AWARE_PLAY_TASK_ID, C.TASK_ID, C.PLAY_TASK_ID):
            ok = rep.check(f"registered {tid}", tid in tasks)
            if ok:
                rep.check(f"{tid} runner is SumoRunner", load_runner_cls(tid) is SumoRunner, str(load_runner_cls(tid)))

    with rep.guard("aware train cfg"):
        _check_aware_cfg(rep, play=False)
    with rep.guard("aware play cfg"):
        _check_aware_cfg(rep, play=True)
    with rep.guard("base cfg untouched"):
        _check_base_cfg(rep)
    with rep.guard("rl cfgs"):
        _check_rl_cfgs(rep)
    with rep.guard("warm start on the init checkpoint"):
        _check_warm_start(rep)
    with rep.guard("widened pool"):
        _check_pool(rep)


def _percept_term_ok(term) -> bool:
    from duck_sumo.perception import opponent_percept

    return (term.func is opponent_percept and term.params == {"viewer": "robot"} and term.noise is None
            and term.clip is None and term.scale is None and term.delay_max_lag == 0 and term.history_length == 0)


def _check_aware_cfg(rep: Report, play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    from duck_sumo import aware
    from duck_sumo.opponent import SumoOpponentActionCfg

    tag = "aware play" if play else "aware train"
    cfg = load_env_cfg(aware.AWARE_TASK_ID, play=play)
    base_cfg = load_env_cfg(C.TASK_ID, play=play)

    actor, base_actor = cfg.observations["actor"], base_cfg.observations["actor"]
    names = list(actor.terms)
    rep.check(f"[{tag}] actor terms = base terms + [{PERCEPT_TERM}] (last)", names == list(base_actor.terms) + [PERCEPT_TERM],
              str(names))
    rep.check(f"[{tag}] actor percept term: viewer robot, no noise/delay/history",
              _percept_term_ok(actor.terms[PERCEPT_TERM]) and actor.history_length == base_actor.history_length,
              f"params {actor.terms[PERCEPT_TERM].params}, group history {actor.history_length}")
    rep.check(f"[{tag}] actor obs = {C.OBS_DIM} + {C.PERCEPT_DIM} = {aware.AWARE_OBS_DIM}",
              aware.AWARE_OBS_DIM == WIDE == 69 and not base_actor.history_length,
              "the base terms are the tug's 61 (s1 measures the 69)")
    critic, base_critic = cfg.observations["critic"].terms, base_cfg.observations["critic"].terms
    rep.check(f"[{tag}] critic terms = base terms + [{PERCEPT_TERM}]",
              list(critic) == list(base_critic) + [PERCEPT_TERM] and _percept_term_ok(critic[PERCEPT_TERM]),
              str(list(critic)))
    rep.check(f"[{tag}] actor and critic percept cfgs are separate objects",
              actor.terms[PERCEPT_TERM] is not critic[PERCEPT_TERM])

    opp = cfg.actions.get("opponent")
    want_pool = (os.environ.get("SUMO_POOL_DIR") if play else None) or aware.AWARE_POOL_DIR
    rep.check(f"[{tag}] opponent: percept mode, pool from {want_pool}",
              isinstance(opp, SumoOpponentActionCfg) and opp.percept is True and opp.pool_dir == want_pool
              and opp.twist_command_name == "twist_opp" and list(cfg.actions) == list(base_cfg.actions),
              f"{type(opp).__name__} percept={getattr(opp, 'percept', None)} pool_dir={getattr(opp, 'pool_dir', None)}")
    same = {k: (list(getattr(cfg, k)), list(getattr(base_cfg, k))) for k in ("terminations", "rewards", "events", "commands")}
    diff = {k: v for k, v in same.items() if v[0] != v[1]}
    rep.check(f"[{tag}] terminations/rewards/events/commands are the base task's", not diff, str(diff) if diff else "same")
    rep.check(f"[{tag}] episode/num_envs are the base task's",
              cfg.episode_length_s == base_cfg.episode_length_s and cfg.scene.num_envs == base_cfg.scene.num_envs,
              f"{cfg.episode_length_s} s, {cfg.scene.num_envs} envs")


def _check_base_cfg(rep: Report) -> None:
    from microduck_challenges.tug_of_war.env import make_env_cfg
    from mjlab.tasks.registry import load_env_cfg

    for play in (False, True):
        tag = "base play" if play else "base train"
        cfg = load_env_cfg(C.TASK_ID, play=play)
        actor = list(cfg.observations["actor"].terms)
        rep.check(f"[{tag}] actor obs still the tug's 61-number terms (no {PERCEPT_TERM})",
                  actor == list(make_env_cfg(play=play).observations["actor"].terms) and PERCEPT_TERM not in actor,
                  str(actor))
        rep.check(f"[{tag}] critic has no {PERCEPT_TERM}", PERCEPT_TERM not in cfg.observations["critic"].terms)
        opp = cfg.actions["opponent"]
        rep.check(f"[{tag}] opponent percept False", getattr(opp, "percept", None) is False,
                  f"percept={getattr(opp, 'percept', None)}, pool_dir={opp.pool_dir}")


def _check_rl_cfgs(rep: Report) -> None:
    from mjlab.tasks.registry import load_rl_cfg

    from duck_sumo import aware

    rl, rb = load_rl_cfg(aware.AWARE_TASK_ID), load_rl_cfg(C.TASK_ID)
    rep.check("aware RL cfg: AwareActor, experiment sumo_aware",
              rl.actor.class_name == AWARE_ACTOR and rl.experiment_name == aware.AWARE_EXPERIMENT_NAME == "sumo_aware",
              f"{rl.actor.class_name}, {rl.experiment_name}")
    keep = ("save_interval", "num_steps_per_env", "max_iterations", "logger")
    got = {k: getattr(rl, k) for k in keep} | {"gamma": rl.algorithm.gamma, "lr": rl.algorithm.learning_rate,
                                               "entropy": rl.algorithm.entropy_coef, "critic": rl.critic}
    want = {k: getattr(rb, k) for k in keep} | {"gamma": rb.algorithm.gamma, "lr": rb.algorithm.learning_rate,
                                                "entropy": rb.algorithm.entropy_coef, "critic": rb.critic}
    rep.check("aware RL cfg: everything else is the base task's", got == want and rl.actor.hidden_dims == rb.actor.hidden_dims
              and rl.actor.distribution_cfg == rb.actor.distribution_cfg, str({k: v for k, v in got.items() if k != "critic"}))
    rep.check("base RL cfg untouched (WalkerActor, sumo)", rb.actor.class_name == base.WALKER_ACTOR
              and rb.experiment_name == C.EXPERIMENT_NAME, f"{rb.actor.class_name}, {rb.experiment_name}")


def _check_warm_start(rep: Report) -> None:
    import torch

    from duck_sumo import aware

    path = Path(aware.AWARE_INIT_CHECKPOINT).expanduser()
    if not rep.check("init checkpoint exists", path.is_file(), str(path)):
        return
    actor, ref, state = _init_models()
    width = int(state["mlp.0.weight"].shape[1])
    rep.check(f"init checkpoint is a {C.OBS_DIM}-input actor", width == C.OBS_DIM, f"{width} inputs")
    rep.check("AwareActor input 69", actor.obs_dim == WIDE and tuple(actor.mlp[0].weight.shape) == (C.HIDDEN_DIMS[0], WIDE),
              f"obs_dim {actor.obs_dim}, first layer {tuple(actor.mlp[0].weight.shape)}")

    torch.manual_seed(0)
    norm = ref.obs_normalizer
    x61 = norm._mean[0] + norm._std[0] * torch.randn(N_PARITY, width)  # at the checkpoint's own scale
    x69 = torch.cat((x61, EXTRA_SCALE * torch.randn(N_PARITY, WIDE - width)), dim=-1)
    err = float((_run(actor, x69) - _run(ref, x61)).abs().max())
    rep.check(f"AwareActor == 61-input actor within {PARITY_TOL} (random percept)", err <= PARITY_TOL, f"max |diff| {err:.2e}")
    x69z = torch.cat((x61, torch.zeros(N_PARITY, WIDE - width)), dim=-1)
    err = float((_run(actor, x69) - _run(actor, x69z)).abs().max())
    rep.check("AwareActor ignores the percept at iteration 0", err <= PARITY_TOL, f"max |diff| {err:.2e}")

    w = actor.mlp[0].weight.detach()
    an = actor.obs_normalizer
    pads = (bool((w[:, width:] == 0).all()) and bool((an._mean[0, width:] == 0).all())
            and bool((an._var[0, width:] == 1).all()) and bool((an._std[0, width:] == 1).all()))
    kept = (torch.equal(an._mean[0, :width], norm._mean[0]) and torch.equal(an._std[0, :width], norm._std[0])
            and int(an.count) == int(norm.count))
    rep.check("new columns zero, normalizer pad mean 0 / var 1 / std 1", pads)
    rep.check("old normalizer statistics and count kept", kept, f"count {int(an.count)}")
    std, std_ref = actor.distribution.std_param.detach(), state["distribution.std_param"]
    rep.check(f"action std copied, clamped to {C.MAX_ACTION_STD}", torch.equal(std, std_ref.clamp(max=C.MAX_ACTION_STD)),
              f"checkpoint max {float(std_ref.max()):.3f} -> {float(std.max()):.3f}")


def _check_pool(rep: Report) -> None:
    import torch
    from microduck_challenges.sock_heist_6m.walker import WALKER
    from microduck_challenges.tug_of_war.opponent import load_actor

    from duck_sumo import aware
    from duck_sumo.opponent import SLOT_ITER_SEED, SlotPool, find_pool_file

    def pool(width: int) -> SlotPool:
        return SlotPool(C.POOL_SIZE, "cpu", torch.zeros(C.POOL_SIZE, dtype=torch.long),
                        torch.zeros(C.POOL_SIZE, dtype=torch.bool), obs_dim=width)

    torch.manual_seed(1)
    walker = load_actor(WALKER).eval()
    x61 = walker[0].mean + walker[0].std * torch.randn(N_PARITY, C.OBS_DIM)
    xa = torch.cat((x61, EXTRA_SCALE * torch.randn(N_PARITY, C.PERCEPT_DIM)), dim=-1)
    xb = torch.cat((x61, -EXTRA_SCALE * torch.randn(N_PARITY, C.PERCEPT_DIM)), dim=-1)
    every = {s: torch.full((N_PARITY,), s, dtype=torch.long) for s in range(C.POOL_SIZE)}

    p69 = pool(WIDE)
    p69.load_sequential(C.SLOT_ANCHOR_WALKER, walker, SLOT_ITER_SEED, "anchor_walker")
    with torch.no_grad():
        want = walker(x61)
    err = float((p69.act(xa, every[0]) - want).abs().max())
    err_ab = float((p69.act(xa, every[0]) - p69.act(xb, every[0])).abs().max())
    rep.check("61-input walker slot in a 69 pool == walker, ignores the percept",
              err <= PARITY_TOL and err_ab <= PARITY_TOL, f"max |diff| {err:.2e}, percept a vs b {err_ab:.2e}")

    path = Path(aware.AWARE_INIT_CHECKPOINT).expanduser()
    if path.is_file():
        actor, ref, _ = _init_models()
        p69.load_mlp_model(C.RING_SLOTS[0], ref, 0, "init_61")
        err = float((p69.act(xa, every[C.RING_SLOTS[0]]) - _run(ref, x61)).abs().max())
        err_ab = float((p69.act(xa, every[C.RING_SLOTS[0]]) - p69.act(xb, every[C.RING_SLOTS[0]])).abs().max())
        rep.check("61-input init checkpoint slot ignores the percept", err <= PARITY_TOL and err_ab <= PARITY_TOL,
                  f"max |diff| {err:.2e}, percept a vs b {err_ab:.2e}")
        s = p69.push(actor, C.SNAPSHOT_INTERVAL)  # another iteration than init_61's: a new slot, not a re-save
        err = float((p69.act(xa, every[s]) - _run(actor, xa)).abs().max())
        rep.check("69-input AwareActor snapshot == AwareActor", err <= PARITY_TOL and s != C.RING_SLOTS[0],
                  f"slot {s}, max |diff| {err:.2e}")

    found = find_pool_file(aware.AWARE_POOL_DIR)
    if not rep.check("a pool file at AWARE_POOL_DIR", found is not None,
                     f"{found}" if found else f"none at {aware.AWARE_POOL_DIR}: training would start from the seeded pool"):
        return
    state = torch.load(found, map_location="cpu", weights_only=True)
    width = int(state["dims"][0])
    rep.info("init pool file", f"{found.name}: {width} inputs, slots {[n for n, f in zip(state['names'], state['slot_filled'].tolist()) if f]}")
    wide = pool(WIDE)
    wide.load_state_dict(state)
    filled = [s for s in range(C.POOL_SIZE) if bool(wide.slot_filled[s])]
    slots = torch.tensor(filled)[torch.randint(0, len(filled), (N_PARITY,))]
    if width == C.OBS_DIM:
        narrow = pool(C.OBS_DIM)
        narrow.load_state_dict(state)
        err = float((wide.act(xa, slots) - narrow.act(x61, slots)).abs().max())
        rep.check("init pool file widened to 69 acts as the 61-wide pool", err <= PARITY_TOL and wide.names == narrow.names,
                  f"slots {wide.describe()}, max |diff| {err:.2e}")
    else:
        rep.info("init pool file", f"already {width} wide: no widening to compare")
    try:
        pool(C.OBS_DIM).load_state_dict(wide.state_dict())
        refused = ""
    except ValueError as e:
        refused = str(e)
    rep.check("a 69-wide pool file is refused by a 61-wide pool", bool(refused), refused[:160])


# === S1: GPU, a short rollout =====================================================================


def s1(args, rep: Report) -> None:
    if not base.gpu_budget(rep, S1_NEED_GB, args.force_gpu):
        return
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch

    if not rep.check("CUDA available", torch.cuda.is_available(), f"device {args.device}"):
        return

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import TerminationTermCfg
    from mjlab.tasks.registry import load_env_cfg
    from tensordict import TensorDict

    from duck_sumo import aware

    aware.register()
    cfg = load_env_cfg(aware.AWARE_TASK_ID)
    cfg.scene.num_envs = args.num_envs
    cfg.terminations["smoke_probe"] = TerminationTermCfg(func=base._probe_cls(), time_out=False)
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rep.info("env built", f"{args.num_envs} envs in {time.time() - t0:.0f} s")
    n = env.num_envs
    obs, _ = env.reset()

    am = env.action_manager
    opp = am.get_term("opponent")
    actor_shape = tuple(obs["actor"].shape)
    rep.check(f"shapes: actor obs {WIDE}, action {C.ACT_DIM}, opponent action 0",
              actor_shape == (n, WIDE) and am.total_action_dim == C.ACT_DIM and opp.action_dim == 0,
              f"actor {actor_shape}, critic {tuple(obs['critic'].shape)}, action {am.total_action_dim}")
    om = env.observation_manager
    terms, dims = om.active_terms["actor"], om.group_obs_term_dim["actor"]
    rep.check(f"actor's last term is {PERCEPT_TERM} ({C.PERCEPT_DIM})", terms[-1] == PERCEPT_TERM
              and tuple(dims[-1]) == (C.PERCEPT_DIM,), f"{list(zip(terms, [tuple(d) for d in dims]))[-3:]}")
    with torch.inference_mode():
        opp_obs = opp.observe()
    rep.check(f"opponent pool and observation {WIDE} wide", opp.pool.dims[0] == WIDE and tuple(opp_obs.shape) == (n, WIDE),
              f"pool {opp.pool.dims[0]}, observe {tuple(opp_obs.shape)}")
    rep.info("opponent pool", opp.pool.describe())
    rep.check("pool started from AWARE_POOL_DIR (holds snapshots)", any(nm.startswith("snap_it") for nm in opp.pool.names),
              f"{aware.AWARE_POOL_DIR}")
    probe = env.termination_manager._term_cfgs[env.termination_manager.active_terms.index("smoke_probe")].func

    learner = ref = None
    if args.learner == "aware":
        learner, ref, _ = _init_models()
        learner, ref = learner.to(env.device), ref.to(env.device)
    zeros = torch.zeros(n, C.ACT_DIM, device=env.device)

    after = C.steps(VALID_AFTER_S)
    valid_sum = valid_n = opp_valid_sum = 0.0
    bad_steps, parity_err, unit_err, range_bad = 0, 0.0, 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        for t in range(1, args.steps + 1):
            if learner is not None:
                action = learner(TensorDict({"actor": obs["actor"]}, batch_size=[n]))
                live = ref(TensorDict({"actor": obs["actor"][:, :C.OBS_DIM]}, batch_size=[n]))
                parity_err = max(parity_err, float((action - live).abs().max()))
            else:
                action = zeros
            obs, rew, terminated, truncated, _ = env.step(action)
            finite = all(bool(torch.isfinite(v).all()) for v in (obs["actor"], obs["critic"], rew))
            bad_steps += 0 if finite else 1
            p = obs["actor"][:, PERCEPT]
            valid = p[:, 0]
            range_bad += int(((valid != 0) & (valid != 1)).sum() + (p[:, 3] < 0).sum()
                             + (p[:, 3] > C.CAM_MAX_RANGE_M + 1e-6).sum() + (p[:, 4] < 0).sum() + (p[:, 4] > 1).sum())
            on = valid > 0
            if on.any():
                unit_err = max(unit_err, float((p[on, 1] ** 2 + p[on, 2] ** 2 - 1).abs().max()))
            unit_err = max(unit_err, float((p[:, 6] ** 2 + p[:, 7] ** 2 - 1).abs().max()))
            if t > after:
                valid_sum += float(valid.sum())
                valid_n += n
                opp_valid_sum += float(opp.observe()[:, C.OBS_DIM].sum())
    torch.cuda.synchronize()
    rep.info("rollout", f"{args.steps} steps x {n} envs in {time.time() - t0:.1f} s, learner = {args.learner}")

    rep.check("no NaN/inf in obs or reward", bad_steps == 0, f"{bad_steps} bad steps of {args.steps}")
    if learner is not None:
        rep.check(f"AwareActor == 61-input actor on the rollout's observations (within {GPU_PARITY_TOL})",
                  parity_err <= GPU_PARITY_TOL, f"max |diff| {parity_err:.2e}")
    frac = valid_sum / max(valid_n, 1.0)
    rep.check(f"learner percept valid in > {VALID_PASS_FRAC:.0%} of env-steps after {VALID_AFTER_S:.0f} s",
              frac > VALID_PASS_FRAC, f"{frac:.1%}")
    rep.info("opponent percept valid fraction", f"{opp_valid_sum / max(valid_n, 1.0):.1%} (after {VALID_AFTER_S:.0f} s)")
    rep.check("percept values in range (valid 0/1, distance, age)", range_bad == 0, f"{range_bad} out-of-range values")
    rep.check("percept sin/cos pairs on the unit circle", unit_err <= UNIT_TOL, f"max |s^2 + c^2 - 1| {unit_err:.1e}")
    counts = {C.OUTCOME_NAMES[i]: int(c) for i, c in enumerate(probe.outcomes.tolist()) if i != C.OUT_NONE and c}
    rep.info("outcomes (all bouts, first bouts included)", json.dumps(counts) if counts else "none ended")
    rep.info("cuda memory", f"max reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB (torch only)")
    env.close()


# === S3: GPU, the training path through train_sumo_aware.py =======================================


def _onnx_io(path: Path) -> tuple[list, list] | None:
    """(input dims, output dims) of an ONNX file, or None without the onnx package / file."""
    try:
        import onnx

        g = onnx.load(str(path)).graph

        def dims(v):
            return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]

        return [dims(i) for i in g.input], [dims(o) for o in g.output]
    except Exception:  # noqa: BLE001
        return None


def s3(args, rep: Report) -> None:
    import torch

    if not base.gpu_budget(rep, S3_NEED_GB, args.force_gpu):
        return
    from duck_sumo.aware import AWARE_TASK_ID

    exp = args.experiment
    log_root = ROOT / "logs" / "rsl_rl" / exp
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("MICRODUCK_WARM_START", None)  # a warm start would zero the resumed iteration
    train = [sys.executable, str(ROOT / "scripts" / "train_sumo_aware.py"), AWARE_TASK_ID,
             "--env.scene.num-envs", str(S3_ENVS), "--agent.save-interval", str(S3_SAVE),
             "--agent.logger", "tensorboard", "--agent.experiment-name", exp]
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # --- 1) a fresh run -------------------------------------------------------------------------
    before = {p.name for p in log_root.iterdir()} if log_root.is_dir() else set()
    rc, out = base._stream(train + ["--agent.max-iterations", str(S3_ITERS), "--agent.run-name", "s3"], env,
                           ROOT / "logs" / f"smoke_aware_s3_{stamp}.log", args.timeout)
    rep.check("s3 train exits 0", rc == 0, f"rc {rc}")
    actor_line = next((ln.strip() for ln in out.splitlines() if "[sumo_aware] actor <-" in ln), "")
    rep.check("warm start from the init checkpoint", f"{C.OBS_DIM} inputs widened to {WIDE}" in actor_line,
              actor_line or "no [sumo_aware] actor line")
    pool_line = next((ln.strip() for ln in out.splitlines() if "opponent pool <-" in ln), "")
    rep.check("opponent pool started from the init run (widened)", f"file widened to {WIDE})" in pool_line,
              pool_line[:240] or "no pool load line")
    run = base._new_run(log_root, before, "s3")
    if not rep.check("s3 run dir created", run is not None, str(run)):
        return
    last = S3_ITERS - 1
    saves = sorted({*range(0, S3_ITERS, S3_SAVE), last})
    missing = [f"model_{i}.pt" for i in saves if not (run / f"model_{i}.pt").is_file()]
    rep.check(f"checkpoints model_{{{','.join(map(str, saves))}}}.pt", not missing, f"missing {missing}" if missing else run.name)
    pools = [run / C.POOL_DIRNAME / C.POOL_FILE_FMT.format(it=i) for i in saves]
    missing = [p.name for p in pools if not p.is_file()]
    rep.check("pool files pool_it{N}.pt", not missing, f"missing {missing}" if missing else f"{[p.name for p in pools]}")
    iters = base._pool_iters(pools[-1]) if pools[-1].is_file() else None
    rep.check(f"pool_it{last}.pt holds every snapshot", iters is not None and set(saves) <= set(iters),
              f"filled slot iterations {iters}")
    if pools[-1].is_file():
        d = torch.load(pools[-1], map_location="cpu", weights_only=True)
        rep.check(f"pool file records {WIDE} inputs", int(d["dims"][0]) == WIDE, f"dims {d['dims']}")
    with rep.guard("selfplay_table.json"):
        data = json.loads((run / C.SELFPLAY_TABLE).read_text())
        rep.check("selfplay_table.json", data.get("iteration") == last and len(data.get("pool", [])) == C.POOL_SIZE,
                  f"iteration {data.get('iteration')}, pool {[r['name'] for r in data.get('pool', [])]}")
    io = _onnx_io(run / f"{run.name}.onnx")
    if io is None:
        rep.info("onnx", f"{run.name}.onnx unreadable here (no onnx package or no file)")
    else:
        rep.check(f"exported ONNX is obs[1,{WIDE}] -> [1,{C.ACT_DIM}]", io == ([[1, WIDE]], [[1, C.ACT_DIM]]), str(io))
    tags, how = base._tags(run)
    want = ("SelfPlay/score/all", "SelfPlay/score/anchor_walker", "SelfPlay/engagement", "SelfPlay/pool/size")
    rep.check("SelfPlay/* in the event file", all(w in tags for w in want),
              f"{len([t for t in tags if t.startswith('SelfPlay/')])} SelfPlay tags ({how})")
    rep.check("Episode_Termination/* in the event file",
              all(f"Episode_Termination/{k}" in tags for k in base.EXPECTED_TERMINATIONS))
    pushes = re.findall(r"\[sumo\] it (\d+): learner -> pool slot (\d+)", out)
    rep.check("runner pushed a snapshot on every save", {int(i) for i, _ in pushes} >= set(saves), str(pushes))
    rep.check("actor frozen through the critic warm-up", f"actor frozen until iteration {C.ACTOR_FREEZE_ITERS}" in out)

    # --- 2) a short resume from the last checkpoint ------------------------------------------------
    before = {p.name for p in log_root.iterdir()}
    resume = train + ["--agent.max-iterations", str(S3_RESUME_ITERS), "--agent.run-name", "s3_resume",
                      "--agent.resume", "True", "--agent.load-run", f"{re.escape(run.name)}$",
                      "--agent.load-checkpoint", rf"model_{last}\.pt$"]
    rc, out = base._stream(resume, env, ROOT / "logs" / f"smoke_aware_s3_resume_{stamp}.log", args.timeout)
    rep.check("s3 resume exits 0", rc == 0, f"rc {rc}")
    rep.check("resume loaded the checkpoint", f"model_{last}.pt" in out and "Loading model checkpoint" in out)
    rep.check("resume restored the pool", "opponent pool <-" in out and C.POOL_FILE_FMT.format(it=last) in out)
    run2 = base._new_run(log_root, before, "s3_resume")
    if not rep.check("resume run dir created", run2 is not None, str(run2)):
        return
    end = last + S3_RESUME_ITERS - 1  # rsl_rl re-runs the loaded iteration index
    saves2 = sorted({*(i for i in range(last, end + 1) if i % S3_SAVE == 0), end})
    missing = [f"model_{i}.pt" for i in saves2 if not (run2 / f"model_{i}.pt").is_file()]
    rep.check("resume checkpoints continue the iteration count", not missing,
              f"missing {missing}" if missing else f"{[f'model_{i}.pt' for i in saves2]}")
    p_end = run2 / C.POOL_DIRNAME / C.POOL_FILE_FMT.format(it=end)
    iters2 = base._pool_iters(p_end) if p_end.is_file() else None
    rep.check("resumed pool kept the first run's snapshots", iters2 is not None and (set(saves) | {end}) <= set(iters2),
              f"{p_end.name}: filled slot iterations {iters2}")
    rep.info("s3 logs", f"{run} and {run2}; console copies in {ROOT / 'logs'}/smoke_aware_s3_*{stamp}.log")


# --- CLI -----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smoke_aware.py", description="Aware sumo fighter smoke tests (s0 CPU, s1/s3 GPU).")
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("s0", help="CPU: registration, cfgs, warm start on the init checkpoint, widened pool parity")
    a1 = sub.add_parser("s1", help="GPU: 16 envs x 300 steps, no PPO")
    a1.add_argument("--num-envs", type=int, default=16)
    a1.add_argument("--steps", type=int, default=300)
    a1.add_argument("--device", default="cuda:0")
    a1.add_argument("--learner", choices=("aware", "zero"), default="aware",
                    help="learner action: AwareActor's deterministic mean on the init checkpoint (default) or zeros")
    a1.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    a3 = sub.add_parser("s3", help="GPU: train_sumo_aware.py 64 envs x 6 iterations + a 2-iteration resume")
    a3.add_argument("--experiment", default="sumo_aware_smoke")
    a3.add_argument("--timeout", type=float, default=2400.0, help="seconds per training subprocess")
    a3.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    args = p.parse_args(argv)

    if args.stage == "s0":
        # CPU only, whatever the shell exports: nothing in s0 may touch the production GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(ROOT)
    rep = Report()
    print(f"== smoke_aware {args.stage} (Mjlab-Sumo-Aware-MicroDuck) from {ROOT} ==", flush=True)
    with rep.guard(f"{args.stage} crashed"):
        {"s0": s0, "s1": s1, "s3": s3}[args.stage](args, rep)
    return rep.summary(f"aware {args.stage}")


if __name__ == "__main__":
    sys.exit(main())
