"""Smoke tests for the sumo brain (duck_sumo/brain.py, docs/brain.md). Run from the repo root on the server:

    cd ~/Developer/microduck_sumo; conda activate duck-sumo; export PYTHONPATH=$PWD
    python scripts/smoke_brain.py s0   # CPU only (forces CUDA_VISIBLE_DEVICES=""): registration, env and RL
                                       # cfgs, static shapes, the low level vs load_actor, the opponent pool,
                                       # the command law, the base sumo task unchanged
    python scripts/smoke_brain.py s1   # GPU, 16 envs x 300 steps per phase, no PPO: (a) zero brain vs a
                                       # standing opponent, (b) the scripted percept pilot vs a standing
                                       # opponent, (c) the scripted percept pilot vs the pool
    python scripts/smoke_brain.py s3   # GPU, train_sumo_brain.py 64 envs x 6 iterations, then a 2-iteration resume

Same conventions as scripts/smoke.py, whose reporting, GPU budget guard and log helpers it imports: one
`[PASS]`/`[FAIL]` line per check, `[INFO]` lines are measurements, exit code 0 only when every check
passed, `--force-gpu` skips the budget refusal (used without Ollama + 15.4 GB + need <= 23 GB).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import smoke as base  # noqa: E402  scripts/smoke.py: stdlib + duck_sumo.constants at import
from duck_sumo import constants as C  # noqa: E402  stdlib only

Report = base.Report

# --- What the checks expect ---------------------------------------------------------------------------
BRAIN_CRITIC_EXTRA = ("percept", "odom_vel", "brain_target", "brain_phase")
BRAIN_REWARDS = ("win", "loss", "draw", "push", "twist_change")
PARITY_TOL = 1e-6          # the low level against load_actor on the same file: the same weights
STD_TAG = "Policy/mean_std"   # rsl_rl's logger: the std of the update's last minibatch, before BrainRunner's
STD_TOL = 0.05               # clamp runs, so it may read one update's drift over the cap

S1_NEED_GB = 1.5           # as smoke.py's s1 (16 envs); the brain's nets are smaller than the fighter's
S3_NEED_GB = 2.5
S3_ENVS, S3_ITERS, S3_SAVE, S3_RESUME_ITERS = 64, 6, 2, 2

# s1 thresholds
ZERO_DRIFT_M = 0.10        # (a) "roughly in place": the trunk's largest xy excursion from its spawn
ZERO_PLACE_FRAC = 0.80
ZERO_UP_FRAC = 0.90        # (a) "stays up": never a confirmed down (referee's hold) and no loss in the bout
GAP_WINDOW_S = 3.0         # (b) from the bout's start, settle included: the brain only moves after it,
GAP_SHRINK_M = 0.02        #     and its first detection can take a 2 Hz frame
GAP_PASS_FRAC = 0.80
CONTACT_WINDOW_S = 5.0
CONTACT_PASS_FRAC = 0.50
EXACT_TOL = 1e-5           # the env's hold / EMA / mirror against the pure law


# === S0: CPU ===========================================================================================


def _qual(f) -> str:
    return getattr(f, "__qualname__", type(f).__qualname__)


def _fingerprint(cfg) -> dict:
    """Names, types, functions, weights and parameter keys of an env cfg: what a brain edit leaking into
    the base task's cfg would change."""

    def terms(d):
        return [(k, _qual(v.func), sorted(v.params)) for k, v in d.items()]

    jp = cfg.actions.get("joint_pos")
    return {
        "actions": [(k, type(v).__qualname__) for k, v in cfg.actions.items()],
        "joint_pos": None if jp is None else (tuple(jp.actuator_names), jp.scale, jp.use_default_offset),
        "opponent_pool_dir": getattr(cfg.actions.get("opponent"), "pool_dir", None),
        "commands": [(k, type(v).__qualname__) for k, v in cfg.commands.items()],
        "twist_ranges": repr(cfg.commands["twist"].ranges),
        "actor": terms(cfg.observations["actor"].terms),
        "critic": terms(cfg.observations["critic"].terms),
        "rewards": [(k, _qual(v.func), float(v.weight), sorted(v.params)) for k, v in cfg.rewards.items()],
        "terminations": terms(cfg.terminations),
        "events": [(k, _qual(v.func)) for k, v in cfg.events.items()],
        "curriculum": [(k, _qual(v.func), sorted(v.params)) for k, v in cfg.curriculum.items()],
        "sensors": [s.name for s in cfg.scene.sensors],
        "episode_s": cfg.episode_length_s,
        "num_envs": cfg.scene.num_envs,
    }


def _diff(a: dict, b: dict) -> str:
    keys = [k for k in a if a.get(k) != b.get(k)]
    return "identical" if not keys else "differs in " + ", ".join(keys)


def s0(args, rep: Report) -> None:
    import importlib

    for mod in ("perception", "brain", "tasks"):
        with rep.guard(f"import duck_sumo.{mod}"):
            importlib.import_module(f"duck_sumo.{mod}")  # tasks registers the base sumo task
            rep.check(f"import duck_sumo.{mod}", True)

    import torch
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_runner_cls

    from duck_sumo import brain as B
    from duck_sumo.env import make_sumo_env_cfg
    from duck_sumo.runner import SumoRunner

    rep.info("torch", f"{torch.__version__}, cuda visible: {torch.cuda.is_available()}")

    # The base task as it stands before the brain registers, built fresh and as registered.
    before = {}
    with rep.guard("base cfg fingerprint before the brain"):
        for play in (False, True):
            before[play] = (_fingerprint(make_sumo_env_cfg(play=play)), _fingerprint(load_env_cfg(C.TASK_ID, play=play)))
        rep.check("base cfg fingerprinted before the brain registers", True)

    with rep.guard("brain registration"):
        B.register()
        B.register()  # idempotent: no "already registered"
        tasks = list_tasks()
        for tid in (B.BRAIN_TASK_ID, B.BRAIN_PLAY_TASK_ID):
            rep.check(f"registered {tid}", tid in tasks, f"{len(tasks)} tasks registered")
            if tid in tasks:
                rep.check(f"{tid} runner is BrainRunner", load_runner_cls(tid) is B.BrainRunner, str(load_runner_cls(tid)))
        rep.check("second register() is a no-op", True)
        rep.check("BrainRunner: a SumoRunner with its own learn (no warm-up) and save (no snapshot push)",
                  issubclass(B.BrainRunner, SumoRunner) and B.BrainRunner.learn is not SumoRunner.learn
                  and B.BrainRunner.save is not SumoRunner.save)

    for play in (False, True):
        with rep.guard(f"brain env cfg ({'play' if play else 'train'})"):
            _check_brain_cfg(rep, play)
    with rep.guard("brain rl cfg"):
        _check_brain_rl(rep)
    with rep.guard("low level"):
        _check_low_level(rep)
    with rep.guard("opponent pool"):
        _check_pool_dir(rep)
    with rep.guard("command law"):
        _check_law(rep)

    with rep.guard("base sumo task unchanged"):
        from duck_sumo.pilot import SumoPilotCommandCfg

        for play in (False, True):
            tag = "play" if play else "train"
            fresh, registered = _fingerprint(make_sumo_env_cfg(play=play)), _fingerprint(load_env_cfg(C.TASK_ID, play=play))
            rep.check(f"[{tag}] fresh base cfg unchanged by the brain", fresh == before[play][0], _diff(before[play][0], fresh))
            rep.check(f"[{tag}] registered base cfg unchanged by the brain", registered == before[play][1],
                      _diff(before[play][1], registered))
        cfg = load_env_cfg(C.TASK_ID)
        rep.check("base actions still [joint_pos, opponent]", list(cfg.actions) == ["joint_pos", "opponent"], str(list(cfg.actions)))
        rep.check("base twist still the learner's pilot", isinstance(cfg.commands["twist"], SumoPilotCommandCfg),
                  type(cfg.commands["twist"]).__name__)
        rep.check("base runner still SumoRunner", load_runner_cls(C.TASK_ID) is SumoRunner, str(load_runner_cls(C.TASK_ID)))


def _check_brain_cfg(rep: Report, play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    from duck_sumo import brain as B
    from duck_sumo.env import make_sumo_env_cfg
    from duck_sumo.opponent import SumoOpponentActionCfg
    from duck_sumo.perception import opponent_percept
    from duck_sumo.pilot import SumoPilotCommandCfg

    tag = "play" if play else "train"
    cfg = load_env_cfg(B.BRAIN_TASK_ID, play=play)
    sumo = make_sumo_env_cfg(play=play)

    # Actions: the brain's 3 numbers, then the opponent (0).
    rep.check(f"[{tag}] actions == [{B.BRAIN_ACTION}, opponent]", list(cfg.actions) == [B.BRAIN_ACTION, "opponent"],
              str(list(cfg.actions)))
    a = cfg.actions[B.BRAIN_ACTION]
    learner = sumo.actions["joint_pos"]
    rep.check(f"[{tag}] brain action term", isinstance(a, B.BrainTwistActionCfg) and a.entity_name == "robot"
              and a.period_steps == B.BRAIN_PERIOD_STEPS == 5 and tuple(a.twist_limits) == B.TWIST_LIMITS
              and base._eq(a.cmd_alpha, B.CMD_ALPHA) and a.squash == B.SQUASH and a.settle_steps == C.SETTLE_STEPS,
              f"period {a.period_steps}, limits {tuple(a.twist_limits)}, alpha {a.cmd_alpha}, squash {a.squash}")
    rep.check(f"[{tag}] low level servos = the learner's joint_pos", tuple(a.actuator_names) == tuple(learner.actuator_names)
              and a.scale == learner.scale and a.use_default_offset == learner.use_default_offset and a.clip is None,
              f"actuators {tuple(a.actuator_names)}, scale {a.scale}")
    rep.check(f"[{tag}] low level path", a.low_level_onnx == str(B.LOW_LEVEL_ONNX), a.low_level_onnx)
    opp = cfg.actions["opponent"]
    rep.check(f"[{tag}] opponent = the pool term on the static brain pool",
              isinstance(opp, SumoOpponentActionCfg) and opp.pool_dir == B.BRAIN_POOL_DIR and opp.twist_command_name == "twist_opp",
              f"pool_dir {opp.pool_dir}")
    rep.check(f"[{tag}] action dim 3 (brain 3 + opponent 0, static)", B.BRAIN_ACTION_DIM == 3, "live shapes: s1")

    # Observations.
    actor = cfg.observations["actor"].terms
    want = [name for name, _ in B.ACTOR_LAYOUT]
    rep.check(f"[{tag}] actor terms {want}", list(actor) == want, str(list(actor)))
    sumo_actor = sumo.observations["actor"].terms
    funcs_ok = (actor["percept"].func is opponent_percept and actor["percept"].params.get("viewer") == "robot"
                and actor["projected_gravity"].func is sumo_actor["projected_gravity"].func
                and actor["base_ang_vel"].func is sumo_actor["base_ang_vel"].func
                and actor["projected_gravity"].noise is not None and actor["base_ang_vel"].noise is not None
                and actor["twist"].func is B.brain_twist and actor["odom_vel"].func is B.odom_velocity)
    rep.check(f"[{tag}] actor term functions (gravity / gyro = the sumo actor's, noise kept)", funcs_ok,
              ", ".join(f"{k}={_qual(v.func)}" for k, v in actor.items()))
    rep.check(f"[{tag}] actor obs 20 (static layout)", B.BRAIN_OBS_DIM == 20 and C.PERCEPT_DIM == 8,
              f"{dict(B.ACTOR_LAYOUT)} = {B.BRAIN_OBS_DIM}; live shape: s1")
    critic = cfg.observations["critic"].terms
    missing = [k for k in sumo.observations["critic"].terms if k not in critic]
    extra_missing = [k for k in BRAIN_CRITIC_EXTRA if k not in critic]
    rep.check(f"[{tag}] critic = the sumo critic + {list(BRAIN_CRITIC_EXTRA)}", not missing and not extra_missing,
              f"missing sumo {missing}, missing brain {extra_missing}; {len(critic)} terms")

    # Commands: `twist` mirrors the brain; the opponent's pilot stays.
    tw, to = cfg.commands["twist"], cfg.commands["twist_opp"]
    rep.check(f"[{tag}] twist is the brain mirror, twist_opp the opponent's pilot",
              isinstance(tw, B.BrainTwistCommandCfg) and tw.action_name == B.BRAIN_ACTION
              and isinstance(to, SumoPilotCommandCfg) and to.stand_gated and to.entity_name == "opponent",
              f"twist {type(tw).__name__}, twist_opp {type(to).__name__}")
    rep.check(f"[{tag}] mirror skips the viewer's joystick sliders",
              min(tw.ranges.lin_vel_x[1], tw.ranges.lin_vel_y[1], tw.ranges.ang_vel_z[1]) < 0.1, repr(tw.ranges))

    # Rewards, curricula, events, terminations.
    weights = {k: v.weight for k, v in cfg.rewards.items()}
    want_w = {"win": C.W_WIN, "loss": C.W_LOSS, "draw": C.W_DRAW, "push": C.W_PUSH, "twist_change": B.W_TWIST_CHANGE}
    rep.check(f"[{tag}] rewards {list(BRAIN_REWARDS)} only, sumo weights",
              set(weights) == set(BRAIN_REWARDS) and all(base._eq(weights[k], w) for k, w in want_w.items()), str(weights))
    dangling = [k for k, v in cfg.curriculum.items() if "reward_name" in v.params and v.params["reward_name"] not in cfg.rewards]
    rep.check(f"[{tag}] no curriculum ramps a dropped reward", not dangling, f"kept {list(cfg.curriculum)}; dangling {dangling}")
    rep.check(f"[{tag}] reset_action_history dropped", "reset_action_history" not in cfg.events)
    rep.check(f"[{tag}] terminations = the sumo's", list(cfg.terminations) == list(sumo.terminations), str(list(cfg.terminations)))
    rep.check(f"[{tag}] episode / envs = the sumo's", base._eq(cfg.episode_length_s, sumo.episode_length_s)
              and cfg.scene.num_envs == sumo.scene.num_envs, f"{cfg.episode_length_s} s, {cfg.scene.num_envs} envs")

    # Who still names the `twist` command: only terms that read the mirror on purpose.
    readers = []
    for group in ("actor", "critic"):
        readers += [f"obs/{group}/{k}" for k, v in cfg.observations[group].terms.items() if v.params.get("command_name") == "twist"]
    readers += [f"reward/{k}" for k, v in cfg.rewards.items() if v.params.get("command_name") == "twist"]
    readers += [f"termination/{k}" for k, v in cfg.terminations.items() if v.params.get("command_name") == "twist"]
    rep.check(f"[{tag}] only the critic's `command` reads `twist` (now the brain's smoothed twist)",
              readers in ([], ["obs/critic/command"]), str(readers))


def _check_brain_rl(rep: Report) -> None:
    from mjlab.tasks.registry import load_rl_cfg

    from duck_sumo import brain as B

    rl = load_rl_cfg(B.BRAIN_TASK_ID)
    dist = rl.actor.distribution_cfg or {}
    got = {"actor": rl.actor.class_name, "actor_hidden": tuple(rl.actor.hidden_dims), "critic_hidden": tuple(rl.critic.hidden_dims),
           "init_std": dist.get("init_std"), "std_type": dist.get("std_type"), "obs_norm": (rl.actor.obs_normalization, rl.critic.obs_normalization),
           "experiment": rl.experiment_name, "save_interval": rl.save_interval, "logger": rl.logger,
           "schedule": rl.algorithm.schedule, "lr": rl.algorithm.learning_rate, "gamma": rl.algorithm.gamma,
           "entropy": rl.algorithm.entropy_coef, "steps": rl.num_steps_per_env}
    want = {"actor": "MLPModel", "actor_hidden": B.BRAIN_ACTOR_HIDDEN, "critic_hidden": B.BRAIN_CRITIC_HIDDEN,
            "init_std": B.BRAIN_INIT_STD, "std_type": "scalar", "obs_norm": (True, True),
            "experiment": B.BRAIN_EXPERIMENT_NAME, "save_interval": B.BRAIN_SAVE_INTERVAL, "logger": "tensorboard",
            "schedule": "adaptive", "lr": B.BRAIN_LEARNING_RATE, "gamma": B.BRAIN_GAMMA,
            "entropy": B.BRAIN_ENTROPY_COEF, "steps": C.NUM_STEPS_PER_ENV}
    rep.check("brain RL cfg", got == want, str(got))


def _check_low_level(rep: Report) -> None:
    import torch
    from microduck_challenges.sock_heist_6m.walker import WALKER
    from microduck_challenges.tug_of_war.opponent import load_actor

    from duck_sumo import brain as B

    seq, name = B.load_low_level(B.LOW_LEVEL_ONNX)
    fell_back = name == "walker"
    rep.check("low level loads (walk-4096-v1, or walker.onnx when refused)", seq is not None,
              f"{B.LOW_LEVEL_ONNX} -> {name}" + (" (FALLBACK: walker.onnx; set SUMO_BRAIN_LOW_LEVEL)" if fell_back else ""))
    ref = load_actor(WALKER if fell_back else B.LOW_LEVEL_ONNX).eval()
    torch.manual_seed(0)
    norm = ref[0]
    x = norm.mean + norm.std * torch.randn(256, C.OBS_DIM)  # observations at the low level's own scale
    with torch.no_grad():
        err = float((seq(x) - ref(x)).abs().max())
        out = seq(x)
    rep.check(f"low level == load_actor on the same 61 numbers (<= {PARITY_TOL})", err <= PARITY_TOL
              and tuple(out.shape) == (256, C.ACT_DIM), f"max |diff| {err:.2e}, out {tuple(out.shape)}")
    seq2, name2 = B.load_low_level(Path(tempfile.gettempdir()) / "no_such_dir" / "policy.onnx")
    walker = load_actor(WALKER).eval()
    with torch.no_grad():
        err2 = float((seq2(x) - walker(x)).abs().max())
    rep.check("a refused low level falls back to walker.onnx", name2 == "walker" and err2 <= PARITY_TOL, f"{name2}, max |diff| {err2:.2e}")
    rep.check("BrainTwistActionCfg defaults to that path", B.BrainTwistActionCfg().low_level_onnx == str(B.LOW_LEVEL_ONNX))


def _check_pool_dir(rep: Report) -> None:
    import torch

    from duck_sumo import brain as B
    from duck_sumo.opponent import find_pool_file

    found = find_pool_file(B.BRAIN_POOL_DIR)
    if not rep.check("brain opponent pool found", found is not None,
                     f"{B.BRAIN_POOL_DIR} -> {found}" if found else f"no pool_it*.pt at {B.BRAIN_POOL_DIR} "
                     "(the brain would fight the seeded walkers only; set SUMO_BRAIN_POOL)"):
        return
    d = torch.load(found, map_location="cpu", weights_only=True)
    dims = list(d["dims"])
    rep.check("pool slots are 61-input fighters", dims[0] == C.OBS_DIM and dims[-1] == C.ACT_DIM, f"dims {dims}")
    filled = [f"{n}@{int(i)}" for n, i, f in zip(d["names"], d["slot_iter"].tolist(), d["slot_filled"].tolist()) if f]
    rep.info("brain opponents", f"{found.name}: {', '.join(filled)}")


def _check_law(rep: Report) -> None:
    import torch

    from duck_sumo import brain as B

    st = B.BrainCommandState(1, "cpu")
    st.reset(phase=torch.zeros(1, dtype=torch.long))
    changes, prev = [], st.target.clone()
    for k in range(11):
        st.step(torch.full((1, 3), 0.1 * (k + 1)))
        if not torch.equal(st.target, prev):
            changes.append(k)
        prev = st.target.clone()
    rep.check("hold: the target changes on ticks 0, 5, 10 only", changes == [0, 5, 10], str(changes))
    st.reset(phase=torch.zeros(1, dtype=torch.long))
    a = torch.tensor([[5.0, -5.0, 0.5]])
    for _ in range(60):
        st.step(a)
    tgt = B.squash_action(a, st.limits)
    rep.check("EMA converges to the held twist, inside the limits",
              float((st.twist - tgt).abs().max()) < 1e-4 and bool((st.twist.abs() <= st.limits + 1e-6).all()),
              f"twist {[round(v, 4) for v in st.twist[0].tolist()]}, target {[round(v, 4) for v in tgt[0].tolist()]}")


# === S1: GPU, three short rollouts ===================================================================


def _probe_cls():
    """A termination term appended after the referee: sees env._sumo before any reset clears it."""
    import torch
    from mjlab.managers import ManagerTermBase

    class BrainProbe(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(env)
            n, dev = env.num_envs, env.device
            self.first_touch = torch.full((n,), -1, dtype=torch.long, device=dev)
            self.down_ever = torch.zeros(n, dtype=torch.bool, device=dev)
            self.lost = torch.zeros(n, dtype=torch.bool, device=dev)
            self.over = torch.zeros(n, dtype=torch.bool, device=dev)
            self.outcomes = torch.zeros(len(C.OUTCOME_NAMES), dtype=torch.long, device=dev)
            self.never = torch.zeros(n, dtype=torch.bool, device=dev)
            self.t = 0

        def clear(self) -> None:
            self.first_touch.fill_(-1)
            self.down_ever.fill_(False)
            self.lost.fill_(False)
            self.over.fill_(False)
            self.outcomes.zero_()
            self.t = 0

        def __call__(self, env):
            st = env._sumo
            self.t += 1
            first = ~self.over  # each env's first bout of the phase
            self.first_touch.copy_(torch.where(first & (self.first_touch < 0) & st.contact_now,
                                               torch.full_like(self.first_touch, self.t), self.first_touch))
            # a confirmed down (the referee's hold), not a brush of a body on the floor while landing
            self.down_ever.logical_or_(first & (st.down_held_self >= C.DOWN_HOLD_STEPS))
            self.lost.logical_or_(first & st.loss)  # the referee clears st.loss when it resets the env
            self.outcomes.index_add_(0, st.outcome.long(), torch.ones_like(st.outcome, dtype=torch.long))
            self.over.logical_or_(st.outcome != C.OUT_NONE)
            return self.never

        def reset(self, env_ids=None):
            del env_ids

    return BrainProbe


def _run_phase(rep: Report, env, term, probe, policy, steps: int, stand: bool, tag: str, peaks) -> dict:
    """One rollout from a fresh reset. Checks the env's hold / EMA / mirror against the pure law on every
    step, and returns per-env measurements of each env's first bout."""
    import torch

    from duck_sumo import brain as B

    st = env._sumo
    n, dev = env.num_envs, env.device
    robot, opp = env.scene["robot"], env.scene["opponent"]
    sl = B.actor_slices()
    alpha = term.cfg.cmd_alpha

    def gap():
        return (robot.data.root_link_pos_w[:, :2] - opp.data.root_link_pos_w[:, :2]).norm(dim=-1)

    obs, _ = env.reset()
    if stand:
        st.stand.fill_(True)
    probe.clear()
    start = robot.data.root_link_pos_w[:, :2].clone()
    g0 = gap().clone()
    first_done = torch.full((n,), -1, dtype=torch.long, device=dev)
    max_disp = torch.zeros(n, device=dev)
    shrunk = torch.zeros(n, dtype=torch.bool, device=dev)
    min_gap = g0.clone()
    gap_steps = C.steps(GAP_WINDOW_S)
    m = {"bad": 0, "hold": 0, "ema": 0.0, "obs": 0.0, "mirror": 0.0, "cmd": 0.0, "tail": 0.0, "twist_max": 0.0,
         "valid": 0.0, "valid_n": 0, "vx": 0.0, "vx_n": 0}
    for t in range(1, steps + 1):
        prev_target, prev_twist = term.target.clone(), term.twist.clone()
        decides = term.state.ticks_to_decision() == 0
        action = policy(obs)
        obs, rew, terminated, truncated, _ = env.step(action)
        if stand:
            st.stand.fill_(True)  # the next bouts' opponents stand too
        done = terminated | truncated
        first_done = torch.where((first_done < 0) & done, torch.full_like(first_done, t), first_done)
        running = first_done < 0
        kept = ~done  # not reset this step: the term's state is this step's
        a = obs["actor"]
        m["bad"] += 0 if all(bool(torch.isfinite(v).all()) for v in (a, obs["critic"], rew)) else 1
        changed = (term.target != prev_target).any(-1) & kept
        m["hold"] += int((changed & ~decides).sum())
        if kept.any():
            expect = prev_twist + alpha * (term.target - prev_twist)
            m["ema"] = max(m["ema"], float((term.twist - expect).abs()[kept].max()))
            m["cmd"] = max(m["cmd"], float((term._command[:, :3] - term.twist).abs()[kept].max()))
        m["tail"] = max(m["tail"], float(term._command[:, 3:].abs().max()))
        m["obs"] = max(m["obs"], float((a[:, sl["twist"]] - term.twist).abs().max()))
        m["mirror"] = max(m["mirror"], float((env.command_manager.get_command("twist") - term.twist).abs().max()))
        m["twist_max"] = max(m["twist_max"], float(term.twist.abs().max()))
        live = running & (st.bout_step > C.SETTLE_STEPS)
        if live.any():
            m["valid"] += float(a[:, sl["percept"]][:, 0][live].sum())
            m["valid_n"] += int(live.sum())
            m["vx"] += float(term.twist[:, 0][live].sum())
            m["vx_n"] += int(live.sum())
        disp = (robot.data.root_link_pos_w[:, :2] - start).norm(dim=-1)
        max_disp = torch.where(running, torch.maximum(max_disp, disp), max_disp)
        if t <= gap_steps:
            g = gap()
            min_gap = torch.where(running, torch.minimum(min_gap, g), min_gap)
            shrunk |= running & (g < g0 - GAP_SHRINK_M)
        if peaks.ok:
            peaks.update()

    rep.check(f"[{tag}] no NaN/inf in obs or reward", m["bad"] == 0, f"{m['bad']} bad steps of {steps}")
    rep.check(f"[{tag}] held twist changes only on decision ticks", m["hold"] == 0, f"{m['hold']} off-tick changes")
    rep.check(f"[{tag}] smoothed twist follows robotd's EMA", m["ema"] < EXACT_TOL, f"max |diff| {m['ema']:.2e}")
    rep.check(f"[{tag}] low level command = smoothed twist, head/body 0", m["cmd"] < EXACT_TOL and m["tail"] == 0.0,
              f"twist |diff| {m['cmd']:.2e}, head/body max {m['tail']:.2e}")
    rep.check(f"[{tag}] actor obs twist slots = smoothed twist", m["obs"] < EXACT_TOL, f"max |diff| {m['obs']:.2e}")
    rep.check(f"[{tag}] `twist` command mirrors the smoothed twist", m["mirror"] < EXACT_TOL, f"max |diff| {m['mirror']:.2e}")
    counts = {C.OUTCOME_NAMES[i]: int(c) for i, c in enumerate(probe.outcomes.tolist()) if i != C.OUT_NONE and c}
    touched = (probe.first_touch >= 1) & (probe.first_touch <= C.steps(CONTACT_WINDOW_S))
    rep.info(f"[{tag}] outcomes (all bouts)", json.dumps(counts) if counts else "none ended")
    rep.info(f"[{tag}] behaviour", f"opponent track held {m['valid'] / max(m['valid_n'], 1):.0%} of live steps; mean commanded "
             f"vx {m['vx'] / max(m['vx_n'], 1):.3f} m/s; |twist| max {m['twist_max']:.3f}; contact within "
             f"{CONTACT_WINDOW_S:g} s in {int(touched.sum())}/{n}; first bouts ended {int((first_done >= 0).sum())}/{n}")
    return {"max_disp": max_disp, "down": probe.down_ever.clone(), "loss": probe.lost.clone(), "shrunk": shrunk, "touched": touched,
            "g0": g0, "min_gap": min_gap, "first_touch": probe.first_touch.clone(), "twist_max": m["twist_max"]}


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

    from duck_sumo import brain as B

    B.register()
    cfg = load_env_cfg(B.BRAIN_TASK_ID)
    cfg.scene.num_envs = args.num_envs
    cfg.terminations["smoke_probe"] = TerminationTermCfg(func=_probe_cls(), time_out=False)
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rep.info("env built", f"{args.num_envs} envs in {time.time() - t0:.0f} s")
    n = env.num_envs
    am, tm = env.action_manager, env.termination_manager
    term, opp_term = am.get_term(B.BRAIN_ACTION), am.get_term("opponent")
    probe = tm._term_cfgs[tm.active_terms.index("smoke_probe")].func
    rep.info("low level", term.low_level_name)
    rep.info("opponent pool", opp_term.pool.describe())

    with torch.inference_mode():
        obs, _ = env.reset()
    actor_shape = tuple(obs["actor"].shape)
    rep.check("shapes: actor obs 20, action 3 (brain 3, opponent 0)",
              actor_shape == (n, B.BRAIN_OBS_DIM) and am.total_action_dim == B.BRAIN_ACTION_DIM
              and term.action_dim == B.BRAIN_ACTION_DIM and opp_term.action_dim == 0
              and am.active_terms == [B.BRAIN_ACTION, "opponent"],
              f"actor {actor_shape}, critic {tuple(obs['critic'].shape)}, action {am.total_action_dim}, "
              f"terms {am.active_terms} dims {am.action_term_dim}")
    rep.check("actor obs terms in layout order", env.observation_manager.active_terms["actor"] == [k for k, _ in B.ACTOR_LAYOUT],
              str(env.observation_manager.active_terms["actor"]))
    rep.check("low level observes 61 numbers", tuple(term.observe().shape) == (n, C.OBS_DIM), str(tuple(term.observe().shape)))

    zeros = torch.zeros(n, B.BRAIN_ACTION_DIM, device=env.device)

    def scripted_policy():
        """The pilot law on the PERCEIVED bearing (never the simulator's), compensated for the duck's own
        turn since the detection landed (gyro z), through the inverse of the action squash."""
        sl = B.actor_slices()
        yaw_since = torch.zeros(n, device=env.device)

        def policy(o):
            a = o["actor"]
            p = a[:, sl["percept"]]
            yaw_since.copy_(B.track_yaw_since(yaw_since, p, a[:, sl["base_ang_vel"]][:, 2], C.CTRL_DT))
            return B.twist_to_action(B.percept_pilot_twist(p, yaw_since), term.limits, term.cfg.squash)

        return policy

    peaks = base._ContactPeak(env)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        # (a) zero brain vs a standing opponent: the low level on a zero twist must hold the duck up, in place.
        ra = _run_phase(rep, env, term, probe, lambda o: zeros, args.steps, True, "a zero/stand", peaks)
        up = ~ra["down"] & ~ra["loss"]
        place = ra["max_disp"] < ZERO_DRIFT_M
        rep.check("[a zero/stand] smoothed twist stays exactly 0", ra["twist_max"] == 0.0, f"|twist| max {ra['twist_max']:.2e}")
        rep.check(f"[a zero/stand] learner stays up in >= {ZERO_UP_FRAC:.0%} of envs", float(up.float().mean()) >= ZERO_UP_FRAC,
                  f"{int(up.sum())}/{n} never down and not beaten")
        rep.check(f"[a zero/stand] learner stays within {ZERO_DRIFT_M} m of its spawn in >= {ZERO_PLACE_FRAC:.0%} of envs",
                  float(place.float().mean()) >= ZERO_PLACE_FRAC,
                  f"{int(place.sum())}/{n}; largest excursion mean {ra['max_disp'].mean():.3f} m, max {ra['max_disp'].max():.3f} m")

        # (b) scripted percept pilot vs a standing opponent: closing the gap is the brain path's doing alone.
        rb = _run_phase(rep, env, term, probe, scripted_policy(), args.steps, True, "b script/stand", peaks)
        frac_gap = float(rb["shrunk"].float().mean())
        rep.check(f"[b script/stand] gap shrinks >= {GAP_SHRINK_M} m in >= {GAP_PASS_FRAC:.0%} of envs within {GAP_WINDOW_S:g} s",
                  frac_gap >= GAP_PASS_FRAC, f"{int(rb['shrunk'].sum())}/{n}; start gap {rb['g0'].mean():.3f} m, "
                  f"min gap in window {rb['min_gap'].mean():.3f} m (mean)")
        if args.steps >= C.steps(CONTACT_WINDOW_S):
            frac_c = float(rb["touched"].float().mean())
            ft = rb["first_touch"][rb["touched"]].float() * env.step_dt
            rep.check(f"[b script/stand] contact in >= {CONTACT_PASS_FRAC:.0%} of envs within {CONTACT_WINDOW_S:g} s",
                      frac_c >= CONTACT_PASS_FRAC, f"{int(rb['touched'].sum())}/{n}"
                      + (f"; first contact mean {ft.mean():.2f} s" if ft.numel() else ""))
        else:
            rep.check("[b script/stand] contact window covered", False, f"--steps {args.steps} < {C.steps(CONTACT_WINDOW_S)}")

        # (c) scripted percept pilot vs the pool (opponents charge on their pilots, some stand): outcomes.
        _run_phase(rep, env, term, probe, scripted_policy(), args.steps, False, "c script/pool", peaks)
    torch.cuda.synchronize()
    rep.info("rollouts", f"3 x {args.steps} steps x {n} envs in {time.time() - t0:.1f} s")
    if peaks.ok:
        rep.info("peak contacts", f"{peaks.peak_world}/world (nconmax {C.NCONMAX}), nefc max {peaks.peak_nefc}/world (njmax {C.NJMAX})")
        rep.check("contacts per world < nconmax", peaks.peak_world < C.NCONMAX, f"{peaks.peak_world} < {C.NCONMAX}")
    rep.info("cuda memory", f"max reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB, "
                            f"max allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB (torch only)")
    env.close()


# === S3: GPU, the training path through train_sumo_brain.py ===========================================


def _pool_rows(path: Path) -> list[tuple[str, int]] | None:
    import torch

    try:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return [(n, int(i)) for n, i, f in zip(d["names"], d["slot_iter"].tolist(), d["slot_filled"].tolist()) if f]
    except Exception:  # noqa: BLE001
        return None


def _onnx_info(path: Path) -> tuple[int | None, int | None, dict]:
    import onnx

    model = onnx.load(str(path))

    def last_dim(v):
        dims = v.type.tensor_type.shape.dim
        return dims[-1].dim_value if dims else None

    return last_dim(model.graph.input[0]), last_dim(model.graph.output[0]), {p.key: p.value for p in model.metadata_props}


def _max_scalar(run_dir: Path, tag: str) -> float | None:
    """The largest value logged under `tag` in the run's event files, None if unreadable or absent."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:  # noqa: BLE001
        return None
    best = None
    for f in sorted(run_dir.glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags().get("scalars", []):
            vals = [e.value for e in acc.Scalars(tag)]
            if vals:
                best = max(vals) if best is None else max(best, max(vals))
    return best


def _brain_head():
    """brain.py's constants and pure functions without its mjlab part (as tests/test_brain.py loads them):
    s3's own process stays free of mjlab and warp, so it holds no GPU context while training runs."""
    from types import SimpleNamespace

    path = ROOT / "duck_sumo" / "brain.py"
    head = path.read_text().split("\n# >>> mjlab part <<<", 1)[0]
    ns = {"__name__": "duck_sumo_brain_head", "__file__": str(path)}
    exec(compile(head, str(path), "exec"), ns)  # noqa: S102 - our own source file
    return SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith("__")})


def _find_pool(where) -> Path | None:
    """opponent.find_pool_file without importing opponent.py: the file itself, else the newest
    pool_it{N}.pt in `where` or `where`/pool."""
    where = Path(where).expanduser()
    if where.is_file():
        return where
    prefix, suffix = C.POOL_FILE_FMT.split("{it}")
    for d in (where, where / C.POOL_DIRNAME):
        if d.is_dir():
            found = [(int(f.name[len(prefix):-len(suffix)]), f) for f in d.iterdir()
                     if f.name.startswith(prefix) and f.name.endswith(suffix) and f.name[len(prefix):-len(suffix)].isdigit()]
            if found:
                return max(found)[1]
    return None


def s3(args, rep: Report) -> None:
    if not base.gpu_budget(rep, S3_NEED_GB, args.force_gpu):
        return
    B = _brain_head()
    find_pool_file = _find_pool

    exp = args.experiment
    log_root = ROOT / "logs" / "rsl_rl" / exp
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("MICRODUCK_WARM_START", None)  # a warm start would zero the resumed iteration
    train = [sys.executable, str(ROOT / "scripts" / "train_sumo_brain.py"), B.BRAIN_TASK_ID,
             "--env.scene.num-envs", str(S3_ENVS), "--agent.save-interval", str(S3_SAVE),
             "--agent.logger", "tensorboard", "--agent.experiment-name", exp]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    source = find_pool_file(B.BRAIN_POOL_DIR)
    source_rows = _pool_rows(source) if source else None
    rep.info("source pool", f"{source} -> {source_rows}" if source else f"none at {B.BRAIN_POOL_DIR} (seeded walkers)")

    # --- 1) a fresh run ---------------------------------------------------------------------------------
    before = {p.name for p in log_root.iterdir()} if log_root.is_dir() else set()
    rc, out = base._stream(train + ["--agent.max-iterations", str(S3_ITERS), "--agent.run-name", "s3"], env,
                           ROOT / "logs" / f"smoke_brain_s3_{stamp}.log", args.timeout)
    rep.check("s3 train exits 0", rc == 0, f"rc {rc}")
    run = base._new_run(log_root, before, "s3")
    if not rep.check("s3 run dir created", run is not None, str(run)):
        return
    last = S3_ITERS - 1
    saves = sorted({*range(0, S3_ITERS, S3_SAVE), last})
    missing = [f"model_{i}.pt" for i in saves if not (run / f"model_{i}.pt").is_file()]
    rep.check(f"checkpoints model_{{{','.join(map(str, saves))}}}.pt", not missing, f"missing {missing}" if missing else run.name)
    pools = sorted(p.name for p in (run / C.POOL_DIRNAME).glob("*.pt")) if (run / C.POOL_DIRNAME).is_dir() else []
    first_pool = C.POOL_FILE_FMT.format(it=0)
    rep.check("one pool file, written at the first save (no snapshot pushes)", pools == [first_pool], str(pools))
    rows = _pool_rows(run / C.POOL_DIRNAME / first_pool) if pools else None
    if source_rows is not None:
        rep.check("run's pool = the source pool (no learner snapshot in it)", rows == source_rows, f"{rows}")
    else:
        rep.info("run's pool", str(rows))
    with rep.guard("selfplay_table.json"):
        data = json.loads((run / C.SELFPLAY_TABLE).read_text())
        rep.check("selfplay_table.json", data.get("iteration") == last and data.get("pushed_slot") == -1
                  and len(data.get("pool", [])) == C.POOL_SIZE, f"iteration {data.get('iteration')}, pushed {data.get('pushed_slot')}")
    with rep.guard("brain ONNX"):
        onnx_path = run / f"{run.name}.onnx"
        n_in, n_out, meta = _onnx_info(onnx_path)
        rep.check("brain ONNX: 20 in, 3 out, brain metadata",
                  n_in == B.BRAIN_OBS_DIM and n_out == B.BRAIN_ACTION_DIM and meta.get("policy_kind") == "sumo_brain"
                  and "twist_limits" in meta and "cmd_alpha" in meta,
                  f"{onnx_path.name}: {n_in} -> {n_out}, metadata {sorted(meta)}")
    tags, how = base._tags(run)
    want = [f"Episode_Reward/{k}" for k in BRAIN_REWARDS] + ["SelfPlay/score/all", "SelfPlay/score/anchor_walker"]
    want += [f"Episode_Termination/{k}" for k in base.EXPECTED_TERMINATIONS]
    absent = [w for w in want if w not in tags]
    rep.check("reward, SelfPlay and termination tags in the event file", not absent, f"missing {absent}" if absent else how)
    rep.info("gait reward tags (should be none)", ", ".join(t for t in tags if t.startswith("Episode_Reward/")
                                                            and t.split("/", 1)[1] not in BRAIN_REWARDS) or "none")
    rep.info("Metrics/twist tags (low level tracking the brain)", ", ".join(sorted(t for t in tags if t.startswith("Metrics/twist"))) or "none")
    std = _max_scalar(run, STD_TAG)
    if std is None:
        rep.info("action std", f"{STD_TAG} not readable")
    else:
        rep.check(f"{STD_TAG} <= {B.BRAIN_MAX_STD} (+{STD_TOL} logged before the clamp)",
                  std <= B.BRAIN_MAX_STD + STD_TOL, f"max logged {std:.3f}")
    rep.check("no critic warm-up (the brain trains from iteration 0)", "critic warmed up" not in out and "actor frozen" not in out)
    rep.check("std clamp active", "[brain] action std clamped" in out)
    rep.check("no snapshot pushed into the pool", "learner -> pool slot" not in out)
    rep.check("pool written once", len(re.findall(r"\[brain\] it \d+: opponent pool \(static\)", out)) == 1)
    rep.check("ONNX export ok", "brain ONNX export failed" not in out)

    # --- 2) a short resume from the last checkpoint ---------------------------------------------------------
    before = {p.name for p in log_root.iterdir()}
    resume = train + ["--agent.max-iterations", str(S3_RESUME_ITERS), "--agent.run-name", "s3_resume",
                      "--agent.resume", "True", "--agent.load-run", f"{re.escape(run.name)}$",
                      "--agent.load-checkpoint", rf"model_{last}\.pt$"]
    rc, out = base._stream(resume, env, ROOT / "logs" / f"smoke_brain_s3_resume_{stamp}.log", args.timeout)
    rep.check("s3 resume exits 0", rc == 0, f"rc {rc}")
    rep.check("resume loaded the checkpoint", f"model_{last}.pt" in out and "Loading model checkpoint" in out)
    rep.check("resume restored the run's pool", "opponent pool <-" in out and first_pool in out)
    rep.check("resume: no warm-up", "critic warmed up" not in out and "actor frozen" not in out)
    run2 = base._new_run(log_root, before, "s3_resume")
    if not rep.check("resume run dir created", run2 is not None, str(run2)):
        return
    end = last + S3_RESUME_ITERS - 1  # rsl_rl re-runs the loaded iteration index
    saves2 = sorted({*(i for i in range(last, end + 1) if i % S3_SAVE == 0), end})
    missing = [f"model_{i}.pt" for i in saves2 if not (run2 / f"model_{i}.pt").is_file()]
    rep.check("resume checkpoints continue the iteration count", not missing, f"missing {missing}" if missing else str(saves2))
    pools2 = sorted((run2 / C.POOL_DIRNAME).glob("*.pt")) if (run2 / C.POOL_DIRNAME).is_dir() else []
    rows2 = _pool_rows(pools2[0]) if len(pools2) == 1 else None
    rep.check("resumed run wrote the restored pool once, unchanged", rows2 is not None and rows2 == rows,
              f"{[p.name for p in pools2]}: {rows2}")
    rep.info("s3 logs", f"{run} and {run2}; console copies in {ROOT / 'logs'}/smoke_brain_s3_*{stamp}.log")

    # --- 3) the viewer's checkpoint reloads, in this process (the training subprocesses have exited) -------
    with rep.guard("viewer reload (play task)"):
        _check_viewer_reload(rep, run, [f"model_{saves[1]}.pt", f"model_{last}.pt"], rows)


def _check_viewer_reload(rep: Report, run: Path, checkpoints: list[str], pool_rows) -> None:
    """What play.py + follow_play do, minus the browser: the play task's env and BrainRunner built as
    play.py builds them (no log dir), `load(path, load_cfg={"actor": True}, strict=True, map_location)`
    as play.py's _reload_policy calls it on every follow_play poll, and steps under torch.no_grad() as
    the viewer's _execute_step runs them (not inference mode, unlike training)."""
    from dataclasses import asdict

    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    from duck_sumo import brain as B

    os.environ.setdefault("MUJOCO_GL", "egl")
    B.register()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_env_cfg(B.BRAIN_PLAY_TASK_ID, play=True)
    cfg.scene.num_envs = C.PLAY_NUM_ENVS
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    runner_cls = load_runner_cls(B.BRAIN_PLAY_TASK_ID)
    runner = runner_cls(env, asdict(load_rl_cfg(B.BRAIN_PLAY_TASK_ID)), device=device)
    opp = env.unwrapped.action_manager.get_term("opponent")
    params, bad, steps = [], 0, 100
    for name in checkpoints:
        with torch.no_grad():
            runner.load(str(run / name), load_cfg={"actor": True}, strict=True, map_location=device)
            policy = runner.get_inference_policy(device=device)
            params.append(torch.cat([p.detach().flatten().cpu() for p in policy.parameters()]))
            for _ in range(steps):
                obs = env.get_observations()
                actions = policy(obs)
                _, rew, _, _ = env.step(actions)
                bad += 0 if bool(torch.isfinite(actions).all()) and bool(torch.isfinite(rew).all()) else 1
    names = [(n, int(i)) for n, i, f in zip(opp.pool.names, opp.pool.slot_iter.tolist(), opp.pool.slot_filled.tolist()) if f]
    rep.check("viewer reloads: BrainRunner.load works under no_grad, steps stay finite", bad == 0,
              f"{checkpoints} x {steps} steps, {bad} bad")
    rep.check("viewer reloads swap the brain's weights", len(params) == 2 and not torch.equal(params[0], params[1]),
              f"max |dW| {float((params[0] - params[1]).abs().max()):.2e}" if len(params) == 2 else "")
    rep.check("viewer reloads restore the run's pool", pool_rows is not None and names == pool_rows, str(names))
    env.close()


# --- CLI ------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smoke_brain.py", description="Sumo brain smoke tests (s0 CPU, s1/s3 GPU).")
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("s0", help="CPU: registration, cfgs, low level, pool, command law, base task unchanged")
    a1 = sub.add_parser("s1", help="GPU: 16 envs x 300 steps x 3 phases, no PPO")
    a1.add_argument("--num-envs", type=int, default=16)
    a1.add_argument("--steps", type=int, default=300, help="steps per phase")
    a1.add_argument("--device", default="cuda:0")
    a1.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    a3 = sub.add_parser("s3", help="GPU: train_sumo_brain.py 64 envs x 6 iterations + a 2-iteration resume")
    a3.add_argument("--experiment", default="sumo_brain_smoke")
    a3.add_argument("--timeout", type=float, default=2400.0, help="seconds per training subprocess")
    a3.add_argument("--force-gpu", action="store_true", help="run even if the GPU budget check fails")
    args = p.parse_args(argv)

    if args.stage == "s0":
        # CPU only, whatever the shell exports: nothing in s0 may touch the production GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(ROOT)
    rep = Report()
    print(f"== smoke_brain {args.stage} from {ROOT} ==", flush=True)
    with rep.guard(f"{args.stage} crashed"):
        {"s0": s0, "s1": s1, "s3": s3}[args.stage](args, rep)
    return rep.summary(args.stage)


if __name__ == "__main__":
    sys.exit(main())
