"""The aware fighter ("way 2"): a sumo learner whose actor reads the robot's 61 numbers PLUS
PERCEPT_DIM = 8 opponent-perception numbers, warm-started from a 61-input fighter so that it starts
out behaving exactly like it.

Today's learner (env.py) is blind: its 61 numbers say nothing about where the opponent is, and the
referee pilot's twist (slots 48:51) is the only hint. Here the actor also reads
`perception.opponent_percept(env, "robot")` (appended LAST, so slots 0:61 keep their meaning):

  61 valid   62-63 sin/cos bearing   64 distance   65 detection age   66 own r/R   67-68 sin/cos to centre

all of it what the real duck's 2 Hz camera duck detector and its odometry could give (FOV, lag,
noise, dropout, drift: perception.py), never the simulator's ground truth. The critic gets the same 8.

Warm start (AwareActor): the 61-input checkpoint's MLP and normalizer are copied with ZERO first-layer
columns and normalizer mean 0 / var 1 / std 1 for the 8 new inputs (widen.py), the normalizer count is
kept and the action std is copied (clamped to MAX_ACTION_STD). At iteration 0 its action therefore
equals the 61-input policy's for any percept values; PPO grows the new columns from their gradients
once SumoRunner's critic warm-up (ACTOR_FREEZE_ITERS) ends. The critic starts fresh (its inputs grew).

Opponents: the same pool in perception mode (opponent.py `percept=True`, 69 wide), started from the
init run's pool (anchors + 61-input snapshots, each widened: they ignore the percept). Every save then
pushes a 69-input aware snapshot, which as an opponent reads its own percept of the learner.

The runner is the base task's SumoRunner, unchanged (critic warm-up freeze, lr hold, std cap, pool
snapshots and restore). `register()` registers the two task ids; tasks.py is not edited here.

The constants below are module-local, an exception to the constants.py rule (constants.py is shared
with work going on in parallel). The two paths are read from the environment when this module is
imported, so set SUMO_AWARE_INIT / SUMO_AWARE_POOL before launching.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import torch
from mjlab.managers import ObservationTermCfg
from mjlab.tasks.registry import list_tasks, register_mjlab_task
from rsl_rl.models import MLPModel

from .constants import MAX_ACTION_STD, OBS_DIM, PERCEPT_DIM
from .env import POOL_DIR_ENV, RL_CFG, make_sumo_env_cfg
from .opponent import SumoOpponentActionCfg
from .perception import opponent_percept
from .runner import SumoRunner
from .widen import FIRST_WEIGHT_KEY, STD_KEY, widen_actor_state_dict

# --- Aware task constants (module-local: see the module docstring) -----------------------------------
AWARE_TASK_ID = "Mjlab-Sumo-Aware-MicroDuck"
AWARE_PLAY_TASK_ID = AWARE_TASK_ID + "-Play"   # alias whose train and play cfgs are both the play cfg
AWARE_EXPERIMENT_NAME = "sumo_aware"            # logs/rsl_rl/sumo_aware/<date>_<run_name>/
AWARE_OBS_DIM = OBS_DIM + PERCEPT_DIM           # 69: the actor's input, and the perception pool's width
PERCEPT_TERM = "opponent_percept"               # observation term name, last in actor and critic
LEARNER_VIEW = "robot"                          # perception viewer: the learner sees the opponent
AWARE_ACTOR_CLASS = "duck_sumo.aware:AwareActor"

INIT_ENV = "SUMO_AWARE_INIT"   # a 61-input sumo checkpoint (model_N.pt) the actor starts as
POOL_ENV = "SUMO_AWARE_POOL"   # a run dir, pool dir or pool_itN.pt the opponent pool starts from
DEFAULT_INIT_CHECKPOINT = "~/Developer/microduck_sumo/logs/rsl_rl/sumo/2026-10-31_20-41-38_r4_fixes/model_2000.pt"
AWARE_INIT_CHECKPOINT = os.environ.get(INIT_ENV) or DEFAULT_INIT_CHECKPOINT
# The pool the init checkpoint's run kept (its newest pool_it*.pt; point SUMO_AWARE_POOL at one
# pool_itN.pt to pin it to the checkpoint's iteration).
AWARE_POOL_DIR = os.environ.get(POOL_ENV) or str(Path(AWARE_INIT_CHECKPOINT).parent)


# --- The actor --------------------------------------------------------------------------------------


def load_init_actor_state(path: str | Path, width: int) -> tuple[dict, int]:
    """The actor_state_dict of the checkpoint at `path`, widened to `width` inputs (widen.py), and the
    checkpoint's own input width. A missing file or one that is not an rsl_rl checkpoint fails loudly,
    naming the path: a fighter that silently started from scratch would waste the run."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"[sumo_aware] the aware actor's warm start {path} does not exist: set {INIT_ENV} to a "
            f"61-input sumo checkpoint (logs/rsl_rl/sumo/<run>/model_N.pt)"
        )
    # weights_only=False as mjlab's own load: a trusted checkpoint written by our runner (its infos
    # hold plain python state).
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("actor_state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or FIRST_WEIGHT_KEY not in state:
        raise ValueError(f"[sumo_aware] {path} has no rsl_rl actor_state_dict with {FIRST_WEIGHT_KEY}")
    have = int(state[FIRST_WEIGHT_KEY].shape[1])
    if have > width:
        raise ValueError(f"[sumo_aware] {path} is a {have}-input actor; the aware actor reads {width}")
    return widen_actor_state_dict(state, width, MAX_ACTION_STD), have


class AwareActor(MLPModel):
    """The aware learner's actor (AWARE_RL_CFG's): an MLPModel on the 69-number actor observation,
    starting as the 61-input fighter at AWARE_INIT_CHECKPOINT (module docstring). Built by rsl_rl as
    `AwareActor(obs, obs_groups, "actor", 14, hidden_dims=..., activation=..., obs_normalization=True,
    distribution_cfg=...)`; the checkpoint must have the same hidden sizes, a scalar-std Gaussian and
    an observation normalizer (a strict load names any mismatch). On a resume or in play the runner
    then loads its own checkpoint over this start, but the init file must still exist."""

    def __init__(self, *args, distribution_cfg: dict, **kwargs):
        # A copy: MLPModel pops "class_name" from the dict it is given.
        super().__init__(*args, distribution_cfg=dict(distribution_cfg), **kwargs)
        path = Path(AWARE_INIT_CHECKPOINT).expanduser()
        state, have = load_init_actor_state(path, self.obs_dim)
        self.load_state_dict(state)
        std = state.get(STD_KEY)
        std_text = f"{float(std.max()):.3f} (capped at {MAX_ACTION_STD})" if std is not None else "n/a"
        inputs = (f"{have} inputs widened to {self.obs_dim} (new columns zero)" if have < self.obs_dim
                  else f"{have} inputs, loaded as is")
        print(f"[sumo_aware] actor <- {path}: {inputs}, action std max {std_text}", flush=True)


# --- Env and PPO configs ------------------------------------------------------------------------------


def make_aware_env_cfg(play: bool = False):
    """The base sumo env (`make_sumo_env_cfg(play)`) with the learner's percept appended last to the
    actor (61 + 8 = 69) and to the critic, and the opponent term in perception mode, its pool started
    from AWARE_POOL_DIR (a play run may name another with SUMO_POOL_DIR, as in the base task; with a
    checkpoint, SumoRunner.load restores that run's own pool either way)."""
    cfg = make_sumo_env_cfg(play)
    # No noise, delay or history on the term: perception.py already models the sensor's lag, noise
    # and dropout, and the base actor terms keep theirs. One cfg object per group.
    for group in ("actor", "critic"):
        cfg.observations[group].terms[PERCEPT_TERM] = ObservationTermCfg(
            func=opponent_percept, params={"viewer": LEARNER_VIEW}
        )
    pool_dir = (os.environ.get(POOL_DIR_ENV) if play else None) or AWARE_POOL_DIR
    cfg.actions["opponent"] = SumoOpponentActionCfg(pool_dir=pool_dir, percept=True)
    return cfg


# The base task's PPO (env.RL_CFG: tug PPO, gamma, lr, entropy, save interval = snapshot interval,
# tensorboard) with the aware actor and its own log directory.
AWARE_RL_CFG = replace(
    RL_CFG,
    actor=replace(RL_CFG.actor, class_name=AWARE_ACTOR_CLASS, distribution_cfg=dict(RL_CFG.actor.distribution_cfg)),
    experiment_name=AWARE_EXPERIMENT_NAME,
)


def register() -> None:
    """Register Mjlab-Sumo-Aware-MicroDuck (train cfg + play cfg) and its -Play alias (the play cfg
    under both names), both with SumoRunner, as tasks.py registers the base task. Idempotent: ids
    already registered are skipped, so a second call (or a launcher that also imports tasks.py once
    it wires this in) is a no-op. load_env_cfg deep-copies, so the two ids may share one play cfg."""
    registered = set(list_tasks())
    if AWARE_TASK_ID in registered and AWARE_PLAY_TASK_ID in registered:
        return
    play_cfg = make_aware_env_cfg(play=True)
    if AWARE_TASK_ID not in registered:
        register_mjlab_task(
            task_id=AWARE_TASK_ID,
            env_cfg=make_aware_env_cfg(),
            play_env_cfg=play_cfg,
            rl_cfg=AWARE_RL_CFG,
            runner_cls=SumoRunner,
        )
    if AWARE_PLAY_TASK_ID not in registered:
        register_mjlab_task(
            task_id=AWARE_PLAY_TASK_ID,
            env_cfg=play_cfg,
            play_env_cfg=play_cfg,
            rl_cfg=AWARE_RL_CFG,
            runner_cls=SumoRunner,
        )
