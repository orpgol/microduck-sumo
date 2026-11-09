"""Registers Duck Sumo's tasks with mjlab: a side effect of importing this module.

Two task ids:
  Mjlab-Sumo-MicroDuck       training cfg (1024 envs, 20.5 s bouts) + play cfg (4 envs, 45.5 s bouts)
  Mjlab-Sumo-MicroDuck-Play  the play cfg under both names, so the viewer command can name it
                             (mjlab's play always loads a task's play cfg; this alias only makes
                             `play_sumo.py Mjlab-Sumo-MicroDuck-Play ...` a valid task choice)

`register_mjlab_task` is called directly, not through `mjlab_microduck.challenge.register`: that binds
a publish contract (challenge.toml) to an Arena event, and the Arena has no sumo event. mjlab picks
the runner from this registry (scripts/train.py and scripts/play.py), never from RL_CFG.class_name,
so SumoRunner's save/load pool hooks run in training, in play and on every follow_play reload.
duck_sumo is not an installed package, so nothing imports this through mjlab's entry points: the
launchers (scripts/train_sumo.py, scripts/play_sumo.py, scripts/smoke.py) import it before mjlab
lists its tasks.
"""

from mjlab.tasks.registry import list_tasks, register_mjlab_task

from .constants import PLAY_TASK_ID, TASK_ID
from .env import RL_CFG, make_sumo_env_cfg
from .runner import SumoRunner

# Once per process: a second import (a smoke test re-importing it under another name) is a no-op
# rather than mjlab's "already registered" error. load_env_cfg deep-copies, so the two ids may
# share one play cfg object.
_registered = set(list_tasks())
if TASK_ID not in _registered or PLAY_TASK_ID not in _registered:
    _play_cfg = make_sumo_env_cfg(play=True)
    if TASK_ID not in _registered:
        register_mjlab_task(
            task_id=TASK_ID,
            env_cfg=make_sumo_env_cfg(),
            play_env_cfg=_play_cfg,
            rl_cfg=RL_CFG,
            runner_cls=SumoRunner,
        )
    if PLAY_TASK_ID not in _registered:
        register_mjlab_task(
            task_id=PLAY_TASK_ID,
            env_cfg=_play_cfg,
            play_env_cfg=_play_cfg,
            rl_cfg=RL_CFG,
            runner_cls=SumoRunner,
        )
del _registered
