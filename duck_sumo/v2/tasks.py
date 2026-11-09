"""Registers Duck Sumo v2's two task ids with mjlab (plans/sumo_v2_impl_plan.md 5.15), on request only.

  Mjlab-Sumo-V2-MicroDuck       train cfg (2048 envs, 20.5 s bouts) + play cfg (4 envs, 20.5 s bouts, bout log)
  Mjlab-Sumo-V2-MicroDuck-Play  the play cfg under both names (the aware.py:143-167 / tasks.py pattern)

Both with runner_cls=SumoRunnerV2: mjlab takes the runner from the registry (train.py, play.py), never from the RL
cfg's class_name (duck_sumo/tasks.py:9-12), so the league, the bench, the replay flush and the v2 std cap run in
training, in play and in eval_v2.

Nothing registers at import: only the v2 scripts call `register()` (plan ground rule 2), and duck_sumo/tasks.py
(v1) never imports this package, so the v1 ids stay registered with their v1 runners and unchanged whether v2 is
registered or not (plan section 7; tests/v2/test_v1_golden.py and smoke_v2 s0 check it). `register()` is idempotent:
ids already in the registry are skipped. The cfgs are built when it runs, so the SUMO_V2_* cfg switches
(collision, solver, recorder, head servo, prone, push; duck_sumo.v2.env.env_options) must be set before.
load_env_cfg deep-copies (mjlab tasks/registry.py:47-55), so the two ids may share one play cfg object.
"""

from __future__ import annotations

from duck_sumo.v2.constants import V2_PLAY_TASK_ID, V2_TASK_ID

V2_TASK_IDS = (V2_TASK_ID, V2_PLAY_TASK_ID)


def register() -> list:
    """Register V2_TASK_ID (train + play cfg) and V2_PLAY_TASK_ID (the play cfg under both names), both with
    SumoRunnerV2. Returns the ids this call registered ([] when both were already there)."""
    import mjlab.tasks  # noqa: F401  load order: mjlab's own task plugins first (WP0 finding)
    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    registered = set(list_tasks())
    todo = [t for t in V2_TASK_IDS if t not in registered]
    if not todo:
        return []
    from duck_sumo.v2.env import V2_RL_CFG, make_sumo_v2_env_cfg
    from duck_sumo.v2.runner import SumoRunnerV2

    play_cfg = make_sumo_v2_env_cfg(play=True)
    if V2_TASK_ID in todo:
        register_mjlab_task(task_id=V2_TASK_ID, env_cfg=make_sumo_v2_env_cfg(play=False), play_env_cfg=play_cfg,
                            rl_cfg=V2_RL_CFG, runner_cls=SumoRunnerV2)
    if V2_PLAY_TASK_ID in todo:
        register_mjlab_task(task_id=V2_PLAY_TASK_ID, env_cfg=play_cfg, play_env_cfg=play_cfg, rl_cfg=V2_RL_CFG,
                            runner_cls=SumoRunnerV2)
    return todo
