"""Duck Sumo v2: ring-out sumo with real-world starts, a get-up path and a league (plans/sumo_v2_spec.md).

Empty on purpose: importing `duck_sumo.v2` imports and registers nothing, so the CPU replay viewer can import
`duck_sumo.v2.replay_format` without mjlab. `duck_sumo.v2.tasks.register()` registers the v2 task ids, and only
the v2 scripts call it. Nothing in the v1 package imports this one.
"""
