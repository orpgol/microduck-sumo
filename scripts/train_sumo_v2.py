"""Trains Duck Sumo v2 (docs/v2.md; plans/sumo_v2_impl_plan.md 5.16): mjlab's own `train` with the v2 tasks
registered.

    cd ~/Developer/microduck_sumo_v2 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate duck-sumo
    nice -n 19 python -I scripts/train_sumo_v2.py Mjlab-Sumo-V2-MicroDuck \\
        --env.scene.num-envs 2048 --agent.max-iterations 2000 --agent.run-name a1

Logs land in <tree>/logs/rsl_rl/sumo_v2/<date>_<run>/ (mjlab train.py:212-217 writes under ./logs, so this
script changes into the tree it lives in first; $SUMO_ROOT, when set, must name that tree). The run dir then holds
model_N.pt + pool/pool_itN.json (the league manifest, written before each model), selfplay_table.json, bench.jsonl
and replay/ (the replay viewer's input: scripts/replay_viewer.py <run> --port 8085). Every flag is mjlab train's.

Rules:
- Set the SUMO_V2_* cfg switches (collision, solver, recorder, head servo, prone, push) BEFORE launching:
  duck_sumo.v2.tasks.register() builds the cfgs when this script starts.
- MICRODUCK_WARM_START must be unset: the installed mjlab_microduck Patch 5 (mdp.py:116-144) would reset the
  iteration to 0 under a restored league (plan 5.16). The script refuses to start when it is set.
- One GPU (or the CPU) trains in this process, so the registration is visible to it; a multi-GPU launch
  (torchrunx) starts workers that never registered the task and is not supported.
- The run-A command chains the deterministic sweep after training (plan 5.13):
      ... scripts/train_sumo_v2.py ... --agent.run-name a1 && \\
      nice -n 19 python -I scripts/eval_v2.py --sweep logs/rsl_rl/sumo_v2/<date>_a1 --every 100

`python -I` ignores PYTHONPATH and the cwd, so the repo root is put on sys.path here (plan ground rule 8).
"""

import os
import sys
from pathlib import Path

HERE_ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(HERE_ROOT)]:
    sys.path.insert(0, str(HERE_ROOT))   # only this tree: the v2 code always comes from the script's own checkout
ROOT = HERE_ROOT                         # outputs go here too; $SUMO_ROOT, when set, must name this tree (main)

WARM_START_ENV = "MICRODUCK_WARM_START"


def check_root(tag: str) -> None:
    """$SUMO_ROOT, when set, must name this script's own tree (plan ground rules 8-9): the code imported, the checks
    and the outputs then all come from one checkout. A v1 tree or another v2 checkout there would mix trees (the
    v1 tree's duck_sumo has no v2 package; another checkout's v2 code would run under this tree's checks)."""
    value = os.environ.get("SUMO_ROOT", "").strip()
    if value and Path(value).expanduser().resolve() != HERE_ROOT:
        sys.exit(f"[{tag}] SUMO_ROOT={value} is not this script's tree {HERE_ROOT}: unset it, or run the scripts of "
                 "the tree it names")


def main() -> None:
    check_root("train_sumo_v2")
    if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
        sys.exit(f"[train_sumo_v2] {WARM_START_ENV} is set: it restarts the iteration at 0 under a restored league "
                 "(plan 5.16). Unset it and launch again.")
    if Path.cwd().resolve() != ROOT:
        print(f"[train_sumo_v2] cd {ROOT} (logs go to {ROOT}/logs/rsl_rl/sumo_v2)", flush=True)
        os.chdir(ROOT)
    import mjlab.tasks  # noqa: F401  mjlab's own task plugins first (WP0 import-order finding)
    from mjlab.scripts.train import main as mjlab_train

    from duck_sumo.v2 import tasks

    new = tasks.register()   # Mjlab-Sumo-V2-MicroDuck and -Play; a no-op if already registered
    print(f"[train_sumo_v2] registered {new or 'nothing new'}", flush=True)
    mjlab_train()


if __name__ == "__main__":
    main()
