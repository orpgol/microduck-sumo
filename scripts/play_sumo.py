"""Watches Duck Sumo bouts: the follow_play viser viewer with the sumo task registered first.

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD _VISER_PORT_OVERRIDE=8085 PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 \
        python scripts/play_sumo.py Mjlab-Sumo-MicroDuck-Play --checkpoint-file logs/rsl_rl/sumo/<run>/model_0.pt \
        --viewer viser --num-envs 4

Mjlab-Sumo-MicroDuck-Play is the play cfg registered under its own id (duck_sumo/tasks.py); the plain
Mjlab-Sumo-MicroDuck works too, since mjlab's play always loads a task's play cfg.

Same CLI as mjlab's `play`. follow_play.py (~/Developer/microduck_tools, or SUMO_FOLLOW_PLAY) reloads
the newest checkpoint of that run every FOLLOW_POLL_S seconds; SumoRunner.load restores the
run's opponent pool with each checkpoint. Without a checkpoint, SUMO_POOL_DIR=<run>/pool loads a
pool when the env is built (it is read when the task registers, so set it before launching). The
viewer serves on port 8085 unless _VISER_PORT_OVERRIDE says otherwise. follow_play.py is run as is,
never edited: it is the user's tool.
"""

import os
import runpy
import sys
from pathlib import Path

# The repo root on the path, belt and braces with PYTHONPATH: duck_sumo is not installed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FOLLOW_PLAY = "~/Developer/microduck_tools/follow_play.py"
VISER_PORT = "8085"


def main() -> None:
    """Register the task, then run follow_play.py as `__main__` on this process's argv."""
    os.environ.setdefault("_VISER_PORT_OVERRIDE", VISER_PORT)
    import duck_sumo.tasks  # noqa: F401  registers Mjlab-Sumo-MicroDuck

    path = os.path.expanduser(os.environ.get("SUMO_FOLLOW_PLAY", FOLLOW_PLAY))
    if not os.path.isfile(path):
        sys.exit(f"[play_sumo] follow_play.py not found at {path} (set SUMO_FOLLOW_PLAY)")
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
