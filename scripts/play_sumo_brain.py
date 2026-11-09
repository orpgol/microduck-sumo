"""Watches brain bouts: the follow_play viser viewer with the brain's tasks registered first.

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD _VISER_PORT_OVERRIDE=8086 PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 \
        python scripts/play_sumo_brain.py Mjlab-Sumo-Brain-MicroDuck-Play \
        --checkpoint-file logs/rsl_rl/sumo_brain/<run>/model_0.pt --viewer viser --num-envs 4

Same CLI as mjlab's `play`. follow_play.py (~/Developer/microduck_tools, or SUMO_FOLLOW_PLAY) reloads the
newest checkpoint of that run every FOLLOW_POLL_S seconds; each reload goes through BrainRunner.load
(SumoRunner's), which also restores the run's own copy of its opponent pool. The learner's command
arrow is the brain's smoothed twist. The viewer serves on port 8086 by default, so it runs side by side
with way 2's viewer on 8085 (_VISER_PORT_OVERRIDE still wins). Without a checkpoint (`--agent zero`),
the opponents come from SUMO_BRAIN_POOL.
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
VISER_PORT = "8086"  # way 2's viewer (aware) has 8085: both can be watched side by side


def main() -> None:
    """Register the brain's tasks, then run follow_play.py as `__main__` on this process's argv."""
    os.environ.setdefault("_VISER_PORT_OVERRIDE", VISER_PORT)
    from duck_sumo import brain

    brain.register()
    path = os.path.expanduser(os.environ.get("SUMO_FOLLOW_PLAY", FOLLOW_PLAY))
    if not os.path.isfile(path):
        sys.exit(f"[play_sumo_brain] follow_play.py not found at {path} (set SUMO_FOLLOW_PLAY)")
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
