"""Watches the aware fighter's bouts (docs/aware.md): the follow_play viser viewer with the aware task
registered first.

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 \
        python scripts/play_sumo_aware.py Mjlab-Sumo-Aware-MicroDuck-Play \
        --checkpoint-file logs/rsl_rl/sumo_aware/<run>/model_0.pt --viewer viser --num-envs 4

Same CLI as mjlab's `play`, run through follow_play.py (~/Developer/microduck_tools, or
SUMO_FOLLOW_PLAY), which reloads the newest model_*.pt of that run every FOLLOW_POLL_S seconds. Each
load, the first and every reload, goes through SumoRunner.load, which restores the run's own pool file
saved with that checkpoint (pool/pool_itM.pt, M <= N). An aware run's pool files are 69 wide, as is
the Play cfg's pool (perception mode), so they load as they are. model_0.pt is written at the end of
the first iteration, with the actor still frozen: it is the init checkpoint's behaviour (R4), widened.

The actor class (AwareActor) loads $SUMO_AWARE_INIT when it is built, before the runner loads the
checkpoint, so that file must exist here too. Without a checkpoint (`--agent zero`), the Play cfg's
pool is $SUMO_POOL_DIR if set, else $SUMO_AWARE_POOL; both are read when the task registers. The
viewer serves on port 8085 unless _VISER_PORT_OVERRIDE says otherwise (the base task's viewer uses
8085 too: run one at a time, or move one). follow_play.py is run as is, never edited.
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
    """Register the aware task, then run follow_play.py as `__main__` on this process's argv."""
    os.environ.setdefault("_VISER_PORT_OVERRIDE", VISER_PORT)
    from duck_sumo import aware

    aware.register()  # Mjlab-Sumo-Aware-MicroDuck and -Play; a no-op if already registered

    path = os.path.expanduser(os.environ.get("SUMO_FOLLOW_PLAY", FOLLOW_PLAY))
    if not os.path.isfile(path):
        sys.exit(f"[play_sumo_aware] follow_play.py not found at {path} (set SUMO_FOLLOW_PLAY)")
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
