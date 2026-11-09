"""Trains the aware sumo fighter (docs/aware.md): mjlab's own `train` with the aware task registered.

Launch from the repo root, so logs land in ./logs/rsl_rl/sumo_aware/<date>_<run>/:

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD \
        python scripts/train_sumo_aware.py Mjlab-Sumo-Aware-MicroDuck --env.scene.num-envs 2048 \
        --agent.max-iterations 1000 --agent.logger tensorboard --agent.run-name a1

The actor starts as the 61-input checkpoint at $SUMO_AWARE_INIT and the opponent pool as the pool
at $SUMO_AWARE_POOL (defaults in duck_sumo/aware.py); both are read when the task registers, so set
them before launching. Every flag is mjlab's train's. One GPU (or the CPU) runs training in this
process, so the registration below is visible to it; a multi-GPU launch (torchrunx) would start
workers that never registered the task, and is not supported.
"""

import sys
from pathlib import Path

# The repo root on the path, belt and braces with PYTHONPATH: duck_sumo is not installed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo import aware  # noqa: E402
from mjlab.scripts.train import main  # noqa: E402

aware.register()  # Mjlab-Sumo-Aware-MicroDuck and -Play; a no-op if already registered

if __name__ == "__main__":
    main()
