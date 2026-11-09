"""Trains the sumo brain: mjlab's own `train` with Mjlab-Sumo-Brain-MicroDuck registered first.

Launch from the repo root, so logs land in ./logs/rsl_rl/sumo_brain/<date>_<run>/:

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD \
        python scripts/train_sumo_brain.py Mjlab-Sumo-Brain-MicroDuck --env.scene.num-envs 1024 \
        --agent.run-name b1

Every flag is mjlab's train's. The opponents are the static pool of 61-input fighters at
SUMO_BRAIN_POOL (default: brain.BRAIN_POOL_DIR, read when the task registers, so export it before
launching); the low level is SUMO_BRAIN_LOW_LEVEL (default walk-4096-v1). One GPU (or the CPU) runs
training in this process, so the registration below is visible to it; a multi-GPU launch (torchrunx)
would start workers that never registered the task, and is not supported. See docs/brain.md.
"""

import sys
from pathlib import Path

# The repo root on the path, belt and braces with PYTHONPATH: duck_sumo is not installed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo import brain  # noqa: E402

brain.register()  # before mjlab's CLI lists the task choices

from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
    main()
