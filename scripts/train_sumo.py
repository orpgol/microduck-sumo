"""Trains Duck Sumo: mjlab's own `train` with the sumo task registered first.

Launch from the repo root, so logs land in ./logs/rsl_rl/sumo/<date>_<run>/:

    cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD \
        python scripts/train_sumo.py Mjlab-Sumo-MicroDuck --env.scene.num-envs 1024 --agent.run-name r1_walker

Every flag is mjlab's train's. One GPU (or the CPU) runs training in this process, so the
registration below is visible to it; a multi-GPU launch (torchrunx) would start workers that never
imported duck_sumo.tasks, and is not supported.
"""

import sys
from pathlib import Path

# The repo root on the path, belt and braces with PYTHONPATH: duck_sumo is not installed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duck_sumo.tasks  # noqa: E402,F401  registers Mjlab-Sumo-MicroDuck
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
    main()
