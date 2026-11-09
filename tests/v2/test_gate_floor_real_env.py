"""The G1 harness's floor on a REAL gate env on the CPU (server only): a duck placed beyond v1's +-1.5 m floor
stands on the gate's extended floor (G1 review: the first G1 run stood on v1's floor and its walkers fell off the
edge into the void, which produced every "walking fall" behind the 0.30 cap and the command pause).

The env runs in a child process (`python -I -c CHILD <repo root>`) with CUDA_VISIBLE_DEVICES="" and the warp kernel
cache in <tree>/.warp_cache (the smoke_v2 s0 rule: a CPU run writes only inside the tree). The child builds a 3-env
variant-A gate env (family walk_vx0.2, its command zeroed), resets it, moves env 1's robot to (3.0, -3.0) and env
2's to (-4.9, 4.9) (both off v1's floor, inside the gate's), keeps env 0 at the origin, and steps VelStand at zero
twist for 50 steps (1 s; on v1's floor envs 1 and 2 would drop ~5 m). It feeds GateMetrics with the trunk xy, so
the off-floor test runs on real poses too. It prints one JSON line; the test asserts on it. Skips without mjlab.
    CUDA_VISIBLE_DEVICES= python -I -m pytest -q -rs tests/v2/test_gate_floor_real_env.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2 import constants as C  # noqa: E402

CHILD = r'''
import json, sys
root = sys.argv[1]
sys.path.insert(0, root)
import mjlab.tasks  # noqa: F401  first (WP0 import order)
import torch
from mjlab.envs import ManagerBasedRlEnv
from duck_sumo.v2 import getup_gate as G
from duck_sumo.v2.velstand import load_velstand

fams = (G.family_spec("walk_vx0.2"),)
cfg = G.make_getup_gate_cfg("A", 3, families=fams)
cfg.seed = 0
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
robot = env.scene["robot"]
lay = G.FamilyLayout(fams, env.num_envs, env.device)
policy = load_velstand("cpu")
out = {"floor": G.floor_stats(env.sim.mj_model)}
place = torch.tensor([[0.0, 0.0], [3.0, -3.0], [-4.9, 4.9]])
origins = env.scene.env_origins
zero3, zero1 = torch.zeros(3, 3), torch.zeros(3)
metrics = G.GateMetrics(lay)
with torch.inference_mode():
    obs, _ = env.reset()
    state = torch.cat((robot.data.root_link_pose_w.clone(), torch.zeros(3, 6)), dim=-1)
    state[:, 0:2] = origins[:, 0:2] + place
    robot.write_root_state_to_sim(state, env_ids=torch.arange(3))
    z_min = [1e9] * 3
    for t in range(50):
        obs, _, _, _, _ = env.step(policy(G.apply_family_inputs(obs["actor"], zero3, zero1)))
        d = robot.data
        z = d.root_link_pos_w[:, 2] - origins[:, 2]
        z_min = [min(a, float(b)) for a, b in zip(z_min, z)]
        metrics.update(t + 1, d.projected_gravity_b[:, 2], z, d.root_link_lin_vel_b, d.root_link_ang_vel_b,
                       torch.zeros(3), zero3, zero1, torch.isfinite(d.root_link_pos_w).all(-1),
                       torch.full((3,), -1.0), torch.full((3,), 0.12), xy=d.root_link_pos_w[:, :2] - origins[:, :2])
    out["xy"] = [[float(v) for v in row] for row in (robot.data.root_link_pos_w[:, :2] - origins[:, :2])]
    out["z_end"] = [float(v) for v in (robot.data.root_link_pos_w[:, 2] - origins[:, 2])]
    out["z_min"] = z_min
    out["g_z"] = [float(v) for v in robot.data.projected_gravity_b[:, 2]]
    out["off_floor"] = [bool(v) for v in metrics.off_floor]
    out["fell"] = [bool(v) for v in metrics.fell]
env.close()
print("RESULT " + json.dumps(out), flush=True)
'''


def _child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
    env.setdefault("WARP_CACHE_PATH", str(ROOT / ".warp_cache"))
    env.pop("MICRODUCK_WARM_START", None)
    return env


def test_a_duck_beyond_v1s_floor_stands_on_the_gate_floor():
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    pytest.importorskip("microduck_challenges")
    proc = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT)], cwd=str(ROOT), env=_child_env(),
                          capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-3000:], proc.stderr[-3000:])
    r = json.loads(lines[-1][len("RESULT "):])
    assert r["floor"]["half_extent"] == pytest.approx(C.G1_FLOOR_HALF_EXTENT_M), r["floor"]
    # envs 1 and 2 are off v1's floor (|x|, |y| > 1.5 m) and still on the gate's
    assert all(max(abs(v) for v in xy) > 1.5 for xy in r["xy"][1:]), r["xy"]
    for i in range(3):
        assert r["z_min"][i] > 0.05 and r["z_end"][i] > 0.09, (i, r)   # standing on a floor, not falling through
        assert r["g_z"][i] < -0.9, (i, r)
    assert r["off_floor"] == [False, False, False] and r["fell"] == [False, False, False], r
