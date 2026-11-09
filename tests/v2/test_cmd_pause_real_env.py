"""The learner's command pause while down (G1 calibration) on a REAL 2-env v2 env on the CPU (server only).

What the FakeEnv tests cannot show: the real step order of mjlab 1.3.0 (the referee's up_held_self at the
termination step, :429, before command_manager.compute at :449, after the forward at :447), real projected gravity
from a root pose written into MuJoCo, and the real command terms in their cfg order (twist before head_pose).

The env runs in a child process (`python -I -c CHILD <repo root>`) with CUDA_VISIBLE_DEVICES="" and the warp kernel
cache in <tree>/.warp_cache (WARP_CACHE_PATH, the smoke_v2 s0 rule: a CPU run writes only inside the tree; the
kernels are already compiled there by s0, else the first run compiles them for minutes), the recorder off and
every env pinned to the "still" scenario (the opponent never moves, so nothing pushes the learner). The child:
  1. steps (zero action = HOME) until both learners are released, records env 0's standing root pose;
  2. tips env 0 over (root pose pitched 90 deg, trunk low) for 3 steps: cmd_paused_self, twist 0, head yaw 0,
     while env 1 (upright, released) keeps a nonzero command;
  3. writes env 0's standing pose back before each of 7 steps: the pause holds while up_held_self < 5 and ends on
     the step it reaches 5; the head yaw then re-acquires from 0 at the servo rate.
It prints one JSON line; the test asserts on it. Skips without mjlab (the laptop).
    CUDA_VISIBLE_DEVICES= python -I -m pytest -q -rs tests/v2/test_cmd_pause_real_env.py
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
import json, math, sys
root = sys.argv[1]
sys.path.insert(0, root)
import mjlab.tasks  # noqa: F401  first (WP0 import order)
import torch
from mjlab.envs import ManagerBasedRlEnv
from duck_sumo.v2 import constants as C
from duck_sumo.v2 import env as V

cfg = V.make_sumo_v2_env_cfg(play=False)
cfg.scene.num_envs = 2
cfg.seed = 0
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
st = env._sumo
robot = env.scene["robot"]
cm = env.command_manager
n = env.num_envs
act = torch.zeros(n, env.action_manager.total_action_dim)   # raw 0 = HOME targets
out = {}

def row(i):
    return {"paused": bool(st.cmd_paused_self[i]), "up_held": int(st.up_held_self[i]),
            "twist": [float(x) for x in cm.get_command("twist")[i]],
            "head_yaw": float(cm.get_command("head_pose")[i, 2]),
            "g_z": float(robot.data.projected_gravity_b[i, 2]), "bout_step": int(st.bout_step[i])}

with torch.inference_mode():
    env.reset()
    out["scenario"] = [int(x) for x in st.scenario.tolist()]
    out["release_self"] = [int(x) for x in st.release_self.tolist()]
    k = 0
    while bool((st.bout_step <= st.release_self + 5).any()) and k < 200:
        env.step(act)
        k += 1
    out["released_after"] = k
    out["before"] = [row(0), row(1)]
    stand = robot.data.root_link_pose_w[0:1].clone()
    ids0 = torch.tensor([0])
    h = 0.5 * math.pi / 2.0
    lying = stand.clone()
    lying[0, 2] = env.scene.env_origins[0, 2] + 0.06
    lying[0, 3:7] = torch.tensor([math.cos(h), 0.0, math.sin(h), 0.0])   # pitched 90 deg about y
    zeros6 = torch.zeros(1, 6)
    out["down"] = []
    for _ in range(3):
        robot.write_root_state_to_sim(torch.cat((lying, zeros6), dim=-1), env_ids=ids0)
        env.step(act)
        out["down"].append([row(0), row(1)])
    out["up"] = []
    for _ in range(7):
        robot.write_root_state_to_sim(torch.cat((stand, zeros6), dim=-1), env_ids=ids0)
        env.step(act)
        out["up"].append(row(0))
    out["reset_bufs"] = int(env.reset_buf.sum())
env.close()
print("RESULT " + json.dumps(out), flush=True)
'''


def _child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", C.ENV_SCENARIO: "still", C.ENV_RECORDER: "off"})
    env.setdefault("WARP_CACHE_PATH", str(ROOT / ".warp_cache"))
    env.pop("MICRODUCK_WARM_START", None)
    return env


def test_learner_command_pauses_while_down_on_a_real_cpu_env():
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    pytest.importorskip("microduck_challenges")
    proc = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT)], cwd=str(ROOT), env=_child_env(),
                          capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-3000:], proc.stderr[-3000:])
    r = json.loads(lines[-1][len("RESULT "):])
    assert r["scenario"] == [C.SCEN_STILL] * 2 and r["reset_bufs"] == 0, r
    before = r["before"]
    assert not before[0]["paused"] and not before[1]["paused"] and before[0]["up_held"] >= C.CMD_RESUME_UP_STEPS
    # tipped over: paused from the first step down, twist and head yaw 0; env 1 keeps steering
    for env0, env1 in r["down"]:
        assert env0["g_z"] > C.CMD_PAUSE_GRAVITY_Z and env0["up_held"] == 0, env0
        assert env0["paused"] and all(x == 0.0 for x in env0["twist"]) and env0["head_yaw"] == 0.0, env0
        assert not env1["paused"] and max(abs(x) for x in env1["twist"]) > 0, env1
    # stood up: paused while up_held < 5, resumed on the step it reaches 5
    ups = r["up"]
    assert [u["up_held"] for u in ups] == list(range(1, 8)), ups
    rate_step = C.HEAD_SERVO_RATE_RPS * C.CTRL_DT
    for u in ups:
        if u["up_held"] < C.CMD_RESUME_UP_STEPS:
            assert u["paused"] and all(x == 0.0 for x in u["twist"]) and u["head_yaw"] == 0.0, u
        else:
            assert not u["paused"] and max(abs(x) for x in u["twist"]) > 0, u
            assert abs(u["head_yaw"]) <= (u["up_held"] - C.CMD_RESUME_UP_STEPS + 1) * rate_step + 1e-6, u
