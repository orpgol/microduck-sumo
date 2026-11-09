"""The stalling-fix round-2 switches on a REAL 32-env v2 env on the CPU (server only; experiment.py).

What the pure tests cannot show: the switches read from the training process's environment at cfg build and import,
through mjlab's real EventManager, the league's real draw (HOF and archive slots from the v1 runs) and the opponent
term's reset in the real `_reset_idx` order (spawn first, then the opponent's resolve_draw), and the real step.

Three child processes (`python -I -c CHILD <repo root> <mode>`, CUDA_VISIBLE_DEVICES="", the warp cache in
<tree>/.warp_cache as s0, the recorder off, seed 0):
  switch  the x4 arm's values with the opp_edge share raised to 0.6: every opp_edge start has the geometry of the
          schedule at the iteration the env's common_step_counter names (r_o in [0.38, 0.42] at it 0, down to 0.20 at
          it 300), its opponent is a VelStand body (scripted, or the statue: still bouts and learned draws turned
          statue), never in a PFSP row; the statues then stand still under VelStand while scripted ones walk.
  plain   no switch; zero  SUMO_V2_X_OEDGE_PROB=0 with the other opp_edge switches set (the schedule reaches the
          start event, the share does not). plain and zero must give the same starts, opponents and 30-step
          trajectory, bit for bit: with no opp_edge share nothing changes (run A stays reproducible).
    CUDA_VISIBLE_DEVICES= python -I -m pytest -q -rs tests/v2/test_oedge_real_env.py
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2 import constants as C  # noqa: E402

N_ENVS = 32

CHILD = r'''
import json, sys
root, mode, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, root)
import mjlab.tasks  # noqa: F401  first (WP0 import order)
import torch
from mjlab.envs import ManagerBasedRlEnv
from duck_sumo.v2 import constants as C
from duck_sumo.v2 import env as V
from duck_sumo.v2 import experiment as X
from duck_sumo.v2 import stats as STATS
from duck_sumo.v2.geom import yaw_of

cfg = V.make_sumo_v2_env_cfg(play=False)
cfg.scene.num_envs = n
cfg.seed = 0
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
st = env._sumo
opp = env.action_manager.get_term("opponent")
term = env.event_manager.get_term_cfg("reset_base").func
out = {"params": {k: list(v) for k, v in env.event_manager.get_term_cfg("reset_base").params.items()},
       "probs_len": int(term._probs.numel()), "scenario_rows": list(STATS.SCENARIO_ROWS),
       "describe": X.describe(0.0)}

def snap():
    o = env.scene.env_origins[:, :2]
    rob, op = env.scene["robot"].data, env.scene["opponent"].data
    return {"scenario": st.scenario.tolist(), "still": st.still.tolist(), "style": st.style.tolist(),
            "group": st.group.tolist(), "slot": st.slot.tolist(), "pfsp_row": st.pfsp_row.tolist(),
            "release_opp": st.release_opp.tolist(), "bench": st.bench_entry.tolist(),
            "p_self": (rob.root_link_pos_w[:, :2] - o).tolist(), "p_opp": (op.root_link_pos_w[:, :2] - o).tolist(),
            "yaw_self": yaw_of(rob.root_link_quat_w).tolist(), "yaw_opp": yaw_of(op.root_link_quat_w).tolist()}

act = torch.zeros(n, env.action_manager.total_action_dim)   # learner raw 0 = HOME: it stands, never walks
with torch.inference_mode():
    if mode == "switch":
        out["samples"] = {}
        for it in (0, 300):
            env.common_step_counter = it * C.NUM_STEPS_PER_ENV + 1
            rows = []
            for _ in range(6):
                env.reset()
                rows.append(snap())
            out["samples"][str(it)] = rows
        env.common_step_counter = 1
        env.reset()
        start = snap()
        for _ in range(100):
            env.step(act)
        end = snap()
        out["walk"] = {"start": start, "end": end, "bout_step": st.bout_step.tolist(),
                       "standstill": opp.standstill().tolist(), "contact_ever": st.contact_ever.tolist()}
    else:
        env.reset()
        out["start"] = snap()
        for _ in range(30):
            env.step(act)
        out["qpos"] = env.sim.data.qpos.tolist()
        out["after"] = snap()
env.close()
print("RESULT " + json.dumps(out), flush=True)
'''

X4_SWITCHES = {   # the x4 arm (logs/run_fixes2.sh) with the opp_edge share at its 0.6 maximum for statistics
    "SUMO_V2_X_OEDGE_PROB": "0.6", "SUMO_V2_X_OEDGE_R": "0.38,0.20,0.42", "SUMO_V2_X_OEDGE_ANNEAL_ITS": "300",
    "SUMO_V2_X_OEDGE_STILL": "0.5", "SUMO_V2_X_INIT_STD": "0.15", "SUMO_V2_X_MAX_STD": "0.2",
    "SUMO_V2_X_MIN_STD": "0.1", "SUMO_V2_X_ENTROPY": "0", "SUMO_V2_X_GROUP_PROBS": "0.60,0.25,0.05,0.10",
    "SUMO_V2_X_PFSP_POWER": "0"}
ZERO_SWITCHES = {"SUMO_V2_X_OEDGE_PROB": "0", "SUMO_V2_X_OEDGE_R": "0.40,0.40,0.42",
                 "SUMO_V2_X_OEDGE_STILL": "0.9"}


def _run(mode: str, switches: dict) -> dict:
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    pytest.importorskip("microduck_challenges")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", C.ENV_RECORDER: "off"})
    env.setdefault("WARP_CACHE_PATH", str(ROOT / ".warp_cache"))
    env.pop("MICRODUCK_WARM_START", None)
    env.update(switches)
    proc = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT), mode, str(N_ENVS)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-3000:], proc.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def _rows(snaps):
    """One dict per (reset, env) from a list of snap() dicts."""
    out = []
    for s in snaps:
        for e in range(len(s["scenario"])):
            out.append({key: s[key][e] for key in s})
    return out


def _r(p):
    return math.hypot(p[0], p[1])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_opp_edge_and_low_sigma_switches_on_a_real_cpu_env():
    r = _run("switch", X4_SWITCHES)
    assert r["probs_len"] == 8 and len(r["params"]["probs"]) == 8
    assert r["params"]["probs"][C.SCEN_OPP_EDGE] == pytest.approx(0.6)
    assert r["params"]["oedge"] == [0.38, 0.20, 0.42, 300, 0.5]
    assert r["scenario_rows"] == list(C.SCENARIO_LABELS)
    for word in ("init std 0.15", "std cap 0.2", "std floor 0.1", "entropy 0", "PFSP power 0",
                 "r_lo 0.38 -> 0.2 over 300 its, r_hi 0.42, still 0.5"):
        assert word in r["describe"], r["describe"]

    learned_elsewhere = 0
    for it, (lo, hi) in (("0", (0.38, 0.42)), ("300", (0.20, 0.42))):
        rows = _rows(r["samples"][it])
        assert all(row["bench"] < 0 for row in rows)            # 32 envs < BENCH_MIN_ENVS: no bench
        edge = [row for row in rows if row["scenario"] == C.SCEN_OPP_EDGE]
        other = [row for row in rows if row["scenario"] != C.SCEN_OPP_EDGE]
        assert 70 <= len(edge) <= 160, len(edge)                # 192 starts x 0.6
        r_opp = [_r(row["p_opp"]) for row in edge]
        assert lo - 1e-4 <= min(r_opp) and max(r_opp) <= hi + 1e-4, (it, min(r_opp), max(r_opp))
        if it == "300":
            assert min(r_opp) < 0.30, min(r_opp)                 # the anneal reached the inner radii
        for row in edge:
            ps, po = row["p_self"], row["p_opp"]
            gap = math.hypot(po[0] - ps[0], po[1] - ps[1])
            assert C.OEDGE_SEP_M[0] - 1e-4 <= gap <= C.OEDGE_SEP_M[1] + 1e-4, row
            assert _r(ps) < _r(po) and _r(ps) <= C.WIDE_CENTRE_LIMIT_M + 1e-4, row
            out_ang = math.atan2(po[1], po[0])                  # learner -> opponent points outward
            assert abs(_wrap(math.atan2(po[1] - ps[1], po[0] - ps[0]) - out_ang)) < 1e-3, row
            assert abs(_wrap(row["yaw_self"] - out_ang)) <= math.radians(C.OEDGE_YAW_ERR_DEG) + 1e-3, row
            assert abs(_wrap(row["yaw_opp"] - out_ang - math.pi)) <= math.radians(C.OEDGE_OPP_YAW_ERR_DEG) + 1e-3
            # a VelStand body, never a PFSP row
            assert row["style"] < C.NUM_SCRIPTED or row["style"] == C.STYLE_STATUE, row
            assert row["slot"] == C.SLOT_VELSTAND and row["pfsp_row"] == C.PFSP_SINK_ROW, row
            if row["style"] == C.STYLE_STATUE:
                assert row["group"] == C.GROUP_STILL, row
            else:
                assert row["group"] == C.GROUP_SCRIPTED and row["release_opp"] < C.HOLD_FOREVER, row
            assert row["still"] == (row["release_opp"] == C.HOLD_FOREVER), row
        still_share = sum(row["still"] for row in edge) / len(edge)
        assert 0.3 < still_share < 0.7, still_share
        # outside opp_edge nothing changed: the statue only in still bouts, learned draws stay learned
        for row in other:
            assert (row["style"] == C.STYLE_STATUE) == row["still"] == (row["scenario"] == C.SCEN_STILL), row
        learned_elsewhere += sum(row["style"] == C.STYLE_LEARNED for row in other)
        edge_statues = [row for row in edge if row["style"] == C.STYLE_STATUE and not row["still"]]
        if learned_elsewhere:
            assert edge_statues, "learned draws exist, so some opp_edge learned draws must have become the statue"

    # 100 steps from it 0: statues (still, or learned turned statue) stand still under VelStand; scripted ones walk.
    # The learner runs raw action 0 (HOME targets), which tips a duck over in about 1 s; at a 0.26-0.32 m gap it often
    # falls into the statue and shoves it (diag impl2_statue_probe: every statue that moved > 1 mm had been touched,
    # untouched ones moved 0.6-1.0 mm). So the drift bound applies to untouched statues only.
    w = r["walk"]
    start, end = w["start"], w["end"]
    edge_ids = [e for e in range(N_ENVS) if start["scenario"][e] == C.SCEN_OPP_EDGE and w["bout_step"][e] == 100]
    statues = [e for e in edge_ids if start["style"][e] == C.STYLE_STATUE]
    walkers = [e for e in edge_ids if start["style"][e] < C.NUM_SCRIPTED and start["style"][e] != C.STYLE_STANDER]
    assert statues, edge_ids
    for e in statues:
        assert w["standstill"][e], e
        d = math.hypot(end["p_opp"][e][0] - start["p_opp"][e][0], end["p_opp"][e][1] - start["p_opp"][e][1])
        if not w["contact_ever"][e]:
            assert d < 0.01, (e, d)
    if walkers:
        assert not all(w["standstill"][e] for e in walkers), walkers


def test_opp_edge_share_zero_is_bit_identical_to_no_switch():
    plain = _run("plain", {})
    zero = _run("zero", ZERO_SWITCHES)
    assert plain["probs_len"] == zero["probs_len"] == 7
    assert plain["params"] == {"probs": list(C.SCENARIO_PROBS)}
    assert zero["params"]["probs"] == list(C.SCENARIO_PROBS) and zero["params"]["oedge"] == [0.4, 0.4, 0.42, 0, 0.9]
    assert plain["scenario_rows"] == zero["scenario_rows"] == list(C.SCENARIO_NAMES)
    assert plain["start"] == zero["start"]
    assert plain["after"] == zero["after"]
    assert plain["qpos"] == zero["qpos"]
