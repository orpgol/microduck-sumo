"""The user's 2026-11-02 decisions on REAL v2 envs on the CPU (server only): the start line and the statue under
VelStand at a zero command (F1/F1b), the v1 fighters' crouch gate and the pin rule (F2).

Two child processes (`python -I -c CHILD <repo root> <out dir>`, CUDA_VISIBLE_DEVICES="", the warp kernel cache in
<tree>/.warp_cache as smoke_v2 s0 does; each prints one RESULT JSON line the test asserts on):

1. START (real physics). A 4-env standard-start env whose releases are moved to bout_step 200 (both ducks wait 4 s,
   four times the ~1.1 s a joint hold at HOME stood), the learner fed noisy actions that the hold must ignore, env 1's
   opponent forced to R4's HOF slot (a v1 fighter waits under VelStand too). Every step: the held learner's raw
   action is VelStand's at a zero command on the observation the policy saw and its target HOME + it; the held
   opponent runs slot 0 with the command 0; both trunks' tilt and height. Then a 2-env "still" env with the learner
   never released (nothing touches the statue) run to its stall at 10 s: the statue stands under VelStand all bout.
2. GATES (frozen physics: `env.sim.step` is a no-op, so every step's root poses are exactly the ones the child
   writes; the referee, the opponent term with the real league (HOF R4/aware1 and r4_pusher checkpoints, slot_v1),
   the stats, the rewards, the recorder and the terminations all run for real; the contact sensor reads MuJoCo's
   sensordata from the forward pass on those poses). 16 envs, bench slice on the last 8 (entry e on env 8 + e),
   SUMO_V2_EVAL=1 (first bouts count and pay), the recorder self-flushing into <out>/replay:
     env 8   charger (VelStand body) crouching at z 0.075 m, 10 deg: fallen at 15 steps, VelStand takes over
     env 12  r4_pusher (v1) in the same crouch: never fallen, never taken over; the latch's crouch up gate counts
     env 13  r4_hof (v1): tipped 60 deg for 30 steps (fallen, taken over), standing 40 (hand-back at 5 VelStand
             raw-up steps, latch cleared at 25 crouch-up steps), then crouching (no re-fall, no takeover)
     env 0, 14 (ordinary / aware1_hof): the learner lying (90 deg) in contact: draw_pin 149 steps after its latch
     env 9   stander: pinned 100 steps, contact gone 30 steps (> 0.5 s: the count restarts), contact again: the pin
             fires 149 steps after the count restarted
     env 15  statue: pinned 100 steps, the learner stands up 30 steps (its latch clears: the count restarts),
             lies down again: the pin fires 149 steps after the new latch
   draw_pin then flows to the reward (the draw term pays W_DRAW_V2 on that step, sumo_pin terminates), the stats
   (SelfPlay/outcome/draw_pin, the bench D column), the replay labels (outcome_name draw_pin, opp_v1) and eval's
   tally (scripts/eval_v2.BenchTally on the same state).
Skips without mjlab (the laptop).
    CUDA_VISIBLE_DEVICES= python -I -m pytest -q -rs tests/v2/test_start_line_real_env.py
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

COMMON = r'''
import json, math, os, sys
root, out_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import mjlab.tasks  # noqa: F401  first (WP0 import order)
import torch
from mjlab.envs import ManagerBasedRlEnv
from duck_sumo.v2 import constants as C
from duck_sumo.v2 import env as V


def build(n, scenario):
    os.environ[C.ENV_SCENARIO] = scenario   # read by StartScenarioEvent.__init__ (one env at a time)
    cfg = V.make_sumo_v2_env_cfg(play=False)
    cfg.scene.num_envs = n
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def tilt_deg(data):
    return torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
'''

START_CHILD = COMMON + r'''
from duck_sumo.v2.hold import standstill_input
from duck_sumo.v2.velstand import load_velstand

out = {}
env = build(4, "standard")
st, jp, opp = env._sumo, env.action_manager.get_term("joint_pos"), env.action_manager.get_term("opponent")
robot, oppent, org = env.scene["robot"], env.scene["opponent"], env.scene.env_origins
vel = load_velstand("cpu", jp.velstand_path)
n = env.num_envs
gen = torch.Generator().manual_seed(0)
HOLD = 200
with torch.inference_mode():
    env.reset()
    st.release_self.fill_(HOLD)
    st.release_opp.fill_(HOLD)
    st.style[1], st.slot[1] = C.STYLE_LEARNED, C.SLOT_HOF_R4      # a v1 fighter waits under VelStand too
    out["slot_v1_1"] = bool(st.slot_v1[C.SLOT_HOF_R4])
    rows = {"tilt_self": [], "tilt_opp": [], "z_self": [], "z_opp": [], "vs_err": [], "target_err": [],
            "opp_still": [], "opp_slot": [], "opp_cmd": [], "held": [], "raw_fallen": [], "contact": [], "gap": []}
    for k in range(HOLD - 1):
        vs = vel(standstill_input(env.obs_buf["actor"]))
        act = torch.randn(n, env.action_manager.total_action_dim, generator=gen)   # ignored while held
        env.step(act)
        raw = env.action_manager.action[:, :C.ACT_DIM]
        rows["vs_err"].append(float((raw - vs).abs().max()))
        rows["target_err"].append(float((jp._processed_actions - (vs * jp._scale + jp._offset)).abs().max()))
        rows["held"].append(bool(jp.held().all()))
        rows["opp_still"].append(bool(opp.standstill().all()))
        rows["opp_slot"].append(int(opp.running_slots().max()))
        rows["opp_cmd"].append(float(opp._command.abs().max()))
        rows["tilt_self"].append(float(tilt_deg(robot.data).max()))
        rows["tilt_opp"].append(float(tilt_deg(oppent.data).max()))
        rows["z_self"].append(float((robot.data.root_link_pos_w[:, 2] - org[:, 2]).min()))
        rows["z_opp"].append(float((oppent.data.root_link_pos_w[:, 2] - org[:, 2]).min()))
        rows["raw_fallen"].append(int((st.down_held_self > 0).sum() + (st.down_held_opp > 0).sum()))
        rows["contact"].append(int(st.contact_ever.sum()))
        rows["gap"].append(float((oppent.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2])
                                 .norm(dim=-1).min()))
    out["start"] = rows
    out["start_reset_bufs"] = int(env.reset_buf.sum())
    out["start_bout_step"] = int(st.bout_step.min())
env.close()

env = build(2, "still")
st, opp = env._sumo, env.action_manager.get_term("opponent")
robot, oppent, org = env.scene["robot"], env.scene["opponent"], env.scene.env_origins
statue = {"tilt": [], "z": [], "still": [], "slot": [], "cmd": [], "learner_tilt": [], "outcome": [], "bout": [],
          "falls": [], "contact": [], "down": []}
with torch.inference_mode():
    env.reset()
    out["statue_style"] = [int(x) for x in st.style.tolist()]
    out["statue_release_opp"] = [int(x) for x in st.release_opp.tolist()]
    st.release_self.fill_(C.HOLD_FOREVER)        # the learner never walks: nothing touches the statue
    act = torch.zeros(2, env.action_manager.total_action_dim)
    for k in range(C.STALL_STEPS + 5):
        bout = st.bout_step.clone()
        env.step(act)
        statue["outcome"].append([int(x) for x in st.outcome_v2.tolist()])
        statue["bout"].append([int(x) for x in (bout + 1).tolist()])
        if bool(env.reset_buf.any()):
            break
        statue["tilt"].append(float(tilt_deg(oppent.data).max()))
        statue["learner_tilt"].append(float(tilt_deg(robot.data).max()))
        statue["z"].append(float((oppent.data.root_link_pos_w[:, 2] - org[:, 2]).min()))
        statue["still"].append(bool(opp.standstill().all()))
        statue["slot"].append(int(opp.running_slots().max()))
        statue["cmd"].append(float(opp._command.abs().max()))
        statue["falls"].append(int(st.falls_opp.sum() + st.falls_self.sum()))
        statue["down"].append(int((st.down_held_opp > 0).sum() + (st.down_held_self > 0).sum()))
        statue["contact"].append(int(st.contact_ever.sum()))
out["statue"] = statue
env.close()
print("RESULT " + json.dumps(out), flush=True)
'''

GATES_CHILD = COMMON + r'''
import importlib.util
from duck_sumo.v2 import replay_format as rf
from duck_sumo.v2 import stats as S
from duck_sumo.v2.referee import crouch_gate

spec = importlib.util.spec_from_file_location("eval_v2_child", os.path.join(root, "scripts", "eval_v2.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

env = build(16, "standard")
env.sim.step = lambda: None      # frozen physics: the referee judges exactly the poses written below
st = env._sumo
robot, oppent, org = env.scene["robot"], env.scene["opponent"], env.scene.env_origins
n = env.num_envs
ids = torch.arange(n)
draw_idx = env.reward_manager.active_terms.index("draw")
tally = E.BenchTally(len(C.BENCH_ENTRIES), "cpu", S.mix_category, S.MIX_NAMES)
PIN, PIN_GAP, PIN_UP, CHARGER, PUSHER, HOF_R4, AWARE, STANDER, STATUE = 0, 9, 15, 8, 12, 13, 14, 9, 15


def pose(x, z, yaw, tilt):
    """(x, z, yaw, tilt deg) -> root state row in env-local x (y 0): Rz(yaw) Ry(tilt), zero velocity."""
    p = math.radians(tilt)
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(p / 2), math.sin(p / 2)
    return [x, 0.0, z, cy * cp, -sy * sp, cy * sp, sy * cp] + [0.0] * 6

STAND_L, STAND_O = pose(-0.15, 0.12, 0.0, 0.0), pose(0.15, 0.12, math.pi, 0.0)
LYING_L = pose(-0.15, 0.06, 0.0, 90.0)
TOUCH_O = pose(-0.10, 0.12, math.pi, 0.0)            # standing right against the lying (or standing) learner
CROUCH_O = pose(0.15, 0.075, math.pi, 10.0)
TIPPED_O = pose(0.15, 0.07, math.pi, 60.0)
AWAY_O = pose(0.30, 0.12, math.pi, 0.0)              # 0.45 m from the learner, inside the ring: no contact


def schedule(e, k):
    """(learner, opponent) root states of env e at loop step k."""
    if e in (PIN, AWARE):
        return LYING_L, TOUCH_O
    if e == PIN_GAP:
        return LYING_L, (AWAY_O if 100 <= k < 130 else TOUCH_O)
    if e == PIN_UP:
        return (STAND_L if 100 <= k < 130 else LYING_L), TOUCH_O
    if e in (CHARGER, PUSHER):
        return STAND_L, CROUCH_O
    if e == HOF_R4:
        return STAND_L, (TIPPED_O if k < 30 else STAND_O if k < 70 else CROUCH_O)
    return STAND_L, STAND_O


def write(k):
    for ent, j in ((robot, 0), (oppent, 1)):
        rows = torch.tensor([schedule(e, k)[j] for e in range(n)])
        rows[:, :3] += org
        ent.write_root_state_to_sim(rows, env_ids=ids)


FIELDS = ("bout_step", "outcome_v2", "fallen_self", "fallen_opp", "down_held_opp", "up_held_opp",
          "up_held_latch_opp", "takeover", "takeovers", "contact_now", "steps_since_contact", "pin_steps", "pin",
          "falls_opp", "getups_opp")
out = {"slot_v1": [bool(x) for x in st.slot_v1.tolist()], "bench_entry": [int(x) for x in st.bench_entry.tolist()]}
trace = {e: [] for e in range(n)}
log_keys, draw_pay, pin_term, terminated = {}, {}, {}, {}
STEPS = 330
with torch.inference_mode():
    write(0)
    env.reset()
    out["crouch"] = [bool(x) for x in crouch_gate(st.slot_v1, st.slot, st.style).tolist()]
    out["style"] = [int(x) for x in st.style.tolist()]
    out["slot"] = [int(x) for x in st.slot.tolist()]
    act = torch.zeros(n, env.action_manager.total_action_dim)
    for k in range(STEPS):
        write(k)
        env.step(act)
        for e in range(n):
            trace[e].append({f: (int(getattr(st, f)[e]) if getattr(st, f).dtype != torch.bool
                                 else bool(getattr(st, f)[e])) for f in FIELDS})
            if int(st.outcome_v2[e]) == C.OV_DRAW_PIN and e not in draw_pay:
                draw_pay[e] = float(env.reward_manager._step_reward[e, draw_idx])
                pin_term[e] = bool(env.termination_manager.get_term("sumo_pin")[e])
                terminated[e] = bool(env.reset_terminated[e])
        tally.update(st.outcome_v2, st.exit_how, st.exit_fallen, st.bench_entry, st.first_bout, st.tainted)
        for key, v in env.extras.get("log", {}).items():
            if key in ("SelfPlay/outcome/draw_pin", "Episode_Termination/sumo_pin"):
                log_keys[key] = max(log_keys.get(key, 0.0), float(v))
    snap = env._sumo_stats.bench_snapshot(clear=False)
    env._sumo_replay.close()
out.update(trace=trace, draw_pay=draw_pay, pin_term=pin_term, terminated=terminated, log=log_keys,
           bench=snap, mix=tally.matrix(), mix_names=list(S.MIX_NAMES))
idx = rf.read_index(os.path.join(out_dir, "replay"))
out["replay"] = [{k: e.get(k) for k in ("env", "outcome_name", "opp_v1", "outcome_v2", "bout_step")} for e in idx]
env.close()
print("RESULT " + json.dumps(out), flush=True)
'''


def _child_env(extra=None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1", C.ENV_RECORDER: "off"})
    env.update(extra or {})
    env.setdefault("WARP_CACHE_PATH", str(ROOT / ".warp_cache"))
    env.pop("MICRODUCK_WARM_START", None)
    return env


def _run(code: str, out_dir: Path, extra=None) -> dict:
    pytest.importorskip("mjlab")
    pytest.importorskip("mjlab_microduck")
    pytest.importorskip("microduck_challenges")
    proc = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT), str(out_dir)], cwd=str(ROOT),
                          env=_child_env(extra), capture_output=True, text=True, timeout=3000)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-3000:], proc.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def test_start_line_and_statue_stand_under_velstand(tmp_path):
    r = _run(START_CHILD, tmp_path)
    s = r["start"]
    steps = len(s["tilt_self"])
    assert steps == 199 and r["start_reset_bufs"] == 0 and r["start_bout_step"] == 199 and r["slot_v1_1"]
    # the hold: VelStand at a zero command on what the policy saw, every held row, every step
    assert all(s["held"]) and max(s["vs_err"]) <= 1e-5 and max(s["target_err"]) <= 1e-5, (max(s["vs_err"]),)
    assert all(s["opp_still"]) and max(s["opp_slot"]) == C.SLOT_VELSTAND and max(s["opp_cmd"]) == 0.0
    # both ducks balance in place for 4 s (a joint hold at HOME was down in ~1.1 s): no raw fall, small tilt
    assert max(s["tilt_self"]) < 15.0 and max(s["tilt_opp"]) < 15.0, (max(s["tilt_self"]), max(s["tilt_opp"]))
    assert min(s["z_self"]) > C.UP_HEIGHT_M and min(s["z_opp"]) > C.UP_HEIGHT_M
    assert max(s["raw_fallen"]) == 0 and max(s["contact"]) == 0 and min(s["gap"]) > 0.25
    # the statue: still scenario, never released, VelStand at a zero command until the stall ends the bout at 10 s
    t = r["statue"]
    assert r["statue_style"] == [C.STYLE_STATUE] * 2 and r["statue_release_opp"] == [C.HOLD_FOREVER] * 2
    assert t["outcome"][-1] == [C.OV_DRAW_STALL] * 2 and t["bout"][-1] == [C.STALL_STEPS] * 2, t["bout"][-1]
    assert len(t["tilt"]) == C.STALL_STEPS - 1 and max(t["contact"]) == 0 and max(t["falls"]) == 0
    assert max(t["down"]) == 0
    assert max(t["tilt"]) < 15.0 and min(t["z"]) > C.UP_HEIGHT_M and max(t["learner_tilt"]) < 15.0, max(t["tilt"])
    assert all(t["still"]) and max(t["slot"]) == C.SLOT_VELSTAND and max(t["cmd"]) == 0.0


def _first(trace, cond):
    return next((i for i, row in enumerate(trace) if cond(row)), None)


def test_crouch_gate_takeover_and_pin_on_a_real_env(tmp_path):
    extra = {C.ENV_BENCH: "auto", C.ENV_BENCH_MIN_ENVS: "16", C.ENV_BENCH_PER_ENTRY: "1", C.ENV_EVAL: "1",
             C.ENV_RECORDER: "on", C.ENV_REPLAY_DIR: str(tmp_path / "replay"), C.ENV_REPLAY_ENVS: "0,12,13,14"}
    r = _run(GATES_CHILD, tmp_path, extra)
    v1 = r["slot_v1"]
    assert v1[C.SLOT_HOF_R4] and v1[C.SLOT_HOF_AWARE] and v1[C.SLOT_BENCH_PUSHER] and not v1[C.SLOT_VELSTAND]
    assert r["bench_entry"] == [-1] * 8 + list(range(8))
    crouch = r["crouch"]
    assert crouch[12] and crouch[13] and crouch[14] and not crouch[8] and not crouch[9] and not crouch[15]
    tr = {int(e): rows for e, rows in r["trace"].items()}

    # env 8, charger on VelStand's body, crouching at 7.5 cm: VelStand's gate calls it fallen, VelStand takes over
    c8 = tr[8]
    rise = _first(c8, lambda x: x["fallen_opp"])
    assert rise is not None and c8[rise]["down_held_opp"] == C.FALLEN_HOLD_STEPS
    assert c8[rise + 1]["takeover"] and c8[-1]["takeovers"] == 1 and c8[-1]["takeover"]
    # env 12, r4_pusher (v1) in the same crouch: never fallen, never taken over; up by the crouch up gate only
    c12 = tr[12]
    assert all(x["down_held_opp"] == 0 and not x["fallen_opp"] and not x["takeover"] for x in c12)
    assert c12[-1]["takeovers"] == 0 and c12[-1]["falls_opp"] == 0 and c12[-1]["outcome_v2"] == C.OV_NONE
    assert c12[-1]["up_held_opp"] == 0 and c12[-1]["up_held_latch_opp"] >= 300
    # env 13, r4_hof (v1): tipped -> fallen and taken over; standing -> hand-back at 5 raw-up steps, latch clear at
    # 25 crouch-up steps; crouching afterwards: no re-fall, no takeover
    c13 = tr[13]
    rise = _first(c13, lambda x: x["fallen_opp"])
    assert rise is not None and rise < 30 and c13[rise + 1]["takeover"]
    back = _first(c13, lambda x: x["takeovers"] == 1 and not x["takeover"])
    assert back is not None and c13[back - 1]["up_held_opp"] >= C.TAKEOVER_RELEASE_UP_STEPS
    assert c13[back - 1]["up_held_opp"] <= C.TAKEOVER_RELEASE_UP_STEPS + 1
    clear = _first(c13, lambda x: x["getups_opp"] == 1)
    assert clear is not None and c13[clear]["up_held_latch_opp"] == C.UP_HOLD_STEPS and clear < 70
    assert all(not x["fallen_opp"] and not x["takeover"] and x["down_held_opp"] == 0 for x in c13[80:])
    assert c13[-1]["takeovers"] == 1 and c13[-1]["falls_opp"] == 1 and c13[-1]["outcome_v2"] == C.OV_NONE

    # the pin rule: envs 0 (league draw) and 14 (aware1_hof): 149 steps after the learner's latch, in contact
    for e in (0, 14):
        c = tr[e]
        latch = _first(c, lambda x: x["fallen_self"])
        pin = _first(c, lambda x: x["outcome_v2"] != C.OV_NONE)
        assert latch is not None and pin is not None, e
        # the trace row is read after the step's reset (outcome_v2 survives it, the pin flag and contact do not)
        assert c[pin]["outcome_v2"] == C.OV_DRAW_PIN and pin - latch == C.PIN_STEPS - 1, (e, latch, pin)
        assert all(x["contact_now"] for x in c[latch:pin]) and c[pin - 1]["pin_steps"] == C.PIN_STEPS - 1
        assert c[pin]["bout_step"] == 0 and c[pin]["pin_steps"] == 0 and not c[pin]["pin"]   # a new bout began
    # env 9: contact gone for 30 steps (> 25): the count restarts, the pin fires 149 steps after it restarted
    c9 = tr[9]
    gap = [x["pin_steps"] for x in c9[100:132]]
    assert max(c9[i]["pin_steps"] for i in range(100)) >= 80 and 0 in gap
    restart = 100 + gap.index(0)
    assert c9[restart - 1]["steps_since_contact"] == C.PIN_CONTACT_GAP_STEPS
    again = _first(c9[restart:], lambda x: x["pin_steps"] == 1) + restart
    pin = _first(c9, lambda x: x["outcome_v2"] != C.OV_NONE)
    assert c9[pin]["outcome_v2"] == C.OV_DRAW_PIN and pin - again == C.PIN_STEPS - 1, (restart, again, pin)
    # env 15: the learner up for 30 steps: its latch clears, the count restarts; down again: pin 149 after the latch
    c15 = tr[15]
    cleared = _first(c15[100:], lambda x: not x["fallen_self"]) + 100
    assert c15[cleared]["pin_steps"] == 0 and c15[cleared - 1]["pin_steps"] >= 100
    relatch = _first(c15[cleared:], lambda x: x["fallen_self"]) + cleared
    pin = _first(c15, lambda x: x["outcome_v2"] != C.OV_NONE)
    assert c15[pin]["outcome_v2"] == C.OV_DRAW_PIN and pin - relatch == C.PIN_STEPS - 1, (cleared, relatch, pin)

    # draw_pin flows: the draw term pays W_DRAW_V2 on the pin step, sumo_pin terminated the bout (not a time-out)
    for e in (0, 9, 14, 15):
        assert r["draw_pay"][str(e)] == pytest.approx(C.W_DRAW_V2), e
        assert r["pin_term"][str(e)] and r["terminated"][str(e)], e
    assert r["log"]["Episode_Termination/sumo_pin"] >= 1 and r["log"]["SelfPlay/outcome/draw_pin"] > 0, r["log"]
    # stats' bench table: a draw for aware1_hof, stander and statue; eval's tally: draw_pin in the mix, a D
    for name in ("aware1_hof", "stander", "statue"):
        assert r["bench"][name]["d"] >= 1 and r["bench"][name]["w"] == 0 and r["bench"][name]["l"] == 0, name
    mix, names = r["mix"], r["mix_names"]
    aware = [i for i, (nm, _, _) in enumerate(C.BENCH_ENTRIES) if nm == "aware1_hof"][0]
    assert mix[aware][names.index("draw_pin")] >= 1
    # the replay labels: the pinned bouts read draw_pin; aware1's carries the crouch-gate flag
    rows = {(row["env"], row["outcome_name"]): row for row in r["replay"]}
    assert (0, "draw_pin") in rows and (14, "draw_pin") in rows, r["replay"]
    assert rows[(14, "draw_pin")]["opp_v1"] == 1 and rows[(14, "draw_pin")]["outcome_v2"] == C.OV_DRAW_PIN


def test_constants_the_children_rely_on():
    """Laptop-side sanity of the numbers the two children assert on (runs everywhere)."""
    assert C.PIN_STEPS == 150 and C.PIN_CONTACT_GAP_STEPS == 25 and C.STALL_STEPS == 500
    assert C.V1_FALLEN_HEIGHT_M < 0.075 < C.FALLEN_HEIGHT_M and math.cos(math.radians(10.0)) > math.cos(
        math.radians(C.UP_TILT_DEG))
    assert [e[0] for e in C.BENCH_ENTRIES] == ["charger", "stander", "matador", "circler", "r4_pusher", "r4_hof",
                                               "aware1_hof", "statue"]
