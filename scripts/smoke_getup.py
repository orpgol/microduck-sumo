"""Duck Sumo v2 get-up smoke: g0 (CPU checks), g1 (the GPU get-up gate) and probe (G1 families with any
learner checkpoint). Plan 9.3 G1 and section 6. Run from the v2 checkout on the server (D5):

    cd ~/Developer/microduck_sumo_v2 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate duck-sumo
    CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/smoke_getup.py g0
        # CPU only (forces CUDA_VISIBLE_DEVICES=""): imports; VelStand contract; load_velstand vs onnxruntime on
        # 256 random obs; SumoV2Actor at it 0 vs VelStand; a synthetic get-up BC pass; the harness cfg for
        # variants A/B/C with a MuJoCo (not Warp) scene compile. --step-env also builds a 4-env CPU env for
        # variant A and steps it 10 times: that compiles every mujoco_warp kernel for the CPU first (minutes,
        # written to warp's kernel cache), so it is opt-in.
    nice -n 19 python -I scripts/smoke_getup.py g1 [--variants A,B,C] [--sigmas 0.3,0.5] [--per-family 24]
        # GPU (needs the user's OK; one GPU job at a time): VelStand through every G1 family, per variant;
        # PASS/FAIL per blocking rule (INFO for the non-blocking ones), the sigma decision, contact peaks, VRAM;
        # JSON to --out. The G1 re-check after the calibration is variant A only:
        #   nice -n 19 python -I scripts/smoke_getup.py g1 --variants A      (54 families x 24 = 1296 envs)
    nice -n 19 python -I scripts/smoke_getup.py probe --checkpoint <model_N.pt|velstand> [--baseline probe.json]
        # GPU: the walking and prone families (sigma 0) with any checkpoint, camera columns "no track";
        # --baseline compares with an earlier probe's JSON (G3b items 1-2)

Command pause (G1 calibration): g1 and probe pause each family's twist and head-yaw command while the robot is
down, the learner's rule in the run (getup_gate.run_gate cmd_pause, camera_pilot.update_cmd_pause), and record
`cmd_pause` in the JSON; smoke_v2.py s1 refuses a G1 JSON without `cmd_pause: true`. `--no-cmd-pause` reproduces
the first G1 run (walk families kept their twist after a fall).

Floor (G1 review): the first G1 run stood on v1's +-1.5 m floor and its walkers left it (every "walking fall" was a
duck at the edge falling into the void). The harness floor now reaches +-G1_FLOOR_HALF_EXTENT_M (getup_gate
getup_gate_scene); g1 / probe record the compiled floor's half extent (`floor_half_extent_m`, measured from the
model) and s1 refuses a G1 JSON without it. Envs that still reach the edge are "off floor" and left out of every
rate (the `offfl` column); falls too late in the run for a rise to be seen are censored (`cens`).

`--device cpu` runs g1 / probe on the CPU as a dry run of the code path (use --per-family 1 --steps 20
--families ... to keep it short); it skips the GPU budget, and the mujoco_warp CPU kernels are cached in
<this tree>/.warp_cache unless WARP_CACHE_PATH is set (g0 too), so a CPU run writes only inside the tree.
Every check prints one `[PASS]` or `[FAIL]` line; `[INFO]` lines are measurements (and the non-blocking rules).
The exit code is 0 only when every counted check passed (g1: when at least one variant passes its gating rules,
plan 9.3's decision rule). Report, gpu_budget and _ContactPeak are imported from the v1
scripts/smoke.py (import only; the file is frozen). With `python -I` the cwd is not on sys.path, so this script
inserts its repo root itself (plan ground rule 8).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))   # only this tree (and its outputs: $SUMO_ROOT, when set, must name it, main)

from duck_sumo.v2 import constants as C  # noqa: E402  stdlib only

PARITY_TOL = 1e-5
PARITY_ROWS = 256
STEP_ENV_STEPS = 10
G1_NEED_GB = 6.0          # gpu_budget's need for the largest g1 batch (54 families x 24 = 1296 envs, two ducks, no
                          # PPO): MEASURED with nvidia-smi on 2026-11-02 (two g1 runs): peak 21.4 GB total with 15.8 GB
                          # resident (Ollama + trader) = 5.6 GB; the probe's batches are smaller
WARP_CACHE_DIRNAME = ".warp_cache"   # smoke_v2.py's: CPU kernels stay inside the tree (the prod rule)


def _v1_smoke():
    """scripts/smoke.py (v1) as a module, for Report, gpu_budget and _ContactPeak; it imports only stdlib and
    duck_sumo.constants at module level."""
    spec = importlib.util.spec_from_file_location("duck_sumo_v1_smoke", ROOT / "scripts" / "smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1 = _v1_smoke()
Report = V1.Report


def _out_path(args, stage: str) -> Path:
    if args.out:
        return Path(args.out).expanduser()
    return ROOT / "logs" / "getup_gate" / f"{stage}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)
    print(f"[INFO] wrote {path}", flush=True)


def _fmt(v, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def print_rows(rows) -> None:
    """One line per family."""
    head = (f"{'family':<30} {'n':>4} {'fell':>4} {'rose':>9} {'rise%':>6} {'t50':>5} {'t90':>5} {'vx':>6} "
            f"{'vy':>6} {'wz':>6} {'linerr':>6} {'headerr':>7} {'nan':>3} {'oppfell':>7} {'paused':>7} {'offfl':>5} "
            f"{'cens':>4}")
    print(head, flush=True)
    for r in rows:
        rate = r["rise_rate"]
        print(f"{r['family']:<30} {r['n']:>4} {r['fell']:>4} {str(r['rose']) + '/' + str(r['rise_den']):>9} "
              f"{_fmt(None if rate is None else 100 * rate, 0):>6} {_fmt(r['t_rise_p50'], 1):>5} "
              f"{_fmt(r['t_rise_p90'], 1):>5} {_fmt(r['vx']):>6} {_fmt(r['vy']):>6} {_fmt(r['wz']):>6} "
              f"{_fmt(r['lin_err']):>6} {_fmt(r['head_err']):>7} {r['nan']:>3} {r['opp_fell']:>7} "
              f"{r.get('paused_steps', 0):>7} {r.get('off_floor', 0):>5} {r.get('censored', 0):>4}", flush=True)


def check_tag(c) -> str:
    """PASS / FAIL for a blocking check, INFO for a non-blocking one (its result is in the line)."""
    return ("PASS" if c["ok"] else "FAIL") if c["blocking"] else "INFO"


def print_verdict(v: str, verdict, rows, recheck) -> None:
    """Every check of one variant (INFO lines say whether the reported rule was met), then the per-family falls
    of the G1 re-check's new walk families."""
    for c in verdict["checks"]:
        met = "" if c["blocking"] else (" (met)" if c["ok"] else " (no value)" if c.get("value") is None else
                                        " (not met)")
        print(f"  [{check_tag(c)}] [{v}] {c['name']}: {c['detail']}{met}", flush=True)
    by = {r["family"]: r for r in rows}
    for name in recheck:
        r = by.get(name)
        if r is not None:
            print(f"  [INFO] [{v}] new family {name} (twist {r['twist']}): fell {r['fell']}/{r['n']}, rose "
                  f"{r['rose']}/{r['rise_den']}, vx {_fmt(r['vx'])}, vy {_fmt(r['vy'])}, wz {_fmt(r['wz'])}, "
                  f"lin err {_fmt(r['lin_err'])}", flush=True)


def _device_ok(rep: Report, args, need_gb: float) -> bool:
    import torch

    if str(args.device).startswith("cuda"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        if not rep.check("CUDA available", torch.cuda.is_available(), f"device {args.device}"):
            return False
        return V1.gpu_budget(rep, need_gb, args.force_gpu)
    rep.info("device", f"{args.device}: a CPU dry run of the code path (no GPU budget check)")
    return True


# === g0: CPU ======================================================================================================


def g0(args, rep: Report) -> None:
    import torch

    rep.check("CPU only", not torch.cuda.is_available(),
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    torch.manual_seed(args.seed)
    with rep.guard("imports"):
        import mjlab.tasks  # noqa: F401  load order (WP0 note)

        from duck_sumo.v2 import actor, getup, getup_gate, velstand  # noqa: F401
        rep.check("imports: velstand, actor, getup, getup_gate", True)
        rep.check("duck_sumo.brain not imported", "duck_sumo.brain" not in sys.modules)
    with rep.guard("VelStand contract"):
        _g0_contract(rep)
    with rep.guard("load_velstand vs onnxruntime"):
        _g0_onnx_parity(rep, args.seed)
    with rep.guard("SumoV2Actor at it 0 vs VelStand"):
        _g0_actor(rep, args.seed)
    with rep.guard("get-up BC synthetic pass"):
        _g0_bc(rep, args.seed)
    for variant in ("A", "B", "C"):
        with rep.guard(f"harness cfg {variant}"):
            _g0_harness_cfg(rep, variant)
    with rep.guard("v1 cfg untouched by the harness"):
        _g0_v1_untouched(rep)
    if args.step_env:
        with rep.guard("harness env steps on CPU"):
            _g0_step_env(rep)
    else:
        rep.info("harness env steps on CPU", "skipped (--step-env: compiles every mujoco_warp kernel for the CPU)")


def _g0_contract(rep: Report) -> None:
    from mjlab_microduck.robot.microduck_constants import HOME_FRAME

    from duck_sumo.v2 import velstand

    path = velstand.velstand_path()
    meta = velstand.velstand_metadata(path)
    rep.info("velstand.onnx", f"{path}: {meta['input_dim']} -> {meta['output_dim']}, action_scale "
             f"{meta['action_scale']}, obs {meta['observation_names']}")
    home = velstand.home_from_patterns(HOME_FRAME.joint_pos)
    worst = max(abs(a - b) for a, b in zip(home, velstand.HOME_JOINT_POS))
    rep.check("HOME_JOINT_POS == installed HOME_FRAME", worst < 1e-9, f"max diff {worst:.1e}")
    terms = list(make_cfg_cached("A").observations["actor"].terms)
    velstand.check_contract(meta, home, terms)
    worst = max(abs(a - b) for a, b in zip(meta["default_joint_pos"], home))
    rep.check("check_contract (61 -> 14, joints, action_scale 1.0, obs names, HOME to 6e-4)", True,
              f"default_joint_pos vs HOME max {worst:.1e}; actor terms {terms}")
    bad = dict(meta)
    bad["joint_names"] = list(reversed(meta["joint_names"]))
    try:
        velstand.check_contract(bad, home, terms)
        refused = False
    except ValueError:
        refused = True
    rep.check("check_contract refuses a reordered joint list", refused)


_CFG_CACHE: dict = {}


def make_cfg_cached(variant: str):
    from duck_sumo.v2.getup_gate import make_getup_gate_cfg

    if variant not in _CFG_CACHE:
        _CFG_CACHE[variant] = make_getup_gate_cfg(variant, 4)
    return _CFG_CACHE[variant]


def velstand_obs(seq, n: int, seed: int, spread: float = 1.0):
    """(n, 61) observations in VelStand's own input distribution: mean + spread * std * N(0, 1)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    normalize = seq[0]
    return normalize.mean.reshape(1, -1) + spread * normalize.std.reshape(1, -1) * torch.randn(n, C.OBS_DIM,
                                                                                               generator=g)


def _g0_onnx_parity(rep: Report, seed: int) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch

    from duck_sumo.v2.velstand import load_velstand, velstand_path

    seq = load_velstand("cpu")
    rep.check("load_velstand: frozen, eval", not any(p.requires_grad for p in seq.parameters()) and not seq.training)
    sess = ort.InferenceSession(str(velstand_path()), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for spread, label in ((1.0, "1 std"), (3.0, "3 std")):
        obs = velstand_obs(seq, PARITY_ROWS, seed, spread)
        with torch.no_grad():
            ours = seq(obs).numpy()
        # The export fixes the batch dimension at 1: one row per run.
        ref = np.concatenate([sess.run(None, {name: obs[i:i + 1].numpy()})[0] for i in range(obs.shape[0])])
        diff = float(np.abs(ours - ref).max())
        scale = float(np.abs(ref).max())
        if spread == 1.0:
            rep.check(f"load_velstand == onnxruntime on {PARITY_ROWS} obs ({label}) to {PARITY_TOL:g}",
                      diff <= PARITY_TOL, f"max |diff| {diff:.2e}, max |action| {scale:.2f}")
        else:
            rep.info(f"load_velstand vs onnxruntime ({label})", f"max |diff| {diff:.2e}, max |action| {scale:.2f}")


def _make_sumo_v2_actor(width: int = C.V2_OBS_DIM):
    """SumoV2Actor built the way rsl_rl builds RL_CFG's actor (ppo.py:493), with v1 RL_CFG's model fields."""
    import torch
    from tensordict import TensorDict

    from duck_sumo.env import RL_CFG
    from duck_sumo.v2.actor import SumoV2Actor

    obs = TensorDict({"actor": torch.zeros(2, width), "critic": torch.zeros(2, 9)}, batch_size=[2])
    a = RL_CFG.actor
    actor = SumoV2Actor(obs, {"actor": ["actor"], "critic": ["critic"]}, "actor", C.ACT_DIM,
                        hidden_dims=tuple(a.hidden_dims), activation=a.activation,
                        obs_normalization=a.obs_normalization, distribution_cfg=dict(a.distribution_cfg))
    return actor


def _g0_actor(rep: Report, seed: int) -> None:
    import torch
    from tensordict import TensorDict

    from duck_sumo.v2.velstand import load_velstand

    seq = load_velstand("cpu")
    actor = _make_sumo_v2_actor()
    x61 = velstand_obs(seq, PARITY_ROWS, seed)
    g = torch.Generator().manual_seed(seed + 1)
    cam = 5.0 * torch.randn(PARITY_ROWS, C.PERCEPT_V2_DIM, generator=g)   # any values: zero columns
    x = torch.cat((x61, cam), dim=-1)
    with torch.no_grad():
        ours = actor(TensorDict({"actor": x}, batch_size=[PARITY_ROWS]))
        ref = seq(x61)
    diff = float((ours - ref).abs().max())
    rep.check(f"SumoV2Actor(obs71) == VelStand(obs[:, :61]) to {PARITY_TOL:g}", diff <= PARITY_TOL,
              f"max |diff| {diff:.2e} with camera columns ~ 5 N(0,1)")
    std = actor.distribution.std_param.detach()
    rep.check(f"action std = INIT_ACTION_STD ({C.INIT_ACTION_STD})", bool(torch.allclose(std, torch.full_like(
        std, C.INIT_ACTION_STD))), str(std.tolist()[:3]))
    before = {k: v.clone() for k, v in actor.obs_normalizer.state_dict().items()}
    actor.train()
    actor.update_normalization(TensorDict({"actor": 10.0 * x}, batch_size=[PARITY_ROWS]))
    after = actor.obs_normalizer.state_dict()
    rep.check("update_normalization is a no-op", all(torch.equal(before[k], after[k]) for k in before))
    w = actor.mlp[0].weight.detach()
    rep.check("mlp.0 camera columns are zero", bool((w[:, C.OBS_DIM:] == 0).all()), f"weight {tuple(w.shape)}")
    mean = actor.obs_normalizer._mean[0, C.OBS_DIM:].tolist()
    rep.check("camera normalizer = PERCEPT_V2_NORM_MEAN / _STD",
              all(abs(a - b) < 1e-6 for a, b in zip(mean, C.PERCEPT_V2_NORM_MEAN)) and all(
                  abs(a - b) < 1e-6 for a, b in zip(actor.obs_normalizer._std[0, C.OBS_DIM:].tolist(),
                                                    C.PERCEPT_V2_NORM_STD)))


def _g0_bc(rep: Report, seed: int) -> None:
    """PpoWithGetupBc on a synthetic rollout: fallen frames (tilted gravity) and upright ones; a real BC pass
    on the CPU, the same key set while frozen, and a BC optimizer state that survives save/load."""
    import torch
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    from duck_sumo.v2.getup import DEFAULT_GETUP_CFG, FROZEN_KEYS, PpoWithGetupBc

    torch.manual_seed(seed)
    T, N = 8, 64
    actor = _make_sumo_v2_actor()
    obs = TensorDict({"actor": torch.zeros(N, C.V2_OBS_DIM), "critic": torch.zeros(N, 9)}, batch_size=[N])
    critic = MLPModel(obs, {"actor": ["actor"], "critic": ["critic"]}, "critic", 1, hidden_dims=(32, 32),
                      activation="elu", obs_normalization=True)
    storage = RolloutStorage("rl", N, T, obs, [C.ACT_DIM], "cpu")
    alg = PpoWithGetupBc(actor, critic, storage, device="cpu", getup_cfg=dict(DEFAULT_GETUP_CFG))
    seq = alg.teacher
    x = velstand_obs(seq, T * N, seed).reshape(T, N, C.OBS_DIM)
    fallen = torch.rand(T, N) < 0.3
    tilt = torch.where(fallen, torch.full((T, N), math.radians(80.0)), torch.full((T, N), math.radians(5.0)))
    x[..., 3:6] = torch.stack((torch.sin(tilt), torch.zeros_like(tilt), -torch.cos(tilt)), dim=-1)
    x[..., 48:51] = torch.randn(T, N, 3) * 0.3        # a twist: the teacher's input zeroes it, so BC has work
    storage.observations["actor"][:] = torch.cat((x, torch.randn(T, N, C.PERCEPT_V2_DIM)), dim=-1)
    for p in actor.parameters():
        p.requires_grad_(False)
    frozen = alg._bc_enabled()
    for p in actor.parameters():
        p.requires_grad_(True)
    rep.check("BC skipped while the actor is frozen", not frozen)
    std0 = actor.distribution.std_param.detach().clone()
    out = alg._getup_bc()
    rep.check("BC pass ran (skipped 0, frozen 0)", out["getup_bc_skipped"] == 0 and out["getup_bc_frozen"] == 0,
              f"n {out['getup_bc_n']:.0f}, frac {out['getup_bc_frac']:.2f}, loss {out['getup_bc']:.4f}, trust "
              f"{out['getup_bc_trust']:.2e}, upright delta {out['bc_upright_delta']:.2e}")
    rep.check("same key set as FROZEN_KEYS", set(out) == set(FROZEN_KEYS), str(sorted(out)))
    rep.check("std untouched by BC", bool(torch.equal(std0, actor.distribution.std_param.detach())))
    saved = alg.save()
    state = saved.get("getup_optimizer_state_dict", {}).get("state", {})
    rep.check("save() carries a non-empty BC optimizer state", len(state) > 0, f"{len(state)} param states")


def _g0_harness_cfg(rep: Report, variant: str) -> None:
    from duck_sumo.v2 import getup_gate as G

    cfg = make_cfg_cached(variant)
    collision, solver = G.VARIANTS[variant]
    ok = (list(cfg.actions) == ["joint_pos", "opponent"] and isinstance(cfg.actions["opponent"],
                                                                         G.VelStandDuckActionCfg)
          and list(cfg.commands) == ["twist", "head_pose", "body_pose"]
          and list(cfg.observations) == ["actor"] and list(cfg.rewards) == ["upright"]
          and list(cfg.terminations) == ["time_out", "nan_state", "opponent_nan_state"]
          and not cfg.curriculum and not cfg.metrics and not cfg.recorders)
    rep.check(f"[{variant}] harness cfg terms", ok, f"actions {list(cfg.actions)}, commands {list(cfg.commands)}, "
              f"rewards {list(cfg.rewards)}, terminations {list(cfg.terminations)}")
    ev = list(cfg.events)
    rep.check(f"[{variant}] events: reset_base = GetupSpawnEvent, no reset_opponent_base, getup_prone last",
              cfg.events["reset_base"].func is G.GetupSpawnEvent and "reset_opponent_base" not in ev
              and ev[-1] == "getup_prone", str(ev))
    mj = cfg.sim.mujoco
    rep.check(f"[{variant}] solver {solver[0]}/{solver[1]}", (mj.iterations, mj.ls_iterations) == tuple(solver),
              f"{mj.iterations}/{mj.ls_iterations}, jacobian {mj.jacobian}")
    stats = G.scene_stats(cfg)
    fl = stats["floor"]
    rep.check(f"[{variant}] floor: v1's +-1.5 m tiles extended to +-{C.G1_FLOOR_HALF_EXTENT_M} m in <= 2 m tiles (D18), "
              "past every family's reach",
              abs(fl["half_extent"] - C.G1_FLOOR_HALF_EXTENT_M) < 1e-6 and fl["max_tile_m"] <= G.TILE_M + 1e-9
              and abs(fl["top_z"]) < 1e-9 and max(G.family_reach_m(f) for f in G.g1_families())
              <= fl["half_extent"] - G.OFF_FLOOR_MARGIN_M, str(fl))
    rep.check(f"[{variant}] scene compiles ({collision}), nv <= 60, robot owns qpos 0:7",
              stats["nv"] <= 60 and stats["first_free_body"].startswith("robot/"),
              f"nq {stats['nq']}, nv {stats['nv']}, ngeom {stats['ngeom']}, colliding geoms {stats['colliding']}, "
              f"qpos 0:7 = {stats['first_free_body']}")


def _g0_v1_untouched(rep: Report) -> None:
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG, get_standup_spec

    from duck_sumo.env import make_sumo_env_cfg

    v1 = make_sumo_env_cfg(False)
    ok = (v1.scene.entities["robot"].spec_fn is get_standup_spec and v1.scene.entities["opponent"].spec_fn is
          get_standup_spec and (v1.sim.mujoco.iterations, v1.sim.mujoco.ls_iterations) == (10, 20)
          and MICRODUCK_STANDUP_ROBOT_CFG.spec_fn is get_standup_spec and "reset_opponent_base" in v1.events
          and "twist_opp" in v1.commands)
    rep.check("v1 sumo cfg and the standup entity unchanged after building B/C", ok)


def _g0_step_env(rep: Report) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from duck_sumo.v2 import getup_gate as G
    from duck_sumo.v2.velstand import load_velstand

    fams = (G.family_spec("prone_face_up_home"), G.family_spec("push_stand_k1"), G.family_spec("walk_vx0.3"),
            G.family_spec("pileup"))
    cfg = G.make_getup_gate_cfg("A", 4, families=fams)
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    rep.info("CPU env built", f"4 envs in {time.time() - t0:.0f} s")
    layout = G.FamilyLayout(fams, env.num_envs, env.device)
    metrics = G.run_gate(env, load_velstand("cpu"), layout, num_steps=STEP_ENV_STEPS)
    rows = metrics.summary()
    rep.check(f"harness env stepped {STEP_ENV_STEPS} times, finite", sum(r["nan"] for r in rows) == 0)
    rep.check("no v1 state created (env._sumo absent)", getattr(env, "_sumo", None) is None)
    rep.check("robot is the first entity", list(env.scene.entities)[0] == "robot", str(list(env.scene.entities)))
    env.close()


# === g1: the gate (GPU) =============================================================================================


def g1(args, rep: Report) -> None:
    if not _device_ok(rep, args, args.need_gb):
        return
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from duck_sumo.v2 import getup_gate as G
    from duck_sumo.v2.velstand import load_velstand

    torch.manual_seed(args.seed)
    sigmas = tuple(float(s) for s in args.sigmas.split(",") if s.strip())
    families = G.select_families(G.g1_families(sigmas), _patterns(args.families))
    num_envs = len(families) * args.per_family
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]
    cmd_pause = not args.no_cmd_pause
    rep.info("g1", f"{len(families)} families x {args.per_family} envs = {num_envs} envs, variants {variants}, "
             f"sigmas {sigmas}, device {args.device}, command pause {'on' if cmd_pause else 'OFF (--no-cmd-pause)'}")
    out = {"stage": "g1", "device": args.device, "num_envs": num_envs, "per_family": args.per_family,
           "families": [f.name for f in families], "cmd_pause": cmd_pause, "variants": {}}
    passed = {}
    cuda = str(args.device).startswith("cuda")
    for v in variants:
        env = None
        with rep.guard(f"g1 variant {v}"):
            try:
                cfg = G.make_getup_gate_cfg(v, num_envs, families=families)
                t0 = time.time()
                env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
                build_s = time.time() - t0
                layout = G.FamilyLayout(families, env.num_envs, env.device)
                floor = G.floor_stats(env.sim.mj_model)
                rep.info(f"[{v}] floor", f"{floor['tiles']} tiles, half extent {floor['half_extent']:.2f} m (need >= "
                         f"{C.G1_FLOOR_HALF_EXTENT_M}), widest tile {floor['max_tile_m']:.2f} m")
                out["floor_half_extent_m"] = min(out.get("floor_half_extent_m", math.inf), floor["half_extent"])
                peak = V1._ContactPeak(env)
                if not peak.ok:
                    rep.info(f"[{v}] contact peaks", f"not measurable: {peak.why}")
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                metrics = G.run_gate(env, load_velstand(env.device), layout, num_steps=args.steps,
                                     contact_peak=peak if peak.ok else None, log_every=100, cmd_pause=cmd_pause,
                                     floor_half_extent=floor["half_extent"])
                run_s = time.time() - t0
                rows = metrics.summary()
                contacts = {"peak_world": peak.peak_world, "peak_nefc": peak.peak_nefc} if peak.ok else None
                verdict = G.gate_verdict(rows, contacts, cfg.sim.nconmax, cfg.sim.njmax, cmd_pause=cmd_pause)
                print(f"\n== G1 variant {v} ({G.VARIANTS[v][0]}, solver {G.VARIANTS[v][1]}, command pause "
                      f"{'on' if cmd_pause else 'off'}) ==", flush=True)
                print_rows(rows)
                print_verdict(v, verdict, rows, G.RECHECK_WALK_FAMILIES + G.KICKWALK_FAMILIES)
                passed[v] = verdict["passed"]
                mem = {}
                if cuda:
                    peak_b = torch.cuda.max_memory_allocated()
                    mem = {"max_allocated_gb": peak_b / 2 ** 30,
                           "est_2048_envs_gb": peak_b / 2 ** 30 * 2048 / num_envs}
                    rep.info(f"[{v}] VRAM", f"torch max allocated {mem['max_allocated_gb']:.2f} GB at {num_envs} "
                             f"envs; linear estimate at 2048 envs {mem['est_2048_envs_gb']:.2f} GB (contact scratch "
                             f"scales with envs x nconmax {cfg.sim.nconmax})")
                rep.info(f"[{v}] timing", f"build {build_s:.0f} s, {metrics.steps} steps in {run_s:.0f} s")
                if contacts:
                    rep.info(f"[{v}] contacts", f"peak per world {peak.peak_world} (nconmax {cfg.sim.nconmax}), "
                             f"peak nefc {peak.peak_nefc} (njmax {cfg.sim.njmax}), peak total {peak.peak_total}")
                rep.info(f"[{v}] decision", f"blocking rules {'PASS' if verdict['passed'] else 'FAIL'}; sigma rule -> "
                         f"V2_MAX_ACTION_STD {verdict['max_action_std']}; pile-up ok {verdict['pileup_ok']}")
                out["variants"][v] = {"collision": G.VARIANTS[v][0], "solver": list(G.VARIANTS[v][1]), "rows": rows,
                                      "verdict": verdict, "contacts": contacts, "memory": mem,
                                      "build_s": build_s, "run_s": run_s, "steps": metrics.steps,
                                      "cmd_pause": cmd_pause, "floor": floor}
            finally:
                if env is not None:   # a failed variant must not hold GPU memory for the next one
                    env.close()
                    env = None
                if cuda:
                    torch.cuda.empty_cache()
    if passed.get("A"):
        decision = "A passes: keep the defaults (groundcontact, 10/20)"
    elif any(passed.values()):
        decision = (f"A fails, {[v for v, ok in passed.items() if ok]} pass: D1 to the user (throughput, VRAM, the "
                    "1536-env fallback, R3/R4/aware1 trained on groundcontact)")
    else:
        decision = "no variant passes: stop; the spec's get-up requirement cannot be met as designed"
    out["decision"] = decision
    _write_json(_out_path(args, "g1"), out)
    rep.check("G1 decision: at least one variant passes", any(passed.values()), decision)


# === probe ==========================================================================================================


def probe(args, rep: Report) -> None:
    if not args.checkpoint:
        rep.check("probe: --checkpoint given", False, "pass model_N.pt or velstand")
        return
    if not _device_ok(rep, args, args.need_gb):
        return
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from duck_sumo.v2 import getup_gate as G

    torch.manual_seed(args.seed)
    families = G.select_families(G.probe_families(), _patterns(args.families))
    num_envs = len(families) * args.per_family
    variant = args.variants.split(",")[0].strip().upper()
    with rep.guard("probe"):
        cfg = G.make_getup_gate_cfg(variant, num_envs, families=families)
        env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
        layout = G.FamilyLayout(families, env.num_envs, env.device)
        floor = G.floor_stats(env.sim.mj_model)
        policy, desc = G.make_probe_policy(args.checkpoint, env.device)
        cmd_pause = not args.no_cmd_pause
        rep.info("probe", f"{desc}; variant {variant}; {len(families)} families x {args.per_family} envs; command "
                 f"pause {'on' if cmd_pause else 'off'}")
        metrics = G.run_gate(env, policy, layout, num_steps=args.steps, log_every=100, cmd_pause=cmd_pause,
                             floor_half_extent=floor["half_extent"])
        rows = metrics.summary()
        summary = G.probe_summary(rows)
        print_rows(rows)
        rep.info("probe summary", json.dumps(summary))
        rep.check("probe: no NaN", sum(r["nan"] for r in rows) == 0)
        out = {"stage": "probe", "checkpoint": args.checkpoint, "description": desc, "variant": variant,
               "cmd_pause": cmd_pause, "floor_half_extent_m": floor["half_extent"], "rows": rows, "summary": summary}
        if args.baseline:
            base_json = json.loads(Path(args.baseline).expanduser().read_text())
            base = base_json["summary"]
            if bool(base_json.get("cmd_pause", False)) != cmd_pause:
                rep.check("probe: baseline ran with the same command pause", False,
                          f"baseline cmd_pause {base_json.get('cmd_pause')}, this run {cmd_pause}")
            out["compare"] = G.probe_compare(base, summary)
            for c in out["compare"]:
                rep.check(c["name"], c["ok"], c["detail"])
        _write_json(_out_path(args, "probe"), out)
        env.close()


def _patterns(text):
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("g0", "g1", "probe"))
    p.add_argument("--device", default="cuda:0", help="g1 / probe device (cpu: a dry run); g0 always runs on CPU")
    p.add_argument("--variants", default="A,B,C", help="g1: variants to run; probe: the first one (default A)")
    p.add_argument("--sigmas", default="0.3,0.5", help="g1: action-noise families besides sigma 0 (add 0.35 when "
                   "the sigma 0.5 rule fails)")
    p.add_argument("--per-family", type=int, default=24, help="envs per family (plan: >= 24)")
    p.add_argument("--families", default="", help="comma-separated family-name prefixes to run (default: all)")
    p.add_argument("--steps", type=int, default=None, help="steps per run (default: the 12.5 s episode minus one)")
    p.add_argument("--checkpoint", default="", help="probe: model_N.pt or 'velstand'")
    p.add_argument("--baseline", default="", help="probe: an earlier probe JSON to compare with (G3b)")
    p.add_argument("--out", default="", help="JSON output (default <this tree>/logs/getup_gate/<stage>_<time>.json)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--need-gb", type=float, default=G1_NEED_GB, help="GPU budget need (g1 at 1296 envs, no PPO)")
    p.add_argument("--force-gpu", action="store_true", help="skip the GPU budget refusal")
    p.add_argument("--step-env", action="store_true", help="g0: also build and step a 4-env CPU env (slow first time)")
    p.add_argument("--no-cmd-pause", action="store_true", help="g1 / probe: never pause the family commands while the "
                   "robot is down (reproduces the first G1 run; s1 refuses such a JSON)")
    args = p.parse_args()
    value = os.environ.get(C.ENV_ROOT, "").strip()
    if value and Path(value).expanduser().resolve() != ROOT:
        sys.exit(f"[smoke_getup] {C.ENV_ROOT}={value} is not this script's tree {ROOT}: unset it, or run the scripts "
                 "of the tree it names (the code, the checks and logs/getup_gate/ all come from one checkout)")
    if args.stage == "g0":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""   # before torch is imported
        args.device = "cpu"
    if str(args.device).startswith("cpu"):
        os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / WARP_CACHE_DIRNAME))   # before warp is imported
    rep = Report()
    {"g0": g0, "g1": g1, "probe": probe}[args.stage](args, rep)
    return rep.summary(args.stage)


if __name__ == "__main__":
    sys.exit(main())
