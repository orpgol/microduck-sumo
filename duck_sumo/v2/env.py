"""Duck Sumo v2's environment and PPO configs (plans/sumo_v2_impl_plan.md 5.15): the v1 sumo env, deep-copied, with
every v2 term wired in, and V2_RL_CFG.

`make_sumo_v2_env_cfg(play)` starts from `deepcopy(make_sumo_env_cfg(play))` (the brain.py:632 pattern) and assigns
new cfg objects; it never mutates a v1 singleton (plan section 7: tests/v2/test_v1_golden.py dumps every v1 cfg
after this module built its cfgs and compares them with the golden file). In order:

  scene/sim     SUMO_V2_COLLISION ("groundcontact" default: the standup model of the tug, tug env.py:140, 524;
                "allcollisions": both ducks' spec_fn swapped, actuators and the opponent's nominal battery kept) and
                SUMO_V2_SOLVER ("10/20" default, "30/50" VelStand prod), through getup_gate.apply_collision_solver,
                the one implementation the G1 harness also uses. nconmax/njmax stay v1's 200/1500.
  episode       V2_EPISODE_S (20.5 s) in train AND play; V2_NUM_ENVS / V2_PLAY_NUM_ENVS
  actions       joint_pos = HeldJointPositionActionCfg (same key, same fields, first position: the ONNX exporter and
                the start-line hold, VelStand at a zero walk command until the release, plan 5.4 as amended by the
                user 2026-11-02); opponent = SumoOpponentActionV2Cfg (league, VelStand takeover, statue, holds,
                sensing noise, plan 5.9). Both resolve the same VelStand ONNX (SUMO_V2_VELSTAND or the default)
  commands      twist = CameraPilotCommandCfg, head_pose = HeadServoPoseCommandCfg (head_yaw range 0, servo on unless
                SUMO_V2_HEAD_SERVO=off), body_pose ranges all 0, twist_opp = OpponentPilotCommandCfg (its head-yaw
                servo follows the same switch). Order kept: twist first, so the learner's pilot is the first percept
                reader after the forward (plan 5.5)
  terminations  referee (SumoRefereeV2), sumo_stats (SumoStatsV2), the v1 sumo_loss / sumo_win / sumo_void / stall,
                sumo_pin (the pin rule's draw, user 2026-11-02), sumo_broken, time_out, nan_state,
                opponent_nan_state
  rewards       outcome weights W_*_V2, PushPotentialV2, the 5.2 fallen/camera gates around the inherited terms (same
                keys and weights, so the curriculum still finds them), the yaw-free head terms, fallen_tax, in_view,
                head_yaw_limit
  curricula     action_rate_weight = ACTION_RATE_STAGES (cap -0.3), head_pose_bias_weight = HEAD_BIAS_STAGES (cap 1.0)
  events        reset_base = StartScenarioEvent in place, reset_opponent_base dropped, the opponent's foot friction and
                trunk mass DR appended; s3b only: the learner prone event (SUMO_V2_PRONE_PROB > 0, appended LAST, after
                the joint resets, which would otherwise overwrite its random joints) and interval pushes
                (SUMO_V2_PUSH_MPS > 0)
  observations  actor: + percept_v2 (71 inputs); critic: - opp_slot, + percept_v2, + v2_bout (38)
  recorders     replay = SumoReplayRecorder on REPLAY_ENV_IDS ({} with SUMO_V2_RECORDER=off), in train AND play: the
                runner points it at <run>/replay and flushes it once per iteration; with SUMO_V2_REPLAY_DIR set (play,
                eval_v2) it flushes itself into that directory (plan 5.13)

The environment variables are read once, when a cfg is built (`env_options`). tasks.register() builds the train and
play cfgs at registration, so set them before the launcher registers v2 (scripts/train_sumo_v2.py, eval_v2.py).

V2_RL_CFG = v1 RL_CFG (tug PPO, lr 1e-4, entropy 0.005, 24 steps per env, tensorboard) with the SumoV2Actor (VelStand
init widened to 71, frozen normalizer), PpoWithGetupBcCfg (gamma 0.995 passed once, the get-up BC anchor's getup_cfg),
experiment sumo_v2, save interval 50 (= the league's write interval), 2000 iterations.

Layout: the pure part (environment-variable parsing, the curriculum stage lists) is above the marker and runs on the
laptop's Python 3.9 (tests/v2/test_env_v2.py executes only that text there); the cfg builders need mjlab and run on
the server. The mjlab part imports mjlab.tasks first: imported first in a fresh process, mjlab_microduck.tasks makes
mjlab skip microduck_challenges' tasks (circular import; WP0 finding).
"""

from __future__ import annotations

import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from duck_sumo.v2.constants import (
    ACTION_RATE_STAGES,
    ENV_COLLISION,
    ENV_HEAD_SERVO,
    ENV_PRONE_PROB,
    ENV_PUSH_MPS,
    ENV_RECORDER,
    ENV_SOLVER,
    HEAD_BIAS_STAGES,
)

# --- Module-local constants (only the cfg builder uses them) ----------------------------------------------------------
COLLISIONS = ("groundcontact", "allcollisions")
DEFAULT_COLLISION = "groundcontact"
DEFAULT_SOLVER = "10/20"
SWITCHES = ("on", "off")
# s3b learner prone spawns (plan 5.15 step 8): installed signature mdp.py:4578-4591, z from velstand cfg :582-594.
PRONE_FACE_DOWN_PROB, PRONE_SIDE_PROB, PRONE_JOINT_RANDOM_PROB = 0.5, 0.5, 0.5
PRONE_Z_M = (0.05, 0.09)
PUSH_INTERVAL_S = (3.0, 6.0)            # s3b interval pushes on the learner, every 3-6 s (plan 5.15 step 8)
OPP_FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")
OPP_MASS_BODIES = ("trunk_base",)

# Term keys this module writes (s0 and tests/v2/test_env_v2.py check them).
TERMINATION_ORDER = ("referee", "sumo_stats", "sumo_loss", "sumo_win", "sumo_void", "stall", "sumo_pin",
                     "sumo_broken", "time_out", "nan_state", "opponent_nan_state")
GATED_POSITIVE = ("track_linear_velocity", "track_angular_velocity", "pose", "air_time")   # x 0 while raw fallen
GATED_PENALTY = ("action_rate_l2", "body_ang_vel", "angular_momentum", "foot_slip")        # x FALLEN_PENALTY_SCALE
CAMERA_GATED = ("track_linear_velocity",)
UNGATED = ("upright", "dof_pos_limits", "self_collisions")
NEW_REWARDS = ("fallen_tax", "in_view", "head_yaw_limit")
EVENTS_DROPPED = ("reset_opponent_base",)
EVENTS_ADDED = ("foot_friction_opp", "randomize_mass_inertia_opp")
PRONE_EVENT, PUSH_EVENT = "learner_prone", "learner_push"
PERCEPT_TERM, BOUT_TERM = "percept_v2", "v2_bout"
RECORDER_KEY = "replay"


def _float(environ: Mapping[str, str], name: str, default: float, lo: float, hi: float) -> float:
    raw = environ.get(name, "").strip()
    try:
        value = float(raw) if raw else float(default)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def parse_solver(text: str) -> Tuple[int, int]:
    """"10/20" -> (10, 20): solver iterations / line-search iterations (SUMO_V2_SOLVER's format), both >= 1."""
    parts = str(text).strip().split("/")
    try:
        it, ls = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"{ENV_SOLVER} must be 'iterations/ls_iterations' such as 10/20, got {text!r}") from None
    if it < 1 or ls < 1:
        raise ValueError(f"{ENV_SOLVER} iterations must be >= 1, got {text!r}")
    return it, ls


def env_options(environ: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """The cfg-build switches from the environment (read once per cfg build), validated:
    collision (ENV_COLLISION), solver (ENV_SOLVER, as (it, ls)), recorder (ENV_RECORDER on/off -> bool),
    head_servo (ENV_HEAD_SERVO: anything but "off" is on), prone_prob (ENV_PRONE_PROB in [0, 1]) and push_mps
    (ENV_PUSH_MPS in [0, 5]). A bad value raises ValueError naming the variable."""
    environ = os.environ if environ is None else environ
    collision = environ.get(ENV_COLLISION, "").strip().lower() or DEFAULT_COLLISION
    if collision not in COLLISIONS:
        raise ValueError(f"{ENV_COLLISION} must be one of {COLLISIONS}, got {collision!r}")
    recorder = environ.get(ENV_RECORDER, "").strip().lower() or "on"
    if recorder not in SWITCHES:
        raise ValueError(f"{ENV_RECORDER} must be 'on' or 'off', got {recorder!r}")
    return {
        "collision": collision,
        "solver": parse_solver(environ.get(ENV_SOLVER, "").strip() or DEFAULT_SOLVER),
        "recorder": recorder == "on",
        "head_servo": environ.get(ENV_HEAD_SERVO, "").strip().lower() != "off",
        "prone_prob": _float(environ, ENV_PRONE_PROB, 0.0, 0.0, 1.0),
        "push_mps": _float(environ, ENV_PUSH_MPS, 0.0, 0.0, 5.0),
    }


def weight_stages(stages: Sequence[Tuple[int, float]]) -> List[dict]:
    """ACTION_RATE_STAGES-style ((step, weight), ...) as the reward_weight curriculum's list of dicts
    (tug env.py:1091-1104, microduck mdp.py:3584-3604)."""
    return [{"step": int(s), "weight": float(w)} for s, w in stages]


ACTION_RATE_WEIGHT_STAGES = weight_stages(ACTION_RATE_STAGES)
HEAD_BIAS_WEIGHT_STAGES = weight_stages(HEAD_BIAS_STAGES)


# >>> mjlab part <<<
# Everything below needs mjlab, mjlab_microduck, microduck_challenges and rsl_rl (Python >= 3.10).

import mjlab.tasks  # noqa: E402,F401  first: load order of the task plugins (module docstring)

from copy import deepcopy  # noqa: E402
from dataclasses import fields, replace  # noqa: E402

from microduck_challenges.tug_of_war.rewards import ended_by  # noqa: E402
from mjlab.envs import ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.envs.mdp import push_by_setting_velocity  # noqa: E402
from mjlab.managers import (  # noqa: E402
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.managers.recorder_manager import RecorderTermCfg  # noqa: E402
from mjlab_microduck.tasks import mdp as microduck_mdp  # noqa: E402

from duck_sumo.env import RL_CFG, make_sumo_env_cfg  # noqa: E402  v1, imported only (frozen; deep-copied below)
from duck_sumo.pilot import SumoPilotCommandCfg  # noqa: E402
from duck_sumo.referee import draw_reward  # noqa: E402
from duck_sumo.v2 import experiment  # noqa: E402
from duck_sumo.v2.constants import (  # noqa: E402
    BC_ANCHOR_TILT_DEG,
    BC_COEF,
    BC_EPOCHS,
    BC_LR,
    BC_MIN_FALLEN,
    BC_MIN_MINIBATCH,
    BC_MINI_BATCHES,
    BC_TILT_DEG,
    BC_TRUST_COEF,
    BC_TWIST_SLICE,
    BC_UPRIGHT_SAMPLE,
    FALLEN_PENALTY_SCALE,
    PUSH_SCALE_M,
    REPLAY_ENV_IDS,
    RING_RADIUS_M,
    SCENARIO_PROBS,
    SETTLE_STEPS,
    V2_EPISODE_S,
    V2_EXPERIMENT_NAME,
    V2_GAMMA,
    V2_MAX_ITERATIONS,
    V2_NUM_ENVS,
    V2_PLAY_NUM_ENVS,
    V2_RUN_NAME,
    V2_SAVE_INTERVAL,
    W_DRAW_V2,
    W_FALLEN_TAX,
    W_HEAD_TRACK_V2,
    W_HEAD_YAW_LIMIT,
    W_IN_VIEW,
    W_LOSS_V2,
    W_PUSH,
    W_WIN_V2,
)
from duck_sumo.v2.getup import PpoWithGetupBcCfg  # noqa: E402
from duck_sumo.v2.getup_gate import apply_collision_solver  # noqa: E402
from duck_sumo.v2.hold import HeldJointPositionActionCfg  # noqa: E402
from duck_sumo.v2.opponent import SumoOpponentActionV2Cfg  # noqa: E402
from duck_sumo.v2.perception import PerceptV2Obs  # noqa: E402
from duck_sumo.v2.pilots import CameraPilotCommandCfg, HeadServoPoseCommandCfg, OpponentPilotCommandCfg  # noqa: E402
from duck_sumo.v2.referee import SumoRefereeV2, sumo_broken, sumo_pin, v2_bout_obs  # noqa: E402
from duck_sumo.v2.replay import SumoReplayRecorder  # noqa: E402
from duck_sumo.v2.rewards import (  # noqa: E402
    FallenTax,
    GatedTerm,
    HeadPoseBiasNoYaw,
    PushExplore,
    PushPotentialV2,
    head_pose_tracking_no_yaw,
    head_yaw_soft_limit,
    opponent_in_view,
)
from duck_sumo.v2.spawn import StartScenarioEvent  # noqa: E402
from duck_sumo.v2.stats import SumoStatsV2  # noqa: E402

# The v1 pilot's own fields (pilot.py:97-131): dropped when a v2 pilot cfg is built from the v1 `twist` cfg, so the
# v2 cfg's defaults (camera ranges, TWIST_LIMITS, its own entity and target) apply. Only the base
# VelocityCommandCommandOnlyCfg fields (resampling period, the neutralised base draw, viz) are carried over.
_PILOT_OWN_FIELDS = frozenset(f.name for f in fields(SumoPilotCommandCfg)) - frozenset(
    f.name for f in fields(microduck_mdp.VelocityCommandCommandOnlyCfg))
_PILOT_DROP = _PILOT_OWN_FIELDS | {"entity_name", "ranges"}


def _init_fields(cfg, drop=frozenset()) -> dict:
    """A dataclass cfg's init fields, deep-copied (the new cfg shares no list, dict or nested cfg with v1)."""
    return {f.name: deepcopy(getattr(cfg, f.name)) for f in fields(cfg) if f.init and f.name not in drop}


def _gated(term: RewardTermCfg, fallen_scale: float, camera_gate: bool = False, inner_func=None,
           inner_params: Optional[dict] = None, weight: Optional[float] = None) -> RewardTermCfg:
    """RewardTermCfg(func=GatedTerm) around an inherited term (plan 5.2 table): same weight unless given."""
    return RewardTermCfg(
        func=GatedTerm,
        weight=float(term.weight if weight is None else weight),
        params={
            "inner_func": term.func if inner_func is None else inner_func,
            "inner_params": deepcopy(dict(term.params if inner_params is None else inner_params)),
            "fallen_scale": float(fallen_scale),
            "camera_gate": bool(camera_gate),
        },
    )


def _commands(cfg, opts) -> dict:
    """twist, head_pose, body_pose, twist_opp (v1 order kept; plan 5.15 step 5)."""
    v1 = cfg.commands
    base = _init_fields(v1["twist"], _PILOT_DROP)
    head = v1["head_pose"]
    r = [tuple(x) for x in head.ranges]
    r[2] = (0.0, 0.0)   # head_yaw: the servo writes this column (pilots.HEAD_YAW_COLUMN)
    head_fields = _init_fields(head, {"ranges"})
    body = v1["body_pose"]
    return {
        "twist": CameraPilotCommandCfg(**deepcopy(base)),
        "head_pose": HeadServoPoseCommandCfg(**head_fields, ranges=tuple(r), servo=bool(opts["head_servo"])),
        "body_pose": replace(body, ranges=tuple((0.0, 0.0) for _ in body.ranges)),
        "twist_opp": OpponentPilotCommandCfg(**deepcopy(base), head_servo=bool(opts["head_servo"])),
    }


def _terminations(cfg, play: bool) -> dict:
    v1 = cfg.terminations
    return {
        "referee": TerminationTermCfg(
            func=SumoRefereeV2,
            time_out=False,
            params={"ring_radius": RING_RADIUS_M, "settle_steps": SETTLE_STEPS, "contact_sensor": "duck_contact",
                    "log_bouts": bool(play)},
        ),
        "sumo_stats": TerminationTermCfg(func=SumoStatsV2, time_out=False),
        "sumo_loss": v1["sumo_loss"],
        "sumo_win": v1["sumo_win"],
        "sumo_void": v1["sumo_void"],
        "stall": v1["stall"],
        "sumo_pin": TerminationTermCfg(func=sumo_pin, time_out=False),
        "sumo_broken": TerminationTermCfg(func=sumo_broken, time_out=False),
        "time_out": v1["time_out"],
        "nan_state": v1["nan_state"],
        "opponent_nan_state": v1["opponent_nan_state"],
    }


def _rewards(cfg) -> dict:
    """The 5.2 table, keys and order of v1 kept, then the new terms."""
    out = {}
    for key, term in cfg.rewards.items():
        if key in GATED_POSITIVE:
            out[key] = _gated(term, 0.0, camera_gate=key in CAMERA_GATED)
        elif key in GATED_PENALTY:
            out[key] = _gated(term, FALLEN_PENALTY_SCALE)
        elif key == "head_pose_tracking":
            out[key] = _gated(term, 0.0, inner_func=head_pose_tracking_no_yaw,
                              inner_params={"command_name": "head_pose", "std": float(term.params.get("std", 0.5))},
                              weight=W_HEAD_TRACK_V2)
        elif key == "head_pose_bias":
            out[key] = RewardTermCfg(func=HeadPoseBiasNoYaw, weight=0.0,
                                     params={"command_name": "head_pose",
                                             "tau_s": float(term.params.get("tau_s", 1.0))})
        elif key == "win":
            out[key] = RewardTermCfg(func=ended_by, weight=W_WIN_V2, params={"terms": ("sumo_win",)})
        elif key == "loss":
            out[key] = RewardTermCfg(func=ended_by, weight=W_LOSS_V2, params={"terms": ("sumo_loss",)})
        elif key == "draw":
            out[key] = RewardTermCfg(func=draw_reward, weight=experiment.draw_weight())   # W_DRAW_V2 by default
        elif key == "push":
            out[key] = RewardTermCfg(func=PushPotentialV2, weight=W_PUSH,
                                     params={"scale": PUSH_SCALE_M, "gamma": V2_GAMMA})
        else:
            out[key] = term   # upright, dof_pos_limits, self_collisions: unchanged (plan 5.2)
    out["fallen_tax"] = RewardTermCfg(func=FallenTax, weight=W_FALLEN_TAX)
    out["in_view"] = RewardTermCfg(func=opponent_in_view, weight=W_IN_VIEW)
    out["head_yaw_limit"] = RewardTermCfg(func=head_yaw_soft_limit, weight=W_HEAD_YAW_LIMIT)
    px = experiment.push_explore()   # round-3 arm B: no such term unless SUMO_V2_X_PUSH_EXPLORE is set
    if px is not None:
        out["push_explore"] = RewardTermCfg(func=PushExplore, weight=px[0], params={"fade_its": px[1]})
    return out


def _curricula(cfg) -> dict:
    out = dict(cfg.curriculum)
    for key, stages in (("action_rate_weight", ACTION_RATE_WEIGHT_STAGES),
                        ("head_pose_bias_weight", HEAD_BIAS_WEIGHT_STAGES)):
        term = out[key]
        out[key] = replace(term, params={**term.params, "weight_stages": deepcopy(stages)})
    return out


def _start_params(environ: Optional[Mapping[str, str]] = None) -> dict:
    """StartScenarioEvent's params: {"probs": SCENARIO_PROBS} exactly (the plan's) unless a SUMO_V2_X_OEDGE_* switch
    is set; then the shares with opp_edge (experiment.scenario_probs: 8 when its share > 0) and the opp_edge
    schedule (experiment.oedge_schedule) as "oedge" (stalling-fix tests)."""
    if not experiment.oedge_overridden(environ):
        return {"probs": tuple(SCENARIO_PROBS)}
    return {"probs": experiment.scenario_probs(environ), "oedge": experiment.oedge_schedule(environ)}


def _events(cfg, opts, environ: Optional[Mapping[str, str]] = None) -> dict:
    out = {}
    for key, term in cfg.events.items():
        if key == "reset_base":
            out[key] = EventTermCfg(func=StartScenarioEvent, mode="reset", params=_start_params(environ))
        elif key not in EVENTS_DROPPED:
            out[key] = term
    friction = cfg.events["foot_friction"]
    out["foot_friction_opp"] = replace(friction, params={
        **deepcopy(friction.params), "asset_cfg": SceneEntityCfg("opponent", geom_names=OPP_FOOT_GEOMS)})
    mass = cfg.events["randomize_mass_inertia"]
    out["randomize_mass_inertia_opp"] = replace(mass, params={
        **deepcopy(mass.params), "asset_cfg": SceneEntityCfg("opponent", body_names=OPP_MASS_BODIES)})
    if opts["prone_prob"] > 0.0:
        # LAST, after reset_robot_joints (reset_joints_by_offset, mjlab events.py:294-313 would overwrite the random
        # joints) and after StartScenarioEvent, whose learner pose it replaces (first free joint, mdp.py:4309-4310).
        out[PRONE_EVENT] = EventTermCfg(func=microduck_mdp.maybe_set_random_prone_orientation, mode="reset", params={
            "prone_prob": float(opts["prone_prob"]), "face_down_prob": PRONE_FACE_DOWN_PROB,
            "side_prob": PRONE_SIDE_PROB, "joint_random_prob": PRONE_JOINT_RANDOM_PROB,
            "prone_z_min": PRONE_Z_M[0], "prone_z_max": PRONE_Z_M[1]})
    if opts["push_mps"] > 0.0:
        v = float(opts["push_mps"])
        out[PUSH_EVENT] = EventTermCfg(func=push_by_setting_velocity, mode="interval", interval_range_s=PUSH_INTERVAL_S,
                                       params={"velocity_range": {"x": (-v, v), "y": (-v, v)},
                                               "asset_cfg": SceneEntityCfg("robot")})
    return out


def _observations(cfg) -> None:
    """Actor: + percept_v2 last (71 inputs, no extra noise or delay: perception models them). Critic: opp_slot
    removed, percept_v2 and v2_bout appended. One term cfg object per group."""
    actor = cfg.observations["actor"].terms
    actor[PERCEPT_TERM] = ObservationTermCfg(func=PerceptV2Obs, params={"viewer": "robot"})
    critic = cfg.observations["critic"].terms
    critic.pop("opp_slot", None)
    critic[PERCEPT_TERM] = ObservationTermCfg(func=PerceptV2Obs, params={"viewer": "robot"})
    critic[BOUT_TERM] = ObservationTermCfg(func=v2_bout_obs)


def make_sumo_v2_env_cfg(play: bool = False, environ: Optional[Mapping[str, str]] = None) -> ManagerBasedRlEnvCfg:
    """Duck Sumo v2's env cfg (module docstring). `environ` (default os.environ) supplies the cfg-build switches."""
    opts = env_options(environ)
    cfg = deepcopy(make_sumo_env_cfg(play))

    # === SCENE AND SIM ===
    apply_collision_solver(cfg, str(opts["collision"]), tuple(opts["solver"]))

    # === EPISODE ===
    cfg.episode_length_s = float(V2_EPISODE_S)
    cfg.scene.num_envs = V2_PLAY_NUM_ENVS if play else V2_NUM_ENVS

    # === ACTIONS === (joint_pos keeps its key and its first position: the exporter, plan 5.4)
    cfg.actions = {
        "joint_pos": HeldJointPositionActionCfg.from_cfg(cfg.actions["joint_pos"]),
        "opponent": SumoOpponentActionV2Cfg(),
    }

    # === COMMANDS, TERMINATIONS, REWARDS, CURRICULA, EVENTS, OBSERVATIONS ===
    cfg.commands = _commands(cfg, opts)
    cfg.terminations = _terminations(cfg, play)
    cfg.rewards = _rewards(cfg)
    cfg.curriculum = _curricula(cfg)
    cfg.events = _events(cfg, opts, environ)
    _observations(cfg)

    # === RECORDERS === (plan 5.13; the manager is built only when this is non-empty, mjlab
    # manager_based_rl_env.py:338-341)
    cfg.recorders = ({RECORDER_KEY: RecorderTermCfg(func=SumoReplayRecorder,
                                                    params={"env_ids": tuple(REPLAY_ENV_IDS)})}
                     if opts["recorder"] else {})
    return cfg


def _algorithm_cfg() -> PpoWithGetupBcCfg:
    """RL_CFG.algorithm's fields, then gamma and getup_cfg, each passed once (plan 5.15, critique C1-4)."""
    kw = {f.name: deepcopy(getattr(RL_CFG.algorithm, f.name)) for f in fields(RL_CFG.algorithm)
          if f.init and f.name != "class_name"}
    if "entropy_coef" in kw:
        kw["entropy_coef"] = experiment.entropy_coef(kw["entropy_coef"])   # v1's unless SUMO_V2_X_ENTROPY is set
    kw.update(gamma=V2_GAMMA, getup_cfg=dict(
        coef=BC_COEF, trust_coef=BC_TRUST_COEF, lr=BC_LR, epochs=BC_EPOCHS, mini_batches=BC_MINI_BATCHES,
        min_fallen=BC_MIN_FALLEN, min_minibatch=BC_MIN_MINIBATCH, upright_sample=BC_UPRIGHT_SAMPLE,
        tilt_deg=BC_TILT_DEG, anchor_tilt_deg=BC_ANCHOR_TILT_DEG, twist_slice=tuple(BC_TWIST_SLICE), force=False))
    return PpoWithGetupBcCfg(**kw)


V2_ACTOR_CLASS = "duck_sumo.v2.actor:SumoV2Actor"

# v1's RL_CFG (deep-copied: v2 shares no nested cfg with it) with the v2 actor, algorithm and run shape.
_RL = deepcopy(RL_CFG)
V2_RL_CFG = replace(
    _RL,
    actor=replace(_RL.actor, class_name=V2_ACTOR_CLASS, distribution_cfg=dict(_RL.actor.distribution_cfg)),
    algorithm=_algorithm_cfg(),
    experiment_name=V2_EXPERIMENT_NAME,   # $SUMO_ROOT/logs/rsl_rl/sumo_v2/<date>_<run>/
    run_name=V2_RUN_NAME,
    save_interval=V2_SAVE_INTERVAL,
    max_iterations=V2_MAX_ITERATIONS,
)
del _RL
