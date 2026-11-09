"""The sumo brain ("way 1" of opponent awareness): a small learned policy that reads what the real duck
could sense of its opponent and writes the walk command, over a FROZEN 61-input policy that walks it.

Why a hierarchy: the robot's runtime (robotd) runs exactly one 61-number policy and takes a twist
from clients (`robot.move`). A brain that only outputs a twist needs no change on the robot: it runs
as a client process, robotd keeps its walk slot. So the brain is trained in sim against the same
plumbing the robot has:

  every 50 Hz control step (CTRL_DT), in the action term below:
    1. on this env's decision ticks (every BRAIN_PERIOD_STEPS = 5 steps: 10 Hz, each env on its own
       random phase, as an asynchronous client would be) the brain's action is squashed into the
       twist limits and HELD; on the other 4 steps the action is ignored (see "PPO" below)
    2. robotd's smoothing: twist += CMD_ALPHA * (held - twist), every tick, unclamped
    3. the smoothed twist goes into the low level's command slots 48:51 (head and body slots 51:61
       stay 0, the nominal encoding), the low level reads the learner's 61 numbers, its 14 joint
       targets go to the servos exactly as the sumo opponent term sets its own
  through the settle (bout_step < SETTLE_STEPS) the held twist is forced to zero, as the pilots' are

The low level is a command-following walker (walk-4096-v1, the user's own; walker.onnx if that file is
refused): the R3/R4 fighters ignore the speed part of their command, so they cannot be steered yet.
`BrainTwistActionCfg.low_level_onnx` is where a command-obeying fighter goes in stage 2.

Actor observation, 20 numbers (ACTOR_LAYOUT), all things the robot has:
   0-7  perception.opponent_percept("robot"): the 2 Hz duck detector and dead-reckoned ring position
   8-10 projected gravity       (the sumo actor's term: IMU misalignment, noise, delay)
  11-13 gyro                    (the same)
  14-16 the smoothed twist      (the client knows what it sent and robotd's EMA is deterministic)
  17-19 odometry velocity       (body vx, vy, yaw rate with a per-bout gain error and white noise)
The critic keeps every privileged sumo critic term and adds the percept, the odometry reading and the
brain's hold state (held target, ticks to the next decision). The learner's pilot command `twist` is
replaced by a mirror of the smoothed twist (BrainTwistCommand): every term that names "twist" (the
critic's `command`, the viewer's arrow, Metrics/twist/error_vel_*) now reads what the brain commands.

Rewards: the sumo outcomes (win, loss, draw, push) and a small cost on changes of the held twist. The
gait terms are dropped: the low level is frozen, nothing the brain does can improve its gait.

PPO: the env still steps at 50 Hz, so 4 of every 5 actions PPO samples change nothing. That keeps the
policy gradient unbiased (an ignored action is independent of its advantage) but adds variance; the
critic sees the decision phase so its values stay sharp. The alternative, an env stepping at 10 Hz,
would put every 50 Hz count in the referee, the perception and the pool in the wrong units.

Not modelled: the low level reads clean gyro and gravity (encoder bias is in; noise and IMU
misalignment are not, as the sumo opponent's observation); robotd's 500 ms deadman never fires (the
brain always speaks at 10 Hz); the camera's head yaw is whatever the low level holds on a zero head
command.

Layout of this file: the constants and the pure-torch command law come first (tests/test_brain.py
executes only that part, with plain torch on Python 3.9); the mjlab part follows its marker line.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

from duck_sumo.constants import (
    PERCEPT_DIM,
    PILOT_GAIN_RANGE,
    PILOT_MAX_YAW_RATE,
    PILOT_MIN_COS,
    TRACK_TIMEOUT_STEPS,
)

# === Constants (module-local: kept out of constants.py so two authors never edit one file) ============

# --- Tasks, runs, logs ---
BRAIN_TASK_ID = "Mjlab-Sumo-Brain-MicroDuck"
BRAIN_PLAY_TASK_ID = BRAIN_TASK_ID + "-Play"      # the play cfg under both names, as tasks.py does
BRAIN_EXPERIMENT_NAME = "sumo_brain"              # logs/rsl_rl/sumo_brain/<date>_<run>/
BRAIN_RUN_NAME = "brain"
BRAIN_ACTION = "brain"                            # the action term's key. Not "joint_pos": mjlab's
                                                  # learner exporter reads a 14-joint term under that name

# --- The command path (what robotd does with a client's twist) ---
BRAIN_ACTION_DIM = 3                              # vx, vy, wz
BRAIN_PERIOD_STEPS = 5                            # one decision per 5 control steps = 10 Hz
TWIST_LIMITS = (0.4, 0.3, 1.0)                    # m/s, m/s, rad/s: walk-4096-v1's trained command ranges
                                                  # (mjlab_microduck microduck_velocity_env_cfg: lin x +-0.4,
                                                  # lin y +-0.3, ang z +-1.0), which are also the pad's
CMD_ALPHA = 0.2                                   # robotd: twist += alpha * (command - twist) per 50 Hz tick
SQUASH = "tanh"                                   # action -> twist: limits * tanh(a) ("clip": limits * clip(a, -1, 1))
SQUASH_MODES = ("tanh", "clip")
UNSQUASH_EPS = 1e-3                               # twist_to_action keeps |twist / limit| <= 1 - this (atanh finite)

# --- The frozen low level and the opponents ---
LOW_LEVEL_ONNX = Path(os.environ.get(
    "SUMO_BRAIN_LOW_LEVEL", "~/Developer/microduck_policies/walk-4096-v1/policy.onnx")).expanduser()
# walker.onnx (microduck_challenges.sock_heist_6m.walker.WALKER) is the fallback, resolved in the mjlab part.
BRAIN_POOL_DIR = os.environ.get(
    "SUMO_BRAIN_POOL", "~/Developer/microduck_sumo/logs/rsl_rl/sumo/2026-10-31_20-41-38_r4_fixes")
# Stage 1's opponents: that run's pool of 61-input fighters (its newest pool_it*.pt), loaded at build time
# and never pushed to (the brain is a different network). Read when this module is imported.

# --- Odometry (robot.state's body velocity, as the brain would read it) ---
ODOM_SCALE_ERR = 0.15                             # per-bout gain error, uniform +-15 % (leg-kinematics odometry)
ODOM_LIN_NOISE_MPS = 0.05                         # white noise per step, vx and vy
ODOM_YAW_NOISE_RPS = 0.10                         # white noise per step, yaw rate

# --- Actor observation layout (names = the actor group's term keys, in order) ---
ACTOR_LAYOUT = (
    ("percept", PERCEPT_DIM),                     # 8
    ("projected_gravity", 3),
    ("base_ang_vel", 3),
    ("twist", 3),
    ("odom_vel", 3),
)
BRAIN_OBS_DIM = sum(dim for _, dim in ACTOR_LAYOUT)   # 20

# --- Rewards (engine pays w * raw * CTRL_DT per step) ---
W_TWIST_CHANGE = -0.5                             # raw = sum((d held / limit)^2) on a decision. A full reversal of all
                                                  # three axes (raw 12) costs 0.12; jitter at the initial std costs
                                                  # ~2 per 20 s bout, a tenth of one win (+20)

# --- PPO (a fresh network: nothing to warm-start from) ---
BRAIN_ACTOR_HIDDEN = (128, 128)
BRAIN_CRITIC_HIDDEN = (256, 256)
BRAIN_INIT_STD = 0.5                              # in pre-squash units: tanh(0.5) = 0.46 of each limit at 1 sigma
BRAIN_MAX_STD = 1.0                               # cap after every update. With the squash in the env a larger std
BRAIN_MIN_STD = 0.05                              # costs nothing but saturation, so the entropy bonus could inflate it
                                                  # without bound (bang-bang commands); the floor keeps the scalar
                                                  # std a valid Normal scale
BRAIN_LEARNING_RATE = 1.0e-3                      # rsl_rl's default for a fresh net, then the adaptive schedule
BRAIN_ENTROPY_COEF = 0.01
BRAIN_GAMMA = 0.995                               # per 50 Hz step: a 4 s horizon, for engagements that take seconds
                                                  # (0.99 sees 2 s)
BRAIN_SAVE_INTERVAL = 50
BRAIN_MAX_ITERATIONS = 1000

# --- The scripted brain (smoke s1, and a baseline to beat): the pilot law on the PERCEIVED bearing ---
SCRIPT_SPEED = TWIST_LIMITS[0]                    # full forward command (the walker reaches ~0.45-0.5 of it)
SCRIPT_GAIN = PILOT_GAIN_RANGE[0]                 # the pilot's lowest gain: the bearing it steers on is up to 0.5 s old
SCRIPT_SEARCH_YAW_RATE = 0.6                      # rad/s, turning on the spot while no track is held


# === Pure torch: the brain's command law (no mjlab; tests/test_brain.py runs this part alone) =========

Tensor = torch.Tensor


def wrap_to_pi(a: Tensor) -> Tensor:
    """Angles into [-pi, pi) (pilot.wrap_to_pi's arithmetic; copied so this part needs no mjlab)."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def actor_slices() -> dict:
    """{term name: slice} of the actor observation, from ACTOR_LAYOUT."""
    out, start = {}, 0
    for name, dim in ACTOR_LAYOUT:
        out[name] = slice(start, start + dim)
        start += dim
    return out


def squash_action(action: Tensor, limits: Tensor, mode: str = SQUASH) -> Tensor:
    """(n, 3) policy action -> (n, 3) twist within +-limits. A NaN action is a zero twist (never NaN
    joint targets); +-inf saturates."""
    a = torch.nan_to_num(action, nan=0.0)
    if mode == "tanh":
        unit = torch.tanh(a)
    elif mode == "clip":
        unit = a.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"squash mode {mode!r}, expected one of {SQUASH_MODES}")
    return unit * limits


def twist_to_action(twist: Tensor, limits: Tensor, mode: str = SQUASH, eps: float = UNSQUASH_EPS) -> Tensor:
    """The inverse of `squash_action` (a scripted brain's way in): the action whose squash is `twist`,
    with |twist / limit| first held to 1 - eps so tanh's inverse stays finite."""
    unit = (twist / limits).clamp(-1.0 + eps, 1.0 - eps)
    if mode == "tanh":
        return torch.atanh(unit)
    if mode == "clip":
        return unit
    raise ValueError(f"squash mode {mode!r}, expected one of {SQUASH_MODES}")


def decision_mask(tick: Tensor, phase: Tensor, period: int) -> Tensor:
    """(n,) bool: the envs whose brain decides this tick (tick + phase a multiple of period)."""
    return torch.remainder(tick + phase, period) == 0


def ema_step(smoothed: Tensor, target: Tensor, alpha: float) -> Tensor:
    """robotd's twist smoothing, one 50 Hz tick: smoothed + alpha * (target - smoothed)."""
    return smoothed + alpha * (target - smoothed)


def twist_change_cost(delta: Tensor, limits: Tensor) -> Tensor:
    """(n,): sum over the axes of (change of the held twist / limit)^2."""
    return ((delta / limits) ** 2).sum(dim=-1)


class BrainCommandState:
    """Per env, what robotd holds for one duck's brain: the held twist target (what the brain last sent),
    the smoothed twist (what the low level reads) and the decision clock. Pure torch; the action term
    owns one. Every buffer is allocated once and only written in place (training steps the env under
    inference mode, a viewer may not: a rebound buffer would become an inference tensor).

      tick     long (n,)   control steps since the env's reset
      phase    long (n,)   decision phase drawn at reset: decide when (tick + phase) % period == 0
      target   (n, 3)      held twist, zero through the settle
      twist    (n, 3)      robotd's smoothed twist
      delta    (n, 3)      change of the held twist this tick (the twist_change reward reads it)
      decided  bool (n,)   this tick was a live decision
    """

    def __init__(
        self,
        num_envs: int,
        device="cpu",
        period: int = BRAIN_PERIOD_STEPS,
        limits=TWIST_LIMITS,
        alpha: float = CMD_ALPHA,
        squash: str = SQUASH,
    ):
        if period < 1:
            raise ValueError(f"decision period {period} steps, must be >= 1")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"cmd_alpha {alpha}, must be in (0, 1]")
        if squash not in SQUASH_MODES:
            raise ValueError(f"squash mode {squash!r}, expected one of {SQUASH_MODES}")
        self.period, self.alpha, self.squash = int(period), float(alpha), squash
        self.limits = torch.as_tensor(limits, dtype=torch.float32, device=device)
        if self.limits.shape != (BRAIN_ACTION_DIM,) or not bool((self.limits > 0).all()):
            raise ValueError(f"twist limits {tuple(limits)}: three positive numbers (vx, vy, wz)")
        self.tick = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.target = torch.zeros(num_envs, BRAIN_ACTION_DIM, device=device)
        self.twist = torch.zeros(num_envs, BRAIN_ACTION_DIM, device=device)
        self.delta = torch.zeros(num_envs, BRAIN_ACTION_DIM, device=device)
        self.decided = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def step(self, action: Tensor, live: Tensor | None = None) -> Tensor:
        """One control tick: on decision ticks hold the squashed `action` (n, 3), zero where not `live`
        (n,) bool, smooth, advance the clock. Returns the smoothed twist (the `twist` buffer itself)."""
        decide = decision_mask(self.tick, self.phase, self.period)
        held = torch.where(decide.unsqueeze(-1), squash_action(action, self.limits, self.squash), self.target)
        if live is not None:
            held = torch.where(live.unsqueeze(-1), held, torch.zeros_like(held))
            decide = decide & live
        self.delta.copy_(held - self.target)
        self.target.copy_(held)
        self.twist.copy_(ema_step(self.twist, held, self.alpha))
        self.decided.copy_(decide)
        self.tick.add_(1)
        return self.twist

    def reset(self, env_ids=None, phase=None) -> None:
        """A new bout for `env_ids` (None = all, a slice, or an index tensor): clock, hold and smoothing
        start from zero; the phase is `phase` when given, else drawn uniformly in [0, period)."""
        rows = slice(None) if env_ids is None else env_ids
        self.tick[rows] = 0
        self.target[rows] = 0.0
        self.twist[rows] = 0.0
        self.delta[rows] = 0.0
        self.decided[rows] = False
        if phase is None:
            self.phase[rows] = torch.randint_like(self.phase[rows], self.period)
        else:
            self.phase[rows] = torch.as_tensor(phase, dtype=self.phase.dtype, device=self.phase.device)

    def ticks_to_decision(self) -> Tensor:
        """(n,) long: control ticks until this env's next decision (0 = the next tick decides)."""
        return torch.remainder(-(self.tick + self.phase), self.period)


def track_yaw_since(yaw_since: Tensor, percept: Tensor, yaw_rate: Tensor, dt: float) -> Tensor:
    """(n,): how far the duck has turned since its held detection landed: 0 on the tick a detection
    lands (percept valid with age 0), else the previous value plus yaw_rate * dt. A scripted brain
    subtracts it from the held bearing, which is in the trunk frame of the detection."""
    landed = (percept[:, 0] > 0.5) & (percept[:, 4] <= 0.5 / TRACK_TIMEOUT_STEPS)
    return torch.where(landed, torch.zeros_like(yaw_since), yaw_since + yaw_rate * dt)


def percept_pilot_twist(
    percept: Tensor,
    yaw_since: Tensor,
    speed: float = SCRIPT_SPEED,
    gain: float = SCRIPT_GAIN,
    max_yaw_rate: float = PILOT_MAX_YAW_RATE,
    min_cos: float = PILOT_MIN_COS,
    search_yaw_rate: float = SCRIPT_SEARCH_YAW_RATE,
) -> Tensor:
    """(n, 3): the referee pilot's law (pilot.pilot_twist) steered by the PERCEIVED opponent, the
    scripted brain. With a track: beta = held bearing - yaw turned since it landed, wz = clamp(gain *
    beta), vx = speed * clamp(cos beta, min_cos, 1). Without one: turn on the spot at search_yaw_rate."""
    valid = percept[:, 0] > 0.5
    beta = wrap_to_pi(torch.atan2(percept[:, 1], percept[:, 2]) - yaw_since)
    wz = torch.clamp(gain * beta, -max_yaw_rate, max_yaw_rate)
    vx = speed * torch.clamp(torch.cos(beta), min_cos, 1.0)
    chase = torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)
    search = torch.zeros_like(chase)
    search[:, 2] = search_yaw_rate
    return torch.where(valid.unsqueeze(-1), chase, search)


# >>> mjlab part <<<
# Everything below needs mjlab, mjlab_microduck, microduck_challenges and Python >= 3.10 (kw_only
# dataclasses). tests/test_brain.py executes only the part above the marker line.

from copy import deepcopy  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402

from microduck_challenges.sock_heist_6m.walker import WALKER  # noqa: E402
from microduck_challenges.tug_of_war.opponent import load_actor  # noqa: E402
from mjlab.envs import ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg  # noqa: E402
from mjlab.managers import ObservationTermCfg, RewardTermCfg  # noqa: E402
from mjlab.rl import RslRlModelCfg  # noqa: E402
from mjlab.rl.exporter_utils import attach_metadata_to_onnx  # noqa: E402
from mjlab.rl.runner import MjlabOnPolicyRunner  # noqa: E402
from mjlab_microduck.tasks import mdp as microduck_mdp  # noqa: E402

from duck_sumo.constants import (  # noqa: E402
    ACT_DIM,
    COMMAND_DIM,
    CTRL_DT,
    OBS_DIM,
    PILOT_RESAMPLE_S,
    POOL_DIRNAME,
    POOL_FILE_FMT,
    SELFPLAY_TABLE,
    SETTLE_STEPS,
)
from duck_sumo.env import RL_CFG as SUMO_RL_CFG  # noqa: E402
from duck_sumo.env import make_sumo_env_cfg  # noqa: E402
from duck_sumo.perception import opponent_percept  # noqa: E402
from duck_sumo.runner import SumoRunner  # noqa: E402
from duck_sumo.state import sumo_state  # noqa: E402


# --- The frozen low level ---------------------------------------------------------------------------


def load_low_level(path, device="cpu") -> tuple[torch.nn.Sequential, str]:
    """The low level at `path` as torch (load_actor: Normalize, then Linear/ELU), on `device`, in eval
    mode, and its name (the ONNX's directory: "walk-4096-v1"). Any refusal (missing or corrupt file, a
    graph load_actor does not read, not 61 -> 14) falls back to walker.onnx, logged with the reason."""
    path = Path(path).expanduser() if path else None
    try:
        if path is None:
            raise FileNotFoundError("no low-level path given")
        seq = load_actor(path)
        linears = [m for m in seq if isinstance(m, torch.nn.Linear)]
        if linears[0].in_features != OBS_DIM or linears[-1].out_features != ACT_DIM:
            raise ValueError(f"{linears[0].in_features} -> {linears[-1].out_features}, the low level must be "
                             f"{OBS_DIM} -> {ACT_DIM}")
        name = path.parent.name or path.stem
    except Exception as e:  # noqa: BLE001 - the fallback keeps a run going; the reason is printed
        print(f"[brain] low level {path} not usable ({type(e).__name__}: {e}); using {WALKER}", flush=True)
        seq, name = load_actor(WALKER), "walker"
    return seq.to(device).eval(), name


# --- The action term --------------------------------------------------------------------------------


@dataclass(kw_only=True)
class BrainTwistActionCfg(JointPositionActionCfg):
    """The learner's servos, driven by the frozen low level on the brain's held, smoothed twist.

    The joint-position fields are the learner's own `joint_pos` term's (make_brain_env_cfg copies
    them): targets = default pose + scale * the low level's action, scale 1 as the Arena's. `scale` must
    be a number and `clip` unset: the parent would size a dict scale or a clip by this term's
    action_dim (3), not by the 14 joints."""

    entity_name: str = "robot"
    actuator_names: tuple[str, ...] = (".*",)
    scale: float = 1.0
    use_default_offset: bool = True
    low_level_onnx: str = str(LOW_LEVEL_ONNX)
    """The frozen 61 -> 14 policy (load_actor format; walker.onnx if refused). Stage 2: a fighter that obeys."""
    period_steps: int = BRAIN_PERIOD_STEPS
    twist_limits: tuple[float, float, float] = TWIST_LIMITS
    cmd_alpha: float = CMD_ALPHA
    squash: str = SQUASH
    settle_steps: int = SETTLE_STEPS
    """The held twist is zero while env._sumo.bout_step < this (the pilots' settle)."""

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.scale, (int, float)):
            raise ValueError("BrainTwistActionCfg.scale must be a number (a dict would be sized by action_dim 3)")
        if self.clip is not None:
            raise ValueError("BrainTwistActionCfg.clip must be None (it would be sized by action_dim 3)")
        if self.squash not in SQUASH_MODES:
            raise ValueError(f"BrainTwistActionCfg.squash {self.squash!r}, expected one of {SQUASH_MODES}")

    def build(self, env) -> "BrainTwistAction":
        return BrainTwistAction(self, env)


class BrainTwistAction(JointPositionAction):
    """The brain's action (3 numbers) in, the learner's 14 joint targets out.

    Each step (`process_actions`, at the start of the step, on the state the learner's last observation
    saw, as the opponent term acts): the hold/EMA state advances (BrainCommandState), the smoothed
    twist fills the low level's command, the low level observes the 61 numbers the robot would give it
    and acts, this step's joint velocity is kept for its next observation, and JointPositionAction sets
    the targets. Bookkeeping as the tug's OpponentAction: `prev_joint_vel` and the low level's last
    action (`_raw_actions`, (n, 14)) are this term's own and are zeroed per env at reset.

    `raw_action` is the brain's (n, 3) action as the agent sent it; `twist`, `target`, `delta` are the
    command state's buffers (smoothed twist, held twist, its change this step)."""

    cfg: BrainTwistActionCfg

    def __init__(self, cfg: BrainTwistActionCfg, env):
        super().__init__(cfg=cfg, env=env)
        n = self.num_envs
        # The parent sized its raw and processed actions by action_dim (3); the low level's are 14 wide.
        self._raw_actions = torch.zeros(n, self._num_targets, device=self.device)
        self._processed_actions = (self._raw_actions * self._scale + self._offset).clone()
        self.prev_joint_vel = torch.zeros(n, self._num_targets, device=self.device)
        self._brain_raw = torch.zeros(n, BRAIN_ACTION_DIM, device=self.device)
        self._command = torch.zeros(n, COMMAND_DIM, device=self.device)  # twist (3) + head (4) + body (6) = 0
        self.state = BrainCommandState(n, self.device, cfg.period_steps, cfg.twist_limits, cfg.cmd_alpha, cfg.squash)
        self.state.reset()
        self.low_level, self.low_level_name = load_low_level(cfg.low_level_onnx, self.device)
        self._sumo = sumo_state(env)
        print(f"[brain] low level: {self.low_level_name}; twist limits {tuple(cfg.twist_limits)}, "
              f"decision every {cfg.period_steps} steps, cmd_alpha {cfg.cmd_alpha}", flush=True)

    @property
    def action_dim(self) -> int:
        return BRAIN_ACTION_DIM

    @property
    def raw_action(self) -> torch.Tensor:
        """(n, 3): the brain's action as the agent sent it this step (before the squash)."""
        return self._brain_raw

    @property
    def last_action(self) -> torch.Tensor:
        """(n, 14): the low level's action at its previous step (its observation slots 34:48)."""
        return self._raw_actions

    @property
    def twist(self) -> torch.Tensor:
        return self.state.twist

    @property
    def target(self) -> torch.Tensor:
        return self.state.target

    @property
    def delta(self) -> torch.Tensor:
        return self.state.delta

    @property
    def limits(self) -> torch.Tensor:
        return self.state.limits

    def observe(self) -> torch.Tensor:
        """(n, 61): the low level's observation, the tug OpponentAction's (`runner._observe`) with the
        joint positions as the learner's encoders report them (encoder bias in, as the learner's actor
        term reads them; the targets take it out again in JointPositionAction.apply_actions)."""
        data = self._entity.data
        ids = self.target_ids
        return torch.cat(
            [
                data.root_link_ang_vel_b,
                data.projected_gravity_b,
                data.joint_pos_biased[:, ids] - data.default_joint_pos[:, ids],
                self.prev_joint_vel,
                self.last_action,
                self._command,
            ],
            dim=-1,
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        self._brain_raw[:] = actions
        live = self._sumo.bout_step >= self.cfg.settle_steps
        self._command[:, :BRAIN_ACTION_DIM] = self.state.step(actions, live)
        obs = self.observe()
        with torch.no_grad():
            joint_action = self.low_level(obs)
        self.prev_joint_vel[:] = self._entity.data.joint_vel[:, self.target_ids]
        JointPositionAction.process_actions(self, joint_action)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """A new bout: the parent zeroes the low level's last action; joint velocity, the brain's action
        and the command state (hold, smoothing, clock; a fresh phase) start over."""
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self.prev_joint_vel[rows] = 0.0
        self._brain_raw[rows] = 0.0
        self.state.reset(rows)


def brain_term(env, action_name: str = BRAIN_ACTION) -> BrainTwistAction:
    """The brain's action term on `env` (an observation, reward or command reads it through this)."""
    return env.action_manager.get_term(action_name)


# --- The learner's `twist`: a mirror of the brain's smoothed twist -----------------------------------


def _mirror_ranges() -> microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges:
    """Read only by the viewer: y and wz maxima under 0.1 make follow_play skip the joystick sliders
    (they could not steer anything: the action term, not this command, drives the duck)."""
    return microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges(
        lin_vel_x=(-TWIST_LIMITS[0], TWIST_LIMITS[0]), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0))


@dataclass(kw_only=True)
class BrainTwistCommandCfg(microduck_mdp.VelocityCommandCommandOnlyCfg):
    """`commands["twist"]` in the brain env: the twist the low level is walking on, every step."""

    action_name: str = BRAIN_ACTION
    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = PILOT_RESAMPLE_S   # > any bout: the only resample is the reset's
    ranges: microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges = field(default_factory=_mirror_ranges)
    heading_command: bool = False
    rel_heading_envs: float = 0.0
    rel_standing_envs: float = 0.0
    debug_vis: bool = True   # the command arrow in the viewer is the brain's twist

    def build(self, env) -> "BrainTwistCommand":
        return BrainTwistCommand(self, env)


class BrainTwistCommand(microduck_mdp.VelocityCommandCommandOnly):
    """Copies the brain term's smoothed twist after every step (the command manager runs after the
    physics and the resets, before the observations), so the critic's `command` term, the viewer's
    arrow and Metrics/twist/error_vel_* (the low level's tracking error) all read what the brain
    commands. No parent hook runs: they would draw random twists."""

    cfg: BrainTwistCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_w[env_ids] = 0.0
        self.is_standing_env[env_ids] = False

    def _update_command(self) -> None:
        manager = getattr(self._env, "action_manager", None)  # built after the command manager
        if manager is None:
            return
        self.vel_command_b.copy_(manager.get_term(self.cfg.action_name).twist)

    def _update_metrics(self) -> None:
        # pilot.SumoPilotCommand's: per-step means over the bout, not over the 60 s resampling period.
        bout_steps = float(self._env.max_episode_length)
        data = self.robot.data
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - data.root_link_lin_vel_b[:, :2], dim=-1) / bout_steps)
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - data.root_link_ang_vel_b[:, 2]) / bout_steps)


# --- Observations and the reward ---------------------------------------------------------------------


def brain_twist(env, action_name: str = BRAIN_ACTION) -> torch.Tensor:
    """(n, 3): the smoothed twist robotd is applying (m/s, m/s, rad/s)."""
    return brain_term(env, action_name).twist


def brain_target(env, action_name: str = BRAIN_ACTION) -> torch.Tensor:
    """(n, 3), critic: the held twist over its limits (where the smoothed twist is heading)."""
    term = brain_term(env, action_name)
    return term.target / term.limits


def brain_phase(env, action_name: str = BRAIN_ACTION) -> torch.Tensor:
    """(n, 1), critic: ticks until the brain's next decision over the period (0 = the next step)."""
    state = brain_term(env, action_name).state
    return (state.ticks_to_decision().float() / state.period).unsqueeze(-1)


def brain_twist_change(env, action_name: str = BRAIN_ACTION) -> torch.Tensor:
    """(n,) reward raw: twist_change_cost of this step's change of the held twist (0 off decisions)."""
    term = brain_term(env, action_name)
    return twist_change_cost(term.delta, term.limits)


class _Odometry:
    """The learner's body velocity as robot.state's odometry would report it: (1 + g) * [vx, vy, wz] +
    white noise, g a gain error drawn per bout. Like perception.Percept it lives on the env
    (`env._brain_odom`), advances once per control step however many terms read it (the actor's and
    the critic's terms see one reading), and restarts an env whose episode_length_buf is 0."""

    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        n, dev = env.num_envs, env.device
        self.gain = torch.zeros(n, 1, device=dev)
        self.noise = torch.zeros(n, 3, device=dev)
        self.sigma = torch.tensor((ODOM_LIN_NOISE_MPS, ODOM_LIN_NOISE_MPS, ODOM_YAW_NOISE_RPS), device=dev)
        self._key = None

    def observe(self) -> torch.Tensor:
        # Buffers allocated normally and written only in place, as perception.Percept does (training
        # steps under inference mode, a viewer may not; an inference_mode() wrapper here made mjlab's
        # lazily built entity-data views inference tensors and broke the first reset). Draws happen
        # once per step key: the actor's term, the critic's term and a viewer's extra
        # get_observations() in one step must all see the same reading, the step right after a reset
        # (episode_length_buf still 0 for every one of those calls) included.
        env = self.env
        key = int(env.common_step_counter)
        if key != self._key:
            self.noise.copy_(torch.randn_like(self.noise) * self.sigma)
            fresh = (env.episode_length_buf == 0).nonzero().flatten()
            if len(fresh):
                self.gain[fresh] = (torch.rand(len(fresh), 1, device=env.device) * 2.0 - 1.0) * ODOM_SCALE_ERR
            self._key = key
        data = self.robot.data
        v = torch.cat((data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:3]), dim=-1)
        return (1.0 + self.gain) * v + self.noise


def odom_velocity(env) -> torch.Tensor:
    """Observation term: (n, 3) noisy odometry body velocity (vx, vy, yaw rate)."""
    odom = getattr(env, "_brain_odom", None)
    if odom is None:
        odom = _Odometry(env)
        env._brain_odom = odom
    return odom.observe()


# --- The env ---------------------------------------------------------------------------------------


def make_brain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The sumo bout (make_sumo_env_cfg(play)) with the learner steered by the brain. A deep copy is
    edited, so no shared object of the base task's cfg can change."""
    cfg = deepcopy(make_sumo_env_cfg(play=play))

    # === ACTIONS ===
    # The brain (3 numbers) replaces the learner's 14 joint targets; its servo fields are the learner's
    # joint_pos term's. The opponent stays the pool term, its pool the static one of 61-input fighters.
    learner = cfg.actions["joint_pos"]
    cfg.actions = {
        BRAIN_ACTION: BrainTwistActionCfg(
            entity_name=learner.entity_name,
            actuator_names=tuple(learner.actuator_names),
            scale=learner.scale,
            use_default_offset=learner.use_default_offset,
        ),
        "opponent": replace(cfg.actions["opponent"], pool_dir=BRAIN_POOL_DIR),
    }

    # === COMMANDS ===
    # The learner's pilot is gone; `twist` mirrors the brain's smoothed twist (BrainTwistCommand), so
    # the critic's `command` term and the viewer read it. twist_opp, head_pose, body_pose unchanged.
    cfg.commands["twist"] = BrainTwistCommandCfg()

    # === OBSERVATIONS ===
    # Actor: ACTOR_LAYOUT. Gravity and gyro are the sumo actor's terms (IMU misalignment, noise, delay),
    # copied before the 61-number group is dropped.
    sumo_actor = cfg.observations["actor"].terms
    actor_terms = {
        "percept": ObservationTermCfg(func=opponent_percept, params={"viewer": "robot"}),
        "projected_gravity": deepcopy(sumo_actor["projected_gravity"]),
        "base_ang_vel": deepcopy(sumo_actor["base_ang_vel"]),
        "twist": ObservationTermCfg(func=brain_twist, params={"action_name": BRAIN_ACTION}),
        "odom_vel": ObservationTermCfg(func=odom_velocity),
    }
    assert tuple(actor_terms) == tuple(name for name, _ in ACTOR_LAYOUT)
    cfg.observations["actor"].terms = actor_terms
    # Critic: every sumo critic term (clean gravity and gyro are among them; `command` is now the
    # smoothed twist), plus the actor's other readings and the brain's hold state.
    critic = cfg.observations["critic"].terms
    critic["percept"] = ObservationTermCfg(func=opponent_percept, params={"viewer": "robot"})
    critic["odom_vel"] = ObservationTermCfg(func=odom_velocity)
    critic["brain_target"] = ObservationTermCfg(func=brain_target, params={"action_name": BRAIN_ACTION})
    critic["brain_phase"] = ObservationTermCfg(func=brain_phase, params={"action_name": BRAIN_ACTION})

    # === REWARDS ===
    # The outcomes and the push potential, as the sumo pays them, and the twist-change cost. Every gait
    # term goes (track_*, upright, pose, air_time, foot_slip, body_ang_vel, angular_momentum,
    # dof_pos_limits, action_rate_l2, self_collisions, head_pose_*): the low level is frozen.
    sumo_rewards = cfg.rewards
    cfg.rewards = {name: sumo_rewards[name] for name in ("win", "loss", "draw", "push")}
    cfg.rewards["twist_change"] = RewardTermCfg(
        func=brain_twist_change, weight=W_TWIST_CHANGE, params={"action_name": BRAIN_ACTION})
    # Curricula that ramp a dropped reward's weight would look it up and fail (action_rate_weight,
    # head_pose_bias_weight); the DR ramps (com_range, head_com_range) stay.
    cfg.curriculum = {
        name: term for name, term in cfg.curriculum.items()
        if "reward_name" not in term.params or term.params["reward_name"] in cfg.rewards
    }

    # === EVENTS ===
    # reset_action_history indexes the 14-joint action history for action-rate caches nothing builds now.
    cfg.events.pop("reset_action_history", None)
    return cfg


# --- PPO and the runner ------------------------------------------------------------------------------

# The sumo's PPO shape (symmetry off, tensorboard, NUM_STEPS_PER_ENV), a fresh small actor and critic.
BRAIN_RL_CFG = replace(
    SUMO_RL_CFG,
    actor=RslRlModelCfg(
        hidden_dims=BRAIN_ACTOR_HIDDEN,
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": BRAIN_INIT_STD, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=BRAIN_CRITIC_HIDDEN, activation="elu", obs_normalization=True),
    algorithm=replace(
        SUMO_RL_CFG.algorithm,
        learning_rate=BRAIN_LEARNING_RATE,
        schedule="adaptive",
        entropy_coef=BRAIN_ENTROPY_COEF,
        gamma=BRAIN_GAMMA,
    ),
    experiment_name=BRAIN_EXPERIMENT_NAME,
    run_name=BRAIN_RUN_NAME,
    save_interval=BRAIN_SAVE_INTERVAL,
    max_iterations=BRAIN_MAX_ITERATIONS,
    logger="tensorboard",
)


def brain_onnx_metadata(env) -> dict:
    """What a robot-side client needs to run <run>.onnx: the observation layout, the action mapping and
    the command path it was trained behind."""
    term = brain_term(env)
    return {
        "run_path": "local",
        "policy_kind": "sumo_brain",
        "observation_names": list(env.observation_manager.active_terms["actor"]),
        "observation_dims": ",".join(str(dim) for _, dim in ACTOR_LAYOUT),
        "action": f"twist = twist_limits * {term.cfg.squash}(action), held {term.cfg.period_steps} control steps",
        "twist_limits": list(term.cfg.twist_limits),
        "control_dt": CTRL_DT,
        "cmd_alpha": term.cfg.cmd_alpha,
        "settle_steps": str(term.cfg.settle_steps),
        "low_level": term.low_level_name,
    }


class BrainRunner(SumoRunner):
    """SumoRunner for the brain. Unlike the fighter's:
    - no critic warm-up freeze: the brain starts from scratch, there is no walker to protect;
    - the action std is clamped to [BRAIN_MIN_STD, BRAIN_MAX_STD] after every update (constants block:
      with the squash in the env, std growth costs nothing but saturation);
    - save() pushes nothing into the opponent pool (the brain is a different network; stage 1 fights the
      static pool of 61-input fighters). The pool is written once per run directory, at the run's first
      save, so SumoRunner.load (resume, play, every follow_play reload) restores the exact opponents even
      if BRAIN_POOL_DIR's run trains on;
    - the checkpoint's ONNX is exported with the brain's metadata (brain_onnx_metadata) instead of the
      learner exporter's, which reads a `joint_pos` term."""

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        update = self.alg.update
        stds = [(name, p) for name, p in self.alg.actor.named_parameters() if name.endswith("std_param")]

        def capped_update():
            try:
                return update()
            finally:
                with torch.no_grad():
                    for name, p in stds:
                        if name.endswith("log_std_param"):
                            p.clamp_(math.log(BRAIN_MIN_STD), math.log(BRAIN_MAX_STD))
                        else:
                            p.clamp_(BRAIN_MIN_STD, BRAIN_MAX_STD)

        print(f"[brain] action std clamped to [{BRAIN_MIN_STD}, {BRAIN_MAX_STD}] after every update" if stds else
              "[WARN] no std parameter in the brain's actor: action std not clamped", flush=True)
        self.alg.update = capped_update
        try:
            # Past SumoRunner.learn (its critic warm-up) to rsl_rl's OnPolicyRunner.learn.
            super(SumoRunner, self).learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = update

    def save(self, path: str, infos=None) -> None:
        """Pool file (first save in this run dir only) and selfplay_table.json, then the checkpoint, then
        <run>.onnx: a viewer polling for model_N.pt never finds it before the pool it pairs with."""
        term = self._opponent()
        if term is not None:
            it = int(self.current_learning_iteration)
            run_dir = Path(path).parent
            pool_file = self._pool_file(term, run_dir, it)
            try:
                self._write_table(run_dir, term, it, -1, Path(path).name, pool_file)
            except Exception as e:  # noqa: BLE001 - the table is a report; training goes on
                print(f"[WARN] {SELFPLAY_TABLE} not written (training continues): {e!r}", flush=True)
        MjlabOnPolicyRunner.save(self, path, infos)
        policy_dir, filename, onnx_path = self._get_export_paths(path)
        try:
            self.export_policy_to_onnx(str(policy_dir), filename)
            attach_metadata_to_onnx(str(onnx_path), brain_onnx_metadata(self.env.unwrapped))
        except Exception as e:  # noqa: BLE001 - as VelocityOnPolicyRunner: the checkpoint is what matters
            print(f"[WARN] brain ONNX export failed (training continues): {e}", flush=True)

    def _pool_file(self, term, run_dir: Path, it: int) -> Path:
        """The pool file of this run dir, written at its first save (the pool never changes in a run)."""
        written = getattr(self, "_brain_pool_file", None)
        if written is not None and written.parent.parent == run_dir and written.is_file():
            return written
        path = run_dir / POOL_DIRNAME / POOL_FILE_FMT.format(it=it)
        term.save_pool(path)
        self._brain_pool_file = path
        print(f"[brain] it {it}: opponent pool (static) -> {path.name}: {term.pool.describe()}", flush=True)
        return path


# --- Registration ------------------------------------------------------------------------------------


def register() -> None:
    """Register Mjlab-Sumo-Brain-MicroDuck (train cfg + play cfg) and its -Play alias (the play cfg
    under both names) with BrainRunner. Idempotent: ids already registered are skipped (tasks.py's way)."""
    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    registered = set(list_tasks())
    if BRAIN_TASK_ID in registered and BRAIN_PLAY_TASK_ID in registered:
        return
    play_cfg = make_brain_env_cfg(play=True)  # load_env_cfg deep-copies: both ids may share it
    if BRAIN_TASK_ID not in registered:
        register_mjlab_task(task_id=BRAIN_TASK_ID, env_cfg=make_brain_env_cfg(), play_env_cfg=play_cfg,
                            rl_cfg=BRAIN_RL_CFG, runner_cls=BrainRunner)
    if BRAIN_PLAY_TASK_ID not in registered:
        register_mjlab_task(task_id=BRAIN_PLAY_TASK_ID, env_cfg=play_cfg, play_env_cfg=play_cfg,
                            rl_cfg=BRAIN_RL_CFG, runner_cls=BrainRunner)
