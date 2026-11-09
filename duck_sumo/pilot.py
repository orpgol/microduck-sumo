"""The referee pilot: one steering law for both ducks, and SumoPilotCommand, the twist that plays it.

CONTRACT DEVIATION: `_update_metrics` is overridden (INTERFACES.md section 2 keeps the inherited one). The
inherited body divides each step's tracking error by the resampling period in steps (PILOT_RESAMPLE_S = 60 s
-> 3000), which is chosen only to be longer than any bout, so a full 20.5 s bout would log about a third of its
true mean error. The override is the same code divided by the bout length (`env.max_episode_length`), so
`Metrics/twist/error_vel_*` and `Metrics/twist_opp/error_vel_*` (same names) read as a per-step mean.

Additions that change nothing for a caller who follows the contract:
- `SumoPilotCommandCfg` also carries `max_yaw_rate`, `min_cos`, `settle_steps` (defaults from constants), and
  gives the base cfg's required fields the pilot's values (`resampling_time_range = PILOT_RESAMPLE_S`,
  `ranges` = lin_vel_x PILOT_SPEED_RANGE, y and wz (0, 0); `rel_heading_envs = 0`), so a cfg built with only
  `entity_name` and `target_name` is already the contract's. Values env.py passes explicitly win.
- `_update_command` replaces a non-finite twist with zeros. A NaN pose resets its env (nan_state /
  opponent_nan_state) before the command runs, so this only guards the learner's obs normalizer.

The law (fast design section 3), the same for the learner ("twist": robot -> opponent) and the opponent
("twist_opp": opponent -> robot):
    beta = wrap(atan2(dy, dx) - yaw_self)       bearing of the other trunk, from our own heading
    wz   = clamp(k * beta, +-max_yaw_rate)      the Arena's steering (gain 2.0, max yaw rate 1.0)
    vx   = v * clamp(cos(beta), min_cos, 1)     full push when facing it, a slow creep while turning round
    twist = [vx, 0, wz]
v and k are drawn once per bout. The twist is zero through the settle, and for the opponent wherever the
opponent term drew `stand` for the bout.

The pure functions take tensors only (no mjlab), so tests/test_pilot.py checks the law on its own.
"""
import math
from dataclasses import dataclass, field

import torch
from mjlab_microduck.tasks import mdp as microduck_mdp

from duck_sumo.constants import (
    PILOT_GAIN_RANGE,
    PILOT_MAX_YAW_RATE,
    PILOT_MIN_COS,
    PILOT_RESAMPLE_S,
    PILOT_SPEED_RANGE,
    SETTLE_STEPS,
)
from duck_sumo.state import sumo_state

Tensor = torch.Tensor


# --- The law, pure torch -------------------------------------------------------------------------


def wrap_to_pi(a: Tensor) -> Tensor:
    """Angles into [-pi, pi), with the Arena's arithmetic (sock_heist_6m.lights.hold_yaw_rate)."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def yaw_of(quat_wxyz: Tensor) -> Tensor:
    """(n,): the yaw of a trunk's wxyz quaternion (n, 4), tilted or not, as arena.runner._steered reads it.
    Same formula as microduck_challenges.sock_heist_6m.lights.yaw_of, copied to keep this module light."""
    w, qx, qy, qz = quat_wxyz.unbind(-1)
    return torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def bearing(p_self_xy: Tensor, yaw_self: Tensor, p_target_xy: Tensor) -> Tensor:
    """(n,): where the target's trunk lies, seen from our trunk's heading, in [-pi, pi).
    0 = dead ahead, + = to the left (counter-clockwise, the sign of a positive yaw rate)."""
    d = p_target_xy - p_self_xy
    return wrap_to_pi(torch.atan2(d[..., 1], d[..., 0]) - yaw_self)


def pilot_twist(
    p_self_xy: Tensor,
    yaw_self: Tensor,
    p_target_xy: Tensor,
    speed: Tensor,
    gain: Tensor,
    max_yaw_rate: float = PILOT_MAX_YAW_RATE,
    min_cos: float = PILOT_MIN_COS,
) -> Tensor:
    """(n, 3): the body-frame twist [vx, 0, wz] that walks a duck at `p_self_xy` (n, 2), heading `yaw_self`
    (n,), into the trunk at `p_target_xy` (n, 2). `speed` and `gain` are per env (n,), or scalars."""
    beta = bearing(p_self_xy, yaw_self, p_target_xy)
    wz = torch.clamp(gain * beta, -max_yaw_rate, max_yaw_rate)
    vx = speed * torch.clamp(torch.cos(beta), min_cos, 1.0)
    return torch.stack([vx, torch.zeros_like(vx), wz], dim=-1)


# --- The command term ----------------------------------------------------------------------------


def _pilot_ranges() -> microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges:
    """The base cfg's ranges for a pilot. Only the viewer reads them: follow_play builds no joystick sliders
    when a range maximum is under 0.1 (y and wz here), so the viewer cannot override the pilot."""
    return microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges(
        lin_vel_x=PILOT_SPEED_RANGE, lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
    )


@dataclass(kw_only=True)
class SumoPilotCommandCfg(microduck_mdp.VelocityCommandCommandOnlyCfg):
    """The referee pilot for the duck `entity_name`, steering it into the trunk of `target_name`."""

    target_name: str
    """The duck to steer into: `opponent` for the learner's "twist", `robot` for the opponent's "twist_opp"."""
    stand_gated: bool = False
    """True only for "twist_opp": a zero twist wherever env._sumo.stand (the opponent stands this bout)."""
    speed_range: tuple[float, float] = PILOT_SPEED_RANGE
    """v, m/s commanded, drawn per bout (the walker reaches about 0.45 of it)."""
    gain_range: tuple[float, float] = PILOT_GAIN_RANGE
    """k, yaw rate per rad of bearing, drawn per bout."""
    max_yaw_rate: float = PILOT_MAX_YAW_RATE
    min_cos: float = PILOT_MIN_COS
    settle_steps: int = SETTLE_STEPS
    """Zero twist while env._sumo.bout_step < this (the referee counts the same steps as not live)."""

    # The base cfg's fields, set to the pilot's values (see the module docstring).
    resampling_time_range: tuple[float, float] = PILOT_RESAMPLE_S
    ranges: microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges = field(default_factory=_pilot_ranges)
    heading_command: bool = False
    rel_heading_envs: float = 0.0
    debug_vis: bool = True  # command arrows for both ducks in the viewer; never drawn in training

    def __post_init__(self):
        super().__post_init__()
        for name in ("speed_range", "gain_range"):
            lo, hi = getattr(self, name)
            if not 0.0 <= lo <= hi:
                raise ValueError(f"SumoPilotCommandCfg.{name} must be 0 <= lo <= hi, got {(lo, hi)}")
        if self.resampling_time_range[0] <= 0.0:
            raise ValueError("SumoPilotCommandCfg.resampling_time_range must be positive (one draw per bout)")

    def build(self, env) -> "SumoPilotCommand":
        return SumoPilotCommand(self, env)


class SumoPilotCommand(microduck_mdp.VelocityCommandCommandOnly):
    """The twist the referee's pilot gives one duck, recomputed every step from both trunks.

    Hooks, following sock_heist_6m.lights.LightsCommand, with neither parent hook called (the base draws
    random twists, can write root state, and zeroes "standing" envs):
    - `_resample_command` runs inside the env's reset, before the physics forward pass, so it reads no pose:
      it draws this bout's speed v and gain k and clears the twist. The resampling period is longer than
      any bout, so it runs once per bout, at the reset.
    - `_update_command` runs after the forward pass on every step and in `env.reset()`, after the step's
      terminations, rewards and resets: `env._sumo.bout_step` is the step just simulated (0 right after a
      reset) and the twist is for the step about to run. `bout_step < settle_steps` zeroes steps
      1..SETTLE_STEPS of each bout, exactly the steps the referee does not count as live
      (`bout_step > settle_steps`). It uses the referee's bout_step, never `episode_length_buf`, which
      mjlab's train randomizes for every env's first bout.

    The learner reads "twist" through the base `command` observation (actor slots 48:51); the opponent term
    reads "twist_opp" at the start of the next step. `stand` is drawn by the opponent's action reset, which
    runs before this term's reset and update, so it is always this bout's.
    """

    cfg: SumoPilotCommandCfg

    def __init__(self, cfg: SumoPilotCommandCfg, env):
        super().__init__(cfg, env)  # self.robot = env.scene[cfg.entity_name], vel_command_b, metrics
        self.target = env.scene[cfg.target_name]
        self.speed = torch.zeros(self.num_envs, device=self.device)
        self.gain = torch.zeros(self.num_envs, device=self.device)
        # The shared referee state (bout_step, stand). Kept as the object, read field by field every step.
        self._sumo = sumo_state(env)

    def _resample_command(self, env_ids: Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.speed[env_ids] = r.uniform_(*self.cfg.speed_range)
        self.gain[env_ids] = r.uniform_(*self.cfg.gain_range)
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_w[env_ids] = 0.0
        self.is_standing_env[env_ids] = False

    def _update_command(self) -> None:
        me, other = self.robot.data, self.target.data
        twist = pilot_twist(
            me.root_link_pos_w[:, 0:2],
            yaw_of(me.root_link_quat_w),
            other.root_link_pos_w[:, 0:2],
            self.speed,
            self.gain,
            self.cfg.max_yaw_rate,
            self.cfg.min_cos,
        )
        hold = self._sumo.bout_step < self.cfg.settle_steps
        if self.cfg.stand_gated:
            hold = hold | self._sumo.stand
        twist = torch.nan_to_num(twist, nan=0.0, posinf=0.0, neginf=0.0)
        self.vel_command_b[:] = torch.where(hold[:, None], 0.0, twist)

    def _update_metrics(self) -> None:
        # UniformVelocityCommand._update_metrics, divided by the bout length instead of the resampling
        # period (CONTRACT DEVIATION at the top of this file).
        bout_steps = float(self._env.max_episode_length)
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1)
            / bout_steps
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]) / bout_steps
        )
