"""The v2 command terms (plan 5.6, 5.7): the learner's camera-pilot twist, its head-yaw servo, and the opponent's
style-pilot twist.

  twist      CameraPilotCommand: the learner's twist from its PERCEIVED opponent (camera_pilot.learner_pilot_twist)
             in this bout's pilot mode (charger / circler / sidestepper / retreater, PILOT_PROBS; bench envs: the
             charger at mid speed and gain, pin_bench_learner), searching without a track, zero while the learner
             is held (st.bout_step < st.release_self) or paused while down (st.cmd_paused_self, below). The actor
             reads it through the base `command` term (slots 48:51), as in v1 (duck_sumo/env.py:252-257).
  head_pose  HeadServoPoseCommand: the tug's head-pose command (neck_pitch, head_pitch, head_yaw, head_roll deltas
             from HOME, tug env.py:1019-1031) with the head_yaw column overwritten by the perceived bearing,
             clamped to +-1.2 rad and rate limited to 3 rad/s (camera_pilot.head_servo); 0 with servo=False
             (SUMO_V2_HEAD_SERVO=off), and 0 for the learner's view while its command is paused. No reward pays for
             following it (plan 5.2).
  twist_opp  OpponentPilotCommand: this bout's style law (styles.style_twist) on the opponent's own percept view,
             the learned style's pursuit (or, with SUMO_V2_LEARNED_OPP_PILOT=truth, the v1 referee pilot on true
             poses, pilot.py:69-83), the true-radius edge guard (styles.edge_guard), and zero while held, still,
             stander or statue. It also keeps `head_yaw_cmd` (n,), the same servo law on the opponent's view, which
             the opponent action term writes into its head_yaw command for servo slots (plan 5.9 step 1).

Hooks (the v1 pilot's, pilot.py:137-152; mjlab command_manager.py:99-123): `_resample_command` runs in the env's
reset (manager_based_rl_env.py:572), after the opponent action reset (:560) has drawn this bout's style, aggr and
group, and before the forward; it reads no pose and no percept, and draws this bout's parameters. The resampling
period outlasts any bout (PILOT_RESAMPLE_S), so it runs once per bout. `_update_command` runs after the forward on
every step (:447-449) and in env.reset() (:365-366): the learner's twist reads the percept first, so it is the
reader that steps the percept views for the new step key and applies the pending resets (perception.py).
Every term calls sumo_state_v2(env) and percept_v2(env) first in its __init__, before super().__init__, so neither
the v1 pilot's sumo_state (pilot.py:162) nor any later term creates a v1 state (plan section 3).

The learner's command pause while down (G1 calibration, plans/sumo_v2_g1_calibration.md; camera_pilot.
update_cmd_pause): VelStand gets up only at a zero walk command, so from a frame with the TRUE tilt > 35 deg
(CMD_PAUSE_GRAVITY_Z, VelStand's expert gate) until 5 consecutive raw-up steps (CMD_RESUME_UP_STEPS, the opponent
takeover's hysteresis) the learner's twist is zero, its dodge is cancelled, and its head-yaw command is 0 (the
servo re-acquires at its rate after). CameraPilotCommand._update_command is the only writer of st.cmd_paused_self;
its _resample_command clears it (once per bout: PILOT_RESAMPLE_S = 60 s > V2_EPISODE_S = 20.5 s, train and play).
Where the inputs come from, verified on the server's mjlab 1.3.0 (envs/manager_based_rl_env.py, md5 acbc771b...;
managers/command_manager.py, md5 779c21fb...): step() runs process_action :412, the physics, the counters
:423-424, termination_manager.compute :429 (the referee writes up_held_self from that step's kinematics, which are
one physics substep stale, :427-428), reward_manager.compute :433, the reset of done envs :440 (inside _reset_idx
:543: command reset :572, i.e. _resample_command clears cmd_paused_self, then termination reset :578, the referee
zeroes up_held_self), sim.forward :447, then command_manager.compute :449, which calls each term's compute in
cfg.commands order (command_manager.py:249-251; CommandTerm.compute :109-115 resamples expired envs, then
_update_command). So `up_held_self` is THIS step's referee count (fresh, not one step stale) and projected
gravity is read after the forward (fresh); an env reset this step sees its new bout's up_held_self = 0 and its
spawn pose. env.reset() does the same (:362-366). The pause then gates the command the next step's action is
computed from (the observation at :457). HeadServoPoseCommand reads the flag in the same compute call after
CameraPilotCommand wrote it: "twist" precedes "head_pose" in cfg.commands (env.py _commands; smoke s0 checks it).

The pure helpers (per-bout draws, the hold mask) sit above the marker and run on the laptop's Python 3.9 + torch 2.5
(ground rule 6). No host syncs and no Python branches on tensor values in `_update_command` (ground rule 5); every
buffer is allocated in __init__ and written in place (ground rule 4). Categorical draws use an inverse CDF on a
tensor built once in __init__ (the SlotPool.sample pattern, duck_sumo/opponent.py:297-311), clamped into range
(ground rule 10).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch

from duck_sumo.v2.constants import (
    AGGR_GAIN,
    AGGR_SPEED,
    BENCH_GAIN,
    BENCH_SPEED,
    BETA_GO_DEG,
    BETA_HOLD_DEG,
    FEINT_GO_S,
    FEINT_STOP_S,
    PILOT_CHARGER,
    PILOT_PROBS,
    STYLE_STANDER,
    STYLE_STATUE,
    WANDER_PERIOD_S,
)

Tensor = torch.Tensor


def make_cdf(probs: Sequence[float], device) -> Tensor:
    """(m,) float32 cumulative probabilities, built once (in a term's __init__, never on the step path)."""
    return torch.tensor(list(probs), dtype=torch.float32, device=device).cumsum(0)


def sample_codes(cdf: Tensor, k: int, generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) long codes 0..m-1 drawn from the categorical whose CDF is `cdf` (inverse CDF, scaled by the total so
    unnormalised weights work), clamped to m-1 (ground rule 10). No host sync."""
    u = torch.rand(k, device=cdf.device, generator=generator) * cdf[-1]
    return torch.searchsorted(cdf, u, right=True).clamp_(max=cdf.numel() - 1)


def random_signs(k: int, device, generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) float32 of +-1, each with probability 1/2."""
    return 1.0 - 2.0 * (torch.rand(k, device=device, generator=generator) < 0.5).float()


def uniform(k: int, lo: float, hi: float, device, generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) float32 uniform in [lo, hi]."""
    return torch.empty(k, device=device).uniform_(float(lo), float(hi), generator=generator)


def learner_bout_draw(mode_cdf: Tensor, k: int, speed_range: Tuple[float, float], gain_range: Tuple[float, float],
                      generator: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
    """One bout's learner camera-pilot draw for k envs (plan 5.6): pilot_mode ~ PILOT_PROBS (long, 0..3), speed and
    gain uniform in their ranges, the circler's side_sign and the first search_sign random +-1."""
    dev = mode_cdf.device
    return {
        "pilot_mode": sample_codes(mode_cdf, k, generator),
        "speed": uniform(k, *speed_range, dev, generator),
        "gain": uniform(k, *gain_range, dev, generator),
        "side_sign": random_signs(k, dev, generator),
        "search_sign": random_signs(k, dev, generator),
    }


def pin_bench_learner(draw: Dict[str, Tensor], bench: Tensor, speed_range: Tuple[float, float],
                      gain_range: Tuple[float, float]) -> Dict[str, Tensor]:
    """The benchmark's fixed learner pilot (WP9 decision on WP3's open issue): bench envs (`bench`, (k,) bool,
    bench_entry >= 0) get PILOT_CHARGER with the middle of the speed and gain ranges, so the in-run bench trend and
    eval_v2 (every env a bench env) measure one fixed command law per entry, like the opponents' fixed BENCH_SPEED /
    BENCH_GAIN. The signs stay random (a charger never sidesteps; the search sign is the first turn before a
    sighting). Masks only (torch.where), no host sync; returns a new dict."""
    out = dict(draw)
    mode = draw["pilot_mode"]
    out["pilot_mode"] = torch.where(bench, torch.full_like(mode, PILOT_CHARGER), mode)
    for key, (lo, hi) in (("speed", speed_range), ("gain", gain_range)):
        value = draw[key]
        out[key] = torch.where(bench, torch.full_like(value, 0.5 * (float(lo) + float(hi))), value)
    return out


def draw_style_params(aggr: Tensor, bench: Tensor, generator: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
    """One bout's style parameters for k envs (plan 5.7), keyed by the StyleParams field names, each (k,) float32.

    speed v = 0.25 + 0.15 a (<= 0.40) and gain k = 1 + 2 a from the
    aggression a = `aggr` (k,) (AGGR_SPEED, AGGR_GAIN; plans/sumo_designs.md:95); bench envs (`bench` (k,) bool)
    get BENCH_SPEED (0.35) / BENCH_GAIN and the middle of the
    beta_go / beta_hold ranges (35 / 20 deg, the designs' fixed eval pilot, sumo_designs.md:93), so their charger
    is the same in every bout. beta_go ~ U(25, 45) deg and beta_hold ~ U(15, 25) deg (radians here), random
    flank and circle signs, feinter go U(1, 3) s and stop U(0.5, 1.5) s, wander period U(2, 4) s."""
    k, dev = aggr.shape[0], aggr.device
    aggr = aggr.float()
    rad = math.pi / 180.0
    go_mid = 0.5 * (BETA_GO_DEG[0] + BETA_GO_DEG[1]) * rad
    hold_mid = 0.5 * (BETA_HOLD_DEG[0] + BETA_HOLD_DEG[1]) * rad
    return {
        "speed": torch.where(bench, torch.full_like(aggr, BENCH_SPEED), AGGR_SPEED[0] + AGGR_SPEED[1] * aggr),
        "gain": torch.where(bench, torch.full_like(aggr, BENCH_GAIN), AGGR_GAIN[0] + AGGR_GAIN[1] * aggr),
        "beta_go": torch.where(bench, torch.full_like(aggr, go_mid),
                               uniform(k, BETA_GO_DEG[0] * rad, BETA_GO_DEG[1] * rad, dev, generator)),
        "beta_hold": torch.where(bench, torch.full_like(aggr, hold_mid),
                                 uniform(k, BETA_HOLD_DEG[0] * rad, BETA_HOLD_DEG[1] * rad, dev, generator)),
        "flank_sign": random_signs(k, dev, generator),
        "circle_sign": random_signs(k, dev, generator),
        "feint_go": uniform(k, *FEINT_GO_S, dev, generator),
        "feint_stop": uniform(k, *FEINT_STOP_S, dev, generator),
        "wander_period": uniform(k, *WANDER_PERIOD_S, dev, generator),
    }


def opponent_hold(bout_step: Tensor, release_opp: Tensor, still: Tensor, style: Tensor) -> Tensor:
    """(n,) bool: the opponent's twist is zero: held at the start pose (bout_step < release_opp), a still bout, or
    a stander / statue style (plan 5.7)."""
    return (bout_step < release_opp) | still | (style == STYLE_STANDER) | (style == STYLE_STATUE)


def learner_hold(bout_step: Tensor, release_self: Tensor) -> Tensor:
    """(n,) bool: the learner's twist is zero while it is held at the start pose (the hold action's rule, plan
    5.4: `bout_step < release` freezes exactly the steps the v1 pilot zeroed, pilot.py:183-187)."""
    return bout_step < release_self


# >>> mjlab part <<<
# Everything below needs mjlab, mjlab_microduck and Python >= 3.10 (kw_only dataclasses). tests/v2/test_pilots.py
# executes only the part above the marker on the laptop and imports the whole module on the server.

import os  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  first: mjlab's task plugins before mjlab_microduck / challenges / v1 (WP0)
from mjlab_microduck.tasks import mdp as microduck_mdp  # noqa: E402

from duck_sumo.pilot import SumoPilotCommand, SumoPilotCommandCfg, pilot_twist  # noqa: E402
from duck_sumo.v2.camera_pilot import (  # noqa: E402
    clamp_twist,
    head_servo,
    learner_pilot_twist,
    track_yaw_since,
    update_cmd_pause,
    update_search_sign,
)
from duck_sumo.v2.constants import (  # noqa: E402
    CAM_GAIN_RANGE,
    CAM_MIN_COS,
    CAM_SPEED_RANGE,
    CTRL_DT,
    EDGE_AVOID_M,
    ENV_LEARNED_PILOT,
    HEAD_SERVO_LIMIT_RAD,
    HEAD_SERVO_RATE_RPS,
    SEARCH_YAW_RATE,
    STYLE_LEARNED,
    TWIST_LIMITS,
)
from duck_sumo.v2.geom import yaw_of  # noqa: E402
from duck_sumo.v2.perception import percept_v2  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402
from duck_sumo.v2.styles import (  # noqa: E402
    StyleMemory,
    StyleParams,
    edge_exempt,
    edge_frame,
    edge_guard,
    perceived_from_percept,
    style_twist,
)

HEAD_YAW_COLUMN = 2          # head_pose = (neck_pitch, head_pitch, head_yaw, head_roll), tug env.py:1019-1031
LEARNER_ENTITY = "robot"     # the learner: the referee's *_self fields (up_held_self, cmd_paused_self) are its
LEARNED_PILOT_MODES = ("camera", "truth")


def _ranges(lin_vel_x: Tuple[float, float]) -> microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges:
    """The base cfg's ranges for a v2 pilot. Only the viewer reads them; y and wz stay (0, 0) so follow_play builds
    no joystick sliders that could override the pilot (pilot.py:89-94)."""
    return microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges(
        lin_vel_x=lin_vel_x, lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0))


def _camera_ranges() -> microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges:
    return _ranges(CAM_SPEED_RANGE)


def _style_ranges() -> microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges:
    return _ranges((AGGR_SPEED[0], AGGR_SPEED[0] + AGGR_SPEED[1]))


def _limits(cfg) -> Tuple[float, float, float]:
    """TWIST_LIMITS with the yaw axis capped at the cfg's max_yaw_rate."""
    lx, ly, lz = cfg.twist_limits
    return float(lx), float(ly), float(min(lz, cfg.max_yaw_rate))


# --- The learner ----------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class CameraPilotCommandCfg(SumoPilotCommandCfg):
    """The learner's camera pilot ("twist"). pilot.py:97-131's fields, with v2 defaults: a cfg built with no
    arguments is the learner's (entity robot, target opponent). Values env.py passes explicitly win."""

    entity_name: str = "robot"
    target_name: str = "opponent"
    speed_range: tuple[float, float] = CAM_SPEED_RANGE
    gain_range: tuple[float, float] = CAM_GAIN_RANGE
    max_yaw_rate: float = TWIST_LIMITS[2]
    min_cos: float = CAM_MIN_COS
    search_yaw_rate: float = SEARCH_YAW_RATE
    """rad/s of the search turn without a track (signed per env: toward the side last seen)."""
    twist_limits: tuple[float, float, float] = TWIST_LIMITS
    pilot_probs: tuple[float, ...] = PILOT_PROBS
    """Shares of the pilot modes PILOT_CHARGER, PILOT_CIRCLER, PILOT_SIDESTEP, PILOT_RETREAT per bout."""
    ranges: microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges = field(default_factory=_camera_ranges)

    def __post_init__(self):
        super().__post_init__()
        if len(self.pilot_probs) != len(PILOT_PROBS) or min(self.pilot_probs) < 0 or sum(self.pilot_probs) <= 0:
            raise ValueError(f"pilot_probs must be {len(PILOT_PROBS)} non-negative shares, got {self.pilot_probs}")

    def build(self, env) -> "CameraPilotCommand":
        return CameraPilotCommand(self, env)


class CameraPilotCommand(SumoPilotCommand):
    """The learner's twist from its camera (module docstring; plan 5.6).

    Per-env buffers (allocated here, written in place): `yaw_since` (rad turned since the held detection landed),
    `search_sign`, `side_sign` (+-1), `dodge_timer` (int32 steps left), `dodge_kind` (int8 DODGE_* code),
    `track_was_valid` (bool, the track at the previous update: its timeout edge sets the search sign from the view's
    dead-reckoned `est_odom`, camera_pilot.update_search_sign); the v1 pilot's `speed` and `gain`. It writes
    `st.pilot_mode` at each bout's resample and `st.cmd_paused_self` every step (the only writer of both; the
    resample clears the pause). Built for the learner only (entity "robot"): the pause reads the referee's
    up_held_self."""

    cfg: CameraPilotCommandCfg

    def __init__(self, cfg: CameraPilotCommandCfg, env):
        self._st = sumo_state_v2(env)
        self._percept = percept_v2(env)  # created eagerly here, outside inference mode (perception.py)
        if cfg.entity_name != LEARNER_ENTITY:
            raise ValueError(f"CameraPilotCommand is the learner's ({LEARNER_ENTITY!r}): its command pause reads "
                             f"up_held_self and writes cmd_paused_self; got entity {cfg.entity_name!r}")
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.yaw_since = torch.zeros(n, device=dev)
        self.search_sign = torch.ones(n, device=dev)
        self.side_sign = torch.ones(n, device=dev)
        self.dodge_timer = torch.zeros(n, dtype=torch.int32, device=dev)
        self.dodge_kind = torch.zeros(n, dtype=torch.int8, device=dev)
        self.track_was_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._view = self._percept.views[cfg.entity_name]   # fixed for the env's life (PerceptV2.views)
        self._mode_cdf = make_cdf(cfg.pilot_probs, dev)
        self._limit3 = _limits(cfg)

    def _resample_command(self, env_ids: Tensor) -> None:
        draw = learner_bout_draw(self._mode_cdf, len(env_ids), self.cfg.speed_range, self.cfg.gain_range)
        draw = pin_bench_learner(draw, self._st.bench_entry[env_ids] >= 0, self.cfg.speed_range, self.cfg.gain_range)
        self._st.pilot_mode[env_ids] = draw["pilot_mode"].to(self._st.pilot_mode.dtype)
        self.speed[env_ids] = draw["speed"]
        self.gain[env_ids] = draw["gain"]
        self.side_sign[env_ids] = draw["side_sign"]
        self.search_sign[env_ids] = draw["search_sign"]
        self.yaw_since[env_ids] = 0.0
        self.dodge_timer[env_ids] = 0
        self.dodge_kind[env_ids] = 0
        self.track_was_valid[env_ids] = False   # a new bout's first update sees no timeout edge
        self._st.cmd_paused_self[env_ids] = False
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_w[env_ids] = 0.0
        self.is_standing_env[env_ids] = False

    def _update_command(self) -> None:
        st = self._st
        p = self._percept.observe(self.cfg.entity_name)
        gyro_z = self.robot.data.root_link_ang_vel_b[:, 2]
        self.yaw_since.copy_(track_yaw_since(self.yaw_since, p, gyro_z, CTRL_DT))   # tracking runs while paused
        valid = p[:, 0] > 0.5
        pos_hat, yaw = self._view.odom_pose()   # the robot's own pose estimate (odometry + IMU), as columns 5-7
        self.search_sign.copy_(update_search_sign(self.search_sign, self.track_was_valid, valid, self._view.est_odom,
                                                  pos_hat, yaw))
        self.track_was_valid.copy_(valid)
        held = learner_hold(st.bout_step, st.release_self)
        # the pause while down (module docstring): TRUE gravity, this step's referee up count
        paused = update_cmd_pause(st.cmd_paused_self, self.robot.data.projected_gravity_b[:, 2], st.up_held_self)
        twist = learner_pilot_twist(
            st.pilot_mode, p, self.yaw_since, self.speed, self.gain, self.search_sign * self.cfg.search_yaw_rate,
            self.side_sign, self.dodge_timer, self.dodge_kind, limits=self._limit3, min_cos=self.cfg.min_cos,
            held=held,      # the dodge machine waits for the release (no dodge used up while the command is 0)
            paused=paused)  # no dodge while down, and a running one is cancelled
        twist = torch.nan_to_num(twist, nan=0.0, posinf=0.0, neginf=0.0)
        self.vel_command_b[:] = torch.where((held | paused)[:, None], 0.0, twist)


# --- The head-yaw servo ---------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class HeadServoPoseCommandCfg(microduck_mdp.UniformPoseCommandCfg):
    """The tug's head-pose command (microduck mdp.py:5306-5315) whose head_yaw column follows the perceived bearing.
    WP9 builds it from the tug head_pose cfg's fields with the head_yaw range set to (0, 0) (plan 5.15)."""

    servo: bool = True
    """False (SUMO_V2_HEAD_SERVO=off): the head_yaw column is pinned at 0."""
    viewer: str = "robot"
    """The duck whose percept view and gyro drive the servo (its head)."""
    yaw_column: int = HEAD_YAW_COLUMN
    limit: float = HEAD_SERVO_LIMIT_RAD
    rate: float = HEAD_SERVO_RATE_RPS

    def build(self, env) -> "HeadServoPoseCommand":
        return HeadServoPoseCommand(self, env)


class HeadServoPoseCommand(microduck_mdp.UniformPoseCommand):
    """UniformPoseCommand (microduck mdp.py:5264-5303) plus the head-yaw servo (camera_pilot.head_servo).

    The other columns keep the tug's sampler, which resamples on its own clock (not per bout), so the servo's state
    (`head_cmd`, `yaw_since`) is cleared in `reset` (once per bout: CommandManager.reset calls
    term.reset(env_ids=...), command_manager.py:241-247, then CommandTerm.reset resamples, :99-107), not in
    `_resample_command`. `_update_command` runs right after any resample in the same compute call
    (command_manager.py:109-115), so a sampled head_yaw value never reaches an observation.

    For the learner's view (cfg.viewer == "robot") the head-yaw column is 0 and `head_cmd` is reset to 0 while
    st.cmd_paused_self (the learner's command pause, module docstring); it re-acquires at the servo rate after. The
    other columns stay as the tug's sampler gives them (G1 validated VelStand's get-up with exactly that). A term
    built for another viewer never reads the learner's pause (a build-time choice, `_paused` is None)."""

    cfg: HeadServoPoseCommandCfg

    def __init__(self, cfg: HeadServoPoseCommandCfg, env):
        st = sumo_state_v2(env)
        self._percept = percept_v2(env)
        # the learner's pause flag (a reference: state fields are never rebound, state.py), only for its own view
        self._paused = st.cmd_paused_self if cfg.viewer == LEARNER_ENTITY else None
        super().__init__(cfg, env)
        if not 0 <= cfg.yaw_column < self.dim:
            raise ValueError(f"HeadServoPoseCommandCfg.yaw_column {cfg.yaw_column} is outside the {self.dim}-dim "
                             "pose command")
        self._me = env.scene[cfg.viewer]
        self.head_cmd = torch.zeros(self.num_envs, device=self.device)
        self.yaw_since = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids):
        self.head_cmd[env_ids] = 0.0
        self.yaw_since[env_ids] = 0.0
        return super().reset(env_ids)

    def _update_command(self) -> None:
        super()._update_command()
        col = self.cfg.yaw_column
        if not self.cfg.servo:
            self._command[:, col] = 0.0
            return
        p = self._percept.observe(self.cfg.viewer)
        gyro_z = self._me.data.root_link_ang_vel_b[:, 2]
        self.yaw_since.copy_(track_yaw_since(self.yaw_since, p, gyro_z, CTRL_DT))
        self.head_cmd.copy_(head_servo(self.head_cmd, p, self.yaw_since, self.cfg.limit, self.cfg.rate, CTRL_DT))
        if self._paused is not None:   # build-time choice (the learner's view), not a tensor branch
            self.head_cmd.masked_fill_(self._paused, 0.0)
        self._command[:, col] = self.head_cmd


# --- The opponent ---------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class OpponentPilotCommandCfg(SumoPilotCommandCfg):
    """The opponent's style pilot ("twist_opp"). A cfg built with no arguments is the opponent's (entity opponent,
    target robot). speed_range / gain_range only document the aggression span: the per-bout draw is
    draw_style_params (aggression or bench values)."""

    entity_name: str = "opponent"
    target_name: str = "robot"
    speed_range: tuple[float, float] = (AGGR_SPEED[0], AGGR_SPEED[0] + AGGR_SPEED[1])
    gain_range: tuple[float, float] = (AGGR_GAIN[0], AGGR_GAIN[0] + AGGR_GAIN[1])
    max_yaw_rate: float = TWIST_LIMITS[2]
    min_cos: float = CAM_MIN_COS
    search_yaw_rate: float = SEARCH_YAW_RATE
    twist_limits: tuple[float, float, float] = TWIST_LIMITS
    learned_pilot: str = ""
    """"camera" (spec) | "truth" (risk 10 fallback: the v1 referee pilot on true poses for the learned style);
    "" reads SUMO_V2_LEARNED_OPP_PILOT once in __init__ (default "camera")."""
    head_servo: bool = True
    """Compute `head_yaw_cmd` with the servo law (the action term applies it to servo slots only); False: 0."""
    edge_avoid_m: float = EDGE_AVOID_M
    ranges: microduck_mdp.VelocityCommandCommandOnlyCfg.Ranges = field(default_factory=_style_ranges)

    def __post_init__(self):
        super().__post_init__()
        if self.learned_pilot not in ("",) + LEARNED_PILOT_MODES:
            raise ValueError(f"learned_pilot must be one of {LEARNED_PILOT_MODES} or '', got {self.learned_pilot!r}")

    def build(self, env) -> "OpponentPilotCommand":
        return OpponentPilotCommand(self, env)


class OpponentPilotCommand(SumoPilotCommand):
    """The opponent's twist from its style law (module docstring; plan 5.7).

    Buffers: `prm` (StyleParams; speed and gain alias the v1 pilot's self.speed / self.gain), `mem` (StyleMemory),
    `head_yaw_cmd` (n,) for the action term. The takeover (VelStand driving a fallen opponent) zeroes the command
    inside the action term (plan 5.9); this term does not know about it."""

    cfg: OpponentPilotCommandCfg

    def __init__(self, cfg: OpponentPilotCommandCfg, env):
        self._st = sumo_state_v2(env)
        self._percept = percept_v2(env)
        super().__init__(cfg, env)
        mode = cfg.learned_pilot or os.environ.get(ENV_LEARNED_PILOT, "").strip().lower() or "camera"
        if mode not in LEARNED_PILOT_MODES:
            raise ValueError(f"{ENV_LEARNED_PILOT} must be one of {LEARNED_PILOT_MODES}, got {mode!r}")
        self.learned_pilot = mode
        n, dev = self.num_envs, self.device
        self.prm = StyleParams.zeros(n, dev, speed=self.speed, gain=self.gain)
        self.mem = StyleMemory.zeros(n, dev)
        self.head_yaw_cmd = torch.zeros(n, device=dev)
        self._limit3 = _limits(cfg)

    def _resample_command(self, env_ids: Tensor) -> None:
        st = self._st
        k = len(env_ids)
        draw = draw_style_params(st.aggr[env_ids], st.bench_entry[env_ids] >= 0)
        for name, value in draw.items():
            getattr(self.prm, name)[env_ids] = value
        self.mem.reset(env_ids, feint_go=draw["feint_go"], search_sign=random_signs(k, self.device))
        self.head_yaw_cmd[env_ids] = 0.0
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_w[env_ids] = 0.0
        self.is_standing_env[env_ids] = False

    def _update_command(self) -> None:
        st, mem, cfg = self._st, self.mem, self.cfg
        me = self.robot.data  # the opponent (cfg.entity_name)
        p = self._percept.observe(cfg.entity_name)
        mem.yaw_since.copy_(track_yaw_since(mem.yaw_since, p, me.root_link_ang_vel_b[:, 2], CTRL_DT))
        obs = perceived_from_percept(p, mem.yaw_since)
        twist = style_twist(st.style, obs, self.prm, mem, CTRL_DT, limits=self._limit3,
                            search_rate=cfg.search_yaw_rate, min_cos=cfg.min_cos)
        yaw = yaw_of(me.root_link_quat_w)
        if self.learned_pilot == "truth":  # a build-time choice, not a tensor branch
            truth = pilot_twist(me.root_link_pos_w[:, :2], yaw, self.target.data.root_link_pos_w[:, :2],
                                self.speed, self.gain, self._limit3[2], cfg.min_cos)
            twist = torch.where((st.style == STYLE_LEARNED)[:, None], truth, twist)
        r_true, outward_b, centre_beta = edge_frame(me.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2],
                                                    yaw)
        twist = edge_guard(twist, r_true, outward_b, centre_beta, edge_exempt(st.style), r_edge=cfg.edge_avoid_m,
                           limits=self._limit3)
        # last word: VelStand's trained ranges (plan 5.7; the guard and the truth pilot already keep to them)
        twist = clamp_twist(torch.nan_to_num(twist, nan=0.0, posinf=0.0, neginf=0.0), self._limit3)
        hold = opponent_hold(st.bout_step, st.release_opp, st.still, st.style)
        self.vel_command_b[:] = torch.where(hold[:, None], 0.0, twist)
        if cfg.head_servo:
            self.head_yaw_cmd.copy_(head_servo(self.head_yaw_cmd, p, mem.yaw_since))
        else:
            self.head_yaw_cmd.zero_()
