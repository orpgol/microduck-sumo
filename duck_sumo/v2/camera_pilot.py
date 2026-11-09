"""Camera pilot laws for Duck Sumo v2 (plan 5.6): the learner's twist and head-yaw command, steered by the
PERCEIVED opponent only (the 10 percept columns of duck_sumo/v2/perception.py), never the simulator's truth.

Pure throughout (no mjlab marker): stdlib, torch, duck_sumo.v2.constants and duck_sumo.v2.geom, Python 3.9 +
torch 2.5 safe (plan ground rule 6). duck_sumo.brain is never imported (ground rule 3: it reads SUMO_BRAIN_* at
import and pulls in env and runner, brain.py:89-93, 328-331); the two brain functions v2 needs are copied here.
pilots.py wraps these laws in the mjlab command terms; styles.py reuses `chase_twist` and `held_bearing`.

Percept columns read (duck_sumo/perception.py:17-24, plus v2's 8-9):
  0 valid   1-2 sin/cos held bearing (trunk frame at the detection's capture)   3 distance   4 age / 50
  5 own r/R (odometry)   6-7 sin/cos centre bearing (current trunk frame)   8 range rate   9 bearing rate
Columns 8-9 are 0 unless the track is valid and its last two detections were a pair (perception.py, `has_pair`).

The laws:
  track_yaw_since      copy of brain.py:270-275: how far the duck has turned since the held detection landed
  chase_twist          brain.py:286-293's chase on a given bearing: wz = clamp(k beta), vx = v clamp(cos beta,
                       min_cos, 1), vy = 0 (per-env v and k)
  pursuit_twist        the chase on the held bearing where the track is valid, zero where it is not (brain.py:
                       278-297 without the search, which every caller adds itself with its own signed rate)
  learner_pilot_twist  the four learner modes of plan 5.6 (charger, circler, sidestepper, retreater), the search
                       when the track has timed out, clamped to TWIST_LIMITS
  update_cmd_pause     the learner's command pause while it is down (G1 calibration): set on a frame with the TRUE
                       tilt > CMD_PAUSE_TILT_DEG (35 deg), cleared after CMD_RESUME_UP_STEPS (5) raw-up steps
  update_search_sign   at a track timeout, the side of the last detection's dead-reckoned estimate seen from the
                       current odometry pose (the side to turn to once it is lost; F10)
  head_servo           head-yaw command toward the perceived bearing, clamped and rate limited, 0 without a track
  clamp_twist          per-axis clamp to TWIST_LIMITS (Python floats: no host-to-device copy on the step path)

Nothing here host-syncs or branches on tensor values (ground rule 5); in-place writes only touch buffers the
caller passes (the dodge timers, the pause flag), which their owner allocated in its __init__ (ground rule 4).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from duck_sumo.v2.constants import (
    CAM_MIN_COS,
    CIRCLE_VY,
    CIRCLE_WITHIN_M,
    CMD_PAUSE_GRAVITY_Z,
    CMD_RESUME_UP_STEPS,
    CTRL_DT,
    DODGE_CLOSING_MPS,
    DODGE_GAP_M,
    DODGE_HOLD_STEPS,
    DODGE_VY,
    HEAD_SERVO_LIMIT_RAD,
    HEAD_SERVO_RATE_RPS,
    PERCEPT_V2_DIM,
    PILOT_CIRCLER,
    PILOT_RETREAT,
    PILOT_SIDESTEP,
    RETREAT_MAX_R_M,
    RETREAT_VX,
    RING_RADIUS_M,
    TRACK_TIMEOUT_STEPS,
    TWIST_LIMITS,
)
from duck_sumo.v2.geom import bearing, wrap_to_pi

Tensor = torch.Tensor
Scalar = Union[float, Tensor]

# Percept column indices (module docstring).
P_VALID, P_SIN, P_COS, P_DIST, P_AGE, P_RADIUS, P_CENTRE_SIN, P_CENTRE_COS, P_RANGE_RATE, P_BEARING_RATE = range(10)
assert P_BEARING_RATE == PERCEPT_V2_DIM - 1

# Dodge kinds held in the learner's `dodge_kind` buffer while a dodge runs (0 = none). The side is the one the
# ring centre was on when the dodge started; a retreat keeps its side as the fallback sidestep.
DODGE_NONE, DODGE_LEFT, DODGE_RIGHT, DODGE_BACK_LEFT, DODGE_BACK_RIGHT = range(5)


def held_bearing(percept: Tensor, yaw_since: Tensor) -> Tensor:
    """(n,): the held detection's bearing in the CURRENT trunk frame, wrap(atan2(sin, cos) - yaw_since)
    (brain.py:290). Meaningless where the track is invalid (columns 1-2 are 0 there)."""
    return wrap_to_pi(torch.atan2(percept[:, P_SIN], percept[:, P_COS]) - yaw_since)


def track_valid(percept: Tensor) -> Tensor:
    """(n,) bool: the percept holds a track (column 0)."""
    return percept[:, P_VALID] > 0.5


def track_yaw_since(yaw_since: Tensor, percept: Tensor, yaw_rate: Tensor, dt: float) -> Tensor:
    """(n,): how far the duck has turned since its held detection landed: 0 on the tick a detection lands
    (percept valid with age 0), else the previous value plus yaw_rate * dt. Copy of duck_sumo/brain.py:270-275.
    A pilot subtracts it from the held bearing, which is in the trunk frame of the detection."""
    landed = (percept[:, P_VALID] > 0.5) & (percept[:, P_AGE] <= 0.5 / TRACK_TIMEOUT_STEPS)
    return torch.where(landed, torch.zeros_like(yaw_since), yaw_since + yaw_rate * dt)


def chase_twist(beta: Tensor, speed: Scalar, gain: Scalar, max_yaw_rate: float = TWIST_LIMITS[2],
                min_cos: float = CAM_MIN_COS) -> Tensor:
    """(n, 3): the chase law on the bearing `beta` (n,): [v clamp(cos beta, min_cos, 1), 0, clamp(k beta,
    +-max_yaw_rate)] (duck_sumo/brain.py:290-293, the referee pilot's law pilot.py:80-83). `speed`, `gain`: (n,)
    or scalars."""
    wz = torch.clamp(gain * beta, -max_yaw_rate, max_yaw_rate)
    vx = speed * torch.clamp(torch.cos(beta), min_cos, 1.0)
    return torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)


def pursuit_twist(percept: Tensor, yaw_since: Tensor, speed: Scalar, gain: Scalar,
                  max_yaw_rate: float = TWIST_LIMITS[2], min_cos: float = CAM_MIN_COS) -> Tensor:
    """(n, 3): duck_sumo/brain.py:278-297's chase law with per-env speed and gain, on the held bearing minus the
    yaw turned since it landed. Rows without a valid track get ZERO: every caller adds its own search (the
    learner's signed search rate, the styles' search, the brain's constant one), so this is brain.py's
    `percept_pilot_twist` exactly where the track is valid."""
    chase = chase_twist(held_bearing(percept, yaw_since), speed, gain, max_yaw_rate, min_cos)
    return torch.where(track_valid(percept).unsqueeze(-1), chase, torch.zeros_like(chase))


def search_twist(search_rate: Tensor) -> Tensor:
    """(n, 3): turn on the spot at the signed rate `search_rate` (n,), no walking (plan 5.6 "No track")."""
    zero = torch.zeros_like(search_rate)
    return torch.stack((zero, zero, search_rate), dim=-1)


def clamp_twist(twist: Tensor, limits: Sequence[float] = TWIST_LIMITS) -> Tensor:
    """(n, 3): each axis clamped to +-limits[i] (VelStand's trained ranges, constants TWIST_LIMITS). Python
    float bounds, so no tensor is built from the limits on the step path."""
    return torch.stack([twist[:, i].clamp(-float(lim), float(lim)) for i, lim in enumerate(limits)], dim=-1)


def update_search_sign(sign: Tensor, was_valid: Tensor, valid: Tensor, est_xy: Tensor, pos_xy: Tensor,
                       yaw: Tensor) -> Tensor:
    """(n,): the side the search turns to once the track is lost (F10). On the step a held track times out
    (`was_valid` & ~`valid`, (n,) bool each) the sign of the bearing from the robot's CURRENT odometry pose
    (`pos_xy` (n, 2), heading `yaw` (n,)) to `est_xy` (n, 2), the last detection's estimate of the opponent in the
    same odometry frame (perception's est_odom: range and bearing at the hit, placed from the pose of that moment);
    `sign` kept on every other step, so the search keeps one direction until the next sighting is lost, and before
    the first sighting the per-bout random sign the command term drew stands. A bearing of exactly 0 keeps `sign`.

    Why not the held bearing: it is corrected for the duck's own rotation only (track_yaw_since), and pursuit
    drives it toward 0, so at a loss it no longer says where the opponent is once either duck has moved (diag: right
    side at 67-69 % of losses, wrong-way search spells 4.2 s vs 1.8 s). Dead reckoning uses only what the robot has:
    its detections, its odometry (with drift) and its IMU heading."""
    lost = was_valid.bool() & ~valid.bool()
    s = torch.sign(bearing(pos_xy, yaw, est_xy)).to(sign.dtype)
    return torch.where(lost & (s != 0), s, sign)


def update_cmd_pause(paused: Tensor, g_z: Tensor, up_held: Tensor, pause_gz: float = CMD_PAUSE_GRAVITY_Z,
                     resume_up: int = CMD_RESUME_UP_STEPS) -> Tensor:
    """The learner's command pause while it is down (plans/sumo_v2_g1_calibration.md), in place on `paused`
    (n,) bool, which it returns:

        paused = (paused | (g_z > pause_gz)) & (up_held < resume_up)

    `g_z` (n,) is the TRUE projected gravity z (robot.data.projected_gravity_b[:, 2]; g_z = -cos(tilt), so
    g_z > CMD_PAUSE_GRAVITY_Z is tilt > 35 deg, VelStand's expert gate); `up_held` (n,) int is the referee's
    consecutive raw-up count (up_held_self: tilt < 25 deg and z > 0.09 m). A frame past 35 deg is never raw up, so
    up_held is 0 there and the pause holds; between 25 and 35 deg it keeps its value; it ends once the duck has been
    raw up for `resume_up` (5) consecutive steps, the opponent takeover's hand-back hysteresis. A non-finite g_z
    sets nothing (comparisons with NaN are False). Real-robot parallel: the controller reads its IMU and stops
    sending walk commands while the duck is down. Why: G1 measured that VelStand gets up only at a zero walk
    command (96 % after pushes with the twist zeroed, 0/14 after walking falls with it kept)."""
    paused.copy_((paused | (g_z > pause_gz)) & (up_held < resume_up))
    return paused


def learner_pilot_twist(mode: Tensor, percept: Tensor, yaw_since: Tensor, speed: Scalar, gain: Scalar,
                        search_rate: Tensor, side_sign: Tensor, dodge_timer: Tensor, dodge_kind: Tensor,
                        limits: Sequence[float] = TWIST_LIMITS, min_cos: float = CAM_MIN_COS,
                        held: Optional[Tensor] = None, paused: Optional[Tensor] = None) -> Tensor:
    """(n, 3): the learner's twist in this bout's camera-pilot mode (plan 5.6), clamped to `limits`.

    All modes read only the percept (`percept` (n, 10)): valid, held bearing, perceived distance d, range rate,
    own odometry radius r_hat and the centre bearing.
      charger      pursuit_twist.
      circler      pursuit plus vy = side_sign * CIRCLE_VY while d < CIRCLE_WITHIN_M.
      sidestepper  pursuit; when d < DODGE_GAP_M and the range rate < DODGE_CLOSING_MPS (column 8, nonzero only
                   with a detection pair) it commits to a dodge for DODGE_HOLD_STEPS steps: vx = 0,
                   vy = DODGE_VY toward the side the ring centre is on (sign of the centre bearing at the trigger),
                   wz = clamp(k beta).
      retreater    as the sidestepper, but the dodge is vx = RETREAT_VX, vy = 0, wz = clamp(k beta) on every dodge
                   step where r_hat < RETREAT_MAX_R_M (room behind); elsewhere the sidestep of the stored side.
    Without a valid track every mode searches: vx = vy = 0, wz = search_rate (the caller passes
    search_sign * SEARCH_YAW_RATE). A dodge's clock keeps running while the search overrides it.

    Updates in place: `dodge_timer` (n,) int, the dodge steps left after this one (0 = free to trigger), and
    `dodge_kind` (n,) int, a DODGE_* code (DODGE_NONE once the dodge is over). A trigger on this step makes this
    step the dodge's first, so a dodge lasts exactly DODGE_HOLD_STEPS calls.

    `held` (n,) bool (the start hold, pilots.learner_hold): on those rows the dodge machine is frozen (no trigger,
    timer and kind unchanged), because the caller zeroes their command anyway; a dodge must not run out while the
    learner is held at HOME, it starts at the release. None = nobody held.

    `paused` (n,) bool (the command pause while down, update_cmd_pause): on those rows nothing triggers and a
    running dodge is cancelled (timer 0, kind DODGE_NONE), so a duck that just got up pursues again instead of
    finishing a sidestep it began before its fall. The caller zeroes their command. A paused row's cancel wins over
    a held row's freeze. None = nobody paused.
    """
    if percept.shape[-1] < PERCEPT_V2_DIM:
        raise ValueError(f"learner_pilot_twist needs the {PERCEPT_V2_DIM}-column v2 percept, got {percept.shape}")
    mode = mode.long()
    valid = track_valid(percept)
    beta = held_bearing(percept, yaw_since)
    d = percept[:, P_DIST]
    r_hat = percept[:, P_RADIUS] * RING_RADIUS_M
    range_rate = percept[:, P_RANGE_RATE]
    wz_max = float(limits[2])
    wz = torch.clamp(gain * beta, -wz_max, wz_max)
    zero = torch.zeros_like(d)

    chase = torch.where(valid.unsqueeze(-1), chase_twist(beta, speed, gain, wz_max, min_cos),
                        torch.zeros_like(percept[:, :3]))
    circling = (mode == PILOT_CIRCLER) & (d < CIRCLE_WITHIN_M)
    vy_circle = torch.where(circling, side_sign * CIRCLE_VY, zero)
    twist = chase + torch.stack((zero, vy_circle, zero), dim=-1)

    # Dodges (sidestepper, retreater): trigger, then hold for DODGE_HOLD_STEPS.
    dodger = (mode == PILOT_SIDESTEP) | (mode == PILOT_RETREAT)
    free = torch.ones_like(valid) if held is None else ~held.bool()
    down = torch.zeros_like(valid) if paused is None else paused.bool()
    trigger = (dodger & valid & (d < DODGE_GAP_M) & (range_rate < DODGE_CLOSING_MPS) & (dodge_timer <= 0) & free
               & ~down)
    centre_left = percept[:, P_CENTRE_SIN] >= 0.0
    kind_side = torch.where(centre_left, torch.full_like(mode, DODGE_LEFT), torch.full_like(mode, DODGE_RIGHT))
    kind_back = torch.where(centre_left, torch.full_like(mode, DODGE_BACK_LEFT),
                            torch.full_like(mode, DODGE_BACK_RIGHT))
    kind = torch.where(trigger, torch.where(mode == PILOT_RETREAT, kind_back, kind_side), dodge_kind.long())
    timer = torch.where(trigger, torch.full_like(dodge_timer, DODGE_HOLD_STEPS), dodge_timer)
    active = (timer > 0) & ~down
    is_back = (kind == DODGE_BACK_LEFT) | (kind == DODGE_BACK_RIGHT)
    back = is_back & (r_hat < RETREAT_MAX_R_M)
    side = torch.where((kind == DODGE_LEFT) | (kind == DODGE_BACK_LEFT), torch.ones_like(d), -torch.ones_like(d))
    dodge = torch.stack((torch.where(back, torch.full_like(d, RETREAT_VX), zero),
                         torch.where(back, zero, DODGE_VY * side),
                         wz), dim=-1)
    twist = torch.where(active.unsqueeze(-1), dodge, twist)

    next_timer = (timer - 1).clamp(min=0)
    next_kind = torch.where(next_timer > 0, kind, torch.zeros_like(kind))
    next_kind = torch.where(free, next_kind, dodge_kind.long())         # held rows: frozen
    next_timer = torch.where(free, next_timer, dodge_timer)
    dodge_kind.copy_(torch.where(down, torch.zeros_like(next_kind), next_kind))   # paused rows: cancelled
    dodge_timer.copy_(torch.where(down, torch.zeros_like(next_timer), next_timer))

    twist = torch.where(valid.unsqueeze(-1), twist, search_twist(search_rate.to(twist.dtype)))
    return clamp_twist(twist, limits)


def head_servo(head_cmd: Tensor, percept: Tensor, yaw_since: Tensor, limit: float = HEAD_SERVO_LIMIT_RAD,
               rate: float = HEAD_SERVO_RATE_RPS, dt: float = CTRL_DT) -> Tensor:
    """(n,): the next head-yaw command. Target = the perceived trunk-frame bearing clamped to +-limit where the
    track is valid, else 0 (the head eases back to centre once the track is lost); the command moves toward it
    by at most rate * dt per call. Returns a new tensor (the caller copies it into its buffer).

    VelStand tracks head_yaw commands up to +-1.40 rad (velocity cfg :815-827, constants HEAD_SERVO_LIMIT_RAD), and
    the head_pose command is a delta from HOME, where head_yaw = 0 (tug env.py:1019-1031), so this command points
    the camera at the opponent: the camera bearing is the trunk bearing minus q_head."""
    target = torch.where(track_valid(percept), held_bearing(percept, yaw_since).clamp(-limit, limit),
                         torch.zeros_like(head_cmd))
    step = float(rate) * float(dt)
    return head_cmd + (target - head_cmd).clamp(-step, step)
