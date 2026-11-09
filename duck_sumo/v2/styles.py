"""Style pilots for Duck Sumo v2's scripted opponents (plan 5.7; designs plans/sumo_designs.md:83-96).

Pure throughout (no mjlab marker): stdlib, torch, duck_sumo.v2.constants, duck_sumo.v2.geom and the pure
duck_sumo.v2.camera_pilot (its chase law), Python 3.9 + torch 2.5 safe (plan ground rule 6). pilots.py's
OpponentPilotCommand runs these laws every step on the opponent's own percept view (the same noisy camera and
odometry as the learner's, spec section 3), then applies `edge_guard` on the TRUE pose.

Every style is VelStand driven by a twist (the opponent term plays slot 0 for every scripted style, plan 5.9).
`style_twist` computes every law for every env and selects each env's with a torch.where chain (no host sync, no
Python branch on tensor values, ground rule 5); it updates the per-env memory in place and clamps to TWIST_LIMITS.
v = speed and k = gain are per bout (v = 0.25 + 0.15 a <= 0.40, k = 1 + 2 a; bench envs BENCH_SPEED 0.35
/ BENCH_GAIN). Every law is clamped to TWIST_LIMITS = (0.30, 0.30, 1.0): the backpedal's -0.30, the matador's
+-0.30 sidestep and the wanderer's draws all sit inside it.

  charger    turn mode when |beta| > beta_go: vx = 0, wz = sign(beta) clip(k |beta|, 0.6, 1.0) (floor 0.6: VelStand
             barely turns below it, velstand_policy.md:161-168); go mode when |beta| < beta_hold: vx = v,
             wz = clip(k beta); in between the mode is kept (hysteresis, updated only while the track is valid).
  flanker    the charger aiming flank_sign * 15 deg off the opponent until d < 0.20 m.
  circler    the charger plus vy = circle_sign * 0.15 while d < 0.20 m.
  matador    holds and faces (vx = vy = 0, wz = clip(k beta)); when r_hat > 0.35 and d < 0.25 it sidesteps
             vy = +-0.30 toward the side the ring centre is on (still facing) if the centre is not behind it, or
             turns to the centre on the spot if it is (|centre bearing| > 90 deg).
  feinter    the charger for feint_go s, then holds and faces for feint_stop s, and again (per-bout durations).
  backpedal  vx = -0.30 while facing (wz = clip(k beta)); past r_hat > 0.35 it circles with
             vy = circle_sign * 0.15 instead of backing.
  stander    zero.
  wander     a uniform random twist inside TWIST_LIMITS every wander_period s, ignoring the opponent; past
             r_hat > 0.35 it walks back to the centre (the chase law on the centre bearing, min cos 0).
  learned    the learner's charger law (camera_pilot.chase_twist, min cos CAM_MIN_COS) with this bout's v, k.
  statue     zero.
  No track   every style but wander, stander and statue searches: vx = vy = 0, wz = search_sign * SEARCH_YAW_RATE,
             search_sign = the side the opponent was last seen on (random per bout before the first sighting).

`edge_guard` (every scripted style except the charger): past EDGE_AVOID_M of TRUE radius the outward radial part of
(vx, vy) is removed (what is left scaled to fit TWIST_LIMITS) and wz turns the duck toward the centre. The scripted
styles are training props, not deployed sensing, and the perceived r_hat drifts about 9 cm per 20 s
(constants.py:140), so the guard reads the truth. The charger is exempt on purpose: a charge that misses and runs out
is the dodge the spec pays (spec section 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional, Sequence, Tuple

import torch

from duck_sumo.v2.camera_pilot import chase_twist, clamp_twist, search_twist
from duck_sumo.v2.constants import (
    BACKPEDAL_EDGE_M,
    BACKPEDAL_VX,
    CAM_MIN_COS,
    CIRCLE_VY,
    CIRCLE_WITHIN_M,
    EDGE_AVOID_M,
    FLANK_OFFSET_DEG,
    FLANK_UNTIL_M,
    MATADOR_EDGE_M,
    MATADOR_GAP_M,
    MATADOR_VY,
    NUM_SCRIPTED,
    RING_RADIUS_M,
    SEARCH_YAW_RATE,
    STYLE_BACKPEDAL,
    STYLE_CHARGER,
    STYLE_CIRCLER,
    STYLE_FEINTER,
    STYLE_FLANKER,
    STYLE_LEARNED,
    STYLE_MATADOR,
    STYLE_STANDER,
    STYLE_STATUE,
    STYLE_WANDER,
    TWIST_LIMITS,
    WANDER_EDGE_M,
)
from duck_sumo.v2.geom import wrap_to_pi

Tensor = torch.Tensor

TURN_WZ_FLOOR = 0.6       # charger turn mode and the matador's turn to the centre: VelStand is weak below this
EDGE_TURN_GAIN = 2.0      # edge guard: wz = clamp(EDGE_TURN_GAIN * centre bearing, +-wz max)
_FLANK_OFFSET_RAD = math.radians(FLANK_OFFSET_DEG)
_HALF_PI = math.pi / 2.0


@dataclass
class Perceived:
    """What a style pilot knows, all (n,): the opponent's bearing in the current trunk frame (held bearing minus
    the yaw turned since it landed), its perceived distance, whether a track is held, the odometry radius (m) and
    the bearing of the ring centre (current trunk frame)."""

    beta: Tensor
    d: Tensor
    valid: Tensor
    r_hat: Tensor
    centre_beta: Tensor


@dataclass
class StyleParams:
    """Per-bout style parameters, (n,) float32 each, drawn by OpponentPilotCommand._resample_command (pilots.py
    `draw_style_params`). Angles in radians, durations in seconds, signs +-1."""

    speed: Tensor
    gain: Tensor
    beta_go: Tensor
    beta_hold: Tensor
    flank_sign: Tensor
    circle_sign: Tensor
    feint_go: Tensor
    feint_stop: Tensor
    wander_period: Tensor

    @classmethod
    def zeros(cls, n: int, device, speed: Optional[Tensor] = None, gain: Optional[Tensor] = None) -> "StyleParams":
        """Preallocated buffers (call outside inference mode, ground rule 4). `speed` / `gain` may be existing
        (n,) buffers to alias (the v1 pilot's self.speed / self.gain)."""
        def z():
            return torch.zeros(n, device=device)

        return cls(speed=z() if speed is None else speed, gain=z() if gain is None else gain, beta_go=z(),
                   beta_hold=z(), flank_sign=torch.ones(n, device=device), circle_sign=torch.ones(n, device=device),
                   feint_go=z(), feint_stop=z(), wander_period=z())

    def names(self) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(self))


@dataclass
class StyleMemory:
    """Per-env style memory, preallocated once and written in place only (ground rule 4).

    turn_mode    bool: the charger family is in turn mode (hysteresis between beta_hold and beta_go)
    feint_timer  float32 s left in the feinter's current phase (the phase flips when it drops below -dt/2)
    feint_going  bool: the feinter is in its go phase
    wander_timer float32 s until the wanderer draws a new twist (0 at reset: draw on the first call)
    wander_twist float32 (n, 3): the wanderer's current twist
    search_sign  float32 +-1: the side to search toward without a track
    yaw_since    float32 rad turned since the held detection landed (camera_pilot.track_yaw_since; the command
                 term updates it before `perceived_from_percept`)
    """

    turn_mode: Tensor
    feint_timer: Tensor
    feint_going: Tensor
    wander_timer: Tensor
    wander_twist: Tensor
    search_sign: Tensor
    yaw_since: Tensor

    @classmethod
    def zeros(cls, n: int, device) -> "StyleMemory":
        return cls(
            turn_mode=torch.zeros(n, dtype=torch.bool, device=device),
            feint_timer=torch.zeros(n, device=device),
            feint_going=torch.ones(n, dtype=torch.bool, device=device),
            wander_timer=torch.zeros(n, device=device),
            wander_twist=torch.zeros(n, 3, device=device),
            search_sign=torch.ones(n, device=device),
            yaw_since=torch.zeros(n, device=device),
        )

    def reset(self, env_ids, feint_go: Tensor, search_sign: Tensor) -> None:
        """A new bout for `env_ids` (an index tensor or a slice): go mode, the feinter starting its go phase of
        `feint_go` s (k,), the wanderer drawing at its first call, the given search signs (k,), yaw_since 0."""
        self.turn_mode[env_ids] = False
        self.feint_timer[env_ids] = feint_go
        self.feint_going[env_ids] = True
        self.wander_timer[env_ids] = 0.0
        self.wander_twist[env_ids] = 0.0
        self.search_sign[env_ids] = search_sign.to(self.search_sign.dtype)
        self.yaw_since[env_ids] = 0.0


def perceived_from_percept(p: Tensor, yaw_since: Tensor) -> Perceived:
    """The style pilot's view of a percept (n, >= 8) (perception.py columns): beta = atan2(p1, p2) - yaw_since
    (wrapped), d = p3, r_hat = p5 * RING_RADIUS_M, centre_beta = atan2(p6, p7), valid = p0 > 0.5."""
    return Perceived(
        beta=wrap_to_pi(torch.atan2(p[:, 1], p[:, 2]) - yaw_since),
        d=p[:, 3],
        valid=p[:, 0] > 0.5,
        r_hat=p[:, 5] * RING_RADIUS_M,
        centre_beta=torch.atan2(p[:, 6], p[:, 7]),
    )


def _stack(vx: Tensor, vy: Tensor, wz: Tensor) -> Tensor:
    return torch.stack((vx, vy, wz), dim=-1)


def _turn_wz(angle: Tensor, gain: Tensor, wz_max: float) -> Tensor:
    """sign(angle) * clip(k |angle|, TURN_WZ_FLOOR, wz_max): a turn on the spot that VelStand actually performs."""
    return torch.sign(angle) * torch.clamp(gain * angle.abs(), TURN_WZ_FLOOR, wz_max)


def style_twist(style: Tensor, obs: Perceived, prm: StyleParams, mem: StyleMemory, dt: float,
                limits: Sequence[float] = TWIST_LIMITS, search_rate: float = SEARCH_YAW_RATE,
                min_cos: float = CAM_MIN_COS, generator: Optional[torch.Generator] = None) -> Tensor:
    """(n, 3): each env's style law (module docstring), clamped to `limits`. `style` (n,) STYLE_* codes; `dt` the
    control step in seconds (the feinter and wanderer clocks). Updates `mem` in place for every env (an env runs
    one style, so the other styles' memory is never read for it): turn_mode, the feint and wander clocks, the
    wander twist and search_sign. `generator` (on the envs' device) seeds the wanderer's draws in tests."""
    style = style.long()
    beta, d, valid = obs.beta, obs.d, obs.valid
    v, k = prm.speed, prm.gain
    wz_max = float(limits[2])
    zero = torch.zeros_like(beta)

    # Search side: the last valid bearing's sign.
    s = torch.sign(beta)
    mem.search_sign.copy_(torch.where(valid & (s != 0), s, mem.search_sign))

    # Charger family (charger, flanker, circler, feinter going): aim, hysteresis, turn or go.
    flank_on = (style == STYLE_FLANKER) & (d >= FLANK_UNTIL_M)
    aim = torch.where(flank_on, wrap_to_pi(beta - prm.flank_sign * _FLANK_OFFSET_RAD), beta)
    abs_aim = aim.abs()
    turn_new = torch.where(abs_aim > prm.beta_go, torch.ones_like(valid),
                           torch.where(abs_aim < prm.beta_hold, torch.zeros_like(valid), mem.turn_mode))
    mem.turn_mode.copy_(torch.where(valid, turn_new, mem.turn_mode))
    go = _stack(v.expand_as(zero), zero, torch.clamp(k * aim, -wz_max, wz_max))
    turn = _stack(zero, zero, _turn_wz(aim, k, wz_max))
    charge = torch.where(mem.turn_mode.unsqueeze(-1), turn, go)

    face = _stack(zero, zero, torch.clamp(k * beta, -wz_max, wz_max))

    circle_vy = torch.where(d < CIRCLE_WITHIN_M, prm.circle_sign * CIRCLE_VY, zero)
    circler = charge + _stack(zero, circle_vy, zero)

    # Matador: at the edge with the opponent close, sidestep toward the centre's side or turn to the centre.
    cb = obs.centre_beta
    threat = (obs.r_hat > MATADOR_EDGE_M) & (d < MATADOR_GAP_M)
    centre_side = torch.where(torch.sin(cb) >= 0.0, torch.ones_like(cb), -torch.ones_like(cb))
    sidestep = _stack(zero, MATADOR_VY * centre_side, face[:, 2])
    to_centre_turn = _stack(zero, zero, _turn_wz(cb, k, wz_max))
    matador = torch.where(threat.unsqueeze(-1),
                          torch.where((cb.abs() <= _HALF_PI).unsqueeze(-1), sidestep, to_centre_turn), face)

    # Feinter: go / stop clocks (per-bout durations). Clocks flip half a step early (-dt/2, not 0) so float
    # rounding never shifts a phase: each phase lasts exactly round(duration / dt) calls, the first one included.
    timer = mem.feint_timer - dt
    flip = timer <= -0.5 * dt
    going = torch.where(flip, ~mem.feint_going, mem.feint_going)
    mem.feint_timer.copy_(torch.where(flip, timer + torch.where(going, prm.feint_go, prm.feint_stop), timer))
    mem.feint_going.copy_(going)
    feinter = torch.where(going.unsqueeze(-1), charge, face)

    # Backpedal: back away while facing; circle past the edge radius.
    backpedal = torch.where((obs.r_hat > BACKPEDAL_EDGE_M).unsqueeze(-1),
                            _stack(zero, prm.circle_sign * CIRCLE_VY, face[:, 2]),
                            _stack(torch.full_like(zero, BACKPEDAL_VX), zero, face[:, 2]))

    # Wander: a new uniform twist every wander_period s; home to the centre past the edge radius.
    wtimer = mem.wander_timer - dt
    expired = wtimer <= -0.5 * dt
    u = torch.rand(beta.shape[0], 3, device=beta.device, generator=generator)
    draw = torch.stack([(2.0 * u[:, i] - 1.0) * float(limits[i]) for i in range(3)], dim=-1)
    mem.wander_twist.copy_(torch.where(expired.unsqueeze(-1), draw, mem.wander_twist))
    mem.wander_timer.copy_(torch.where(expired, wtimer + prm.wander_period, wtimer))
    home = chase_twist(cb, v, k, wz_max, 0.0)
    wander = torch.where((obs.r_hat > WANDER_EDGE_M).unsqueeze(-1), home, mem.wander_twist)

    learned = chase_twist(beta, v, k, wz_max, min_cos)

    out = torch.zeros_like(charge)  # stander, statue and any unknown code: zero
    for code, law in ((STYLE_CHARGER, charge), (STYLE_FLANKER, charge), (STYLE_CIRCLER, circler),
                      (STYLE_MATADOR, matador), (STYLE_FEINTER, feinter), (STYLE_BACKPEDAL, backpedal),
                      (STYLE_WANDER, wander), (STYLE_LEARNED, learned)):
        out = torch.where((style == code).unsqueeze(-1), law, out)

    searching = ~valid & (style != STYLE_WANDER) & (style != STYLE_STANDER) & (style != STYLE_STATUE)
    out = torch.where(searching.unsqueeze(-1), search_twist(mem.search_sign * search_rate), out)
    return clamp_twist(out, limits)


def edge_frame(p_local: Tensor, yaw: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """The TRUE edge geometry of a duck at env-local xy `p_local` (n, 2) with heading `yaw` (n,): its radius
    (n,), the outward unit vector in its trunk frame (n, 2) and the bearing of the ring centre from its heading
    (n,), wrapped. At the exact centre the outward direction is taken as world +x (harmless: the guard needs
    r > EDGE_AVOID_M)."""
    r = p_local.norm(dim=-1)
    safe = r > 1e-6
    inv = 1.0 / r.clamp(min=1e-6)
    ox = torch.where(safe, p_local[:, 0] * inv, torch.ones_like(r))
    oy = torch.where(safe, p_local[:, 1] * inv, torch.zeros_like(r))
    c, s = torch.cos(yaw), torch.sin(yaw)
    outward_b = torch.stack((c * ox + s * oy, -s * ox + c * oy), dim=-1)
    centre_beta = wrap_to_pi(torch.atan2(-oy, -ox) - yaw)
    return r, outward_b, centre_beta


def edge_guard(twist: Tensor, r_true: Tensor, outward_b: Tensor, centre_beta_true: Tensor, exempt: Tensor,
               r_edge: float = EDGE_AVOID_M, limits: Sequence[float] = TWIST_LIMITS,
               turn_gain: float = EDGE_TURN_GAIN) -> Tensor:
    """(n, 3): `twist` with the edge guard applied where r_true > r_edge and not `exempt`: the outward radial part
    of (vx, vy) along `outward_b` (n, 2, unit, trunk frame) is removed (an inward or tangential part is kept), and
    wz = clamp(turn_gain * centre_beta_true, +-limits[2]) turns the duck toward the centre. Other rows unchanged.

    Removing the outward part can make one component LARGER than the input's (the guarded vector lies on the circle
    with the input as diameter: a wander twist (0.40, 0.30) at the limits gives up to vx 0.45 or vy 0.40, a circler's
    (0.30, 0.15) vx 0.32), beyond TWIST_LIMITS right at the edge, so the guarded (vx, vy) is scaled down as one
    vector to fit +-limits[0:2]: its direction (never outward) is kept, unlike a per-axis clamp."""
    past = (r_true > r_edge) & ~exempt
    vxy = twist[:, :2]
    outward = (vxy * outward_b).sum(dim=-1).clamp(min=0.0)
    vxy_g = vxy - outward.unsqueeze(-1) * outward_b
    fit = torch.minimum(float(limits[0]) / vxy_g[:, 0].abs().clamp(min=1e-9),
                        float(limits[1]) / vxy_g[:, 1].abs().clamp(min=1e-9)).clamp(max=1.0)
    vxy_g = vxy_g * fit.unsqueeze(-1)
    wz_max = float(limits[2])
    wz_g = torch.clamp(turn_gain * centre_beta_true, -wz_max, wz_max)
    guarded = torch.cat((vxy_g, wz_g.unsqueeze(-1)), dim=-1)
    return torch.where(past.unsqueeze(-1), guarded, twist)


def edge_exempt(style: Tensor) -> Tensor:
    """(n,) bool: rows the edge guard leaves alone: the charger, and everything that is not a scripted style
    (learned, statue)."""
    style = style.long()
    return ~((style < NUM_SCRIPTED) & (style != STYLE_CHARGER))
