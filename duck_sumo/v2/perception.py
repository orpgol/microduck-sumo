"""Perception v2 (plan 5.5): the bout as either duck's camera and odometry could sense it, with dropout bursts,
closing speed, a pending-reset mask and the replay's overlay estimate.

v1's sensor model (duck_sumo/perception.py:1-30) is kept: a 2 Hz duck detector on each env's own phase, 1-3 steps
late, inside the 60 deg field of view that turns with head_yaw and within 1.5 m, missed with 10 % dropout, noisy
bearing and distance; the held detection ages and is dropped after TRACK_TIMEOUT_STEPS; the ring position is dead
reckoning with a random-walk drift. v2 adds, inside `step()` after the v1 hit test:
  bursts         a burst starts with probability BURST_RATE_HZ * CTRL_DT per step outside a burst and blocks every
                 hit for BURST_STEPS = 50-100 steps (1-2 s, spec section 3); the track then drops through the age
                 timeout. Both views get their own bursts (the opponent gets the same noisy sensing, spec 3).
  closing speed  on a hit whose previous detection is still held and was captured at least CameraModel.pair_min_ticks
                 (half a period) earlier (a "pair"): range rate and bearing rate between the two detections over their
                 CAPTURE ticks (tick - lag), clipped to +-RANGE_RATE_CLIP_MPS / +-BEARING_RATE_CLIP_RPS. (The start
                 detection pairs only with a frame captured >= 12 ticks after the reset: closer, the rate would be noise
                 over one tick.) The bearing rate is in the trunk frame, own rotation included (the gyro input lets the
                 net separate the two). A hit without a pair zeroes the rate.
  overlay est    est_w = the detection's estimate of the opponent's WORLD xy (same frame as root_link_pos_w and the
                 recorder's qpos) from the viewer's current pose: p_me + dist (cos, sin)(yaw_me + beta). Replay
                 only, accurate to the 1-3 step lag.
  odometry est   est_odom = the same estimate in the viewer's ODOMETRY frame (env-local xy + drift, the frame of
                 columns 5-7, `odom_pose()`): what the robot itself can dead-reckon. The learner's camera pilot
                 aims its search at it once the track times out (camera_pilot.update_search_sign, F10).
  first hit      first_hit_step = st.bout_step of this bout's first detection, -1 until then (the start detection
                 of a bout that starts in view counts, at bout_step 0).
  honest camera  no detection lands, and no start detection is made, while the viewer's trunk is tilted past
                 CAM_MAX_TILT_DEG (projected gravity z >= CameraModel.upright_gz = -cos 40 deg): a duck lying down
                 sees the floor, not the opponent (F12). No random draw depends on it, so v1's draw order holds.

`observe()` returns (n, PERCEPT_V2_DIM = 10): v1's 8 columns (perception.py:17-24) then
  8 range rate    m/s, valid * has_pair * rate     9 bearing rate   rad/s, valid * has_pair * rate

One PerceptV2 lives on the env as `env._sumo_percept_v2` (not v1's `_sumo_percept`, plan section 7.4) and holds both
views ("robot" sees "opponent", "opponent" sees "robot"). `percept_v2(env)` creates it on its first call; it must
run outside torch.inference_mode() (ground rule 4: the rollout runs under it, rsl_rl on_policy_runner.py:82, and a
lazily built buffer would become an inference tensor, the v1 bug of perception.py:159-165), so the learner's
CameraPilotCommand.__init__ creates it eagerly and creating it inside inference mode raises.

Advancing (`_advance`, run by `observe()` and `view()` only):
  1. key = int(env.common_step_counter) (a Python int in mjlab, manager_based_rl_env.py:424: no host sync).
     If key differs from the last step key, both views step once and the key is kept. So whichever reader comes
     first in a step steps the views (in a normal step that is the learner's twist command, right after the
     forward, manager_based_rl_env.py:447-449), and every later read in the step sees the same reading.
  2. If any reset was marked since the last read (a Python flag set by `mark_reset`, not `pending.any()`, which
     would be a host sync), both views reset the `pending` envs with a masked torch.where reset (no nonzero), the
     odometry origin and start detection coming from the fresh pose, and `pending` is cleared, whatever the key.
Why a mask and not `episode_length_buf == 0` (v1, perception.py:150): the observation manager calls every term once
at construction to size it (observation_manager.py:440), which steps the views at key 0 with construction poses;
RslRlVecEnvWrapper.__init__ then calls env.reset() (vecenv_wrapper.py:25), which resets and recomputes commands at
the SAME key 0 (manager_based_rl_env.py:363-368). A key-guarded reset would skip it and every env's first bout would
start with a stale track at d ~ 0. With the mask, `_reset_idx` marks the envs (obs-manager reset :557 ->
observation_manager.py:239-245 -> PerceptV2Obs.reset) and the first read after the forward resets them. It also
drops v1's re-reset of fresh envs on every read within a step (perception.py:150, 155-157), so the opponent's
step-start read sees what the learner's observation saw.
  The opponent action term reads with observe("opponent", advance=False): process_actions runs before physics,
  where its key normally equals the learner's last observation, and a key that jumped (runner.load restores
  common_step_counter) must not step the views there; the first reader after the forward steps them once.
  Readers must not call observe()/view() between `_reset_idx` and the forward (the opponent action reset, reward
  and command resets, the stats reset): a pending reset there would read root_link_pos_w, which is xpos
  (mjlab entity/data.py:245-249) and stale until sim.forward() (manager_based_rl_env.py:399-403). Terms that need
  the ending bout's sensing read `views[name]` buffers directly (no advance), as the stats term does.

Pure core first (everything down to the marker runs on the laptop's Python 3.9 + torch 2.5 with tests/v2/fakes.py):
the view math is copied from v1's `_View` (perception.py:60-136) instead of subclassing it, because importing
duck_sumo.perception imports duck_sumo.pilot and thus mjlab_microduck at module level (perception.py:52,
pilot.py:32; ground rule 6). With the bursts off and the same RNG seed a step draws exactly v1's random numbers in
v1's order (lag, dropout, bearing noise, distance noise, drift), the burst draws after them, so
tests/v2/test_perception_v2.py checks the copy against v1's `_View` on the server. The only mjlab part is the
observation term class PerceptV2Obs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from duck_sumo.v2.constants import (  # the v1 camera model's numbers come re-exported by v2.constants (rule 6)
    BEARING_NOISE_RAD,
    BEARING_RATE_CLIP_RPS,
    BURST_RATE_HZ,
    BURST_STEPS,
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    CAM_UPRIGHT_GRAVITY_Z,
    CTRL_DT,
    DETECT_DROPOUT,
    DETECT_LAG_STEPS,
    DETECT_PERIOD_STEPS,
    DIST_NOISE_FRAC,
    ODOM_DRIFT_M_PER_SQRT_S,
    PERCEPT_V2_DIM,
    RANGE_RATE_CLIP_MPS,
    RING_RADIUS_M,
    TRACK_TIMEOUT_STEPS,
)
from duck_sumo.v2.geom import bearing, wrap_to_pi, yaw_of
from duck_sumo.v2.state import sumo_state_v2

Tensor = torch.Tensor

VIEWS = {"robot": "opponent", "opponent": "robot"}  # viewer -> the duck it sees (perception.py:54)
HALF_FOV_RAD = math.radians(CAM_HFOV_DEG) / 2.0
HEAD_YAW_PATTERN = ".*head_yaw.*"                    # perception.py:66


@dataclass(frozen=True)
class CameraModel:
    """One view's sensor noise: the v1 camera and odometry (duck_sumo/constants.py:129-141) plus v2's bursts.
    Tests build a noise-free model (`NOISE_FREE`) to check the rates exactly."""

    period: int = DETECT_PERIOD_STEPS          # detector frames every this many steps (2 Hz)
    lag: Tuple[int, int] = DETECT_LAG_STEPS    # capture-to-landing delay, steps, drawn per frame (inclusive)
    dropout: float = DETECT_DROPOUT            # missed detections per frame
    bearing_noise: float = BEARING_NOISE_RAD
    dist_noise: float = DIST_NOISE_FRAC        # multiplicative
    drift_step: float = ODOM_DRIFT_M_PER_SQRT_S * math.sqrt(CTRL_DT)   # odometry random walk per step, m
    burst_p: float = BURST_RATE_HZ * CTRL_DT   # burst start probability per step outside a burst
    burst_steps: Tuple[int, int] = BURST_STEPS  # burst length, steps (inclusive)
    # the camera sees only while the viewer's projected gravity z < this (tilt < CAM_MAX_TILT_DEG); > 1 disables it
    upright_gz: float = CAM_UPRIGHT_GRAVITY_Z

    def __post_init__(self):
        lo, hi = self.lag
        if not 0 <= lo <= hi:
            raise ValueError(f"CameraModel.lag must be 0 <= lo <= hi, got {self.lag}")
        if self.period < 1:
            raise ValueError(f"CameraModel.period must be >= 1, got {self.period}")
        b_lo, b_hi = self.burst_steps
        if not 1 <= b_lo <= b_hi:
            raise ValueError(f"CameraModel.burst_steps must be 1 <= lo <= hi, got {self.burst_steps}")
        if not 0.0 <= self.burst_p <= 1.0:
            raise ValueError(f"CameraModel.burst_p must be a probability, got {self.burst_p}")
        if not -1.0 < self.upright_gz:
            raise ValueError(f"CameraModel.upright_gz must be > -1 (an upright duck has g_z = -1), got "
                             f"{self.upright_gz}")

    @property
    def history(self) -> int:
        """Truth history length: every lag the model can draw indexes inside it (ground rule 10)."""
        return int(self.lag[1]) + 1

    @property
    def pair_min_ticks(self) -> int:
        """The shortest capture spacing that pairs two detections into a closing speed: half a detector period
        (12 ticks at 2 Hz). Consecutive frames are a period apart, +- the lag spread (22-28 ticks), so in-bout pairs
        always qualify. Only a bout's start detection (captured at the reset, tick 0) can sit closer to the first
        frame: 0-2 ticks apart that capture saw the same reset truth or nearly, and the pair's rate was the
        detection noise over one tick (10 % distance noise / 0.02 s saturates the 1.5 m/s clip). Such a first frame
        lands without a pair (rate 0) and the next frame pairs with it."""
        return max(1, int(self.period) // 2)


NOISE_FREE = CameraModel(dropout=0.0, bearing_noise=0.0, dist_noise=0.0, drift_step=0.0, burst_p=0.0)


def truth_from(p_me: Tensor, yaw_me: Tensor, p_other: Tensor, q_head: Tensor) -> Tensor:
    """(n, 3): where the camera sees the other trunk (bearing in the CAMERA frame, wrapped), how far (xy), and the
    head yaw (perception.py:77-83). `p_me`, `p_other` (n, 2) xy in one frame; `yaw_me`, `q_head` (n,)."""
    beta_cam = wrap_to_pi(bearing(p_me, yaw_me, p_other) - q_head)
    return torch.stack((beta_cam, (p_other - p_me).norm(dim=-1), q_head), dim=-1)


def _head_yaw_index(env, viewer: str) -> int:
    """The viewer entity's head_yaw joint index, resolved once per env and cached as a Python int on the env."""
    cache = getattr(env, "_sumo_v2_head_yaw_ids", None)
    if cache is None:
        cache = {}
        env._sumo_v2_head_yaw_ids = cache
    if viewer not in cache:
        ids, _ = env.scene[viewer].find_joints(HEAD_YAW_PATTERN)
        cache[viewer] = int(ids[0])
    return cache[viewer]


def camera_truth(env, viewer: str) -> Tuple[Tensor, Tensor]:
    """(beta_cam, dist), each (n,): the TRUE camera-frame bearing of the other duck's trunk and the xy trunk gap,
    from the current entity data (perception.py:77-83 math). The field of view turns with the viewer's head_yaw
    joint: the opponent is in view when |beta_cam| < CAM_HFOV_DEG / 2 and dist < CAM_MAX_RANGE_M. For the in-view
    reward and the stats (plan 5.2, 5.12); no noise, lag or bursts. Reads root_link_pos_w (xpos, mjlab
    entity/data.py:245-249), so call it after a forward pass, never right after a reset write."""
    me, other = env.scene[viewer].data, env.scene[VIEWS[viewer]].data
    q_head = me.joint_pos[:, _head_yaw_index(env, viewer)]
    t = truth_from(me.root_link_pos_w[:, :2], yaw_of(me.root_link_quat_w), other.root_link_pos_w[:, :2], q_head)
    return t[:, 0], t[:, 1]


def in_view(beta_cam: Tensor, dist: Tensor) -> Tensor:
    """(n,) bool: inside the camera's field of view and range (the v1 hit test, perception.py:94, 113)."""
    return (beta_cam.abs() < HALF_FOV_RAD) & (dist < CAM_MAX_RANGE_M)


def camera_upright(g_z: Tensor, upright_gz: float = CAM_UPRIGHT_GRAVITY_Z) -> Tensor:
    """(n,) bool: the viewer's camera can see the opponent at all: its trunk's projected gravity z `g_z` (n,)
    (-cos tilt) is below `upright_gz`, i.e. tilt < CAM_MAX_TILT_DEG (40 deg). A duck tipped past that sees the floor
    or the sky (the honest camera, F12). A non-finite g_z gives False."""
    return g_z < upright_gz


class _ViewV2:
    """One duck's sensors (v1's _View, perception.py:60-136, with v2's bursts, closing speed, overlay estimate,
    first detection and a masked reset). Buffers are public; readers that must not advance the percept (the
    stats term) read them directly:

      v1  hist (n, H, 3) truth history [camera bearing, distance, head yaw], newest first; phase, tick (long);
          beta, dist (held detection, trunk frame); age (long, steps since it landed, capped at the timeout);
          drift (n, 2) odometry error
      v2  burst_left (long, steps of burst left, 0 = none); rate (n, 2) [range rate, bearing rate];
          has_pair (bool); cap_tick (long, capture tick of the held detection); first_hit_step (int32, -1 = none
          this bout); est_w (n, 2) world xy estimate of the other trunk; est_odom (n, 2) the same estimate in the
          viewer's odometry frame (`odom_pose()`), written with est_w
    """

    def __init__(self, env, viewer: str, model: CameraModel = CameraModel()):
        self.env = env
        self.viewer = viewer
        self.model = model
        self.me, self.other = env.scene[viewer], env.scene[VIEWS[viewer]]
        self.head_yaw = _head_yaw_index(env, viewer)
        self._st = sumo_state_v2(env)
        n, dev = env.num_envs, env.device
        # v1 buffers, same shapes, dtypes and draw (perception.py:68-75).
        self.hist = torch.zeros(n, model.history, 3, device=dev)
        self.phase = torch.randint(0, model.period, (n,), device=dev)
        self.tick = torch.zeros(n, dtype=torch.long, device=dev)
        self.beta = torch.zeros(n, device=dev)
        self.dist = torch.zeros(n, device=dev)
        self.age = torch.full((n,), TRACK_TIMEOUT_STEPS, dtype=torch.long, device=dev)
        self.drift = torch.zeros(n, 2, device=dev)
        # v2 buffers.
        self.burst_left = torch.zeros(n, dtype=torch.long, device=dev)
        self.rate = torch.zeros(n, 2, device=dev)
        self.has_pair = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cap_tick = torch.zeros(n, dtype=torch.long, device=dev)
        self.first_hit_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
        self.est_w = torch.zeros(n, 2, device=dev)
        self.est_odom = torch.zeros(n, 2, device=dev)
        self._rows = torch.arange(n, device=dev)

    # --- truth and pose (current entity data) --------------------------------------------------------------

    def _pose(self) -> Tuple[Tensor, Tensor]:
        """(p_me_w (n, 2), yaw_me (n,)): the viewer's world xy and heading."""
        me = self.me.data
        return me.root_link_pos_w[:, :2], yaw_of(me.root_link_quat_w)

    def odom_pose(self) -> Tuple[Tensor, Tensor]:
        """(p_hat (n, 2), yaw (n,)): the viewer's pose as the robot itself knows it, in its odometry frame: the
        env-local xy plus the dead-reckoning drift (the frame of percept columns 5-7) and the IMU heading."""
        p_me, yaw_me = self._pose()
        return p_me - self.env.scene.env_origins[:, :2] + self.drift, yaw_me

    def _upright(self) -> Tensor:
        """(n,) bool: the viewer's camera is upright enough to see (camera_upright on the current gravity)."""
        return camera_upright(self.me.data.projected_gravity_b[:, 2], self.model.upright_gz)

    def _truth(self) -> Tensor:
        """(n, 3): camera bearing, distance, head yaw now (perception.py:77-83)."""
        p_me, yaw_me = self._pose()
        q_head = self.me.data.joint_pos[:, self.head_yaw]
        return truth_from(p_me, yaw_me, self.other.data.root_link_pos_w[:, :2], q_head)

    # --- reset, step, observe ------------------------------------------------------------------------------

    def reset(self, mask: Tensor) -> None:
        """A new bout for the envs where `mask` (n,) is True (v1 reset, perception.py:85-100, as torch.where writes:
        no nonzero, no host sync; envs outside the mask keep every buffer). The ducks were set down facing each
        other, so the track starts with a fresh noisy detection when the opponent is in view (captured at tick 0, so
        the first real detection pairs with it when captured >= pair_min_ticks later); the odometry starts from the
        true pose; no burst, no rate, est_w / est_odom at the start detection (the viewer's own xy when none). A
        viewer that starts tipped over (a prone spawn) makes no start detection (the honest camera)."""
        m = self.model
        n, dev = self.env.num_envs, self.env.device
        truth = self._truth()
        p_me, yaw_me = self._pose()
        # Random draws in v1's order (phase, bearing noise, distance noise), for every env.
        phase = torch.randint(0, m.period, (n,), device=dev)
        nb = torch.randn(n, device=dev)
        nd = torch.randn(n, device=dev)
        beta_cam, dist, q_head = truth.unbind(-1)
        seen = in_view(beta_cam, dist) & self._upright()
        beta0 = torch.where(seen, wrap_to_pi(beta_cam + q_head + m.bearing_noise * nb), torch.zeros_like(dist))
        dist0 = torch.where(seen, (dist * (1.0 + m.dist_noise * nd)).clamp(0.0, CAM_MAX_RANGE_M),
                            torch.zeros_like(dist))
        mv = mask.unsqueeze(-1)
        self.hist.copy_(torch.where(mask.view(-1, 1, 1), truth.unsqueeze(1).expand_as(self.hist), self.hist))
        self.phase.copy_(torch.where(mask, phase, self.phase))
        self.tick.masked_fill_(mask, 0)
        self.beta.copy_(torch.where(mask, beta0, self.beta))
        self.dist.copy_(torch.where(mask, dist0, self.dist))
        self.age.copy_(torch.where(mask, torch.where(seen, torch.zeros_like(self.age),
                                                     torch.full_like(self.age, TRACK_TIMEOUT_STEPS)), self.age))
        self.drift.masked_fill_(mv, 0.0)
        self.burst_left.masked_fill_(mask, 0)
        self.rate.masked_fill_(mv, 0.0)
        self.has_pair.masked_fill_(mask, False)
        self.cap_tick.masked_fill_(mask, 0)
        self.first_hit_step.copy_(torch.where(
            mask, torch.where(seen, self._st.bout_step.to(torch.int32), torch.full_like(self.first_hit_step, -1)),
            self.first_hit_step))
        ray0 = dist0.unsqueeze(-1) * torch.stack((torch.cos(yaw_me + beta0), torch.sin(yaw_me + beta0)), -1)
        self.est_w.copy_(torch.where(mv, torch.where(seen.unsqueeze(-1), p_me + ray0, p_me), self.est_w))
        p_hat = p_me - self.env.scene.env_origins[:, :2]   # the odometry starts at the true pose (drift 0 above)
        self.est_odom.copy_(torch.where(mv, torch.where(seen.unsqueeze(-1), p_hat + ray0, p_hat), self.est_odom))

    def step(self) -> None:
        """One control step: record the truth, maybe land a detection (v1 step, perception.py:102-120), then v2's
        bursts, closing speed, overlay estimate and first detection (module docstring)."""
        m = self.model
        n, dev = self.env.num_envs, self.env.device
        self.hist.copy_(torch.roll(self.hist, 1, dims=1))
        self.hist[:, 0] = self._truth()
        self.tick += 1
        self.age.add_(1).clamp_(max=TRACK_TIMEOUT_STEPS)
        frame = (self.tick + self.phase) % m.period == 0
        # v1's draws, in v1's order (lag, dropout, bearing noise, distance noise, drift), then the burst draws.
        lag = torch.randint(m.lag[0], m.lag[1] + 1, (n,), device=dev)
        u_drop = torch.rand(n, device=dev)
        nb = torch.randn(n, device=dev)
        nd = torch.randn(n, device=dev)
        drift_noise = torch.randn(n, 2, device=dev)
        u_burst = torch.rand(n, device=dev)
        burst_len = torch.randint(m.burst_steps[0], m.burst_steps[1] + 1, (n,), device=dev)

        seen = self.hist[self._rows, lag]  # what the frame captured `lag` steps ago; lag < history (CameraModel)
        beta_cam, dist, q_head = seen.unbind(-1)
        # the honest camera: nothing lands while the viewer is tipped over (its current gravity; no draw involved)
        hit = frame & in_view(beta_cam, dist) & (u_drop >= m.dropout) & self._upright()
        noisy_beta = wrap_to_pi(beta_cam + q_head + m.bearing_noise * nb)
        noisy_dist = (dist * (1.0 + m.dist_noise * nd)).clamp(0.0, CAM_MAX_RANGE_M)

        # Bursts: start outside a burst, block every hit while one runs.
        start = (self.burst_left == 0) & (u_burst < m.burst_p)
        self.burst_left.copy_(torch.where(start, burst_len, (self.burst_left - 1).clamp(min=0)))
        hit = hit & (self.burst_left == 0)

        # Closing speed between this detection and the held one (old beta/dist, before the update below): a pair
        # needs the held detection still valid and captured >= pair_min_ticks earlier (CameraModel.pair_min_ticks:
        # the start detection and a first frame 0-2 ticks later saw the same truth). dt is then the true capture
        # spacing; the clamp only keeps the unused rows of non-pairs finite.
        cap_new = self.tick - lag
        pair = hit & (self.age < TRACK_TIMEOUT_STEPS) & (cap_new - self.cap_tick >= m.pair_min_ticks)
        dt = (cap_new - self.cap_tick).clamp(min=1).to(self.rate.dtype) * CTRL_DT
        range_rate = ((noisy_dist - self.dist) / dt).clamp(-RANGE_RATE_CLIP_MPS, RANGE_RATE_CLIP_MPS)
        bearing_rate = (wrap_to_pi(noisy_beta - self.beta) / dt).clamp(-BEARING_RATE_CLIP_RPS, BEARING_RATE_CLIP_RPS)
        new_rate = torch.stack((range_rate, bearing_rate), dim=-1)
        self.rate.copy_(torch.where(pair.unsqueeze(-1), new_rate,
                                    torch.where(hit.unsqueeze(-1), torch.zeros_like(new_rate), self.rate)))
        self.has_pair.copy_(torch.where(hit, pair, self.has_pair))
        self.cap_tick.copy_(torch.where(hit, cap_new, self.cap_tick))

        # v1's update of the held detection and the odometry.
        self.beta.copy_(torch.where(hit, noisy_beta, self.beta))
        self.dist.copy_(torch.where(hit, noisy_dist, self.dist))
        self.age.masked_fill_(hit, 0)
        self.drift.add_(m.drift_step * drift_noise)

        # Overlay estimate (replay), its odometry-frame twin (the pilot's search) and the bout's first detection.
        p_me, yaw_me = self._pose()
        ang = yaw_me + noisy_beta
        ray = noisy_dist.unsqueeze(-1) * torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)
        self.est_w.copy_(torch.where(hit.unsqueeze(-1), p_me + ray, self.est_w))
        p_hat, _ = self.odom_pose()
        self.est_odom.copy_(torch.where(hit.unsqueeze(-1), p_hat + ray, self.est_odom))
        self.first_hit_step.copy_(torch.where(hit & (self.first_hit_step < 0), self._st.bout_step.to(torch.int32),
                                              self.first_hit_step))

    def track_valid(self) -> Tensor:
        """(n,) bool: a track is held (age < TRACK_TIMEOUT_STEPS)."""
        return self.age < TRACK_TIMEOUT_STEPS

    def observe(self) -> Tensor:
        """(n, PERCEPT_V2_DIM): v1's 8 columns (perception.py:122-136) then valid * has_pair * [range rate,
        bearing rate]. The odometry columns use the env-local position plus the drift."""
        valid = self.track_valid().to(self.beta.dtype)
        p_hat, yaw = self.odom_pose()
        to_centre = wrap_to_pi(torch.atan2(-p_hat[:, 1], -p_hat[:, 0]) - yaw)
        paired = valid * self.has_pair.to(valid.dtype)
        return torch.stack((
            valid,
            valid * torch.sin(self.beta),
            valid * torch.cos(self.beta),
            valid * self.dist,
            valid * self.age.to(valid.dtype) / TRACK_TIMEOUT_STEPS,
            p_hat.norm(dim=-1) / RING_RADIUS_M,
            torch.sin(to_centre),
            torch.cos(to_centre),
            paired * self.rate[:, 0],
            paired * self.rate[:, 1],
        ), dim=-1)


class PerceptV2:
    """Both ducks' sensors, stepped once per control step, with the pending-reset mask (module docstring)."""

    def __init__(self, env, model: CameraModel = CameraModel()):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("PerceptV2 created inside torch.inference_mode(): its buffers would be inference "
                               "tensors (plan ground rule 4). Create it with percept_v2(env) in a term's __init__.")
        self.env = env
        self.model = model
        self.views: Dict[str, _ViewV2] = {name: _ViewV2(env, name, model) for name in VIEWS}
        self._key = -1
        self.pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._pending_any = True  # Python flag: some env was marked since the last read (never a tensor read)

    def mark_reset(self, env_ids=None) -> None:
        """Mark envs as starting a new bout (None = all; an index tensor, list or slice). No host sync. The views
        reset them at the next observe()/view(), whatever the step key."""
        if env_ids is None:
            self.pending.fill_(True)
        else:
            self.pending[env_ids] = True
        self._pending_any = True

    def _advance(self) -> None:
        key = int(self.env.common_step_counter)
        if key != self._key:
            for view in self.views.values():
                view.step()
            self._key = key
        if self._pending_any:
            for view in self.views.values():
                view.reset(self.pending)
            self.pending.zero_()
            self._pending_any = False

    def observe(self, viewer: str, advance: bool = True) -> Tensor:
        """(n, PERCEPT_V2_DIM) for `viewer` ("robot" = the learner, "opponent"), after advancing. `advance=False`
        reads the views as they are: the opponent action term's read in process_actions, which runs BEFORE physics
        and must never step them. Its key normally equals the last read's (the learner's observation), but a
        counter that jumped between steps (runner.load restoring common_step_counter on a resume or in play,
        mjlab rl/runner.py:138-139) would otherwise step both views there and again after the forward."""
        if advance:
            self._advance()
        return self.views[viewer].observe()

    def view(self, viewer: str) -> _ViewV2:
        """The `viewer`'s _ViewV2 after advancing (for track_valid(), dist, est_w, first_hit_step ...)."""
        self._advance()
        return self.views[viewer]


def percept_v2(env, model: Optional[CameraModel] = None) -> PerceptV2:
    """`env._sumo_percept_v2`, created on the first call (outside inference mode: see the module docstring).
    `model` applies only to that first call."""
    obj = getattr(env, "_sumo_percept_v2", None)
    if obj is None:
        obj = PerceptV2(env, CameraModel() if model is None else model)
        env._sumo_percept_v2 = obj
    return obj


# >>> mjlab part <<<
# Everything below needs mjlab (Python >= 3.10). tests/v2/test_perception_v2.py executes the part above the marker
# on the laptop and imports the whole module on the server.

from mjlab.managers import ManagerTermBase  # noqa: E402


class PerceptV2Obs(ManagerTermBase):
    """Observation term (actor and critic groups): (n, PERCEPT_V2_DIM) for `viewer`.

    A class term so that the observation manager calls its `reset` (observation_manager.py:437, 239-245) at the
    obs-manager reset inside `_reset_idx` (manager_based_rl_env.py:557); the reset only marks the envs pending, and
    the percept resets them at its next read after the forward. The manager builds one instance per group
    (observation_manager.py:427-440 deep-copies each group's term cfg, and manager_base.py:138-139 instantiates a
    class term from it); they share the one PerceptV2 on the env."""

    def __init__(self, cfg, env):
        sumo_state_v2(env)  # the v2 state first (plan section 3: the first-creator trap)
        super().__init__(env)
        self._percept = percept_v2(env)

    def __call__(self, env, viewer: str = "robot") -> Tensor:
        out = self._percept.observe(viewer)
        assert out.shape == (env.num_envs, PERCEPT_V2_DIM), out.shape
        return out

    def reset(self, env_ids=None) -> None:
        self._percept.mark_reset(env_ids)
