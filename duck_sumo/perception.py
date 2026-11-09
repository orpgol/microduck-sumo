"""Opponent perception: the bout as the real duck could sense it, for either duck.

Both ways of making the learner aware of its opponent read this module: the brain (a high-level
policy that writes the 61-number policy's walk command) and the aware fighter (61 numbers plus these).
It hands over what the robot's own sensors could give, never the simulator's ground truth:

  opponent  the head camera's duck detector (npu-bringup.md): a detection every DETECT_PERIOD_STEPS
            (2 Hz, each env on its own phase), DETECT_LAG_STEPS old when it lands, only inside the
            camera's field of view (which turns with the head_yaw joint) and range, missed with
            DETECT_DROPOUT, bearing noise BEARING_NOISE_RAD, distance (from the box size) with
            DIST_NOISE_FRAC multiplicative noise. Between detections the last one is held and its age
            grows; after TRACK_TIMEOUT_STEPS without one the track is dropped. A bout starts with a
            detection when the opponent is in view (the camera saw it while the ducks were set down).
  ring      dead reckoning from the start mark: the true position plus a random-walk drift of
            ODOM_DRIFT_M_PER_SQRT_S (most ducks have no ToF; nothing sees the ring line).

`observe(env, viewer)` returns (n, PERCEPT_DIM):
  0 valid       1 while the opponent track is held, else 0 (and 1-4 are 0)
  1 sin, 2 cos  bearing of the opponent from the viewer's trunk heading (+ = left)
  3 distance    trunk to trunk, m, clipped to CAM_MAX_RANGE_M
  4 age         steps since the detection landed / TRACK_TIMEOUT_STEPS
  5 r / R       the viewer's dead-reckoned distance from the ring centre over RING_RADIUS_M
  6 sin, 7 cos  bearing of the ring centre from the viewer's trunk heading

One Percept object lives on the env (`env._sumo_percept`) and holds both viewers ("robot" sees
"opponent", "opponent" sees "robot"). It advances once per control step however many terms read it:
the learner's observation term at the end of a step and the opponent's action term at the start of
the next both see the same reading. An env whose episode_length_buf is 0 has just been reset (mjlab
resets before it computes observations), so its sensor memory starts over.
"""

from __future__ import annotations

import math

import torch

from duck_sumo.constants import (
    BEARING_NOISE_RAD,
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    CTRL_DT,
    DETECT_DROPOUT,
    DETECT_LAG_STEPS,
    DETECT_PERIOD_STEPS,
    DIST_NOISE_FRAC,
    ODOM_DRIFT_M_PER_SQRT_S,
    PERCEPT_DIM,
    RING_RADIUS_M,
    TRACK_TIMEOUT_STEPS,
)
from duck_sumo.pilot import bearing, wrap_to_pi, yaw_of

VIEWS = {"robot": "opponent", "opponent": "robot"}
_HISTORY = DETECT_LAG_STEPS[1] + 1
_HALF_FOV = math.radians(CAM_HFOV_DEG) / 2.0
_DRIFT_STEP_M = ODOM_DRIFT_M_PER_SQRT_S * math.sqrt(CTRL_DT)


class _View:
    """One duck's sensors: a short history of the true camera reading, the held detection, the drift."""

    def __init__(self, env, viewer: str):
        self.env = env
        self.me, self.other = env.scene[viewer], env.scene[VIEWS[viewer]]
        ids, _ = self.me.find_joints(".*head_yaw.*")
        self.head_yaw = ids[0]
        n, dev = env.num_envs, env.device
        self.hist = torch.zeros(n, _HISTORY, 3, device=dev)  # camera bearing, distance, head yaw
        self.phase = torch.randint(0, DETECT_PERIOD_STEPS, (n,), device=dev)
        self.tick = torch.zeros(n, dtype=torch.long, device=dev)
        self.beta = torch.zeros(n, device=dev)                # held detection, trunk frame
        self.dist = torch.zeros(n, device=dev)
        self.age = torch.full((n,), TRACK_TIMEOUT_STEPS, dtype=torch.long, device=dev)
        self.drift = torch.zeros(n, 2, device=dev)

    def _truth(self) -> torch.Tensor:
        """(n, 3): where the camera sees the other trunk (bearing in the camera frame), how far, head yaw."""
        me, other = self.me.data, self.other.data
        p_me, p_other = me.root_link_pos_w[:, :2], other.root_link_pos_w[:, :2]
        q_head = me.joint_pos[:, self.head_yaw]
        beta_cam = wrap_to_pi(bearing(p_me, yaw_of(me.root_link_quat_w), p_other) - q_head)
        return torch.stack((beta_cam, (p_other - p_me).norm(dim=-1), q_head), dim=-1)

    def reset(self, ids: torch.Tensor) -> None:
        """A new bout. The ducks are set down facing each other, so the camera has had the opponent in
        view before the start: the track begins with a fresh (noisy) detection when it is in view."""
        k, dev = len(ids), self.env.device
        truth = self._truth()[ids]
        self.hist[ids] = truth.unsqueeze(1)
        self.phase[ids] = torch.randint(0, DETECT_PERIOD_STEPS, (k,), device=dev)
        self.tick[ids] = 0
        beta_cam, dist, q_head = truth.unbind(-1)
        seen = (beta_cam.abs() < _HALF_FOV) & (dist < CAM_MAX_RANGE_M)
        self.beta[ids] = torch.where(
            seen, wrap_to_pi(beta_cam + q_head + BEARING_NOISE_RAD * torch.randn(k, device=dev)), 0.0)
        self.dist[ids] = torch.where(
            seen, (dist * (1.0 + DIST_NOISE_FRAC * torch.randn(k, device=dev))).clamp(0.0, CAM_MAX_RANGE_M), 0.0)
        self.age[ids] = torch.where(seen, 0, TRACK_TIMEOUT_STEPS)
        self.drift[ids] = 0.0

    def step(self) -> None:
        """One control step: record the truth, maybe land a detection, age the track, drift odometry."""
        n, dev = self.env.num_envs, self.env.device
        self.hist.copy_(torch.roll(self.hist, 1, dims=1))
        self.hist[:, 0] = self._truth()
        self.tick += 1
        self.age.add_(1).clamp_(max=TRACK_TIMEOUT_STEPS)
        frame = (self.tick + self.phase) % DETECT_PERIOD_STEPS == 0
        lag = torch.randint(DETECT_LAG_STEPS[0], DETECT_LAG_STEPS[1] + 1, (n,), device=dev)
        seen = self.hist[torch.arange(n, device=dev), lag]  # what the frame captured `lag` steps ago
        beta_cam, dist, q_head = seen.unbind(-1)
        hit = (frame & (beta_cam.abs() < _HALF_FOV) & (dist < CAM_MAX_RANGE_M)
               & (torch.rand(n, device=dev) >= DETECT_DROPOUT))
        noisy_beta = wrap_to_pi(beta_cam + q_head + BEARING_NOISE_RAD * torch.randn(n, device=dev))
        noisy_dist = (dist * (1.0 + DIST_NOISE_FRAC * torch.randn(n, device=dev))).clamp(0.0, CAM_MAX_RANGE_M)
        self.beta.copy_(torch.where(hit, noisy_beta, self.beta))
        self.dist.copy_(torch.where(hit, noisy_dist, self.dist))
        self.age.masked_fill_(hit, 0)
        self.drift += _DRIFT_STEP_M * torch.randn(n, 2, device=dev)

    def observe(self) -> torch.Tensor:
        me = self.me.data
        valid = (self.age < TRACK_TIMEOUT_STEPS).float()
        p_hat = me.root_link_pos_w[:, :2] - self.env.scene.env_origins[:, :2] + self.drift
        to_centre = wrap_to_pi(torch.atan2(-p_hat[:, 1], -p_hat[:, 0]) - yaw_of(me.root_link_quat_w))
        return torch.stack((
            valid,
            valid * torch.sin(self.beta),
            valid * torch.cos(self.beta),
            valid * self.dist,
            valid * self.age.float() / TRACK_TIMEOUT_STEPS,
            p_hat.norm(dim=-1) / RING_RADIUS_M,
            torch.sin(to_centre),
            torch.cos(to_centre),
        ), dim=-1)


class Percept:
    """Both ducks' sensors, advanced once per control step (see the module docstring)."""

    def __init__(self, env):
        self.env = env
        self.views = {name: _View(env, name) for name in VIEWS}
        self._key = None

    def _advance(self) -> None:
        env = self.env
        key = int(env.common_step_counter)
        fresh = (env.episode_length_buf == 0).nonzero().flatten()
        if key != self._key:
            for view in self.views.values():
                view.step()
            self._key = key
        if len(fresh):
            for view in self.views.values():
                view.reset(fresh)

    def observe(self, viewer: str) -> torch.Tensor:
        # No inference_mode() here: training steps the env under it and a viewer may not, so every
        # buffer is allocated normally and only ever written in place (allowed in both modes). Wrapping
        # this in inference mode made mjlab's lazily built entity-data views inference tensors when this
        # term was the first to read them (the brain's actor), and the first reset could not write them.
        self._advance()
        return self.views[viewer].observe()


def percept(env) -> Percept:
    """`env._sumo_percept`, created on the first call."""
    obj = getattr(env, "_sumo_percept", None)
    if obj is None:
        obj = Percept(env)
        env._sumo_percept = obj
    return obj


def opponent_percept(env, viewer: str = "robot") -> torch.Tensor:
    """Observation term: (n, PERCEPT_DIM) for `viewer` ("robot" = the learner, "opponent")."""
    out = percept(env).observe(viewer)
    assert out.shape[-1] == PERCEPT_DIM
    return out
