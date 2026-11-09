"""v2 reward terms: the fallen economics, the gamma-correct push, the yaw-free head terms and the in-view reward
(plan 5.2). WP9 wires them in make_sumo_v2_env_cfg (plan 5.15).

Why sumo-local ports instead of the installed helpers. microduck mdp.py's `_fallen_mask` (:552-569),
`fallen_state_penalty` (:649-689), `recovery_success` (:691-720), `action_rate_l2_fallen_scaled` (:793-811) and
the head-bias gate (`head_pose_bias_penalty`, :5432-5520) read `env.scene.terrain.env_origins`, which crashes with
the sumo's terrain=None (mjlab scene.py:103-108 serves `scene.env_origins` without a terrain), and they create lazy
`env._*` tensors on their first call, inside the rollout's torch.inference_mode (rsl_rl on_policy_runner.py:82),
where they become inference tensors (plan ground rule 4). Every term here reads `env.scene.env_origins` and
allocates its buffers in `__init__`, which runs at manager construction (mjlab manager_base.py:133-139).

Fallen economics (the attempt-tax lesson, mdp.py:799-806; VelStand's "learned to lie still", velstand cfg
:64-78): lying down must be strictly worse than standing, and trying to rise must cost no more than lying still.
  GatedTerm         wraps an inherited term: inner(env, **inner_params) * (fallen_scale while raw fallen, else 1),
                    and with camera_gate also * has_track * clamp((d_perceived - ENGAGE_D0_M) / ENGAGE_SPAN_M, 0, 1)
                    from the learner's camera view. fallen_scale 0 for the positive terms (no positive reward is
                    reachable lying down), FALLEN_PENALTY_SCALE (0.1) for the smoothness and impact penalties (a rise
                    is not taxed like a lunge; velstand cfg :298, :484-494). The camera gate takes linear tracking
                    pay away while looking away or searching, and fades it inside 0.15-0.40 m so PPO may leave the
                    pilot when close (critiques C2-4, C2-5)
  FallenTax         1 while armed: armed by raw fallen, released by raw up (tilt < 25 deg AND z > 0.09, no hold), the
                    hysteresis of fallen_state_penalty with release (mdp.py:649-689; velstand cfg :546-562), so a
                    crouch under the 40 deg gate is not a free rest. Weighted W_FALLEN_TAX (-0.5/s) from it 0
  (no recovery bounty: +10 per completed rise, mdp.py:691-720, is farmable by falling on purpose in a fight)
Raw fallen / raw up are the referee's masks (duck_sumo.v2.referee.raw_masks: VelStand's gates, velstand cfg :259,
:264-265, :276-277), computed from the current entity data.

PushPotentialV2: gamma-correct potential shaping F = gamma * Phi(s') - Phi(s), Phi = (r_opp - r_self) / scale,
with Phi(terminal) = 0 on every bout end (critique C2-3). Its discounted sum over any bout is exactly -Phi at the
bout's first step, so a void or a draw pays nothing for where the ducks ended; it only moves credit in time.

Head terms. The tug pins head_yaw through head_pose_tracking (tug env.py:1066-1069) and head_pose_bias
(:1083-1087) only (its `pose` term already excludes neck and head joints, tug env.py:567-573). The v2 ports drop
head_yaw from both, so no reward pins the head's yaw (spec 5: head free to turn); `opponent_in_view` is the only
head incentive, and `head_yaw_soft_limit` (weight 0 by default) is a knob for risk 7.

Where they run (mjlab 1.3.0): reward_manager.compute (manager_based_rl_env.py:433), after the terminations (:429,
so `env.reset_buf` and the referee's radii are this step's) and before any reset. The reward manager multiplies
by weight and step_dt and replaces NaN/Inf by 0 (reward_manager.py:125-127), and it SKIPS a term whose weight is
0.0 (reward_manager.py:122-124): a stateful term is not updated while its weight is 0 (the head bias's EMA until
its curriculum stage; the installed term behaves the same). Class terms get `reset(env_ids=...)` from the reward
reset in _reset_idx (reward_manager.py:112-113, manager_based_rl_env.py:563).

The camera reads. `opponent_in_view` takes the truth from current entity data through WP3's `camera_truth`.
GatedTerm's camera gate reads the learner's view buffers (`percept_v2(env).views["robot"]`: track_valid(),
dist) WITHOUT advancing the percept: at reward time the percept is still the one the last observation and the
pilot command used (plan section 4 step 5), and the first percept advance of a step belongs to the learner's
camera-pilot command after the forward (plan 5.5, section 4 step 8). Both imports of duck_sumo.v2.perception are
lazy, so this module imports without WP3's file and tests can stand in for it.

Layout of this file: the pure-torch math comes first (tests/v2/test_rewards_v2.py executes only the part above the
marker on the laptop's Python 3.9 + torch 2.5); the mjlab part follows its marker line. No host syncs on the step
path (masks and torch.where only, plan ground rule 5).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from duck_sumo.v2.constants import (
    CAM_HFOV_DEG,
    CAM_MAX_RANGE_M,
    ENGAGE_D0_M,
    ENGAGE_SPAN_M,
    FALLEN_GRAVITY_Z,
    HEAD_YAW_SOFT_LIMIT_RAD,
    NUM_STEPS_PER_ENV,
    PIN_CONTACT_GAP_STEPS,
    PUSH_SCALE_M,
    SETTLE_STEPS,
    V2_GAMMA,
)

Tensor = torch.Tensor

HALF_FOV_RAD = math.radians(CAM_HFOV_DEG) / 2.0
# The head_pose command is (n, 4) deltas from the default joint positions in the order [neck_pitch, head_pitch,
# head_yaw, head_roll] (microduck mdp.py:5357-5358). The yaw-free terms keep columns 0, 1, 3.
HEAD_CMD_COLS_NO_YAW = (0, 1, 3)
# microduck mdp.py:156's _NECK_JOINT_PATTERNS without head_yaw, in the command's column order.
NECK_PATTERNS_NO_YAW = (r".*neck_pitch.*", r".*head_pitch.*", r".*head_roll.*")
HEAD_YAW_PATTERN = r".*head_yaw.*"


# --- Fallen gate, camera gate, fallen tax ---------------------------------------------------------------------


def engagement(d_perceived: Tensor) -> Tensor:
    """(n,) in [0, 1]: clamp((d - ENGAGE_D0_M) / ENGAGE_SPAN_M, 0, 1), 0 at 0.15 m and closer, 1 from 0.40 m."""
    return ((d_perceived - ENGAGE_D0_M) / ENGAGE_SPAN_M).clamp(0.0, 1.0)


def gate_scale(raw_fallen: Tensor, fallen_scale: float, has_track: Optional[Tensor] = None,
               d_perceived: Optional[Tensor] = None) -> Tensor:
    """(n,) float multiplier of a gated term: fallen_scale where raw fallen, else 1; times, when the camera gate is
    on (has_track given), has_track * engagement(d_perceived)."""
    scale = torch.where(raw_fallen, fallen_scale, 1.0)
    if has_track is None:
        return scale
    return scale * has_track.float() * engagement(d_perceived)


def fallen_tax_step(armed: Tensor, raw_fallen: Tensor, raw_up: Tensor) -> None:
    """The tax's hysteresis, in place on `armed` (bool): armed |= raw_fallen; armed &= ~raw_up (mdp.py:686-687),
    without its episode_length_buf reset (FallenTax.reset does that here)."""
    armed.logical_or_(raw_fallen).logical_and_(~raw_up)


# --- Push potential -------------------------------------------------------------------------------------------


def potential(r_self: Tensor, r_opp: Tensor, scale: float = PUSH_SCALE_M) -> Tensor:
    """(n,) Phi = (r_opp - r_self) / scale: the opponent near the edge and oneself near the centre (v1's,
    referee.py:403)."""
    return (r_opp - r_self) / scale


def push_potential_step(prev: Tensor, phi: Tensor, done: Tensor, gamma: float, dt: float) -> Tensor:
    """(n,) F / dt with F = gamma * phi - prev, or F = -prev where `done` (Phi(terminal) = 0). `prev` holds last
    step's Phi, NaN right after a reset: the first step of a bout then uses prev = phi (the referee.py:404 NaN
    sentinel), so its F is (gamma - 1) * phi. `prev` takes phi in place. Over a bout of T steps with Phi_t measured
    at step t, sum_t gamma^(t-1) F_t telescopes to exactly -Phi_1. Divided by dt because the reward manager
    multiplies by step_dt (reward_manager.py:125)."""
    last = torch.where(torch.isnan(prev), phi, prev)
    out = torch.where(done, -last, gamma * phi - last) / dt
    prev.copy_(phi)
    return out


# --- Camera view, head ----------------------------------------------------------------------------------------


PUSH_EXPLORE_MAX_SPEED = 2.0            # m/s: a clip on the outward speed (VelStand pushes reach 0.5 m/s)


def push_explore_step(prev_r_opp: Tensor, r_opp: Tensor, contact_recent: Tensor, learner_up: Tensor, dt: float,
                      max_speed: float = PUSH_EXPLORE_MAX_SPEED) -> Tensor:
    """(n,) the round-3 arm-B exploration value (experiment SUMO_V2_X_PUSH_EXPLORE): the opponent's outward radial
    speed in m/s, clipped to [0, max_speed], on steps where the ducks touched recently and the learner is up; 0 on
    the first step after a reset (`prev_r_opp` NaN). Unlike the push potential nothing is paid back at the bout's
    end, so pushing the opponent outward is worth something even when no ring-out follows."""
    v = ((r_opp - prev_r_opp) / dt).nan_to_num(0.0).clamp(0.0, max_speed)
    return v * (contact_recent.bool() & learner_up.bool()).to(v.dtype)


def fade_factor(step: int, fade_its: int, steps_per_it: int = NUM_STEPS_PER_ENV) -> float:
    """1 at env step 0, falling linearly to 0 at iteration `fade_its` (env step fade_its x steps_per_it), then 0."""
    return max(0.0, 1.0 - float(step) / float(fade_its * steps_per_it))


def in_view_value(beta_cam: Tensor, dist: Tensor, live: Tensor, raw_fallen: Tensor, smooth: bool = True,
                  half_fov: float = HALF_FOV_RAD, max_range: float = CAM_MAX_RANGE_M) -> Tensor:
    """(n,) the in-view reward: clamp(1 - |beta_cam| / half_fov, 0, 1) (1 dead ahead, 0 at the edge of the field
    of view) when `smooth`, else 1 inside the field of view; times dist < max_range, live and not raw fallen.
    `beta_cam` is the opponent's bearing in the camera frame (the head yaw already subtracted, perception.py:82)."""
    if smooth:
        raw = (1.0 - beta_cam.abs() / half_fov).clamp(0.0, 1.0)
    else:
        raw = (beta_cam.abs() < half_fov).float()
    return raw * ((dist < max_range) & live & ~raw_fallen).float()


def head_error(joint_pos: Tensor, default_joint_pos: Tensor, command: Tensor, ids: Tensor, bl_ids: Tensor,
               bl_mask: Tensor, cmd_cols: Tensor) -> Tensor:
    """(n, k) neck/head tracking error, measured - default - command, over the joints `ids` and the command columns
    `cmd_cols` (the same k, in the same order). The measured angle reads through a passive backlash joint where the
    model has one (`bl_mask` 1, joint `bl_ids`), as microduck mdp.py:5384-5389 does; the sumo robot has none."""
    measured = joint_pos[:, ids] + joint_pos[:, bl_ids] * bl_mask
    return measured - default_joint_pos[:, ids] - command[:, cmd_cols]


def head_track_value(err: Tensor, std: float) -> Tensor:
    """(n,) mean over joints of exp(-(err / std)^2) (head_pose_tracking's per-joint Gaussian, mdp.py:5390-5395,
    without its optional fine_std blend, which the sumo cfg does not use)."""
    return torch.exp(-((err / std) ** 2)).mean(dim=-1)


def bias_ema_step(ema: Tensor, err: Tensor, gate: Tensor, alpha: float) -> Tensor:
    """(n,) head_pose_bias_penalty's value with an upright gate (mdp.py:5480-5520): the gated error feeds the EMA in
    place (ema = (1 - alpha) ema + alpha * err * gate), and the output -mean(|ema|) is gated too. While fallen the
    EMA sees 0 and decays, so arriving upright starts the bias clock near 0 (no reward wall at the end of a rise),
    and a fresh fall stops the charge at once."""
    ema.mul_(1.0 - alpha).add_(err * gate.unsqueeze(-1), alpha=alpha)
    return -ema.abs().mean(dim=-1) * gate


def soft_limit_value(q: Tensor, limit: float) -> Tensor:
    """(n,) relu(|q| - limit)^2."""
    return torch.relu(q.abs() - limit) ** 2


# >>> mjlab part <<<
# Everything below needs mjlab (Python >= 3.10). tests/v2/test_rewards_v2.py executes only the part above the marker
# on the laptop; its FakeEnv tests import the whole module where mjlab is installed.

import copy  # noqa: E402
import inspect  # noqa: E402
from typing import NamedTuple  # noqa: E402

from mjlab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg  # noqa: E402

from duck_sumo.v2.referee import raw_masks  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402


def _masks(env, entity: str = "robot", fallen_gravity_z: float = FALLEN_GRAVITY_Z) -> Tuple[Tensor, Tensor]:
    """(raw_fallen, raw_up) of `entity` from its current data, height above env.scene.env_origins."""
    data = env.scene[entity].data
    z = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return raw_masks(data.projected_gravity_b[:, 2], z, fallen_gravity_z)


def raw_fallen(env, entity: str = "robot") -> Tensor:
    """(n,) bool: (g_z > FALLEN_GRAVITY_Z) | (z < FALLEN_HEIGHT_M) for `entity` now (the referee's raw fallen)."""
    return _masks(env, entity)[0]


class _HeadJoints(NamedTuple):
    ids: Tensor        # (3,) long: neck_pitch, head_pitch, head_roll (entity joint indices)
    bl_ids: Tensor     # (3,) long: their passive backlash joints, 0 where none
    bl_mask: Tensor    # (3,) float: 1 where a backlash joint exists
    cmd_cols: Tensor   # (3,) long: HEAD_CMD_COLS_NO_YAW
    yaw: int           # head_yaw joint index


def _head_joints(env) -> _HeadJoints:
    """The learner's neck/head joint indices, resolved once per env and cached as `env._sumo_v2_head_joints`.

    Joints are matched among the servo (non-`passive_`) joints, as microduck mdp.py:5371 matches among the actuated
    ones (find_joints_by_actuator_names, mjlab entity.py:502-524), in NECK_PATTERNS_NO_YAW order. The tensors are
    made with inference mode switched off, so they are normal tensors even when a function term resolves them on
    its first call inside the rollout (plan ground rule 4); they are never written. HeadPoseBiasNoYaw.__init__
    resolves them at manager construction."""
    cached = getattr(env, "_sumo_v2_head_joints", None)
    if cached is not None:
        return cached
    asset = env.scene["robot"]
    names = list(asset.joint_names)
    servo = [n for n in names if not n.startswith("passive_")]
    _, neck = asset.find_joints(list(NECK_PATTERNS_NO_YAW), joint_subset=servo, preserve_order=True)
    _, yaw = asset.find_joints(HEAD_YAW_PATTERN, joint_subset=servo)
    index = {n: i for i, n in enumerate(names)}
    backlash = [index.get(f"passive_{n}_backlash") for n in neck]
    with torch.inference_mode(False):
        cached = _HeadJoints(
            ids=torch.tensor([index[n] for n in neck], dtype=torch.long, device=env.device),
            bl_ids=torch.tensor([0 if b is None else b for b in backlash], dtype=torch.long, device=env.device),
            bl_mask=torch.tensor([0.0 if b is None else 1.0 for b in backlash], device=env.device),
            cmd_cols=torch.tensor(HEAD_CMD_COLS_NO_YAW, dtype=torch.long, device=env.device),
            yaw=index[yaw[0]],
        )
    env._sumo_v2_head_joints = cached
    return cached


def _head_err(env, joints: _HeadJoints, command_name: str) -> Tensor:
    data = env.scene["robot"].data
    return head_error(data.joint_pos, data.default_joint_pos, env.command_manager.get_command(command_name),
                      joints.ids, joints.bl_ids, joints.bl_mask, joints.cmd_cols)


class GatedTerm(ManagerTermBase):
    """A reward term gated by the learner's raw fallen state, and optionally by its camera track (module docstring).

    Params: inner_func (a reward function, or a class term), inner_params (its params), fallen_scale (float),
    camera_gate (bool, default False). The GatedTerm keeps the inherited term's key and weight, so the
    reward_weight curriculum (microduck mdp.py:3584-3603) still finds `action_rate_l2` and writes this term's cfg
    weight, which is what the reward manager multiplies.

    The inner term is built here the way mjlab builds a top-level one (manager_base.py:133-139), on a deep copy of
    inner_params (the cfg's own stay untouched): SceneEntityCfg values are resolved against the scene, and a class
    inner_func is instantiated with a RewardTermCfg copy (func, this term's weight, the copied params). The reward
    manager only resolves top-level params, so without this a nested asset_cfg would stay unresolved. A class inner
    term gets reset() forwarded."""

    def __init__(self, cfg, env):
        self._st = sumo_state_v2(env)  # first (plan section 3)
        super().__init__(env)
        params = cfg.params
        inner_func = params["inner_func"]
        self._inner_params = copy.deepcopy(dict(params.get("inner_params") or {}))
        for value in self._inner_params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        if inspect.isclass(inner_func):
            inner_cfg = RewardTermCfg(func=inner_func, weight=cfg.weight, params=self._inner_params)
            self.inner = inner_func(cfg=inner_cfg, env=env)
        else:
            self.inner = inner_func
        self._percept_v2 = None
        if params.get("camera_gate", False):
            from duck_sumo.v2.perception import percept_v2  # lazy: WP3's module (module docstring)

            percept_v2(env)  # make sure it exists, outside inference mode (CameraPilotCommand normally made it)
            self._percept_v2 = percept_v2

    def __call__(self, env, inner_func, fallen_scale: float, inner_params: Optional[dict] = None,
                 camera_gate: bool = False) -> Tensor:
        del inner_func, inner_params, camera_gate  # resolved in __init__
        value = self.inner(env, **self._inner_params)
        fallen, _ = _masks(env)
        if self._percept_v2 is None:
            return value * gate_scale(fallen, fallen_scale)
        view = self._percept_v2(env).views["robot"]  # the view's buffers, not view(): no advance (module docstring)
        return value * gate_scale(fallen, fallen_scale, view.track_valid(), view.dist)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        reset = getattr(self.inner, "reset", None)
        if callable(reset):
            reset(env_ids=env_ids)


class FallenTax(ManagerTermBase):
    """(n,) 1.0 while the learner's fallen tax is armed, else 0 (weight W_FALLEN_TAX, negative). Armed by raw
    fallen, released by raw up, no hold (fallen_tax_step). The armed buffer is allocated here and cleared by reset,
    where the installed term clears it on episode_length_buf <= 1 (mdp.py:684-685). No params."""

    def __init__(self, cfg, env):
        del cfg
        self._st = sumo_state_v2(env)
        super().__init__(env)
        self.armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env) -> Tensor:
        fallen, up = _masks(env)
        fallen_tax_step(self.armed, fallen, up)
        return self.armed.float()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.armed[slice(None) if env_ids is None else env_ids] = False


class PushPotentialV2(ManagerTermBase):
    """(n,) gamma-correct push shaping, F / dt (push_potential_step) with Phi from the radii the referee measured
    this step (env._sumo.r_self / r_opp) and done = env.reset_buf (assigned at manager_based_rl_env.py:429, before
    the rewards). Params: scale (PUSH_SCALE_M), gamma (V2_GAMMA, the PPO discount). v1's PushPotential
    (referee.py:389-409) is untouched. Weighted W_PUSH with no ramp: a weight of 0 would skip the call
    (reward_manager.py:122-124) and leave a stale previous Phi."""

    def __init__(self, cfg, env):
        del cfg  # scale and gamma come with each call
        self._st = sumo_state_v2(env)
        super().__init__(env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)

    def __call__(self, env, scale: float = PUSH_SCALE_M, gamma: float = V2_GAMMA) -> Tensor:
        phi = potential(self._st.r_self, self._st.r_opp, scale)
        return push_potential_step(self._prev, phi, env.reset_buf, gamma, env.step_dt)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._prev[slice(None) if env_ids is None else env_ids] = float("nan")


class PushExplore(ManagerTermBase):
    """(n,) round-3 arm B (experiment SUMO_V2_X_PUSH_EXPLORE, Bansal et al. 2017's annealed exploration reward):
    push_explore_step on the radii the referee measured this step, recent contact = contact_ever and
    steps_since_contact <= PIN_CONTACT_GAP_STEPS (the pin rule's), learner up = its fallen latch clear, times
    fade_factor(env.common_step_counter, fade_its) (a Python int: no host sync). env.py adds it only when the switch
    is set, weighted by its coef; a weight of 0 would skip the call (reward_manager.py:122-124) and leave a stale
    previous radius."""

    def __init__(self, cfg, env):
        del cfg  # fade_its comes with each call
        self._st = sumo_state_v2(env)
        super().__init__(env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)

    def __call__(self, env, fade_its: int) -> Tensor:
        st = self._st
        recent = st.contact_ever.bool() & (st.steps_since_contact <= PIN_CONTACT_GAP_STEPS)
        value = push_explore_step(self._prev, st.r_opp, recent, ~st.fallen_self.bool(), env.step_dt)
        self._prev.copy_(st.r_opp)
        return value * fade_factor(env.common_step_counter, fade_its)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._prev[slice(None) if env_ids is None else env_ids] = float("nan")


def head_pose_tracking_no_yaw(env, command_name: str, std: float) -> Tensor:
    """(n,) in [0, 1]: microduck head_pose_tracking (mdp.py:5331-5410) over neck_pitch, head_pitch and head_roll
    only: mean of exp(-(err / std)^2), err = measured - default - command. head_yaw is dropped, so the head can turn
    toward the opponent at no cost. WP9 wraps it in GatedTerm(fallen_scale=0)."""
    return head_track_value(_head_err(env, _head_joints(env), command_name), std)


class HeadPoseBiasNoYaw(ManagerTermBase):
    """(n,) <= 0: microduck head_pose_bias_penalty (mdp.py:5432-5520) without head_yaw: the same EMA of the tracking
    error (time constant tau_s, alpha = min(1, step_dt / tau_s)) and sign, -mean(|EMA|), on neck_pitch, head_pitch
    and head_roll. Upright gate (velstand adds one, velstand cfg :427-437): the error feeding the EMA and the output
    are both multiplied by "not raw fallen", with the tilt threshold `gate_gravity_z` (default FALLEN_GRAVITY_Z, the
    40 deg of velstand's gate_tilt_zero_deg) and the height FALLEN_HEIGHT_M above env.scene.env_origins. That is a
    hard gate where velstand's is a smoothstep; it gates the same states as every other v2 fallen gate. The EMA is
    allocated here and zeroed by reset (the installed term zeroes it on episode_length_buf <= 1). Weight 0, ramped
    by its curriculum (HEAD_BIAS_STAGES)."""

    def __init__(self, cfg, env):
        del cfg
        self._st = sumo_state_v2(env)
        super().__init__(env)
        self._joints = _head_joints(env)  # resolved at construction, outside inference mode
        self._ema = torch.zeros(env.num_envs, len(HEAD_CMD_COLS_NO_YAW), device=env.device)

    def __call__(self, env, command_name: str, tau_s: float = 1.0,
                 gate_gravity_z: float = FALLEN_GRAVITY_Z) -> Tensor:
        err = _head_err(env, self._joints, command_name)
        fallen, _ = _masks(env, fallen_gravity_z=gate_gravity_z)
        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
        return bias_ema_step(self._ema, err, (~fallen).float(), alpha)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._ema[slice(None) if env_ids is None else env_ids] = 0.0


def opponent_in_view(env, smooth: bool = True) -> Tensor:
    """(n,) the keep-in-view reward (spec 5, weight W_IN_VIEW): in_view_value of the TRUE camera-frame bearing and
    gap (camera_truth(env, "robot"), WP3's v2/perception.py: the perception.py:77-83 math, so the field of view
    turns with head_yaw), times live (the referee's bout_step > SETTLE_STEPS) and not raw fallen."""
    from duck_sumo.v2.perception import camera_truth  # lazy: WP3's module (a sys.modules hit after the first call)

    beta_cam, dist = camera_truth(env, "robot")
    live = sumo_state_v2(env).bout_step > SETTLE_STEPS
    return in_view_value(beta_cam, dist, live, raw_fallen(env), smooth)


def head_yaw_soft_limit(env, limit_rad: float = HEAD_YAW_SOFT_LIMIT_RAD) -> Tensor:
    """(n,) relu(|q_head_yaw| - limit_rad)^2 on the learner (weight W_HEAD_YAW_LIMIT, 0 by default: a knob for
    plan risk 7, the head parked far to one side)."""
    q = env.scene["robot"].data.joint_pos[:, _head_joints(env).yaw]
    return soft_limit_value(q, limit_rad)
