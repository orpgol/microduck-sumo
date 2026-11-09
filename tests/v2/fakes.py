"""Fakes for Duck Sumo v2's CPU unit tests: a FakeEnv shaped like mjlab 1.3.0's ManagerBasedRlEnv, without mjlab.

Plain torch, Python 3.9 + torch 2.5 safe, so it runs on the laptop and on the server alike (plan section 9.1).
Import it from a test file in tests/v2 (pytest's default "prepend" import mode puts tests/v2 on sys.path; under
`python -I` nothing else does, so insert both paths yourself):

    HERE = Path(__file__).resolve().parent
    for p in (str(HERE.parents[1]), str(HERE)):     # repo root (duck_sumo), tests/v2 (fakes)
        if p not in sys.path:
            sys.path.insert(0, p)
    from fakes import FakeEnv

What it provides (names and call conventions are mjlab's, cited below):
- FakeEnv(n): num_envs, device, physics_dt, step_dt (CTRL_DT), max_episode_length (EPISODE_STEPS),
  episode_length_buf, common_step_counter, reset_buf / reset_terminated / reset_time_outs, reward_buf, obs_buf,
  extras, cfg (a SimpleNamespace), sim (sim.data.qpos / qvel), scene and the managers below.
- scene: entities "robot" and "opponent" (FakeEntity: data.root_link_pos_w / quat_w / lin_vel_w / lin_vel_b /
  ang_vel_w / ang_vel_b / projected_gravity_b, joint_pos / joint_vel / default_joint_pos, joint_names,
  find_joints, write_root_link_pose_to_sim, write_root_link_velocity_to_sim, write_root_state_to_sim,
  write_joint_state_to_sim), contact sensors "duck_contact", "learner_body_ground", "opp_body_ground"
  (FakeContactSensor: data.found), scene.env_origins, scene.terrain = None (as in the sumo, so a term that
  reads env.scene.terrain.env_origins fails here as it does in the real env, plan 5.2).
- managers with mjlab's call conventions: action_manager (a real `action` buffer whose identity never changes,
  history shift then routing exactly as mjlab action_manager.py:113-116, 152-174), command_manager (get_term,
  get_command, compute(dt), reset), observation_manager, reward_manager, termination_manager, event_manager,
  recorder_manager. Function terms are called `func(env, **params)` (event terms `func(env, env_ids,
  **params)`); class terms are objects with `__call__` of the same shape and an optional `reset(env_ids=...)`.
- step() and reset() in mjlab's order (manager_based_rl_env.py:372-470, _reset_idx :543-581), steps with no
  reset anywhere included; every phase is appended to `env.trace` so a test can assert the order.
- helpers: set_pose (env-local xy, yaw, z, tilt), set_velocity, set_joint_pos, set_contact, local_xy, face_off,
  run, randomize_episode_length, ids.

Positions are WORLD positions (env origin + local), as in mjlab: the default origins sit on a 2 m grid (the sumo
cfg's env_spacing), so a term that forgets `env.scene.env_origins` gives wrong radii here. Use the helpers, which
take env-local coordinates, or `spacing=0.0` for origins at 0. Nothing here host-syncs except the step loop's
own `reset_buf.nonzero()` (which mjlab does too, manager_based_rl_env.py:437).
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from duck_sumo.v2.constants import CTRL_DT, EPISODE_STEPS, SPAWN_Z_RANGE_M, START_SEP_M  # noqa: E402

Tensor = torch.Tensor
EnvIds = Union[Tensor, slice, Sequence[int], None]

# The microduck's 14 actuated joints in model order (mjlab_microduck get_standup_spec(), checked on the server),
# and HOME (the entity cfg's init_state joint_pos, tests/v2/golden/v1_cfgs.json).
JOINT_NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
               "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
               "right_knee", "right_ankle")
HOME_JOINT_POS = (0.0, -0.0873, -0.4579, -0.0049, 0.453, 0.3491, 0.3491, 0.0, 0.0,
                  0.0, 0.0873, 0.4579, 0.0049, -0.453)
NUM_JOINTS = len(JOINT_NAMES)
HEAD_YAW_INDEX = JOINT_NAMES.index("head_yaw")
FREE_NQ, FREE_NV = 7, 6  # free joint: pos(3) + quat wxyz(4); lin vel world(3) + ang vel body(3)
ENTITIES = ("robot", "opponent")
CONTACT_SENSORS = ("duck_contact", "learner_body_ground", "opp_body_ground")
ACTION_DIMS = (("joint_pos", NUM_JOINTS), ("opponent", 0))
DEFAULT_Z = sum(SPAWN_Z_RANGE_M) / 2.0  # 0.125 m, the middle of the spawn height range


# --- Quaternions (wxyz), pure torch -----------------------------------------------------------------------


def quat_from_euler(yaw: Tensor, pitch: Optional[Tensor] = None, roll: Optional[Tensor] = None) -> Tensor:
    """(..., 4) wxyz of R = Rz(yaw) Ry(pitch) Rx(roll). With pitch t, projected gravity is (sin t, 0, -cos t)."""
    yaw = torch.as_tensor(yaw, dtype=torch.float32)
    pitch = torch.zeros_like(yaw) if pitch is None else torch.as_tensor(pitch, dtype=torch.float32)
    roll = torch.zeros_like(yaw) if roll is None else torch.as_tensor(roll, dtype=torch.float32)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    return torch.stack((cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                        cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr), dim=-1)


def quat_apply(q: Tensor, v: Tensor) -> Tensor:
    """Rotate v (..., 3) by the unit quaternion q (..., 4) wxyz (body -> world)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_apply_inverse(q: Tensor, v: Tensor) -> Tensor:
    """Rotate v by the inverse of q (world -> body)."""
    return quat_apply(torch.cat((q[..., :1], -q[..., 1:]), dim=-1), v)


def pitch_of(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))


def yaw_of(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def ids(*env_ids: int, device="cpu") -> Tensor:
    """A long tensor of env ids, as mjlab passes them to resets."""
    return torch.tensor(env_ids, dtype=torch.long, device=device)


def _index(env_ids: EnvIds):
    if env_ids is None:
        return slice(None)
    if isinstance(env_ids, slice):
        return env_ids
    return torch.as_tensor(env_ids, dtype=torch.long)


def _call_reset(term, env_ids) -> None:
    """A class term's reset(env_ids=...), as mjlab's managers call it; plain functions have none."""
    reset = getattr(term, "reset", None)
    if callable(reset):
        reset(env_ids=env_ids)


# --- Scene ------------------------------------------------------------------------------------------------------


class FakeEntityData:
    """The EntityData fields the sumo terms read, as (n, ...) float32 tensors (mjlab entity/data.py names)."""

    def __init__(self, n: int, device, num_joints: int = NUM_JOINTS):
        z3 = lambda: torch.zeros(n, 3, device=device)  # noqa: E731
        self.root_link_pos_w = z3()
        self.root_link_quat_w = torch.zeros(n, 4, device=device)
        self.root_link_quat_w[:, 0] = 1.0
        self.root_link_lin_vel_w = z3()
        self.root_link_lin_vel_b = z3()
        self.root_link_ang_vel_w = z3()
        self.root_link_ang_vel_b = z3()
        self.projected_gravity_b = z3()
        self.projected_gravity_b[:, 2] = -1.0
        home = torch.tensor(HOME_JOINT_POS[:num_joints], device=device)
        self.default_joint_pos = home.repeat(n, 1)
        self.default_joint_vel = torch.zeros(n, num_joints, device=device)
        self.joint_pos = self.default_joint_pos.clone()
        self.joint_vel = torch.zeros(n, num_joints, device=device)

    @property
    def root_link_pose_w(self) -> Tensor:
        return torch.cat((self.root_link_pos_w, self.root_link_quat_w), dim=-1)

    def refresh_derived(self, rows=slice(None)) -> None:
        """Gravity and the other-frame velocities from the quaternion (what mjlab's forward pass refreshes)."""
        q = self.root_link_quat_w[rows]
        g = torch.tensor([0.0, 0.0, -1.0], device=q.device).expand(q.shape[0], 3)
        self.projected_gravity_b[rows] = quat_apply_inverse(q, g)
        self.root_link_lin_vel_b[rows] = quat_apply_inverse(q, self.root_link_lin_vel_w[rows])
        self.root_link_ang_vel_w[rows] = quat_apply(q, self.root_link_ang_vel_b[rows])


class FakeEntity:
    """A duck: `data` plus the Entity methods the sumo terms call (mjlab entity/entity.py:404-500, 854-930)."""

    def __init__(self, name: str, n: int, device, joint_names: Sequence[str] = JOINT_NAMES):
        self.name = name
        self.num_envs = n
        self.device = device
        self.joint_names = tuple(joint_names)
        self.data = FakeEntityData(n, device, len(self.joint_names))
        self.is_fixed_base = False

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def find_joints(self, name_keys: Union[str, Sequence[str]], joint_subset: Optional[Sequence[str]] = None,
                    preserve_order: bool = False) -> Tuple[List[int], List[str]]:
        """mjlab's resolve_matching_names: regex full matches, natural order unless preserve_order; a key that
        matches nothing raises."""
        keys = [name_keys] if isinstance(name_keys, str) else list(name_keys)
        names = list(self.joint_names if joint_subset is None else joint_subset)
        hits = {k: [i for i, nm in enumerate(names) if re.fullmatch(k, nm)] for k in keys}
        for k, found in hits.items():
            if not found:
                raise ValueError(f"no joint matches {k!r} in {names}")
        if preserve_order:
            order = [i for k in keys for i in hits[k]]
        else:
            order = sorted({i for found in hits.values() for i in found})
        return order, [names[i] for i in order]

    # Writes go straight into data (no one-substep staleness; mjlab's caveat, manager_based_rl_env.py:399-403).
    def write_root_link_pose_to_sim(self, root_pose: Tensor, env_ids: EnvIds = None) -> None:
        rows = _index(env_ids)
        self.data.root_link_pos_w[rows] = root_pose[..., :3].to(self.data.root_link_pos_w)
        self.data.root_link_quat_w[rows] = root_pose[..., 3:7].to(self.data.root_link_quat_w)
        self.data.refresh_derived(rows)

    def write_root_link_velocity_to_sim(self, root_velocity: Tensor, env_ids: EnvIds = None) -> None:
        """(k, 6): linear and angular velocity, both world frame (entity.py:885-896)."""
        rows = _index(env_ids)
        q = self.data.root_link_quat_w[rows]
        self.data.root_link_lin_vel_w[rows] = root_velocity[..., :3].to(q)
        self.data.root_link_ang_vel_b[rows] = quat_apply_inverse(q, root_velocity[..., 3:6].to(q))
        self.data.refresh_derived(rows)

    def write_root_state_to_sim(self, root_state: Tensor, env_ids: EnvIds = None) -> None:
        self.write_root_link_pose_to_sim(root_state[..., :7], env_ids)
        self.write_root_link_velocity_to_sim(root_state[..., 7:13], env_ids)

    def write_joint_state_to_sim(self, position: Tensor, velocity: Tensor, joint_ids=None,
                                 env_ids: EnvIds = None) -> None:
        rows = _index(env_ids)
        cols = slice(None) if joint_ids is None else torch.as_tensor(joint_ids, dtype=torch.long)
        if isinstance(rows, slice) or isinstance(cols, slice):
            self.data.joint_pos[rows, cols] = position.to(self.data.joint_pos)
            self.data.joint_vel[rows, cols] = velocity.to(self.data.joint_vel)
        else:
            self.data.joint_pos[rows[:, None], cols] = position.to(self.data.joint_pos)
            self.data.joint_vel[rows[:, None], cols] = velocity.to(self.data.joint_vel)


class FakeContactSensor:
    """A contact sensor with `data.found` (n, num_slots) int32, as the sumo's reduce="none" sensors give it
    (duck_sumo/referee.py:162 reads `(found > 0).any(-1)`)."""

    def __init__(self, name: str, n: int, device, num_slots: int = 1):
        self.name = name
        self.data = SimpleNamespace(found=torch.zeros(n, num_slots, dtype=torch.int32, device=device))

    def set(self, touch, env_ids: EnvIds = None) -> None:
        """`touch`: one bool for every selected env, or a (k,) bool tensor."""
        found, rows = self.data.found, _index(env_ids)
        value = torch.as_tensor(touch, device=found.device).to(torch.int32)
        found[rows] = value.reshape(-1, 1).expand(found[rows].shape) if value.dim() else value


class FakeScene:
    """`env.scene`: entities and sensors by name (scene["robot"], scene["duck_contact"]), env_origins."""

    def __init__(self, n: int, device, spacing: float, entities: Sequence[str], sensors: Sequence[str]):
        self.num_envs = n
        self.device = device
        self.terrain = None
        self.entities: Dict[str, FakeEntity] = {name: FakeEntity(name, n, device) for name in entities}
        self.sensors: Dict[str, FakeContactSensor] = {name: FakeContactSensor(name, n, device) for name in sensors}
        rows = max(1, math.ceil(math.sqrt(n)))
        i = torch.arange(n, device=device)
        origins = torch.stack(((i // rows).float(), (i % rows).float(), torch.zeros(n, device=device)), -1)
        origins[:, :2] -= origins[:, :2].mean(0)
        self.env_origins = origins * spacing

    def __getitem__(self, name: str):
        if name in self.entities:
            return self.entities[name]
        if name in self.sensors:
            return self.sensors[name]
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return name in self.entities or name in self.sensors

    def reset(self, env_ids: EnvIds = None) -> None:
        del env_ids


class FakeSimData:
    """`env.sim.data`: qpos (n, 21 per duck: pos, quat wxyz, 14 joints) and qvel (n, 20 per duck: world linear,
    body angular, 14 joints), in scene entity order ("robot" first: qpos 0:21, as in the sumo model). Each is a
    persistent buffer refreshed from the entities on every read, after the physics callback and after resets."""

    def __init__(self, scene: FakeScene):
        self._scene = scene
        n, dev = scene.num_envs, scene.device
        per_q = FREE_NQ + NUM_JOINTS
        per_v = FREE_NV + NUM_JOINTS
        self._qpos = torch.zeros(n, per_q * len(scene.entities), device=dev)
        self._qvel = torch.zeros(n, per_v * len(scene.entities), device=dev)

    def sync(self) -> None:
        q, v = [], []
        for ent in self._scene.entities.values():
            d = ent.data
            q += [d.root_link_pos_w, d.root_link_quat_w, d.joint_pos]
            v += [d.root_link_lin_vel_w, d.root_link_ang_vel_b, d.joint_vel]
        self._qpos.copy_(torch.cat(q, dim=-1))
        self._qvel.copy_(torch.cat(v, dim=-1))

    @property
    def qpos(self) -> Tensor:
        self.sync()
        return self._qpos

    @property
    def qvel(self) -> Tensor:
        self.sync()
        return self._qvel


class FakeSim:
    def __init__(self, scene: FakeScene):
        self.data = FakeSimData(scene)
        self.forward_calls = 0

    def forward(self) -> None:
        self.forward_calls += 1
        self.data.sync()

    def reset(self, env_ids: EnvIds = None) -> None:
        del env_ids


# --- Managers -----------------------------------------------------------------------------------------------


class _NullActionTerm:
    """A placeholder action term: keeps the last actions it was given (the opponent's is 0 wide)."""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim
        self.raw_actions = None

    def process_actions(self, actions: Tensor) -> None:
        self.raw_actions = actions

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids=None) -> None:
        del env_ids


class FakeActionManager:
    """mjlab's ActionManager (action_manager.py:71-180): `action`, `prev_action`, `prev_prev_action` return the
    buffers themselves, so their identity never changes; process_action shifts the history, copies the raw action,
    then routes each term its slice OF THE INPUT action. Term slots and widths are fixed at construction
    (`action_dims`); `set_term` swaps in a real term of the same width."""

    def __init__(self, env: "FakeEnv", action_dims: Sequence[Tuple[str, int]]):
        self._env = env
        self._term_names: List[str] = [name for name, _ in action_dims]
        self._terms: Dict[str, object] = {name: _NullActionTerm(dim) for name, dim in action_dims}
        total = sum(dim for _, dim in action_dims)
        self._action = torch.zeros(env.num_envs, total, device=env.device)
        self._prev_action = torch.zeros_like(self._action)
        self._prev_prev_action = torch.zeros_like(self._action)

    @property
    def total_action_dim(self) -> int:
        return sum(self.action_term_dim)

    @property
    def action_term_dim(self) -> List[int]:
        return [int(t.action_dim) for t in self._terms.values()]

    @property
    def action(self) -> Tensor:
        return self._action

    @property
    def prev_action(self) -> Tensor:
        return self._prev_action

    @property
    def prev_prev_action(self) -> Tensor:
        return self._prev_prev_action

    @property
    def active_terms(self) -> List[str]:
        return self._term_names

    def get_term(self, name: str):
        return self._terms[name]

    def set_term(self, name: str, term) -> None:
        old = self._terms[name]
        if int(getattr(term, "action_dim", old.action_dim)) != int(old.action_dim):
            raise ValueError(f"action term {name!r} must be {old.action_dim} wide, got {term.action_dim}")
        self._terms[name] = term

    def term_slice(self, name: str) -> slice:
        start = 0
        for nm, term in self._terms.items():
            if nm == name:
                return slice(start, start + int(term.action_dim))
            start += int(term.action_dim)
        raise KeyError(name)

    def process_action(self, action: Tensor) -> None:
        if action.shape[1] != self.total_action_dim:
            raise ValueError(f"Invalid action shape, expected: {self.total_action_dim}, received: {action.shape[1]}.")
        self._prev_prev_action[:] = self._prev_action
        self._prev_action[:] = self._action
        self._action[:] = action.to(self._action.device)
        idx = 0
        for name, term in self._terms.items():
            self._env.trace.append(f"process_action:{name}")
            dim = int(term.action_dim)
            term.process_actions(action[:, idx:idx + dim])
            idx += dim

    def apply_action(self) -> None:
        for term in self._terms.values():
            apply = getattr(term, "apply_actions", None)
            if apply is not None:
                apply()

    def reset(self, env_ids: EnvIds = None) -> dict:
        rows = _index(env_ids)
        self._prev_action[rows] = 0.0
        self._prev_prev_action[rows] = 0.0
        self._action[rows] = 0.0
        for name, term in self._terms.items():
            self._env.trace.append(f"reset:actions:{name}")
            _call_reset(term, env_ids)
        return {}


class FakeCommandTerm:
    """A command term with mjlab's flow (command_manager.py:99-123): reset -> _resample(env_ids);
    compute(dt) -> time_left -= dt, resample the expired, then _update_command(). Subclass and override
    `_resample_command` / `_update_command`, or use as is (a zero command of width `dim`)."""

    def __init__(self, env: "FakeEnv", dim: int, resampling_time_range: Tuple[float, float] = (1e9, 1e9)):
        self._env = env
        self.num_envs, self.device = env.num_envs, env.device
        self.resampling_time_range = resampling_time_range
        self.time_left = torch.zeros(self.num_envs, device=self.device)
        self.command_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._command = torch.zeros(self.num_envs, dim, device=self.device)

    @property
    def command(self) -> Tensor:
        return self._command

    def reset(self, env_ids: EnvIds = None) -> dict:
        rows = torch.arange(self.num_envs, device=self.device) if env_ids is None else _index(env_ids)
        self.command_counter[rows] = 0
        self._resample(rows)
        return {}

    def compute(self, dt: float) -> None:
        self.time_left -= dt
        expired = (self.time_left <= 0.0).nonzero().flatten()
        if len(expired) > 0:
            self._resample(expired)
        self._update_command()

    def _resample(self, env_ids: Tensor) -> None:
        if len(env_ids) != 0:
            self.time_left[env_ids] = self.time_left[env_ids].uniform_(*self.resampling_time_range)
            self._resample_command(env_ids)
            self.command_counter[env_ids] += 1

    def _resample_command(self, env_ids: Tensor) -> None:
        self._command[env_ids] = 0.0

    def _update_command(self) -> None:
        pass


class FakeCommandManager:
    """get_term / get_command / compute(dt) / reset in term order (command_manager.py:241-257)."""

    def __init__(self, env: "FakeEnv"):
        self._env = env
        self._terms: Dict[str, object] = {}

    @property
    def active_terms(self) -> List[str]:
        return list(self._terms)

    def add_term(self, name: str, term) -> None:
        self._terms[name] = term

    def get_term(self, name: str):
        return self._terms[name]

    def get_command(self, name: str) -> Tensor:
        return self._terms[name].command

    def compute(self, dt: float) -> None:
        for name, term in self._terms.items():
            self._env.trace.append(f"command:{name}")
            compute = getattr(term, "compute", None)
            if compute is not None:
                compute(dt)

    def reset(self, env_ids: EnvIds = None) -> dict:
        for name, term in self._terms.items():
            self._env.trace.append(f"reset:commands:{name}")
            _call_reset(term, env_ids)
        return {}


class FakeTermManager:
    """An ordered term manager with mjlab's call shapes. `kind` is one of:
      "observations"  compute() -> {group: cat of term outputs}; terms called term(env, **params)
      "rewards"       compute(dt) -> sum(weight * value) * dt (scale_rewards_by_dt, the sumo cfg's True)
      "terminations"  compute() -> terminated | time_outs; a term with time_out=True counts as a time-out
      "events"        apply_reset(env_ids) calls term(env, env_ids, **params) (mode "reset")
    reset(env_ids) calls `reset(env_ids=...)` on class terms, in term order. `last[name]` keeps each term's
    latest output."""

    def __init__(self, env: "FakeEnv", kind: str):
        self._env = env
        self.kind = kind
        self._terms: Dict[str, Tuple[Callable, dict, dict]] = {}
        self.last: Dict[str, Tensor] = {}

    @property
    def active_terms(self) -> List[str]:
        return list(self._terms)

    def add(self, name: str, term, *, weight: float = 1.0, time_out: bool = False, group: str = "actor",
            **params) -> None:
        self._terms[name] = (term, params, {"weight": weight, "time_out": time_out, "group": group})

    def get_term(self, name: str):
        return self._terms[name][0]

    def remove(self, name: str) -> None:
        del self._terms[name]

    def sizing_call(self) -> None:
        """The observation manager's construction-time call of every term (observation_manager.py:440)."""
        for name, (term, params, _) in self._terms.items():
            self.last[name] = term(self._env, **params)

    def compute(self, dt: Optional[float] = None):
        env = self._env
        if self.kind == "observations":
            groups: Dict[str, List[Tensor]] = {}
            for name, (term, params, opts) in self._terms.items():
                env.trace.append(f"observation:{name}")
                out = term(env, **params)
                self.last[name] = out
                groups.setdefault(opts["group"], []).append(out.reshape(env.num_envs, -1).float())
            return {g: torch.cat(v, dim=-1) for g, v in groups.items()}
        if self.kind == "rewards":
            total = torch.zeros(env.num_envs, device=env.device)
            for name, (term, params, opts) in self._terms.items():
                env.trace.append(f"reward:{name}")
                out = term(env, **params)
                self.last[name] = out
                total = total + opts["weight"] * out.float() * (env.step_dt if dt is None else dt)
            return total
        if self.kind == "terminations":
            terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            time_outs = torch.zeros_like(terminated)
            for name, (term, params, opts) in self._terms.items():
                env.trace.append(f"termination:{name}")
                out = term(env, **params)
                self.last[name] = out
                if opts["time_out"]:
                    time_outs |= out.bool()
                else:
                    terminated |= out.bool()
            self.terminated, self.time_outs = terminated, time_outs
            return terminated | time_outs
        raise ValueError(f"compute() is not defined for {self.kind}")

    def apply_reset(self, env_ids: Tensor) -> None:
        for name, (term, params, _) in self._terms.items():
            self._env.trace.append(f"event:{name}")
            term(self._env, env_ids, **params)

    def reset(self, env_ids: EnvIds = None) -> dict:
        for name, (term, _, _) in self._terms.items():
            self._env.trace.append(f"reset:{self.kind}:{name}")
            _call_reset(term, env_ids)
        return {}


class FakeRecorderManager:
    """Recorder terms (objects with record_pre_reset(env_ids), record_post_reset(env_ids), record_post_step()),
    called in mjlab's places (manager_based_rl_env.py:439, 460, 464)."""

    def __init__(self, env: "FakeEnv"):
        self._env = env
        self._terms: Dict[str, object] = {}

    def add(self, name: str, term) -> None:
        self._terms[name] = term

    def get_term(self, name: str):
        return self._terms[name]

    def _each(self, method: str, *args) -> None:
        for name, term in self._terms.items():
            self._env.trace.append(f"{method}:{name}")
            fn = getattr(term, method, None)
            if fn is not None:
                fn(*args)

    def record_pre_reset(self, env_ids: Tensor) -> None:
        self._each("record_pre_reset", env_ids)

    def record_post_reset(self, env_ids: Tensor) -> None:
        self._each("record_post_reset", env_ids)

    def record_post_step(self) -> None:
        self._each("record_post_step")


# --- The env -------------------------------------------------------------------------------------------------


class FakeEnv:
    """A sumo-shaped ManagerBasedRlEnv stand-in (module docstring). No `_sumo` attribute until a term calls
    sumo_state_v2(env), as on the real env."""

    def __init__(self, n: int = 4, device="cpu", *, spacing: float = 2.0,
                 max_episode_length: int = EPISODE_STEPS, step_dt: float = CTRL_DT,
                 entities: Sequence[str] = ENTITIES, sensors: Sequence[str] = CONTACT_SENSORS,
                 action_dims: Sequence[Tuple[str, int]] = ACTION_DIMS, auto_time_out: bool = True):
        self.num_envs = n
        self.device = torch.device(device)
        self.physics_dt = step_dt / 4
        self.step_dt = step_dt
        self.max_episode_length = max_episode_length
        self.max_episode_length_s = max_episode_length * step_dt
        self.auto_time_out = auto_time_out
        self.cfg = SimpleNamespace(decimation=4, episode_length_s=self.max_episode_length_s, auto_reset=True,
                                   scale_rewards_by_dt=True, is_finite_horizon=True)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=self.device)
        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.reset_buf = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.reset_terminated = torch.zeros_like(self.reset_buf)
        self.reset_time_outs = torch.zeros_like(self.reset_buf)
        self.reward_buf = torch.zeros(n, device=self.device)
        self.obs_buf: dict = {}
        self.extras: dict = {"log": {}}
        self.trace: List[str] = []

        self.scene = FakeScene(n, self.device, spacing, entities, sensors)
        self.sim = FakeSim(self.scene)
        self.action_manager = FakeActionManager(self, action_dims)
        self.command_manager = FakeCommandManager(self)
        self.observation_manager = FakeTermManager(self, "observations")
        self.reward_manager = FakeTermManager(self, "rewards")
        self.termination_manager = FakeTermManager(self, "terminations")
        self.event_manager = FakeTermManager(self, "events")
        self.recorder_manager = FakeRecorderManager(self)
        if "robot" in self.scene.entities and "opponent" in self.scene.entities:
            self.face_off()

    # --- mjlab's step and reset ---------------------------------------------------------------------

    def step(self, action: Optional[Tensor] = None, physics: Optional[Callable[["FakeEnv"], None]] = None,
             terminate: Optional[Tensor] = None):
        """One control step in mjlab's order (manager_based_rl_env.py:372-470). `physics(env)` runs where the
        4 substeps would (move the ducks there); `terminate` (n,) bool forces terminations, as a term would.
        Returns (obs_buf, reward_buf, terminated, time_outs, extras)."""
        n = self.num_envs
        self.trace.append("step")
        if action is None:
            action = torch.zeros(n, self.action_manager.total_action_dim, device=self.device)
        self.action_manager.process_action(action)
        for _ in range(int(self.cfg.decimation)):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
        if physics is not None:
            self.trace.append("physics")
            physics(self)
        self.sim.data.sync()

        self.episode_length_buf += 1
        self.common_step_counter += 1

        done = self.termination_manager.compute()
        terminated = self.termination_manager.terminated
        time_outs = self.termination_manager.time_outs
        if terminate is not None:
            terminated = terminated | terminate.to(self.device).bool()
        if self.auto_time_out:
            time_outs = time_outs | (self.episode_length_buf >= self.max_episode_length)
        self.reset_terminated, self.reset_time_outs = terminated, time_outs
        self.reset_buf = done | terminated | time_outs
        self.reward_buf = self.reward_manager.compute(self.step_dt)

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
        self.trace.append("forward")
        self.sim.forward()
        self.command_manager.compute(self.step_dt)
        self.obs_buf = self.observation_manager.compute()
        if len(reset_env_ids) > 0:
            self.recorder_manager.record_post_reset(reset_env_ids)
        self.recorder_manager.record_post_step()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def reset(self, env_ids: Optional[Tensor] = None):
        """mjlab's env.reset (manager_based_rl_env.py:351-370): _reset_idx, forward, commands (dt 0),
        observations, record_post_reset. RslRlVecEnvWrapper.__init__ calls it once (vecenv_wrapper.py:25)."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.trace.append("reset")
        self._reset_idx(env_ids)
        self.trace.append("forward")
        self.sim.forward()
        self.command_manager.compute(0.0)
        self.obs_buf = self.observation_manager.compute()
        self.recorder_manager.record_post_reset(env_ids)
        return self.obs_buf, self.extras

    def _reset_idx(self, env_ids: Tensor) -> None:
        """mjlab's _reset_idx order (manager_based_rl_env.py:543-581); curriculum and metrics are not faked."""
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        self.event_manager.apply_reset(env_ids)
        self.sim.data.sync()
        self.extras["log"] = dict()
        self.observation_manager.reset(env_ids)
        self.action_manager.reset(env_ids)
        self.reward_manager.reset(env_ids)
        self.command_manager.reset(env_ids)
        self.event_manager.reset(env_ids)
        self.termination_manager.reset(env_ids)
        self.episode_length_buf[env_ids] = 0

    def run(self, steps: int, action: Optional[Tensor] = None,
            physics: Optional[Callable[["FakeEnv"], None]] = None) -> None:
        for _ in range(steps):
            self.step(action, physics)

    def randomize_episode_length(self, generator: Optional[torch.Generator] = None) -> None:
        """mjlab train's init_at_random_ep_len: every env starts at a random episode length."""
        self.episode_length_buf.copy_(torch.randint(0, self.max_episode_length, (self.num_envs,),
                                                    generator=generator).to(self.device))

    # --- helpers --------------------------------------------------------------------------------------

    def set_pose(self, entity: str = "robot", xy=None, yaw=None, z=None, tilt_deg=None,
                 env_ids: EnvIds = None) -> None:
        """Set a duck's pose in env-local coordinates (the env origin is added). Arguments left None keep their
        current value (yaw and pitch read from the current quaternion). `tilt_deg` pitches the trunk about its
        own y axis: projected gravity becomes (sin t, 0, -cos t), so g_z = -cos(tilt)."""
        data = self.scene[entity].data
        rows = _index(env_ids)
        origins = self.scene.env_origins[rows]
        pos = data.root_link_pos_w[rows].clone()
        quat = data.root_link_quat_w[rows]
        k = pos.shape[0]
        if xy is not None:
            pos[:, :2] = torch.as_tensor(xy, dtype=torch.float32, device=self.device).expand(k, 2) + origins[:, :2]
        if z is not None:
            pos[:, 2] = torch.as_tensor(z, dtype=torch.float32, device=self.device).expand(k) + origins[:, 2]
        cur_yaw, cur_pitch = yaw_of(quat), pitch_of(quat)
        new_yaw = cur_yaw if yaw is None else torch.as_tensor(yaw, dtype=torch.float32,
                                                              device=self.device).expand(k)
        new_pitch = cur_pitch if tilt_deg is None else torch.as_tensor(
            tilt_deg, dtype=torch.float32, device=self.device).expand(k) * (math.pi / 180.0)
        q = quat_from_euler(new_yaw, new_pitch)
        self.scene[entity].write_root_link_pose_to_sim(torch.cat((pos, q), dim=-1), rows)

    def set_velocity(self, entity: str = "robot", lin_w=None, ang_b=None, env_ids: EnvIds = None) -> None:
        """Set world linear and/or body angular velocity; the other frames are recomputed."""
        data = self.scene[entity].data
        rows = _index(env_ids)
        k = data.root_link_pos_w[rows].shape[0]
        if lin_w is not None:
            data.root_link_lin_vel_w[rows] = torch.as_tensor(lin_w, dtype=torch.float32,
                                                             device=self.device).expand(k, 3)
        if ang_b is not None:
            data.root_link_ang_vel_b[rows] = torch.as_tensor(ang_b, dtype=torch.float32,
                                                             device=self.device).expand(k, 3)
        data.refresh_derived(rows)

    def set_joint_pos(self, entity: str, q, env_ids: EnvIds = None) -> None:
        data = self.scene[entity].data
        rows = _index(env_ids)
        k = data.joint_pos[rows].shape[0]
        data.joint_pos[rows] = torch.as_tensor(q, dtype=torch.float32, device=self.device).expand(
            k, data.joint_pos.shape[1])

    def set_contact(self, touch, sensor: str = "duck_contact", env_ids: EnvIds = None) -> None:
        """`touch`: one bool for every selected env, or a (k,) bool tensor."""
        self.scene[sensor].set(touch, env_ids)

    def local_xy(self, entity: str = "robot") -> Tensor:
        return self.scene[entity].data.root_link_pos_w[:, :2] - self.scene.env_origins[:, :2]

    def face_off(self, sep: float = START_SEP_M, z: float = DEFAULT_Z, env_ids: EnvIds = None) -> None:
        """The standard start: learner at (-sep/2, 0) facing +x, opponent at (+sep/2, 0) facing -x, upright, at
        rest, joints at HOME."""
        self.set_pose("robot", xy=(-sep / 2, 0.0), yaw=0.0, z=z, tilt_deg=0.0, env_ids=env_ids)
        self.set_pose("opponent", xy=(sep / 2, 0.0), yaw=math.pi, z=z, tilt_deg=0.0, env_ids=env_ids)
        for name in ("robot", "opponent"):
            self.set_velocity(name, lin_w=(0.0, 0.0, 0.0), ang_b=(0.0, 0.0, 0.0), env_ids=env_ids)
            self.set_joint_pos(name, HOME_JOINT_POS, env_ids=env_ids)
        self.sim.data.sync()
