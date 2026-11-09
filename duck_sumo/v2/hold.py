"""Sumo v2 learner hold: until its release step the learner stands still at the start line, balancing in place under
VelStand at a zero walk command (spec section 2, user 2026-11-02; plan 5.4 as amended). The opponent's hold lives
in its action term (plan 5.9: VelStand at a zero command too).

Why not a joint hold. The plan held the joints at the start pose (HOME). In sim a duck held at HOME pitches forward
from the spawn and is down after about 1.1 s (s1 diagnosis F1: tilt p50 2.8 / 10.3 / 18.0 deg at steps 10 / 25 /
40), with or without the DR. VelStand at a zero command stands at tilt p50 1.3 deg with no falls.

`HeldJointPositionAction` is mjlab's JointPositionAction with one change. On rows where
`bout_step < release_self` (StartScenarioEvent writes the release, spawn.py), the action applied is VelStand's
(the frozen ONNX, the same file as pool slot 0 and the BC teacher: SUMO_V2_VELSTAND or the default) on the
observation the policy saw this step, `env.obs_buf["actor"][:, :61]`, with the twist (48:51) and the head-yaw
command (53) zeroed: VelStand at a zero walk command, no head servo. The learner's own sample on those rows is
ignored (PPO still stores it: no-effect samples, at most about 80 steps per bout, which plan 5.4 accepts). The
observation is read, never recomputed: computing the actor group again would advance its noise, delay and percept
state. The processed target is the parent's map of that raw action, offset + scale * action (and the cfg's clip,
if any), so a held row is exactly a VelStand step. The v2 cfg puts the term under the key `joint_pos`, first, in
place of the v1 term (plan 5.15 step 4). The ONNX exporter only asserts `isinstance(term, JointPositionAction)`
under that key (mjlab exporter_utils.py:35-36), so the subclass exports like the parent.

Why the raw action is rewritten. `ActionManager.process_action` copies the policy's raw action into its own buffer
before it calls the terms (mjlab action_manager.py:152-175, the copy at :169), and `action_manager.action` returns
that buffer itself (:113-117; reset zeroes it in place, :140-147). The tug's `actions` observation is
`last_action` with no action name, which reads that buffer (observations.py:80-83; tests/v2/golden/v1_cfgs.json),
and so does `action_rate_l2` (rewards.py:58-65). This term overwrites its own columns there for held rows with
VelStand's action. The policy then sees "last action = what was applied", as VelStand saw when it stood, and at
release action_rate measures the real jump away from VelStand's last action, not the difference between two
ignored samples. The term's own `raw_action` buffer gets the same rows, so `last_action(action_name="joint_pos")`
agrees too.

The term's columns in the manager buffer cannot be found in `__init__`. The ActionManager builds its terms inside
its own constructor (action_manager.py:200-208), and the env assigns `env.action_manager` only after that returns
(manager_based_rl_env.py:315). So `locate_slice` finds the term's columns on the first `process_actions` call, from
the manager's term order. That is Python ints only: no tensor and no host sync. Every buffer is allocated in
`__init__` (ground rule 4); VelStand runs on every row each step (one small MLP, no data-dependent branch, no host
sync) and the held rows take its action through a mask.

Timing. `process_actions` runs first in `env.step` (manager_based_rl_env.py:412), before the referee increments
`bout_step` (plan 5.1 step 1; v1 referee.py:159). `bout_step < release` there holds exactly the referee's steps
1..release. With release = SETTLE_STEPS these are the steps whose twist the v1 pilot zeroes (pilot.py:183-187:
`bout_step < settle_steps` evaluated after the step's resets, for the next step). tests/v2/test_hold.py checks this
boundary. `env.obs_buf` at that moment is the observation of the end of the previous step (or of the reset,
manager_based_rl_env.py:368, :457), computed after that step's resets, i.e. exactly what the policy acted on.

The part above the mjlab marker is pure torch (Python 3.9, torch 2.5; ground rule 6). tests/v2/test_hold.py runs it
on the laptop. The term below needs mjlab (Python >= 3.10, kw_only dataclasses) and runs on the server.
"""

from __future__ import annotations

from typing import Optional

import torch

from duck_sumo.v2.constants import BC_TWIST_SLICE, HEAD_YAW_CMD_COL, OBS_DIM

Tensor = torch.Tensor


def held_mask(bout_step: Tensor, release: Tensor, out: Optional[Tensor] = None) -> Tensor:
    """(n,) bool: rows still held at the start line, `bout_step < release`, evaluated at process_action time
    (before the referee's increment, so it holds steps 1..release). With `out` (a preallocated bool buffer) the
    result is written there in place."""
    if out is None:
        return bout_step < release
    return torch.lt(bout_step, release, out=out)


def standstill_input(obs: Tensor, out: Optional[Tensor] = None) -> Tensor:
    """(n, 61): VelStand's input for standing still: the first OBS_DIM (61) columns of the actor observation with the
    twist (BC_TWIST_SLICE, 48:51) and the head-yaw command (HEAD_YAW_CMD_COL, 53) zeroed. The other command columns
    (neck/head pitch and roll, body pose) are kept: VelStand trained with them. `obs` is never written; with `out`
    (a preallocated (n, 61) buffer) the result is written there in place."""
    if obs.shape[-1] < OBS_DIM:
        raise ValueError(f"the actor observation has {obs.shape[-1]} columns, VelStand reads the first {OBS_DIM}")
    if out is None:
        out = obs[:, :OBS_DIM].clone()
    else:
        out.copy_(obs[:, :OBS_DIM])
    out[:, BC_TWIST_SLICE[0]:BC_TWIST_SLICE[1]] = 0.0
    out[:, HEAD_YAW_CMD_COL] = 0.0
    return out


def hold_actions(actions: Tensor, held: Tensor, standstill: Tensor) -> Tensor:
    """(n, d): the policy's `actions` with every held row replaced by `standstill` (VelStand's action). A new tensor;
    neither input is written."""
    return torch.where(held[:, None], standstill, actions)


def write_hold_raw(raw_view: Tensor, held: Tensor, hold_raw: Tensor) -> None:
    """In place: the held rows of `raw_view` (n, d) become `hold_raw` (n, d) (VelStand's action). `raw_view` may be
    a column slice of a larger buffer, such as `env.action_manager.action[:, cols]`. Only those rows and columns
    change."""
    raw_view.copy_(torch.where(held[:, None], hold_raw, raw_view))


def locate_slice(action_manager, term) -> slice:
    """The columns of `term` in the action manager's flat action, from its term order (`active_terms`,
    `action_term_dim`, `get_term`: the ActionManager's public API, action_manager.py:105-111, 131-138; the slices
    are routed in the same order, :171-175). Python ints only. RuntimeError if the term is not in the manager."""
    start = 0
    for name, dim in zip(action_manager.active_terms, action_manager.action_term_dim):
        if action_manager.get_term(name) is term:
            return slice(start, start + int(dim))
        start += int(dim)
    raise RuntimeError(f"{type(term).__name__} is not one of the action manager's terms {action_manager.active_terms}")


# >>> mjlab part <<<
# Everything below needs mjlab (Python >= 3.10, kw_only dataclasses). tests/v2/test_hold.py executes only the part
# above the marker line on the laptop and imports the whole module on the server.

from copy import deepcopy  # noqa: E402
from dataclasses import dataclass, fields  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  first: mjlab's task plugins before mjlab_microduck / challenges / v1 (WP0)
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg  # noqa: E402

from duck_sumo.v2.opponent import velstand_onnx_path  # noqa: E402
from duck_sumo.v2.state import sumo_state_v2  # noqa: E402
from duck_sumo.v2.velstand import load_velstand  # noqa: E402


@dataclass(kw_only=True)
class HeldJointPositionActionCfg(JointPositionActionCfg):
    """JointPositionActionCfg whose term runs VelStand at a zero walk command until `release_self` (module docstring).
    `velstand_onnx` "" means SUMO_V2_VELSTAND or the default file, resolved as the opponent's slot 0 is
    (opponent.velstand_onnx_path); `obs_group` is the observation group VelStand reads (its first 61 columns)."""

    velstand_onnx: str = ""
    obs_group: str = "actor"

    def build(self, env) -> "HeldJointPositionAction":
        return HeldJointPositionAction(self, env)

    @classmethod
    def from_cfg(cls, base: JointPositionActionCfg) -> "HeldJointPositionActionCfg":
        """The same fields as `base` (the v1 `joint_pos` cfg), deep-copied, so the new cfg shares no dict or list
        with a v1 singleton (plan section 7). The hold's own fields keep their defaults."""
        return cls(**{f.name: deepcopy(getattr(base, f.name)) for f in fields(base) if f.init})


class HeldJointPositionAction(JointPositionAction):
    """The learner's joint-position term with the start-line hold (module docstring).

    Persistent tensors, all allocated in __init__: `_held` (n,) bool, VelStand's input `_vs_in` (n, 61) and its
    action `_vs_action` (n, 14), rewritten in place on every process_actions. VelStand itself is frozen (eval mode,
    no grad), on the env's device."""

    cfg: HeldJointPositionActionCfg

    def __init__(self, cfg: HeldJointPositionActionCfg, env):
        self._st = sumo_state_v2(env)  # FIRST, before super().__init__ (plan section 3, the first-creator rule)
        super().__init__(cfg, env)     # targets, raw/processed buffers, _offset = HOME (actions.py:49-98, 212-219)
        if not isinstance(self._offset, torch.Tensor):
            raise ValueError("HeldJointPositionAction needs use_default_offset (or a dict offset): VelStand's actions "
                             "are offsets from HOME, so a scalar offset would hold a different pose")
        self.velstand_path = velstand_onnx_path(cfg.velstand_onnx)
        self._velstand = load_velstand(self.device, self.velstand_path)
        n = self.num_envs
        self._held = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._vs_in = torch.zeros(n, OBS_DIM, device=self.device)
        self._vs_action = torch.zeros(n, self.action_dim, device=self.device)
        self._slice: Optional[slice] = None  # this term's columns in env.action_manager.action (first call)

    def _actor_obs(self) -> Tensor:
        """The observation the policy acted on this step (env.obs_buf, never recomputed: module docstring)."""
        obs = getattr(self._env, "obs_buf", None)
        group = obs.get(self.cfg.obs_group) if isinstance(obs, dict) else None
        if not isinstance(group, torch.Tensor):
            raise RuntimeError(f"HeldJointPositionAction: env.obs_buf has no {self.cfg.obs_group!r} tensor (step before "
                               f"env.reset()?): VelStand's start-line hold reads the observation the policy saw")
        return group

    @torch.no_grad()
    def process_actions(self, actions: Tensor) -> None:
        """Held rows take VelStand's zero-command action instead of the policy's, then the parent's affine map
        (actions.py:154-163: raw = action, processed = raw * scale + offset, the clip); the held rows' raw action, in
        this term's buffer and in the manager's, is VelStand's."""
        held = held_mask(self._st.bout_step, self._st.release_self, out=self._held)
        self._vs_action.copy_(self._velstand(standstill_input(self._actor_obs(), out=self._vs_in)))
        super().process_actions(hold_actions(actions, held, self._vs_action))
        manager = self._env.action_manager
        if self._slice is None:
            self._slice = locate_slice(manager, self)
        write_hold_raw(manager.action[:, self._slice], held, self._vs_action)

    def held(self) -> Tensor:
        """(n,) bool: the rows held at the start line on the latest process_actions, the control step being
        simulated. Stats and the recorder read it after the referee has incremented bout_step, so they must not
        recompute `bout_step < release_self` themselves. The buffer is the same object on every call and must not be
        written."""
        return self._held

    def standstill_action(self) -> Tensor:
        """(n, 14): VelStand's zero-command action of the latest process_actions for every row (the held rows
        applied it). Read-only, the same buffer on every call (smoke s0/s1 and the tests compare it)."""
        return self._vs_action
