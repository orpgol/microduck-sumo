"""The get-up anchor: PPO plus behaviour cloning toward frozen VelStand on fallen frames, with an upright trust
region (plan 5.11, section 6 item 5).

Spec section 0: the learner starts as VelStand (actor.py) and "a get-up anchor (behaviour cloning toward
VelStand on fallen frames only) keeps the skill from being trained away". The mechanism is Pollen's
PpoWithExpertBc (mjlab_microduck tasks/distill.py:130-211, installed): after every PPO update, a BC pass over
the observations the STUDENT just collected, restricted to fallen frames (tilt from the projected-gravity block,
distill.py:93-98), regressing the student's deterministic action onto the expert's, with its own Adam
(distill.py:143-146) so PPO's adaptive-KL learning rate cannot throttle it.

Why a trust region. Pollen's run 3 (distill.py:28-40) cloned the stand expert on fallen frames only, and the walk
died at the first BC pass: nothing constrained the shared weights on upright frames, more falls gave more fallen
frames and more BC. Pollen anchors upright frames (tilt < 25 deg) to the frozen warm-start walk
(distill.py:76-81, 162, 186-187). Here the upright behaviour is MEANT to change (PPO learns to fight), so
anchoring it to VelStand would fight PPO. Instead each BC pass anchors up to BC_UPRIGHT_SAMPLE upright frames to
the student's own outputs from just before the pass: BC can only move the fallen outputs, and whatever PPO did to
the upright ones is kept. `bc_upright_delta` measures what one pass did to the upright behaviour (rad^2).

  fallen   tilt > BC_TILT_DEG (35 deg, VelStand's own tested gate, distill.py:69)   -> teacher(VelStand)
  upright  tilt < BC_ANCHOR_TILT_DEG (25 deg, distill.py:81)                        -> the pre-pass student
  between  PPO alone

Teacher input: the first 61 columns with only the twist (48:51) zeroed (distill.py:75, 101-104); the head and body
command columns pass through (inside VelStand's training distribution, plan 5.11). The student sees all 71
columns. Since the G1 calibration the learner's own twist is zero on those frames too: its command pauses from a
TRUE tilt > 35 deg until 5 raw-up steps (camera_pilot.update_cmd_pause; the BC gate reads the noisy obs gravity).
The std is untouched: the loss is on the deterministic mean and the BC optimizer holds only `actor.mlp`'s
parameters.

The pass runs inside `alg.update`, which SumoRunner's warm_update wraps (duck_sumo/runner.py:109-129); it is
skipped while warm_update has frozen the actor (requires_grad False, runner.py:110-114), so `backward` never meets
a graph without grad_fn. It reads `storage.observations` after `super().update()`: `storage.clear()` only resets the
write cursor (rsl_rl ppo.py:403, rollout_storage.py:204-206) and every observation group is stored
(rollout_storage.py:142-146). Every update emits the same `getup_*` keys (FROZEN_KEYS while frozen or disabled),
so TensorBoard's Loss/* set never changes between iterations (rsl_rl utils/logger.py:181-183).

Host syncs (update time, outside the rollout, so allowed by ground rule 5): one for the fallen/upright counts, one
for the returned floats. Frame selection uses random scores and topk, no nonzero().

Above the marker: pure torch (Python 3.9), the BC pass as a function of a student callable, a teacher, an
optimizer and the flattened storage. Below it: PpoWithGetupBcCfg / PpoWithGetupBc (rsl_rl PPO: V2_RL_CFG's
algorithm class is RL_CFG's "PPO", a mjlab_microduck PpoWithSymmetryCfg with symmetry_cfg None,
tests/v2/golden/v1_cfgs.json).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Optional, Sequence

import torch

from duck_sumo.v2.constants import (
    BC_ANCHOR_TILT_DEG,
    BC_COEF,
    BC_EPOCHS,
    BC_LR,
    BC_MIN_FALLEN,
    BC_MIN_MINIBATCH,
    BC_MINI_BATCHES,
    BC_TILT_DEG,
    BC_TRUST_COEF,
    BC_TWIST_SLICE,
    BC_UPRIGHT_SAMPLE,
    ENV_BC_FORCE,
    ENV_BC_MIN_FALLEN,
    OBS_DIM,
)

Tensor = torch.Tensor

GRAVITY_SLICE = (3, 6)   # projected gravity in the 61-number observation (symmetry.py:9-17; distill.py:74)

# Every update logs these keys (module docstring). While the actor is frozen (or BC is off) they take these values.
FROZEN_KEYS: Dict[str, float] = {
    "getup_bc": 0.0,
    "getup_bc_trust": 0.0,
    "getup_bc_skipped": 1.0,
    "getup_bc_frozen": 1.0,
    "getup_bc_n": 0.0,
    "getup_bc_frac": 0.0,
    "bc_upright_delta": 0.0,
}

# getup_cfg keys (plan 5.11 / 5.15) and their defaults.
DEFAULT_GETUP_CFG: Dict[str, object] = {
    "coef": BC_COEF,
    "trust_coef": BC_TRUST_COEF,
    "lr": BC_LR,
    "epochs": BC_EPOCHS,
    "mini_batches": BC_MINI_BATCHES,
    "min_fallen": BC_MIN_FALLEN,
    "min_minibatch": BC_MIN_MINIBATCH,
    "upright_sample": BC_UPRIGHT_SAMPLE,
    "tilt_deg": BC_TILT_DEG,
    "anchor_tilt_deg": BC_ANCHOR_TILT_DEG,
    "twist_slice": BC_TWIST_SLICE,
    "force": False,
}


def resolve_getup_cfg(getup_cfg: Optional[Mapping[str, object]],
                      environ: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """`getup_cfg` over DEFAULT_GETUP_CFG, then the env overrides (read here, once, at algorithm construction):
    `SUMO_V2_BC_MIN_FALLEN` (int) replaces min_fallen, `SUMO_V2_BC_FORCE=1` sets force (s3 / s3b, plan 9.3).
    An unknown key is a ValueError (a typo would otherwise silently use the default)."""
    given = dict(getup_cfg or {})
    unknown = sorted(set(given) - set(DEFAULT_GETUP_CFG))
    if unknown:
        raise ValueError(f"unknown getup_cfg keys {unknown}; known: {sorted(DEFAULT_GETUP_CFG)}")
    cfg = {**DEFAULT_GETUP_CFG, **given}
    env = {} if environ is None else environ
    if env.get(ENV_BC_MIN_FALLEN):
        cfg["min_fallen"] = int(env[ENV_BC_MIN_FALLEN])
    if env.get(ENV_BC_FORCE):
        cfg["force"] = env[ENV_BC_FORCE].strip() not in ("", "0", "false", "False")
    cfg["twist_slice"] = tuple(int(i) for i in cfg["twist_slice"])
    return cfg


def fallen_mask_from_obs(obs61: Tensor, tilt_deg: float) -> Tensor:
    """(N,) bool: trunk tilt > `tilt_deg`, from the projected-gravity block obs61[:, 3:6] renormalised (the
    observation carries IMU noise and misalignment): upright g = (0, 0, -1), cos(tilt) = -g_z (distill.py:93-98)."""
    g = obs61[:, GRAVITY_SLICE[0]:GRAVITY_SLICE[1]]
    g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return -g[:, 2] < math.cos(math.radians(tilt_deg))


def expert_input(obs61: Tensor, twist_slice: Sequence[int] = BC_TWIST_SLICE) -> Tensor:
    """A copy of the 61-number observation with the twist command (columns 48:51) zeroed and nothing else
    (distill.py:101-104): VelStand is asked to stand, whatever the pilot commanded."""
    out = obs61.clone()
    out[:, int(twist_slice[0]):int(twist_slice[1])] = 0.0
    return out


def _skipped(n: int, frames: int) -> Dict[str, float]:
    out = dict(FROZEN_KEYS)
    out.update(getup_bc_frozen=0.0, getup_bc_skipped=1.0, getup_bc_n=float(n),
               getup_bc_frac=float(n) / max(frames, 1))
    return out


def _random_subset(mask: Tensor, k: int) -> Tensor:
    """(k,) long: k distinct indices where `mask` is True, in random order, without a host sync (random scores,
    -1 where masked out, topk). The caller knows k <= mask.sum()."""
    score = torch.where(mask, torch.rand(mask.shape[0], device=mask.device), torch.full_like(mask, -1.0,
                                                                                             dtype=torch.float32))
    return score.topk(k, sorted=True).indices


def getup_bc_pass(student: Callable[[object], Tensor], teacher: Callable[[Tensor], Tensor],
                  params: Sequence[torch.nn.Parameter], optimizer: torch.optim.Optimizer, obs, base: Tensor,
                  cfg: Mapping[str, object], max_grad_norm: float) -> Dict[str, float]:
    """One BC pass (module docstring) over N stored frames.

    `obs` is whatever `student` takes, indexable by a LongTensor (the flattened rollout TensorDict, or a tensor);
    `base` (N, >= 61) its 61 robot columns first. `params` are the parameters `optimizer` steps (actor.mlp's), the
    ones clipped to `max_grad_norm` (distill.py:198-201). `cfg` is `resolve_getup_cfg`'s dict. Returns the
    getup_* keys (plan 5.11 step 7)."""
    frames = int(base.shape[0])
    base = base[:, :OBS_DIM]
    fallen = fallen_mask_from_obs(base, float(cfg["tilt_deg"]))
    upright = ~fallen_mask_from_obs(base, float(cfg["anchor_tilt_deg"]))
    n, n_up = (int(v) for v in torch.stack((fallen.sum(), upright.sum())).tolist())   # the one sync for counts
    min_fallen = 1 if cfg["force"] else max(int(cfg["min_fallen"]), 1)
    if n < min_fallen:
        return _skipped(n, frames)

    idx_f = _random_subset(fallen, n)                                   # every fallen frame, shuffled
    k_up = min(n_up, int(cfg["upright_sample"]))
    idx_u = _random_subset(upright, k_up) if k_up > 0 else None
    twist = tuple(int(i) for i in cfg["twist_slice"])
    with torch.no_grad():
        target_f = teacher(expert_input(base[idx_f], twist))
        target_u = student(obs[idx_u]).detach() if idx_u is not None else None   # the pre-pass student

    coef, trust = float(cfg["coef"]), float(cfg["trust_coef"])
    mb = max(int(cfg["min_minibatch"]), n // max(int(cfg["mini_batches"]), 1))   # distill.py:189
    dev = base.device
    loss_f_sum = torch.zeros((), device=dev)
    loss_u_sum = torch.zeros((), device=dev)
    steps = 0
    for _ in range(int(cfg["epochs"])):
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, mb):
            pos = perm[s:s + mb]
            loss_f = torch.nn.functional.mse_loss(student(obs[idx_f[pos]]), target_f[pos])
            loss = coef * loss_f
            if idx_u is not None:
                q = torch.randint(k_up, (pos.shape[0],), device=dev)   # an upright minibatch of the same size
                loss_u = torch.nn.functional.mse_loss(student(obs[idx_u[q]]), target_u[q])
                loss = loss + trust * loss_u
                loss_u_sum = loss_u_sum + loss_u.detach()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            loss_f_sum = loss_f_sum + loss_f.detach()
            steps += 1

    with torch.no_grad():
        delta = (torch.nn.functional.mse_loss(student(obs[idx_u]), target_u) if idx_u is not None
                 else torch.zeros((), device=dev))
    steps = max(steps, 1)
    mean_f, mean_u, delta_v = torch.stack((loss_f_sum / steps, loss_u_sum / steps, delta)).tolist()
    return {
        "getup_bc": float(mean_f),
        "getup_bc_trust": float(mean_u),
        "getup_bc_skipped": 0.0,
        "getup_bc_frozen": 0.0,
        "getup_bc_n": float(n),
        "getup_bc_frac": float(n) / max(frames, 1),
        "bc_upright_delta": float(delta_v),
    }


# >>> mjlab part <<<
# Below needs rsl_rl, mjlab_microduck and velstand.py's mjlab part. tests/v2/test_getup.py executes only the
# part above the marker on the laptop.

import os  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  load order: mjlab's task registry before mjlab_microduck.tasks (WP0 note)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg  # noqa: E402
from rsl_rl.algorithms import PPO  # noqa: E402

from duck_sumo.v2.velstand import load_velstand  # noqa: E402

GETUP_OPTIMIZER_KEY = "getup_optimizer_state_dict"


@dataclass(kw_only=True)
class PpoWithGetupBcCfg(PpoWithSymmetryCfg):
    """RL_CFG.algorithm's type (PpoWithSymmetryCfg, symmetry.py:49-53) plus `getup_cfg` (DEFAULT_GETUP_CFG's
    keys); the precedent is distill.py:85-90. `getup_cfg=None` turns the anchor off (FROZEN_KEYS are logged)."""

    class_name: str = "duck_sumo.v2.getup:PpoWithGetupBc"
    getup_cfg: Optional[dict] = None


class PpoWithGetupBc(PPO):
    """rsl_rl PPO (ppo.py:22-545) plus the get-up BC pass after every update (module docstring).

    Built by rsl_rl as `PpoWithGetupBc(actor, critic, storage, device=..., **cfg["algorithm"], multi_gpu_cfg=...)`
    (ppo.py:504), so `getup_cfg` arrives as a keyword. The teacher is `load_velstand(device)`: the ORIGINAL
    VelStand with its own normalizer, frozen, whatever the student has become."""

    def __init__(self, actor, critic, storage, device="cpu", getup_cfg: Optional[dict] = None, **kwargs):
        super().__init__(actor, critic, storage, device=device, **kwargs)
        self.getup_cfg = resolve_getup_cfg(getup_cfg, os.environ) if getup_cfg else None
        self.teacher = None
        self.bc_optimizer = None
        if self.getup_cfg is not None:
            self.teacher = load_velstand(self.device)
            # Own Adam on the MLP only (distill.py:143-146): the std never moves, PPO's moments stay PPO's.
            self.bc_optimizer = torch.optim.Adam(self.actor.mlp.parameters(), lr=float(self.getup_cfg["lr"]))
            c = self.getup_cfg
            print(f"[sumo_v2] get-up BC on: VelStand on tilt > {c['tilt_deg']} deg (coef {c['coef']}), upright "
                  f"trust region on tilt < {c['anchor_tilt_deg']} deg (coef {c['trust_coef']}, up to "
                  f"{c['upright_sample']} frames), lr {c['lr']:g}, {c['epochs']} epochs, min fallen "
                  f"{1 if c['force'] else c['min_fallen']}" + (" (forced)" if c["force"] else ""), flush=True)
        else:
            print("[sumo_v2] get-up BC off (getup_cfg None)", flush=True)

    def update(self) -> Dict[str, float]:
        out = super().update()   # ppo.py:211-416; leaves storage.observations intact (ppo.py:403)
        out.update(self._getup_bc() if self._bc_enabled() else dict(FROZEN_KEYS))
        return out

    def _bc_enabled(self) -> bool:
        return self.getup_cfg is not None and any(p.requires_grad for p in self.actor.mlp.parameters())

    def _getup_bc(self) -> Dict[str, float]:
        flat = self.storage.observations.flatten(0, 1)   # (T * N) frames, every group (rollout_storage.py:142-146)
        base = torch.cat([flat[g] for g in self.actor.obs_groups], dim=-1)
        return getup_bc_pass(self.actor, self.teacher, list(self.actor.mlp.parameters()), self.bc_optimizer,
                             flat, base, self.getup_cfg, self.max_grad_norm)

    def save(self) -> dict:
        """ppo.py:432-442 plus the BC optimizer state (its Adam moments survive a resume)."""
        saved = super().save()
        if self.bc_optimizer is not None:
            saved[GETUP_OPTIMIZER_KEY] = self.bc_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: Optional[dict], strict: bool) -> bool:
        """ppo.py:444-466, then the BC optimizer when the checkpoint has one and the optimizer is being loaded
        (load_cfg None loads everything, ppo.py:447-454)."""
        out = super().load(loaded_dict, load_cfg, strict)
        wants = load_cfg is None or bool(load_cfg.get("optimizer"))
        if self.bc_optimizer is not None and wants and GETUP_OPTIMIZER_KEY in loaded_dict:
            self.bc_optimizer.load_state_dict(loaded_dict[GETUP_OPTIMIZER_KEY])
        return out
