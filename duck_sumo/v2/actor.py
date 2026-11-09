"""The v2 learner's actor: VelStand v8, widened to the 71-number observation, with a frozen normalizer
(plan 5.10, section 6 item 3).

The actor reads OBS_DIM = 61 robot numbers followed by PERCEPT_V2_DIM = 10 camera numbers (plan 5.5). It starts
as VelStand exactly:

  mlp.{0,2,4,6}          VelStand's four Linear layers; mlp.0 gets ZERO columns for inputs 61..70, so the camera
                         adds nothing to any unit at iteration 0 (whatever its values)
  obs_normalizer._mean   VelStand's 61 means, then PERCEPT_V2_NORM_MEAN for 61..70
  obs_normalizer._std    VelStand's ONNX std minus NORMALIZER_EPS for 0..60: the exporter folds `_std + eps` into
                         its Div (rsl_rl normalization.py:46-48), so subtracting eps restores the stored _std and
                         the forward `(x - _mean) / (_std + eps)` divides by exactly the ONNX's value (the tug's
                         ReferenceActor does the same, tug opponent.py:89-92); PERCEPT_V2_NORM_STD for 61..70
  obs_normalizer._var    _std ** 2
  obs_normalizer.count   1e8 (frozen anyway)
  distribution.std_param full(14, INIT_ACTION_STD): velstand.onnx carries no action std (SumoV2Actor: the
                         experiment switch SUMO_V2_X_INIT_STD when set, experiment.init_std)

So `SumoV2Actor(obs71) == load_velstand()(obs71[:, :61])` up to float rounding (the matmul sums ten exact zeros),
for any values in columns 61..70 (tests/v2/test_actor_v2.py, 1e-5).

Why not v1's widen.py: it pads the normalizer with mean 0 / std 1 (widen.py:36-40, 86-88). Behind zero weight
columns that is harmless at iteration 0, but PPO then grows those columns against unscaled inputs; with aware1
the copied count also froze the padded stats in place and muted distance and ring position 5-8x (spec section 5,
"input scaling fixed"). `widen_with_stats` writes measured per-column statistics instead, and
`SumoV2Actor.update_normalization` is a no-op, so the normalizer never moves: VelStand's 61-column preprocessing
stays exactly what its get-up skill (and the BC teacher, getup.py) expects, and the camera columns keep the
statistics s1 measures (plan 9.3 G2; WP9 writes them to constants.py).

Above the mjlab marker: pure torch (Python 3.9). `widen_with_stats` and `actor_state_from_velstand` build the
state dict from tensors; `ActorMean` is the deterministic forward of any rsl_rl MLPModel actor state dict (the
get-up probe runs checkpoints through it, getup_gate.py). Below the marker: `velstand_actor_state` (loads the
ONNX through velstand.py) and `SumoV2Actor` (an rsl_rl MLPModel).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from duck_sumo.v2.constants import (
    ACT_DIM,
    INIT_ACTION_STD,
    NORMALIZER_EPS,
    OBS_DIM,
    PERCEPT_V2_NORM_MEAN,
    PERCEPT_V2_NORM_STD,
    V2_OBS_DIM,
)

Tensor = torch.Tensor

# rsl_rl 5.0.1 MLPModel state_dict keys (mlp_model.py:57-80; normalization.py:31-34; GaussianDistribution with
# std_type "scalar").
FIRST_WEIGHT_KEY = "mlp.0.weight"
MEAN_KEY, VAR_KEY, STD_KEY, COUNT_KEY = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std",
                                         "obs_normalizer.count")
ACTION_STD_KEY = "distribution.std_param"
MLP_LINEAR_IDS = (0, 2, 4, 6)          # Linear, ELU, Linear, ELU, Linear, ELU, Linear (rsl_rl modules/mlp.py)
VELSTAND_COUNT = 10 ** 8                 # the normalizer's sample count (frozen; plan 5.10)


def _pad_cols(t: Tensor, values: Sequence[float]) -> Tensor:
    """`t` (..., k) with len(values) columns appended (same dtype and device; leading dims broadcast)."""
    if len(values) == 0:
        return t
    extra = torch.tensor(list(values), dtype=t.dtype, device=t.device)
    extra = extra.expand(*t.shape[:-1], len(values))
    return torch.cat((t, extra), dim=-1)


def widen_with_stats(state: Dict[str, Tensor], width: int, mean_new: Sequence[float], std_new: Sequence[float],
                     eps: float = NORMALIZER_EPS) -> Dict[str, Tensor]:
    """An rsl_rl actor state dict of a k-input MLPModel, for the same model with `width` inputs.

    `mlp.0.weight` gets zero columns; the normalizer's `_mean` / `_std` / `_var` get the given per-column stats for
    the new inputs (`_std = std_new`, `_var = std_new ** 2`: the raw per-column std, as EmpiricalNormalization
    stores it; its forward divides by `_std + eps`). `count` and every other entry are kept. `mean_new` and
    `std_new` must have exactly `width - k` entries, and every new std must be at least `eps`: a std below the
    normalizer's eps would scale its column by up to 1/eps (a placeholder or a measuring bug, never a camera
    column). The input dict is not modified; at `width == k` it is returned as a shallow copy."""
    if FIRST_WEIGHT_KEY not in state:
        raise KeyError(f"no {FIRST_WEIGHT_KEY} in the actor state ({sorted(state)[:6]}...): not an rsl_rl MLPModel")
    for key in (MEAN_KEY, VAR_KEY, STD_KEY):
        if key not in state:
            raise KeyError(f"no {key} in the actor state: the actor needs obs_normalization=True")
    have = int(state[FIRST_WEIGHT_KEY].shape[1])
    extra = width - have
    if extra < 0:
        raise ValueError(f"the actor has {have} inputs, more than {width}: inputs are only ever added")
    if len(mean_new) != extra or len(std_new) != extra:
        raise ValueError(f"{extra} new inputs but {len(mean_new)} means and {len(std_new)} stds")
    bad = [s for s in std_new if not (s >= eps)]   # also catches NaN
    if bad:
        raise ValueError(f"new-column std {bad} below the normalizer eps {eps}")
    out = dict(state)
    if extra == 0:
        return out
    w = state[FIRST_WEIGHT_KEY]
    out[FIRST_WEIGHT_KEY] = torch.cat((w, w.new_zeros(w.shape[0], extra)), dim=1)
    out[MEAN_KEY] = _pad_cols(state[MEAN_KEY], mean_new)
    out[STD_KEY] = _pad_cols(state[STD_KEY], std_new)
    out[VAR_KEY] = _pad_cols(state[VAR_KEY], [s * s for s in std_new])
    return out


def actor_state_from_velstand(mean: Tensor, std: Tensor, linears: Sequence[Tuple[Tensor, Tensor]],
                              width: int = V2_OBS_DIM, init_std: float = INIT_ACTION_STD,
                              eps: float = NORMALIZER_EPS, count: int = VELSTAND_COUNT) -> Dict[str, Tensor]:
    """The MLPModel state dict of VelStand (module docstring) at `width` inputs.

    `mean` / `std` are the ONNX normalizer's (Normalize buffers, eps inside std, any shape with OBS_DIM entries);
    `linears` the four (weight, bias) pairs in order. The new columns 61..width-1 take the first `width - 61`
    entries of PERCEPT_V2_NORM_MEAN / _STD (at most PERCEPT_V2_DIM). Tensors are detached copies on CPU."""
    if len(linears) != len(MLP_LINEAR_IDS):
        raise ValueError(f"{len(linears)} linear layers, the actor has {len(MLP_LINEAR_IDS)}")
    extra = width - OBS_DIM
    if not 0 <= extra <= len(PERCEPT_V2_NORM_MEAN):
        raise ValueError(f"width {width}: the actor reads {OBS_DIM} to {OBS_DIM + len(PERCEPT_V2_NORM_MEAN)} inputs")
    mean = mean.detach().to("cpu", torch.float32).reshape(1, -1).clone()
    onnx_std = std.detach().to("cpu", torch.float32).reshape(1, -1)
    if mean.shape[1] != OBS_DIM or onnx_std.shape[1] != OBS_DIM:
        raise ValueError(f"normalizer of {mean.shape[1]}/{onnx_std.shape[1]} columns, VelStand's has {OBS_DIM}")
    # ONNX Div = _std + eps (normalization.py:46-48): undo it. Never negative in float32 (the ONNX value is
    # >= eps by construction); the clamp only documents that.
    raw_std = (onnx_std - eps).clamp_min(0.0)
    state: Dict[str, Tensor] = {
        MEAN_KEY: mean,
        VAR_KEY: raw_std * raw_std,
        STD_KEY: raw_std.clone(),
        COUNT_KEY: torch.tensor(int(count), dtype=torch.long),
        ACTION_STD_KEY: torch.full((ACT_DIM,), float(init_std), dtype=torch.float32),
    }
    for i, (weight, bias) in zip(MLP_LINEAR_IDS, linears):
        state[f"mlp.{i}.weight"] = weight.detach().to("cpu", torch.float32).clone()
        state[f"mlp.{i}.bias"] = bias.detach().to("cpu", torch.float32).clone()
    return widen_with_stats(state, width, PERCEPT_V2_NORM_MEAN[:extra], PERCEPT_V2_NORM_STD[:extra], eps)


def actor_state_from_v1(state: Dict[str, Tensor], width: int = V2_OBS_DIM,
                        init_std: float = INIT_ACTION_STD) -> Dict[str, Tensor]:
    """A v1 fighter's actor state dict (a 61-input rsl_rl MLPModel, e.g. R4 it250) as the learner's start
    (experiment switch SUMO_V2_X_INIT_FROM): its own weights and normalizer stats, widened to `width` inputs like
    VelStand's (zero weights and PERCEPT_V2_NORM stats for the camera columns), action std `init_std`. Detached CPU
    copies; the input dict is not modified."""
    have = int(state[FIRST_WEIGHT_KEY].shape[1])
    if have != OBS_DIM:
        raise ValueError(f"a {have}-input actor: only {OBS_DIM}-input v1 actors share VelStand's observation (aware1's "
                         f"extra columns are v1 percept numbers, not v2's camera columns)")
    src = {k: v.detach().to("cpu").clone() for k, v in state.items()}
    src[ACTION_STD_KEY] = torch.full((ACT_DIM,), float(init_std), dtype=torch.float32)
    extra = width - OBS_DIM
    return widen_with_stats(src, width, PERCEPT_V2_NORM_MEAN[:extra], PERCEPT_V2_NORM_STD[:extra])


class ActorMean(torch.nn.Module):
    """The deterministic forward of an rsl_rl MLPModel actor, from its state dict alone: `(x - _mean) /
    (_std + eps)` (normalization.py:46-48), then Linear/ELU (mlp_model.py:82-108; a scalar-std Gaussian's
    deterministic output is the MLP output). Input (n, width) with width = mlp.0's in_features. Frozen, eval
    mode. Used by the get-up probe on any model_N.pt and by the tests as the reference forward."""

    def __init__(self, state: Dict[str, Tensor], eps: float = NORMALIZER_EPS):
        super().__init__()
        ids = sorted(int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight"))
        if not ids or ids != list(range(0, 2 * len(ids), 2)):
            raise ValueError(f"mlp weights at {ids}: expected Linear layers at 0, 2, 4, ...")
        layers: List[torch.nn.Module] = []
        for j, i in enumerate(ids):
            w, b = state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w.detach().float(), "bias": b.detach().float()})
            layers.append(lin)
            if j < len(ids) - 1:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)
        width = int(state[f"mlp.{ids[0]}.weight"].shape[1])
        if MEAN_KEY in state:
            mean = state[MEAN_KEY].detach().float().reshape(1, -1)
            div = state[STD_KEY].detach().float().reshape(1, -1) + eps
        else:   # obs_normalization=False: the identity
            mean, div = torch.zeros(1, width), torch.ones(1, width)
        self.register_buffer("mean", mean.clone())
        self.register_buffer("div", div.clone())
        self.width = width
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp((x - self.mean) / self.div)


# >>> mjlab part <<<
# Below needs rsl_rl (and velstand.py's mjlab part: onnx, microduck_challenges). tests/v2/test_actor_v2.py executes
# only the part above the marker on the laptop.

from pathlib import Path  # noqa: E402

from rsl_rl.models import MLPModel  # noqa: E402

from duck_sumo.v2 import experiment  # noqa: E402
from duck_sumo.v2.archive import MODEL_FILE_FMT, read_actor_state  # noqa: E402
from duck_sumo.v2.constants import R3_RUN, R4_RUN  # noqa: E402
from duck_sumo.v2.velstand import load_velstand  # noqa: E402

V1_RUNS = {"r3": R3_RUN, "r4": R4_RUN}


def velstand_actor_state(width: int = V2_OBS_DIM, init_std: float = INIT_ACTION_STD) -> Dict[str, Tensor]:
    """VelStand's actor state dict at `width` inputs (module docstring): `load_velstand()` (contract-checked),
    its Linear layers (as SlotPool reads them, duck_sumo/opponent.py:108-122) and its normalizer with eps
    removed, then `widen_with_stats` with PERCEPT_V2_NORM_MEAN / _STD."""
    normalize, *layers = list(load_velstand("cpu"))
    linears = [(m.weight, m.bias) for m in layers if isinstance(m, torch.nn.Linear)]
    return actor_state_from_velstand(normalize.mean, normalize.std, linears, width, init_std)


class SumoV2Actor(MLPModel):
    """V2_RL_CFG's actor: an MLPModel on the 71-number actor observation that starts as VelStand (module
    docstring). Built by rsl_rl as `SumoV2Actor(obs, obs_groups, "actor", 14, hidden_dims=..., activation=...,
    obs_normalization=True, distribution_cfg=...)` (ppo.py:493); a strict load names any mismatch (other hidden
    sizes, no normalizer, a non-scalar std). On a resume, in eval or in play the runner's load writes model_N.pt
    over this start (mjlab rl/runner.py:83-140), but the ONNX must still exist."""

    def __init__(self, *args, distribution_cfg: dict, **kwargs):
        # A copy: MLPModel pops "class_name" from the dict it is given (mlp_model.py:68).
        super().__init__(*args, distribution_cfg=dict(distribution_cfg), **kwargs)
        # INIT_ACTION_STD unless SUMO_V2_X_INIT_STD is set (stalling-fix tests); a model_N.pt load overwrites it
        start = experiment.init_from()   # VelStand unless SUMO_V2_X_INIT_FROM names a v1 pusher (round-3 arm A)
        if start is None:
            state = velstand_actor_state(self.obs_dim, init_std=experiment.init_std())
            name = "VelStand"
        else:
            tag, it = start
            path = Path(V1_RUNS[tag]).expanduser() / MODEL_FILE_FMT.format(it=it)
            state = actor_state_from_v1(read_actor_state(path), self.obs_dim, init_std=experiment.init_std())
            name = f"{tag} it{it} ({path})"
        self.load_state_dict(state, strict=True)
        extra = self.obs_dim - OBS_DIM
        print(f"[sumo_v2] actor <- {name}: {OBS_DIM} inputs + {extra} camera columns (zero weights, frozen "
              f"normalizer stats), action std {float(state[ACTION_STD_KEY][0]):.2f}", flush=True)

    def update_normalization(self, obs) -> None:
        """No-op (overrides mlp_model.py:171-178, which PPO calls every step, ppo.py:157): the normalizer is
        frozen at VelStand's 61-column statistics and the measured camera statistics."""
        return
