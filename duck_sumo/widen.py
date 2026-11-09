"""Widening an actor's input: the arithmetic that lets a 61-input network take more inputs and act
exactly as before.

The aware fighter (aware.py) reads the robot's 61 numbers followed by PERCEPT_DIM opponent-perception
numbers, and its opponent pool (opponent.py, `percept=True`) holds both 69-input aware snapshots and
61-input actors (the anchors, R4's snapshots). Both meet a narrower network the same way: the extra
inputs are a SUFFIX of the observation (the 61 come first, unchanged), so the network gets

  first-layer weight  ZERO columns for the extra inputs: they add nothing to any unit
  normalizer          mean 0, var 1, std 1 for the extra inputs: finite, and irrelevant behind zero
                      columns (any value would do; these are EmpiricalNormalization's own initial ones)

and so its output equals the narrow network's for any values of the extra inputs, up to float
rounding (the matmul sums 8 more exact zeros). PPO then grows the zero columns from their gradients.

Pure torch on purpose (stdlib + torch, no mjlab or rsl_rl import), so tests/test_aware.py checks it
anywhere. Tensors keep their dtype and device; a tensor already the target width is returned as is
(not copied), so a pool of default width writes exactly what it wrote before this module existed.
"""

from __future__ import annotations

from typing import Sequence

import torch

# The values a widened input gets (module docstring): zero weight columns, the normalizer's identity.
PAD_WEIGHT = 0.0
PAD_MEAN = 0.0
PAD_VAR = 1.0
PAD_STD = 1.0  # also the pool's std, which carries the eps (opponent.py): (x - 0) / 1

# rsl_rl 5.0.1 actor_state_dict keys (MLPModel: `mlp` = Linear/ELU at 0..6, EmpiricalNormalization,
# GaussianDistribution with std_type "scalar").
FIRST_WEIGHT_KEY = "mlp.0.weight"
NORMALIZER_PADS = (
    ("obs_normalizer._mean", PAD_MEAN),
    ("obs_normalizer._var", PAD_VAR),
    ("obs_normalizer._std", PAD_STD),
)  # obs_normalizer.count is kept: the 61 old inputs' statistics stay as settled as they were
STD_KEY = "distribution.std_param"


def pad_last_dim(t: torch.Tensor, width: int, value: float) -> torch.Tensor:
    """`t` with its last dimension padded up to `width` with `value`; `t` itself when it already is
    that wide. A wider `t` is a ValueError: a network never loses inputs."""
    have = t.shape[-1]
    if have == width:
        return t
    if have > width:
        raise ValueError(f"last dimension {have} is wider than {width}: inputs are only ever added")
    pad = t.new_full((*t.shape[:-1], width - have), value)
    return torch.cat((t, pad), dim=-1)


def widen_input(
    weight: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A first layer's weight [out, k] (or [P, out, k]) and its normalizer's mean/std [k] (or [P, k])
    widened to `width` inputs: zero columns, mean 0, std 1. Unchanged (the same tensors) when k == width."""
    return (
        pad_last_dim(weight, width, PAD_WEIGHT),
        pad_last_dim(mean, width, PAD_MEAN),
        pad_last_dim(std, width, PAD_STD),
    )


def can_widen(src_dims: Sequence[int], dst_dims: Sequence[int]) -> bool:
    """Whether a network of layer sizes `src_dims` (input, hidden..., output) fits a slot of
    `dst_dims` by widening: the same depth, hidden and output sizes, an input no wider."""
    src, dst = tuple(src_dims), tuple(dst_dims)
    return len(src) == len(dst) and src[1:] == dst[1:] and 0 < src[0] <= dst[0]


def widen_actor_state_dict(state: dict, width: int, max_std: float | None = None) -> dict:
    """An rsl_rl actor_state_dict (a k-input MLPModel's) for the same model with `width` inputs.

    `mlp.0.weight` gets zero columns, the normalizer's _mean/_var/_std get 0/1/1 for the new inputs,
    its `count` and every other entry are kept, and `distribution.std_param` is clamped to `max_std`
    when given (the sumo runner caps the action std there after every update; a warm start must not
    begin above the cap). The input dict is not modified."""
    if FIRST_WEIGHT_KEY not in state:
        raise KeyError(f"no {FIRST_WEIGHT_KEY} in the actor state ({sorted(state)[:6]}...): not an rsl_rl MLPModel")
    out = dict(state)
    out[FIRST_WEIGHT_KEY] = pad_last_dim(state[FIRST_WEIGHT_KEY], width, PAD_WEIGHT)
    for key, value in NORMALIZER_PADS:
        if key in state:
            out[key] = pad_last_dim(state[key], width, value)
    if max_std is not None and STD_KEY in state:
        out[STD_KEY] = state[STD_KEY].clamp(max=max_std)
    return out


def widen_pool_state(state: dict, dims: Sequence[int]) -> dict:
    """A SlotPool state_dict (opponent.py: "dims", "W" [P, out, in] per layer, "mean"/"std" [P, in])
    for a pool of layer sizes `dims` whose input is at least as wide: every slot's first layer padded
    as `widen_input` pads one network. ValueError when only widening cannot make it fit."""
    src, dst = tuple(int(d) for d in state["dims"]), tuple(int(d) for d in dims)
    if not can_widen(src, dst):
        raise ValueError(f"pool file dims {src} do not fit a pool of {dst}: only a narrower input is padded")
    if src == dst:
        return state
    width = dst[0]
    w = list(state["W"])
    w[0], mean, std = widen_input(w[0], state["mean"], state["std"], width)
    return {**state, "dims": list(dst), "W": w, "mean": mean, "std": std}
