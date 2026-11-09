"""Pure-torch geometry for Duck Sumo v2: angles, yaw, bearing, ring radius, and the sink-row index guard.

Pure throughout (no mjlab marker): stdlib and torch only, Python 3.9 + torch 2.5 safe (plan ground rule 6).
`wrap_to_pi`, `yaw_of` and `bearing` are copies of duck_sumo/pilot.py:50-66, and `radius_xy` is the math of
duck_sumo/referee.py:87-89. They are copied, not imported, because duck_sumo.pilot and duck_sumo.referee import
mjlab_microduck / mjlab at module level (pilot.py:32, referee.py:49), which the laptop does not have.
tests/v2/test_geom.py checks the copies against pilot.py's originals on the server.

`safe_rows` is plan ground rule 10 in one place: every computed index used in one_hot, index_add_, gather,
scatter or tensor indexing must be in range for EVERY env, including rows whose contribution is masked to zero
(the v1 pattern adds zero-weight entries at computed indices, referee.py:238-239). Rows that must not count
go to an explicit sink row instead.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

Tensor = torch.Tensor


def wrap_to_pi(a: Tensor) -> Tensor:
    """Angles into [-pi, pi), with the Arena's arithmetic (copy of duck_sumo/pilot.py:50-52). In float32 an angle
    on the cut can come out as +pi (rounding), so compare angles through their difference, not by value."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def yaw_of(quat_wxyz: Tensor) -> Tensor:
    """(...,): the yaw of a trunk's wxyz quaternion (..., 4), tilted or not (copy of duck_sumo/pilot.py:55-59,
    the formula of microduck_challenges.sock_heist_6m.lights.yaw_of)."""
    w, qx, qy, qz = quat_wxyz.unbind(-1)
    return torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def bearing(p_self_xy: Tensor, yaw_self: Tensor, p_target_xy: Tensor) -> Tensor:
    """(...,): where the target's trunk lies, seen from our trunk's heading, in [-pi, pi) (copy of
    duck_sumo/pilot.py:62-66). 0 = dead ahead, + = to the left (counter-clockwise, the sign of a positive yaw
    rate)."""
    d = p_target_xy - p_self_xy
    return wrap_to_pi(torch.atan2(d[..., 1], d[..., 0]) - yaw_self)


def radius_xy(pos_w: Tensor, origins: Optional[Tensor] = None) -> Tensor:
    """(...,): a trunk's xy distance from its env origin, m (the math of duck_sumo/referee.py:87-89).
    `pos_w` is (..., 2) or (..., 3) world position (`root_link_pos_w`); `origins` is `env.scene.env_origins`
    (..., 3), or None for origins at 0."""
    xy = pos_w[..., :2]
    if origins is not None:
        xy = xy - origins[..., :2]
    return xy.norm(dim=-1)


def safe_rows(rows: Tensor, keep: Tensor, sink: int, num_rows: Optional[int] = None) -> Tensor:
    """(n,) long: `rows` where `keep` is True and the row is in range, else `sink`.

    Use it on every computed index before one_hot / index_add_ / gather / scatter (ground rule 10). With
    `num_rows`, any row outside [0, num_rows) also goes to the sink, so a code that is out of range by a bug
    lands in a row nobody reads instead of a CUDA device-side assert. No host sync (torch.where only).
    """
    rows = rows.long()
    ok = keep.bool() & (rows >= 0)
    if num_rows is not None:
        if not 0 <= sink < num_rows:
            raise ValueError(f"sink row {sink} is outside [0, {num_rows})")
        ok = ok & (rows < num_rows)
    return torch.where(ok, rows, torch.full_like(rows, sink))
