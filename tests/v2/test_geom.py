"""duck_sumo/v2/geom.py: known values of the angle and radius helpers, `safe_rows`, and (server) parity with the
v1 originals in duck_sumo/pilot.py and duck_sumo/referee.py.

The pure tests run on the laptop (Python 3.9, torch 2.5); the parity tests skip without mjlab_microduck / mjlab.
    python3 -I -m pytest -q tests/v2/test_geom.py
"""

import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duck_sumo.v2.constants import PFSP_ROWS, PFSP_SINK_ROW  # noqa: E402
from duck_sumo.v2.geom import bearing, radius_xy, safe_rows, wrap_to_pi, yaw_of  # noqa: E402

PI = math.pi
ATOL = 1e-6


def assert_angles_close(got, want, atol=ATOL):
    """Equal as angles: float32 rounding puts +-pi on either side of the cut (wrap_to_pi(5 pi) = +pi_f32)."""
    d = torch.remainder(got.double() - want.double() + PI, 2 * PI) - PI
    assert bool((d.abs() <= atol).all()), (got, want)


def yaw_quat(yaw):
    yaw = torch.as_tensor(yaw, dtype=torch.float32)
    z = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)), dim=-1)


def yaw_pitch_quat(yaw, pitch):
    """R = Rz(yaw) Ry(pitch), wxyz."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return torch.tensor([cy * cp, -sy * sp, cy * sp, sy * cp])


# --- wrap_to_pi ---------------------------------------------------------------------------------------------


def test_wrap_known_values():
    a = torch.tensor([0.0, PI / 2, PI, -PI, 3 * PI / 2, 2 * PI, -3 * PI / 2, 5 * PI, 0.1 - 4 * PI])
    want = torch.tensor([0.0, PI / 2, -PI, -PI, -PI / 2, 0.0, PI / 2, -PI, 0.1])
    w = wrap_to_pi(a)
    assert_angles_close(w, want, atol=1e-5)
    assert torch.allclose(w[[0, 1, 4, 6, 8]], want[[0, 1, 4, 6, 8]], atol=1e-5)  # away from the cut: exact


def test_wrap_range():
    a = torch.linspace(-50.0, 50.0, 10001)
    w = wrap_to_pi(a)
    assert bool((w >= -PI - 1e-6).all()) and bool((w <= PI + 1e-6).all())  # [-pi, pi) up to float32 rounding
    assert torch.allclose(torch.sin(w), torch.sin(a), atol=1e-4)
    assert torch.allclose(torch.cos(w), torch.cos(a), atol=1e-4)


# --- yaw_of -------------------------------------------------------------------------------------------------------


def test_yaw_of_pure_yaw():
    yaws = torch.tensor([0.0, 0.3, -1.2, PI / 2, -PI / 2, 3.0, -3.0])
    assert torch.allclose(yaw_of(yaw_quat(yaws)), yaws, atol=ATOL)


def test_yaw_of_tilted_keeps_yaw():
    for yaw in (0.0, 0.7, -2.5):
        for pitch in (0.3, -0.6, 1.2):  # |pitch| < 90 deg: a tilted or fallen trunk still has its heading
            q = yaw_pitch_quat(yaw, pitch)
            assert abs(float(yaw_of(q)) - yaw) < 1e-5


def test_yaw_of_batched_shape():
    q = yaw_quat(torch.zeros(3, 5))
    assert yaw_of(q).shape == (3, 5)


# --- bearing ----------------------------------------------------------------------------------------------------


def test_bearing_known_values():
    me = torch.zeros(5, 2)
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 1.0]])
    got = bearing(me, torch.zeros(5), target)
    want = torch.tensor([0.0, PI / 2, -PI / 2, -PI, PI / 4])
    assert_angles_close(got, want)


def test_bearing_with_heading():
    # facing +y, a target on +x is to the right (negative bearing)
    got = bearing(torch.tensor([[0.0, 0.0]]), torch.tensor([PI / 2]), torch.tensor([[1.0, 0.0]]))
    assert_angles_close(got, torch.tensor([-PI / 2]))
    # the standard start: each duck sees the other dead ahead
    me, opp = torch.tensor([[-0.15, 0.0]]), torch.tensor([[0.15, 0.0]])
    assert abs(float(bearing(me, torch.tensor([0.0]), opp))) < ATOL
    assert_angles_close(bearing(opp, torch.tensor([PI]), me), torch.tensor([0.0]))


def test_bearing_translation_invariant():
    g = torch.Generator().manual_seed(0)
    a, b = torch.rand(64, 2, generator=g), torch.rand(64, 2, generator=g)
    yaw = torch.rand(64, generator=g) * 6 - 3
    off = torch.rand(1, 2, generator=g) * 10
    assert_angles_close(bearing(a, yaw, b), bearing(a + off, yaw, b + off), atol=1e-4)


# --- radius_xy --------------------------------------------------------------------------------------------------


def test_radius_xy():
    pos = torch.tensor([[3.0, 4.0, 0.12], [0.0, 0.0, 9.0], [-0.3, 0.4, 0.0]])
    assert torch.allclose(radius_xy(pos), torch.tensor([5.0, 0.0, 0.5]))
    origins = torch.tensor([[3.0, 4.0, 0.0], [1.0, 0.0, 0.0], [-0.3, 0.0, 5.0]])
    assert torch.allclose(radius_xy(pos, origins), torch.tensor([0.0, 1.0, 0.4]))
    assert torch.allclose(radius_xy(pos[:, :2], origins), radius_xy(pos, origins))  # z never counts


# --- safe_rows -------------------------------------------------------------------------------------------------


def test_safe_rows_masks_to_sink():
    rows = torch.tensor([0, 5, 39, 40, 3], dtype=torch.int16)
    keep = torch.tensor([True, False, True, True, False])
    out = safe_rows(rows, keep, PFSP_SINK_ROW, PFSP_ROWS)
    assert out.dtype == torch.long
    assert out.tolist() == [0, PFSP_SINK_ROW, 39, 40, PFSP_SINK_ROW]


def test_safe_rows_out_of_range_to_sink():
    rows = torch.tensor([-1, -128, 41, 1000, 7])
    out = safe_rows(rows, torch.ones(5, dtype=torch.bool), PFSP_SINK_ROW, PFSP_ROWS)
    assert out.tolist() == [PFSP_SINK_ROW] * 4 + [7]
    # without num_rows only negatives and masked rows go to the sink
    assert safe_rows(rows, torch.ones(5, dtype=torch.bool), 2).tolist() == [2, 2, 41, 1000, 7]


def test_safe_rows_bad_sink():
    with pytest.raises(ValueError):
        safe_rows(torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), PFSP_ROWS, PFSP_ROWS)


def test_safe_rows_index_add_is_safe_for_every_env():
    """The ground-rule-10 pattern: zero-weight rows still index in range (CPU raises otherwise)."""
    wdl = torch.zeros(PFSP_ROWS, 3)
    rows = torch.tensor([PFSP_SINK_ROW, -1, 12, 99], dtype=torch.int16)  # still, a bug, a slot, a bug
    weight = torch.tensor([0.0, 0.0, 1.0, 0.0])
    r = safe_rows(rows, weight > 0, PFSP_SINK_ROW, PFSP_ROWS)
    result = torch.tensor([0, 1, 2, 0])
    wdl.view(-1).index_add_(0, r * 3 + result, weight)
    assert float(wdl[12, 2]) == 1.0 and float(wdl.sum()) == 1.0


# --- parity with the v1 originals (server: duck_sumo.pilot imports mjlab_microduck) ------------------------------


def _import_v1(name: str):
    """A v1 module that imports mjlab_microduck. mjlab.tasks goes first: it loads every task package in its own
    order, whereas a first import through mjlab_microduck.tasks leaves microduck_challenges half-imported and
    mjlab skips its tasks for the rest of the process (a "[WARN] Failed to load task package" line)."""
    pytest.importorskip("mjlab_microduck")
    importlib.import_module("mjlab.tasks")
    return importlib.import_module(name)


def test_matches_v1_pilot():
    pilot = _import_v1("duck_sumo.pilot")

    g = torch.Generator().manual_seed(1)
    angles = torch.randn(4096, generator=g) * 20
    assert torch.equal(wrap_to_pi(angles), pilot.wrap_to_pi(angles))
    q = torch.randn(4096, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    assert torch.equal(yaw_of(q), pilot.yaw_of(q))
    a, b = torch.randn(4096, 2, generator=g), torch.randn(4096, 2, generator=g)
    yaw = torch.randn(4096, generator=g) * 4
    assert torch.equal(bearing(a, yaw, b), pilot.bearing(a, yaw, b))


def test_matches_v1_referee_radius():
    referee = _import_v1("duck_sumo.referee")

    g = torch.Generator().manual_seed(2)
    pos, origins = torch.randn(512, 3, generator=g), torch.randn(512, 3, generator=g)
    data = SimpleNamespace(root_link_pos_w=pos)
    assert torch.equal(radius_xy(pos, origins), referee._radius(data, origins))
