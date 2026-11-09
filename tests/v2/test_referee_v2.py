"""duck_sumo/v2/referee.py: the ring-out rules (plan 5.1, 9.1).

Two halves:
- The pure rules (the part of referee.py above its mjlab marker, executed as a namespace, the tests/test_brain.py
  convention) run on the laptop's Python 3.9 + torch 2.5: masks, latch, close gate, verdict, outcome codes, exit
  labels, reset, the critic's bout features, and whole bouts driven through `referee_step` on a real SumoStateV2.
- The mjlab part (SumoRefereeV2, sumo_broken, v2_bout_obs) on tests/v2/fakes.FakeEnv, in mjlab's step order. These
  import the whole module and skip without mjlab (server).
    python3 -I -m pytest -q tests/v2/test_referee_v2.py
"""

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeCommandTerm, FakeEnv, ids  # noqa: E402

from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import SumoStateV2  # noqa: E402

REFEREE_PY = ROOT / "duck_sumo" / "v2" / "referee.py"
MARKER = "\n# >>> mjlab part <<<"
PURE_IMPORTS = {"__future__", "typing", "torch", "math", "duck_sumo.v2.constants", "duck_sumo.v2.geom"}
SETTLE = C.SETTLE_STEPS
R_RING = C.RING_RADIUS_M


def _load_head(path: Path) -> dict:
    """The file up to its mjlab marker, executed as a module namespace."""
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{path.name} must hold exactly one mjlab marker line"
    ns = {"__name__": f"{path.stem}_head", "__file__": str(path)}
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), ns)  # noqa: S102 - our own source file
    return ns


R = _load_head(REFEREE_PY)


# --- A two-duck arena driven by hand, judged by the pure referee_step --------------------------------------------


class Arena:
    """Two ducks with hand-set root states (no physics), on non-zero env origins, judged each step by
    referee_step on a fresh SumoStateV2. `count_first_bout=True` by default so draws are charged."""

    def __init__(self, n=1, sep=0.29, count_first_bout=True):
        self.n = n
        self.st = SumoStateV2.create(n, "cpu", count_first_bout=count_first_bout)
        self.origins = torch.stack((torch.arange(n) * 2.0 + 1.0, torch.full((n,), -3.0), torch.zeros(n)), -1)
        self.pos = {w: torch.zeros(n, 3) for w in ("me", "opp")}
        self.quat = {w: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1) for w in ("me", "opp")}
        self.lin = {w: torch.zeros(n, 3) for w in ("me", "opp")}
        self.ang = {w: torch.zeros(n, 3) for w in ("me", "opp")}
        self.grav = {w: torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1) for w in ("me", "opp")}
        self.touch = torch.zeros(n, dtype=torch.bool)
        self.episode_end = torch.zeros(n, dtype=torch.bool)
        self.contact_steps = torch.zeros(n, dtype=torch.int32)
        self.place("me", -sep / 2, 0.0)
        self.place("opp", sep / 2, 0.0)
        self.v = None

    def place(self, who, x, y, z=0.12, env=slice(None)):
        self.pos[who][env] = torch.tensor([x, y, z]) + self.origins[env]

    def x(self, who):
        return float(self.pos[who][0, 0] - self.origins[0, 0])

    def tilt(self, who, deg, env=slice(None)):
        t = math.radians(deg)
        self.grav[who][env] = torch.tensor([math.sin(t), 0.0, -math.cos(t)])

    def kin(self, who):
        return R["Kin"](self.pos[who], self.quat[who], self.lin[who], self.ang[who], self.grav[who])

    def step(self, k=1, move=None):
        for _ in range(k):
            if move is not None:
                move(self)
            self.v = R["referee_step"](self.st, self.touch, self.kin("me"), self.kin("opp"), self.origins,
                                       self.episode_end, R_RING, SETTLE, self.contact_steps)
        return self.v

    def run_until_outcome(self, move=None, limit=2000):
        for _ in range(limit):
            self.step(move=move)
            if bool((self.st.outcome_v2 != C.OV_NONE).any()):
                return self.v
        raise AssertionError("no outcome")


def _walk(who, dx):
    def move(a):
        a.pos[who][:, 0] += dx
    return move


# --- Module shape ------------------------------------------------------------------------------------------------


def test_pure_part_imports_only_allowed_modules():
    """Plan ground rule 6: above the marker only stdlib, torch, v2.constants and v2.geom."""
    head = REFEREE_PY.read_text().split(MARKER, 1)[0]
    found = set()
    for node in ast.walk(ast.parse(head)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module)
    assert found <= PURE_IMPORTS, found - PURE_IMPORTS


def test_bout_obs_layout_is_38_wide():
    assert R["BOUT_OBS_DIM"] == 38
    names = [name for name, _ in R["BOUT_OBS_LAYOUT"]]
    assert names[:4] == ["group", "style", "scenario", "pilot_mode"]
    assert dict(R["BOUT_OBS_LAYOUT"])["group"] == C.NUM_GROUP_CODES == 6


# --- Masks ---------------------------------------------------------------------------------------------------


def _gz(deg):
    return -math.cos(math.radians(deg))


@pytest.mark.parametrize("tilt,z,fallen,up", [
    (0.0, 0.12, False, True),      # standing
    (24.0, 0.12, False, True),     # small lean: still up
    (30.0, 0.12, False, False),    # crouch between the gates: neither
    (39.0, 0.12, False, False),
    (41.0, 0.12, True, False),     # past VelStand's 40 deg gate
    (90.0, 0.05, True, False),     # on its side
    (0.0, 0.07, True, False),      # sitting: trunk below 0.08
    (0.0, 0.085, False, False),    # low but not fallen, not up (z <= 0.09)
    (0.0, 0.095, False, True),
])
def test_raw_masks_follow_velstand_gates(tilt, z, fallen, up):
    f, u = R["raw_masks"](torch.tensor([_gz(tilt)]), torch.tensor([z]))
    assert bool(f) is fallen and bool(u) is up


def test_raw_masks_nan_is_neither():
    f, u = R["raw_masks"](torch.tensor([float("nan")]), torch.tensor([float("nan")]))
    assert not bool(f) and not bool(u)


def test_raw_masks_threshold_override():
    f, _ = R["raw_masks"](torch.tensor([_gz(30.0)]), torch.tensor([0.12]), fallen_gravity_z=_gz(20.0))
    assert bool(f)


def test_broken_mask_each_condition():
    n = 7
    pos = torch.zeros(n, 3)
    quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)
    lin, ang = torch.zeros(n, 3), torch.zeros(n, 3)
    z = torch.full((n,), 0.12)
    z[1] = C.BROKEN_Z_LOW_M - 0.01
    z[2] = C.BROKEN_Z_HIGH_M + 0.01
    lin[3, 0] = C.BROKEN_LIN_VEL_MPS + 0.1
    ang[4, 2] = C.BROKEN_ANG_VEL_RPS + 1.0
    pos[5, 0] = float("nan")
    quat[6, 1] = float("inf")
    kin = R["Kin"](pos, quat, lin, ang, torch.zeros(n, 3))
    assert R["broken_mask"](kin, z).tolist() == [False] + [True] * 6


# --- Latch and counters ----------------------------------------------------------------------------------------


def test_update_latch_15_down_25_up():
    fallen = torch.zeros(1, dtype=torch.bool)
    down, up = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    rises = falls = 0
    for k in range(1, 15):  # 14 raw-fallen steps: not yet
        down.fill_(k)
        r, f = R["update_latch"](fallen, down, up, C.FALLEN_HOLD_STEPS, C.UP_HOLD_STEPS)
        rises += int(r)
        assert not bool(fallen)
    down.fill_(15)
    r, f = R["update_latch"](fallen, down, up, C.FALLEN_HOLD_STEPS, C.UP_HOLD_STEPS)
    assert bool(fallen) and bool(r) and not bool(f)
    down.fill_(0)  # a crouch: neither raw fallen nor raw up -> held
    for _ in range(40):
        r, f = R["update_latch"](fallen, down, up, C.FALLEN_HOLD_STEPS, C.UP_HOLD_STEPS)
        assert bool(fallen) and not bool(r)
    for k in range(1, 25):  # 24 raw-up steps: still latched
        up.fill_(k)
        r, f = R["update_latch"](fallen, down, up, C.FALLEN_HOLD_STEPS, C.UP_HOLD_STEPS)
        falls += int(f)
        assert bool(fallen)
    up.fill_(25)
    r, f = R["update_latch"](fallen, down, up, C.FALLEN_HOLD_STEPS, C.UP_HOLD_STEPS)
    assert not bool(fallen) and bool(f) and rises == 0 and falls == 0


def test_falls_never_end_bouts_and_counters_count():
    a = Arena(n=1)
    a.step(30)
    a.tilt("me", 90.0)
    for k in range(1, 60):
        a.step()
        st = a.st
        assert int(st.down_held_self) == k
        assert bool(st.fallen_self) is (k >= C.FALLEN_HOLD_STEPS)
        assert int(st.outcome_v2) == C.OV_NONE  # a fall decides nothing
    st = a.st
    rise_step = 30 + C.FALLEN_HOLD_STEPS
    assert int(st.falls_self) == 1 and int(st.fall_start_self) == rise_step
    assert int(st.down_steps_self) == 59 - C.FALLEN_HOLD_STEPS + 1
    a.tilt("me", 0.0)
    for k in range(1, C.UP_HOLD_STEPS + 1):
        a.step()
        assert int(a.st.up_held_self) == k and int(a.st.down_held_self) == 0
    st = a.st
    clear_step = 30 + 59 + C.UP_HOLD_STEPS
    assert not bool(st.fallen_self) and int(st.getups_self) == 1
    # G1's t_rise: the fall's first raw-fallen step (31) to the first step of the up hold (90), not latch to latch
    fall_began, up_began = rise_step - C.FALLEN_HOLD_STEPS + 1, clear_step - C.UP_HOLD_STEPS + 1
    assert (fall_began, up_began) == (31, 90)
    assert int(st.getup_steps_self) == up_began - fall_began == clear_step - rise_step - 10
    assert int(st.down_steps_self) == clear_step - rise_step  # latched from the rise to the step before the clear
    assert int(st.falls_opp) == 0 and int(st.getups_opp) == 0 and int(st.outcome_v2) == C.OV_NONE


# --- The v1 fighters' crouch gate (user 2026-11-02, F2) -----------------------------------------------------------


def test_crouch_gate_reads_the_bouts_slot():
    slot_v1 = torch.zeros(C.LEAGUE_SLOTS, dtype=torch.bool)
    slot_v1[[C.SLOT_HOF_R4, C.SLOT_BENCH_PUSHER, 12]] = True
    slot = torch.tensor([C.SLOT_HOF_R4, 12, 13, C.SLOT_VELSTAND, C.SLOT_BENCH_PUSHER, 12, 99, -4])
    style = torch.tensor([C.STYLE_LEARNED] * 3 + [C.STYLE_CHARGER, C.STYLE_LEARNED, C.STYLE_STATUE,
                                                  C.STYLE_LEARNED, C.STYLE_LEARNED], dtype=torch.int8)
    got = R["crouch_gate"](slot_v1, slot, style)
    # out-of-range slots are clamped (never an index error): 99 -> 31 (not v1), -4 -> 0 (VelStand)
    assert got.tolist() == [True, True, False, False, True, False, False, False]
    fh, uh = R["gate_heights"](got)
    assert fh.tolist() == pytest.approx([C.V1_FALLEN_HEIGHT_M if g else C.FALLEN_HEIGHT_M for g in got.tolist()])
    assert uh.tolist() == pytest.approx([C.V1_UP_HEIGHT_M if g else C.UP_HEIGHT_M for g in got.tolist()])
    assert C.V1_FALLEN_HEIGHT_M < C.V1_UP_HEIGHT_M < C.FALLEN_HEIGHT_M < C.UP_HEIGHT_M


@pytest.mark.parametrize("tilt,z,fallen,up", [
    (10.0, 0.075, False, True),    # the v1 crouch: neither fallen nor (VelStand) up, up by the crouch gate
    (10.0, 0.055, False, True),
    (10.0, 0.048, False, False),   # deep crouch: between the backstop and the up gate
    (10.0, 0.044, True, False),    # below the backstop
    (41.0, 0.075, True, False),    # tipped past 40 deg
    (30.0, 0.075, False, False),
])
def test_raw_masks_with_the_crouch_heights(tilt, z, fallen, up):
    f, u = R["raw_masks"](torch.tensor([_gz(tilt)]), torch.tensor([z]), fallen_height=C.V1_FALLEN_HEIGHT_M,
                          up_height=C.V1_UP_HEIGHT_M)
    assert bool(f) is fallen and bool(u) is up


def _v1_arena(n=2):
    """Env 0: a v1 fighter (learned, HOF R4 slot, slot_v1 set); env 1: a VelStand-bodied charger (slot 0)."""
    a = Arena(n=n, sep=0.6)
    a.st.slot_v1[C.SLOT_HOF_R4] = True
    a.st.style[:] = torch.tensor([C.STYLE_LEARNED, C.STYLE_CHARGER][:n], dtype=torch.int8)
    a.st.slot[:] = torch.tensor([C.SLOT_HOF_R4, C.SLOT_VELSTAND][:n])
    return a


def test_v1_crouch_is_not_fallen_while_a_velstand_body_would_be():
    a = _v1_arena()
    a.step(SETTLE + 2)
    a.place("opp", 0.3, 0.0, z=0.075)       # crouching at 7.5 cm, 10 deg forward
    a.tilt("opp", 10.0)
    for k in range(1, 40):
        a.step()
        assert int(a.st.down_held_opp[0]) == 0 and not bool(a.st.fallen_opp[0])
        assert int(a.st.down_held_opp[1]) == k and bool(a.st.fallen_opp[1]) is (k >= C.FALLEN_HOLD_STEPS)
    assert a.st.falls_opp.tolist() == [0, 1]
    assert a.st.up_held_opp.tolist() == [0, 0]           # VelStand's raw up (0.09 m): the takeover's hand-back gate
    # up by the crouch gate (z > 0.05, tilt < 25) since the bout began: standing at 0.12, then crouching
    assert a.st.up_held_latch_opp.tolist() == [SETTLE + 2 + 39, 0]
    assert a.st.falls_self.tolist() == [0, 0]            # the learner keeps VelStand's gates


def test_v1_tipped_is_fallen_and_its_latch_clears_on_the_crouch_up_gate():
    a = _v1_arena()
    a.step(SETTLE + 2)
    a.place("opp", 0.3, 0.0, z=0.07)
    a.tilt("opp", 60.0)                                  # tipped over
    a.step(C.FALLEN_HOLD_STEPS)
    assert a.st.fallen_opp.tolist() == [True, True] and a.st.falls_opp.tolist() == [1, 1]
    a.tilt("opp", 10.0)                                  # back in the crouch at 7 cm
    for k in range(1, C.UP_HOLD_STEPS + 5):
        a.step()
        assert int(a.st.up_held_latch_opp[0]) == k and int(a.st.up_held_opp[0]) == 0
        assert bool(a.st.fallen_opp[0]) is (k < C.UP_HOLD_STEPS)
        assert bool(a.st.fallen_opp[1])                  # VelStand's gate: 7 cm is still fallen
    assert a.st.getups_opp.tolist() == [1, 0]
    a.place("opp", 0.3, 0.0, z=0.12)
    a.tilt("opp", 0.0)                                   # standing (VelStand under takeover): raw up for both
    a.step(C.TAKEOVER_RELEASE_UP_STEPS)
    assert a.st.up_held_opp.tolist() == [C.TAKEOVER_RELEASE_UP_STEPS] * 2


def test_v1_low_trunk_backstop():
    a = _v1_arena(n=1)
    a.step(SETTLE + 2)
    a.place("opp", 0.3, 0.0, z=C.V1_FALLEN_HEIGHT_M - 0.005)
    a.step(C.FALLEN_HOLD_STEPS)
    assert bool(a.st.fallen_opp[0]) and int(a.st.down_held_opp[0]) == C.FALLEN_HOLD_STEPS


def test_both_down_and_exit_fallen_follow_the_crouch_gate():
    a = _v1_arena()
    a.tilt("me", 90.0)                                   # the learner lies down
    a.place("opp", 0.3, 0.0, z=0.075)                    # both opponents crouch, far apart (no contact)
    a.tilt("opp", 10.0)
    a.step(C.STALL_STEPS)
    assert a.st.outcome_v2.tolist() == [C.OV_DRAW_STALL, C.OV_DRAW_BOTH_DOWN]
    b = _v1_arena()
    b.step(SETTLE + 2)
    b.touch[:] = True
    b.step()
    b.touch[:] = False
    b.place("opp", 0.6, 0.0, z=0.075)                    # pushed out in the crouch
    b.tilt("opp", 10.0)
    b.step()
    assert b.st.outcome_v2.tolist() == [C.OV_WIN, C.OV_WIN]
    assert b.st.exit_fallen.tolist() == [False, False]   # one raw-fallen step is not EXIT_FALLEN_STEPS


# --- The pin rule (user 2026-11-02, F2) ----------------------------------------------------------------------------


def _pinned_arena(n=1, **kw):
    """The learner lies down in contact from SETTLE + 5 on; returns (arena, the step its latch set)."""
    a = Arena(n=n, **kw)
    a.step(SETTLE + 5)
    a.touch[:] = True
    a.tilt("me", 90.0)
    a.step(C.FALLEN_HOLD_STEPS)
    assert bool(a.st.fallen_self.all()) and a.st.pin_steps.tolist() == [1] * n
    return a, int(a.st.bout_step[0])


def test_pin_fires_after_3_s_of_latched_down_contact():
    a, latched = _pinned_arena()
    for k in range(2, C.PIN_STEPS):
        a.step()
        assert int(a.st.pin_steps[0]) == k and int(a.st.outcome_v2[0]) == C.OV_NONE and not bool(a.st.pin[0])
    v = a.step()
    assert int(a.st.bout_step[0]) == latched + C.PIN_STEPS - 1
    assert bool(v["pin"][0]) and bool(a.st.pin[0]) and bool(a.st.draw[0]) and not bool(a.st.stall[0])
    assert int(a.st.outcome_v2[0]) == C.OV_DRAW_PIN and int(a.st.outcome[0]) == C.OUT_DRAW_STALL
    assert int(a.st.exit_how[0]) == C.HOW_NONE
    assert R["verdict_text"](C.OV_DRAW_PIN, C.HOW_NONE, False) == "DRAW pinned"


def test_pin_whatever_the_opponent_does():
    a, _ = _pinned_arena(n=3)
    a.tilt("opp", 90.0, env=1)                           # the opponent down too (a pile-up)
    a.place("opp", 0.2, 0.0, z=0.07, env=2)              # crouching on top
    a.step(C.PIN_STEPS - 1)
    assert a.st.outcome_v2.tolist() == [C.OV_DRAW_PIN] * 3


def test_pin_count_survives_a_short_gap_and_restarts_after_half_a_second():
    a, _ = _pinned_arena(n=2)
    a.step(10)                                           # 11 steps pinned
    a.touch[:] = False
    a.step(C.PIN_CONTACT_GAP_STEPS)                      # 25 steps without contact: last contact 25 steps ago
    assert a.st.pin_steps.tolist() == [11 + C.PIN_CONTACT_GAP_STEPS] * 2
    a.touch[0] = True                                    # env 0: contact again; env 1: a 26th step without
    a.step()
    assert a.st.pin_steps.tolist() == [12 + C.PIN_CONTACT_GAP_STEPS, 0]
    a.touch[:] = True
    for _ in range(C.PIN_STEPS - 13 - C.PIN_CONTACT_GAP_STEPS):
        a.step()
    assert a.st.outcome_v2.tolist() == [C.OV_NONE, C.OV_NONE]
    a.step()
    assert a.st.outcome_v2.tolist() == [C.OV_DRAW_PIN, C.OV_NONE]
    assert int(a.st.pin_steps[1]) == C.PIN_STEPS - 12 - C.PIN_CONTACT_GAP_STEPS


def test_pin_count_restarts_when_the_latch_clears():
    a, _ = _pinned_arena()
    a.step(100)
    a.tilt("me", 0.0)                                    # up again, still in contact
    for k in range(1, C.UP_HOLD_STEPS):
        a.step()
        assert int(a.st.pin_steps[0]) == 101 + k         # the latch is still set
    a.step()
    assert not bool(a.st.fallen_self[0]) and int(a.st.pin_steps[0]) == 0
    a.tilt("me", 90.0)
    a.step(C.FALLEN_HOLD_STEPS + C.PIN_STEPS - 2)
    assert int(a.st.outcome_v2[0]) == C.OV_NONE
    a.step()
    assert int(a.st.outcome_v2[0]) == C.OV_DRAW_PIN


def test_no_pin_for_a_fallen_opponent_and_a_ring_out_beats_it():
    a = Arena(n=1)
    a.step(SETTLE + 5)
    a.touch[:] = True
    a.tilt("opp", 90.0)                                  # the opponent pinned under the learner: never a draw
    a.step(C.FALLEN_HOLD_STEPS + C.PIN_STEPS + 10)
    assert int(a.st.outcome_v2[0]) == C.OV_NONE and int(a.st.pin_steps[0]) == 0
    b, _ = _pinned_arena()
    b.step(C.PIN_STEPS - 2)
    b.place("me", -0.6, 0.0)                             # pushed out on the pin's last step: a loss
    v = b.step()
    assert bool(v["loss"][0]) and not bool(v["pin"][0]) and int(b.st.outcome_v2[0]) == C.OV_LOSS


def test_pin_in_the_first_bout_ends_it_without_a_draw_reward():
    a, _ = _pinned_arena(count_first_bout=False)
    a.step(C.PIN_STEPS - 1)
    assert bool(a.st.pin[0]) and not bool(a.st.draw[0]) and int(a.st.outcome_v2[0]) == C.OV_DRAW_PIN


# --- Close gate --------------------------------------------------------------------------------------------------


def test_close_gate_standard_start_walkout_is_void():
    """A standard start at 0.29 m whose opponent walks out without ever closing: void (no free close pass)."""
    a = Arena(sep=0.29)
    a.step(SETTLE + 1)
    assert not bool(a.st.close_armed) and float(a.st.d_live0) == pytest.approx(0.29, abs=1e-5)
    assert int(a.st.steps_since_close) == C.CLOSE_WINDOW_STEPS
    v = a.run_until_outcome(_walk("opp", 0.01))
    assert bool(v["void"]) and not bool(v["win"])
    assert bool(a.st.close_armed)  # armed once the gap passed 0.30 m, but never close after that
    assert int(a.st.outcome_v2) == C.OV_VOID and int(a.st.exit_how) == C.HOW_SELF
    assert int(a.st.outcome) == C.OUT_VOID


def _approach_then_retreat(speed):
    """Close 2.5 cm from the 0.29 m start (2 cm exactly sits on the float32 boundary), then walk out at `speed`."""
    def move(a):
        if a.x("opp") > 0.1201 and not getattr(a, "closed", False):
            a.pos["opp"][:, 0] -= 0.005
        else:
            a.closed = True
            a.pos["opp"][:, 0] += speed
    return move


def test_close_gate_closing_2cm_then_exit_within_window_is_credited():
    a = Arena(sep=0.29)
    a.step(SETTLE + 1)
    v = a.run_until_outcome(_approach_then_retreat(0.01))
    assert bool(v["win"]) and bool(v["close_ok"]) and not bool(v["contact_ok"])
    assert int(a.st.outcome_v2) == C.OV_WIN and int(a.st.exit_how) == C.HOW_LED
    assert int(a.st.outcome) == C.OUT_WIN_OUT


def test_close_gate_expires_after_window():
    a = Arena(sep=0.29)
    a.step(SETTLE + 1)
    v = a.run_until_outcome(_approach_then_retreat(0.003))  # 0.155 -> 0.5 takes > 75 steps
    assert bool(v["void"]) and int(a.st.exit_how) == C.HOW_SELF


def test_close_gate_arms_on_2cm_drop_and_counts():
    a = Arena(sep=0.29)
    a.step(SETTLE + 1)
    a.place("opp", 0.145 - 0.015, 0.0)  # gap 0.275: dropped only 1.5 cm
    a.step()
    assert not bool(a.st.close_armed) and int(a.st.steps_since_close) == C.CLOSE_WINDOW_STEPS
    a.place("opp", 0.145 - 0.021, 0.0)  # gap 0.269: dropped 2.1 cm -> armed and close on the same step
    a.step()
    assert bool(a.st.close_armed) and int(a.st.steps_since_close) == 0
    a.place("opp", 0.2, 0.0)  # gap 0.345: no longer close, the clock runs and saturates
    for k in range(1, 100):
        a.step()
        assert int(a.st.steps_since_close) == min(k, C.CLOSE_WINDOW_STEPS)
    assert bool(a.st.close_armed)


def test_close_gate_hovering_pair_is_credited_after_the_grace():
    """Spec 1: an opponent that exits within 1.5 s of being within 0.30 m of the learner is a win. A pair that starts
    at 0.295 m and keeps 0.276-0.299 m apart (never closing 2 cm) used to stay unarmed, so its exit was a void; after
    CLOSE_ARM_GRACE_STEPS of live play the gate arms and the exit is credited (LED)."""
    a = Arena(sep=0.295)
    a.step(SETTLE + 1)
    assert not bool(a.st.close_armed)
    me_x = a.x("me")
    for k in range(80):
        a.place("opp", me_x + (0.285, 0.29, 0.299, 0.28)[k % 4], 0.0)
        a.step()
        assert bool(a.st.close_armed) is (k + 2 > C.CLOSE_ARM_GRACE_STEPS)
    assert int(a.st.steps_since_close) == 0
    v = a.run_until_outcome(_walk("opp", 0.02))
    assert bool(v["win"]) and bool(v["close_ok"]) and not bool(v["contact_ok"])
    assert int(a.st.outcome_v2) == C.OV_WIN and int(a.st.exit_how) == C.HOW_LED


def test_close_gate_start_gap_alone_never_credits():
    """Inside the grace the start gap does not count: a jump out of the ring 10 live steps after a 0.295 m start
    (no 2 cm closing, never past 0.30 m) is a void."""
    a = Arena(sep=0.295)
    a.step(SETTLE + 10)
    assert not bool(a.st.close_armed)
    a.place("opp", 0.6, 0.0)
    v = a.step()
    assert bool(v["void"]) and not bool(v["win"])


def test_wide_start_arms_at_once():
    a = Arena(sep=0.45)
    a.step(SETTLE)
    assert not bool(a.st.close_armed)  # never during the settle
    a.step()
    assert bool(a.st.close_armed) and float(a.st.d_live0) == pytest.approx(0.45, abs=1e-5)
    assert int(a.st.steps_since_close) == C.CLOSE_WINDOW_STEPS  # armed, not yet close
    a.place("opp", -0.225 + 0.29, 0.0)
    a.step()
    assert int(a.st.steps_since_close) == 0


# --- Verdicts ----------------------------------------------------------------------------------------------


def test_credited_win_vs_void():
    a = Arena(n=2, sep=0.45)  # wide start: armed but never close
    a.step(SETTLE + 5)
    a.touch[0] = True
    a.step()
    a.touch[0] = False
    a.place("opp", 0.6, 0.0)
    v = a.step()
    assert v["win"].tolist() == [True, False] and v["void"].tolist() == [False, True]
    assert a.st.exit_how.tolist() == [C.HOW_PUSH, C.HOW_SELF]
    assert a.st.outcome_v2.tolist() == [C.OV_WIN, C.OV_VOID]
    assert int(a.st.first_contact_step[0]) == SETTLE + 6 and int(a.st.first_contact_step[1]) == -1
    assert a.contact_steps.tolist() == [1, 0]


def test_both_out_is_loss():
    a = Arena(n=1)
    a.step(SETTLE + 3)
    a.touch[:] = True
    a.step()
    a.place("me", -0.6, 0.0)
    a.place("opp", 0.6, 0.0)
    v = a.step()
    assert bool(v["loss"]) and not bool(v["win"]) and not bool(v["void"])
    assert int(a.st.outcome_v2) == C.OV_LOSS and int(a.st.outcome) == C.OUT_LOSS_OUT
    assert int(a.st.exit_how) == C.HOW_PUSH  # the learner was pushed out (contact this second)


def test_nothing_is_judged_in_the_settle():
    a = Arena(n=1)
    a.place("opp", 0.7, 0.0)
    a.place("me", -0.7, 0.0)
    for _ in range(SETTLE):
        v = a.step()
        assert not bool(v["decided"]) and int(a.st.outcome_v2) == C.OV_NONE
    v = a.step()
    assert bool(v["loss"])  # live from bout_step = settle + 1, held or not


def test_stall_is_a_draw_and_both_down_is_its_own_code():
    a = Arena(n=2, sep=0.6)
    a.tilt("me", 90.0, env=1)
    a.tilt("opp", 90.0, env=1)
    for k in range(1, C.STALL_STEPS):
        v = a.step()
        assert not bool(v["stall"].any())
    v = a.step()  # 500 steps without contact
    assert v["stall"].tolist() == [True, True] and v["draw"].tolist() == [True, True]
    assert a.st.outcome_v2.tolist() == [C.OV_DRAW_STALL, C.OV_DRAW_BOTH_DOWN]
    assert a.st.outcome.tolist() == [C.OUT_DRAW_STALL, C.OUT_DRAW_STALL]
    assert a.st.exit_how.tolist() == [C.HOW_NONE, C.HOW_NONE]


def test_time_up_is_a_draw():
    a = Arena(n=2)
    a.tilt("me", 90.0, env=1)
    a.tilt("opp", 90.0, env=1)
    a.step(SETTLE + 40)
    a.touch[:] = True  # keep stall away
    a.episode_end[:] = True
    v = a.step()
    assert v["time_up"].tolist() == [True, True] and v["draw"].tolist() == [True, True]
    assert a.st.outcome_v2.tolist() == [C.OV_DRAW_TIME, C.OV_DRAW_BOTH_DOWN]
    assert a.st.outcome.tolist() == [C.OUT_DRAW_TIME, C.OUT_DRAW_TIME]


def test_time_up_loses_to_a_ring_out():
    a = Arena(n=1)
    a.step(SETTLE + 2)
    a.episode_end[:] = True
    a.place("me", 0.0, 0.6)
    v = a.step()
    assert bool(v["loss"]) and not bool(v["time_up"]) and not bool(v["draw"])


def test_first_bout_is_not_charged_and_eval_counts_it():
    a = Arena(n=1, sep=0.6, count_first_bout=False)
    assert bool(a.st.first_bout)
    a.step(C.STALL_STEPS)
    assert bool(a.st.stall) and not bool(a.st.draw) and int(a.st.outcome_v2) == C.OV_DRAW_STALL
    R["reset_bout"](a.st, None, a.contact_steps)
    assert not bool(a.st.first_bout)  # reset after a played bout
    a.step(C.STALL_STEPS)
    assert bool(a.st.draw)

    b = Arena(n=1, count_first_bout=False)
    R["reset_bout"](b.st, None, b.contact_steps)  # a reset before any step keeps it
    assert bool(b.st.first_bout)

    e = Arena(n=1, sep=0.6, count_first_bout=True)  # eval: envs start at episode 0
    e.step(C.STALL_STEPS)
    assert not bool(e.st.first_bout) and bool(e.st.draw)


def test_broken_ends_the_bout_without_a_verdict():
    a = Arena(n=4)
    a.step(3)
    a.place("opp", 0.1, 0.0, z=0.7, env=0)  # in the settle, flying: broken all the same
    v = a.step()
    assert v["broken"].tolist() == [True, False, False, False]
    a = Arena(n=4)
    a.step(SETTLE + 2)
    a.touch[:] = True
    a.step()
    a.place("opp", 0.6, 0.0, z=0.7, env=0)        # out, but blown up: broken, not a win
    a.pos["me"][1, 0] = float("nan")                # NaN pose: broken (radius NaN, no crash)
    a.lin["opp"][2, 1] = C.BROKEN_LIN_VEL_MPS * 2   # flung
    v = a.step()
    assert v["broken"].tolist() == [True, True, True, False]
    assert v["win"].tolist() == [False] * 4 and v["loss"].tolist() == [False] * 4
    assert v["draw"].tolist() == [False] * 4
    assert a.st.outcome_v2.tolist() == [C.OV_BROKEN] * 3 + [C.OV_NONE]
    assert a.st.outcome.tolist() == [C.OUT_NONE] * 4
    assert a.st.exit_how.tolist() == [C.HOW_NONE] * 4


def test_judge_flags_are_exclusive():
    g = torch.Generator().manual_seed(0)
    n = 4096
    b = lambda: torch.rand(n, generator=g) < 0.5  # noqa: E731
    ssc = torch.randint(0, 2 * C.STALL_STEPS, (n,), generator=g, dtype=torch.int32)
    first = b()
    v = R["judge"](b(), b(), b(), b(), torch.rand(n, generator=g) < 0.1, ssc, C.STALL_STEPS, b(), first, b())
    flags = torch.stack([v[k] for k in ("loss", "win", "void", "pin", "stall", "time_up", "broken")]).int()
    assert int(flags.sum(0).max()) <= 1 and bool(v["pin"].any())
    assert torch.equal(v["draw"], (v["pin"] | v["stall"] | v["time_up"]) & ~first)
    v0 = R["judge"](b(), b(), b(), b(), b(), ssc, C.STALL_STEPS, b(), first)   # no pin mask: never a pin
    assert not bool(v0["pin"].any())
    assert torch.equal(v["decided"], v["loss"] | v["win"] | v["void"] | v["broken"])


def test_coarse_outcome_follows_ov_to_v1():
    codes = torch.arange(len(C.OV_NAMES), dtype=torch.int8)
    for stall_flag, both_down in ((True, C.OUT_DRAW_STALL), (False, C.OUT_DRAW_TIME)):
        out = R["coarse_outcome"](codes, torch.full((len(codes),), stall_flag)).tolist()
        expected = [both_down if v1 < 0 else v1 for v1 in C.OV_TO_V1]
        assert out == expected
    assert out[C.OV_BROKEN] == C.OUT_NONE


# --- Exit labels ---------------------------------------------------------------------------------------------


def test_exit_labels_push_delayed_led_self():
    #           push   delayed led    loss-self void   running  push-edge delayed-edge led-edge
    win = torch.tensor([1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=torch.bool)
    loss = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.bool)
    void = torch.tensor([0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.bool)
    ever = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1, 1], dtype=torch.bool)
    ssc = torch.tensor([10, 60, 300, 300, 300, 5, C.PUSH_SPLIT_STEPS - 1, C.PUSH_SPLIT_STEPS,
                        C.CONTACT_CREDIT_STEPS], dtype=torch.int32)
    close = torch.tensor([0, 0, 1, 0, 0, 0, 0, 0, 1], dtype=torch.bool)
    zero = torch.zeros(9, dtype=torch.int32)
    v = {"win": win, "loss": loss, "void": void}
    how, fallen = R["exit_labels"](v, ssc, ever, close, zero, zero)
    assert how.dtype == torch.int8
    assert how.tolist() == [C.HOW_PUSH, C.HOW_DELAYED, C.HOW_LED, C.HOW_SELF, C.HOW_SELF, C.HOW_NONE,
                            C.HOW_PUSH, C.HOW_DELAYED, C.HOW_LED]
    assert not bool(fallen.any())


def test_exit_fallen_reads_the_exiting_ducks_raw_count():
    v = {"win": torch.tensor([1, 1, 0, 0, 0], dtype=torch.bool),
         "loss": torch.tensor([0, 0, 1, 1, 0], dtype=torch.bool),
         "void": torch.tensor([0, 0, 0, 0, 1], dtype=torch.bool)}
    held_self = torch.tensor([30, 30, C.EXIT_FALLEN_STEPS, C.EXIT_FALLEN_STEPS - 1, 30], dtype=torch.int32)
    held_opp = torch.tensor([C.EXIT_FALLEN_STEPS, C.EXIT_FALLEN_STEPS - 1, 30, 30, 12], dtype=torch.int32)
    z = torch.zeros(5, dtype=torch.int32)
    _, fallen = R["exit_labels"](v, z, torch.ones(5, dtype=torch.bool), torch.zeros(5, dtype=torch.bool),
                                 held_self, held_opp)
    assert fallen.tolist() == [True, False, True, False, True]


def test_opponent_standing_again_is_not_exit_fallen():
    """Latched fallen but raw up again (VelStand got it up), then pushed out: a plain push."""
    a = Arena(n=1)
    a.step(SETTLE + 2)
    a.tilt("opp", 90.0)
    a.step(20)
    assert bool(a.st.fallen_opp)
    a.tilt("opp", 0.0)
    a.step(5)
    assert bool(a.st.fallen_opp) and int(a.st.down_held_opp) == 0  # the latch holds 25 up-steps
    a.touch[:] = True
    a.step()
    a.place("opp", 0.6, 0.0)
    a.step()
    assert int(a.st.outcome_v2) == C.OV_WIN and int(a.st.exit_how) == C.HOW_PUSH
    assert not bool(a.st.exit_fallen)


def test_untouched_fallen_roll_out_is_led_and_fallen():
    a = Arena(n=1)
    a.step(SETTLE + 1)
    a.place("opp", 0.145 - 0.03, 0.0)  # close by 3 cm: armed and close
    a.step()
    a.tilt("opp", 90.0)
    v = a.run_until_outcome(_walk("opp", 0.02))  # rolls out, never touched
    assert bool(v["win"])
    assert int(a.st.exit_how) == C.HOW_LED and bool(a.st.exit_fallen)


def test_learner_pushed_out_while_fallen():
    a = Arena(n=1)
    a.step(SETTLE + 1)
    a.tilt("me", 90.0)
    a.touch[:] = True
    a.step(C.EXIT_FALLEN_STEPS)
    a.place("me", -0.6, 0.0)
    a.step()
    assert int(a.st.outcome_v2) == C.OV_LOSS and int(a.st.exit_how) == C.HOW_PUSH and bool(a.st.exit_fallen)


# --- Reset -------------------------------------------------------------------------------------------------------


OWNER_FIELDS = {  # written by other owners for the new bout before the referee's reset: never touched
    "scenario": C.SCEN_SIDE_ON, "release_self": 40, "release_opp": C.HOLD_FOREVER, "still": True,
    "start_unseen": True, "group": C.GROUP_STILL, "style": C.STYLE_STATUE, "aggr": 0.7, "pfsp_row": 33,
    "pilot_mode": C.PILOT_RETREAT, "takeover": True, "takeovers": 2, "takeover_steps": 31,
    "takeover_end_step": 17, "near_misses": 3, "nm_before_exit": True, "outcome_v2": C.OV_WIN,
    "outcome": C.OUT_WIN_OUT, "slot": 7, "cmd_paused_self": True,   # the pilot's (cleared by its own resample)
}


def test_reset_bout_resets_its_fields_and_keeps_the_owners():
    a = Arena(n=3)
    st = a.st
    for name, value in OWNER_FIELDS.items():
        getattr(st, name).fill_(value)
    a.touch[:] = True
    a.tilt("me", 90.0)
    a.tilt("opp", 90.0)
    a.step(SETTLE + 30)
    a.place("opp", 0.6, 0.0)
    a.step()
    st.tainted.fill_(True)
    st.exit_fallen.fill_(True)
    before = {name: getattr(st, name).clone() for name in OWNER_FIELDS}
    before["outcome_v2"] = st.outcome_v2.clone()
    before["outcome"] = st.outcome.clone()
    snapshot0 = {f: getattr(st, f)[0].clone() for f in ("bout_step", "falls_self", "fallen_self", "exit_how")}
    R["reset_bout"](st, ids(1, 2), a.contact_steps)
    for name in OWNER_FIELDS:
        assert torch.equal(getattr(st, name), before[name]), name
    for f, value in snapshot0.items():
        assert torch.equal(getattr(st, f)[0], value), f  # env 0 untouched
    rows = slice(1, 3)
    for name in R["_ZEROED"]:
        assert getattr(st, name)[rows].tolist() == [0, 0], name
    for name in R["_CLEARED"]:
        assert getattr(st, name)[rows].tolist() == [False, False], name
    assert st.exit_how[rows].tolist() == [C.HOW_NONE] * 2
    assert st.first_contact_step[rows].tolist() == [-1, -1]
    assert st.steps_since_close[rows].tolist() == [C.CLOSE_WINDOW_STEPS] * 2
    assert st.d_live0[rows].tolist() == [0.0, 0.0] and a.contact_steps[rows].tolist() == [0, 0]
    R["reset_bout"](st, None, a.contact_steps)
    assert st.bout_step.tolist() == [0, 0, 0]


# --- The critic's bout features --------------------------------------------------------------------------------


def _offsets():
    out, start = {}, 0
    for name, width in R["BOUT_OBS_LAYOUT"]:
        out[name] = (start, start + width)
        start += width
    return out


def test_bout_obs_on_still_bench_and_bad_codes():
    st = SumoStateV2.create(4, "cpu", bench_mode="all")
    off = _offsets()
    # env 0: a still bout (statue); env 1: a bench bout; env 2: scripted, mid-bout, close gate fresh; env 3: codes
    # out of range (a bug) must give zero rows, not a crash.
    st.group[:] = torch.tensor([C.GROUP_STILL, C.GROUP_BENCH, C.GROUP_SCRIPTED, 100], dtype=torch.int8)
    st.style[:] = torch.tensor([C.STYLE_STATUE, C.STYLE_LEARNED, C.STYLE_MATADOR, -1], dtype=torch.int8)
    st.scenario[:] = torch.tensor([C.SCEN_STILL, C.SCEN_STD, C.SCEN_BACK_EDGE, 7], dtype=torch.int8)
    st.pilot_mode[:] = torch.tensor([C.PILOT_CHARGER, C.PILOT_CIRCLER, C.PILOT_RETREAT, 4], dtype=torch.int8)
    st.still[0] = True
    st.release_opp[:] = torch.tensor([C.HOLD_FOREVER, 30, 75, 10], dtype=torch.int32)
    st.release_self[:] = torch.tensor([25, 25, 25, 60], dtype=torch.int32)
    st.bout_step[:] = torch.tensor([0, 40, 50, 30], dtype=torch.int32)
    st.steps_since_close[:] = torch.tensor([C.CLOSE_WINDOW_STEPS, 0, 15, 200], dtype=torch.int32)
    st.close_armed[2] = True
    st.contact_ever[1] = True
    st.steps_since_contact[:] = torch.tensor([0, 99, 100, 0], dtype=torch.int32)
    st.aggr[:] = torch.tensor([0.0, 0.5, 1.0, 0.25])
    st.takeover[1] = True
    st.fallen_opp[1] = True
    obs = R["bout_obs"](st)
    assert obs.shape == (4, 38) and obs.dtype == torch.float32 and bool(torch.isfinite(obs).all())

    def cols(name):
        a, b = off[name]
        return obs[:, a:b]

    assert cols("group").argmax(-1).tolist()[:3] == [C.GROUP_STILL, C.GROUP_BENCH, C.GROUP_SCRIPTED]
    assert cols("style").argmax(-1).tolist()[:3] == [C.STYLE_STATUE, C.STYLE_LEARNED, C.STYLE_MATADOR]
    assert cols("scenario").argmax(-1).tolist()[:3] == [C.SCEN_STILL, C.SCEN_STD, C.SCEN_BACK_EDGE]
    assert cols("pilot_mode").argmax(-1).tolist()[:3] == [C.PILOT_CHARGER, C.PILOT_CIRCLER, C.PILOT_RETREAT]
    for name in ("group", "style", "scenario", "pilot_mode"):
        assert cols(name)[:3].sum(-1).tolist() == [1.0, 1.0, 1.0], name
        assert float(cols(name)[3].sum()) == 0.0, name  # out-of-range code: zero row
    scal = lambda name: cols(name)[:, 0].tolist()  # noqa: E731
    assert scal("aggr") == [0.0, 0.5, 1.0, 0.25]
    assert scal("takeover") == [0.0, 1.0, 0.0, 0.0] and scal("fallen_opp") == [0.0, 1.0, 0.0, 0.0]
    assert scal("still") == [1.0, 0.0, 0.0, 0.0]
    assert scal("held_self") == [1.0, 0.0, 0.0, 1.0] and scal("held_opp") == [1.0, 0.0, 1.0, 0.0]
    assert scal("opp_lead") == pytest.approx([1.0, 0.0, 0.5, 0.0])
    assert scal("close_gate") == pytest.approx([0.0, 1.0, 0.8, 0.0])
    assert scal("close_armed") == [0.0, 0.0, 1.0, 0.0]
    assert scal("credited") == [0.0, 1.0, 1.0, 0.0]  # env 1: contact 99 steps ago; env 2: close gate


def test_one_hot_codes_never_index():
    out = R["one_hot_codes"](torch.tensor([-3, 0, 5, 6, 127], dtype=torch.int8), 6)
    assert out.tolist() == [[0.0] * 6, [1.0] + [0.0] * 5, [0.0] * 5 + [1.0], [0.0] * 6, [0.0] * 6]


def test_verdict_text():
    assert R["verdict_text"](C.OV_WIN, C.HOW_LED, True) == "WIN led [fallen]"
    assert R["verdict_text"](C.OV_LOSS, C.HOW_PUSH, False) == "LOSS push"
    assert R["verdict_text"](C.OV_DRAW_STALL, C.HOW_NONE, False) == "DRAW stall"
    assert R["verdict_text"](C.OV_VOID, C.HOW_SELF, False).startswith("VOID")
    assert R["verdict_text"](C.OV_WIN, 99, False) == "WIN ?99"


# =================================================================================================================
# The mjlab part on FakeEnv (server: needs mjlab to import the module)
# =================================================================================================================


@pytest.fixture
def ref(monkeypatch):
    pytest.importorskip("mjlab")
    for name in (C.ENV_BENCH, C.ENV_BENCH_MIN_ENVS, C.ENV_BENCH_PER_ENTRY, C.ENV_EVAL):
        monkeypatch.delenv(name, raising=False)
    import duck_sumo.v2.referee as module

    return module


PARAMS = {"ring_radius": R_RING, "settle_steps": SETTLE, "contact_sensor": "duck_contact"}


def _make_env(ref, n=3, log_bouts=False, **kw):
    """A FakeEnv with the v2 terminations in plan 5.15 order: referee, a probe standing in for the stats term
    (it records the labels before any reset), the thin verdict terms, sumo_broken."""
    from mjlab.managers import TerminationTermCfg

    env = FakeEnv(n, **kw)
    params = dict(PARAMS, log_bouts=log_bouts)
    term = ref.SumoRefereeV2(TerminationTermCfg(func=ref.SumoRefereeV2, params=params), env)
    st = env._sumo
    env.termination_manager.add("referee", term, **params)
    seen = []

    def probe(env):
        seen.append({k: getattr(st, k).clone()
                     for k in ("outcome_v2", "exit_how", "exit_fallen", "bout_step", "broken")})
        return torch.zeros(env.num_envs, dtype=torch.bool)

    env.termination_manager.add("sumo_stats", probe)
    for name in ("loss", "win", "void", "stall"):
        env.termination_manager.add(f"sumo_{name}", lambda env, _n=name: getattr(st, _n))
    env.termination_manager.add("sumo_broken", ref.sumo_broken)
    return env, term, st, seen


def test_referee_term_creates_v2_state_and_reads_origins(ref):
    env, term, st, _ = _make_env(ref, n=4)
    assert isinstance(st, SumoStateV2) and env._sumo is st
    assert float(env.scene.env_origins.abs().sum()) > 0  # non-zero origins: the radii must subtract them
    env.step()
    assert st.r_self.tolist() == pytest.approx([C.START_SEP_M / 2] * 4, abs=1e-5)
    assert st.r_opp.tolist() == pytest.approx([C.START_SEP_M / 2] * 4, abs=1e-5)
    assert st.bout_step.tolist() == [1] * 4 and not bool(term(env, **PARAMS).any())


def test_void_bout_ends_and_labels_survive_until_reset(ref):
    env, term, st, seen = _make_env(ref, n=2)
    env.reset()
    env.run(SETTLE + 1)

    def walk_out(env):
        data = env.scene["opponent"].data
        data.root_link_pos_w[0, 0] += 0.02  # env 0's opponent walks away; env 1 stays

    for _ in range(100):
        env.step(physics=walk_out)
        if bool(env.reset_buf[0]):
            break
    assert bool(env.reset_buf[0]) and not bool(env.reset_buf[1])
    last = seen[-1]
    assert last["outcome_v2"].tolist() == [C.OV_VOID, C.OV_NONE]
    assert last["exit_how"].tolist() == [C.HOW_SELF, C.HOW_NONE]
    # after env.step: the referee's reset ran (termination reset), outcome_v2 survives, exit_how is cleared
    assert st.outcome_v2.tolist() == [C.OV_VOID, C.OV_NONE] and st.exit_how.tolist() == [C.HOW_NONE] * 2
    assert st.bout_step.tolist()[0] == 0 and st.bout_step.tolist()[1] > SETTLE
    env.step()
    assert st.outcome_v2.tolist() == [C.OV_NONE, C.OV_NONE] and st.bout_step.tolist()[0] == 1


def test_contact_win_through_the_fake_sensor(ref):
    env, term, st, seen = _make_env(ref, n=2, max_episode_length=400)
    env.reset()
    env.run(SETTLE + 3)
    env.set_contact(True, env_ids=ids(0))
    env.step()
    env.set_contact(False)
    assert st.contact_ever.tolist() == [True, False] and term.contact_steps.tolist() == [1, 0]

    def shove(env):
        env.scene["opponent"].data.root_link_pos_w[:, 0] += 0.04

    for _ in range(20):
        env.step(physics=shove)
        if bool(env.reset_buf.any()):
            break
    last = seen[-1]
    assert last["outcome_v2"].tolist() == [C.OV_WIN, C.OV_VOID]
    assert last["exit_how"].tolist() == [C.HOW_PUSH, C.HOW_SELF]
    assert term.contact_steps.tolist() == [0, 0]  # reset with the bout


def test_time_up_through_the_fake_env(ref):
    env, term, st, seen = _make_env(ref, n=1, max_episode_length=SETTLE + 20)
    env.reset()
    env.set_contact(True)
    env.run(SETTLE + 20)
    assert seen[-1]["outcome_v2"].tolist() == [C.OV_DRAW_TIME]


def test_reset_order_keeps_the_new_bouts_draw(ref):
    """In mjlab's _reset_idx order the spawn event, the opponent's action reset and the learner's command reset
    write the new bout before the termination reset; the referee must leave all of it alone."""
    env, term, st, seen = _make_env(ref, n=2, max_episode_length=SETTLE + 10)

    def spawn(env, env_ids):
        st.scenario[env_ids] = C.SCEN_WIDE
        st.release_self[env_ids] = 33
        st.release_opp[env_ids] = 44
        st.still[env_ids] = True

    class Opponent:
        action_dim = 0

        def process_actions(self, actions):
            pass

        def reset(self, env_ids=None):
            st.group[env_ids] = C.GROUP_HOF
            st.style[env_ids] = C.STYLE_LEARNED
            st.pfsp_row[env_ids] = 5
            st.takeovers[env_ids] = 0

    class Pilot(FakeCommandTerm):
        def _resample_command(self, env_ids):
            st.pilot_mode[env_ids] = C.PILOT_SIDESTEP

    env.event_manager.add("reset_base", spawn)
    env.action_manager.set_term("opponent", Opponent())
    env.command_manager.add_term("twist", Pilot(env, 3))
    env.reset()
    env.run(SETTLE + 10)  # time-up resets both
    assert env.trace.index("reset:terminations:referee") > env.trace.index("reset:commands:twist")
    assert st.scenario.tolist() == [C.SCEN_WIDE] * 2 and st.release_self.tolist() == [33] * 2
    assert st.release_opp.tolist() == [44] * 2 and st.still.tolist() == [True] * 2
    assert st.group.tolist() == [C.GROUP_HOF] * 2 and st.style.tolist() == [C.STYLE_LEARNED] * 2
    assert st.pfsp_row.tolist() == [5] * 2 and st.pilot_mode.tolist() == [C.PILOT_SIDESTEP] * 2
    assert st.bout_step.tolist() == [0, 0]


def test_first_bout_with_random_episode_lengths_and_eval(ref, monkeypatch):
    env, term, st, seen = _make_env(ref, n=2, max_episode_length=SETTLE + 20)
    env.reset()
    assert st.first_bout.tolist() == [True, True]  # the wrapper's initial reset is before any step
    env.episode_length_buf[:] = torch.tensor([SETTLE + 15, 0])
    env.set_contact(True)
    env.run(5)  # env 0's truncated first bout times out
    assert seen[-1]["outcome_v2"].tolist() == [C.OV_DRAW_TIME, C.OV_NONE]
    assert st.first_bout.tolist() == [False, True]

    monkeypatch.setenv(C.ENV_EVAL, "1")
    env2, _, st2, _ = _make_env(ref, n=2)
    assert st2.first_bout.tolist() == [False, False]


def test_broken_terminates_through_sumo_broken(ref):
    env, term, st, seen = _make_env(ref, n=2)
    env.reset()
    env.run(3)

    def blow_up(env):
        env.scene["robot"].data.root_link_pos_w[1, 2] = float("nan")

    env.step(physics=blow_up)
    assert env.reset_buf.tolist() == [False, True]
    # (the real termination manager copies each term's value, termination_manager.py:111; FakeEnv keeps the
    # returned tensor itself, which the referee's reset has cleared by now, so read the probe's copy)
    assert seen[-1]["broken"].tolist() == [False, True]
    assert seen[-1]["outcome_v2"].tolist() == [C.OV_NONE, C.OV_BROKEN]


def test_v2_bout_obs_before_the_referee_exists(ref):
    env = FakeEnv(5)
    env.observation_manager.add("v2_bout", ref.v2_bout_obs, group="critic")
    env.observation_manager.sizing_call()  # observation_manager.py:440, before any termination term exists
    out = env.observation_manager.last["v2_bout"]
    assert out.shape == (5, ref.BOUT_OBS_DIM) and isinstance(env._sumo, SumoStateV2)
    st = env._sumo
    st.group[:2] = C.GROUP_STILL
    st.style[:2] = C.STYLE_STATUE
    st.release_opp[:2] = C.HOLD_FOREVER
    st.group[2] = C.GROUP_BENCH
    obs = env.observation_manager.compute()["critic"]
    assert obs.shape == (5, 38) and bool(torch.isfinite(obs).all())


def test_log_bouts_prints_one_line_per_ended_bout(ref, capsys):
    env, term, st, seen = _make_env(ref, n=2, log_bouts=True, max_episode_length=SETTLE + 6)

    class Opponent:
        action_dim = 0
        pool = SimpleNamespace(name_of=lambda slot, gen: f"r4_it1850#{slot}.{gen}")

        def process_actions(self, actions):
            pass

    env.action_manager.set_term("opponent", Opponent())
    st.slot[:] = 1
    st.slot_gen[1] = 3
    st.group[:] = C.GROUP_HOF
    st.style[:] = C.STYLE_LEARNED
    st.scenario[:] = C.SCEN_SIDE_ON
    env.reset()
    env.set_contact(True)
    env.run(SETTLE + 6)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[bout")]
    assert len(lines) == 2
    assert "r4_it1850#1.3" in lines[0] and "(learned, hof)" in lines[0] and "side_on" in lines[0]
    assert "DRAW time-up" in lines[0] and "[first bout]" in lines[0]
