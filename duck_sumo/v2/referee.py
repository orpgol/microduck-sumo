"""The v2 referee: ring-outs only (spec section 1). One termination term judges each control step, two thin
functions read its verdict, and one critic term shows the critic the bout (plan 5.1).

The rules, judged once per control step on both ducks (every threshold from duck_sumo.v2.constants):
  out       trunk xy radius from the env origin > ring_radius (referee.py:87-89 math, geom.radius_xy)
  live      after the settle: the referee's own bout_step > settle_steps. Unchanged from v1, so a duck still held
            at its start pose (a late starter, plan 5.4) can already lose
  loss      live and the learner out. Both ducks out on one step is the learner's loss (no kamikaze,
            referee.py:25-26)
  credited  the opponent was touched in the last CONTACT_CREDIT_STEPS (2 s, v1's window), OR the armed close gate
            held: the pair was closer than CLOSE_DIST_M within the last CLOSE_WINDOW_STEPS (1.5 s). The gate
            arms once the gap is >= CLOSE_DIST_M or has dropped CLOSE_ARM_DROP_M below its value at the first live
            step, so a standard start at 0.29 m is not a free close pass (critique C1-6)
  win       live, the opponent out, the learner not, and credited
  void      the same without credit: the opponent wandered out far from the learner. Ends the bout, pays nothing
  pin       live, the learner's fallen latch set in duck contact (last contact <= PIN_CONTACT_GAP_STEPS ago) for
            PIN_STEPS (3 s) straight, whatever the opponent does (user 2026-11-02): a draw, OV_DRAW_PIN. The
            count restarts when the latch clears or contact is absent for more than 0.5 s. Never for the opponent:
            a fallen opponent can still be pushed out
  stall     live, no duck contact for STALL_STEPS (10 s): a draw
  time-up   the episode's last step with nothing else decided: a draw
  broken    either duck's state blew up (non-finite, z or speed out of bounds). Ends the bout with no reward
            (plan section 12 item (c)); it is not gated on `live`
There is no down rule, no dive and no knockdown (spec section 1). Falls never end a bout. The referee still
counts them for the get-up path: raw fallen / raw up per duck with VelStand's own gates (velstand cfg :259,
:264-265 fallen = tilt > 40 deg or trunk z < 0.08; :276-277 up = tilt < 25 deg and z > 0.09), consecutive-step
counts (`down_held_*`, `up_held_*`, the referee.py:180 `add_(1).mul_(raw)` pattern), and a 15-down / 25-up
latch `fallen_*` that means "fallen" for the stats, the critic and the replay. The opponent term's VelStand
takeover reads `fallen_opp` (rising edge) and `up_held_opp` (release), never the latch's clear. The body-ground
sensors stay in the scene but are not part of the rule (a bow can put the jaw on the floor).

The v1 fighters' crouch gate (user 2026-11-02). R3/R4/aware1 fight in a low crouch, under VelStand's 0.08 m, so in a
bout whose opponent is one of them (`crouch_gate`: a learned style on a league slot with slot_v1) the opponent is
raw fallen only when tipped past 40 deg or below V1_FALLEN_HEIGHT_M, and its latch clears after UP_HOLD_STEPS at
tilt < 25 deg and z > V1_UP_HEIGHT_M (`up_held_latch_opp`), so `down_held_opp`, `fallen_opp` (takeover start,
stats, critic, replay), exit_fallen and the draw_both_down label all follow the crouch gate. `up_held_opp` keeps
VelStand's raw up for every bout: VelStand drives a taken-over v1 body and stands at 0.118 m. The learner, the
statue and every VelStand-bodied opponent keep VelStand's gates.

Each ending bout gets three labels (plan 5.1 steps 9-10, critique C2-11):
  outcome_v2   OV_* code: what ended it (both-down = a stall or time-up with both latches set; pin = the pin
               rule)
  exit_how     for wins, losses and voids: PUSH (contact < PUSH_SPLIT_STEPS before the exit), else DELAYED
               (contact credit), else LED (close gate only), else SELF. A win is never SELF; a void always is
  exit_fallen  the exiting duck was raw-fallen for the last EXIT_FALLEN_STEPS steps (raw counts, not the latch:
               an opponent already standing again is not "fallen")
and `outcome` (the v1 field) gets the coarse v1 code through OV_TO_V1, BROKEN mapped to OUT_NONE.

Lifetime of the labels. `outcome_v2` and `outcome` are rewritten on every referee call (OV_NONE / OUT_NONE while a
bout runs) and left alone by `reset`, so a caller can read after env.step() how each env's bout ended (the v1
contract, referee.py:12-13). `exit_how` / `exit_fallen` are also rewritten on every call, but `reset` clears them
with the verdict flags (plan 5.1 reset list), so read them before the reset: the stats term (a termination term,
right after this one) and the recorder's record_pre_reset (manager_based_rl_env.py:439) do.

Where it runs (mjlab 1.3.0, plan section 4): the first termination (manager_based_rl_env.py:429), so env._sumo is
updated before the thin terms, the stats term and the rewards (:433) read it. Derived kinematics are one physics
substep stale there (:427-428), as in v1. `reset` runs in the termination reset (_reset_idx, :578), after the
spawn event, the opponent's action reset and the pilots' command resets have written the new bout's scenario,
releases, draw and pilot mode, which it never touches. The referee writes no log keys (the stats term does).

Layout of this file: the pure-torch rules come first (tests/v2/test_referee_v2.py executes only the part above the
marker on the laptop's Python 3.9 + torch 2.5, the tests/test_brain.py:27-32 convention); the mjlab part follows
its marker line. No host sync on the step path: masks and torch.where only (plan ground rule 5). No index is
computed: the one-hots compare codes against a range, so an out-of-range code gives an all-zero row, never a
device-side assert (ground rule 10).
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Tuple, Union

import torch

from duck_sumo.v2.constants import (
    BROKEN_ANG_VEL_RPS,
    BROKEN_LIN_VEL_MPS,
    BROKEN_Z_HIGH_M,
    BROKEN_Z_LOW_M,
    CLOSE_ARM_DROP_M,
    CLOSE_ARM_GRACE_STEPS,
    CLOSE_DIST_M,
    CLOSE_WINDOW_STEPS,
    CONTACT_CREDIT_STEPS,
    EXIT_FALLEN_STEPS,
    FALLEN_GRAVITY_Z,
    FALLEN_HEIGHT_M,
    FALLEN_HOLD_STEPS,
    GROUP_NAMES,
    HOW_DELAYED,
    HOW_LED,
    HOW_NAMES,
    HOW_NONE,
    HOW_PUSH,
    HOW_SELF,
    LEAD_STEPS,
    NUM_GROUP_CODES,
    OUT_DRAW_STALL,
    OUT_DRAW_TIME,
    OUT_NONE,
    OV_BROKEN,
    OV_DRAW_BOTH_DOWN,
    OV_DRAW_PIN,
    OV_DRAW_STALL,
    OV_DRAW_TIME,
    OV_LOSS,
    OV_NAMES,
    OV_NONE,
    OV_TO_V1,
    OV_VOID,
    OV_WIN,
    PILOT_NAMES,
    PIN_CONTACT_GAP_STEPS,
    PIN_STEPS,
    PUSH_SPLIT_STEPS,
    SCENARIO_LABELS,
    SCENARIO_NAMES,
    STALL_STEPS,
    STYLE_LEARNED,
    STYLE_NAMES,
    UP_GRAVITY_Z,
    UP_HEIGHT_M,
    UP_HOLD_STEPS,
    V1_FALLEN_HEIGHT_M,
    V1_UP_HEIGHT_M,
)
from duck_sumo.v2.geom import radius_xy

Tensor = torch.Tensor

# v2_bout_obs columns, in order (plan 5.1): four one-hots over non-negative codes, then 11 scalars.
BOUT_OBS_LAYOUT = (
    ("group", NUM_GROUP_CODES),          # scripted, history, recent, hof, bench, still
    ("style", len(STYLE_NAMES)),         # 8 scripted styles, learned, statue
    ("scenario", len(SCENARIO_NAMES)),   # 7 start scenarios (opp_edge, code 7, reads an all-zero row)
    ("pilot_mode", len(PILOT_NAMES)),    # the learner's camera-pilot mode
    ("aggr", 1), ("takeover", 1), ("fallen_self", 1), ("fallen_opp", 1), ("still", 1),
    ("held_self", 1), ("held_opp", 1),
    ("opp_lead", 1),                     # clamp((release_opp - bout_step) / LEAD_STEPS[1], 0, 1)
    ("close_gate", 1),                   # 1 - clamp(steps_since_close / CLOSE_WINDOW_STEPS, 0, 1)
    ("close_armed", 1), ("credited", 1),
)
BOUT_OBS_DIM = sum(width for _, width in BOUT_OBS_LAYOUT)   # 38


class Kin(NamedTuple):
    """One duck's root state as the referee reads it, world frame unless named _b (mjlab EntityData names,
    entity/data.py:448-600)."""

    pos_w: Tensor        # (n, 3) root_link_pos_w
    quat_w: Tensor       # (n, 4) root_link_quat_w, wxyz
    lin_vel_w: Tensor    # (n, 3) root_link_lin_vel_w
    ang_vel_b: Tensor    # (n, 3) root_link_ang_vel_b
    gravity_b: Tensor    # (n, 3) projected_gravity_b: (0, 0, -1) upright


# --- Per-duck masks -------------------------------------------------------------------------------------------


Height = Union[float, Tensor]


def raw_masks(g_z: Tensor, z: Tensor, fallen_gravity_z: float = FALLEN_GRAVITY_Z,
              fallen_height: Height = FALLEN_HEIGHT_M, up_height: Height = UP_HEIGHT_M) -> Tuple[Tensor, Tensor]:
    """(raw_fallen, raw_up), (n,) bool each, from projected gravity z and the trunk height above the env origin.

    raw_fallen = (g_z > FALLEN_GRAVITY_Z) | (z < FALLEN_HEIGHT_M): VelStand's fallen gate (velstand cfg :259,
    :264-265; g_z = -cos(tilt), so g_z > -cos 40 deg is tilt > 40 deg, the `_fallen_mask` test of microduck
    mdp.py:552-569 written on gravity). raw_up = (g_z < UP_GRAVITY_Z) & (z > UP_HEIGHT_M): VelStand's "recovery
    complete" (velstand cfg :276-277). The two never hold together; a crouch between 25 and 40 deg is neither.
    A non-finite input gives False for both (comparisons with NaN are False). `fallen_height` / `up_height` (a float
    or an (n,) tensor) replace the two heights: the v1 crouch gate (`gate_heights`) passes 0.045 / 0.05 per env."""
    fallen = (g_z > fallen_gravity_z) | (z < fallen_height)
    up = (g_z < UP_GRAVITY_Z) & (z > up_height)
    return fallen, up


def crouch_gate(slot_v1: Tensor, slot: Tensor, style: Tensor) -> Tensor:
    """(n,) bool: this bout's opponent is a v1 fighter (a learned style on a league slot whose slot_v1 is set: the
    archive's R3/R4/aware1 history, HOF R4/aware1, the bench r4_pusher), so its fallen gate is the crouch gate. A
    gather of the per-slot flag at the bout's slot, clamped into range (ground rule 10); no host sync."""
    idx = slot.long().clamp(0, slot_v1.numel() - 1)
    return slot_v1.bool()[idx] & (style.long() == STYLE_LEARNED)


def gate_heights(crouch: Tensor) -> Tuple[Tensor, Tensor]:
    """(fallen_height, up_height), (n,) float each: V1_FALLEN_HEIGHT_M / V1_UP_HEIGHT_M where `crouch`, else
    VelStand's FALLEN_HEIGHT_M / UP_HEIGHT_M (module docstring: the v1 fighters' crouch gate)."""
    fallen_h = torch.where(crouch, torch.full_like(crouch, V1_FALLEN_HEIGHT_M, dtype=torch.float32),
                           torch.full_like(crouch, FALLEN_HEIGHT_M, dtype=torch.float32))
    up_h = torch.where(crouch, torch.full_like(crouch, V1_UP_HEIGHT_M, dtype=torch.float32),
                       torch.full_like(crouch, UP_HEIGHT_M, dtype=torch.float32))
    return fallen_h, up_h


def broken_mask(kin: Kin, z: Tensor) -> Tensor:
    """(n,) bool: this duck's state blew up: any non-finite pose or velocity, trunk z (above the env origin) outside
    [BROKEN_Z_LOW_M, BROKEN_Z_HIGH_M], |v| > BROKEN_LIN_VEL_MPS or |omega| > BROKEN_ANG_VEL_RPS."""
    finite = (torch.isfinite(kin.pos_w).all(dim=-1) & torch.isfinite(kin.quat_w).all(dim=-1)
              & torch.isfinite(kin.lin_vel_w).all(dim=-1) & torch.isfinite(kin.ang_vel_b).all(dim=-1))
    return (~finite | (z < BROKEN_Z_LOW_M) | (z > BROKEN_Z_HIGH_M)
            | (kin.lin_vel_w.norm(dim=-1) > BROKEN_LIN_VEL_MPS)
            | (kin.ang_vel_b.norm(dim=-1) > BROKEN_ANG_VEL_RPS))


def update_latch(fallen: Tensor, down_held: Tensor, up_held: Tensor, fallen_hold: int,
                 up_hold: int) -> Tuple[Tensor, Tensor]:
    """The stats latch, in place on `fallen`: set once `down_held >= fallen_hold` (consecutive raw-fallen steps),
    cleared once `up_held >= up_hold` (consecutive raw-up steps), held in between. Returns (rising, falling), the
    bool masks of this step's edges. Set and clear never fire together (raw fallen and raw up are exclusive)."""
    old = fallen.clone()
    fallen.logical_or_(down_held >= fallen_hold).logical_and_(up_held < up_hold)
    return fallen & ~old, old & ~fallen


def update_pin(pin_steps: Tensor, fallen_self: Tensor, contact_ever: Tensor, steps_since_contact: Tensor,
               pin_hold: int = PIN_STEPS, gap: int = PIN_CONTACT_GAP_STEPS) -> Tensor:
    """The pin count, in place on `pin_steps`: +1 on a step with the learner's fallen latch set and duck contact
    within the last `gap` steps (steps_since_contact <= gap, after this step's contact update), else back to 0, so
    it restarts when the latch clears or contact is absent for more than gap steps. Returns the (n,) bool mask
    `pin_steps >= pin_hold`: the learner has been pinned for pin_hold straight steps (judge ends the bout)."""
    pressed = fallen_self.bool() & contact_ever.bool() & (steps_since_contact <= gap)
    pin_steps.add_(1).mul_(pressed)
    return pin_steps >= pin_hold


def update_close_gate(steps_since_close: Tensor, close_armed: Tensor, d: Tensor, d_live0: Tensor, live: Tensor,
                      first_live: Tensor, grace: Optional[Tensor] = None) -> None:
    """The armed close gate, in place (plan 5.1 step 7). `d` is the trunk xy gap this step.

    d_live0 takes the gap at the first live step. The gate arms (and stays armed) on a live step with
    d >= CLOSE_DIST_M or d <= d_live0 - CLOSE_ARM_DROP_M, or once `grace` (n,) bool holds (the caller passes bout_step
    > settle + CLOSE_ARM_GRACE_STEPS): a standard start at 0.29 m arms once the pair has closed by 2 cm, separated
    past 0.30 m, or stayed live for 0.5 s; a wide start arms at once. So the start gap alone never credits a walk-out
    (the gap opens past 0.30 m before the grace ends), while a pair that keeps hovering inside 0.30 m without closing
    2 cm is credited as the spec's rule says (an exit within 1.5 s of being within 0.30 m). steps_since_close counts
    up to CLOSE_WINDOW_STEPS and is zeroed on every live, armed step with d < CLOSE_DIST_M, so "the gap was under 0.30
    m (after arming) within the last 1.5 s" is exactly steps_since_close < CLOSE_WINDOW_STEPS, with no ring buffer.
    Arming is applied first, so the step that closes the 2 cm is itself a close step."""
    d_live0.copy_(torch.where(first_live, d, d_live0))
    arm = (d >= CLOSE_DIST_M) | (d <= d_live0 - CLOSE_ARM_DROP_M)
    if grace is not None:
        arm = arm | grace
    close_armed.logical_or_(live & arm)
    steps_since_close.add_(1).clamp_(max=CLOSE_WINDOW_STEPS).masked_fill_(live & close_armed & (d < CLOSE_DIST_M), 0)


def credit(contact_ever: Tensor, steps_since_contact: Tensor,
           steps_since_close: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """(contact_ok, close_ok, credited), (n,) bool each: contact within CONTACT_CREDIT_STEPS (v1's 2 s window,
    referee.py:196), the close gate within CLOSE_WINDOW_STEPS, and either. An opponent exit is a win when credited,
    else a void."""
    contact_ok = contact_ever & (steps_since_contact < CONTACT_CREDIT_STEPS)
    close_ok = steps_since_close < CLOSE_WINDOW_STEPS
    return contact_ok, close_ok, contact_ok | close_ok


# --- The verdict --------------------------------------------------------------------------------------------


def judge(live: Tensor, out_self: Tensor, out_opp: Tensor, credited: Tensor, broken: Tensor,
          steps_since_contact: Tensor, stall_steps: int, time_up: Tensor, first_bout: Tensor,
          pinned: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """This step's verdict, (n,) bool masks keyed loss, win, void, pin, stall, time_up, draw, broken, decided.

    `time_up` is the raw "episode at its last step" flag (episode_length_buf >= max_episode_length); the returned
    time_up is that flag with nothing else decided. `pinned` is update_pin's mask (None: never). loss, win, void,
    pin, stall, time_up and broken are mutually exclusive (priority broken > loss > win > void > pin > stall >
    time-up; pin needs contact within 0.5 s, so it never meets a stall anyway). draw = (pin | stall | time_up) &
    ~first_bout, the draw-reward flag (it overlaps stall and pin, as in v1, referee.py:4-9, 206)."""
    loss = live & out_self & ~broken
    opp_out = live & out_opp & ~loss & ~broken
    win = opp_out & credited
    void = opp_out & ~credited
    decided = loss | win | void | broken
    pin = live & pinned.bool() & ~decided if pinned is not None else torch.zeros_like(decided)
    stall = live & (steps_since_contact >= stall_steps) & ~decided & ~pin
    time_up = time_up & ~decided & ~pin & ~stall
    draw = (pin | stall | time_up) & ~first_bout
    return {"loss": loss, "win": win, "void": void, "pin": pin, "stall": stall, "time_up": time_up, "draw": draw,
            "broken": broken, "decided": decided}


def outcome_code(v: Dict[str, Tensor], fallen_self: Tensor, fallen_opp: Tensor) -> Tensor:
    """(n,) int8 OV_* code of this step's verdict `v` (judge's dict); OV_NONE while the bout runs. A stall or time-up
    with both ducks' fallen latches set is OV_DRAW_BOTH_DOWN (fallen_opp by the opponent's bout gate: a crouching v1
    fighter is not down); the pin rule is OV_DRAW_PIN. The masks are exclusive; they are written lowest priority
    first all the same (the referee.py:208-216 pattern)."""
    code = torch.zeros_like(v["win"], dtype=torch.int8)
    code.masked_fill_(v["time_up"], OV_DRAW_TIME)
    code.masked_fill_(v["stall"], OV_DRAW_STALL)
    code.masked_fill_((v["stall"] | v["time_up"]) & fallen_self & fallen_opp, OV_DRAW_BOTH_DOWN)
    if "pin" in v:
        code.masked_fill_(v["pin"], OV_DRAW_PIN)
    code.masked_fill_(v["void"], OV_VOID)
    code.masked_fill_(v["win"], OV_WIN)
    code.masked_fill_(v["loss"], OV_LOSS)
    code.masked_fill_(v["broken"], OV_BROKEN)
    return code


def coarse_outcome(outcome_v2: Tensor, stall: Tensor) -> Tensor:
    """(n,) int8 v1 OUT_* code of each OV_* code, through OV_TO_V1: a both-down draw becomes OUT_DRAW_STALL where
    `stall`, else OUT_DRAW_TIME (its -1 sentinel); BROKEN becomes OUT_NONE, so v1 tooling never counts it.
    Masked fills, not a table lookup, so no index is computed."""
    code = torch.full_like(outcome_v2, OUT_NONE)
    for ov, v1 in enumerate(OV_TO_V1):
        if ov == OV_NONE:
            continue
        here = outcome_v2 == ov
        if v1 < 0:
            code.masked_fill_(here & stall, OUT_DRAW_STALL)
            code.masked_fill_(here & ~stall, OUT_DRAW_TIME)
        else:
            code.masked_fill_(here, v1)
    return code


def exit_labels(v: Dict[str, Tensor], steps_since_contact: Tensor, contact_ever: Tensor, close_ok: Tensor,
                down_held_self: Tensor, down_held_opp: Tensor) -> Tuple[Tensor, Tensor]:
    """(exit_how int8, exit_fallen bool) for this step's wins, losses and voids; (HOW_NONE, False) elsewhere.

    exit_how, highest first: PUSH if contact_ever and steps_since_contact < PUSH_SPLIT_STEPS (contact in the last
    1 s), DELAYED if the contact credit holds (1-2 s), LED if the close gate holds, else SELF. exit_fallen: the
    exiting duck (the learner on a loss, the opponent on a win or void) has been raw-fallen for at least
    EXIT_FALLEN_STEPS straight steps. Spec names (spec section 6): pushed out = PUSH; led out / dodge = LED & not
    fallen; pushed out while fallen = fallen & (PUSH | DELAYED)."""
    exits = v["win"] | v["loss"] | v["void"]
    contact_ok = contact_ever & (steps_since_contact < CONTACT_CREDIT_STEPS)
    push = contact_ever & (steps_since_contact < PUSH_SPLIT_STEPS)
    how = torch.full_like(steps_since_contact, HOW_SELF, dtype=torch.int8)
    how.masked_fill_(close_ok, HOW_LED)
    how.masked_fill_(contact_ok, HOW_DELAYED)
    how.masked_fill_(push, HOW_PUSH)
    how.masked_fill_(~exits, HOW_NONE)
    held = torch.where(v["loss"], down_held_self, down_held_opp)
    return how, exits & (held >= EXIT_FALLEN_STEPS)


def referee_step(st, touch: Tensor, me: Kin, opp: Kin, origins: Tensor, episode_end: Tensor, ring_radius: float,
                 settle_steps: int, contact_steps: Tensor) -> Dict[str, Tensor]:
    """One referee call on the shared state `st` (a SumoStateV2), in place, in the order of plan 5.1:
    bout clock, contact, radii and gap, broken guard, raw fallen/up counts with the latch and its counters (the
    opponent's by its bout gate, `crouch_gate`), the pin count, close gate, verdict, outcome codes, exit labels.

    `touch` (n,) bool is any duck-to-duck contact this step; `me` / `opp` the two ducks' root states; `origins`
    env.scene.env_origins (n, 3); `episode_end` (n,) bool the raw time-up flag; `contact_steps` (n,) int32 the
    caller's per-bout contact-step count (the referee keeps it privately). Returns judge's dict plus contact_ok,
    close_ok and credited (for tests and the play log)."""
    st.bout_step.add_(1)

    # Duck-to-duck contact (referee.py:162-168).
    st.contact_now.copy_(touch)
    st.steps_since_contact.add_(1).masked_fill_(touch, 0)
    st.first_contact_step.copy_(torch.where(touch & ~st.contact_ever, st.bout_step, st.first_contact_step))
    st.contact_ever.logical_or_(touch)
    contact_steps.add_(touch.to(torch.int32))

    # Radii, the trunk gap, the broken guard.
    st.r_self.copy_(radius_xy(me.pos_w, origins))
    st.r_opp.copy_(radius_xy(opp.pos_w, origins))
    d = (opp.pos_w[:, :2] - me.pos_w[:, :2]).norm(dim=-1)
    z_self = me.pos_w[:, 2] - origins[:, 2]
    z_opp = opp.pos_w[:, 2] - origins[:, 2]
    st.broken.copy_(broken_mask(me, z_self) | broken_mask(opp, z_opp))

    # Falls and get-ups, per duck: raw counts, the 15/25 latch, its edges into the counters. The opponent of a v1
    # fighter's bout is fallen and up by the crouch gate (module docstring); up_held_opp keeps VelStand's raw up,
    # the takeover's hand-back gate, for every bout.
    crouch = crouch_gate(st.slot_v1, st.slot, st.style)
    for kin, z, side in ((me, z_self, "self"), (opp, z_opp, "opp")):
        down_held, up_held = getattr(st, "down_held_" + side), getattr(st, "up_held_" + side)
        fallen, fall_start = getattr(st, "fallen_" + side), getattr(st, "fall_start_" + side)
        g_z = kin.gravity_b[:, 2]
        raw_fallen, raw_up = raw_masks(g_z, z)
        latch_up_held = up_held
        if side == "opp":
            fallen_h, up_h = gate_heights(crouch)
            raw_fallen, gate_up = raw_masks(g_z, z, fallen_height=fallen_h, up_height=up_h)
            latch_up_held = st.up_held_latch_opp
            latch_up_held.add_(1).mul_(gate_up)
        down_held.add_(1).mul_(raw_fallen)
        up_held.add_(1).mul_(raw_up)
        rising, falling = update_latch(fallen, down_held, latch_up_held, FALLEN_HOLD_STEPS, UP_HOLD_STEPS)
        getattr(st, "falls_" + side).add_(rising.to(torch.int32))
        getattr(st, "getups_" + side).add_(falling.to(torch.int32))
        # time to get up = G1's t_rise (getup_gate.py:396-397): from the fall's first raw-fallen step (the latch
        # set FALLEN_HOLD_STEPS - 1 steps later, at fall_start) to the first step of the UP_HOLD_STEPS raw-up hold
        # that clears it (now - UP_HOLD_STEPS + 1); latch to latch would read 10 steps (0.2 s) longer than G1
        getattr(st, "getup_steps_" + side).add_((st.bout_step - fall_start - (UP_HOLD_STEPS - FALLEN_HOLD_STEPS))
                                                * falling)
        fall_start.copy_(torch.where(rising, st.bout_step, fall_start))
        getattr(st, "down_steps_" + side).add_(fallen.to(torch.int32))

    # The pin count (learner only): its latch set in duck contact.
    pinned = update_pin(st.pin_steps, st.fallen_self, st.contact_ever, st.steps_since_contact)

    # Live from the settle on; the close gate.
    live = st.bout_step > settle_steps
    first_live = st.bout_step == settle_steps + 1
    update_close_gate(st.steps_since_close, st.close_armed, d, st.d_live0, live, first_live,
                      grace=st.bout_step > settle_steps + CLOSE_ARM_GRACE_STEPS)

    # The verdict and its labels.
    contact_ok, close_ok, credited = credit(st.contact_ever, st.steps_since_contact, st.steps_since_close)
    v = judge(live, st.r_self > ring_radius, st.r_opp > ring_radius, credited, st.broken, st.steps_since_contact,
              STALL_STEPS, episode_end, st.first_bout, pinned)
    for name in ("loss", "win", "void", "pin", "stall", "draw"):
        getattr(st, name).copy_(v[name])
    st.outcome_v2.copy_(outcome_code(v, st.fallen_self, st.fallen_opp))
    st.outcome.copy_(coarse_outcome(st.outcome_v2, v["stall"]))
    how, exit_fallen = exit_labels(v, st.steps_since_contact, st.contact_ever, close_ok, st.down_held_self,
                                   st.down_held_opp)
    st.exit_how.copy_(how)
    st.exit_fallen.copy_(exit_fallen)
    v.update(contact_ok=contact_ok, close_ok=close_ok, credited=credited)
    return v


_ZEROED = ("bout_step", "down_held_self", "down_held_opp", "up_held_self", "up_held_opp", "up_held_latch_opp",
           "steps_since_contact", "falls_self", "falls_opp", "getups_self", "getups_opp", "getup_steps_self",
           "getup_steps_opp", "down_steps_self", "down_steps_opp", "fall_start_self", "fall_start_opp", "pin_steps")
_CLEARED = ("fallen_self", "fallen_opp", "contact_now", "contact_ever", "tainted", "loss", "win", "void", "pin",
            "stall", "draw", "broken", "close_armed", "exit_fallen")


def reset_bout(st, env_ids=None, contact_steps: Optional[Tensor] = None) -> None:
    """Start a new bout for `env_ids` (None = all) on the shared state, in place (plan 5.1 reset list).

    first_bout stays True only for a reset before any step (referee.py:328; it starts False in eval, so eval's
    first bouts count). Zeroes the bout clock, the raw counts, steps_since_contact, the fall / get-up counters and
    the pin count; clears the latches, contact, the verdict flags, tainted, broken, close_armed and the exit labels;
    sets
    first_contact_step to -1, steps_since_close to CLOSE_WINDOW_STEPS (no close pass yet) and d_live0 to 0.
    Never touches what the other owners wrote for the new bout earlier in the same _reset_idx: scenario,
    release_*, still, start_unseen, group, style, aggr, pfsp_row, pilot_mode, takeover*, near_misses; nor
    outcome_v2 / outcome (rewritten on every call, module docstring)."""
    ids = slice(None) if env_ids is None else env_ids
    st.first_bout[ids] &= st.bout_step[ids] == 0
    for name in _ZEROED:
        getattr(st, name)[ids] = 0
    if contact_steps is not None:
        contact_steps[ids] = 0
    for name in _CLEARED:
        getattr(st, name)[ids] = False
    st.exit_how[ids] = HOW_NONE
    st.d_live0[ids] = 0.0
    st.first_contact_step[ids] = -1
    st.steps_since_close[ids] = CLOSE_WINDOW_STEPS


# --- The critic's view of the bout ------------------------------------------------------------------------------


def one_hot_codes(code: Tensor, width: int) -> Tensor:
    """(n, width) float one-hot of the integer codes `code` (n,), by comparison with range(width): no index is
    computed, so a code outside [0, width) gives an all-zero row instead of an error or a CUDA assert."""
    return (code.long().unsqueeze(-1) == torch.arange(width, device=code.device)).float()


def bout_obs(st) -> Tensor:
    """(n, BOUT_OBS_DIM = 38) float: the bout as the critic sees it, columns in BOUT_OBS_LAYOUT order.

    The opponent's group, style, scenario and the learner's pilot mode as one-hots; aggression; takeover; both
    fallen latches; still; whether each duck is still held at its start pose (bout_step < release, the test the
    hold actions apply on the next step, plan 5.4); the opponent's remaining head start
    clamp((release_opp - bout_step) / LEAD_STEPS[1], 0, 1) (a statue's HOLD_FOREVER reads 1); the close gate
    1 - clamp(steps_since_close / CLOSE_WINDOW_STEPS, 0, 1); close_armed; credited. The last three let the critic
    value an untouched exit (a win or a void) correctly (critique C2-19)."""
    step = st.bout_step
    lead = ((st.release_opp.float() - step.float()) / float(LEAD_STEPS[1])).clamp(0.0, 1.0)
    gate = 1.0 - (st.steps_since_close.float() / float(CLOSE_WINDOW_STEPS)).clamp(0.0, 1.0)
    _, _, credited = credit(st.contact_ever, st.steps_since_contact, st.steps_since_close)
    scalars = torch.stack((
        st.aggr.float(), st.takeover.float(), st.fallen_self.float(), st.fallen_opp.float(), st.still.float(),
        (step < st.release_self).float(), (step < st.release_opp).float(), lead, gate, st.close_armed.float(),
        credited.float(),
    ), dim=-1)
    return torch.cat((
        one_hot_codes(st.group, NUM_GROUP_CODES),
        one_hot_codes(st.style, len(STYLE_NAMES)),
        one_hot_codes(st.scenario, len(SCENARIO_NAMES)),
        one_hot_codes(st.pilot_mode, len(PILOT_NAMES)),
        scalars,
    ), dim=-1)


# --- The play log's words (host side) ---------------------------------------------------------------------------

_OV_WORDS = {OV_WIN: "WIN", OV_LOSS: "LOSS", OV_DRAW_BOTH_DOWN: "DRAW both down", OV_DRAW_STALL: "DRAW stall",
             OV_DRAW_TIME: "DRAW time-up", OV_VOID: "VOID (no credit)", OV_BROKEN: "BROKEN (physics)",
             OV_DRAW_PIN: "DRAW pinned"}


def name_at(names, code: int) -> str:
    """names[code], or "?<code>" when the code is out of range (log text only, never an index on device)."""
    return names[code] if 0 <= code < len(names) else f"?{code}"


def verdict_text(code: int, how: int, fallen: bool) -> str:
    """One bout's outcome in words, e.g. "WIN led [fallen]", "LOSS push", "DRAW stall", "VOID (no credit)"."""
    words = _OV_WORDS.get(code, name_at(OV_NAMES, code))
    if code in (OV_WIN, OV_LOSS):
        words += " " + name_at(HOW_NAMES, how)
    return words + (" [fallen]" if fallen else "")


# >>> mjlab part <<<
# Everything below needs mjlab (Python >= 3.10). tests/v2/test_referee_v2.py executes only the part above the marker
# on the laptop; its FakeEnv tests import the whole module where mjlab is installed.

from mjlab.managers import ManagerTermBase  # noqa: E402

from duck_sumo.v2.state import sumo_state_v2  # noqa: E402


def _kin(data) -> Kin:
    """A duck's root state from its mjlab EntityData (entity/data.py:448-600)."""
    return Kin(data.root_link_pos_w, data.root_link_quat_w, data.root_link_lin_vel_w, data.root_link_ang_vel_b,
               data.projected_gravity_b)


class SumoRefereeV2(ManagerTermBase):
    """The bout's judge, the first termination term. It never ends an episode itself (it returns its own all-False
    tensor, referee.py:221): it updates env._sumo, and the thin terms after it (the v1 sumo_loss, sumo_win,
    sumo_void and stall, referee.py:358-378, and sumo_broken here) end the episode on its verdict, so
    Episode_Termination/* counts each outcome by name.

    Params (cfg.params, passed again with every call): ring_radius, settle_steps, contact_sensor (resolved in
    __init__), log_bouts (play only: one stdout line per ended bout, a host sync). Every other threshold comes from
    duck_sumo.v2.constants, so the cfg dump stays readable (plan 5.15)."""

    def __init__(self, cfg, env):
        self._st = sumo_state_v2(env)  # first, before anything else touches env._sumo (plan section 3)
        super().__init__(env)
        self._robot, self._opponent = env.scene["robot"], env.scene["opponent"]
        self._contact = env.scene[cfg.params["contact_sensor"]]
        n, device = env.num_envs, env.device
        self._never = torch.zeros(n, dtype=torch.bool, device=device)  # the term's own value, never written
        self.contact_steps = torch.zeros(n, dtype=torch.int32, device=device)  # steps in contact this bout
        self._bouts_shown = 0  # log_bouts' running bout number

    def __call__(self, env, ring_radius: float, settle_steps: int, contact_sensor: str,
                 log_bouts: bool = False) -> torch.Tensor:
        del contact_sensor  # resolved in __init__
        touch = (self._contact.data.found > 0).any(dim=-1)
        referee_step(self._st, touch, _kin(self._robot.data), _kin(self._opponent.data), env.scene.env_origins,
                     env.episode_length_buf >= env.max_episode_length, ring_radius, settle_steps, self.contact_steps)
        if log_bouts:
            self._show_bouts(env)
        return self._never

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """A new bout for `env_ids` (reset_bout). Runs in the termination reset (manager_based_rl_env.py:578,
        termination_manager.py:98-99), after every other owner has written the new bout's draw."""
        reset_bout(self._st, env_ids, self.contact_steps)

    def _show_bouts(self, env) -> None:
        """Play only (log_bouts): one stdout line per bout that ended this step, e.g.
        `[bout 17] env 2 vs r4_it1850 (learned, hof) side_on pilot=sidestepper -> WIN led 8.4 s`. The opponent's
        name comes from the league pool's name_of(slot, gen) (plan 5.8), read while the ending bout's slot is
        still set. Syncs with the host."""
        st = self._st
        ended = (st.outcome_v2 != OV_NONE).nonzero().flatten().tolist()
        if not ended:
            return
        try:  # the league's names; the line still prints without them
            name_of = env.action_manager.get_term("opponent").pool.name_of
        except (AttributeError, KeyError):
            name_of = None
        col = {name: getattr(st, name).tolist() for name in (
            "slot", "group", "style", "scenario", "pilot_mode", "outcome_v2", "exit_how", "exit_fallen", "bout_step",
            "first_bout", "tainted", "falls_self", "falls_opp", "takeovers")}
        gens = st.slot_gen.tolist()
        for e in ended:
            self._bouts_shown += 1
            slot = col["slot"][e]
            who = f"slot {slot}"
            if name_of is not None and 0 <= slot < len(gens):
                try:
                    who = name_of(slot, gens[slot])
                except Exception:  # noqa: BLE001 - a log line must never stop play
                    pass
            notes = "".join((
                f" falls {col['falls_self'][e]}/{col['falls_opp'][e]}" if col["falls_self"][e] or col["falls_opp"][e]
                else "",
                f" takeovers {col['takeovers'][e]}" if col["takeovers"][e] else "",
                " [first bout]" if col["first_bout"][e] else "",
                " [tainted]" if col["tainted"][e] else ""))
            print(f"[bout {self._bouts_shown}] env {e} vs {who} ({name_at(STYLE_NAMES, col['style'][e])}, "
                  f"{name_at(GROUP_NAMES, col['group'][e])}) {name_at(SCENARIO_LABELS, col['scenario'][e])} "
                  f"pilot={name_at(PILOT_NAMES, col['pilot_mode'][e])} -> "
                  f"{verdict_text(col['outcome_v2'][e], col['exit_how'][e], col['exit_fallen'][e])} "
                  f"{col['bout_step'][e] * env.step_dt:.1f} s{notes}", flush=True)


# --- Thin termination and critic term ------------------------------------------------------------------------


def sumo_broken(env) -> torch.Tensor:
    """(n,) bool: either duck's physics blew up this step (the referee's broken guard). Ends the bout, no reward."""
    return sumo_state_v2(env).broken


def sumo_pin(env) -> torch.Tensor:
    """(n,) bool: the pin rule ended the bout this step (the learner down in contact for 3 s): a draw, paid through
    the draw term (st.draw, v1 draw_reward) like the other draws."""
    return sumo_state_v2(env).pin


def v2_bout_obs(env) -> torch.Tensor:
    """Critic observation term, (n, 38): `bout_obs` of env._sumo. Replaces v1's opp_slot one-hot, which would be 32
    wide and change meaning at every league rotation (referee.py:443-446). Safe to call before the referee exists:
    the observation manager calls every term once at construction to size it (observation_manager.py:440)."""
    out = bout_obs(sumo_state_v2(env))
    assert out.shape[-1] == BOUT_OBS_DIM
    return out
