"""Sumo v2 start scenarios: where both ducks stand, which way they face, and when each one is released
(plans/sumo_v2_spec.md section 3, plan 5.3).

Every bout draws one of seven scenarios (SCENARIO_NAMES, shares SCENARIO_PROBS): standard, opp_first,
learner_first, wide, back_edge, side_on and still; with the stalling-fix switch SUMO_V2_X_OEDGE_PROB > 0 also the
training-only opp_edge (SCENARIO_LABELS, experiment.scenario_probs). `StartScenarioEvent` is the v2 cfg's
`reset_base` event (plan 5.15 step 8). It replaces v1's two `reset_root_state_uniform` events (env.py S10). For the envs being reset it writes
BOTH ducks' trunk poses and zero velocities, and the bout's `scenario`, `release_self`, `release_opp`, `still` and
`start_unseen` into the shared state (their only writer, plan section 3). Later in the same `_reset_idx`, the
opponent's action reset reads `scenario` and `still` (back-edge charger, statue), and the hold action, the pilots
and the opponent term read the releases. The referee's reset never touches these fields (plan 5.1).

Geometry, in ring coordinates (the env origin is the ring centre). Every scenario except back_edge draws a pair axis
theta ~ U(0, 2 pi), u = (cos theta, sin theta), a separation s and a midpoint m. The learner stands at m - s/2 u facing
theta + e, and the opponent at m + s/2 u facing theta + pi + e'. back_edge uses the same form with theta = phi + pi,
s = the opponent's inward offset and m = (r_e - s/2)(cos phi, sin phi). Trunk heights z ~ U(SPAWN_Z_RANGE_M) per duck,
as in v1. The yaw quaternion is wxyz = [cos(psi/2), 0, 0, sin(psi/2)].

  scenario       separation s       midpoint m                  yaw errors              releases
  standard       0.30 +- 0.01       +-0.02 per axis             e, e' ~ +-10 deg        base
  opp_first      as standard        as standard                 as standard             release_self += U{10..50}
  learner_first  as standard        as standard                 as standard             release_opp += U{10..50}
  wide           U(0.35, 0.60)      uniform in a disk of        +-20 deg each           base
                                    radius max(0, 0.42 - s/2)
  back_edge      learner at r_e ~ U(0.33, 0.40), angle phi ~ U(0, 2 pi), facing the centre +-15 deg;
                 opponent U(0.25, 0.35) further in on that radius, facing the learner +-10 deg     base
  side_on        U(0.30, 0.45)      +-0.02 per axis             e' +-10 deg; learner    base
                                                                e = +-U(50, 180) deg
  still          as standard        as standard                 as standard             release_opp = HOLD_FOREVER
  opp_edge       training only (SUMO_V2_X_OEDGE_PROB > 0; constants.SCEN_OPP_EDGE): the mirror of back_edge. The
                 opponent at r_o ~ U(r_lo(it), r_hi), angle phi ~ U(0, 2 pi), facing the learner +-10 deg; the
                 learner U(0.26, 0.32) further in on that radius, facing outward (towards it) +-15 deg      base,
                 and a share `still_frac` of them are still (release_opp = HOLD_FOREVER, the statue)

opp_edge's schedule is StartScenarioEvent's "oedge" param (r_lo_start, r_lo_end, r_hi, anneal_its, still_frac;
experiment.oedge_schedule, default OEDGE_DEFAULT): r_lo moves linearly from r_lo_start at iteration 0 to r_lo_end at
anneal_its, the iteration being (common_step_counter - 1) // NUM_STEPS_PER_ENV (a Python int, replay.py's rule), so the
schedule is host arithmetic with no sync. opp_edge reuses the uniform columns of back_edge (11 radius, 12 angle, 13
separation), the yaw columns 7/8 and column 10 (side_on's side) for the still draw: no new draw, so with the default
shares (no opp_edge row) every start is bit-identical to the seven-scenario code.

Base release = SETTLE_STEPS + U{0..5} for each duck (the spec's "random start delay", 0-0.1 s). A duck is held at
its start pose while `bout_step < release` (hold.py for the learner, the opponent term for the opponent, plan 5.4 and
5.9). The referee's live gate stays at `bout_step > SETTLE_STEPS`, so a late starter that is still held can already
lose. Both ducks stay inside r <= 0.42 m (< RING_RADIUS_M 0.50) in every scenario. `start_unseen` is
`|bearing of the opponent from the learner's heading| >= CAM_HFOV_DEG / 2`; the head yaw is 0 at HOME. With these
ranges side_on starts are always unseen and the other scenarios never are.

Overrides, applied in this order:
1. A non-empty ENV_SCENARIO (play / eval: `eval_v2 --scenario side_on`) pins EVERY env, bench envs included.
   Otherwise the bench envs (`bench_entry >= 0`, plan 5.8) start standard and every other env draws.
2. The statue bench entry always gets `still` and `release_opp = HOLD_FOREVER`, in any scenario.

Reset-path rules: everything is computed from the samples, and nothing derived is read back after a write
(manager_based_rl_env.py:399-403). The number of random draws per call is fixed, with no branching on tensor values,
so there is no host sync. The bench pin compares `bench_entry >= 0` and never uses -1 as an index (ground rule 10).

The part above the mjlab marker is pure torch (Python 3.9, torch 2.5; ground rule 6): it imports nothing from mjlab
or duck_sumo.v2.state and receives the shared state as an argument. tests/v2/test_spawn.py runs it on the laptop
against tests/v2/fakes.FakeEnv. The event class below the marker needs mjlab (Python >= 3.10, the server).
"""

from __future__ import annotations

import math
import os
from typing import Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import torch

from duck_sumo.v2.constants import (
    BENCH_ENTRIES,
    CAM_HFOV_DEG,
    EDGE_OPP_SEP_M,
    EDGE_OPP_YAW_ERR_DEG,
    EDGE_R_M,
    EDGE_YAW_ERR_DEG,
    ENV_SCENARIO,
    HOLD_FOREVER,
    LEAD_STEPS,
    NUM_STEPS_PER_ENV,
    OEDGE_OPP_YAW_ERR_DEG,
    OEDGE_R_M,
    OEDGE_SEP_M,
    OEDGE_YAW_ERR_DEG,
    SCEN_BACK_EDGE,
    SCEN_LEARNER_FIRST,
    SCEN_OPP_EDGE,
    SCEN_OPP_FIRST,
    SCEN_SIDE_ON,
    SCEN_STD,
    SCEN_STILL,
    SCEN_WIDE,
    SCENARIO_LABELS,
    SCENARIO_NAMES,
    SCENARIO_PROBS,
    SETTLE_STEPS,
    SIDE_SEP_M,
    SIDE_YAW_OFF_DEG,
    SPAWN_Z_RANGE_M,
    START_JITTER_STEPS,
    START_MID_JITTER_M,
    START_SEP_JITTER_M,
    START_SEP_M,
    START_YAW_ERR_DEG,
    STYLE_STATUE,
    WIDE_CENTRE_LIMIT_M,
    WIDE_SEP_M,
    WIDE_YAW_ERR_DEG,
)
from duck_sumo.v2.experiment import OEDGE_DEFAULT, OedgeSchedule
from duck_sumo.v2.geom import bearing, wrap_to_pi

Tensor = torch.Tensor
EnvIds = Union[Tensor, slice, Sequence[int], None]

ROBOT, OPPONENT = "robot", "opponent"   # the scene's entity names (v1 env.py S4)
# The BENCH_ENTRIES index of the statue (a robot that failed to start): its env is always `still`.
STATUE_ENTRY = next(i for i, entry in enumerate(BENCH_ENTRIES) if entry[1] == STYLE_STATUE)
HALF_FOV_RAD = math.radians(CAM_HFOV_DEG / 2.0)
TWO_PI = 2.0 * math.pi
_NUM_UNIFORMS = 17                      # uniform columns drawn per row by sample_starts (fixed: no branching)


class StartBatch(NamedTuple):
    """One start per row, in ring coordinates (env-local: StartScenarioEvent adds env.scene.env_origins)."""

    p_self: Tensor          # (k, 2) float32 learner trunk xy, m
    yaw_self: Tensor        # (k,) float32 learner heading, rad, in [-pi, pi)
    p_opp: Tensor           # (k, 2) float32 opponent trunk xy, m
    yaw_opp: Tensor         # (k,) float32
    z_self: Tensor          # (k,) float32 trunk height, m
    z_opp: Tensor           # (k,) float32
    release_self: Tensor    # (k,) int32 bout_step from which the learner acts
    release_opp: Tensor     # (k,) int32 same for the opponent; HOLD_FOREVER for a statue
    still: Tensor           # (k,) bool: the opponent never moves this bout
    start_unseen: Tensor    # (k,) bool: the opponent starts outside the learner's camera FOV


def scenario_probs(probs: Sequence[float], device) -> Tensor:
    """(7,) or (8,) float32 on `device`: the scenario shares, validated on the host (call it at build time, not per
    step). The shares must be finite, non-negative, one per SCENARIO_NAMES entry (7, the approved scenarios) or one
    per SCENARIO_LABELS entry (8: + opp_edge, experiment.scenario_probs), and must not all be zero.
    torch.multinomial normalises them; a 7-share tensor draws exactly as before opp_edge existed."""
    values = [float(p) for p in probs]
    if len(values) not in (len(SCENARIO_NAMES), len(SCENARIO_LABELS)):
        raise ValueError(f"need {len(SCENARIO_NAMES)} scenario shares {SCENARIO_NAMES} (or {len(SCENARIO_LABELS)} "
                         f"with opp_edge), got {len(values)}")
    if not all(math.isfinite(p) and p >= 0.0 for p in values) or sum(values) <= 0.0:
        raise ValueError(f"scenario shares must be finite, >= 0 and not all 0, got {values}")
    return torch.tensor(values, dtype=torch.float32, device=device)


def sample_scenarios(k: int, probs, device, generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) long SCEN_* codes, drawn i.i.d. with the shares `probs` (torch.multinomial, with replacement).
    `probs` is a sequence (validated here) or a tensor from `scenario_probs` (used as is, so no host check)."""
    p = probs if isinstance(probs, Tensor) else scenario_probs(probs, device)
    if k == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    return torch.multinomial(p.to(device), k, replacement=True, generator=generator)


def pinned_scenario(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The SCEN_* code that ENV_SCENARIO pins every env to, or None when it is unset or empty. Read once, in
    StartScenarioEvent.__init__ (never at import). Any SCENARIO_LABELS name pins (opp_edge too: eval of the
    training-only start). An unknown name raises ValueError listing the valid ones."""
    environ = os.environ if environ is None else environ
    name = environ.get(ENV_SCENARIO, "").strip().lower()
    if not name:
        return None
    if name not in SCENARIO_LABELS:
        raise ValueError(f"{ENV_SCENARIO}={name!r} is not a scenario; use one of {SCENARIO_LABELS} or leave it empty")
    return SCENARIO_LABELS.index(name)


def check_oedge(oedge: Sequence[float]) -> OedgeSchedule:
    """The opp_edge schedule (r_lo_start, r_lo_end, r_hi, anneal_its, still_frac) as a validated tuple (host side,
    build time): radii finite and inside (0, WIDE_CENTRE_LIMIT_M], both r_lo <= r_hi, anneal_its >= 0 (0 needs
    r_lo_start == r_lo_end), still_frac in [0, 1]. experiment.oedge_schedule applies the same rules to the switches."""
    vals = tuple(oedge)
    if len(vals) != 5:
        raise ValueError(f"opp_edge schedule needs (r_lo_start, r_lo_end, r_hi, anneal_its, still_frac), got {vals}")
    r0, r1, rh = (float(x) for x in vals[:3])
    anneal, still = int(vals[3]), float(vals[4])
    radii_ok = all(math.isfinite(x) and 0.0 < x <= WIDE_CENTRE_LIMIT_M for x in (r0, r1, rh))
    if (not radii_ok or r0 > rh or r1 > rh or anneal < 0 or (anneal == 0 and r0 != r1)
            or not 0.0 <= still <= 1.0):
        raise ValueError(f"bad opp_edge schedule {vals}: radii in (0, {WIDE_CENTRE_LIMIT_M}] with r_lo <= r_hi, "
                         "anneal_its >= 0 (> 0 when r_lo moves), still_frac in [0, 1]")
    return (r0, r1, rh, anneal, still)


def oedge_range(oedge: OedgeSchedule, it: int) -> Tuple[float, float]:
    """(r_lo, r_hi) of the opponent's opp_edge start radius at training iteration `it` (host floats): r_lo linear
    from r_lo_start at it 0 to r_lo_end at anneal_its and after (r_lo_start throughout when anneal_its is 0)."""
    r0, r1, rh, anneal, _ = oedge
    frac = min(max(int(it), 0) / anneal, 1.0) if anneal > 0 else 0.0
    return r0 + (r1 - r0) * frac, rh


def iteration_of(env) -> int:
    """The training iteration a reset inside env.step belongs to: (common_step_counter - 1) // NUM_STEPS_PER_ENV
    (mjlab increments the Python int before the resets, manager_based_rl_env.py:424; replay.py uses the same rule).
    0 for an env without the counter (tests) and for the initial reset."""
    return max(int(getattr(env, "common_step_counter", 0)) - 1, 0) // NUM_STEPS_PER_ENV


def yaw_quat(yaw: Tensor) -> Tensor:
    """(..., 4) wxyz quaternion of a pure yaw `yaw` (...,): [cos(psi/2), 0, 0, sin(psi/2)]."""
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), dim=-1)


def sample_starts(scenario: Tensor, device, generator: Optional[torch.Generator] = None,
                  oedge_r: Tuple[float, float] = (OEDGE_R_M[0], OEDGE_R_M[2]),
                  oedge_still: float = 0.0) -> StartBatch:
    """One start per entry of `scenario` (k,) (SCEN_* codes), with the geometry and releases in the module
    docstring's table. Pure: it reads and writes no env or state, only the global RNG or `generator`.
    `oedge_r` = (r_lo, r_hi) of the opp_edge opponent's radius this call (`oedge_range`), `oedge_still` = the share
    of opp_edge rows that are still; both touch only opp_edge rows.

    Every row draws every quantity, a (k, 17) uniform block and three integer columns, and each scenario then
    selects its quantities with torch.where. The number of draws does not depend on the scenario mix, and nothing
    branches on tensor values."""
    scen = scenario.to(device=device, dtype=torch.long)
    k = scen.numel()
    u = torch.rand(k, _NUM_UNIFORMS, device=device, generator=generator)

    def span(col: int, lo: float, hi: float) -> Tensor:
        return lo + (hi - lo) * u[:, col]

    is_wide, is_edge, is_side = scen == SCEN_WIDE, scen == SCEN_BACK_EDGE, scen == SCEN_SIDE_ON
    is_oedge = scen == SCEN_OPP_EDGE

    # Pair axis, separation and midpoint for the axis-based scenarios.
    theta = span(0, 0.0, TWO_PI)
    sep = torch.where(is_wide, span(4, *WIDE_SEP_M),
                      torch.where(is_side, span(16, *SIDE_SEP_M),
                                  span(1, START_SEP_M - START_SEP_JITTER_M, START_SEP_M + START_SEP_JITTER_M)))
    box = torch.stack((span(2, -START_MID_JITTER_M, START_MID_JITTER_M),
                       span(3, -START_MID_JITTER_M, START_MID_JITTER_M)), dim=-1)
    # Uniform in a disk: radius R sqrt(U), angle U(0, 2 pi). R >= 0 keeps every duck inside the 0.42 m limit.
    disk_r = torch.clamp(WIDE_CENTRE_LIMIT_M - sep / 2, min=0.0) * torch.sqrt(u[:, 5])
    disk_a = span(6, 0.0, TWO_PI)
    disk = torch.stack((disk_r * torch.cos(disk_a), disk_r * torch.sin(disk_a)), dim=-1)
    mid = torch.where(is_wide[:, None], disk, box)

    # back_edge in the same form: the learner at r_e on angle phi, the opponent s_o further in on that radius.
    r_e, phi, s_o = span(11, *EDGE_R_M), span(12, 0.0, TWO_PI), span(13, *EDGE_OPP_SEP_M)
    radial = torch.stack((torch.cos(phi), torch.sin(phi)), dim=-1)
    theta = torch.where(is_edge, phi + math.pi, theta)          # learner -> opponent = towards the centre
    sep = torch.where(is_edge, s_o, sep)
    mid = torch.where(is_edge[:, None], (r_e - s_o / 2)[:, None] * radial, mid)

    # opp_edge, the mirror: the opponent at r_o on angle phi, the learner s_x further in, so learner -> opponent
    # points outward (theta = phi). Same columns as back_edge (11 radius, 12 angle, 13 separation).
    r_o, s_x = span(11, float(oedge_r[0]), float(oedge_r[1])), span(13, *OEDGE_SEP_M)
    theta = torch.where(is_oedge, phi, theta)
    sep = torch.where(is_oedge, s_x, sep)
    mid = torch.where(is_oedge[:, None], (r_o - s_x / 2)[:, None] * radial, mid)

    # Yaw errors: a half-width per scenario times U(-1, 1); side_on swaps the learner's for +-U(50, 180) deg.
    half_self = torch.where(is_wide, math.radians(WIDE_YAW_ERR_DEG),
                            torch.where(is_edge, math.radians(EDGE_YAW_ERR_DEG), math.radians(START_YAW_ERR_DEG)))
    half_self = torch.where(is_oedge, math.radians(OEDGE_YAW_ERR_DEG), half_self)
    half_opp = torch.where(is_wide, math.radians(WIDE_YAW_ERR_DEG),
                           torch.where(is_edge, math.radians(EDGE_OPP_YAW_ERR_DEG), math.radians(START_YAW_ERR_DEG)))
    half_opp = torch.where(is_oedge, math.radians(OEDGE_OPP_YAW_ERR_DEG), half_opp)
    e_self = half_self * (2.0 * u[:, 7] - 1.0)
    e_opp = half_opp * (2.0 * u[:, 8] - 1.0)
    side_lo, side_hi = (math.radians(a) for a in SIDE_YAW_OFF_DEG)
    side_off = torch.where(u[:, 10] < 0.5, -1.0, 1.0) * span(9, side_lo, side_hi)
    e_self = torch.where(is_side, side_off, e_self)

    axis = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    p_self = mid - (sep / 2)[:, None] * axis
    p_opp = mid + (sep / 2)[:, None] * axis
    yaw_self = wrap_to_pi(theta + e_self)
    yaw_opp = wrap_to_pi(theta + math.pi + e_opp)

    # Releases: the settle plus a per-duck jitter, plus the first mover's lead (inclusive integer ranges).
    jitter = torch.randint(START_JITTER_STEPS[0], START_JITTER_STEPS[1] + 1, (k, 2), device=device,
                           generator=generator)
    lead = torch.randint(LEAD_STEPS[0], LEAD_STEPS[1] + 1, (k,), device=device, generator=generator)
    release_self = SETTLE_STEPS + jitter[:, 0] + torch.where(scen == SCEN_OPP_FIRST, lead, 0)
    release_opp = SETTLE_STEPS + jitter[:, 1] + torch.where(scen == SCEN_LEARNER_FIRST, lead, 0)
    # column 10 is side_on's side draw; opp_edge rows reuse it for their still draw (no extra draw)
    still = (scen == SCEN_STILL) | (is_oedge & (u[:, 10] < float(oedge_still)))
    release_opp = torch.where(still, HOLD_FOREVER, release_opp)

    unseen = bearing(p_self, yaw_self, p_opp).abs() >= HALF_FOV_RAD
    return StartBatch(
        p_self=p_self, yaw_self=yaw_self, p_opp=p_opp, yaw_opp=yaw_opp,
        z_self=span(14, *SPAWN_Z_RANGE_M), z_opp=span(15, *SPAWN_Z_RANGE_M),
        release_self=release_self.to(torch.int32), release_opp=release_opp.to(torch.int32),
        still=still, start_unseen=unseen,
    )


def choose_scenarios(bench_entry: Tensor, probs, pinned: Optional[int],
                     generator: Optional[torch.Generator] = None) -> Tensor:
    """(k,) long scenario codes for the envs whose `bench_entry` (k,) is given. A pin (ENV_SCENARIO) applies to
    every env, bench envs included. Otherwise bench envs (`bench_entry >= 0`) start standard and the rest draw
    with `probs`. -1 is only compared here, never used as an index (ground rule 10)."""
    k = bench_entry.numel()
    if pinned is not None:
        return torch.full((k,), int(pinned), dtype=torch.long, device=bench_entry.device)
    drawn = sample_scenarios(k, probs, bench_entry.device, generator)
    return torch.where(bench_entry >= 0, SCEN_STD, drawn)


def pin_statue(batch: StartBatch, bench_entry: Tensor) -> StartBatch:
    """The statue bench entry is always `still` and its opponent is never released, whatever its scenario."""
    statue = bench_entry == STATUE_ENTRY
    return batch._replace(still=batch.still | statue,
                          release_opp=torch.where(statue, HOLD_FOREVER, batch.release_opp).to(torch.int32))


def as_env_ids(env_ids: EnvIds, num_envs: int, device) -> Tensor:
    """(k,) long env ids from what mjlab passes a reset event: a tensor of ids (manager_based_rl_env.py:437, 359-360),
    slice(None) (event_manager.py:294-295) or None. A bool mask is refused, because turning it into ids would
    host-sync."""
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, dtype=torch.long, device=device)[env_ids]
    ids = torch.as_tensor(env_ids, device=device)
    if ids.dtype == torch.bool:
        raise TypeError("env_ids must be ids, not a bool mask (a mask would need nonzero(), a host sync)")
    return ids.long().reshape(-1)


def start_bout(env, st, env_ids: EnvIds, probs, pinned: Optional[int],
               generator: Optional[torch.Generator] = None,
               oedge: OedgeSchedule = OEDGE_DEFAULT) -> Tuple[Tensor, Tensor, StartBatch]:
    """StartScenarioEvent's body: start a new bout for `env_ids` and return (ids, scenario, batch).

    `st` is the env's SumoStateV2 (duck-typed here). `probs` comes from `scenario_probs`, `pinned` from
    `pinned_scenario`. Steps (plan 5.3): pick the scenarios (pin, else bench -> standard, else draw); sample the
    starts; apply the statue override; write both ducks' poses (+ env origins) and zero velocities; write
    `scenario`, `release_self`, `release_opp`, `still` and `start_unseen` at `ids`, in place. `oedge` is the
    opp_edge schedule (`check_oedge`), evaluated at this reset's iteration (`iteration_of`, a Python int).

    The writes follow mjlab's reset_root_state_uniform (events.py:150-176): `write_root_link_pose_to_sim` with
    position + `env.scene.env_origins[ids]`, then `write_root_link_velocity_to_sim` with world-frame zeros
    (entity.py:870-900). The pose goes first because the velocity write reads back the quaternion it has just
    written (entity/data.py:105-116). With terrain None the origins are zeros (scene.py:103-108, 156-158). They are
    added anyway, so the event stays correct in any scene and in tests whose origins are not zero."""
    ids = as_env_ids(env_ids, env.num_envs, env.device)
    bench = st.bench_entry[ids]
    scenario = choose_scenarios(bench, probs, pinned, generator)
    r_lo, r_hi = oedge_range(oedge, iteration_of(env))
    batch = pin_statue(sample_starts(scenario, ids.device, generator, oedge_r=(r_lo, r_hi), oedge_still=oedge[4]),
                       bench)

    origins = env.scene.env_origins[ids]
    zero_vel = torch.zeros(ids.numel(), 6, dtype=origins.dtype, device=ids.device)
    for name, p, z, yaw in ((ROBOT, batch.p_self, batch.z_self, batch.yaw_self),
                            (OPPONENT, batch.p_opp, batch.z_opp, batch.yaw_opp)):
        pos = torch.cat((p, z[:, None]), dim=-1).to(origins.dtype) + origins
        entity = env.scene[name]
        entity.write_root_link_pose_to_sim(torch.cat((pos, yaw_quat(yaw).to(origins.dtype)), dim=-1), env_ids=ids)
        entity.write_root_link_velocity_to_sim(zero_vel, env_ids=ids)

    st.scenario[ids] = scenario.to(st.scenario.dtype)
    st.release_self[ids] = batch.release_self.to(st.release_self.dtype)
    st.release_opp[ids] = batch.release_opp.to(st.release_opp.dtype)
    st.still[ids] = batch.still
    st.start_unseen[ids] = batch.start_unseen
    return ids, scenario, batch


# >>> mjlab part <<<
# Everything below needs mjlab (Python >= 3.10). tests/v2/test_spawn.py executes only the part above the marker
# line on the laptop and imports the whole module on the server.

from mjlab.managers.manager_base import ManagerTermBase  # noqa: E402

from duck_sumo.v2.state import sumo_state_v2  # noqa: E402


class StartScenarioEvent(ManagerTermBase):
    """The v2 `reset_base` event: `EventTermCfg(func=StartScenarioEvent, mode="reset",
    params={"probs": SCENARIO_PROBS})`; with a SUMO_V2_X_OEDGE_* switch set, env.py passes 8 shares
    (experiment.scenario_probs) and params["oedge"] = experiment.oedge_schedule().

    mjlab builds the EventManager first (manager_based_rl_env.py:301) and instantiates class terms with
    (cfg=..., env=...) at construction (manager_base.py:138-139), into its own deep copy of the cfg
    (event_manager.py:154; the instance is `event_manager.get_term_cfg(name).func`, not the caller's cfg). So this
    `__init__` normally creates `env._sumo` (state.py's first-creator rule), before any v1 term such as
    SumoPilotCommand could create an 8-slot v1 state.
    Reset events are then called as `func(env, env_ids, **params)` (event_manager.py:293-301, 321), with env_ids a
    tensor of ids or slice(None).

    ENV_SCENARIO is read once, here. The scenario shares are validated here from `cfg.params["probs"]` and cached
    on the device. A call with different shares re-validates them (host side, a 7- or 8-number tuple compare per
    reset call); the same for the opp_edge schedule (a 5-number tuple)."""

    def __init__(self, cfg, env):
        self._st = sumo_state_v2(env)  # FIRST, before super().__init__ (plan section 3): normally the creator
        super().__init__(env)
        self.cfg = cfg
        self._pinned = pinned_scenario()
        self._probs_key: Tuple[float, ...] = ()
        self._probs: Tensor = torch.zeros(0)
        self._set_probs(cfg.params.get("probs", SCENARIO_PROBS))
        self._oedge: OedgeSchedule = check_oedge(cfg.params.get("oedge", OEDGE_DEFAULT))
        for name in (ROBOT, OPPONENT):
            env.scene[name]  # fail at build time, not at the first reset, if an entity is missing
        if self._pinned is not None:
            print(f"[sumo v2] {ENV_SCENARIO}={SCENARIO_LABELS[self._pinned]}: every env starts "
                  f"{SCENARIO_LABELS[self._pinned]} (bench envs included)", flush=True)
        if len(self._probs_key) > len(SCENARIO_NAMES) or self._oedge != OEDGE_DEFAULT:
            share = self._probs_key[SCEN_OPP_EDGE] / sum(self._probs_key) if len(self._probs_key) > SCEN_OPP_EDGE \
                else 0.0
            print(f"[sumo v2] opp_edge start: share {share:.3f}, schedule (r_lo_start, r_lo_end, r_hi, anneal_its, "
                  f"still) = {self._oedge}", flush=True)

    def _set_probs(self, probs: Sequence[float]) -> None:
        self._probs = scenario_probs(probs, self.device)  # raises before anything is replaced
        self._probs_key = tuple(float(p) for p in probs)

    def __call__(self, env, env_ids: EnvIds, probs: Sequence[float] = SCENARIO_PROBS,
                 oedge: Sequence[float] = OEDGE_DEFAULT) -> None:
        if tuple(probs) != self._probs_key:
            self._set_probs(probs)
        if tuple(oedge) != self._oedge:
            self._oedge = check_oedge(oedge)
        start_bout(env, self._st, env_ids, self._probs, self._pinned, oedge=self._oedge)
