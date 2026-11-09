"""Experiment switches for the run-A stalling fix tests (user 2026-11-03: "test 3 fixes, ~15 min each"; round 2,
2026-11-04: the reachable-win start and the low fixed exploration noise).

Run A settled into stalling (87 % draws, mostly time-ups, by it 700). These switches let short runs try fixes without
changing the defaults: unset, every value is the plan's. They are read once, at import or cfg build, from the
environment of the training process, and printed by the runner at startup.

  SUMO_V2_X_DRAW_FRAC    draw reward = -W_WIN_V2 x frac (default 0.25, decision (k)); 0.5 = half a loss
  SUMO_V2_X_MAX_STD      action std cap (default V2_MAX_ACTION_STD 0.5); in [STD_LOWER_BOUND, V2_MAX_ACTION_STD] and
                         >= the initial std (SUMO_V2_X_INIT_STD), so the cap never silently cuts the start
  SUMO_V2_X_ENTROPY      PPO entropy coefficient (default: v1 RL_CFG's, 0.005)
  SUMO_V2_X_GROUP_PROBS  "scripted,history,recent,hof" sampling shares (default GROUP_PROBS)
  SUMO_V2_X_PFSP_POWER   league PFSP exponent (default PFSP_POWER 1.5; 0 = uniform within a group)

Round 2 (the synthesis' ranks 1-2 as the adversarial check amended them):

  SUMO_V2_X_INIT_STD     the learner's initial action std on a fresh VelStand start (default INIT_ACTION_STD 0.3), in
                         [STD_LOWER_BOUND, V2_MAX_ACTION_STD]. Read by SumoV2Actor.__init__ only: a model_N.pt load
                         (resume, eval, play) overwrites the std, so it changes nothing there.
  SUMO_V2_X_MIN_STD      action std floor, clamped after every update with the cap (default: none, as today); in
                         [STD_LOWER_BOUND, V2_MAX_ACTION_STD], <= the initial std and <= the cap. With entropy 0 the
                         std drifts slowly; the floor keeps a long low-sigma run away from std -> 0 (Normal fails there).
  SUMO_V2_X_OEDGE_PROB   share of the training-only opp_edge start (constants.SCEN_OPP_EDGE; default 0 = never drawn,
                         the scenario shares are then exactly SCENARIO_PROBS); in [0, 0.6]. With p > 0 the shares are
                         SCENARIO_PROBS x (1 - p) and p for opp_edge. Bench envs still start standard.
  SUMO_V2_X_OEDGE_R      "r_lo_start,r_lo_end,r_hi": the opponent's start radius r_o ~ U(r_lo(it), r_hi) (default
                         OEDGE_R_M = 0.33,0.33,0.40 = EDGE_R_M); each in OEDGE_R_LIMITS_M, both r_lo <= r_hi
  SUMO_V2_X_OEDGE_ANNEAL_ITS  r_lo moves linearly from r_lo_start (it 0) to r_lo_end (this iteration on; default 0 =
                         no anneal, which then needs r_lo_start == r_lo_end)
  SUMO_V2_X_OEDGE_STILL  share of opp_edge bouts that are still bouts (the statue; default 0), in [0, 1]. Every other
                         opp_edge bout keeps its league draw if it is a scripted style; a learned draw (history, recent,
                         hof) becomes the statue there (opponent.resolve_draw), and no opp_edge bout feeds PFSP.
                         The stats count opp_edge bouts only in their own scenario row (stats.py, populations).

Round 3 (user 2026-11-08, "both A and B": no tweak taught the learner to push a standing duck out; R4 it250 can):

  SUMO_V2_X_INIT_FROM    arm A: start the learner from a v1 pusher "tag:it" (tag r3 or r4: their 61-input actors) instead
                         of VelStand (default: VelStand). The actor is widened to the camera columns as VelStand is
                         (zero weights, PERCEPT_V2_NORM stats) and its action std set to the initial std; VelStand stays
                         the get-up BC teacher on fallen frames. Read by SumoV2Actor.__init__ only (a model_N.pt load
                         overwrites it). aware1 is refused: its 8 extra inputs are v1 percept columns, not v2's.
  SUMO_V2_X_PUSH_EXPLORE arm B: "coef,fade_its": an exploration reward (Bansal et al. 2017) of coef x the opponent's
                         outward radial speed while the ducks touched in the last CONTACT_RECENT_STEPS and the learner
                         is not down, faded linearly to 0 at fade_its; unlike the push potential it is not cancelled
                         when the bout ends (default: no such term). coef in [0, PUSH_EXPLORE_MAX_COEF].

Not ENV_* constants on purpose: tests/v2's v1-golden dump enumerates the ENV_* switches.

Pure stdlib + v2 constants (plan ground rule 6): the laptop's Python 3.9 imports it.
"""

from __future__ import annotations

import math
import os
from typing import Mapping, Optional, Tuple

from duck_sumo.v2.constants import (
    GROUP_PROBS,
    INIT_ACTION_STD,
    OEDGE_R_LIMITS_M,
    OEDGE_R_M,
    PFSP_POWER,
    SCENARIO_PROBS,
    V2_MAX_ACTION_STD,
    W_DRAW_V2,
    W_WIN_V2,
)

X_DRAW_FRAC = "SUMO_V2_X_DRAW_FRAC"
X_MAX_STD = "SUMO_V2_X_MAX_STD"
X_ENTROPY = "SUMO_V2_X_ENTROPY"
X_GROUP_PROBS = "SUMO_V2_X_GROUP_PROBS"
X_PFSP_POWER = "SUMO_V2_X_PFSP_POWER"
X_INIT_STD = "SUMO_V2_X_INIT_STD"
X_MIN_STD = "SUMO_V2_X_MIN_STD"
X_OEDGE_PROB = "SUMO_V2_X_OEDGE_PROB"
X_OEDGE_R = "SUMO_V2_X_OEDGE_R"
X_OEDGE_ANNEAL_ITS = "SUMO_V2_X_OEDGE_ANNEAL_ITS"
X_OEDGE_STILL = "SUMO_V2_X_OEDGE_STILL"
X_OEDGE_NAMES = (X_OEDGE_PROB, X_OEDGE_R, X_OEDGE_ANNEAL_ITS, X_OEDGE_STILL)
X_INIT_FROM = "SUMO_V2_X_INIT_FROM"
X_PUSH_EXPLORE = "SUMO_V2_X_PUSH_EXPLORE"
X_NAMES = ((X_DRAW_FRAC, X_MAX_STD, X_ENTROPY, X_GROUP_PROBS, X_PFSP_POWER, X_INIT_STD, X_MIN_STD) + X_OEDGE_NAMES
           + (X_INIT_FROM, X_PUSH_EXPLORE))

STD_LOWER_BOUND = 0.05                  # any std switch; far below every tested sigma (0.15 is the lowest planned)
OEDGE_MAX_PROB = 0.6
OEDGE_MAX_ANNEAL_ITS = 100_000
INIT_FROM_TAGS = ("r3", "r4")           # v1 runs whose actors read the same 61 inputs as VelStand
PUSH_EXPLORE_MAX_COEF = 500.0
PUSH_EXPLORE_MAX_FADE_ITS = 100_000

# (r_lo_start, r_lo_end, r_hi, anneal_its, still_frac): the opp_edge schedule StartScenarioEvent takes as its
# "oedge" param (env.py adds the param only when a SUMO_V2_X_OEDGE_* switch is set).
OedgeSchedule = Tuple[float, float, float, int, float]
OEDGE_DEFAULT: OedgeSchedule = (OEDGE_R_M[0], OEDGE_R_M[1], OEDGE_R_M[2], 0, 0.0)


def _get(name: str, environ: Optional[Mapping[str, str]]) -> str:
    return (os.environ if environ is None else environ).get(name, "").strip()


def _float(name: str, environ, lo: float, hi: float) -> Optional[float]:
    raw = _get(name, environ)
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not lo <= v <= hi:   # also refuses nan
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {v}")
    return v


def _int(name: str, environ, lo: int, hi: int) -> Optional[int]:
    raw = _get(name, environ)
    if not raw:
        return None
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {v}")
    return v


def draw_weight(environ: Optional[Mapping[str, str]] = None) -> float:
    frac = _float(X_DRAW_FRAC, environ, 0.0, 1.0)
    return W_DRAW_V2 if frac is None else -W_WIN_V2 * frac


def init_std(environ: Optional[Mapping[str, str]] = None) -> float:
    """The fresh learner's action std (SumoV2Actor.__init__): INIT_ACTION_STD unless SUMO_V2_X_INIT_STD is set."""
    v = _float(X_INIT_STD, environ, STD_LOWER_BOUND, V2_MAX_ACTION_STD)
    return INIT_ACTION_STD if v is None else v


def max_std(environ: Optional[Mapping[str, str]] = None, default: Optional[float] = None) -> float:
    """`default` (the caller's cap, V2_MAX_ACTION_STD when None) unless SUMO_V2_X_MAX_STD is set. Raises ValueError
    when the cap is below the initial std (`init_std`): the clamp after the first update would cut the start."""
    v = _float(X_MAX_STD, environ, STD_LOWER_BOUND, V2_MAX_ACTION_STD)
    cap = v if v is not None else (V2_MAX_ACTION_STD if default is None else float(default))
    start = init_std(environ)
    if cap < start:
        raise ValueError(f"action std cap {cap} ({X_MAX_STD}) is below the initial std {start} ({X_INIT_STD}); "
                         f"set {X_INIT_STD} <= the cap")
    return cap


def min_std(environ: Optional[Mapping[str, str]] = None, default_cap: Optional[float] = None) -> Optional[float]:
    """The action std floor (None = no floor, today's behaviour) from SUMO_V2_X_MIN_STD. It must not exceed the
    initial std or the cap (`max_std(environ, default_cap)`)."""
    v = _float(X_MIN_STD, environ, STD_LOWER_BOUND, V2_MAX_ACTION_STD)
    if v is None:
        return None
    start, cap = init_std(environ), max_std(environ, default_cap)
    if v > start or v > cap:
        raise ValueError(f"{X_MIN_STD}={v} must be <= the initial std {start} and the cap {cap}")
    return v


def entropy_coef(default: float, environ: Optional[Mapping[str, str]] = None) -> float:
    v = _float(X_ENTROPY, environ, 0.0, 0.1)
    return default if v is None else v


def group_probs(environ: Optional[Mapping[str, str]] = None) -> Tuple[float, ...]:
    raw = _get(X_GROUP_PROBS, environ)
    if not raw:
        return tuple(GROUP_PROBS)
    try:
        vals = tuple(float(x) for x in raw.split(","))
    except ValueError:
        raise ValueError(f"{X_GROUP_PROBS} must be 4 comma-separated numbers, got {raw!r}") from None
    if len(vals) != len(GROUP_PROBS) or min(vals) < 0 or sum(vals) <= 0:
        raise ValueError(f"{X_GROUP_PROBS} must be {len(GROUP_PROBS)} non-negative shares, got {raw!r}")
    return vals


def pfsp_power(environ: Optional[Mapping[str, str]] = None) -> float:
    v = _float(X_PFSP_POWER, environ, 0.0, 5.0)
    return PFSP_POWER if v is None else v


# --- opp_edge: the reachable-win start ------------------------------------------------------------------------------


def oedge_prob(environ: Optional[Mapping[str, str]] = None) -> float:
    v = _float(X_OEDGE_PROB, environ, 0.0, OEDGE_MAX_PROB)
    return 0.0 if v is None else v


def oedge_overridden(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether any SUMO_V2_X_OEDGE_* switch is set (env.py then passes the schedule to StartScenarioEvent)."""
    return any(_get(n, environ) for n in X_OEDGE_NAMES)


def scenario_probs(environ: Optional[Mapping[str, str]] = None) -> Tuple[float, ...]:
    """The start-scenario shares for StartScenarioEvent: SCENARIO_PROBS itself (7 shares, the same tuple) when
    SUMO_V2_X_OEDGE_PROB is unset or 0, else SCENARIO_PROBS x (1 - p) followed by p for opp_edge (8 shares)."""
    p = oedge_prob(environ)
    if p == 0.0:
        return tuple(SCENARIO_PROBS)
    return tuple(x * (1.0 - p) for x in SCENARIO_PROBS) + (p,)


def oedge_schedule(environ: Optional[Mapping[str, str]] = None) -> OedgeSchedule:
    """(r_lo_start, r_lo_end, r_hi, anneal_its, still_frac), validated (OEDGE_DEFAULT when nothing is set)."""
    raw = _get(X_OEDGE_R, environ)
    if raw:
        try:
            r = tuple(float(x) for x in raw.split(","))
        except ValueError:
            raise ValueError(f"{X_OEDGE_R} must be 'r_lo_start,r_lo_end,r_hi', got {raw!r}") from None
        lo, hi = OEDGE_R_LIMITS_M
        if (len(r) != 3 or not all(math.isfinite(x) and lo <= x <= hi for x in r)
                or r[0] > r[2] or r[1] > r[2]):
            raise ValueError(f"{X_OEDGE_R} must be 3 radii in [{lo}, {hi}] with r_lo_start, r_lo_end <= r_hi, "
                             f"got {raw!r}")
    else:
        r = tuple(OEDGE_R_M)
    anneal = _int(X_OEDGE_ANNEAL_ITS, environ, 0, OEDGE_MAX_ANNEAL_ITS)
    anneal = 0 if anneal is None else anneal
    if anneal == 0 and r[0] != r[1]:
        raise ValueError(f"{X_OEDGE_R} anneals r_lo from {r[0]} to {r[1]}: set {X_OEDGE_ANNEAL_ITS} > 0")
    still = _float(X_OEDGE_STILL, environ, 0.0, 1.0)
    return (r[0], r[1], r[2], anneal, 0.0 if still is None else still)


# --- round 3: a pushing start (arm A) and a faded pushing reward (arm B) ------------------------------------------


def init_from(environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[str, int]]:
    """(tag, it) of the v1 pusher the learner starts from, or None (VelStand, today's behaviour)."""
    raw = _get(X_INIT_FROM, environ)
    if not raw:
        return None
    tag, _, it = raw.partition(":")
    tag = tag.strip().lower()
    if tag not in INIT_FROM_TAGS:
        raise ValueError(f"{X_INIT_FROM} must be 'tag:it' with tag in {INIT_FROM_TAGS}, got {raw!r}")
    try:
        n = int(it)
    except ValueError:
        raise ValueError(f"{X_INIT_FROM} must be 'tag:it' with an integer iteration, got {raw!r}") from None
    if n < 0:
        raise ValueError(f"{X_INIT_FROM}: the iteration must be >= 0, got {n}")
    return tag, n


def push_explore(environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[float, int]]:
    """(coef, fade_its) of the faded pushing reward, or None (no such term, today's behaviour)."""
    raw = _get(X_PUSH_EXPLORE, environ)
    if not raw:
        return None
    parts = raw.split(",")
    try:
        coef, fade = float(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        raise ValueError(f"{X_PUSH_EXPLORE} must be 'coef,fade_its', got {raw!r}") from None
    if len(parts) != 2 or not 0.0 <= coef <= PUSH_EXPLORE_MAX_COEF or not 1 <= fade <= PUSH_EXPLORE_MAX_FADE_ITS:
        raise ValueError(f"{X_PUSH_EXPLORE} must be 'coef,fade_its' with coef in [0, {PUSH_EXPLORE_MAX_COEF}] and "
                         f"fade_its in [1, {PUSH_EXPLORE_MAX_FADE_ITS}], got {raw!r}")
    return coef, fade


def describe(default_entropy: float, environ: Optional[Mapping[str, str]] = None) -> str:
    """One line for the training log: every switch's effective value, and which ones are overridden."""
    set_ = [n for n in X_NAMES if _get(n, environ)]
    floor = min_std(environ)
    r0, r1, rh, anneal, still = oedge_schedule(environ)
    oedge = f"opp_edge share {oedge_prob(environ):g}"
    if oedge_prob(environ) > 0.0 or oedge_overridden(environ):
        ramp = f"{r0:g} -> {r1:g} over {anneal} its" if anneal else f"{r0:g}"
        oedge += f" (r_lo {ramp}, r_hi {rh:g}, still {still:g})"
    start = init_from(environ)
    px = push_explore(environ)
    return (f"draw {draw_weight(environ):g}, init std {init_std(environ):g}, std cap {max_std(environ):g}, std floor "
            f"{'none' if floor is None else format(floor, 'g')}, entropy {entropy_coef(default_entropy, environ):g}, "
            f"group probs {group_probs(environ)}, PFSP power {pfsp_power(environ):g}, {oedge}, start "
            f"{'VelStand' if start is None else f'{start[0]} it{start[1]}'}, push explore "
            f"{'off' if px is None else f'{px[0]:g} fading to 0 at it {px[1]}'} "
            f"(overridden: {', '.join(set_) or 'none'})")
