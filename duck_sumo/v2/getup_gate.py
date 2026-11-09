"""The G1 get-up gate's harness: VelStand in our arena, alone, before anything trains (plan 9.3 G1, section 6
item 1).

Spec section 0: "VelStand must get up reliably in our arena (Arena collision set, no backlash, unlike its training
model) in the GPU smoke test." The harness has its own env cfg (`make_getup_gate_cfg`) so nothing of the v1 or v2
game can break it: the v1 sumo scene, sim and entities (deep-copied), with the variant's collision set and solver,
and nothing that reads the game state.

  scene         v1's sumo_scene, then the floor extended (`getup_gate_scene`): v1's floor is +-1.5 m
                (FLOOR_HALF_EXTENT_M), sized for a 0.5 m ring, and the first G1 run's walkers left it and fell into
                the void (every walk_vx0.4 fall, and so the "walking falls" behind the 0.30 cap and the pause). The
                gate adds a frame of <= 2 m tiles (the tug's D18) in the same `terrain` body out to
                +-G1_FLOOR_HALF_EXTENT_M (5.5 m), past every family's reach (`family_reach_m`)

  actions       joint_pos   the v1 joint-position term unchanged; the harness feeds VelStand's action (+ noise)
                opponent    VelStandDuckAction: the tug's OpponentAction (tug opponent.py:107-163) driven by
                            load_velstand() on a real (n, 13) command buffer (zero: it stands)
  commands      twist       a plain mjlab UniformVelocityCommandCfg on robot with zero ranges: it only fills the
                            observation's slot; the harness overwrites columns 48:51 of VelStand's input
                head_pose   the tug's, head_yaw range (0, 0) (column 53 is the harness's); body_pose all 0
                (twist_opp deleted: no v1 pilot, so no v1 state is ever created)
  observations  the "actor" group only (the 61 base terms, with their noise and delays: VelStand trained with them)
  rewards       {"upright"} only. win/loss/draw/push go with their terminations: `ended_by` looks the terms up
                (tug rewards.py:97-100) and would raise once they are gone
  terminations  time_out, nan_state, opponent_nan_state; curriculum, metrics, recorders: {} (v1's curriculum
                stages name reward terms that are gone)
  events        v1's startup and reset DR kept; reset_base -> GetupSpawnEvent (both root poses, same slot);
                reset_opponent_base dropped; GetupProneEvent appended LAST, after reset_robot_joints and
                reset_opponent_joints: it calls the installed maybe_set_random_prone_orientation (mdp.py:4578-4655)
                per prone family, whose random-joint spawns a later reset_joints_by_offset would overwrite
                (mjlab events.py:294-313). velstand cfg :580-593 appends its prone event last for the same reason.
  episode       12.5 s; the run is 624 steps, so no time-out reset happens inside it

Families (one per env, `env % F`; >= GATE_PER_FAMILY envs each in g1): prone (face-down / face-up / side, each
with HOME and random joints), push falls (stand or walk 0.15 m/s for 1 s, then one horizontal kick of 0.8 / 1.0 /
1.2 m/s, a harness write like mjlab's push_by_setting_velocity, events.py:321-335), walking (vx 0.2/0.3/0.4,
vy +-0.2, in-place wz +-0.6/+-1.0, vx 0.2 with wz +-0.6, vx 0.3 with a head-yaw command +-0.8, and since the G1
re-check the commands the run's pilots send that the first run never tried: vx -0.2 / -0.3 (retreat, backpedal),
vy +-0.3 (dodge, matador), vx 0.3 with wz +-1.0 (a charger turning); RECHECK_WALK_CMDS), kicked while
walking (kickwalk: walk vx 0.3, kicked at 1.2 m/s after 1 s, the twist KEPT after the kick: with the
command pause, the run's rule, and a `_nopause` control that keeps it even while down; this tests the pause's
premise directly, since on the enlarged floor walking alone rarely falls), pile-up (the opponent dropped across the
face-down robot, both VelStand at zero twist), and action noise sigma 0.3 / 0.5 (0.35 on request) on the face-up,
side and push families: 34 families at sigma 0, 54 with sigmas 0.3 and 0.5 (1296 envs at 24 per family). Each
step: obs61 = obs["actor"] with [48:51] = the family twist and [53] = the family head-yaw command;
a = policy(obs61) + N(0, sigma); env.step(a).

Command pause (`run_gate(cmd_pause=True)`, the default since the G1 calibration): each family's twist and head-yaw
command go through camera_pilot.update_cmd_pause, the learner's rule in the run: zero from a step with the TRUE
tilt > 35 deg until 5 consecutive raw-up steps of the metrics' own counter (the referee's 25 deg / 0.09 m rule).
So a fall while walking is followed by a zero command, as in the run, and its rise is measured. Push families stand
(zero twist) after the kick either way; a family with `pause=False` (the kickwalk control) is never paused.
cmd_pause=False reproduces the first G1 run (walk families kept their twist after a fall).

Metrics (GateMetrics) accumulate on device every step and are read once at the end. "Raw fallen": projected
gravity z > cos-gate of 40 deg or trunk z < 0.08 m; "raw up": tilt < 25 deg and z > 0.09 m (velstand cfg
:259-277, constants.py). A fall counts once raw fallen holds FALLEN_HOLD_STEPS (0.3 s); a rise is UP_HOLD_STEPS
(0.5 s) of raw up after the fall began, and t_rise is from the fall's first step to the first step of that hold.
Walking speeds and tracking errors are means over raw-up steps after WARMUP_STEPS (2 s) whose command was not
paused, as Pollen's yaw probe measures (velstand_policy.md:160-170).
Two exclusions keep harness artifacts out of every rate: an env whose trunk comes within OFF_FLOOR_MARGIN_M of the
floor's edge or below its top is "off floor" (latched) and leaves every pool of its family (reported per family);
and a fall (push, walk, kickwalk) that starts too late for a rise within RISE_WINDOW_S (the rules' p90 bound) plus
the up-hold to be seen before the run ends is "censored": out of the rise numerator and denominator (reported).

Variants (plan 9.3): A = groundcontact, 10/20 (the spec's default); B = allcollisions, 10/20; C = allcollisions,
30/50. The allcollisions model is assigned by swapping only the entity's spec_fn: MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
differs from MICRODUCK_STANDUP_ROBOT_CFG in nothing else (microduck_constants.py:212-233), so each duck keeps its
own actuators (the opponent the Arena's nominal battery, tug env.py:197-201).

Above the marker (pure torch, Python 3.9; tested on the laptop with tests/v2/fakes.py): families, the per-env
layout, spawn geometry, the floor frame and each family's reach, GetupSpawnEvent, GateMetrics, the summary and
verdict, the probe's "no track" percept and the step loop `run_gate` (it only uses the env's public API). Below it:
VelStandDuckAction(Cfg), GetupProneEvent, the gate scene (`getup_gate_scene`, `floor_stats`), the variant switch,
`make_getup_gate_cfg`, `make_probe_policy` and the scene statistics.
Host syncs: at build, at resets (the prone event splits envs by family; a harness, not the training path) and in
`summary()`; none per step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from duck_sumo.v2.camera_pilot import update_cmd_pause   # pure (camera_pilot has no mjlab part), as styles.py
from duck_sumo.v2.constants import (
    CTRL_DT,
    FALLEN_GRAVITY_Z,
    FALLEN_HEIGHT_M,
    FALLEN_HOLD_STEPS,
    G1_FLOOR_HALF_EXTENT_M,
    OBS_DIM,
    PERCEPT_V2_DIM,
    SPAWN_Z_RANGE_M,
    TWIST_LIMITS,
    UP_GRAVITY_Z,
    UP_HEIGHT_M,
    UP_HOLD_STEPS,
    steps,
)
from duck_sumo.v2.geom import wrap_to_pi

Tensor = torch.Tensor

# --- harness constants (module-local: only the gate uses them) ---------------------------------------------
GATE_EPISODE_S = 12.5
GATE_DEFAULT_ENVS = 256
GATE_PER_FAMILY = 24                    # >= 24 envs per family, variant and sigma (plan 9.3)
OPP_FAR_M = 1.2                         # the standing opponent, facing away
KICK_STEP = steps(1.0)                  # 50: push families are kicked after this step
WALK_BEFORE_KICK_MPS = 0.15
WARMUP_STEPS = steps(2.0)               # 100: walking metrics from here
PILEUP_RISE_S = 8.0
PILEUP_DROP_Z_M = 0.12                  # the opponent's trunk this far above the prone robot's
PRONE_Z_RANGE_M = (0.05, 0.09)          # velstand cfg :582-594 (installed helper's defaults are 0.20-0.25)
TWIST_COLS = (48, 51)                   # twist command in the 61-number observation (symmetry.py:15)
HEAD_YAW_COL = 53                       # head command (neck_pitch, head_pitch, head_yaw, head_roll) at 51:55
CONTACT_SAMPLE_EVERY = 10               # contact peaks are sampled (host sync) every this many steps
WALK_RISE_MIN_FALLS = 10                # the rise-after-walking-fall rule gates only with at least this many falls
RISE_WINDOW_S = 5.0                     # the rise rules' t_rise p90 bound; a fall with less than this plus the
                                        # up-hold left in the run is censored (its rise could not be seen)
OFF_FLOOR_MARGIN_M = 0.25               # trunk |x| or |y| beyond the floor's half extent minus this: off the floor
OFF_FLOOR_Z_M = -0.05                   # trunk height over the env origin below this: through or off the floor
PUSH_TRAVEL_M = 1.0                     # family_reach_m's allowance for a kicked duck's slide (kicks <= 1.2 m/s)
# Kicked while walking (the pause's premise, tested directly): walk at vx 0.30, kick, KEEP the twist.
KICKWALK_VX = 0.30                      # the first G1 cap; re-check 2026-11-02 ran at it
KICKWALK_KICK_MPS = 1.2                 # the first G1 run's push_walk_k1.2: 21/24 fell
NOPAUSE_SUFFIX = "_nopause"             # a family never paused (the control)
# Walk commands (vx, vy, wz, head_yaw) the run's pilots send that the first G1 run never tested (G1 calibration
# re-check): the retreater's RETREAT_VX and the backpedal's BACKPEDAL_VX, the dodge / matador sidestep at
# +-DODGE_VY = +-MATADOR_VY, and a charger turning (vx 0.3 with +-TWIST_LIMITS[2]).
RECHECK_WALK_CMDS = ((-0.2, 0.0, 0.0, 0.0), (-0.3, 0.0, 0.0, 0.0), (0.0, 0.3, 0.0, 0.0), (0.0, -0.3, 0.0, 0.0),
                     (0.3, 0.0, 1.0, 0.0), (0.3, 0.0, -1.0, 0.0))
VARIANTS: Dict[str, Tuple[str, Tuple[int, int]]] = {
    "A": ("groundcontact", (10, 20)),   # the spec's "Arena collision set", the tug's solver
    "B": ("allcollisions", (10, 20)),
    "C": ("allcollisions", (30, 50)),   # VelStand's production solver
}
COLLISIONS = ("groundcontact", "allcollisions")

# Prone codes (non-negative, rule 10) and the installed helper's 0/1 probabilities that make each deterministic.
PRONE_NONE, PRONE_FACE_DOWN, PRONE_FACE_UP, PRONE_SIDE = range(4)
PRONE_NAMES = ("none", "face_down", "face_up", "side")
# (face_down_prob, side_prob) per prone code
PRONE_HELPER_ARGS = {PRONE_FACE_DOWN: (1.0, 0.0), PRONE_FACE_UP: (0.0, 0.0), PRONE_SIDE: (0.5, 1.0)}
KINDS = ("prone", "push", "walk", "pileup", "kickwalk")
KIND_PRONE, KIND_PUSH, KIND_WALK, KIND_PILEUP, KIND_KICKWALK = range(5)

# The probe's camera columns: "no track" (plan 9.3): valid 0 with the track columns 0 (as PerceptV2.observe gives
# an invalid track, plan 5.5), own r/R 0 (the duck stands at the ring centre), the centre straight ahead (sin 0,
# cos 1), both rates 0. Columns follow WP3's layout: v1's 8 (perception.py:17-24) + range rate + bearing rate.
NO_TRACK_PERCEPT = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
assert len(NO_TRACK_PERCEPT) == PERCEPT_V2_DIM


# --- families --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilySpec:
    """One G1 family: what the robot is commanded and how it starts."""

    name: str
    kind: int                                   # KIND_*
    twist: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # walk, kickwalk: whole run; push: before the kick
    head_yaw: float = 0.0                       # head-yaw command (column 53)
    prone: int = PRONE_NONE
    random_joints: bool = False
    kick_mps: float = 0.0
    sigma: float = 0.0                          # action noise std, rad
    pause: bool = True                          # False: run_gate never pauses this family's command (a control)


def _fmt(x: float) -> str:
    return f"{x:+.1f}" if x else "0"


def _with_sigma(f: FamilySpec, sigma: float) -> FamilySpec:
    return dc_replace(f, name=f"{f.name}@s{sigma:g}", sigma=float(sigma))


def prone_families() -> Tuple[FamilySpec, ...]:
    out = []
    for code in (PRONE_FACE_DOWN, PRONE_FACE_UP, PRONE_SIDE):
        for rj in (False, True):
            out.append(FamilySpec(f"prone_{PRONE_NAMES[code]}_{'rand' if rj else 'home'}", KIND_PRONE, prone=code,
                                  random_joints=rj))
    return tuple(out)


def push_families() -> Tuple[FamilySpec, ...]:
    out = []
    for walk in (False, True):
        for kick in (0.8, 1.0, 1.2):
            twist = (WALK_BEFORE_KICK_MPS, 0.0, 0.0) if walk else (0.0, 0.0, 0.0)
            out.append(FamilySpec(f"push_{'walk' if walk else 'stand'}_k{kick:g}", KIND_PUSH, twist=twist,
                                  kick_mps=kick))
    return tuple(out)


def walk_name(vx: float, vy: float, wz: float, hy: float = 0.0) -> str:
    """A walk family's name, e.g. walk_vx0.3_wz-1, walk_vy+0.3, walk_vx-0.2."""
    parts = [f"vx{vx:g}" if vx else "", f"vy{vy:+g}" if vy else "", f"wz{wz:+g}" if wz else "",
             f"head{hy:+g}" if hy else ""]
    return "walk_" + "_".join(p for p in parts if p)


def walk_families() -> Tuple[FamilySpec, ...]:
    """The first G1 run's 13 walk families, then the re-check's RECHECK_WALK_CMDS (6)."""
    cmds = [(vx, 0.0, 0.0, 0.0) for vx in (0.2, 0.3, 0.4)]
    cmds += [(0.0, vy, 0.0, 0.0) for vy in (0.2, -0.2)]
    cmds += [(0.0, 0.0, wz, 0.0) for wz in (0.6, -0.6, 1.0, -1.0)]
    cmds += [(0.2, 0.0, wz, 0.0) for wz in (0.6, -0.6)]
    cmds += [(0.3, 0.0, 0.0, hy) for hy in (0.8, -0.8)]
    cmds += list(RECHECK_WALK_CMDS)
    return tuple(FamilySpec(walk_name(vx, vy, wz, hy), KIND_WALK, twist=(vx, vy, wz), head_yaw=hy)
                 for vx, vy, wz, hy in cmds)


RECHECK_WALK_FAMILIES = tuple(walk_name(*c) for c in RECHECK_WALK_CMDS)


def kickwalk_families() -> Tuple[FamilySpec, ...]:
    """Kicked while walking at vx 0.30, the twist kept after the kick: with the command pause (the run's rule)
    and the `_nopause` control (the command kept even while down). Sigma 0 only."""
    name = f"kickwalk_vx{KICKWALK_VX:g}_k{KICKWALK_KICK_MPS:g}"
    twist = (KICKWALK_VX, 0.0, 0.0)
    return (FamilySpec(name, KIND_KICKWALK, twist=twist, kick_mps=KICKWALK_KICK_MPS),
            FamilySpec(name + NOPAUSE_SUFFIX, KIND_KICKWALK, twist=twist, kick_mps=KICKWALK_KICK_MPS, pause=False))


KICKWALK_FAMILIES = tuple(f.name for f in kickwalk_families())


def family_reach_m(f: FamilySpec, episode_s: float = GATE_EPISODE_S) -> float:
    """An upper bound on how far family `f`'s robot gets from its spawn in one run: its commanded planar speed for
    the whole run (VelStand walks slower than commanded: G1 A 0.18 m/s at vx 0.4) plus PUSH_TRAVEL_M when kicked.
    The gate's floor must outlast it (G1_FLOOR_HALF_EXTENT_M - OFF_FLOOR_MARGIN_M)."""
    return math.hypot(f.twist[0], f.twist[1]) * float(episode_s) + (PUSH_TRAVEL_M if f.kick_mps > 0 else 0.0)


def floor_frame_boxes(inner: float, outer: float, half_thick: float
                      ) -> List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]]:
    """(name, centre, half extents) of the boxes that extend a square floor of half extent `inner` (top face at
    z = 0, `half_thick` thick) to `outer`: north and south strips the full width, east and west strips between
    them. They do not overlap the inner floor or each other; the tug's `tiles` cuts each into <= 2 m tiles (D18)."""
    if not 0.0 < inner < outer:
        raise ValueError(f"floor frame needs 0 < inner {inner} < outer {outer}")
    w, c, z = 0.5 * (outer - inner), 0.5 * (outer + inner), -float(half_thick)
    t = float(half_thick)
    return [("gate_floor_north", (0.0, c, z), (outer, w, t)), ("gate_floor_south", (0.0, -c, z), (outer, w, t)),
            ("gate_floor_east", (c, 0.0, z), (w, inner, t)), ("gate_floor_west", (-c, 0.0, z), (w, inner, t))]


def within_caps(twist: Sequence[float], limits: Sequence[float] = TWIST_LIMITS) -> bool:
    """|vx| <= limits[0], |vy| <= limits[1], |wz| <= limits[2] (the run's command caps, constants TWIST_LIMITS)."""
    return all(abs(float(v)) <= float(lim) + 1e-9 for v, lim in zip(twist, limits))


def pileup_family() -> FamilySpec:
    return FamilySpec("pileup", KIND_PILEUP, prone=PRONE_FACE_DOWN)


def g1_families(sigmas: Sequence[float] = (0.3, 0.5)) -> Tuple[FamilySpec, ...]:
    """Every G1 family: sigma 0 everywhere, then each sigma in `sigmas` on the face-up, side and push families."""
    base = prone_families() + push_families() + walk_families() + (pileup_family(),) + kickwalk_families()
    noisy = [f for f in prone_families() if f.prone in (PRONE_FACE_UP, PRONE_SIDE)] + list(push_families())
    return base + tuple(_with_sigma(f, s) for s in sigmas if s > 0 for f in noisy)


def probe_families() -> Tuple[FamilySpec, ...]:
    """The probe's families (plan 9.3): walking and prone, sigma 0."""
    return walk_families() + prone_families()


def family_spec(name: str) -> FamilySpec:
    """A family by name (any of g1_families((0.3, 0.35, 0.5)))."""
    table = _FAMILY_TABLE
    if name not in table:
        raise KeyError(f"unknown G1 family {name!r}; known: {sorted(table)}")
    return table[name]


_FAMILY_TABLE = {f.name: f for f in g1_families((0.3, 0.35, 0.5))}


def select_families(families: Sequence[FamilySpec], patterns: Optional[Sequence[str]]) -> Tuple[FamilySpec, ...]:
    """The families whose name starts with any of `patterns` (all of them when None or empty)."""
    if not patterns:
        return tuple(families)
    out = tuple(f for f in families if any(f.name.startswith(p) for p in patterns))
    if not out:
        raise ValueError(f"no family matches {list(patterns)}")
    return out


class FamilyLayout:
    """Per-env family assignment (env e runs family e % F) and its per-env tensors, built once on the host."""

    def __init__(self, families: Sequence[FamilySpec], num_envs: int, device="cpu"):
        if not families:
            raise ValueError("no families")
        self.families = tuple(families)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        F = len(self.families)
        fam = [e % F for e in range(self.num_envs)]
        self.counts = [fam.count(i) for i in range(F)]
        specs = [self.families[i] for i in fam]
        dev = self.device
        self.family = torch.tensor(fam, dtype=torch.long, device=dev)
        self.kind = torch.tensor([s.kind for s in specs], dtype=torch.long, device=dev)
        self.twist_pre = torch.tensor([s.twist for s in specs], dtype=torch.float32, device=dev).reshape(-1, 3)
        # push families stand (zero twist) after the kick; every other family (kickwalk too) keeps its twist
        self.twist_post = torch.where((self.kind == KIND_PUSH)[:, None], torch.zeros_like(self.twist_pre),
                                      self.twist_pre)
        self.pausable = torch.tensor([s.pause for s in specs], dtype=torch.bool, device=dev)
        self.head_yaw = torch.tensor([s.head_yaw for s in specs], dtype=torch.float32, device=dev)
        self.sigma = torch.tensor([s.sigma for s in specs], dtype=torch.float32, device=dev)
        self.kick = torch.tensor([s.kick_mps for s in specs], dtype=torch.float32, device=dev)
        self.prone = torch.tensor([s.prone for s in specs], dtype=torch.long, device=dev)
        self.random_joints = torch.tensor([s.random_joints for s in specs], dtype=torch.bool, device=dev)
        self.starts_fallen = (self.kind == KIND_PRONE) | (self.kind == KIND_PILEUP)
        self.kick_ids = torch.tensor([e for e, s in enumerate(specs) if s.kick_mps > 0], dtype=torch.long,
                                     device=dev)

    @property
    def names(self) -> List[str]:
        return [f.name for f in self.families]

    def commands(self, step: int) -> Tuple[Tensor, Tensor]:
        """(twist (n, 3), head_yaw (n,)) for the step about to run; `step` is the number of steps already taken
        (a Python int: no sync)."""
        return (self.twist_pre if step < KICK_STEP else self.twist_post), self.head_yaw


def apply_family_inputs(obs61: Tensor, twist: Tensor, head_yaw: Tensor) -> Tensor:
    """A copy of the 61-number observation with the twist (48:51) and the head-yaw command (53) replaced."""
    out = obs61[:, :OBS_DIM].clone()
    out[:, TWIST_COLS[0]:TWIST_COLS[1]] = twist
    out[:, HEAD_YAW_COL] = head_yaw
    return out


# --- spawn geometry --------------------------------------------------------------------------------------------


def quat_from_yaw(yaw: Tensor) -> Tensor:
    """(k, 4) wxyz of a pure yaw."""
    h = 0.5 * yaw
    z = torch.zeros_like(yaw)
    return torch.stack((torch.cos(h), z, z, torch.sin(h)), dim=-1)


def face_down_quat(yaw: Tensor) -> Tensor:
    """(k, 4) wxyz: lying face down (+90 deg pitch) with heading `yaw`, the installed helper's formula
    (mdp.py set_random_prone_orientation: [s cy, -s sy, s cy, s sy])."""
    s = 2.0 ** -0.5
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack((s * cy, -s * sy, s * cy, s * sy), dim=-1)


def lying_heading(quat: Tensor) -> Tensor:
    """(k,): the world heading of the trunk's z axis projected on the floor (where a lying duck's head points).
    Defined for prone poses, where the yaw formula degenerates (gimbal lock at 90 deg pitch)."""
    w, x, y, z = quat.unbind(-1)
    zx = 2.0 * (x * z + w * y)   # R[:, 2] = the body z axis in the world frame
    zy = 2.0 * (y * z - w * x)
    return torch.atan2(zy, zx)


def spawn_poses(origins: Tensor, yaw_robot: Tensor, theta: Tensor, z_robot: Tensor, z_opp: Tensor
                ) -> Tuple[Tensor, Tensor]:
    """(robot pose (k, 7), opponent pose (k, 7)), world frame: the robot upright at its env origin with heading
    `yaw_robot`; the opponent OPP_FAR_M away along `theta`, facing away from the robot (heading theta)."""
    robot = torch.cat((origins[:, :2], (origins[:, 2] + z_robot)[:, None], quat_from_yaw(yaw_robot)), dim=-1)
    far = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1) * OPP_FAR_M
    opp = torch.cat((origins[:, :2] + far, (origins[:, 2] + z_opp)[:, None], quat_from_yaw(theta)), dim=-1)
    return robot, opp


def pileup_pose(robot_pos: Tensor, robot_quat: Tensor) -> Tensor:
    """(k, 7): the opponent lying face down across the prone robot, PILEUP_DROP_Z_M above its trunk, heading
    turned 90 deg from the robot's lying heading (so the two trunks cross)."""
    heading = wrap_to_pi(lying_heading(robot_quat) + 0.5 * math.pi)
    pos = robot_pos.clone()
    pos[:, 2] = pos[:, 2] + PILEUP_DROP_Z_M
    return torch.cat((pos, face_down_quat(heading)), dim=-1)


def _as_ids(env_ids, num_envs: int, device) -> Tensor:
    """mjlab passes reset events a long tensor, or slice(None) when env_ids is None (event_manager.py:291-299)."""
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(num_envs, device=device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    return torch.as_tensor(env_ids, device=device).long()


class GetupSpawnEvent:
    """Reset event in reset_base's slot: writes BOTH ducks' root state (pose and zero velocity), the robot upright
    at its env origin with a random heading, the opponent OPP_FAR_M away facing away (`spawn_poses`). Prone and
    pile-up poses are written later by GetupProneEvent, after the joint resets. params: {"families": names}."""

    def __init__(self, cfg, env):
        self.layout = FamilyLayout([family_spec(n) for n in cfg.params["families"]], env.num_envs, env.device)
        self.robot, self.opponent = env.scene["robot"], env.scene["opponent"]

    def __call__(self, env, env_ids, families: Sequence[str] = ()) -> None:
        del families   # resolved once in __init__
        ids = _as_ids(env_ids, env.num_envs, env.device)
        k = ids.shape[0]
        dev = ids.device
        origins = env.scene.env_origins[ids]
        yaw = (torch.rand(k, device=dev) * 2.0 - 1.0) * math.pi
        theta = (torch.rand(k, device=dev) * 2.0 - 1.0) * math.pi
        lo, hi = SPAWN_Z_RANGE_M
        z_r = lo + (hi - lo) * torch.rand(k, device=dev)
        z_o = lo + (hi - lo) * torch.rand(k, device=dev)
        robot_pose, opp_pose = spawn_poses(origins, yaw, theta, z_r, z_o)
        zeros = torch.zeros(k, 6, device=dev)
        self.robot.write_root_state_to_sim(torch.cat((robot_pose, zeros), dim=-1), env_ids=ids)
        self.opponent.write_root_state_to_sim(torch.cat((opp_pose, zeros), dim=-1), env_ids=ids)

    def reset(self, env_ids=None) -> None:
        del env_ids


# --- metrics ----------------------------------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolation percentile (numpy's default), None for no values."""
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


class GateMetrics:
    """Per-env get-up and walking statistics, accumulated on device (no host sync until `summary`)."""

    def __init__(self, layout: FamilyLayout, dt: float = CTRL_DT, kick_step: int = KICK_STEP,
                 warmup_steps: int = WARMUP_STEPS, floor_half_extent: float = G1_FLOOR_HALF_EXTENT_M):
        self.layout = layout
        self.dt = float(dt)
        self.kick_step = int(kick_step)
        self.warmup_steps = int(warmup_steps)
        self.edge = float(floor_half_extent) - OFF_FLOOR_MARGIN_M   # trunk |x| or |y| beyond this: off the floor
        n, dev = layout.num_envs, layout.device
        i32 = dict(dtype=torch.int32, device=dev)
        self.down_held = torch.zeros(n, **i32)
        self.up_held = torch.zeros(n, **i32)
        self.opp_down_held = torch.zeros(n, **i32)
        self.fell = layout.starts_fallen.clone()                 # prone / pile-up start fallen, at step 0
        self.fall_step = torch.where(self.fell, 0, -1).to(torch.int32)
        self.rise_step = torch.full((n,), -1, **i32)
        self.pre_kick_fall = torch.zeros(n, dtype=torch.bool, device=dev)
        self.opp_fell = torch.zeros(n, dtype=torch.bool, device=dev)
        self.nan = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sums = torch.zeros(n, 7, device=dev)   # vx, vy, wz, lin_err, ang_err, head_err, n_steady
        self.paused_steps = torch.zeros(n, **i32)   # steps run with the command paused (run_gate cmd_pause)
        self.off_floor = torch.zeros(n, dtype=torch.bool, device=dev)   # latched: left the floor (excluded)
        self.has_kick = layout.kick > 0             # push and kickwalk: only falls after the kick count
        self.is_walk = layout.kind == KIND_WALK
        self.steps = 0

    def update(self, step: int, gz: Tensor, z: Tensor, lin_vel_b: Tensor, ang_vel_b: Tensor, head_q: Tensor,
               twist: Tensor, head_cmd: Tensor, finite: Tensor, opp_gz: Tensor, opp_z: Tensor,
               paused: Optional[Tensor] = None, xy: Optional[Tensor] = None) -> None:
        """One step's state. `step` (Python int) = steps taken so far, including this one; `gz` / `z` the robot's
        projected gravity z and trunk height over its env origin; velocities body frame; `head_q` the head_yaw
        joint; `twist` / `head_cmd` what the step ran with; `finite` (n,) bool; `paused` (n,) bool: the step ran
        with its command paused (zero), so it is not a steady walking step (None: nobody paused); `xy` (n, 2) the
        trunk's xy over its env origin (None: the off-floor test uses the height alone)."""
        off = z < OFF_FLOOR_Z_M
        if xy is not None:
            off = off | (xy.abs().amax(dim=-1) > self.edge)
        self.off_floor |= off
        raw_f = (gz > FALLEN_GRAVITY_Z) | (z < FALLEN_HEIGHT_M)
        raw_u = (gz < UP_GRAVITY_Z) & (z > UP_HEIGHT_M)
        self.down_held.copy_(torch.where(raw_f, self.down_held + 1, torch.zeros_like(self.down_held)))
        self.up_held.copy_(torch.where(raw_u, self.up_held + 1, torch.zeros_like(self.up_held)))
        latched = self.down_held >= FALLEN_HOLD_STEPS
        counting = ~self.has_kick | (step > self.kick_step)         # kicked families: only falls after the kick
        self.pre_kick_fall |= latched & self.has_kick & (step <= self.kick_step)
        new_fall = latched & ~self.fell & counting
        self.fall_step.copy_(torch.where(new_fall, step - FALLEN_HOLD_STEPS + 1, self.fall_step))
        self.fell |= new_fall
        risen = self.fell & (self.rise_step < 0) & (self.up_held >= UP_HOLD_STEPS)
        self.rise_step.copy_(torch.where(risen, step - UP_HOLD_STEPS + 1, self.rise_step))

        steady_b = self.is_walk & raw_u & (step > self.warmup_steps) & ~self.off_floor
        if paused is not None:   # a paused step is not walking: never counted against tracking
            steady_b = steady_b & ~paused
            self.paused_steps.add_(paused.to(torch.int32))
        steady = steady_b.float()
        lin_err = (twist[:, :2] - lin_vel_b[:, :2]).norm(dim=-1)
        ang_err = (twist[:, 2] - ang_vel_b[:, 2]).abs()
        head_err = (head_q - head_cmd).abs()
        vals = torch.stack((lin_vel_b[:, 0], lin_vel_b[:, 1], ang_vel_b[:, 2], lin_err, ang_err, head_err,
                            torch.ones_like(head_err)), dim=-1)
        self.sums += torch.nan_to_num(vals) * steady[:, None]

        opp_f = (opp_gz > FALLEN_GRAVITY_Z) | (opp_z < FALLEN_HEIGHT_M)
        self.opp_down_held.copy_(torch.where(opp_f, self.opp_down_held + 1, torch.zeros_like(self.opp_down_held)))
        self.opp_fell |= self.opp_down_held >= FALLEN_HOLD_STEPS
        self.nan |= ~finite
        self.steps = max(self.steps, int(step))

    def last_observable_fall_step(self) -> int:
        """The latest fall step whose rise within RISE_WINDOW_S, plus its UP_HOLD_STEPS hold, still fits in the
        steps run so far: a rise is recorded at rise_step + UP_HOLD_STEPS - 1 <= steps, rise_step <= fall + window."""
        return self.steps - int(round(RISE_WINDOW_S / self.dt)) - UP_HOLD_STEPS + 1

    def summary(self) -> List[Dict[str, object]]:
        """One row per family (host sync: call once, at the end). Every count is over the family's on-floor envs
        (`n_valid`; `off_floor` envs are left out). Rise rates: prone and pile-up over every on-floor env (all start
        fallen); push, walk and kickwalk over the on-floor falls (after the kick, for kicked families) that started
        by `last_observable_fall_step()`; later falls are `censored` (out of `rose` and `rise_den`). `fell` counts
        every on-floor fall (the walking-fall rates)."""
        lay = self.layout
        cols = [lay.family, self.fell.long(), self.fall_step.long(), self.rise_step.long(),
                self.pre_kick_fall.long(), self.opp_fell.long(), self.nan.long(), self.paused_steps.long(),
                self.off_floor.long()]
        fam, fell, f_step, r_step, pre, opp, nan, paused, off = torch.stack(cols, dim=-1).cpu().T.tolist()
        sums = self.sums.cpu().tolist()
        last_ok = self.last_observable_fall_step()
        rows = []
        for i, spec in enumerate(lay.families):
            envs = [e for e in range(lay.num_envs) if fam[e] == i]
            n = len(envs)
            valid = [e for e in envs if not off[e]]
            fallen = [e for e in valid if fell[e]]
            if spec.kind in (KIND_PRONE, KIND_PILEUP):   # start fallen at step 0: never censored
                scored, censored = valid, []
            else:
                scored = [e for e in fallen if f_step[e] <= last_ok]
                censored = [e for e in fallen if f_step[e] > last_ok]
            rose = [e for e in scored if fell[e] and r_step[e] >= 0]
            t_rise = [(r_step[e] - f_step[e]) * self.dt for e in rose]
            den = len(scored)
            s = [sum(sums[e][j] for e in envs) for j in range(7)]
            steady = s[6]
            mean = (lambda j: s[j] / steady) if steady > 0 else (lambda j: None)
            rows.append({
                "family": spec.name, "kind": KINDS[spec.kind], "sigma": spec.sigma, "pause": spec.pause, "n": n,
                "n_valid": len(valid), "off_floor": n - len(valid), "censored": len(censored),
                "censored_rose": sum(1 for e in censored if r_step[e] >= 0),
                "fell": len(fallen), "pre_kick_fell": sum(pre[e] for e in valid),
                "rose": len(rose), "rise_den": den, "rise_rate": (len(rose) / den) if den else None,
                "rise_8s": sum(1 for t in t_rise if t <= PILEUP_RISE_S),
                "t_rise_p50": _percentile(t_rise, 50), "t_rise_p90": _percentile(t_rise, 90),
                "t_rise": [round(t, 3) for t in t_rise],
                "twist": list(spec.twist), "head_yaw": spec.head_yaw,
                "vx": mean(0), "vy": mean(1), "wz": mean(2), "lin_err": mean(3), "ang_err": mean(4),
                "head_err": mean(5), "steady_steps": steady,
                "nan": sum(nan[e] for e in envs), "opp_fell": sum(opp[e] for e in envs),
                "paused_steps": sum(paused[e] for e in envs), "fall_steps": [f_step[e] for e in fallen],
            })
        return rows


# --- verdict ----------------------------------------------------------------------------------------------------


def _pool(rows: Sequence[Mapping[str, object]], pred: Callable[[Mapping[str, object]], bool]):
    """(rose, denominator, t_rise values, rows) pooled over the rows matching `pred`."""
    sel = [r for r in rows if pred(r)]
    num = sum(int(r["rose"]) for r in sel)
    den = sum(int(r["rise_den"]) for r in sel)
    ts = [t for r in sel for t in r["t_rise"]]
    return num, den, ts, sel


def _rate(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _n_valid(r: Mapping[str, object]) -> int:
    """A row's on-floor env count (rows from before the off-floor exclusion count every env)."""
    return int(r.get("n_valid", r["n"]))


def gate_verdict(rows: Sequence[Mapping[str, object]], contacts: Optional[Mapping[str, int]] = None,
                 nconmax: Optional[int] = None, njmax: Optional[int] = None, cmd_pause: bool = True,
                 limits: Sequence[float] = TWIST_LIMITS) -> Dict[str, object]:
    """The G1 pass rules (plan 9.3, with the G1 calibration's walking rules) on `GateMetrics.summary()` rows (one
    variant). Returns {"checks": [{name, ok, blocking, detail}], "passed": all blocking ok, "max_action_std": 0.5 |
    0.35, "pileup_ok": bool | None, "cmd_pause": cmd_pause}. Non-blocking checks are INFO lines.
    `contacts` = {"peak_world", "peak_nefc"} when measured; unmeasured contact checks are non-blocking.

    Every rate is over on-floor envs (rows' `n_valid`; `off_floor` envs are reported in an INFO line) and every
    rise rate leaves out censored falls (rows' `rise_den`). Rows without those keys (older JSONs) count every env.

    Walking (sigma 0 walk families), since the G1 calibration:
      INFO    walking falls <= 2 % over the families inside the run's command caps (`within_caps`, from `limits` =
              TWIST_LIMITS: vx 0.4 is outside). Not blocking, as the calibration decided ("falls are not scored
              and the duck gets up once the command pauses, so this does not block"): the rise rules below gate;
      INFO    the original rule, walking falls <= 2 % over every walk family (vx 0.4 included, which the run no
              longer sends);
      gating  rise after a walking fall (the command paused) >= 90 % and its t_rise p90 <= RISE_WINDOW_S, pooled
              over every walk family, when there are >= WALK_RISE_MIN_FALLS scored falls and `cmd_pause` (the
              run paused the command); INFO otherwise (a run with --no-cmd-pause measures the first G1 run's
              behaviour).
    Kicked while walking at 0.30 m/s (kickwalk, the pause's premise tested directly):
      gating  rise >= 90 % and t_rise p90 <= RISE_WINDOW_S for the paused family, with the same conditions;
      INFO    the `_nopause` control's rise rate (the command kept while down), which says whether the pause is
              needed for VelStand to get up at all."""
    checks: List[Dict[str, object]] = []

    def check(name: str, value: Optional[float], ok_fn, detail: str, blocking: bool = True) -> None:
        ok = value is not None and bool(ok_fn(value))
        checks.append({"name": name, "ok": ok, "blocking": blocking, "value": value, "detail": detail})

    def rate_check(name, pred, thresh, blocking=True):
        num, den, _, sel = _pool(rows, pred)
        r = _rate(num, den)
        check(name, r, lambda v: v >= thresh, f"{num}/{den} over {len(sel)} families (need >= {thresh:.0%})",
              blocking)
        return r, den

    s0 = lambda r: r["sigma"] == 0.0   # noqa: E731
    rate_check("rise: HOME prone >= 95%", lambda r: r["kind"] == "prone" and s0(r) and r["family"].endswith("_home"),
               0.95)
    rate_check("rise: random-joint prone >= 85%",
               lambda r: r["kind"] == "prone" and s0(r) and r["family"].endswith("_rand"), 0.85)
    num, den, ts, sel = _pool(rows, lambda r: r["kind"] == "push" and s0(r))
    check("rise: push falls >= 90%", _rate(num, den), lambda v: v >= 0.90,
          f"{num}/{den} fell-then-rose over {len(sel)} families (need >= 90%)")
    p90 = _percentile(ts, 90)
    check("push falls t_rec p90 <= 5 s", p90, lambda v: v <= RISE_WINDOW_S, f"p90 {p90} s over {len(ts)} rises")
    rate_check("rise: sigma 0.3 families >= 85%", lambda r: r["sigma"] == 0.3 and r["kind"] in ("prone", "push"),
               0.85)
    walk = [r for r in rows if r["kind"] == "walk" and s0(r)]
    capped = [r for r in walk if within_caps(r["twist"], limits)]
    lx, ly, lz = (float(x) for x in limits)
    n_cap = sum(_n_valid(r) for r in capped)
    falls_cap = sum(int(r["fell"]) for r in capped)
    check(f"walking falls <= 2% within the run's command caps (|vx| <= {lx:g}, |vy| <= {ly:g}, |wz| <= {lz:g})",
          (falls_cap / n_cap) if n_cap else None, lambda v: v <= 0.02,
          f"{falls_cap}/{n_cap} on-floor envs over {len(capped)} families (head-yaw families included; outside the "
          f"caps: {[r['family'] for r in walk if r not in capped]}); not blocking (G1 calibration: falls are not "
          "scored, the rise rules gate)", blocking=False)
    n_walk = sum(_n_valid(r) for r in walk)
    falls = sum(int(r["fell"]) for r in walk)
    check("walking falls <= 2% (original rule over every walk family, incl. vx 0.4, which the run no longer sends)",
          (falls / n_walk) if n_walk else None, lambda v: v <= 0.02,
          f"{falls}/{n_walk} on-floor envs over {len(walk)} families", blocking=False)

    def rise_rules(rate_name: str, p90_name: str, pred, what: str) -> None:
        """A rise rate >= 90 % and its t_rise p90 <= RISE_WINDOW_S, gating with the command paused and at least
        WALK_RISE_MIN_FALLS scored falls, else INFO."""
        num, den, ts, sel = _pool(rows, pred)
        cens = sum(int(r.get("censored", 0)) for r in sel)
        gate = bool(cmd_pause) and den >= WALK_RISE_MIN_FALLS
        why = "" if gate else (" (INFO: the command was not paused, --no-cmd-pause)" if not cmd_pause else
                               f" (INFO: fewer than {WALK_RISE_MIN_FALLS} {what})")
        check(rate_name, _rate(num, den), lambda v: v >= 0.90,
              f"{num}/{den} fell-then-rose over {len(sel)} families, {cens} later falls censored (need >= 90%){why}",
              blocking=gate)
        p = _percentile(ts, 90)
        check(p90_name, p, lambda v: v <= RISE_WINDOW_S, f"p90 {p} s over {len(ts)} rises{why}", blocking=gate)

    rise_rules("rise: walking falls (command paused) >= 90%", "walking falls t_rise p90 <= 5 s",
               lambda r: r["kind"] == "walk" and s0(r), "scored walking falls")
    rise_rules("rise: kicked while walking at 0.30 m/s (command paused) >= 90%",
               "kicked while walking (command paused) t_rise p90 <= 5 s",
               lambda r: r["kind"] == "kickwalk" and s0(r) and r.get("pause", True), "scored kicked-while-walking falls")
    num, den, ts, sel = _pool(rows, lambda r: r["kind"] == "kickwalk" and s0(r) and not r.get("pause", True))
    check("rise: kicked while walking at 0.30 m/s, command kept while down (control, no pause) >= 90%",
          _rate(num, den), lambda v: v >= 0.90,
          f"{num}/{den} fell-then-rose over {len(sel)} families, p90 {_percentile(ts, 90)} s: whether VelStand gets "
          "up with its walk command kept (the pause's premise)", blocking=False)
    off = [(r["family"], int(r.get("off_floor", 0))) for r in rows if int(r.get("off_floor", 0))]
    n_off = sum(k for _, k in off)
    check("no env left the floor (harness: such envs are left out of every rate)", float(n_off), lambda v: v == 0,
          f"{n_off} envs off the floor: {off}" if off else "0 envs off the floor", blocking=False)
    by = {r["family"]: r for r in rows}
    vx = by.get("walk_vx0.4", {}).get("vx")
    check("vx at a 0.4 command >= 0.12 m/s", vx, lambda v: v >= 0.12, f"mean vx {vx}")
    for sign in ("+", "-"):
        wz = by.get(f"walk_wz{sign}1", {}).get("wz")
        signed = None if wz is None else (wz if sign == "+" else -wz)
        check(f"in-place wz at {sign}1.0 >= 0.6 rad/s", signed, lambda v: v >= 0.6, f"mean wz {wz}")
    nan = sum(int(r["nan"]) for r in rows)
    check("0 NaN", float(nan), lambda v: v == 0, f"{nan} envs with a non-finite observation or pose")
    if contacts and nconmax:
        pw = contacts.get("peak_world")
        check("peak contacts per world < 0.8 x nconmax", pw, lambda v: v < 0.8 * nconmax, f"{pw} vs {nconmax}")
    else:
        check("peak contacts per world < 0.8 x nconmax", None, bool, "not measured", blocking=False)
    if contacts and njmax:
        pe = contacts.get("peak_nefc")
        check("nefc < 0.8 x njmax", pe, lambda v: v < 0.8 * njmax, f"{pe} vs {njmax}")
    else:
        check("nefc < 0.8 x njmax", None, bool, "not measured", blocking=False)

    # Deciding, not blocking.
    r05, d05 = rate_check("sigma 0.5 rise >= 80% (decides V2_MAX_ACTION_STD)",
                          lambda r: r["sigma"] == 0.5 and r["kind"] in ("prone", "push"), 0.80, blocking=False)
    max_std = 0.5 if (r05 is not None and r05 >= 0.80) else 0.35
    if max_std == 0.35:
        r035, d035 = rate_check("sigma 0.35 rise >= 85% (needed once the cap is 0.35)",
                                lambda r: r["sigma"] == 0.35 and r["kind"] in ("prone", "push"), 0.85,
                                blocking=any(r["sigma"] == 0.35 for r in rows))
    pile = by.get("pileup")
    pile_n = _n_valid(pile) if pile else 0
    pile_rate = (int(pile["rise_8s"]) / pile_n) if pile_n else None
    check("pile-up: bottom duck rises within 8 s >= 85% (D1 input)", pile_rate, lambda v: v >= 0.85,
          f"{pile and pile['rise_8s']}/{pile_n}", blocking=False)
    for sign in ("+", "-"):
        h = by.get(f"walk_vx0.3_head{sign}0.8", {}).get("head_err")
        check(f"head-yaw tracking error at {sign}0.8 (reported)", h, lambda v: True, f"mean |q - cmd| {h} rad",
              blocking=False)
    passed = all(c["ok"] for c in checks if c["blocking"])
    return {"checks": checks, "passed": passed, "max_action_std": max_std,
            "pileup_ok": None if pile_rate is None else pile_rate >= 0.85, "cmd_pause": bool(cmd_pause)}


def probe_summary(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """The probe's numbers (G3b, plan 9.3): walking lin-vel tracking error (steady-step weighted), walking fall
    rate (over on-floor envs), and each prone family's rise rate."""
    walk = [r for r in rows if r["kind"] == "walk"]
    steady = sum(float(r["steady_steps"]) for r in walk)
    err = (sum(float(r["lin_err"] or 0.0) * float(r["steady_steps"]) for r in walk) / steady) if steady else None
    n = sum(_n_valid(r) for r in walk)
    return {
        "walk_lin_err": err,
        "walk_fall_rate": (sum(int(r["fell"]) for r in walk) / n) if n else None,
        "prone_rise": {r["family"]: r["rise_rate"] for r in rows if r["kind"] == "prone"},
    }


def probe_compare(base: Mapping[str, object], new: Mapping[str, object]) -> List[Dict[str, object]]:
    """G3b items 1-2 (plan 9.3), `new` (e.g. model_65) against `base` (model_20): walking error <= 1.10 x base,
    walking falls <= base + 2 points, every prone family's rise >= base - 5 points."""
    out = []

    def add(name, ok, detail):
        out.append({"name": name, "ok": bool(ok), "detail": detail})

    be, ne = base.get("walk_lin_err"), new.get("walk_lin_err")
    add("probe walking: lin-vel error <= 1.10 x baseline", be is not None and ne is not None and ne <= 1.10 * be,
        f"{ne} vs {be}")
    bf, nf = base.get("walk_fall_rate"), new.get("walk_fall_rate")
    add("probe walking: falls <= baseline + 2 points", bf is not None and nf is not None and nf <= bf + 0.02,
        f"{nf} vs {bf}")
    for fam, b in sorted(dict(base.get("prone_rise", {})).items()):
        v = dict(new.get("prone_rise", {})).get(fam)
        add(f"probe get-up: {fam} >= baseline - 5 points", b is not None and v is not None and v >= b - 0.05,
            f"{v} vs {b}")
    return out


# --- the step loop ----------------------------------------------------------------------------------------------


def gate_steps(episode_s: float = GATE_EPISODE_S, dt: float = CTRL_DT) -> int:
    """Steps in one run: the episode minus one, so the time-out never resets an env inside the run."""
    return int(round(episode_s / dt)) - 1


def run_gate(env, policy: Callable[[Tensor], Tensor], layout: FamilyLayout, num_steps: Optional[int] = None,
             contact_peak=None, log_every: int = 0, cmd_pause: bool = True,
             floor_half_extent: float = G1_FLOOR_HALF_EXTENT_M) -> GateMetrics:
    """Reset `env`, then step it `num_steps` times (default: the episode minus one) with
    `a = policy(obs61 with the family inputs) + N(0, sigma)`, kick the push families after KICK_STEP steps, and
    return the filled GateMetrics. `contact_peak` (an object with `update()`) is sampled every
    CONTACT_SAMPLE_EVERY steps. Runs under torch.inference_mode(), as rsl_rl's rollout does (on_policy_runner.py:82);
    every buffer it writes was allocated before.

    `cmd_pause` (default True: the run's rule, module docstring): the family twist and head-yaw command are zero
    on rows whose pause flag is set. The flag is updated with camera_pilot.update_cmd_pause right after each step,
    from that step's TRUE projected gravity z and the metrics' raw-up counter (just updated by `metrics.update`),
    so it is exactly the state the NEXT step's command should see (the run's order: the pilot reads the referee's
    count of the step just simulated, pilots.py); after the reset it starts from the spawn pose with no up step
    counted. Each step's flag goes to `metrics.update`, which keeps paused steps out of the walking means. A family
    with `pause=False` (layout.pausable) is never paused (the kickwalk control).
    False: the families' commands are never paused (the first G1 run).
    The trunk's xy over its env origin goes to `metrics.update` each step (off-floor test against
    `floor_half_extent`, the gate scene's: G1_FLOOR_HALF_EXTENT_M)."""
    dt = float(env.step_dt)
    if num_steps is None:
        num_steps = gate_steps(float(env.max_episode_length) * dt, dt)
    robot, opp = env.scene["robot"], env.scene["opponent"]
    head_id = robot.find_joints("head_yaw")[0][0]
    metrics = GateMetrics(layout, dt, floor_half_extent=floor_half_extent)
    kick_ids = layout.kick_ids
    k = int(kick_ids.shape[0])
    phi = (torch.rand(k, device=layout.device) * 2.0 - 1.0) * math.pi
    kick_v = torch.zeros(k, 6, device=layout.device)
    if k:
        kick_v[:, 0] = torch.cos(phi) * layout.kick[kick_ids]
        kick_v[:, 1] = torch.sin(phi) * layout.kick[kick_ids]
    origins_z = env.scene.env_origins[:, 2]
    origins_xy = env.scene.env_origins[:, :2]
    paused = torch.zeros(layout.num_envs, dtype=torch.bool, device=layout.device)   # allocated outside the mode
    with torch.inference_mode():
        obs, _ = env.reset()
        if cmd_pause:   # the spawn state, what the first command sees (no raw-up step counted yet)
            update_cmd_pause(paused, robot.data.projected_gravity_b[:, 2], metrics.up_held)
        for t in range(int(num_steps)):
            twist, head = layout.commands(t)
            ran_paused = paused & layout.pausable   # the flag this step's command ran with (a new tensor)
            if cmd_pause:
                twist = torch.where(ran_paused[:, None], torch.zeros_like(twist), twist)
                head = torch.where(ran_paused, torch.zeros_like(head), head)
            obs61 = apply_family_inputs(obs["actor"], twist, head)
            action = policy(obs61)
            action = action + layout.sigma[:, None] * torch.randn_like(action)
            obs, _, _, _, _ = env.step(action)
            done = t + 1
            if done == KICK_STEP and k:
                # mjlab push_by_setting_velocity (events.py:321-335): read the root velocity, add, write.
                vel = torch.cat((robot.data.root_link_lin_vel_w[kick_ids], robot.data.root_link_ang_vel_w[kick_ids]),
                                dim=-1)
                robot.write_root_link_velocity_to_sim(vel + kick_v, env_ids=kick_ids)
            d = robot.data
            finite = torch.isfinite(obs["actor"]).all(dim=-1) & torch.isfinite(d.root_link_pos_w).all(dim=-1)
            gz = d.projected_gravity_b[:, 2]
            metrics.update(done, gz, d.root_link_pos_w[:, 2] - origins_z,
                           d.root_link_lin_vel_b, d.root_link_ang_vel_b, d.joint_pos[:, head_id], twist, head, finite,
                           opp.data.projected_gravity_b[:, 2], opp.data.root_link_pos_w[:, 2] - origins_z,
                           paused=ran_paused if cmd_pause else None, xy=d.root_link_pos_w[:, :2] - origins_xy)
            if cmd_pause:   # the state the next step's command sees: this step's gravity and up count
                update_cmd_pause(paused, gz, metrics.up_held)
            if contact_peak is not None and done % CONTACT_SAMPLE_EVERY == 0:
                contact_peak.update()
            if log_every and done % log_every == 0:
                print(f"[g1] step {done}/{num_steps}", flush=True)
    return metrics


# >>> mjlab part <<<
# Below needs mjlab, mjlab_microduck, microduck_challenges and the v1 env (Python >= 3.10). tests/v2/test_getup_gate.py
# executes only the part above the marker on the laptop.

from copy import deepcopy  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  load order: mjlab's task registry before mjlab_microduck / challenges
import mujoco  # noqa: E402
from microduck_challenges.tug_of_war.env import TILE_M, tiles  # noqa: E402,F401  TILE_M: tests check the cut
from microduck_challenges.tug_of_war.opponent import OpponentAction, OpponentActionCfg  # noqa: E402
from mjlab.managers import EventTermCfg  # noqa: E402
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # noqa: E402
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG  # noqa: E402
from mjlab_microduck.tasks import mdp as microduck_mdp  # noqa: E402

from duck_sumo.v2.constants import COMMAND_DIM  # noqa: E402
from duck_sumo.v2.velstand import load_velstand  # noqa: E402


@dataclass(kw_only=True)
class VelStandDuckActionCfg(OpponentActionCfg):
    """The opponent duck driven by VelStand (tug OpponentActionCfg, tug opponent.py:95-104), on a command buffer
    the harness writes; zeros by default (it stands)."""

    command: tuple = (0.0,) * COMMAND_DIM

    def build(self, env) -> "VelStandDuckAction":
        return VelStandDuckAction(self, env)


class VelStandDuckAction(OpponentAction):
    """The tug's OpponentAction (its 61-number observe, its joint-position targets) with `policy = load_velstand()`
    and a real (n, 13) command (the parent's is a read-only expand view, tug opponent.py:119)."""

    def __init__(self, cfg: VelStandDuckActionCfg, env):
        super().__init__(cfg, env)   # loads reference.onnx into self.policy: replaced next
        self.policy = load_velstand(self.device)
        if len(cfg.command) != COMMAND_DIM:
            raise ValueError(f"command has {len(cfg.command)} numbers, the observation has {COMMAND_DIM}")
        self._command = torch.tensor(cfg.command, dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)

    def set_command(self, twist: Optional[Tensor] = None, head: Optional[Tensor] = None) -> None:
        """Write the twist (n, 3) and/or the head command (n, 4) in place."""
        if twist is not None:
            self._command[:, 0:3] = twist
        if head is not None:
            self._command[:, 3:7] = head


class GetupProneEvent:
    """Reset event appended LAST (after the joint resets, module docstring): per prone family, the installed
    maybe_set_random_prone_orientation (mdp.py:4578-4655) with prone_prob 1 and 0/1 face-down / side / random-joint
    probabilities (deterministic per family) and prone z 0.05-0.09 (velstand cfg :582-594). It writes the first
    free joint (mdp.py:4309-4310), i.e. the robot. Then the pile-up opponents are dropped across their robot
    (`pileup_pose`, read from the qpos the helper just wrote). params: {"families": names}."""

    def __init__(self, cfg, env):
        self.layout = FamilyLayout([family_spec(n) for n in cfg.params["families"]], env.num_envs, env.device)
        self.opponent = env.scene["opponent"]
        lay = self.layout
        self.groups = []   # ((face_down_prob, side_prob, joint_random_prob), member mask (n,))
        for code in (PRONE_FACE_DOWN, PRONE_FACE_UP, PRONE_SIDE):
            for rj in (False, True):
                mask = (lay.prone == code) & (lay.random_joints == rj)
                if bool(mask.any()):
                    fd, side = PRONE_HELPER_ARGS[code]
                    self.groups.append(((fd, side, 1.0 if rj else 0.0), mask))
        self.pileup = lay.kind == KIND_PILEUP
        self.prone_fn = microduck_mdp.maybe_set_random_prone_orientation   # tests may stub it

    def __call__(self, env, env_ids, families: Sequence[str] = ()) -> None:
        del families
        ids = _as_ids(env_ids, env.num_envs, env.device)
        for (fd, side, jr), mask in self.groups:
            sub = ids[mask[ids]]   # host sync: harness resets only
            if sub.numel():
                self.prone_fn(env, sub, prone_prob=1.0, face_down_prob=fd, side_prob=side, joint_random_prob=jr,
                              prone_z_min=PRONE_Z_RANGE_M[0], prone_z_max=PRONE_Z_RANGE_M[1])
        pile = ids[self.pileup[ids]]
        if pile.numel():
            q = env.sim.data.qpos[pile, 0:7]   # the robot's free joint, as the helper wrote it
            pose = pileup_pose(q[:, 0:3], q[:, 3:7])
            zeros = torch.zeros(pile.shape[0], 6, device=pose.device)
            self.opponent.write_root_state_to_sim(torch.cat((pose, zeros), dim=-1), env_ids=pile)

    def reset(self, env_ids=None) -> None:
        del env_ids


def parse_solver(text: str) -> Tuple[int, int]:
    """"10/20" -> (10, 20): solver iterations / line-search iterations (ENV_SOLVER's format)."""
    it, ls = (int(x) for x in str(text).split("/"))
    return it, ls


def apply_collision_solver(cfg, collision: str, solver: Tuple[int, int]) -> None:
    """Plan 5.15 step 2 on a DEEP-COPIED cfg: "allcollisions" swaps both entities' spec_fn to the all-collisions
    model (`replace`, new objects; the rest of each entity cfg, its actuators included, is kept), and the solver
    iterations / line-search iterations become `solver`. Never touches a module-level singleton."""
    if collision not in COLLISIONS:
        raise ValueError(f"collision {collision!r}, expected one of {COLLISIONS}")
    if collision == "allcollisions":
        for name in ("robot", "opponent"):
            ent = cfg.scene.entities[name]
            cfg.scene.entities[name] = replace(ent, spec_fn=MICRODUCK_ALLCOLLISIONS_ROBOT_CFG.spec_fn)
    it, ls = (int(v) for v in solver)
    cfg.sim.mujoco = replace(cfg.sim.mujoco, iterations=it, ls_iterations=ls)


def getup_gate_scene(spec: mujoco.MjSpec) -> None:
    """The gate's `SceneCfg.spec_fn`: v1's `sumo_scene` (its +-FLOOR_HALF_EXTENT_M floor and the painted ring,
    unchanged), then the floor extended to +-G1_FLOOR_HALF_EXTENT_M by `floor_frame_boxes`, cut by the tug's
    `tiles` into <= TILE_M tiles (D18), added to the same `terrain` body (the foot and body-ground sensors' floor)
    with the same defaults as v1's tiles (name, box, pos, size only)."""
    from duck_sumo.constants import FLOOR_BODY, FLOOR_HALF_EXTENT_M, FLOOR_HALF_THICK_M   # v1, read only
    from duck_sumo.env import sumo_scene   # v1, imported only

    sumo_scene(spec)
    terrain = spec.body(FLOOR_BODY)
    for name, pos, size in tiles(floor_frame_boxes(FLOOR_HALF_EXTENT_M, G1_FLOOR_HALF_EXTENT_M,
                                                   FLOOR_HALF_THICK_M)):
        terrain.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size)


def floor_stats(model) -> Dict[str, float]:
    """The compiled floor (the `terrain` body's geoms): {"tiles", "half_extent" (max over tiles of |centre| + half
    size, x and y), "max_tile_m" (the widest tile side), "top_z"}."""
    from duck_sumo.constants import FLOOR_BODY

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, FLOOR_BODY)
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body]
    if not geoms:
        return {"tiles": 0, "half_extent": 0.0, "max_tile_m": 0.0, "top_z": float("nan")}
    pos, size = model.geom_pos, model.geom_size
    return {"tiles": len(geoms),
            "half_extent": float(max(abs(float(pos[g][k])) + float(size[g][k]) for g in geoms for k in (0, 1))),
            "max_tile_m": float(max(2.0 * float(size[g][k]) for g in geoms for k in (0, 1))),
            "top_z": float(max(float(pos[g][2]) + float(size[g][2]) for g in geoms))}


def make_getup_gate_cfg(variant: str, num_envs: int = GATE_DEFAULT_ENVS,
                        families: Optional[Sequence[FamilySpec]] = None, episode_s: float = GATE_EPISODE_S):
    """The G1 harness env cfg (module docstring) for variant "A" / "B" / "C". `families` (default
    `g1_families()`) are laid out env % F by both reset events. Builds nothing; pass it to ManagerBasedRlEnv."""
    from duck_sumo.env import make_sumo_env_cfg   # v1, imported only (frozen; never mutated: deep copy below)

    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}, expected one of {sorted(VARIANTS)}")
    collision, solver = VARIANTS[variant]
    names = tuple(f.name for f in (families if families is not None else g1_families()))
    for n in names:
        family_spec(n)   # unknown names fail here, not in the env build
    cfg = deepcopy(make_sumo_env_cfg(False))
    apply_collision_solver(cfg, collision, solver)
    cfg.scene.spec_fn = getup_gate_scene   # v1's floor and ring, the floor extended past every family's reach
    cfg.scene.num_envs = int(num_envs)
    cfg.episode_length_s = float(episode_s)

    cfg.actions = {"joint_pos": cfg.actions["joint_pos"], "opponent": VelStandDuckActionCfg()}

    head = cfg.commands["head_pose"]
    r = tuple(tuple(x) for x in head.ranges)
    body = cfg.commands["body_pose"]
    cfg.commands = {
        "twist": UniformVelocityCommandCfg(
            entity_name="robot", resampling_time_range=(1.0e9, 1.0e9), heading_command=False,
            rel_standing_envs=0.0, rel_heading_envs=0.0, rel_world_envs=0.0, rel_forward_envs=0.0,
            init_velocity_prob=0.0, debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0),
                                                    ang_vel_z=(0.0, 0.0))),
        "head_pose": replace(head, ranges=(r[0], r[1], (0.0, 0.0), r[3])),
        "body_pose": replace(body, ranges=tuple((0.0, 0.0) for _ in body.ranges)),
    }
    cfg.observations = {"actor": cfg.observations["actor"]}
    cfg.rewards = {"upright": cfg.rewards["upright"]}
    cfg.terminations = {k: cfg.terminations[k] for k in ("time_out", "nan_state", "opponent_nan_state")}
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.recorders = {}

    events = {}
    for key, term in cfg.events.items():
        if key == "reset_base":
            events[key] = EventTermCfg(func=GetupSpawnEvent, mode="reset", params={"families": names})
        elif key != "reset_opponent_base":
            events[key] = term
    events["getup_prone"] = EventTermCfg(func=GetupProneEvent, mode="reset", params={"families": names})
    cfg.events = events
    return cfg


def make_probe_policy(checkpoint: str, device="cpu") -> Tuple[Callable[[Tensor], Tensor], str]:
    """(policy on the 61-number observation, description). "velstand" -> load_velstand(device). Otherwise a
    model_N.pt: its actor_state_dict through `ActorMean` (the deterministic MLPModel forward), with the camera
    columns 61.. set to NO_TRACK_PERCEPT (plan 9.3 probe)."""
    from duck_sumo.v2.actor import ActorMean

    if checkpoint == "velstand":
        return load_velstand(device), "velstand"
    path = Path(checkpoint).expanduser()
    # weights_only=False as mjlab's own load (rl/runner.py:96): a trusted checkpoint written by our runner.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("actor_state_dict") if isinstance(ckpt, dict) else None
    if not isinstance(state, dict):
        raise ValueError(f"{path} has no actor_state_dict")
    actor = ActorMean(state).to(device)
    extra = actor.width - OBS_DIM
    if not 0 <= extra <= PERCEPT_V2_DIM:
        raise ValueError(f"{path}: a {actor.width}-input actor; the probe feeds {OBS_DIM} + up to {PERCEPT_V2_DIM}")
    pad = torch.tensor(NO_TRACK_PERCEPT[:extra], dtype=torch.float32, device=device)

    def policy(obs61: Tensor) -> Tensor:
        x = torch.cat((obs61, pad.expand(obs61.shape[0], extra)), dim=-1) if extra else obs61
        return actor(x)

    return policy, f"{path} ({actor.width} inputs, it {ckpt.get('iter')})"


def scene_stats(cfg) -> Dict[str, object]:
    """Compile the cfg's scene with MuJoCo (CPU, one world; mjlab Scene.compile, no Warp kernels) and report nq,
    nv, ngeom, the colliding geoms per duck, and the entity order (the prone helper writes qpos 0:7, so the robot
    must come first)."""
    import mujoco
    from mjlab.scene import Scene

    scfg = deepcopy(cfg.scene)
    scfg.num_envs = 1
    model = Scene(scfg, "cpu").compile()
    # Counted by the owning body's entity prefix: most collision geoms are unnamed (A: 11 per duck, of which only
    # the two feet have names; B/C: 70, microduck_constants.py:22-25).
    colliding: Dict[str, int] = {"robot": 0, "opponent": 0}
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        ent = body.split("/", 1)[0]
        if ent in colliding:
            colliding[ent] += 1
    # The body that owns qpos 0:7 (joint 0 must be a free joint at qpos address 0).
    first_body = ""
    if model.njnt and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE) and int(model.jnt_qposadr[0]) == 0:
        first_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[0])) or ""
    return {"nq": int(model.nq), "nv": int(model.nv), "ngeom": int(model.ngeom), "colliding": colliding,
            "first_free_body": first_body, "entities": list(cfg.scene.entities), "floor": floor_stats(model)}
