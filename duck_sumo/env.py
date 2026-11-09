"""Duck Sumo's training environment: the Tug of War's recipe (tug_of_war/env.py), made a sumo bout.

CONTRACT DEVIATION: RL_CFG also sets `logger="tensorboard"` (mjlab's default is wandb, and the tug's
RL_CFG never sets it). The run is watched in TensorBoard over the SSH tunnel (design §12), and
`--agent.logger wandb` still switches it back. It also pins `num_steps_per_env` and the PPO gamma to
constants.NUM_STEPS_PER_ENV / GAMMA, which are the tug's values today.

The tug's `make_env_cfg` is imported and changed, never copied, so its ~700 lines of domain
randomization, observation noise, delays and curricula come along. It carries these decisions, each
commented where it is made:

  S1  no mjlab terrain: `sumo_scene` builds a flat floor in the body named `terrain` (as the foot
      sensor and the body-ground sensors expect) from the tug's 2 m tiles (its D18: a duck lying on
      one big box sent contacts tens of metres away and turned worlds NaN). Every env origin stays
      0, so the ring's centre is (0, 0) in every world
  S2  the ring is paint: visual geoms on the worldbody (contype = conaffinity = 0, group 2). The
      referee alone decides "out" (trunk xy radius > RING_RADIUS_M); nothing physical stops a duck
  S3  no string: no `string_end` sites, no rope, no `reset_string`
  S4  the same two entities as the tug: `robot`, the learner (first entity, action term `joint_pos`,
      both hard-coded by the ONNX exporter), and `opponent` on the Arena's nominal battery with no DR.
      Two standard ducks are nv 40, so the dense Jacobian applies (mjwarp supports it to nv 60);
      the sparse one zeroes the qfrc_constraint BAM reads
  S5  both ducks get the same pilot (pilot.py): `twist` drives the learner toward the opponent, and
      `twist_opp` drives the opponent toward the learner. A snapshot of the learner put in the pool
      then fights on the commands it trained on
  S6  the opponent is the self-play pool (opponent.py): an action term with no agent dimension,
      as the tug's, but its network is drawn per env from 8 slots at each reset
  S7  the referee (referee.py) is the first termination; the thin outcome terms after it read its
      verdict from `env._sumo`. A bout is 0.5 s of settle plus 20 s (training) or 45 s (play), and
      its time limit is terminal (finite horizon): a draw, not a value to bootstrap
  S8  outcome rewards are large (+-1000, draw -250), because winning ends the episode and gives up
      the dense reward a longer one would have collected; `push` is a potential, so it pays the
      ground taken and refunds the ground lost
  S9  heading_hold fights a steering pilot (Sock Heist dropped it for the same reason), and the
      tug's pull, pit and string terms have nothing left to read: all are deleted, with their critic
      terms. push_robot is deleted too: the opponent does the pushing now, and a random shove would
      cost a bout nobody caused
  S10 the starts face each other at the ring's centre, +-25 deg of yaw: the actor reads no position
      or heading, and the critic reads only relative state, so no side swapping is needed
"""

import math
import os
from copy import deepcopy
from dataclasses import replace

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from microduck_challenges.tug_of_war.env import BODY_GROUND, RL_CFG as TUG_RL_CFG, make_env_cfg, tiles
from microduck_challenges.tug_of_war.rewards import FEET, ended_by

from .constants import (
    ENTROPY_COEF,
    EPISODE_S,
    EXPERIMENT_NAME,
    FLOOR_BODY,
    FLOOR_HALF_EXTENT_M,
    FLOOR_HALF_THICK_M,
    GAMMA,
    IS_FINITE_HORIZON,
    JACOBIAN,
    JOINT_PERTURBATION_RAD,
    LEARNING_RATE,
    MAX_ITERATIONS,
    NCONMAX,
    NJMAX,
    NUM_ENVS,
    NUM_STEPS_PER_ENV,
    PILOT_GAIN_RANGE,
    PILOT_RESAMPLE_S,
    PILOT_SPEED_RANGE,
    PLAY_EPISODE_S,
    PLAY_NUM_ENVS,
    PUSH_SCALE_M,
    RING_DISK_HALF_HEIGHT_M,
    RING_GEOM_GROUP,
    RING_INNER_RADIUS_M,
    RING_RADIUS_M,
    RUN_NAME,
    SETTLE_STEPS,
    SNAPSHOT_INTERVAL,
    SPAWN_X_RANGE_M,
    SPAWN_Y_RANGE_M,
    SPAWN_YAW_RAD,
    SPAWN_Z_RANGE_M,
    START_MARK_X_M,
    CONTACT_WINDOW_STEPS,
    DOWN_GRAVITY_Z,
    DOWN_HEIGHT_M,
    DOWN_HOLD_STEPS,
    STALL_STEPS,
    W_AIR_TIME,
    W_DRAW,
    W_HEAD_POSE_TRACKING,
    W_LOSS,
    W_POSE,
    W_PUSH,
    W_TRACK_ANG,
    W_TRACK_LIN,
    W_UPRIGHT,
    W_WIN,
)
from .opponent import SumoOpponentActionCfg
from .pilot import SumoPilotCommandCfg
from .referee import (
    PushPotential,
    SumoReferee,
    draw_reward,
    opp_slot_onehot,
    sumo_loss,
    sumo_obs,
    sumo_stall,
    sumo_void,
    sumo_win,
)

# The sensors this env adds (S4, S7): the referee reads all three by these names.
DUCK_CONTACT = "duck_contact"                  # any learner body against any opponent body
LEARNER_BODY_GROUND = "learner_body_ground"    # any learner body but its feet on the floor
OPP_BODY_GROUND = "opp_body_ground"            # the same for the opponent

# The ring's paint (S2), RGBA: a white edge, a clay disk inside it, dark start lines.
RING_EDGE_RGBA = (0.95, 0.95, 0.92, 1.0)
RING_CLAY_RGBA = (0.78, 0.62, 0.42, 1.0)
START_MARK_RGBA = (0.12, 0.12, 0.12, 1.0)
START_MARK_HALF_SIZE_M = (0.004, 0.05)         # a 1 cm x 10 cm line across the ring, along y

# Where play reads a pool from when no checkpoint (and so no SumoRunner.load) provides one.
POOL_DIR_ENV = "SUMO_POOL_DIR"


def sumo_scene(spec: mujoco.MjSpec) -> None:
    """mjlab's `SceneCfg.spec_fn`: the floor and the painted ring, built once both ducks are in.

    The floor is a static body named `terrain` (S1): FLOOR_HALF_EXTENT_M either way of the centre,
    its top face at z = 0, cut by the tug's `tiles` into boxes at most 2 m wide. The ring is paint
    on the worldbody (S2): an edge disk of RING_RADIUS_M under a clay disk of RING_INNER_RADIUS_M,
    so the edge shows as a 5 cm white band (inside the ring: "out" is past its outer rim), and a
    start line either side of the centre. The paint is stacked a millimetre at a time above the
    floor so it never z-fights, and collides with nothing.
    """
    terrain = spec.worldbody.add_body(name=FLOOR_BODY)
    floor = [("floor", (0.0, 0.0, -FLOOR_HALF_THICK_M),
              (FLOOR_HALF_EXTENT_M, FLOOR_HALF_EXTENT_M, FLOOR_HALF_THICK_M))]
    for name, pos, size in tiles(floor):
        terrain.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size)

    h = RING_DISK_HALF_HEIGHT_M
    paint = {"contype": 0, "conaffinity": 0, "group": RING_GEOM_GROUP}
    world = spec.worldbody
    world.add_geom(name="sumo_ring_edge", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, h],
                   size=[RING_RADIUS_M, h, 0.0], rgba=list(RING_EDGE_RGBA), **paint)
    world.add_geom(name="sumo_ring_clay", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 3 * h],
                   size=[RING_INNER_RADIUS_M, h, 0.0], rgba=list(RING_CLAY_RGBA), **paint)
    for name, x in (("sumo_mark_west", -START_MARK_X_M), ("sumo_mark_east", START_MARK_X_M)):
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, 0.0, 5 * h],
                       size=[*START_MARK_HALF_SIZE_M, h], rgba=list(START_MARK_RGBA), **paint)


def _body_ground(name: str, entity: str) -> ContactSensorCfg:
    """Any body of `entity` but its feet touching the floor: the tug's BODY_GROUND sensor (its D22),
    one per duck (the referee's down rule, S7)."""
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="body", pattern=".*", entity=entity, exclude=FEET),
        secondary=ContactMatch(mode="body", pattern=FLOOR_BODY),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )


def _pilot(base, entity: str, target: str, stand_gated: bool) -> SumoPilotCommandCfg:
    """One pilot (S5) from the tug's twist cfg: the same law for both ducks, one speed and one gain
    drawn per bout. The base draw's sideways and yaw ranges are zero (the law writes the yaw rate),
    and no standing, heading, world-frame, forward, turn-in-place or flying-start envs. The
    resampling time outlasts any bout, so the only draw is the one at reset. `vars` of a deep copy:
    the two pilots must not share their `ranges` or `viz`."""
    fields = {**vars(deepcopy(base))}
    fields.update(
        entity_name=entity,
        heading_command=False,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_world_envs=0.0,
        rel_forward_envs=0.0,
        rel_turn_in_place_envs=0.0,
        init_velocity_prob=0.0,
        resampling_time_range=PILOT_RESAMPLE_S,
    )
    fields["ranges"].lin_vel_x = PILOT_SPEED_RANGE
    fields["ranges"].lin_vel_y = (0.0, 0.0)
    fields["ranges"].ang_vel_z = (0.0, 0.0)
    fields["ranges"].heading = None
    return SumoPilotCommandCfg(
        **fields,
        target_name=target,
        stand_gated=stand_gated,
        speed_range=PILOT_SPEED_RANGE,
        gain_range=PILOT_GAIN_RANGE,
    )


def make_sumo_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Duck Sumo's environment: the tug's `make_env_cfg(play)` with the changes below, in order."""
    cfg = make_env_cfg(play=play)

    # === SCENE AND SIM ===
    # The floor and the ring (S1, S2), no string (S3).
    cfg.scene.spec_fn = sumo_scene
    # The tug's sensors are the learner's feet on `terrain` and its self-collisions; with
    # stay_upright on it also built its own body-ground sensor, which ours replace. Added: the
    # ducks touching each other (subtree against subtree: any body of one against any of the other)
    # and each duck's body on the floor.
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != BODY_GROUND) + (
        ContactSensorCfg(
            name=DUCK_CONTACT,
            primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="opponent"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
        _body_ground(LEARNER_BODY_GROUND, "robot"),
        _body_ground(OPP_BODY_GROUND, "opponent"),
    )
    # The tug's solver, its buffers named here so smoke test S4 can tune them in one place
    # (constants.py); the dense Jacobian for two ducks (S4).
    cfg.sim.nconmax = NCONMAX
    cfg.sim.njmax = NJMAX
    cfg.sim.mujoco.jacobian = JACOBIAN
    # Offscreen video renders the followed world only.
    cfg.viewer.max_extra_envs = 0

    # A bout: the settle plus 20 s (training) or the Arena's 45 s (play), terminal at its end (S7).
    cfg.episode_length_s = PLAY_EPISODE_S if play else EPISODE_S
    cfg.is_finite_horizon = IS_FINITE_HORIZON
    cfg.scene.num_envs = PLAY_NUM_ENVS if play else NUM_ENVS

    # === ACTIONS ===
    # The opponent is the pool (S6), in the tug's slot after joint_pos: its agent dimension is 0,
    # so the learner's 14 numbers are still the whole action. A play run without a checkpoint can
    # point it at a run's pool directory.
    pool_dir = os.environ.get(POOL_DIR_ENV) if play else None
    cfg.actions["opponent"] = SumoOpponentActionCfg(pool_dir=pool_dir)

    # === COMMANDS ===
    # Both pilots (S5) from the tug's twist (a VelocityCommandCommandOnlyCfg): `twist` stays the
    # learner's (it feeds the actor's command slots 48:51 through the base `command` term and every
    # tracking reward), `twist_opp` is the opponent's, zero where the opponent stands this bout.
    # head_pose and body_pose stay the tug's; the opponent reads zeros in those 10 slots.
    base = cfg.commands["twist"]
    cfg.commands["twist"] = _pilot(base, entity="robot", target="opponent", stand_gated=False)
    cfg.commands["twist_opp"] = _pilot(base, entity="opponent", target="robot", stand_gated=True)

    # === TERMINATIONS ===
    # Rebuilt in this order (S7): the referee first, which judges the step and writes env._sumo,
    # then the thin terms that read its verdict, then the tug's time limit and NaN guards. Dropped:
    # the tug's pits and its fall (`fell`, or `down` with stay_upright): the referee's down rule
    # covers both ducks.
    tug = cfg.terminations
    cfg.terminations = {
        "referee": TerminationTermCfg(
            func=SumoReferee,
            time_out=False,
            params={
                "ring_radius": RING_RADIUS_M,
                "settle_steps": SETTLE_STEPS,
                "down_hold_steps": DOWN_HOLD_STEPS,
                "down_gravity_z": DOWN_GRAVITY_Z,
                "down_height_m": DOWN_HEIGHT_M,
                "contact_window_steps": CONTACT_WINDOW_STEPS,
                "stall_steps": STALL_STEPS,
                "contact_sensor": DUCK_CONTACT,
                "ground_sensors": (LEARNER_BODY_GROUND, OPP_BODY_GROUND),
                "log_bouts": play,  # one stdout line a bout in the viewer
            },
        ),
        "sumo_loss": TerminationTermCfg(func=sumo_loss, time_out=False),
        "sumo_win": TerminationTermCfg(func=sumo_win, time_out=False),
        "sumo_void": TerminationTermCfg(func=sumo_void, time_out=False),
        "stall": TerminationTermCfg(func=sumo_stall, time_out=False),
        "time_out": tug["time_out"],
        "nan_state": tug["nan_state"],
        "opponent_nan_state": tug["opponent_nan_state"],
    }

    # === REWARDS ===
    # The tug's pull, pit and heading terms have nothing to read or fight the pilot (S9); its
    # outcomes are replaced by the referee's.
    for name in ("heading_hold", "marker_ground", "pit_margin_reward", "out", "win"):
        del cfg.rewards[name]
    cfg.rewards.pop("down", None)  # only built with stay_upright
    # The outcomes (S8). With scale_by_dt, a win pays W_WIN * 0.02 = +20 on its step and a loss
    # costs as much; a draw (time up or stall, not on an env's truncated first bout) costs 5. A
    # void (the opponent out or down with no recent contact) ends the bout and pays nothing.
    cfg.rewards["win"] = RewardTermCfg(func=ended_by, weight=W_WIN, params={"terms": ("sumo_win",)})
    cfg.rewards["loss"] = RewardTermCfg(func=ended_by, weight=W_LOSS, params={"terms": ("sumo_loss",)})
    cfg.rewards["draw"] = RewardTermCfg(func=draw_reward, weight=W_DRAW)
    # Ground taken from the opponent as a potential, Phi = (r_opp - r_self) / PUSH_SCALE_M: it pays
    # pushing the opponent out from the centre and costs being pushed, and adds nothing over a
    # round trip.
    cfg.rewards["push"] = RewardTermCfg(func=PushPotential, weight=W_PUSH, params={"scale": PUSH_SCALE_M})
    # The walking terms, lighter than the tug's: in a clinch the duck cannot make its commanded
    # speed, and tracking it at 3.0 would pay it to back off.
    cfg.rewards["track_linear_velocity"].weight = W_TRACK_LIN
    cfg.rewards["track_angular_velocity"].weight = W_TRACK_ANG
    cfg.rewards["upright"].weight = W_UPRIGHT
    cfg.rewards["pose"].weight = W_POSE
    cfg.rewards["air_time"].weight = W_AIR_TIME
    cfg.rewards["head_pose_tracking"].weight = W_HEAD_POSE_TRACKING

    # === EVENTS ===
    # Facing starts at the ring's centre (S10), each trunk SPAWN_X_RANGE_M from it, the learner west
    # facing east and the opponent east facing west, each yawed up to SPAWN_YAW_RAD. The joints get
    # the Arena's perturbation on both ducks. The learner keeps all of the tug's DR and curricula;
    # nothing randomises the opponent.
    x_lo, x_hi = SPAWN_X_RANGE_M
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-x_hi, -x_lo),
        "y": SPAWN_Y_RANGE_M,
        "z": SPAWN_Z_RANGE_M,
        "yaw": (-SPAWN_YAW_RAD, SPAWN_YAW_RAD),
    }
    cfg.events["reset_opponent_base"].params["pose_range"] = {
        "x": (x_lo, x_hi),
        "y": SPAWN_Y_RANGE_M,
        "z": SPAWN_Z_RANGE_M,
        "yaw": (math.pi - SPAWN_YAW_RAD, math.pi + SPAWN_YAW_RAD),
    }
    for name in ("reset_robot_joints", "reset_opponent_joints"):
        cfg.events[name].params["position_range"] = (-JOINT_PERTURBATION_RAD, JOINT_PERTURBATION_RAD)
    # No string to lay straight (S3); no random shoves (S9).
    del cfg.events["reset_string"]
    cfg.events.pop("push_robot", None)

    # === OBSERVATIONS ===
    # The actor keeps the Arena's 61 numbers, untouched. The critic loses the tug's heading, pit
    # and string terms (S9), keeps the base terms, base_lin_vel and the opponent's trunk, and
    # gains what the referee and the pool know: the bout's state (radii, gap, bearing, contact,
    # time left, the opponent's down count), the opponent's pilot command and which slot it is.
    critic = cfg.observations["critic"].terms
    for name in ("heading_error", "pit_margin", "string_length", "marker_x"):
        del critic[name]
    critic["sumo_state"] = ObservationTermCfg(func=sumo_obs)
    critic["opp_twist"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "twist_opp"})
    critic["opp_slot"] = ObservationTermCfg(func=opp_slot_onehot)

    return cfg


# The tug's PPO, started from the Arena's walker (WalkerActor: walker.onnx's layers and normalizer,
# action std 0.3; the critic starts fresh). Snapshots go into the pool on every save
# (SumoRunner.save), so the save interval is the snapshot interval.
RL_CFG = replace(
    TUG_RL_CFG,
    actor=replace(TUG_RL_CFG.actor, class_name="microduck_challenges.sock_heist_6m.walker:WalkerActor"),
    algorithm=replace(TUG_RL_CFG.algorithm, gamma=GAMMA, learning_rate=LEARNING_RATE, entropy_coef=ENTROPY_COEF),
    experiment_name=EXPERIMENT_NAME,  # logs/rsl_rl/sumo/ under the launch directory
    run_name=RUN_NAME,
    save_interval=SNAPSHOT_INTERVAL,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=MAX_ITERATIONS,
    logger="tensorboard",
)
