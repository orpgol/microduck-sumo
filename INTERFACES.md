# duck_sumo interfaces (Phase 1 MVP, 'fast' design)

Contract for the module authors. Numbers live in `duck_sumo/constants.py` (stdlib only); never hard-code them elsewhere.
Every import path below was checked against the installed sources (mjlab 1.3.0, rsl_rl 5.0.1, mjlab_microduck challenge
branch, microduck_challenges 5cee942). Nothing outside `~/Developer/microduck_sumo` is edited or installed.

## 0. Launch, layout, global rules

- Env `duck-sumo` (clone of duck-challenges). Launch from the repo root so logs land in `./logs/rsl_rl/sumo/<date>_<run>/`:
  `cd ~/Developer/microduck_sumo && PYTHONPATH=$PWD python scripts/train_sumo.py Mjlab-Sumo-MicroDuck --env.scene.num-envs 1024 --agent.run-name r1_walker`
- No `pip`/`uv` anywhere. Scripts also prepend the repo root to `sys.path` (belt and braces with PYTHONPATH).
- Tree: `duck_sumo/{__init__.py (empty), constants.py, state.py, pilot.py, opponent.py, referee.py, env.py, tasks.py, runner.py}`,
  `scripts/{train_sumo.py, play_sumo.py, smoke.py}`, `tests/{test_pilot.py, test_pool.py}`.
- Import graph (no cycles): `constants <- state <- {pilot, opponent, referee} <- env <- tasks`; `runner` imports `constants` only
  (it reaches the opponent term through `env.unwrapped.action_manager.get_term("opponent")`); `tasks` imports `runner`.
- Models: standard (non-backlash) ducks only. `robot` = `MICRODUCK_STANDUP_ROBOT_CFG` (learner, first entity, action term
  `joint_pos`, both hard-coded by the ONNX exporter); `opponent` = tug `OPPONENT_CFG` (nominal battery, no DR). Two ducks = nv 40;
  `cfg.sim.mujoco.jacobian = "dense"` (valid to nv 60). smoke S0 asserts `nv <= MAX_DENSE_NV`.
- Shapes: n = num_envs, P = POOL_SIZE = 8, actor obs 61, action 14 (the opponent term has `action_dim = 0`).

### Per-step order in mjlab 1.3.0 (`mjlab/envs/manager_based_rl_env.py`), which fixes where each part lives
1. `action_manager.process_action` (:412): opponent observes the state the learner's last obs saw, runs the pool.
2. 4 physics substeps; `episode_length_buf += 1`; `common_step_counter += 1` (:423-424).
3. `termination_manager.compute` (:429) in dict order: **referee first** (updates `env._sumo`), then the thin terms.
4. `reward_manager.compute` (:433): outcome rewards read the termination flags / `env._sumo`.
5. `_reset_idx(ids)` (:543): curriculum -> sim/scene reset -> reset events -> **`extras["log"] = dict()` (:555)** -> obs reset ->
   **action reset (:560, opponent resamples slot/stand)** -> reward reset -> metrics -> curriculum -> command reset (pilot draws
   v, k) -> event reset -> **termination reset (:578, referee logs SelfPlay/* then clears its per-env state)** -> `episode_length_buf=0`.
6. `sim.forward()` (:447) -> `command_manager.compute` (:449, pilot reads fresh poses) -> obs (:457).

Consequences (binding): (a) count outcomes inside `SumoReferee.__call__`, while each env's old slot is still set;
(b) write SelfPlay logs only from `SumoReferee.reset` (anything written to `extras["log"]` earlier in the step is wiped);
(c) class-term `reset()` return values are discarded by both managers, so write `env.extras["log"][key]` directly;
(d) poses read in a `reset()` or `_resample_command` are stale; read them in `__call__`/`_update_command`;
(e) `train.py` calls `learn(init_at_random_ep_len=True)`: every env's first episode is truncated, so settle gating uses the
referee's own `bout_step`, never `episode_length_buf`, and first bouts are excluded from stats and the draw charge.

## 1. state.py (shared state; written by the referee author)

`@dataclass class SumoState` + `def sumo_state(env) -> SumoState` (creates `env._sumo` on first call from
`env.num_envs`/`env.device`, returns the same object after; any module may call it, at any time incl. manager construction).
Fields are allocated once and only mutated in place (never rebound), so references held by terms stay valid.

| field | dtype, shape | writer | readers |
|---|---|---|---|
| `bout_step` | int32 (n,) | referee: +1 at top of `__call__`, 0 in `reset` | pilot (settle gate), referee |
| `r_self`, `r_opp` | float32 (n,) | referee `__call__`: trunk xy distance to `env.scene.env_origins` | push reward |
| `down_held_self`, `down_held_opp` | int32 (n,) | referee (`ArenaFall._held` pattern: `add_(1).mul_(raw)`) | critic obs |
| `contact_now` | bool (n,) | referee (`duck_contact` found > 0) | critic obs |
| `steps_since_contact` | int32 (n,) | referee (0 at reset and on contact) | critic obs |
| `contact_ever` | bool (n,) | referee | referee |
| `first_contact_step` | int32 (n,) | referee (-1 until first contact) | referee metrics |
| `first_bout` | bool (n,), init True | referee `reset`: `first_bout[ids] &= bout_step[ids] == 0` | referee, draw reward |
| `tainted` | bool (n,) | opponent `push_snapshot` sets; referee `reset` clears | referee |
| `loss`,`win`,`void`,`stall`,`draw` | bool (n,) | referee `__call__`: loss, win, void, stall mutually exclusive (priority loss>win>void>stall); `draw` = (stall \| unresolved time-up) & ~first_bout is the draw-*reward* flag and overlaps `stall` (integrated behaviour, see referee.py header) | thin terminations, draw reward |
| `outcome` | int8 (n,) | referee (`OUT_*` codes in constants) | referee metrics, smoke |
| `slot` | int64 (n,) | opponent `reset` (same tensor as `term.slot`) | referee, critic one-hot |
| `stand` | bool (n,) | opponent `reset` | pilot `twist_opp`, referee |
| `slot_iter` | int64 (P,) | pool (-1 anchor/seed, -2 empty, else learner iteration) | referee (newest/oldest), runner table |
| `slot_filled` | bool (P,) | pool | opponent sampler, referee |

## 2. pilot.py

Imports: `torch`; `from mjlab_microduck.tasks import mdp as microduck_mdp`; `duck_sumo.constants`, `duck_sumo.state.sumo_state`.
(Formula of `yaw_of` = `microduck_challenges.sock_heist_6m.lights.yaw_of`; re-implemented here so pure functions stay light.)

```python
def wrap_to_pi(a: Tensor) -> Tensor
def yaw_of(quat_wxyz: Tensor) -> Tensor                          # (n,4) -> (n,)
def bearing(p_self_xy: Tensor, yaw_self: Tensor, p_target_xy: Tensor) -> Tensor   # wrap(atan2(dy,dx) - yaw), (n,)
def pilot_twist(p_self_xy, yaw_self, p_target_xy, speed: Tensor, gain: Tensor,
                max_yaw_rate: float = PILOT_MAX_YAW_RATE, min_cos: float = PILOT_MIN_COS) -> Tensor  # (n,3)
    # beta = bearing(...); wz = clamp(gain*beta, +-max); vx = speed*clamp(cos beta, min_cos, 1); [vx, 0, wz]

@dataclass(kw_only=True)
class SumoPilotCommandCfg(microduck_mdp.VelocityCommandCommandOnlyCfg):
    target_name: str                       # "opponent" for twist, "robot" for twist_opp
    stand_gated: bool = False              # True only for twist_opp: zero twist where env._sumo.stand
    speed_range: tuple[float, float] = PILOT_SPEED_RANGE
    gain_range: tuple[float, float] = PILOT_GAIN_RANGE
    def build(self, env) -> "SumoPilotCommand"

class SumoPilotCommand(microduck_mdp.VelocityCommandCommandOnly):
    speed: Tensor  # (n,) float32, per bout
    gain: Tensor   # (n,) float32, per bout
    target: Entity # env.scene[cfg.target_name]
    def _resample_command(self, env_ids) -> None   # NO super(): draw speed/gain, vel_command_b[ids]=0, is_standing_env[ids]=False; no pose reads
    def _update_command(self) -> None              # every step after forward: pilot_twist from self.robot / self.target
                                                   # root_link_pos_w[:, :2], root_link_quat_w; zero where bout_step < SETTLE_STEPS
                                                   # or (stand_gated and stand); write self.vel_command_b[:] in place
```
Cfg values for both instances: `ranges = Ranges(lin_vel_x=PILOT_SPEED_RANGE, lin_vel_y=(0,0), ang_vel_z=(0,0))`,
`heading_command=False`, `rel_standing_envs = rel_heading_envs = rel_world_envs = rel_forward_envs = 0`, `init_velocity_prob=0`,
`resampling_time_range=PILOT_RESAMPLE_S`. `_update_metrics` is overridden (same metric names `error_vel_xy`/`error_vel_yaw`) to divide by
`env.max_episode_length` instead of the 60 s resampling period, so the logged errors are per-step means (pilot.py header).
follow_play's `create_gui` skips joystick sliders (y range max < 0.1), so the viewer cannot override the pilot.
Owns cfg keys: `commands["twist"]` (entity `robot`, target `opponent`, feeds actor obs slots 48:51 via the base `command` obs
term) and `commands["twist_opp"]` (entity `opponent`, target `robot`, `stand_gated=True`). `head_pose`/`body_pose` are the tug's.

## 3. opponent.py

Imports: `from microduck_challenges.tug_of_war.opponent import OpponentAction, OpponentActionCfg, load_actor, Normalize`;
`from microduck_challenges.sock_heist_6m.walker import WALKER`; `from mjlab.envs.mdp.actions import JointPositionAction`;
`from rsl_rl.models import MLPModel`; `duck_sumo.constants`, `duck_sumo.state.sumo_state`;
`duck_sumo.perception.opponent_percept` (imports `pilot`; no cycle); `duck_sumo.widen` (pure torch: input widening).

Pool width (added with the aware task, `duck_sumo/aware.py`, `docs/aware.md`): `D = obs_dim` is OBS_DIM = 61 by default
(the base task, unchanged) or OBS_DIM + PERCEPT_DIM = 69 in perception mode. An actor or pool file whose input is
narrower than D (a 61-input one in a 69-wide pool; its inputs are a prefix of the observation) is widened when written:
zero first-layer columns, normalizer mean 0 / std 1 for the extra inputs, so it acts exactly as it does alone and ignores
them. A wider one is refused (ValueError). At D's own width nothing is padded: writes are bit-identical to before.

```python
class SlotPool:                                   # plain object, tensors on env device, never created in inference mode
    W: list[Tensor]   # [P,512,D], [P,256,512], [P,128,256], [P,14,128]
    b: list[Tensor]   # [P,512], [P,256], [P,128], [P,14]
    mean: Tensor; std: Tensor                     # [P,D]; std already includes the normalizer eps (ONNX convention)
    slot_iter: Tensor; slot_filled: Tensor; names: list[str]   # [P] int64, [P] bool (the env._sumo tensors)
    age: list[int]                                # host-side write clock per slot (-1 never written); persisted in pool_it*.pt
    def __init__(self, num_slots: int, device, slot_iter: Tensor, slot_filled: Tensor,
                 obs_dim=OBS_DIM, hidden=HIDDEN_DIMS, act_dim=ACT_DIM)   # slot_iter/slot_filled = env._sumo's tensors, mutated in place
    def load_sequential(self, slot: int, seq: torch.nn.Sequential, it: int, name: str) -> None   # load_actor() output (61 in: widened to D)
    def load_mlp_model(self, slot: int, model: MLPModel, it: int, name: str) -> None
        # copies model.mlp[0,2,4,6] weight/bias and obs_normalizer._mean[0], (_std + eps)[0]; detach().clone(), under no_grad
        # input width <= D (a 69-input aware learner in a 69-wide pool as is; a 61-input actor widened)
    def push(self, model: MLPModel, it: int) -> int   # the newest-written ring slot if it holds `it` (re-save), else first
                                                  # empty ring slot, else the walker seed, else the oldest-written slot
                                                  # (write order, not min slot_iter: MICRODUCK_WARM_START restarts it at 0)
    def sample(self, k: int) -> Tensor            # (k,) int64: SLOT_PROBS over (slot 0, slot 1, uniform over filled ring slots)
    @torch.no_grad()
    def act(self, obs: Tensor, slot: Tensor) -> Tensor  # (n,D),(n,) -> (n,14): all P slots by einsum, gather row slot[e]
    def state_dict(self) -> dict; def load_state_dict(self, d: dict) -> None   # + "age"/"clock"; files without them
                                                  # take slot_iter as the write order. "dims" records the layer sizes,
                                                  # dims[0] = the file's input width (61 or 69); a narrower file is
                                                  # widened on load (widen.widen_pool_state), a wider one refused
    def table(self) -> list[dict]                  # [{"slot", "name", "iter", "filled"}] for selfplay_table.json

@dataclass(kw_only=True)
class SumoOpponentActionCfg(OpponentActionCfg):
    command: tuple[float, ...] = (0.0,) * COMMAND_DIM   # parent field is required; buffer replaces it
    twist_command_name: str = "twist_opp"
    anchor_mine_onnx: str = str(WALK_4096_ONNX)        # falls back to WALKER on any load/shape error (logged; slot named anchor_mine=walker)
    pool_dir: str | None = None                         # play without a runner: load newest pool_it*.pt at build time (env.py maps SUMO_POOL_DIR here, play cfg only;
                                                        # aware.py: the init run's pool, train and play)
    percept: bool = False                               # perception mode (aware task only): pool D = 69, observe() += opponent_percept(env, "opponent")
    def build(self, env) -> "SumoOpponentAction"

class SumoOpponentAction(OpponentAction):
    pool: SlotPool; slot: Tensor (n,) int64; stand: Tensor (n,) bool; _command: Tensor (n,13) float32 (writable buffer)
    def __init__(self, cfg, env)       # super().__init__ (loads reference.onnx, unused); st = sumo_state(env);
                                       # self.slot, self.stand = st.slot, st.stand (same tensors); pool on st.slot_iter/st.slot_filled;
                                       # seed slot 0=walker, 1=anchor_mine, 2=walker copy (iter -1); then cfg.pool_dir if set
                                       # pool obs_dim = OBS_DIM + PERCEPT_DIM if cfg.percept else OBS_DIM
    def observe(self) -> Tensor        # the parent's (n,61); with cfg.percept: cat(parent, opponent_percept(env, "opponent")) -> (n,69)
    def process_actions(self, actions) -> None
        # _command[:, :3] = env.command_manager.get_command(cfg.twist_command_name); _command[:, 3:] stays 0
        # obs = self.observe(); a = self.pool.act(obs, self.slot); prev_joint_vel[:] = joint_vel[:, target_ids]
        # JointPositionAction.process_actions(self, a)    # NOT super(): OpponentAction's would run self.policy
    def reset(self, env_ids=None) -> None   # super().reset(env_ids); slot[ids] = pool.sample(k);
                                            # stand[ids] = rand < (STAND_PROB_EARLY if iter < STAND_SWITCH_ITER else STAND_PROB_LATE),
                                            # iter = env.common_step_counter // NUM_STEPS_PER_ENV
    def push_snapshot(self, model: MLPModel, it: int) -> int   # pool.push; env._sumo.tainted |= (slot == pushed)
    def save_pool(self, path: Path) -> None; def load_pool(self, path: Path) -> None
```
Owns cfg key: `actions["opponent"]` (after `joint_pos`; replaces the tug's `OpponentActionCfg(command=COMMAND)`).
Opponent observation stays clean (no noise/delay/bias), deterministic mean action, as the tug and the Arena; in
perception mode only the appended percept carries perception.py's sensor model (camera FOV, lag, dropout, noise, drift). A `stand`
opponent still runs its slot's network, on a zero twist. `act` runs inside rsl_rl's `torch.inference_mode()` rollout; pool
writes (`push`, `load_*`) happen only outside it (build time, `SumoRunner.save/load`). Normalizer convention verified:
rsl_rl `EmpiricalNormalization.forward = (x - _mean) / (_std + eps)`, `MLP(nn.Sequential)` with Linear at indices 0/2/4/6.

## 4. referee.py

Imports: `from mjlab.managers import ManagerTermBase`; `duck_sumo.constants`, `duck_sumo.state.sumo_state`,
`duck_sumo.pilot.bearing, yaw_of` (win/loss rewards use the tug's `ended_by`, wired in env.py).

```python
class SumoReferee(ManagerTermBase):
    def __init__(self, cfg, env)
    def __call__(self, env, ring_radius: float, settle_steps: int, down_hold_steps: int, down_gravity_z: float,
                 down_height_m: float, contact_window_steps: int, stall_steps: int, contact_sensor: str,
                 ground_sensors: tuple[str, str], log_bouts: bool = False) -> Tensor   # always all-False (n,) bool
        # raw_down = ground_sensor.data.found.any(-1) | (projected_gravity_b[:,2] > down_gravity_z) | (root z < down_height_m)
        # live = bout_step > settle_steps; out = r > ring_radius
        # lose = live & (out_self | down_self); opp_bad = live & (out_opp | down_opp)
        # dive = opp_bad & ~lose & (down_held_self > 0) & (down_held_self >= down_held_opp); lose |= dive (OUT_LOSS_DOWN)
        #   whoever went down first loses; a ring-out counts as going down on its step (no win by throwing oneself down)
        # recent = contact_ever & (steps_since_contact < contact_window_steps)
        # win = opp_bad & recent & ~lose; void = opp_bad & ~recent & ~lose; stall = live & (steps_since_contact >= stall_steps) & ~(lose|win|void)
        # time_up = episode_length_buf >= max_episode_length; draw = (stall | (time_up & ~(lose|win|void))) & ~first_bout
        # decay EMAs by SELFPLAY_DECAY_PER_STEP; add this step's outcomes per category (old slot); log_bouts prints one line per bout end (play only)
    def reset(self, env_ids=None) -> None
        # 1) env.extras["log"].update({...SelfPlay/* fresh 0-dim tensors, never views of live EMA buffers: the dict persists
        #    across steps until the next reset and the logger re-reads it}) 2) first_bout/bout_step/counters/flags/tainted cleared for ids

def sumo_loss(env) -> Tensor; def sumo_win(env) -> Tensor; def sumo_void(env) -> Tensor; def sumo_stall(env) -> Tensor  # (n,) bool from env._sumo
def draw_reward(env) -> Tensor                      # (n,) float = env._sumo.draw
class PushPotential(ManagerTermBase):               # (n,) float: (Phi - Phi_prev)/env.step_dt, Phi=(r_opp-r_self)/scale; NaN sentinel
    def __call__(self, env, scale: float) -> Tensor # prev reset to NaN in reset(); first step after reset pays 0 (MarkerGround pattern)
    def reset(self, env_ids=None) -> None
def sumo_obs(env) -> Tensor                         # (n,10) critic: r_self/R, r_opp/R, gap, sin b, cos b, contact_now,
                                                    # steps_since_contact/CONTACT_STEPS_NORM, 1-episode_length_buf/max,
                                                    # down_held_opp/DOWN_HOLD_STEPS, down_held_self/DOWN_HOLD_STEPS (both clamped to 1)
                                                    # radii, gap, bearing recomputed from fresh entity data (obs run after resets)
def opp_slot_onehot(env) -> Tensor                  # (n,P) float
```
SelfPlay keys (all present on every write; score = (W + 0.5 D)/(W + D + L), void/tainted/first bouts excluded):
`SelfPlay/score/{all,anchor_walker,anchor_mine,snap_newest,snap_oldest,stander}`,
`SelfPlay/outcome/{win_out,win_down,loss_out,loss_down,draw_time,draw_stall,void}`, `SelfPlay/{engagement,first_contact_s,bout_s}`,
`SelfPlay/pool/{size,newest_iter}`. Categories other than `stander`/`all` require `~stand`.
Owns cfg keys: terminations `referee, sumo_loss, sumo_win, sumo_void, stall`; rewards `win, loss, draw, push`; critic obs
`sumo_state, opp_slot`.

## 5. env.py

Imports: `from microduck_challenges.tug_of_war.env import make_env_cfg, RL_CFG as TUG_RL_CFG, tiles`;
`from microduck_challenges.tug_of_war.rewards import ended_by, FEET`; `from mjlab.envs import ManagerBasedRlEnvCfg`;
`from mjlab.managers import RewardTermCfg, TerminationTermCfg, ObservationTermCfg`; `from mjlab.sensor import ContactMatch,
ContactSensorCfg`; `from mjlab.tasks.velocity import mdp`; `import mujoco`; `from dataclasses import replace`; duck_sumo modules.

```python
def sumo_scene(spec: mujoco.MjSpec) -> None   # body "terrain": tiles([("floor", (0,0,-FLOOR_HALF_THICK_M), (1.5,1.5,FLOOR_HALF_THICK_M))])
                                              # boxes; worldbody visual ring (outer r .50, inner r .45, marks x=+-.15), contype=conaffinity=0, group 2
def make_sumo_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg   # tug make_env_cfg(play) + the edits below
RL_CFG: RslRlOnPolicyRunnerCfg   # replace(TUG_RL_CFG, actor=replace(TUG_RL_CFG.actor,
                                 #   class_name="microduck_challenges.sock_heist_6m.walker:WalkerActor"),
                                 #   algorithm=replace(..., gamma=GAMMA), num_steps_per_env=NUM_STEPS_PER_ENV,
                                 #   experiment_name="sumo", run_name="sumo", save_interval=SNAPSHOT_INTERVAL, max_iterations=MAX_ITERATIONS,
                                 #   logger="tensorboard")   # integrated: tensorboard default (--agent.logger wandb switches back)
```
Edits, in this order (tug defaults: `stay_upright = 0`, so the tug built `fell`, not `down`, and no body-ground sensor):
- scene/sim: `spec_fn = sumo_scene`; sensors `+= (duck_contact, learner_body_ground, opp_body_ground)`:
  `duck_contact` = subtree `trunk_base`@robot vs subtree `trunk_base`@opponent, `fields=("found",)`, `reduce="none"`, 1 slot;
  `*_body_ground` = `ContactMatch("body", ".*", entity=<duck>, exclude=FEET)` vs `ContactMatch("body", "terrain")`, found, none, 1 slot.
  `sim.mujoco.jacobian = "dense"`; nconmax/njmax/solver inherited (200/1500, implicitfast 10/20); `viewer.max_extra_envs = 0`.
- `episode_length_s = EPISODE_S` (play: `PLAY_EPISODE_S`); `scene.num_envs = NUM_ENVS` (play: `PLAY_NUM_ENVS`);
  `is_finite_horizon = True`; `sim.nconmax/njmax = NCONMAX/NJMAX` (= the tug's 200/1500, named so S4 tunes them in one place).
- actions: `actions["opponent"] = SumoOpponentActionCfg(pool_dir=os.environ.get("SUMO_POOL_DIR") if play else None)`.
- commands: `twist` <- `SumoPilotCommandCfg(entity_name="robot", target_name="opponent", ...)`; add `twist_opp`.
- terminations: rebuild the dict exactly as `referee` (SumoReferee, params from constants, `log_bouts=play`), `sumo_loss`,
  `sumo_win`, `sumo_void`, `stall`, then the tug's `time_out`, `nan_state`, `opponent_nan_state`. Dropped: `in_pit`,
  `opponent_in_pit`, `fell`, `down`. All new terms `time_out=False`.
- rewards: delete `heading_hold, marker_ground, pit_margin_reward, out, win, down`(if present); add `win` = ended_by(("sumo_win",))
  W_WIN, `loss` = ended_by(("sumo_loss",)) W_LOSS, `draw` W_DRAW, `push` PushPotential(scale=PUSH_SCALE_M) W_PUSH; set weights
  track_linear_velocity/track_angular_velocity/upright/pose/air_time/head_pose_tracking from constants. Others unchanged.
- events: `reset_base` pose_range x=(-0.17,-0.13), y, z, yaw=+-SPAWN_YAW_RAD; `reset_opponent_base` x=(0.13,0.17), yaw=pi+-; delete
  `reset_string`, `push_robot` (pop, may be absent). Learner DR/curricula unchanged; nothing randomises the opponent.
- critic obs: delete `heading_error, pit_margin, string_length, marker_x`; keep `base_lin_vel, opponent`; add `sumo_state` (10),
  `opp_twist` = `mdp.generated_commands(command_name="twist_opp")` (3), `opp_slot` (8). Actor stays 61-D, unchanged.

## 6. tasks.py
```python
from mjlab.tasks.registry import register_mjlab_task
register_mjlab_task(task_id=TASK_ID, env_cfg=make_sumo_env_cfg(), play_env_cfg=make_sumo_env_cfg(play=True),
                    rl_cfg=RL_CFG, runner_cls=SumoRunner)   # module side effect only; no challenge.register (no Arena event)
register_mjlab_task(task_id=PLAY_TASK_ID, env_cfg=<play cfg>, play_env_cfg=<play cfg>, rl_cfg=RL_CFG, runner_cls=SumoRunner)
# PLAY_TASK_ID = "Mjlab-Sumo-MicroDuck-Play" (integration): the viewer command names it; both ids skip if already registered.
```
mjlab picks the runner from the registry (`train.py:151`, `play.py:201`), never from `RL_CFG.class_name`.

## 7. runner.py
Imports: `from mjlab_microduck.tasks import MicroduckOnPolicyRunner` (-> `VelocityOnPolicyRunner` -> `MjlabOnPolicyRunner` ->
`rsl_rl.runners.OnPolicyRunner`); `duck_sumo.constants`.
```python
class SumoRunner(MicroduckOnPolicyRunner):
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None
        # wraps alg.update: while iteration < ACTOR_FREEZE_ITERS the actor's params get requires_grad False, the lr is held
        # at CRITIC_WARMUP_LR with schedule "fixed" (a frozen actor's KL is ~0+: "adaptive" would climb to 1e-2); at the
        # unfreeze lr = LEARNING_RATE and the configured schedule takes over. A resume past the freeze trains both at once.
    def save(self, path: str, infos=None) -> None
        # outside inference mode, FIRST: term = self.env.unwrapped.action_manager.get_term("opponent");
        # term.push_snapshot(self.alg.get_policy(), it); term.save_pool(<run>/pool/pool_it{it}.pt);
        # write <run>/selfplay_table.json (pool table + last SelfPlay scores); THEN super().save (checkpoint + <run>.onnx,
        # overwritten each save), so a viewer never finds model_N.pt before pool_it{N}.pt
        # it = self.current_learning_iteration. rsl_rl calls save at it % save_interval == 0 incl. it 0 and the final iteration.
    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None) -> dict
        # infos = super().load(...); N from r"model_(\d+)\.pt"; restore newest <dirname(path)>/pool/pool_it{M}.pt with M <= N
        # (none found: keep the build-time pool, print a warning); return infos. Same signature as play.py/follow_play reload.
```

## 8. scripts
- `train_sumo.py`: `sys.path.insert(0, <repo root>)`; `import duck_sumo.tasks`; `from mjlab.scripts.train import main`; `main()`.
  Single GPU runs `run_train` in-process (no torchrunx), so the registration is visible.
- `play_sumo.py`: same path setup; `import duck_sumo.tasks`; `os.environ.setdefault("_VISER_PORT_OVERRIDE", "8085")`;
  `runpy.run_path(os.path.expanduser(os.environ.get("SUMO_FOLLOW_PLAY", "~/Developer/microduck_tools/follow_play.py")),
  run_name="__main__")`. Pool comes from `SumoRunner.load` on the checkpoint's run dir (and on every follow_play reload);
  `SUMO_POOL_DIR` env -> `SumoOpponentActionCfg.pool_dir` for runs without a checkpoint.
- `smoke.py` (integrated; README.md has the commands): `def main(argv=None) -> int`, every check one `[PASS]`/`[FAIL]` line,
  exit 1 on any FAIL.
  `s0` (forces `CUDA_VISIBLE_DEVICES=""`): module imports, both task ids registered with SumoRunner, train and play cfg
  (actions `[joint_pos, opponent]`, termination order with referee first, dense jacobian, finite horizon, 20.5/45.5 s, no
  tug-only terms, sumo sensors/critic/reward weights, actor terms == the tug's), `Scene(...).compile()` nv <= 60 and ring
  geoms contype 0, pilot law cases, `load_actor` walker + walk-4096-v1 (fallback reported, not failed), pool parity <= 1e-5
  vs `load_actor(WALKER)` and vs a fresh `WalkerActor` snapshot, per-env slot selection, state_dict round trip, sampling.
  `s1` (`--num-envs 16 --steps 300 --device cuda:0 --learner walker|zero`, no PPO; a probe termination appended after the
  referee records contact/outcomes before resets): shapes 61/14/0, no NaN, S2 opponent command/obs[48:51] parity, learner
  obs[48:51] == twist, pilots zero in the settle, gap shrinks >= 2 cm in >= 80% of envs within 2 s, `duck_contact` in
  >= 50% within 5 s, outcome counts, peak `nacon`/`contact.worldid` per world and `nefc`, `max_memory_reserved`.
  `s3`: `train_sumo.py` 64 envs x 6 it, `--agent.save-interval 2 --agent.logger tensorboard --agent.experiment-name
  sumo_smoke`; model_{0,2,4,5}.pt, pool_it{0,2,4,5}.pt, selfplay_table.json, SelfPlay/* + Episode_Termination/* tags; then a
  2-iteration resume from model_5.pt (pool restored, model_6.pt / pool_it6.pt keep the first run's snapshots).
  s1/s3 refuse unless (GPU use without Ollama) + 15.4 GB + need <= 23 GB (`--force-gpu` overrides).
