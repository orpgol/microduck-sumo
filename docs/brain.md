# The sumo brain (way 1 of opponent awareness)

A small learned **brain** reads what the real duck could sense of its opponent and outputs the walk
command (a twist: vx, vy, yaw rate) ten times a second. A **frozen 61-input policy** (the low level)
turns that command into joint targets, exactly as it does on the robot today. The robot's 61-number
policy contract does not change: on the real duck, the brain is just another client sending
`robot.move`, while robotd keeps running the 61-input policy in its walk slot.

Code: `duck_sumo/brain.py` (task, action term, observations, runner, registration). Unit tests:
`tests/test_brain.py`. Smoke tests: `scripts/smoke_brain.py`. Launchers: `scripts/train_sumo_brain.py`,
`scripts/play_sumo_brain.py`. Every number is in the constants block at the top of `brain.py`.

## How it works

Every 50 Hz control step, inside the brain's action term (`BrainTwistAction`):

1. **Decide (10 Hz).** On each env's decision ticks (every `BRAIN_PERIOD_STEPS` = 5 steps, each env on
   its own random phase, like an asynchronous client), the brain's 3 numbers become a twist,
   `TWIST_LIMITS * tanh(action)`, and that twist is **held**. On the other 4 steps the action is ignored.
2. **Smooth (robotd).** `twist += CMD_ALPHA * (held - twist)` with `CMD_ALPHA` = 0.2 every tick and no
   clamp, as robotd does.
3. **Walk (frozen low level).** The smoothed twist goes into the low level's command slots 48:51. The
   head and body slots stay 0, which is the nominal encoding. The low level reads the learner's 61
   numbers (as the sumo opponent term builds them, with encoder bias) and its 14 joint targets drive
   the servos.

Through the settle (the first 0.5 s of a bout) the held twist is zero, as the pilots' is.

**The limits** are the low level's trained command ranges: vx ±0.4 m/s, vy ±0.3 m/s, yaw ±1.0 rad/s
(`mjlab_microduck` velocity task, which are also the pad's ranges).

**The low level** is `walk-4096-v1`, the user's own command-following walker. If that file is refused
it falls back to `walker.onnx`. The current R3/R4 fighters ignore the speed part of their command, so
they cannot be steered yet. In this sim the walker reaches about 45-50 % of its commanded forward
speed. The path is `BrainTwistActionCfg.low_level_onnx`, which defaults to the `SUMO_BRAIN_LOW_LEVEL`
environment variable.

**The opponents** are a static pool of 61-input fighters: the newest `pool_it*.pt` of the run at
`SUMO_BRAIN_POOL`. The default is `~/Developer/microduck_sumo/logs/rsl_rl/sumo/2026-10-31_20-41-38_r4_fixes`.
Each opponent still charges on its pilot, and some bouts it stands. Nothing is pushed into this pool
(the brain is a different network). The runner copies it into the brain run at the run's first save,
so a resume or a viewer reload gets the exact opponents back even if the source run keeps training.

**What the brain sees** is 20 numbers, all of them things the robot has:

| slots | term | what |
|---|---|---|
| 0-7 | `percept` | `perception.opponent_percept("robot")`: track valid, sin/cos bearing, distance, detection age, own r/R, sin/cos bearing to the ring centre (2 Hz duck detector with FOV, lag, noise and dropout, plus dead-reckoned position with drift) |
| 8-10 | `projected_gravity` | the sumo actor's term (IMU misalignment, noise, delay) |
| 11-13 | `base_ang_vel` | gyro, the same |
| 14-16 | `twist` | the smoothed twist robotd is applying |
| 17-19 | `odom_vel` | odometry body vx, vy, yaw rate: a per-bout gain error of ±15 % plus white noise |

**The critic** gets every privileged sumo critic term plus the percept, the odometry reading, the held
twist and the ticks until the next decision. The learner's pilot command `twist` is replaced by a
mirror of the smoothed twist. As a result the critic's `command` term, the viewer's arrow and
`Metrics/twist/*` all show what the brain commands.

**Rewards** are the sumo outcomes and push potential (win +1000, loss -1000, draw -250, push 10, each
× 0.02 per step), plus `twist_change` (-0.5 × Σ(Δheld / limit)² on each decision). The gait terms are
dropped because the low level is frozen.

**PPO** uses a fresh actor of 128-128 and a critic of 256-256, with observation normalisation, an
initial std of 0.5 and an adaptive learning rate starting at 1e-3. Entropy is 0.01, gamma 0.995 (a 4 s
horizon at 50 Hz), saving every 50 iterations, logging to TensorBoard. There is no critic warm-up:
there is no walker to protect. The std is clamped to [0.05, 1.0] after every update, because the squash
sits in the env: a larger std costs nothing but saturation, so the entropy bonus could otherwise inflate
it into bang-bang commands. The env steps at 50 Hz, so 4 of every 5 sampled actions change nothing.
That keeps the gradient unbiased but adds variance. The critic sees the decision phase so its values
stay sharp.

Each checkpoint's `<run>.onnx` is the brain itself: 20 inputs in, 3 pre-squash outputs, normaliser
included. Its metadata (`observation_names`, `twist_limits`, `cmd_alpha`, `action`, `low_level`) is
what a robot-side client needs.

## Commands (server)

Every command assumes this setup:

```bash
cd ~/Developer/microduck_sumo
conda activate duck-sumo
export PYTHONPATH=$PWD
```

### Tests

```bash
python -m pytest -q tests/test_brain.py   # pure torch (runs anywhere): mapping, hold, EMA, settle gate, reset
python scripts/smoke_brain.py s0          # CPU
python scripts/smoke_brain.py s1          # GPU, ~1.5 GB
python scripts/smoke_brain.py s3          # GPU, ~2.5 GB
```

| stage | checks |
|---|---|
| `s0` | <ul><li>both task ids are registered with `BrainRunner`, and registering twice is a no-op</li><li>train and play cfgs: actions `[brain, opponent]`; the period, limits, alpha and squash; the low level's servos equal the learner's `joint_pos`; the opponent is on `BRAIN_POOL_DIR`</li><li>the actor layout (20) and its functions; the critic is the sumo critic plus 4 terms</li><li>`twist` is the mirror; only the 5 rewards remain; no curriculum points at a dropped reward; the terminations equal the sumo's</li><li>the RL cfg</li><li>the low level equals `load_actor` on the same 61 numbers, and a refused file falls back to the walker</li><li>the opponent pool exists and is 61-input</li><li>the command law</li><li>the base sumo task's cfg is unchanged, both fresh and as registered</li></ul> |
| `s1` | <ul><li>live shapes (actor 20, action 3, opponent 0)</li><li>**(a)** zero brain against a standing opponent: the duck stays up (≥ 90 %) and within 10 cm of its spawn (≥ 80 %)</li><li>**(b)** the scripted brain (the pilot law on the *perceived* bearing, compensated with the gyro) against a standing opponent: the gap shrinks by 2 cm within 3 s (≥ 80 %), and contact comes within 5 s (≥ 50 %)</li><li>**(c)** the scripted brain against the pool: outcome counts</li><li>in every phase: no NaN; the held twist changes only on decision ticks; the smoothed twist equals robotd's EMA; the low level's command, the actor's twist slots and the `twist` mirror all equal it</li></ul> |
| `s3` | <ul><li>`train_sumo_brain.py` with 64 envs × 6 iterations, saving every 2, into `sumo_brain_smoke`</li><li>checkpoints exist; exactly one pool file (`pool_it0.pt`), equal to the source pool</li><li>`selfplay_table.json`</li><li>the ONNX is 20 → 3 with brain metadata</li><li>reward, SelfPlay and termination tags; `Policy/mean_std` ≤ 1.0</li><li>no warm-up messages, the std clamp is on, no snapshot pushes</li><li>a 2-iteration resume from `model_5.pt`, which restores the pool</li><li>the viewer's reload path in-process: the play env and `BrainRunner` built as `play.py` builds them, `load(..., load_cfg={"actor": True})` of two checkpoints, and steps under `torch.no_grad()` as the viewer runs them</li></ul> |

### Training

```bash
python scripts/train_sumo_brain.py Mjlab-Sumo-Brain-MicroDuck --env.scene.num-envs 1024 \
    --agent.max-iterations 1000 --agent.logger tensorboard --agent.run-name b1
```

- **Logs:** runs go to `logs/rsl_rl/sumo_brain/<date>_b1/`. Each run holds `model_N.pt` every 50
  iterations, `<run>.onnx` (the brain), `pool/pool_itN.pt` (one file, the static opponents) and
  `selfplay_table.json` (the score history, for picking the best checkpoint).
- **Opponents and low level:** export `SUMO_BRAIN_POOL=<sumo run dir>` and/or
  `SUMO_BRAIN_LOW_LEVEL=<policy.onnx>` *before* launching. Both are read when the task registers.
- **Resume:** add `--agent.resume True --agent.load-run <date>_b1 --agent.load-checkpoint model_N.pt`.
- **GPU:** one GPU only. The VRAM budget is as the sumo's: 1024 envs fit beside production Ollama.

### Viewer (port 8086, beside way 2 on 8085)

```bash
_VISER_PORT_OVERRIDE=8086 PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 python scripts/play_sumo_brain.py Mjlab-Sumo-Brain-MicroDuck-Play --checkpoint-file logs/rsl_rl/sumo_brain/<run>/model_0.pt --viewer viser --num-envs 4
```

- **URL:** http://localhost:8086 (forward the port: `ssh -L 8086:localhost:8086 ...`).
- **Port:** 8086 is also the launcher's default.
- **Reloads:** follow_play reloads the newest checkpoint every `FOLLOW_POLL_S` seconds. Each reload
  goes through `BrainRunner.load` (SumoRunner's), which restores that run's pool copy.
- **What you see:** one line per bout (`[bout 17] env 2 vs snap_it650 ... -> WIN ring-out 8.4 s`). The
  learner's blue arrow is the brain's smoothed twist.

### TensorBoard

Add `brain:~/Developer/microduck_sumo/logs/rsl_rl/sumo_brain` to the `--logdir_spec`. Watch:

- **`SelfPlay/score/all`, `SelfPlay/slot/k`, `SelfPlay/score/anchor_walker`:** the brain's score against
  the blind fighters (0.5 means even). This is the number to pick checkpoints by.
  `SelfPlay/score/snap_newest` / `snap_oldest` name the source run's snapshots.
  `SelfPlay/pool/newest_iter` stays flat, since the pool is static.
- **`SelfPlay/first_contact_s`:** should fall, as the brain finds the opponent faster.
- **`SelfPlay/outcome/draw_stall`:** should fall, as the brain stops wandering.
- **`SelfPlay/score/stander`:** finding and pushing out an opponent that does not come to it.
- **`SelfPlay/outcome/loss_out` vs `win_out`:** being pushed out vs pushing out.
- **`Episode_Reward/win`, `loss`, `push`:** the outcome rewards.
- **`Episode_Reward/twist_change`:** should be small, about a tenth of a win per bout at most. If it
  dominates, the brain is jittering.
- **`Metrics/twist/error_vel_xy`, `error_vel_yaw`:** how well the low level follows the brain. A
  large xy error at full speed is expected, since the walker makes about half of vx.
- **`Policy/mean_std`:** at most 1.0 (logged before the clamp, so it can read slightly over). Pinned at
  1.0 means the entropy bonus is winning.
- **`Loss/learning_rate`:** adaptive from 1e-3.
- **`Episode_Termination/*`:** as in the sumo.

## Stage 2

1. **A fighter that obeys.** Retrain a 61-input fighter that follows its whole command, speed included.
   One option: the sumo task with a randomised twist (stop, back up, strafe, charge) and the tracking
   rewards weighted up in and out of clinches. Another: fine-tune walk-4096-v1 in the sumo ring. Then
   point `SUMO_BRAIN_LOW_LEVEL` (or `BrainTwistActionCfg.low_level_onnx`) at its ONNX and retrain or
   fine-tune the brain on top. The brain's observation and action do not change.
2. **Brain-vs-brain self-play.** Give the opponent the same path: a pool of brain snapshots (20 → 3)
   over the frozen low level, reading `opponent_percept(env, "opponent")`, which perception.py already
   provides, mirrored. Then let `BrainRunner.save` push brain snapshots into that pool, as SumoRunner
   does for fighters. Keep the 61-input fighters in the pool as anchors.

## Deploying (not implemented here; no robot change needed)

The brain runs on the duck as an ordinary client process next to robotd:

- **Read** `media.detections` (the duck detector's bearing and box). Build the 8 percept numbers the way
  `perception.py` models them:
  - bearing in the trunk frame: camera bearing plus head yaw, + = left
  - distance from the box size
  - hold the last detection and count its age in 20 ms steps, dropping the track after 1 s
  - dead-reckon the position from the start mark for r/R and the bearing to the ring centre
- **Read** `robot.state`: projected gravity, gyro and the odometry body velocity (vx, vy, yaw rate).
- **Compute the twist slots** by running robotd's EMA locally on what it sent (α 0.2 per 20 ms), or read
  them back if robotd reports its smoothed command.
- **At 10 Hz,** run `<run>.onnx` on the 20 numbers (layout in its metadata), compute
  `twist = twist_limits * tanh(output)`, and send `robot.move`. 10 Hz is well inside robotd's 500 ms
  deadman, which zeroes the twist if a client goes quiet: if the brain crashes, the duck stops.
- **At the bout start,** send zero for the first 0.5 s, as the settle did in training.
- **Leave robotd alone.** It keeps the 61-input low level the brain was trained over (walk-4096-v1 for
  stage 1) in its walk slot. Its EMA, limits and safety logic are what the sim modelled. Nothing on the
  robot changes.

**Check before trusting it:**

- The camera's FOV, frame rate and latency against `constants.py`'s perception block.
- The sign of the detector's bearing.
- The odometry's real noise and bias against `ODOM_*`.
- That the robot's low level is the same file as `low_level` in the ONNX metadata.
