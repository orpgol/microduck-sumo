# The aware fighter ("way 2")

The base sumo learner (`Mjlab-Sumo-MicroDuck`) is blind. Its 61 observations say nothing about where
the opponent is, and the referee pilot's twist in slots 48:51 is its only hint. The aware fighter keeps
those 61 numbers and adds 8 opponent-perception numbers. It starts from an existing 61-input fighter
and, at iteration 0, acts exactly like it.

| | Base task | Aware task |
|---|---|---|
| Task ids | `Mjlab-Sumo-MicroDuck`, `-Play` | `Mjlab-Sumo-Aware-MicroDuck`, `-Play` |
| Actor obs | 61 | 61 + 8 = 69 (`opponent_percept` appended last) |
| Critic obs | sumo critic terms | the same, plus the same 8 percept numbers |
| Actor start | `walker.onnx` (WalkerActor) | a 61-input sumo checkpoint, widened (AwareActor) |
| Opponent pool | 61 wide | 69 wide (perception mode); 61-input slots ignore the percept |
| Pool starts as | walker anchors + walker seed | the init run's pool (anchors + its 61-input snapshots) |
| Runner | SumoRunner | the same SumoRunner, unchanged |
| Logs | `logs/rsl_rl/sumo/` | `logs/rsl_rl/sumo_aware/` |

```
duck_sumo/aware.py             task ids, AwareActor, make_aware_env_cfg, AWARE_RL_CFG, register()
duck_sumo/widen.py             the input-widening arithmetic (pure torch), used by the actor and the pool
duck_sumo/opponent.py          SlotPool(obs_dim), SumoOpponentActionCfg(percept=...)
scripts/train_sumo_aware.py    mjlab train with the aware task registered
scripts/play_sumo_aware.py     follow_play viewer with the aware task registered (port 8085)
scripts/smoke_aware.py         s0 / s1 / s3 smoke tests
tests/test_aware.py            widening tests (pure torch), plus server-only checks of the real classes
```

## What the actor reads

Slots 0-60 are the standard microduck observation: gyro, projected gravity, joint positions relative
to home, joint velocities, previous action, twist, head and body command. Slots 61-68 are
`duck_sumo/perception.py`'s `opponent_percept(env, "robot")`:

| Slot | Value | Source on a real duck |
|---|---|---|
| 61 | `valid`: 1 while an opponent track is held, else 0 (slots 62-65 are then 0) | detector track |
| 62, 63 | sin, cos of the opponent's bearing from the trunk heading (+ = left) | detector box centre + head_yaw joint |
| 64 | trunk-to-trunk distance, m, clipped to 1.5 | detector box size |
| 65 | detection age: control steps since the detection landed / 50 | detector timestamp |
| 66 | own distance from the ring centre / 0.5 m | dead reckoning |
| 67, 68 | sin, cos of the bearing to the ring centre | dead reckoning + heading |

These are what the duck's own sensors could give, never the simulator's ground truth:

- **Camera:** the head camera's duck detector at 2 Hz, 1-3 control steps late, inside a 60° field of
  view (turning with the head) and 1.5 m of range, with 10 % dropout, 2° of bearing noise and 10 % of
  distance noise.
- **Track:** the last detection is held, and dropped after 1 s with no new one.
- **Odometry:** drifts about 2 cm/√s.

The numbers are in the "Opponent perception" block of `constants.py`.

The opponent sees the bout the same way. In perception mode its observation is its own 61 numbers
followed by `opponent_percept(env, "opponent")`.

## How the warm start works

`AwareActor` (`duck_sumo/aware.py`) builds the 69-input MLP and loads the 61-input checkpoint into it
(`duck_sumo/widen.py`):

- **First layer:** the weights are copied, plus 8 zero columns for the new inputs.
- **Normalizer:** mean, var and std are copied for slots 0-60. Slots 61-68 get mean 0, var 1 and std 1.
  The observation count is kept, so the 61 old statistics stay as settled as they were.
- **Action std:** `distribution.std_param` is copied, clamped to `MAX_ACTION_STD` (0.5).

Because the new columns are zero, the action equals the 61-input policy's for any percept values. The
s0 smoke test checks this on the real checkpoint to 1e-5, and `tests/test_aware.py` checks it on
random networks. The columns are ordinary weights, so PPO grows them from their gradients once
SumoRunner's critic warm-up ends at iteration 25. The critic starts fresh, because its inputs grew.

The pool widens 61-input actors the same way: zero first-layer columns, mean 0 and std 1. R4's
snapshots and the anchors therefore keep fighting exactly as they did in R4 and never see the
percept. Each save pushes a 69-input aware snapshot into the ring.

## Before launching

Two environment variables pick the starting point. Both are read when the task registers, so export
them before any command below.

| Variable | Default | What it is |
|---|---|---|
| `SUMO_AWARE_INIT` | `~/Developer/microduck_sumo/logs/rsl_rl/sumo/2026-10-31_20-41-38_r4_fixes/model_2000.pt` | the 61-input checkpoint the actor starts as |
| `SUMO_AWARE_POOL` | the directory of `SUMO_AWARE_INIT` | a run dir, a pool dir or one `pool_itN.pt` file |

- **Pool file:** a run dir loads its newest `pool/pool_it*.pt`. To pair the pool with the checkpoint's
  iteration, point `SUMO_AWARE_POOL` at `<run>/pool/pool_it2000.pt`.
- **Missing checkpoint:** if `SUMO_AWARE_INIT` does not exist, building the actor fails with the path.
  That applies to training, resuming and the viewer: `AwareActor` always loads the init checkpoint
  before the runner loads its own.
- **Missing pool:** if there is no pool file, the env prints `no pool_it*.pt at ...: keeping the seeded
  pool` and trains against walker copies. s0 and s1 fail in that case.

Use the same setup as the README (`cd ~/Developer/microduck_sumo; conda activate duck-sumo; export PYTHONPATH=$PWD`).

## Smoke tests

```bash
python scripts/smoke_aware.py s0
python scripts/smoke_aware.py s1
python scripts/smoke_aware.py s3
python -m pytest -q tests/test_aware.py
```

`scripts/smoke_aware.py` follows `scripts/smoke.py`: one `[PASS]`/`[FAIL]` line per check, the same GPU
budget rule, and `--force-gpu` to override it.

| Stage | Hardware | What it checks |
|---|---|---|
| `s0` | CPU only | <ul><li>the four task ids are registered with SumoRunner, and `register()` is idempotent</li><li>aware train and play cfgs: actor terms = base terms + `opponent_percept` last (viewer `robot`, no noise, delay or history), the critic likewise, opponent `percept=True` with its pool from `SUMO_AWARE_POOL`, everything else the base task's</li><li>the base task still has its 61-input actor terms and `percept=False`</li><li>RL cfg: `AwareActor`, `sumo_aware`, the rest as the base</li><li>on the real init checkpoint: the AwareActor matches the 61-input actor within 1e-5 on random observations and random percepts, with the padding values, count and std as above</li><li>a 61-input pool slot ignores the percept</li><li>the real init pool file widened to 69 acts as the 61-wide pool</li><li>a 69-wide pool file is refused by a 61-wide pool</li></ul> |
| `s1` | GPU, 16 envs × 300 steps, ~1.5 GB | <ul><li>actor obs 69, with the last term `opponent_percept` (8)</li><li>opponent pool and observation 69 wide</li><li>the pool holds the init run's snapshots</li><li>no NaN</li><li>AwareActor matches the 61-input actor on the rollout's own observations (1e-4)</li><li>learner percept valid in more than 50 % of env-steps after the first second</li><li>percept values in range</li></ul>It also prints the opponent's valid fraction, the outcome counts and the CUDA memory. Use `--learner zero` to hold the default pose instead. |
| `s3` | GPU, ~2.5 GB | <ul><li>`train_sumo_aware.py`, 64 envs × 6 iterations, save interval 2, experiment `sumo_aware_smoke`</li><li>the warm-start line and the widened-pool line are printed</li><li>`model_{0,2,4,5}.pt` and `pool_it{0,2,4,5}.pt` exist, and the pool files record 69 inputs</li><li>`selfplay_table.json` exists</li><li>the exported ONNX is `obs[1,69] -> actions[1,14]`</li><li>`SelfPlay/*` and `Episode_Termination/*` tags are in the event file</li><li>a 2-iteration resume restores the pool and keeps the first run's snapshots</li></ul> |

## Training

```bash
python scripts/train_sumo_aware.py Mjlab-Sumo-Aware-MicroDuck --env.scene.num-envs 2048 --agent.max-iterations 1000 --agent.logger tensorboard --agent.run-name a1
```

- **Logs:** `logs/rsl_rl/sumo_aware/<date>_a1/`, laid out as a base run: `model_N.pt` every 50
  iterations, `<run>.onnx`, `pool/pool_itN.pt` and `selfplay_table.json`.
- **VRAM:** the same as the base task, about 9 GB at 2048 envs. 2048 envs break the 23 GB budget once
  Ollama's 15.4 GB reserve is counted. 1024 envs is the size that always fits (README, Training).
- **Resume:** add `--agent.resume True --agent.load-run <date>_a1 --agent.load-checkpoint model_N.pt`.
  SumoRunner restores that run's own pool, which is 69 wide.

What to expect in the console:

- `[sumo_aware] actor <- ...model_2000.pt: 61 inputs widened to 69 (new columns zero), action std max ...`
- `[sumo] opponent pool <- .../pool_itN.pt (61-input file widened to 69): ...`
- `[sumo] actor frozen until iteration 25 (critic warm-up)`, then `critic warmed up` at iteration 25.
  Until then the policy is exactly the init checkpoint.

## Watching it

**TensorBoard:** add `sumo_aware:~/Developer/microduck_sumo/logs/rsl_rl/sumo_aware` to the
`--logdir_spec`. The tags are the base task's:

- `SelfPlay/score/anchor_walker`
- `SelfPlay/score/all`
- `SelfPlay/outcome/*`
- `SelfPlay/engagement`
- `Episode_Termination/*`
- `Policy/mean_std`

At iteration 0 the scores should start near the init checkpoint's own scores in its run, because the
policy and the opponents are the same.

- **`snap_*` labels:** `SelfPlay/score/snap_newest` and `snap_oldest` pick slots by iteration number.
  The init run's snapshots carry higher iterations (up to 2000) than the aware ones (from 0). Until 6
  saves have overwritten them, about iteration 250, these two scores name the init run's snapshots.
- **Clean scores:** `anchor_*`, `all` and `SelfPlay/slot/k` are unaffected.

**Is it using the percept?** The norms of the first layer's 8 new columns start at 0 and grow only if
the gradient finds the percept useful:

```bash
python -c "import torch,sys; w=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['actor_state_dict']['mlp.0.weight']; print('old', w[:, :61].norm(dim=0).mean().item(), 'new', w[:, 61:].norm(dim=0).tolist())" logs/rsl_rl/sumo_aware/<run>/model_N.pt
```

**Viewer:** `scripts/play_sumo_aware.py` registers the aware task and runs follow_play. It serves on
port 8085 (`_VISER_PORT_OVERRIDE` overrides it), at http://localhost:8085 over the existing tunnel. You
can start it as soon as the run has written `model_0.pt`, at the end of its first iteration:

```bash
PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 python scripts/play_sumo_aware.py Mjlab-Sumo-Aware-MicroDuck-Play --checkpoint-file logs/rsl_rl/sumo_aware/<run>/model_0.pt --viewer viser --num-envs 4
```

- **What iteration 0 shows:** `model_0.pt` is the actor before any update (it is frozen until
  iteration 25), so it shows the init checkpoint's behaviour, R4's, against the init run's pool.
- **Reloads:** follow_play loads the newest `model_*.pt` every `FOLLOW_POLL_S` seconds. Each load goes
  through `SumoRunner.load`, which also restores that run's `pool/pool_itM.pt` (M ≤ N). An aware
  run's pool files are 69 wide, like the Play cfg's pool, so they load as they are. The runner writes
  the pool before the checkpoint, so a reload never finds a model without its pool.
- **Bout lines:** one line per bout, as in the base viewer, for example
  `[bout 17] env 2 vs snap_it1950 (v=0.42, k=2.10) -> WIN ring-out 8.4 s`. Opponents named
  `snap_itN` with N above the aware run's iteration are R4's snapshots.
- **Init checkpoint:** `SUMO_AWARE_INIT` must exist here too. `AwareActor` loads it before the
  runner loads the run's checkpoint.
- **Port clash:** the base viewer (`play_sumo.py`) also defaults to 8085. Stop it first, or start one
  of them with another `_VISER_PORT_OVERRIDE`. Way 1's brain viewer uses 8086.
- **No checkpoint yet** (`--agent zero`): the Play cfg loads `SUMO_POOL_DIR` if set, else
  `SUMO_AWARE_POOL`.

## Deploying

The exported `<run>.onnx` has the same Sub, Div, Gemm and Elu graph as every microduck actor. Its
input is **obs[1,69]** and its output **actions[1,14]**.

robotd refuses it today. It accepts only 61 -> 14:

- `duck-control/src/obs.rs` builds exactly `OBS_LEN = 61` floats. That length is compile-time asserted
  against `POLICY_OBS_LEN = 61` / `POLICY_ACTION_LEN = 14` (`lib.rs`).
- The policy loader and the manifest refuse any other input width at load.
- The Arena and the Sandbox gate on `obs_len = 61` too.

Nothing for the robot is implemented here. Running this policy on a duck would need the following:

1. **Accept a 69-input policy.** Let the width come from the model or the manifest (61, or 61 + 8 with
   a declared "sumo percept" layout) instead of the fixed `POLICY_OBS_LEN`, so 61-input policies keep
   working. This is also a manifest change (`obs_len` 69, a new `model_api` or command encoding).
2. **Build the 8 extra floats every 50 Hz control tick**, after the standard 61, with the same order,
   units and conventions as `perception.py`:
   - **Detections:** run the duck detector on the head camera, as the training models it at 2 Hz.
     Each detection gives a bearing in the camera frame, converted to the trunk frame by adding the
     `head_yaw` joint angle at capture time, and a distance estimated from the box size (calibrated in
     metres, clipped to 1.5 m).
   - **Track:** hold the last detection between frames, and do not correct it for the duck's own
     turning, because the training does not. Age it in control steps (slot 65 = age / 50). Drop it
     after 50 steps with no detection: `valid` = 0 and slots 62-65 = 0.
   - **Odometry:** dead reckoning from a known start pose. The sim starts it at the true spawn,
     ±0.15 m from the centre facing it, so the duck must be placed on its start mark. The ring centre
     is the origin and R = 0.5 m. Slot 66 = |p|/R, slots 67-68 = sin and cos of
     `atan2(-p_y, -p_x) - yaw`. The sim uses the true yaw here; a real heading estimate drifts.
3. **Match the sensor model or retrain.**
   - `CAM_HFOV_DEG` (60°) is an assumption: the beta board's GC2093 lens is unknown.
   - The detector's real rate, latency, dropout and distance error should be measured and written
     into the "Opponent perception" constants before the run that is meant for a robot.
4. **The rest is unchanged.** Slots 0-60 keep the standard layout, including the twist in 48:51. As
   for the base fighter, something on the robot must still produce that twist: the operator, or the
   pilot law fed by an overhead camera or by the duck's own detector.
