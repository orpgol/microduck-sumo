# Duck Sumo

Two standard Microducks in a 0.5 m ring. The learner duck is trained against an opponent that reacts
and improves over time (self-play). This replaces the stopped tug of war.

- **Starting point:** Pollen's tug-of-war env config (`microduck_challenges.tug_of_war.env.make_env_cfg`),
  imported and modified. The ring is a flat floor with a ring painted on it, and there is no rope.
- **Pilots:** both ducks get the same steering law toward the other duck's trunk. The learner's is
  `twist`, the opponent's is `twist_opp`.
- **Opponent:** an 8-slot pool of frozen actors, with one slot drawn per env per bout:
  - slot 0: `walker.onnx`
  - slot 1: `walk-4096-v1`, or the walker if that file is not usable
  - slots 2-7: a ring of learner snapshots. `SumoRunner.save()` pushes a new one every 50 iterations
    (every `save_interval`).
- **Referee:** decides win, loss, void and draw (stall or time-up). It also logs `SelfPlay/*` to TensorBoard.

Design: `plans/sumo_designs.md` ("fast"). Contract: `INTERFACES.md`. All numbers are in
`duck_sumo/constants.py`.

## Layout

```
duck_sumo/constants.py   every number (stdlib only)
duck_sumo/state.py       env._sumo, the shared per-env / per-slot tensors
duck_sumo/pilot.py       pilot law + SumoPilotCommand(Cfg)        -> commands twist, twist_opp
duck_sumo/opponent.py    SlotPool + SumoOpponentAction(Cfg)       -> actions opponent
duck_sumo/referee.py     SumoReferee, thin terminations, draw/push rewards, critic obs, SelfPlay/*
duck_sumo/env.py         make_sumo_env_cfg(play), RL_CFG (WalkerActor warm start, tensorboard)
duck_sumo/runner.py      SumoRunner: pool snapshot on save(), pool restore on load()
duck_sumo/tasks.py       registers Mjlab-Sumo-MicroDuck and Mjlab-Sumo-MicroDuck-Play
scripts/train_sumo.py    mjlab train with the task registered
scripts/play_sumo.py     follow_play.py viewer with the task registered (port 8085 by default)
scripts/smoke.py         s0 / s1 / s3 smoke tests
tests/                   pytest unit tests (pilot, pool)
```

Nothing is installed. Run everything from the repo root with `PYTHONPATH=$PWD` in the `duck-sumo`
conda env, which is a clone of `duck-challenges` with the same packages. Never run `pip` or `uv` here.

## Server commands

Every command assumes this setup in the same shell:

```bash
cd ~/Developer/microduck_sumo
conda activate duck-sumo
export PYTHONPATH=$PWD
```

### Smoke tests (in order)

```bash
python scripts/smoke.py s0
python scripts/smoke.py s1
python scripts/smoke.py s3
```

Each check prints `[PASS]` or `[FAIL]` with details. `[INFO]` lines are measurements only and never
count as failures. The exit code is non-zero if any check fails.

| Stage | Hardware | What it checks |
|---|---|---|
| `s0` | CPU only (forces `CUDA_VISIBLE_DEVICES=""`), ~1-5 min | <ul><li>every module imports</li><li>both task ids are registered with `SumoRunner`</li><li>train and play env cfgs: actions `[joint_pos, opponent]`, referee as the first termination with the exact termination order, dense jacobian, finite horizon, 20.5 s / 45.5 s bouts, no tug-only terms, the sumo sensors, critic terms and reward weights, actor obs unchanged from the tug</li><li>the scene compiles with nv <= 60</li><li>the pilot law cases</li><li>`load_actor` on the walker and on walk-4096-v1</li><li>pool parity within 1e-5 against `load_actor(walker)` and against a fresh `WalkerActor` snapshot</li><li>per-env slot selection, pool save/load and sampling rates</li></ul> |
| `s1` | GPU, 16 envs × 300 steps, no PPO, ~1.5 GB | <ul><li>actor obs 61, action 14 (opponent 0)</li><li>no NaN</li><li>the opponent observes `twist_opp`</li><li>the pilots are zero through the settle</li><li>the gap between the ducks shrinks in ≥ 80 % of envs within 2 s</li><li>`duck_contact` fires in ≥ 50 % of envs within 5 s</li></ul>It also prints outcome counts, peak contacts / constraint rows per world, and CUDA memory. Options: `--learner zero` (the learner holds its default pose), `--num-envs`, `--steps`. |
| `s3` | GPU, ~2.5 GB | <ul><li>runs `scripts/train_sumo.py` with 64 envs, 6 iterations, `save_interval` 2, `logger` tensorboard, experiment `sumo_smoke`</li><li>`model_{0,2,4,5}.pt` exist</li><li>`pool/pool_it{0,2,4,5}.pt` exist</li><li>`selfplay_table.json` exists</li><li>`SelfPlay/*` and `Episode_Termination/*` tags are in the event file</li><li>then a 2-iteration resume from `model_5.pt` must restore the pool and save `model_6.pt` / `pool_it6.pt` with the first run's snapshots still in it (rsl_rl re-runs the loaded iteration index, so the resume covers iterations 5-6)</li></ul> |

`s1` and `s3` first check the GPU budget against the production rule: memory in use (not counting
Ollama) + 15.4 GB Ollama reserve + the test's own need must be ≤ 23 GB. `--force-gpu` overrides
this check. Logs from `s3` go to `logs/rsl_rl/sumo_smoke/`, with console copies in `logs/smoke_s3_*.log`.

Unit tests, which need pytest:

```bash
python -m pytest -q tests/test_pilot.py tests/test_pool.py
```

### Training

```bash
python scripts/train_sumo.py Mjlab-Sumo-MicroDuck --env.scene.num-envs 1024 --agent.max-iterations 1000 --agent.logger tensorboard --agent.run-name r1
```

- **Logs:** `~/Developer/microduck_sumo/logs/rsl_rl/sumo/<date>_r1/`. Each run directory holds:
  - `model_N.pt` every 50 iterations
  - `<run>.onnx`, the learner, overwritten on each save
  - `pool/pool_itN.pt`, the whole opponent pool at each save
  - `selfplay_table.json`, the pool slots plus the history of SelfPlay scores
- **VRAM:**
  - Sumo measured about 9 GB at 2048 envs (2.2 s/it) and 17.5 GB at 4096 envs (3-5.7 s/it), close to
    the two-duck tug's 4.8 / 9.2 / 17.7 GB at 1024 / 2048 / 4096.
  - Seen on 2026-10-31: with a 4096-env run holding 17 GB, Ollama loaded mistral-small3.2 with only
    5.2 of its 16.2 GB on the GPU (the rest on the CPU, so slower), and a new 4096-env run would not
    fit while Ollama stays resident. 2048 leaves Ollama about 14 GB.
  - The command above uses 1024 envs (also the env's default), the only size that always fits beside
    production Ollama's on-demand 15.4 GB.
  - 2048 (about 9.2 GB) and 4096 (about 17.7 GB) both break the 23 GB budget once Ollama's 15.4 GB
    reserve is added (4096 exceeds the 24 GB card outright). Raise `--env.scene.num-envs` only when
    it is acceptable to risk the production Ollama.
- **Warm-up:** for the first 25 iterations PPO trains only the critic (actor frozen, learning rate held
  at 1e-3). At iteration 25 the console prints `critic warmed up`, and the learning rate drops to 1e-4
  under the adaptive schedule. Expect `Loss/learning_rate` to read 0.001 flat until then. Without
  the warm-up (R1) or with the adaptive schedule left on through it (R2), the first actor updates
  tipped the walker over in every bout.
- **Action noise:** the std is clamped to 0.5 after every update and the entropy coefficient is 0.005
  (the tug's 0.01). R3 ran without the cap: its std drifted from 0.3 to 1.57, training flailed, and
  bouts turned into 1-3 s knockdowns. `Policy/mean_std` should stay at or below 0.5.
- **Resume:** add `--agent.resume True --agent.load-run <date>_r1 --agent.load-checkpoint model_N.pt`.
  `SumoRunner.load` restores the newest `pool_it*.pt` at or below N.
- **Single GPU only:** a multi-GPU launch starts workers that never registered the task.
- **TensorBoard:** add `sumo:~/Developer/microduck_sumo/logs/rsl_rl/sumo` to the `--logdir_spec`.
  The tags to watch:
  - `SelfPlay/score/anchor_walker`: should climb toward ≥ 0.65
  - `SelfPlay/score/snap_newest`: should stay within 0.45-0.65
  - `SelfPlay/outcome/*`
  - `SelfPlay/engagement`
  - `Episode_Termination/*`

  Keep the best checkpoint by its anchor score, not the last one: the tug peaked and then decayed.

### Viewer

```bash
_VISER_PORT_OVERRIDE=8085 PYTHONUNBUFFERED=1 FOLLOW_POLL_S=30 python scripts/play_sumo.py Mjlab-Sumo-MicroDuck-Play --checkpoint-file <run>/model_0.pt --viewer viser --num-envs 4
```

- **`<run>`:** a run directory such as `logs/rsl_rl/sumo/2026-10-31_..._r1`.
- **Reloads:** follow_play (`~/Developer/microduck_tools/follow_play.py`, or `$SUMO_FOLLOW_PLAY`)
  reloads the newest checkpoint of that run every `FOLLOW_POLL_S` seconds. Each reload also restores
  that run's opponent pool.
- **Bout lines:** the play cfg runs 45.5 s bouts and prints one line per bout, for example
  `[bout 17] env 2 vs snap_it650 (v=0.42, k=2.10) -> WIN ring-out 8.4 s`.
- **Task ids:** `Mjlab-Sumo-MicroDuck-Play` is an alias registered with the play cfg. The plain
  `Mjlab-Sumo-MicroDuck` also works, because mjlab's play always uses the play cfg.
- **Without a checkpoint:** to watch the pool on the zero/random learner (`--agent zero`), set
  `SUMO_POOL_DIR=<run>/pool` before launching. The pool is read when the task is registered.
- **Viewer URL:** http://localhost:8085 over the existing tunnel.

## Sumo v2 (ring-out sumo with real-world starts)

v2 is a separate package (`duck_sumo/v2/`, task ids `Mjlab-Sumo-V2-MicroDuck` and `-Play`) that leaves every v1 file
and task unchanged. The learner starts as VelStand v8 widened to 71 inputs (camera and closing speeds) and keeps a
get-up anchor. Only ring-outs win, and falls never end a bout. The bouts start from seven real-world scenarios
against a 32-slot league with PFSP. A CPU replay viewer runs on port 8085. The full guide is
[docs/v2.md](docs/v2.md), and the contract is `plans/sumo_v2_impl_plan.md`.

```bash
cd ~/Developer/microduck_sumo_v2 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate duck-sumo
CUDA_VISIBLE_DEVICES= nice -n 19 python -I -m pytest -q tests/v2          # unit tests (laptop: python3 -I -m pytest -q tests/v2)
CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/smoke_v2.py s0         # CPU smoke (plan 9.2)
nice -n 19 python -I scripts/smoke_getup.py g1                            # G1 get-up gate (GPU, needs the user's go)
nice -n 19 python -I scripts/smoke_v2.py s1 --g1-json <G1 tree>/logs/getup_gate/g1_<stamp>.json   # G2 (GPU)
nice -n 19 python -I scripts/smoke_v2.py s2b|s3|s3b|perf|s4               # G2b-G5 (GPU, one at a time, each with a go)
nice -n 19 python -I scripts/train_sumo_v2.py Mjlab-Sumo-V2-MicroDuck --env.scene.num-envs 2048 \
    --agent.max-iterations 2000 --agent.run-name a1 && \
nice -n 19 python -I scripts/eval_v2.py --sweep logs/rsl_rl/sumo_v2/<date>_a1 --every 100
CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/replay_viewer.py logs/rsl_rl/sumo_v2/<run> --port 8085
nice -n 19 python -I scripts/eval_v2.py --checkpoint logs/rsl_rl/sumo_v2/<run>/model_N.pt   # benchmark + replay
```

- **Train first:** run every GPU step in order (G1, then s1, s2b, s3, s3b, perf and s4) and get the user's go
  before run A.
- **Calibrate:** write the measured `[g1]`, `[s1]`, `[s2b]` and `[g3b]` values into `duck_sumo/v2/constants.py`,
  then run `s0` again.
- **Unset `MICRODUCK_WARM_START`:** `train_sumo_v2.py` refuses to start while it is set.
