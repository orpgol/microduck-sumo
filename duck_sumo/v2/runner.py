"""SumoRunnerV2: v1's SumoRunner (critic warm-up, lr hold, std cap) plus the v2 league, benchmark and replay
(plans/sumo_v2_impl_plan.md 5.14).

rsl_rl has no per-iteration callback. The runner uses the two hooks it has, as v1 does (duck_sumo/runner.py:1-9):

  alg.update  is called once per iteration, after the rollout and outside torch.inference_mode() (rsl_rl
              on_policy_runner.py:82, 108). `learn` wraps it BEFORE calling SumoRunner.learn, which wraps it again
              in warm_update (runner.py:99-139). One iteration's update therefore runs as:
                warm_update   freezes the actor while it < ACTOR_FREEZE_ITERS, holds lr 1e-3 with schedule "fixed"
                  v2 update     PPO + the get-up BC pass (PpoWithGetupBc.update, plan 5.11)
                                clamps every std_param at V2_MAX_ACTION_STD (no_grad)
                                flushes the replay recorder (host sync; a failure only warns, as runner.py:156-159)
                warm_update   unfreezes, restores the schedule, clamps at v1's MAX_ACTION_STD (>= the v2 cap, so a
                              no-op), sets lr 1e-4 at the unfreeze
              So the freeze, the lr hold and v1's clamp surround PPO, BC, the v2 clamp and the flush (plan 4, "PPO
              update").
  save        is called when it % save_interval == 0 and once more after the last iteration
              (on_policy_runner.py:112, 128-133), after that iteration's update and outside inference mode. Each
              save does, in this order:
                1. opponent.push_snapshot(alg.get_policy(), it)  (ppo.py:468-470: the live actor)
                2. it > 0: opponent.rotate_history(it)  (the opponent term owns the archive results, plan 5.9)
                3. it > 0 and it % bench_every == 0, bench on: stats.bench_snapshot(clear=True) -> <run>/bench.jsonl,
                   Bench/* scalars, and promotion of the learner to the run-best HOF slot under the lower-bound rule
                   (`promote`)
                4. <run>/pool/pool_itN.json (the opponent's manifest + this runner's section), then
                   selfplay_table.json
                5. MicroduckOnPolicyRunner.save: model_N.pt (mjlab rl/runner.py:67-81), then <run>.onnx
                   (velocity rl/runner.py:14-27).
              SumoRunner.save is skipped on purpose: its push_snapshot and save_pool are v1's 8-slot pool file. The
              manifest is written before model_N.pt, so a poller that finds model_N.pt also finds its manifest
              (runner.py:141-148). A manifest that fails to write raises: self-play that silently stops saving is
              worse (runner.py:16-18). A table, bench log or TensorBoard failure only warns.
  load        is MicroduckOnPolicyRunner.load (mjlab rl/runner.py:83-141; it also restores the BC optimizer through
              PpoWithGetupBc.load), then the newest pool/pool_itM.json with M <= N of model_N.pt (`newest_manifest`,
              the runner.py:40, 197-200 rule) goes to opponent.restore, the run-best score comes back, and every env
              is tainted, as v1's load_pool does (opponent.py:528-536). With no manifest the build-time league stays
              (warning).

The runner reaches the v2 terms through the env, as runner.py:79-90 does: the opponent action term
(`action_manager.get_term("opponent")`, mjlab action_manager.py:137-138), `env._sumo_stats` (SumoStatsV2),
`env._sumo_replay` (SumoReplayRecorder) and `env._sumo` (SumoStateV2). Any of them may be missing; the runner then
skips that part with a warning.

Resume. mjlab's train.py builds the runner with a NEW log dir (train.py:183-189), loads the checkpoint, then calls
learn (train.py:165-174). learn starts at the loaded iteration N and re-runs it (on_policy_runner.py:77-79), so
model_N.pt and pool_itN.json are written again at its end, manifest first. rsl_rl also saves twice at the same
iteration when the last iteration is a multiple of save_interval (:128-129, then :132-133).

Layout: the pure helpers (Python 3.9 + torch 2.5, imports limited to stdlib, torch and duck_sumo.v2.constants) come
first; tests/v2/test_runner_v2.py executes that part alone on the laptop. The runner class follows the marker.

CONTRACT DEVIATIONS (plan 5.14 is silent on these or says otherwise):
- A save at the iteration of the last league save (the double final save, and the re-save of iteration N after a
  resume from model_N with pool_itN.json) pushes the snapshot again but does NOT rotate the history bank or report
  the bench. A second rotation would overwrite the bank that was active a moment ago, while envs are still on it,
  and record a 1-iteration result into the archive. A second report would log a window that is empty or 1 iteration
  long. Bench counts left over go into the next report.
- There is no bench report at it 0 (0 % bench_every == 0). Training never counts first bouts, and iteration 0's
  rollout is 24 steps of first bouts, so every entry would have n = 0.
- A bench entry is "n/a" when the snapshot gives None for it, or when its slot holds no network
  (opponent.bench_available(), else st.slot_filled: a missing HOF/bench checkpoint, plan 5.9 step 5). n/a entries
  are left out of the mean and out of the promotion rule, which would otherwise never fire. They stay in
  bench.jsonl with "na": true.
- `promote` takes the per-bout variance of the outcome x in {1, 1/2, 0}: (W + D/4)/N - p^2. With D = 0 this is
  exactly the binomial p(1 - p). The mean's standard error is sqrt(sum se_i^2) / K over the K entries.
- Additions: the Bench/run_best scalar (the incumbent after the report); bench.jsonl rows also hold promoted,
  incumbent and run_best; the manifest gets a "runner" section (iteration, checkpoint, run_best, pushed and rotated
  slots, bench settings); selfplay_table.json also holds rotated_slots, run_best, the last bench row and per-save
  bench means in `history`.
- The replay files are written through the recorder's own `prepare_dir` (WP7: meta.json from
  replay_format.model_meta, then model.mjb.gz), or with those replay_format calls when the recorder has none, so
  training and eval write the same meta. prepare_dir only warns when the model cannot be written; the runner then
  checks that both files exist and disables the replay otherwise (plan 5.14 step 1).
- `_opponent` requires the whole v2 runner API, so a v1 opponent term (push_snapshot only) is not taken for a v2 one.
- A failed flush warns the first time and then every 100th time, not every iteration.
- `load` warns when MICRODUCK_WARM_START is set: the installed Patch 5 (mjlab_microduck mdp.py:116-144) wraps
  MjlabOnPolicyRunner.load and resets the iteration to 0, which plan 5.16 rules out under a restored league.
- The mjlab part imports mjlab.tasks before mjlab_microduck: imported first in a fresh process, mjlab_microduck.tasks
  makes mjlab skip microduck_challenges' tasks for the rest of the process (circular import; WP0 finding).
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import torch

from duck_sumo.v2.constants import (
    BENCH_ENTRIES,
    BENCH_LB_Z,
    BENCH_LOG,
    BENCH_MIN_N,
    BENCH_REPORT_EVERY,
    ENV_BENCH_EVERY,
    ENV_BENCH_MIN_N,
    MANIFEST_FMT,
    REPLAY_DIRNAME,
    V2_MAX_ACTION_STD,
    V2_SAVE_INTERVAL,
)

# === Constants (module-local: only the runner uses them) ==========================================================

POOL_DIRNAME = "pool"                     # <run>/pool/pool_itN.json; = v1 constants.py:99 (checked by the tests)
SELFPLAY_TABLE = "selfplay_table.json"    # = v1 constants.py:101
RUNNER_KEY = "runner"                     # this runner's section of pool_itN.json
FLUSH_WARN_EVERY = 100                    # a failing flush warns at its 1st, 100th, 200th ... failure
WARM_START_ENV = "MICRODUCK_WARM_START"   # installed mjlab_microduck mdp.py:116-144 (Patch 5); must be unset (5.16)

_CHECKPOINT = re.compile(r"model_(\d+)\.pt$")       # runner.py:40
_MANIFEST_PREFIX, _MANIFEST_SUFFIX = MANIFEST_FMT.split("{it}")
_NAN = float("nan")


# === Files ===========================================================================================================


def checkpoint_iteration(path) -> Optional[int]:
    """N of a path ending in model_N.pt, else None (runner.py:197-198)."""
    match = _CHECKPOINT.search(os.path.basename(str(path)))
    return int(match.group(1)) if match else None


def manifest_iteration(path) -> Optional[int]:
    """M of a file named pool_itM.json (MANIFEST_FMT), else None."""
    name = Path(path).name
    if not (name.startswith(_MANIFEST_PREFIX) and name.endswith(_MANIFEST_SUFFIX)):
        return None
    digits = name[len(_MANIFEST_PREFIX):len(name) - len(_MANIFEST_SUFFIX)]
    return int(digits) if digits.isdigit() else None


def newest_manifest(pool_dir: Path, max_it: Optional[int] = None) -> Optional[Path]:
    """The pool_itM.json in `pool_dir` with the largest M (<= max_it when given), or None. The v2 twin of v1's
    newest_pool_file (runner.py:44-58); temporary files (pool_itM.json.tmp) never match."""
    pool_dir = Path(pool_dir)
    if not pool_dir.is_dir():
        return None
    best: Optional[Tuple[int, Path]] = None
    for path in pool_dir.iterdir():
        it = manifest_iteration(path)
        if it is None or not path.is_file() or (max_it is not None and it > max_it):
            continue
        if best is None or it > best[0]:
            best = (it, path)
    return None if best is None else best[1]


def _jsonable(value: Any) -> Any:
    """json.dumps fallback: tensors and numpy values as lists or numbers, paths as strings."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_json_atomic(path: Path, data: Any) -> None:
    """Write `data` as JSON to `path` through a temporary file and os.replace (runner.py:70-73): a poller never
    reads a half-written file. Creates the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_jsonable))
    os.replace(tmp, path)


def append_jsonl(path: Path, row: Mapping) -> None:
    """Append one JSON line to `path` (bench.jsonl). Strict JSON: NaN must already be None."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, default=_jsonable, allow_nan=False)
    with path.open("a") as f:
        f.write(line + "\n")


def runner_options(environ: Optional[Mapping[str, str]] = None) -> Dict[str, int]:
    """The runner's environment overrides, read once when the runner is built: bench_every (ENV_BENCH_EVERY, default
    BENCH_REPORT_EVERY) and bench_min_n (ENV_BENCH_MIN_N, default BENCH_MIN_N). Both must be integers >= 1."""
    environ = os.environ if environ is None else environ
    out = {}
    for key, name, default in (("bench_every", ENV_BENCH_EVERY, BENCH_REPORT_EVERY),
                               ("bench_min_n", ENV_BENCH_MIN_N, BENCH_MIN_N)):
        raw = environ.get(name, "").strip()
        try:
            value = int(raw) if raw else int(default)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from None
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        out[key] = value
    return out


# === Action std cap =================================================================================================


def clamp_std_(named_params: Iterable[Tuple[str, torch.Tensor]], cap: float, floor: Optional[float] = None) -> int:
    """Clamp every std parameter at `cap` (and at `floor` from below when given: experiment.min_std, None by
    default, so the default call is the cap alone) in place, under no_grad; returns how many were clamped. A
    `...log_std_param` is clamped at log(cap) / log(floor) (rsl_rl's std_type "log"); any other `...std_param` is
    the std itself (std_type "scalar", the sumo actors')."""
    log_cap = math.log(cap)
    log_floor = None if floor is None else math.log(floor)
    count = 0
    with torch.no_grad():
        for name, p in named_params:
            is_log = name.endswith("log_std_param")
            if floor is None:
                p.clamp_(max=log_cap if is_log else cap)
            else:
                p.clamp_(min=log_floor if is_log else floor, max=log_cap if is_log else cap)
            count += 1
    return count


# === Benchmark: window counts, the promotion rule, the bench.jsonl row ===============================================


def window_counts(entry: Any) -> Optional[Tuple[float, float, float, float]]:
    """(W, D, L, void) of one bench entry, or None when the entry is n/a. An entry is a mapping with "w", "d", "l"
    and optionally "void" (alias "v"), a 3- or 4-sequence (W, D, L[, void]), or None. A mapping with a true "na" is
    n/a. Counts may be 0-dim tensors."""
    if entry is None:
        return None
    if isinstance(entry, Mapping):
        if entry.get("na"):
            return None
        void = entry["void"] if "void" in entry else entry.get("v", 0.0)
        return float(entry["w"]), float(entry["d"]), float(entry["l"]), float(void)
    values = [float(v) for v in entry]
    if len(values) not in (3, 4):
        raise ValueError(f"a bench entry is (W, D, L[, void]), got {len(values)} numbers")
    return (values[0], values[1], values[2], values[3] if len(values) == 4 else 0.0)


def entry_score(w: float, d: float, l: float) -> Tuple[float, float, float]:
    """(n, score, se^2) of one entry: n = W + D + L decided bouts, score = (W + D/2) / n, and the squared standard
    error of that score, var / n with var = (W + D/4)/n - score^2 (per-bout variance of x in {1, 1/2, 0}). score
    and se^2 are NaN when n == 0."""
    n = w + d + l
    if n <= 0:
        return 0.0, _NAN, _NAN
    p = (w + 0.5 * d) / n
    var = max((w + 0.25 * d) / n - p * p, 0.0)
    return n, p, var / n


def promote(window: dict[str, dict], incumbent_score: float | None, min_n: int,
            z: float) -> tuple[bool, float, float]:
    """The run-best promotion rule (plan 5.14), pure. Returns (promote, score_mean, score_lb).

    score_mean is the mean of the entries' scores (W + D/2)/N, each entry weighted equally; score_lb = score_mean -
    z * se, where se = sqrt(sum se_i^2) / K over the K entries (`entry_score`). Promote when the window has at least
    one entry, every entry has N >= max(min_n, 1) decided bouts, and there is no incumbent or score_lb >
    incumbent_score. The incumbent's score is its own window's point estimate, biased upward because it won its
    comparison, so the rule is conservative and a lucky window does not lock in. score_mean and score_lb are NaN
    when no entry has a decided bout; entries with N == 0 are left out of both (and block promotion)."""
    need = max(int(min_n), 1)
    enough = len(window) > 0
    scores, se2 = [], []
    for entry in window.values():
        counts = window_counts(entry)
        n, p, s2 = entry_score(*counts[:3]) if counts is not None else (0.0, _NAN, _NAN)
        enough = enough and n >= need
        if n > 0:
            scores.append(p)
            se2.append(s2)
    if not scores:
        return False, _NAN, _NAN
    k = len(scores)
    mean = sum(scores) / k
    lb = mean - z * math.sqrt(sum(se2)) / k
    better = incumbent_score is None or lb > float(incumbent_score)
    return bool(enough and better), mean, lb


def _finite(x: Any) -> Optional[float]:
    """x as a float, or None when it is None or not finite (bench.jsonl is strict JSON)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _count(x: float) -> Any:
    """A count for JSON: an int when integral (the bench counts are not decayed), else the float."""
    return int(x) if float(x).is_integer() else float(x)


def bench_row(it: int, window: Mapping[str, Any], score_mean: float, score_lb: float, promoted: bool,
              incumbent: Optional[float], run_best: Optional[dict] = None, na: Iterable[str] = ()) -> dict:
    """One bench.jsonl row: {it, entries: {name: {w, d, l, void, n, score, win}}, score_mean, score_lb} (plan 5.14),
    plus promoted, incumbent and run_best. n = W + D + L (the score's denominator), score = (W + D/2)/n, win =
    W / (n + void) (share of counted bouts, as the SelfPlay win shares). Entries in `na`, or n/a by
    `window_counts`, carry "na": true. Undefined values are None."""
    na = set(na)
    entries = {}
    for name, entry in window.items():
        counts = window_counts(entry)
        row: Dict[str, Any] = {}
        if counts is not None:
            w, d, l, void = counts
            n, score, _ = entry_score(w, d, l)
            counted = n + void
            row = {"w": _count(w), "d": _count(d), "l": _count(l), "void": _count(void), "n": _count(n),
                   "score": _finite(score), "win": w / counted if counted > 0 else None}
        if counts is None or name in na:
            row["na"] = True
        entries[str(name)] = row
    return {"it": int(it), "entries": entries, "score_mean": _finite(score_mean), "score_lb": _finite(score_lb),
            "promoted": bool(promoted), "incumbent": _finite(incumbent), "run_best": run_best}


# === The selfplay table ===============================================================================


def _scalar(value: Any) -> Optional[float]:
    """A logged value as a float (0-dim or (n,) tensors are averaged), None if it is not a number (runner.py:61-67)."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean()) if value.numel() else None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def selfplay_from_log(log: Mapping[str, Any]) -> Dict[str, float]:
    """The SelfPlay/* values of extras["log"] as floats (runner.py:166-167)."""
    out = {}
    for key, value in (log or {}).items():
        if str(key).startswith("SelfPlay/"):
            v = _scalar(value)
            if v is not None:
                out[str(key)] = v
    return out


def _slot_name(slot: int, gen: int) -> str:
    """Bout-file opponent name when the env has no league pool."""
    return f"slot{int(slot)}"


# >>> mjlab part <<<
# Everything below needs mjlab, mjlab_microduck and rsl_rl. tests/v2/test_runner_v2.py executes only the part
# above the marker line on the laptop.

import mjlab.tasks  # noqa: E402,F401  first: see the module docstring (import order of the task plugins)
from mjlab_microduck.tasks import MicroduckOnPolicyRunner  # noqa: E402

from duck_sumo.runner import SumoRunner  # noqa: E402
from duck_sumo.v2 import experiment  # noqa: E402

# The v2 opponent term's runner API (plan 5.9). A v1 term has only push_snapshot.
OPPONENT_API = ("push_snapshot", "rotate_history", "set_run_best", "manifest", "restore")


class SumoRunnerV2(SumoRunner):
    """SumoRunner (critic warm-up, lr hold, v1 std cap, inherited) with the v2 league, benchmark, replay flush and
    v2 std cap. Hooks and order: module docstring. mjlab takes the runner from the task registry (runner_cls),
    never from the RL cfg's class_name (duck_sumo/runner.py:9)."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self._init_v2()

    def _init_v2(self, environ: Optional[Mapping[str, str]] = None) -> None:
        """Host-side v2 bookkeeping; no tensors (the runner adds none to the env)."""
        self._v2_options = runner_options(environ)
        self._run_best: Optional[dict] = None      # {"score", "it", "slot"} of the current run-best (incumbent)
        self._league_it: Optional[int] = None      # iteration of the last league save (or of the restored manifest)
        self._bench_on: Optional[bool] = None      # cached: the bench layout is static
        self._last_bench: Optional[dict] = None
        self._flush_failures = 0
        self._replay_bouts = 0

    # --- the v2 terms, reached through the env (runner.py:79-90) ---------------------------------------------------

    def _opponent(self):
        """The v2 opponent action term, or None (warning once) when the env has none or it is a v1 term."""
        try:
            term = self.env.unwrapped.action_manager.get_term("opponent")
        except (KeyError, AttributeError):
            term = None
        if term is None or not all(callable(getattr(term, name, None)) for name in OPPONENT_API):
            if not getattr(self, "_warned_no_pool", False):
                print("[sumo v2] env has no v2 opponent term: SumoRunnerV2 keeps no league", flush=True)
                self._warned_no_pool = True
            return None
        return term

    def _stats(self):
        """SumoStatsV2 (it installs itself as env._sumo_stats), or None."""
        return getattr(self.env.unwrapped, "_sumo_stats", None)

    def _recorder(self):
        """SumoReplayRecorder (env._sumo_replay), or None (no recorder cfg, or SUMO_V2_RECORDER=off)."""
        return getattr(self.env.unwrapped, "_sumo_replay", None)

    def _state(self):
        """SumoStateV2 (env._sumo), or None."""
        return getattr(self.env.unwrapped, "_sumo", None)

    # --- learn ---------------------------------------------------------------------------------------------------

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Point the replay and the archive at this run's dir, install the v2 update wrapper, then SumoRunner.learn
        (which wraps it in warm_update, so the wrapper runs inside the critic warm-up)."""
        log_dir = getattr(self.logger, "log_dir", None)
        run_dir = Path(log_dir).resolve() if log_dir else None
        self._setup_replay(run_dir)
        opponent = self._opponent()
        if opponent is not None and run_dir is not None and getattr(opponent, "archive", None) is not None:
            opponent.archive.self_dir = run_dir
        pool = getattr(opponent, "pool", None)
        name_of: Callable[[int, int], str] = getattr(pool, "name_of", None) or _slot_name
        recorder = self._recorder()
        update = self.alg.update
        stds = [(name, p) for name, p in self.alg.actor.named_parameters() if name.endswith("std_param")]
        std_cap = experiment.max_std(default=V2_MAX_ACTION_STD)   # unless SUMO_V2_X_MAX_STD is set (fix tests)
        std_floor = experiment.min_std(default_cap=V2_MAX_ACTION_STD)   # None unless SUMO_V2_X_MIN_STD is set

        def v2_update():
            try:
                out = update()
            finally:
                clamp_std_(stds, std_cap, std_floor)
            if recorder is not None:
                self._flush_replay(recorder, name_of)
            return out

        self._print_setup(stds, recorder)
        self.alg.update = v2_update
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = update

    def _print_setup(self, stds: list, recorder) -> None:
        opts = self._v2_options
        print(f"[sumo v2] experiment switches: {experiment.describe(getattr(self.alg, 'entropy_coef', float('nan')))}",
              flush=True)
        floor = experiment.min_std(default_cap=V2_MAX_ACTION_STD)
        print(f"[sumo v2] action std capped at {experiment.max_std(default=V2_MAX_ACTION_STD)}"
              f"{'' if floor is None else f' and floored at {floor}'} after every update (inside the warm-up)" if stds
              else "[WARN] no std_param in the actor: v2 action std cap not applied", flush=True)
        if self._bench_is_on():
            print(f"[sumo v2] bench on: report every {opts['bench_every']} its, promotion needs n >= "
                  f"{opts['bench_min_n']} per entry and LB(z={BENCH_LB_Z}) > the incumbent", flush=True)
        else:
            print("[sumo v2] bench off: no bench reports, no run-best promotion", flush=True)
        save_interval = int(self.cfg.get("save_interval", V2_SAVE_INTERVAL)) if isinstance(self.cfg, dict) else None
        if save_interval is not None and save_interval < V2_SAVE_INTERVAL:
            print(f"[sumo v2] save_interval {save_interval} < {V2_SAVE_INTERVAL}: league writes outpace the drain "
                  "guarantee (plan 5.8); straggler bouts get tainted", flush=True)
        if recorder is None:
            print("[sumo v2] no replay recorder in this env", flush=True)

    def _setup_replay(self, run_dir: Optional[Path]) -> None:
        """Recorder output to <run>/replay, flushed by this runner once per iteration (no self-flush), after
        meta.json and model.mjb.gz are written once: through the recorder's `prepare_dir` (WP7), else with
        replay_format's model_meta / write_meta / save_model. Any failure, or either file missing afterwards (the
        recorder only warns when the model cannot be written), warns and disables the replay: out_dir None makes
        the recorder's flush discard its rows (plan 5.13)."""
        recorder = self._recorder()
        if recorder is None:
            return
        recorder.auto_flush = False
        if run_dir is None:
            recorder.out_dir = None
            print("[sumo v2] no log dir: replay disabled", flush=True)
            return
        replay_dir = run_dir / REPLAY_DIRNAME
        try:
            from duck_sumo.v2 import replay_format as rf

            prepare = getattr(recorder, "prepare_dir", None)
            if callable(prepare):
                prepare(replay_dir)
            else:
                mj_model = self.env.unwrapped.sim.mj_model
                meta = rf.model_meta(mj_model)
                meta.update(env_ids=[int(i) for i in getattr(recorder, "env_ids", ())], source="train")
                rf.write_meta(replay_dir, meta)
                rf.save_model(mj_model, replay_dir)
            missing = [name for name in (rf.META_FILE, rf.MODEL_FILE) if not (replay_dir / name).is_file()]
            if missing:
                raise FileNotFoundError(f"{missing} not written in {replay_dir}")
        except Exception as e:  # noqa: BLE001 - the replay is a viewer aid; training goes on
            recorder.out_dir = None
            print(f"[WARN] replay disabled (training continues): {e!r}", flush=True)
            return
        recorder.out_dir = replay_dir
        print(f"[sumo v2] replay -> {replay_dir} (flushed once per iteration)", flush=True)

    def _flush_replay(self, recorder, name_of: Callable[[int, int], str]) -> None:
        try:
            written = recorder.flush(name_of)
        except Exception as e:  # noqa: BLE001 - as runner.py:156-159: the replay is a report
            self._flush_failures += 1
            if self._flush_failures == 1 or self._flush_failures % FLUSH_WARN_EVERY == 0:
                print(f"[WARN] replay flush failed ({self._flush_failures}x; training continues): {e!r}", flush=True)
            return
        self._replay_bouts += int(written or 0)

    # --- save ----------------------------------------------------------------------------------------------------

    def save(self, path: str, infos=None) -> None:
        """League work (push, rotate, bench, manifest, table), then model_N.pt and the ONNX. Not SumoRunner.save."""
        opponent = self._opponent()
        if opponent is not None:
            self._save_league(opponent, Path(path), int(self.current_learning_iteration))
        MicroduckOnPolicyRunner.save(self, path, infos)

    def _save_league(self, opponent, path: Path, it: int) -> None:
        run_dir = path.parent
        fresh = it != self._league_it  # False on the double final save and on the re-save after a resume
        policy = self.alg.get_policy()
        slot = int(opponent.push_snapshot(policy, it))
        rotated = [int(s) for s in opponent.rotate_history(it)] if it > 0 and fresh else []
        bench = None
        if fresh and it > 0 and it % self._v2_options["bench_every"] == 0 and self._bench_is_on():
            bench = self._bench_report(opponent, run_dir, it)
        self._league_it = it
        manifest_path = run_dir / POOL_DIRNAME / MANIFEST_FMT.format(it=it)
        data = dict(opponent.manifest())
        data[RUNNER_KEY] = {
            "iteration": it,
            "checkpoint": path.name,
            "run_best": self._run_best,
            "pushed_slot": slot,
            "rotated_slots": rotated,
            "bench_every": self._v2_options["bench_every"],
            "bench_min_n": self._v2_options["bench_min_n"],
            "bench_lb_z": BENCH_LB_Z,
        }
        write_json_atomic(manifest_path, data)  # raises: a league that silently stops saving is worse
        try:
            self._write_selfplay_table(run_dir, opponent, it, slot, rotated, path.name, manifest_path, bench)
        except Exception as e:  # noqa: BLE001 - the table is a report; training goes on
            print(f"[WARN] {SELFPLAY_TABLE} not written (training continues): {e!r}", flush=True)
        history = f"history -> {rotated}" if rotated else "no rotation"
        print(f"[sumo v2] it {it}: learner -> slot {slot}; {history}; {manifest_path.name}"
              f"{'' if fresh else ' (same iteration again: no rotation, no bench)'}; "
              f"replay bouts so far {self._replay_bouts}", flush=True)

    def _bench_is_on(self) -> bool:
        """True when some env is pinned to a bench entry (st.bench_entry >= 0; static, cached)."""
        if self._bench_on is None:
            entry = getattr(self._state(), "bench_entry", None)
            self._bench_on = bool(entry is not None and entry.numel() > 0 and bool((entry >= 0).any()))
        return self._bench_on

    def _bench_window(self) -> Dict[str, Any]:
        """This report's bench counts, cleared after reading: stats.bench_snapshot(clear=True) (plan 5.12), or,
        without a stats term, st.bench_wdlv read and zeroed here, keyed by BENCH_ENTRIES names."""
        stats = self._stats()
        if stats is not None and callable(getattr(stats, "bench_snapshot", None)):
            return dict(stats.bench_snapshot(clear=True))
        st = self._state()
        table = getattr(st, "bench_wdlv", None)
        if table is None:
            return {}
        rows = table.detach().cpu().tolist()
        with torch.inference_mode():  # in-place on a normal tensor is legal in and out of it (opponent.py:96-105)
            table.zero_()
        return {name: dict(zip(("w", "d", "l", "void"), row)) for (name, _, _), row in zip(BENCH_ENTRIES, rows)}

    def _bench_na(self, window: Mapping[str, Any], opponent=None) -> List[str]:
        """Names of n/a entries: None in the snapshot, or an entry whose slot holds no network, by
        opponent.bench_available() (WP4: one bool per BENCH_ENTRIES entry) or, without it, st.slot_filled."""
        available = getattr(opponent, "bench_available", None)
        if callable(available):
            empty = {name for (name, _, _), ok in zip(BENCH_ENTRIES, available()) if not ok}
        else:
            filled = getattr(self._state(), "slot_filled", None)
            filled = filled.detach().cpu().tolist() if filled is not None else []
            empty = {name for name, _, slot in BENCH_ENTRIES if slot < len(filled) and not filled[slot]}
        return [name for name, entry in window.items() if window_counts(entry) is None or name in empty]

    def _bench_report(self, opponent, run_dir: Path, it: int) -> Optional[dict]:
        """Read and clear the bench window, decide the promotion, log the row. A failure to read the window warns
        and skips the report; set_run_best failing raises (it writes a league slot)."""
        try:
            window = self._bench_window()
            na = self._bench_na(window, opponent)
            scored = {name: entry for name, entry in window.items() if name not in na}
            incumbent = None if self._run_best is None else self._run_best["score"]
            promoted, mean, lb = promote(scored, incumbent, self._v2_options["bench_min_n"], BENCH_LB_Z)
        except Exception as e:  # noqa: BLE001 - the bench is a report; training goes on
            print(f"[WARN] it {it}: bench report skipped (training continues): {e!r}", flush=True)
            return None
        if promoted:
            slot = int(opponent.set_run_best(self.alg.get_policy(), it, float(mean)))
            self._run_best = {"score": float(mean), "it": it, "slot": slot}
        row = bench_row(it, window, mean, lb, promoted, incumbent, self._run_best, na)
        self._last_bench = row
        try:
            append_jsonl(run_dir / BENCH_LOG, row)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] {BENCH_LOG} not written (training continues): {e!r}", flush=True)
        try:
            self._log_bench(row, it)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] Bench/* not logged (training continues): {e!r}", flush=True)
        verdict = (f"promoted -> slot {self._run_best['slot']}" if promoted else
                   f"kept {'none' if incumbent is None else f'{incumbent:.3f}'}")
        print(f"[sumo v2] it {it}: bench mean {row['score_mean']} lb {row['score_lb']} "
              f"(n/a: {na or '-'}); run-best {verdict}", flush=True)
        return row

    def _log_bench(self, row: dict, it: int) -> None:
        """Bench/<name>, Bench/mean, Bench/mean_lb and Bench/run_best through the logger's TensorBoard writer
        (rsl_rl logger.py:63-86 creates `writer`, add_scalar as logger.py:175). No writer: bench.jsonl only."""
        writer = getattr(self.logger, "writer", None)
        if writer is None:
            return
        for name, entry in row["entries"].items():
            if not entry.get("na") and entry.get("score") is not None:
                writer.add_scalar(f"Bench/{name}", entry["score"], it)
        for key, value in (("Bench/mean", row["score_mean"]), ("Bench/mean_lb", row["score_lb"]),
                           ("Bench/run_best", None if self._run_best is None else self._run_best["score"])):
            if value is not None:
                writer.add_scalar(key, value, it)

    def _write_selfplay_table(self, run_dir: Path, opponent, it: int, slot: int, rotated: List[int],
                              checkpoint: str, manifest_path: Path, bench: Optional[dict]) -> None:
        """selfplay_table.json in v1's shape (runner.py:163-187): pool = opponent.pool.table(), slots =
        stats.table(), selfplay = stats.scores() (or the SelfPlay/* values of extras["log"] without a stats term),
        plus this run's history of them."""
        stats = self._stats()
        if stats is not None and callable(getattr(stats, "scores", None)):
            selfplay = {str(k): v for k, v in ((k, _scalar(v)) for k, v in stats.scores().items()) if v is not None}
        else:
            selfplay = selfplay_from_log(getattr(self.env.unwrapped, "extras", {}).get("log", {}) or {})
        slots = list(stats.table()) if stats is not None and callable(getattr(stats, "table", None)) else []
        table_path = run_dir / SELFPLAY_TABLE
        history = []
        if table_path.is_file():
            try:
                history = list(json.loads(table_path.read_text()).get("history", []))
            except (OSError, ValueError):
                history = []
        entry: Dict[str, Any] = {"iteration": it, "selfplay": selfplay}
        if bench is not None:
            entry.update(bench_mean=bench["score_mean"], bench_lb=bench["score_lb"], promoted=bench["promoted"])
        history = [h for h in history if h.get("iteration") != it] + [entry]
        pool = getattr(opponent, "pool", None)
        write_json_atomic(table_path, {
            "iteration": it,
            "checkpoint": checkpoint,
            "pool_file": f"{POOL_DIRNAME}/{manifest_path.name}",
            "pushed_slot": slot,
            "rotated_slots": rotated,
            "pool": pool.table() if pool is not None else [],
            "slots": slots,
            "selfplay": selfplay,
            "run_best": self._run_best,
            "bench": bench if bench is not None else self._last_bench,
            "history": history,
        })

    # --- load ----------------------------------------------------------------------------------------------------

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        """MicroduckOnPolicyRunner.load (play.py, eval_v2 and resumes call this signature), then the league saved
        with that checkpoint: the newest <checkpoint dir>/pool/pool_itM.json with M <= N of model_N.pt (any M for
        another file name). Restores the run-best score, and taints every env (its opponent may have changed
        mid-bout). No manifest: the build-time league stays (warning)."""
        infos = MicroduckOnPolicyRunner.load(self, path, load_cfg, strict, map_location)
        opponent = self._opponent()
        if opponent is None:
            return infos
        max_it = checkpoint_iteration(path)
        ckpt_dir = Path(path).expanduser().resolve().parent   # mjlab's resume path is cwd-relative (train.py:112)
        pool_dir = ckpt_dir / POOL_DIRNAME
        manifest_path = newest_manifest(pool_dir, max_it)
        if manifest_path is None:
            print(f"[WARN] no league manifest at or below iteration {max_it} in {pool_dir}: keeping the "
                  "build-time league", flush=True)
            return infos
        if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
            print(f"[WARN] {WARM_START_ENV} is set: the iteration restarts at 0 under the restored league of "
                  f"{manifest_path.name} (plan 5.16: leave it unset for v2)", flush=True)
        data = json.loads(manifest_path.read_text())
        mine = data.pop(RUNNER_KEY, None) or {}
        opponent.restore(data, ckpt_dir, upto=max_it)
        self._run_best = self._restored_run_best(mine, data)
        pool_best = getattr(getattr(opponent, "pool", None), "run_best", None)
        if self._run_best is not None and isinstance(pool_best, Mapping) and pool_best.get("slot") is None:
            # the run-best checkpoint did not load (LeaguePool.restore cleared its slot): an incumbent score with no
            # opponent behind it would block every promotion for the rest of the run
            print(f"[WARN] run-best (it {self._run_best.get('it')}, score {self._run_best['score']:.3f}) not in the "
                  "restored league: the next bench report may promote again", flush=True)
            self._run_best = None
        restored_it = mine.get("iteration")
        self._league_it = int(restored_it) if restored_it is not None else manifest_iteration(manifest_path)
        st = self._state()
        if st is not None and getattr(st, "tainted", None) is not None:
            with torch.inference_mode():  # as opponent.py:96-105, 533-536
                st.tainted.fill_(True)
        best = "none" if self._run_best is None else f"{self._run_best['score']:.3f} (it {self._run_best['it']})"
        print(f"[sumo v2] league <- {manifest_path} (run-best {best}); every env tainted", flush=True)
        return infos

    @staticmethod
    def _restored_run_best(mine: Mapping[str, Any], manifest: Mapping[str, Any]) -> Optional[dict]:
        """The runner section's run_best, else the league manifest's run_best {slot, it, score} (plan 5.8)."""
        for source in (mine.get("run_best"), manifest.get("run_best")):
            if isinstance(source, Mapping) and source.get("score") is not None:
                return {"score": float(source["score"]), "it": source.get("it"), "slot": source.get("slot")}
        return None
