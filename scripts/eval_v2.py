"""Duck Sumo v2 deterministic evaluation: a checkpoint (or the VelStand init) against the fixed benchmark, written in
the replay format so the same viewer shows it (plans/sumo_v2_impl_plan.md 5.13 "Eval", spec sections 6 and 7).

    cd ~/Developer/microduck_sumo_v2 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate duck-sumo
    nice -n 19 python -I scripts/eval_v2.py --checkpoint logs/rsl_rl/sumo_v2/<run>/model_N.pt \\
        [--bouts-per-entry 64] [--scenario standard] [--entries r4:350,r4:850,aware1:700] [--seed 0] \\
        [--out <run>/eval_itN] [--num-envs 512] [--replay-envs all|0-15|none]
    nice -n 19 python -I scripts/eval_v2.py --init --entries r4:350,r4:850,r4:1400,r4:1850,r4:250,aware1:700,\\
        aware1:1500,aware1:1999 --bouts-per-entry 64                         # G2b: the hall-of-fame pick
    nice -n 19 python -I scripts/eval_v2.py --sweep logs/rsl_rl/sumo_v2/<run> --every 100     # after run A
    CUDA_VISIBLE_DEVICES= nice -n 19 python -I scripts/replay_viewer.py <out> --port 8085      # watch it (CPU)

What it does:
1. Sets SUMO_V2_BENCH=all (env i fights BENCH_ENTRIES[i % 8]), SUMO_V2_EVAL=1 (first bouts are full and counted),
   SUMO_V2_REPLAY_DIR=<out>/replay (the recorder writes model.mjb.gz and meta.json at construction and flushes
   itself every 48 steps), SUMO_V2_REPLAY_ENVS (it wins over the cfg's recorder ids) and, with --scenario,
   SUMO_V2_SCENARIO (it pins every env, bench envs included). All before the env is built: the terms read them in
   their __init__ (state.py, replay.py, spawn.py).
2. Builds the v2 Play cfg (make_sumo_v2_env_cfg(play=True)) with --num-envs and a fixed seed, plus one eval-only
   termination term, `eval_tally`, right after sumo_stats: it counts every bout that ended, per bench entry, by the
   stats term's outcome mix (stats.mix_category: outcome x exit how x exit fallen) on the device, read once per check.
   An env.step() resets ended envs, and the reset clears exit_how / exit_fallen (referee reset list), so the labels
   are read at termination time (WP1/WP6 notes), like the stats term and the recorder do.
3. Builds SumoRunnerV2 with log_dir None and loads the checkpoint through SumoRunnerV2.load (the league manifest
   saved with it is restored; every env tainted), or keeps the VelStand init with --init. Steps with the actor's
   deterministic mean (rsl_rl get_inference_policy: MLPModel forward without sampling) under torch.inference_mode.
4. --entries tag:it[,tag:it...] replaces the three learned bench slots (entries r4_pusher, r4_hof, aware1_hof in
   slots 3, 1, 2) with archive checkpoints (tags r3, r4, aware1 from the archive roots; "self" = the checkpoint's
   run dir; or a model_N.pt path), three per round: round 0 also counts the scripted entries and the statue,
   later rounds only the learned ones.
5. Each round: re-seed, env.reset() (every env starts a fresh bout), and count only each env's first
   K = ceil(--bouts-per-entry / envs per entry) bouts (ended, not broken; voids count, as in the in-run bench); the
   round ends when every env of every counted entry has ended its K bouts, or at the step cap. Counting every bout
   until each entry had enough kept the quick ring-outs that end first and dropped the long draws still running,
   biasing the score by bout length (BenchTally). n per entry = envs x K - broken (64 with the defaults).
6. Writes <out>/bench.json: per entry W/D/L/void, broken, n = W + D + L, score = (W + D/2)/n with a 90 % interval,
   win share W / (n + void), the outcome mix (counts and shares of MIX_NAMES); the mean score and its lower bound
   (runner.promote's rule, z = BENCH_LB_Z); and a cross-check against the stats term's bench_snapshot.
   The sweep appends one row per checkpoint to <run>/eval_bench.jsonl and writes each <run>/eval_itN/.

The eval is a GPU job (one at a time on the prod box, never while a trainer runs: rsl_rl has no pause). It checks
the GPU budget first (v1 smoke.gpu_budget; --force-gpu skips the refusal). `--device cpu` runs it on the CPU (slow;
fine for a handful of envs). The run-A command chains `--sweep` after training (5.13), so the go for run A covers it.

Deviations from plan 5.13 (docs/v2.md lists them):
- The sweep builds the env once and loads each checkpoint into it (re-seeded and reset per checkpoint), and it
  records only --replay-envs (default 0-15, two envs per entry) so 20 checkpoints do not write ~10 GB of bouts; a
  single eval records every env (the plan's 0-<n-1>). model.mjb.gz is written once and hard-linked (copied when a
  link fails) into every other eval dir of the sweep.
- Bench envs' learner pilot is pinned to the charger at mid speed and gain (pilots.pin_bench_learner), so the eval
  measures one fixed command law per entry.
- The replay index has no bout-count cap in an eval (instead of the 300-bout training cap): the fast entries' envs
  keep fighting until the slowest entry's envs finish. REPLAY_MAX_MB still applies; bench.json reports
  replay_bouts / replay_dropped, with a warning when the MB cap dropped any.

Pure part (laptop-tested by tests/v2/test_eval_v2.py, Python 3.9 + torch, no mjlab): argument checks, entry specs,
the tally core, the bench.json assembly, the sweep's checkpoint list. The mjlab part is imported inside `run_eval`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE_ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(HERE_ROOT)]:
    sys.path.insert(0, str(HERE_ROOT))   # only this tree: the v2 code always comes from the script's own checkout
ROOT = HERE_ROOT                         # outputs go here too; $SUMO_ROOT, when set, must name this tree (main)

from duck_sumo.v2 import constants as C  # noqa: E402  stdlib only

CHECK_EVERY_STEPS = C.REPLAY_CAPACITY      # host check of the tally every 48 steps (the recorder flushes then too)
SWEEP_REPLAY_ENVS = "0-15"                 # two envs per bench entry (env i fights entry i % 8)
LEARNED_ENTRIES = tuple(i for i, e in enumerate(C.BENCH_ENTRIES) if e[1] == C.STYLE_LEARNED)   # (4, 5, 6)
BOUT_STEPS_MAX = C.EPISODE_STEPS + C.LEAD_STEPS[1] + C.START_JITTER_STEPS[1] + 2   # longest bout incl. its reset
STEP_CAP_FACTOR = 2.0                      # step cap = this x the steps the requested bouts need at worst
GPU_GB_BASE, GPU_GB_PER_ENV = 1.0, 0.005   # gpu_budget's need for an eval (no PPO storage; R4 ~4.4 MB/env training)
CI_Z = 1.645                               # the 90 % interval of each entry's score
EVAL_REPLAY_KEEP = 10 ** 9                 # eval: no bout-count cap on the replay index (REPLAY_MAX_MB still applies)
_CKPT = re.compile(r"model_(\d+)\.pt$")


def check_root(tag: str) -> None:
    """$SUMO_ROOT, when set, must name this script's own tree (plan ground rules 8-9): the code imported, the checks
    and the outputs then all come from one checkout. A v1 tree or another v2 checkout there would mix trees (the
    v1 tree's duck_sumo has no v2 package; another checkout's v2 code would run under this tree's checks)."""
    value = os.environ.get("SUMO_ROOT", "").strip()
    if value and Path(value).expanduser().resolve() != HERE_ROOT:
        sys.exit(f"[{tag}] SUMO_ROOT={value} is not this script's tree {HERE_ROOT}: unset it, or run the scripts of "
                 "the tree it names")


# === Pure helpers ===================================================================================================


def checkpoint_iteration(path) -> Optional[int]:
    m = _CKPT.search(Path(path).name)
    return int(m.group(1)) if m else None


def sweep_checkpoints(run_dir: Path, every: int) -> List[Tuple[int, Path]]:
    """(N, path) of every model_N.pt in `run_dir` with N > 0 and N % every == 0, ascending."""
    out = []
    for p in Path(run_dir).iterdir():
        n = checkpoint_iteration(p)
        if p.is_file() and n is not None and n > 0 and n % int(every) == 0:
            out.append((n, p))
    return sorted(out)


_MANIFEST = re.compile(r"pool_it(\d+)\.json")


def self_checkpoints(self_dir: Path, upto: Optional[int] = None) -> Dict[int, Path]:
    """N -> model_N.pt of the run at `self_dir` AND of the runs it resumed from: the self lineage saved in its newest
    league manifest pool/pool_itM.json with M <= `upto` (archive.py module docstring; mjlab writes a resume into a
    new run dir, so a resumed run's early checkpoints are in an older dir), extended with `self_dir` capped at
    `upto`. Without a manifest: `self_dir`'s own files."""
    from duck_sumo.v2.archive import extend_lineage, lineage_files, lineage_from_json

    best: Optional[Tuple[int, Path]] = None
    pool = Path(self_dir) / "pool"
    if pool.is_dir():
        for p in pool.iterdir():
            m = _MANIFEST.fullmatch(p.name)
            if m and (upto is None or int(m.group(1)) <= int(upto)) and (best is None or int(m.group(1)) > best[0]):
                best = (int(m.group(1)), p)
    saved = []
    if best is not None:
        try:
            saved = lineage_from_json(json.loads(best[1].read_text()).get("archive") or {})
        except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
            print(f"[eval_v2] {best[1]}: no readable self lineage ({type(e).__name__}: {e}); 'self' = {self_dir} only",
                  flush=True)
    return dict(lineage_files(extend_lineage(saved, self_dir, upto)))


def parse_entries(spec: str, roots: Mapping[str, Path], self_dir: Optional[Path] = None,
                  self_files: Optional[Mapping[int, Path]] = None) -> List[dict]:
    """"r4:350,aware1:1500,self:200,/x/model_7.pt" -> [{name, tag, it, path}]. Tags are the archive roots' keys plus
    "self" (`self_dir`, the evaluated checkpoint's run; `self_files` = self_checkpoints(), so self:N also finds the
    checkpoints of the runs a resumed run came from). Duplicates are dropped (first kept). Raises ValueError."""
    out, seen = [], set()
    for part in (p.strip() for p in str(spec or "").split(",")):
        if not part:
            continue
        if part.endswith(".pt"):
            path = Path(part).expanduser()
            it = checkpoint_iteration(path)
            if it is None:
                raise ValueError(f"--entries: {part!r} is not a model_N.pt path")
            tag, name = "path", f"{path.parent.name}_it{it}"
        else:
            tag, sep, it_s = part.partition(":")
            if not sep or not it_s.strip().isdigit():
                raise ValueError(f"--entries: {part!r} is not tag:iteration (tags {sorted(roots) + ['self']})")
            tag, it = tag.strip(), int(it_s)
            if tag == "self":
                if self_dir is None:
                    raise ValueError("--entries: 'self' needs --checkpoint (the run whose checkpoints it names)")
                base = Path(self_dir)
            elif tag in roots:
                base = Path(roots[tag]).expanduser()
            else:
                raise ValueError(f"--entries: unknown tag {tag!r} (known: {sorted(roots) + ['self']})")
            path, name = base / f"model_{it}.pt", f"{tag}_it{it}"
            if tag == "self" and self_files and int(it) in self_files:
                path = Path(self_files[int(it)])
        if name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "tag": tag, "it": int(it), "path": str(path)})
    return out


def plan_rounds(entries: Sequence[dict], slots_per_round: int = len(LEARNED_ENTRIES)) -> List[List[dict]]:
    """The --entries checkpoints in rounds of at most `slots_per_round` (the learned bench slots); [[]] without any
    (one round with the default bench)."""
    if not entries:
        return [[]]
    return [list(entries[i:i + slots_per_round]) for i in range(0, len(entries), slots_per_round)]


def envs_per_entry(num_envs: int) -> List[int]:
    """How many envs fight each bench entry under SUMO_V2_BENCH=all (env i -> entry i % 8, state.bench_layout)."""
    k = len(C.BENCH_ENTRIES)
    return [len(range(e, int(num_envs), k)) for e in range(k)]


def step_cap(num_envs: int, bouts_per_entry: int, active: Iterable[int]) -> int:
    """Steps after which a round stops even if some entry is short: STEP_CAP_FACTOR x the bouts the slowest active
    entry needs per env, at the longest possible bout."""
    per = envs_per_entry(num_envs)
    need = max((math.ceil(int(bouts_per_entry) / max(per[e], 1)) for e in active), default=1)
    return int(STEP_CAP_FACTOR * (need + 1) * BOUT_STEPS_MAX)


def entry_summary(w: float, d: float, l: float, void: float, z: float = CI_Z) -> dict:
    """n = W + D + L, score = (W + D/2)/n, its standard error from the per-bout variance of x in {1, 1/2, 0}
    ((W + D/4)/n - score^2, runner.entry_score's), the z interval clipped to [0, 1], and the win share W/(n + void).
    Undefined values are None."""
    n = w + d + l
    counted = n + void
    out = {"n": _num(n), "counted": _num(counted), "score": None, "score_ci90": None, "se": None,
           "win": (w / counted) if counted > 0 else None}
    if n > 0:
        p = (w + 0.5 * d) / n
        var = max((w + 0.25 * d) / n - p * p, 0.0)
        se = math.sqrt(var / n)
        out.update(score=p, se=se, score_ci90=[max(0.0, p - z * se), min(1.0, p + z * se)])
    return out


def mean_and_lb(entries: Mapping[str, dict], z: float = C.BENCH_LB_Z) -> Tuple[Optional[float], Optional[float]]:
    """The mean score over the entries that have one (n/a and n == 0 left out) and mean - z * sqrt(sum se^2)/K
    (runner.promote's rule)."""
    rows = [e for e in entries.values() if not e.get("na") and e.get("score") is not None]
    if not rows:
        return None, None
    k = len(rows)
    mean = sum(e["score"] for e in rows) / k
    return mean, mean - z * math.sqrt(sum(e["se"] ** 2 for e in rows)) / k


def _num(x: float):
    return int(x) if float(x).is_integer() else float(x)


class BenchTally:
    """Per bench entry, the bouts that ended, by outcome mix column (the stats term's MIX_NAMES partition), plus
    tainted ones; all on the device, written with one index_add_ per step (no host sync; ground rule 10: every index
    is in range, masked rows go to a sink row and a sink column).

    `mix_category(outcome, how, fallen) -> column` and `mix_names` are duck_sumo.v2.stats' (passed in, so the laptop
    test can hand in the pure part). "Ended" is the stats term's rule: outcome_v2 != OV_NONE with an in-range code,
    not the env's truncated first bout (eval counts first bouts: SUMO_V2_EVAL=1), on an env with a bench entry.

    The sample (`set_quota`): every env starts a fresh bout at the round's reset, and only each env's first K_e bouts
    count, K_e = ceil(bouts_per_entry / envs fighting entry e); the round ends when every env of every active entry
    has ended its K_e bouts (`finished`). Counting every bout until each entry had enough would keep the bouts that
    end first, the quick ring-outs, and drop the long stall and time-up draws still running at the stop, so the
    score would move with the policy's bout lengths. `counts_all` keeps every ended bout (the stats term's
    bench_snapshot counts those: the stats_check cross-check). Without set_quota every ended bout counts."""

    def __init__(self, num_entries: int, device, mix_category: Callable[[int, int, bool], int],
                 mix_names: Sequence[str]):
        import torch

        self.num_entries = int(num_entries)
        self.mix_names = tuple(mix_names)
        m = len(self.mix_names)
        self._cols = m + 1                                   # + sink column
        n_ov, n_how = len(C.OV_NAMES), len(C.HOW_NAMES)
        table = torch.full((n_ov, n_how, 2), m, dtype=torch.long)
        for o in range(n_ov):
            for h in range(n_how):
                for f in (0, 1):
                    col = int(mix_category(o, h, bool(f)))
                    table[o, h, f] = col if 0 <= col < m else m
        self.table = table.to(device)
        self.counts = torch.zeros((self.num_entries + 1) * self._cols, dtype=torch.long, device=device)
        self.counts_all = torch.zeros_like(self.counts)
        self.tainted = torch.zeros(self.num_entries + 1, dtype=torch.long, device=device)
        self.quota = None        # (n,) long: bouts of each env that count this round (set_quota); None = all
        self.bouts = None        # (n,) long: bouts each env ended since set_quota
        self.active_env = None   # (n,) bool: envs whose entry this round counts (finished() waits for them)
        self._torch = torch

    def zero(self) -> None:
        self.counts.zero_()
        self.counts_all.zero_()
        self.tainted.zero_()
        if self.bouts is not None:
            self.bouts.zero_()

    def set_quota(self, entry, bouts_per_entry: int, active: Iterable[int]) -> List[int]:
        """From now on count only the first K_e bouts of each env (class docstring); `entry` (n,) = st.bench_entry,
        `active` = the entries this round counts. Returns K_e per entry (0 for an entry no env fights). Host side,
        once per round, outside inference mode (it allocates)."""
        torch = self._torch
        e = entry.long().to(self.counts.device)
        valid = (e >= 0) & (e < self.num_entries)
        per = torch.bincount(e[valid], minlength=self.num_entries).cpu().tolist()
        k = [max(1, math.ceil(int(bouts_per_entry) / c)) if c > 0 else 0 for c in per]
        idx = e.clamp(0, self.num_entries - 1)
        k_t = torch.tensor(k, dtype=torch.long, device=e.device)
        self.quota = torch.where(valid, k_t[idx], torch.zeros_like(e))
        self.bouts = torch.zeros_like(self.quota)
        act = torch.zeros(self.num_entries, dtype=torch.bool, device=e.device)
        act[[int(a) for a in active]] = True
        self.active_env = valid & act[idx]
        return k

    def finished(self) -> bool:
        """Every env of every active entry has ended its quota of bouts (one host sync). False without set_quota."""
        if self.quota is None:
            return False
        return bool(((self.bouts >= self.quota) | ~self.active_env).all())

    def update(self, outcome, how, fallen, entry, first_bout, tainted) -> None:
        torch = self._torch
        n_ov, n_how = self.table.shape[0], self.table.shape[1]
        oc = outcome.long()
        e = entry.long()
        ended = (oc != C.OV_NONE) & (oc >= 0) & (oc < n_ov) & ~first_bout.bool() & (e >= 0) & (e < self.num_entries)
        if self.quota is not None:
            take = ended & (self.bouts < self.quota)    # this env's first K bouts only (class docstring)
            self.bouts.add_(ended.long())
        else:
            take = ended
        col = self.table[oc.clamp(0, n_ov - 1), how.long().clamp(0, n_how - 1), fallen.long().clamp(0, 1)]
        sink_row, sink_col = torch.full_like(e, self.num_entries), torch.full_like(col, self._cols - 1)
        for counts, mask in ((self.counts, take), (self.counts_all, ended)):
            row = torch.where(mask, e, sink_row)
            counts.index_add_(0, row * self._cols + torch.where(mask, col, sink_col), torch.ones_like(row))
        self.tainted.index_add_(0, torch.where(take, e, sink_row), (take & tainted.bool()).long())

    def matrix(self, every: bool = False) -> List[List[int]]:
        """(entries, mix columns) counts on the host (one sync), sink row and column dropped: the sample, or every
        ended bout (`every`, what the stats term's bench_snapshot counts)."""
        counts = self.counts_all if every else self.counts
        m = counts.view(self.num_entries + 1, self._cols)[: self.num_entries, : self._cols - 1]
        return m.cpu().tolist()

    def counted(self) -> List[int]:
        """Per entry: ended and not broken (the in-run bench's "counted", stats.py), on the host (one sync)."""
        rows = self.matrix()
        broken = self.mix_names.index("broken") if "broken" in self.mix_names else None
        return [sum(r) - (r[broken] if broken is not None else 0) for r in rows]

    def tainted_counts(self) -> List[int]:
        return self.tainted[: self.num_entries].cpu().tolist()


def wdlv_from_mix(row: Sequence[int], mix_names: Sequence[str]) -> Dict[str, int]:
    """W/D/L/void/broken of one entry from its mix counts (MIX_NAMES: win_*, loss_*, draw_*, void, broken)."""
    out = {"w": 0, "d": 0, "l": 0, "void": 0, "broken": 0}
    for name, k in zip(mix_names, row):
        key = ("w" if name.startswith("win") else "l" if name.startswith("loss") else "d" if name.startswith("draw")
               else name if name in ("void", "broken") else None)
        if key is not None:
            out[key] += int(k)
    return out


def entry_record(row: Sequence[int], mix_names: Sequence[str], tainted: int = 0) -> dict:
    """One bench.json entry from its mix counts: W/D/L/void/broken, n, score with the 90 % interval, win share, the
    mix (counts and shares of the ended bouts)."""
    wdlv = wdlv_from_mix(row, mix_names)
    rec = dict(wdlv)
    rec.update(entry_summary(wdlv["w"], wdlv["d"], wdlv["l"], wdlv["void"]))
    total = sum(int(k) for k in row)
    rec["ended"] = total
    rec["tainted"] = int(tainted)
    rec["mix"] = {name: int(k) for name, k in zip(mix_names, row)}
    rec["mix_share"] = {name: (int(k) / total if total else None) for name, k in zip(mix_names, row)}
    return rec


def bench_report(entries: Mapping[str, dict], meta: Mapping[str, object]) -> dict:
    """bench.json: the meta block, the entries, and the mean score with its lower bound."""
    mean, lb = mean_and_lb(entries)
    return {**dict(meta), "entries": dict(entries), "score_mean": mean, "score_lb": lb,
            "score_lb_z": C.BENCH_LB_Z, "ci_z": CI_Z}


def sweep_row(it: int, checkpoint: str, out: str, report: Mapping[str, object]) -> dict:
    """One eval_bench.jsonl row (plan 5.13): iteration, checkpoint, the eval dir, the mean and its bound, and each
    entry's W/D/L/void, n, score and win share."""
    keep = ("w", "d", "l", "void", "n", "score", "win", "na")
    ents = {name: {k: e[k] for k in keep if k in e} for name, e in dict(report.get("entries", {})).items()}
    return {"it": int(it), "checkpoint": str(checkpoint), "out": str(out), "score_mean": report.get("score_mean"),
            "score_lb": report.get("score_lb"), "complete": report.get("complete"), "entries": ents}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, allow_nan=False, default=str) + "\n")


def default_out(checkpoint: Optional[Path], scenario: str, init: bool) -> Path:
    suffix = f"_{scenario}" if scenario else ""
    if init or checkpoint is None:
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        return ROOT / "logs" / "rsl_rl" / C.V2_EXPERIMENT_NAME / f"eval_init_{stamp}{suffix}"
    it = checkpoint_iteration(checkpoint)
    return checkpoint.parent / f"eval_it{it if it is not None else checkpoint.stem}{suffix}"


def replay_env_spec(choice: str, num_envs: int) -> Optional[str]:
    """SUMO_V2_REPLAY_ENVS for --replay-envs: "all" -> "0-<n-1>", "none" -> None (recorder off), else the spec."""
    choice = str(choice).strip().lower()
    if choice == "none":
        return None
    if choice == "all":
        return f"0-{int(num_envs) - 1}"
    return choice


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", default="", help="a v2 run's model_N.pt (league restored from pool/)")
    src.add_argument("--init", action="store_true", help="the VelStand init (no checkpoint), e.g. G2b")
    src.add_argument("--sweep", default="", help="a v2 run dir: every model_N.pt with N %% --every == 0")
    p.add_argument("--every", type=int, default=C.EVAL_EVERY, help="sweep: checkpoint spacing (default 100)")
    p.add_argument("--bouts-per-entry", type=int, default=C.EVAL_BOUTS_PER_ENTRY)
    p.add_argument("--scenario", default="", choices=("",) + tuple(C.SCENARIO_LABELS),
                   help="pin every env (bench envs included) to this start scenario (opp_edge: the training-only "
                        "edge start; its radii and still share follow the SUMO_V2_X_OEDGE_* switches)")
    p.add_argument("--entries", default="", help="tag:it[,tag:it...] in place of the learned bench slots")
    p.add_argument("--seed", type=int, default=C.EVAL_SEED)
    p.add_argument("--out", default="", help="output dir (default <run>/eval_itN[_scenario]; sweep: per checkpoint)")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--replay-envs", default="", help="all | none | an id spec such as 0-15 (default: all; sweep 0-15)")
    p.add_argument("--device", default="", help="cuda:0 (default when CUDA is visible) or cpu")
    p.add_argument("--force-gpu", action="store_true", help="skip the GPU budget refusal")
    p.add_argument("--redo", action="store_true", help="sweep: evaluate checkpoints that already have bench.json")
    p.add_argument("--overwrite", action="store_true", help="reuse a non-empty --out (its replay files are replaced)")
    args = p.parse_args(argv)
    if args.bouts_per_entry < 1 or args.num_envs < len(C.BENCH_ENTRIES) or args.every < 1:
        p.error("--bouts-per-entry >= 1, --num-envs >= 8 and --every >= 1 are required")
    if args.sweep and args.out:
        p.error("--out names one eval; the sweep writes <run>/eval_itN per checkpoint")
    if not args.replay_envs:
        args.replay_envs = SWEEP_REPLAY_ENVS if args.sweep else "all"
    return args


# === The mjlab part (server) =========================================================================================


OWN_REPLAY_FILES = ("index.json", "meta.json", "model.mjb.gz")


def _clear_out(out: Path, overwrite: bool) -> None:
    """Refuse a non-empty out dir unless `overwrite`; with it, delete only what this script writes there (bench.json
    and the replay format's files), so old bouts never mix with new ones in one index."""
    if not out.exists() or not any(out.iterdir()):
        return
    if not overwrite:
        raise SystemExit(f"[eval_v2] {out} is not empty: pass --overwrite or another --out")
    replay = out / C.REPLAY_DIRNAME
    files = [out / "bench.json"]
    if replay.is_dir():
        files += list(replay.glob("b*.npz")) + [replay / name for name in OWN_REPLAY_FILES]
    for f in files:
        if f.is_file():
            f.unlink()


def _set_env(args, out: Path) -> None:
    os.environ[C.ENV_BENCH] = "all"
    os.environ[C.ENV_EVAL] = "1"
    spec = replay_env_spec(args.replay_envs, args.num_envs)
    if spec is None:
        os.environ[C.ENV_RECORDER] = "off"
        os.environ.pop(C.ENV_REPLAY_DIR, None)
        os.environ.pop(C.ENV_REPLAY_ENVS, None)
    else:
        os.environ[C.ENV_RECORDER] = "on"
        os.environ[C.ENV_REPLAY_DIR] = str(out / C.REPLAY_DIRNAME)
        os.environ[C.ENV_REPLAY_ENVS] = spec
    if args.scenario:
        os.environ[C.ENV_SCENARIO] = args.scenario
    else:
        os.environ.pop(C.ENV_SCENARIO, None)


def _device(args) -> str:
    if args.device:
        return args.device
    import torch

    return "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" and torch.cuda.is_available() else "cpu"


def _gpu_ok(device: str, num_envs: int, force: bool) -> bool:
    if not device.startswith("cuda"):
        return True
    import importlib.util

    spec = importlib.util.spec_from_file_location("duck_sumo_v1_smoke", HERE_ROOT / "scripts" / "smoke.py")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)   # v1 smoke.py: stdlib + duck_sumo.constants at import (frozen file, import only)
    return v1.gpu_budget(v1.Report(), GPU_GB_BASE + GPU_GB_PER_ENV * num_envs, force)


def _make_tally_term():
    """The eval-only termination term (module docstring step 2), defined here so the laptop never imports mjlab."""
    import torch
    from mjlab.managers import ManagerTermBase

    from duck_sumo.v2.state import sumo_state_v2
    from duck_sumo.v2.stats import MIX_NAMES, mix_category

    class EvalTally(ManagerTermBase):
        """Counts ended bouts per bench entry at termination time (before the reset clears the labels)."""

        def __init__(self, cfg, env):
            self._st = sumo_state_v2(env)   # first (plan section 3)
            super().__init__(env)
            self.core = BenchTally(len(C.BENCH_ENTRIES), env.device, mix_category, MIX_NAMES)
            self._never = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            env._sumo_eval_tally = self

        def __call__(self, env) -> torch.Tensor:
            st = self._st
            self.core.update(st.outcome_v2, st.exit_how, st.exit_fallen, st.bench_entry, st.first_bout, st.tainted)
            return self._never

        def reset(self, env_ids=None) -> None:
            del env_ids

    return EvalTally


def _with_tally(cfg, term_cls) -> None:
    from mjlab.managers import TerminationTermCfg

    terms = {}
    for key, term in cfg.terminations.items():
        terms[key] = term
        if key == "sumo_stats":
            terms["eval_tally"] = TerminationTermCfg(func=term_cls, time_out=False)
    if "eval_tally" not in terms:
        terms["eval_tally"] = TerminationTermCfg(func=term_cls, time_out=False)
    cfg.terminations = terms


def _link_model(src_dir: Path, dst_dir: Path) -> None:
    src, dst = src_dir / "model.mjb.gz", dst_dir / "model.mjb.gz"
    if not src.is_file() or dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class Evaluator:
    """One env, one runner: evaluate the init or any number of checkpoints into their out dirs."""

    def __init__(self, args, first_out: Path):
        import mjlab.tasks  # noqa: F401  load order (WP0)
        import torch
        from dataclasses import asdict

        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper

        from duck_sumo.v2 import tasks
        from duck_sumo.v2.env import V2_RL_CFG, make_sumo_v2_env_cfg
        from duck_sumo.v2.runner import SumoRunnerV2
        from duck_sumo.v2.stats import MIX_NAMES

        self.args = args
        self.torch = torch
        self.device = _device(args)
        self.mix_names = MIX_NAMES
        tasks.register()   # the v2 ids, for anyone looking (the cfg below is built directly with the env vars set)
        cfg = make_sumo_v2_env_cfg(play=True)
        cfg.scene.num_envs = int(args.num_envs)
        cfg.seed = int(args.seed)
        _with_tally(cfg, _make_tally_term())
        t0 = time.time()
        self.env = ManagerBasedRlEnv(cfg=cfg, device=self.device)
        self.vec = RslRlVecEnvWrapper(self.env)
        self.runner = SumoRunnerV2(self.vec, asdict(V2_RL_CFG), log_dir=None, device=self.device)
        print(f"[eval_v2] env {args.num_envs} envs on {self.device} built in {time.time() - t0:.0f} s", flush=True)
        self.tally = self.env._sumo_eval_tally.core
        self.quota: List[int] = [0] * len(C.BENCH_ENTRIES)   # each env's counted bouts per entry, this round
        self.rec = getattr(self.env, "_sumo_replay", None)
        self.first_replay = first_out / C.REPLAY_DIRNAME
        self.opponent = self.env.action_manager.get_term("opponent")

    # --- per evaluation -----------------------------------------------------------------------------------------

    def _point_replay(self, out: Path, expected_bouts: int) -> None:
        """Send the recorder's bouts to <out>/replay. The first eval's dir was prepared at construction
        (SUMO_V2_REPLAY_DIR: model + meta); a later one gets meta.json and a link to the first model file. The rows
        of the previous eval are flushed into its own dir first; its open bouts are dropped at the next reset."""
        if self.rec is None:
            return
        self.rec.flush()
        replay = (out / C.REPLAY_DIRNAME).resolve()
        current = Path(self.rec.out_dir).resolve() if self.rec.out_dir is not None else None
        if replay != current:
            self.rec.prepare_dir(replay, write_model=False)
            _link_model(self.first_replay, replay)
        # no bout-count cap: the fast entries' envs keep fighting until the slowest entry's envs finish, so the
        # bouts written are not bounded by bouts_per_entry; REPLAY_MAX_MB still applies (_replay_accounting)
        del expected_bouts
        self.rec.keep = EVAL_REPLAY_KEEP

    def _replay_accounting(self, out: Path, written0: int) -> dict:
        """bench.json's replay numbers: the bouts this eval wrote and how many of them the REPLAY_MAX_MB cap dropped
        from the index (a warning when any)."""
        from duck_sumo.v2 import replay_format as rf

        written = int(self.rec.bouts_written) - int(written0)
        listed = len(rf.read_index(out / C.REPLAY_DIRNAME))
        dropped = max(written - listed, 0)
        if dropped:
            print(f"[WARN] eval replay: {dropped} of {written} bouts dropped by the {C.REPLAY_MAX_MB} MB cap "
                  f"(REPLAY_MAX_MB); bench.json still counts them", flush=True)
        return {"replay_bouts": written, "replay_dropped": dropped}

    def _load_round(self, members: Sequence[dict]) -> Dict[int, dict]:
        """Load the round's checkpoints into the learned bench slots; returns entry index -> member (with "error"
        when it did not load)."""
        from duck_sumo.v2.archive import BadCheckpoint, read_actor_state

        out = {}
        for entry, member in zip(LEARNED_ENTRIES, members):
            slot = C.BENCH_ENTRIES[entry][2]
            m = dict(member)
            try:
                state = read_actor_state(m["path"])
                self.opponent.pool.load_actor_state(slot, state, m["it"], m["name"], C.GROUP_BENCH,
                                                    {"kind": "ckpt", "path": m["path"], "tag": m["tag"],
                                                     "it": m["it"]})
            except (BadCheckpoint, ValueError, OSError) as e:
                m["error"] = f"{type(e).__name__}: {e}"
                print(f"[eval_v2] entry {m['name']}: not loaded ({m['error']}): n/a", flush=True)
            out[entry] = m
        return out

    def _run_round(self, active: Sequence[int], seed: int, label: str) -> Tuple[int, bool]:
        torch = self.torch
        self.env.seed(int(seed))   # mjlab: python, numpy, torch (and warp) RNGs; every round starts the same way
        torch.manual_seed(int(seed))
        self.tally.zero()
        stats = getattr(self.env, "_sumo_stats", None)
        if stats is not None:
            stats.bench_snapshot(clear=True)
        # inside inference mode: after a round of inference-mode steps, mjlab's actuator delay buffers are inference
        # tensors, and an env.reset() outside it would write them in place (RuntimeError)
        with torch.inference_mode():
            obs, _ = self.vec.reset()
        # every env starts a fresh bout here; each counts its first K bouts (BenchTally docstring: no length bias)
        self.quota = self.tally.set_quota(self.env._sumo.bench_entry, self.args.bouts_per_entry, active)
        policy = self.runner.get_inference_policy(self.device)
        cap = step_cap(self.args.num_envs, self.args.bouts_per_entry, active)
        steps, done = 0, False
        t0 = time.time()
        with torch.inference_mode():
            while steps < cap:
                actions = policy(obs)
                obs, _, _, _ = self.vec.step(actions)
                steps += 1
                if steps % CHECK_EVERY_STEPS == 0 and self.tally.finished():
                    done = True
                    break
        counted = self.tally.counted()
        print(f"[eval_v2] {label}: {steps} steps ({steps * C.CTRL_DT:.0f} s sim) in {time.time() - t0:.0f} s, "
              f"counted {[counted[e] for e in active]} (each env's first {[self.quota[e] for e in active]} bouts; "
              f"need {self.args.bouts_per_entry} per entry){'' if done else ' -- STEP CAP HIT'}", flush=True)
        return steps, done

    def evaluate(self, checkpoint: Optional[Path], out: Path, entries: Sequence[dict]) -> dict:
        args = self.args
        it = checkpoint_iteration(checkpoint) if checkpoint is not None else 0
        if checkpoint is not None:
            self.runner.load(str(checkpoint))
        rounds = plan_rounds(entries)
        expected = sum(len(r) or len(C.BENCH_ENTRIES) for r in rounds) * args.bouts_per_entry * 2
        self._point_replay(out, expected)
        written0 = self.rec.bouts_written if self.rec is not None else 0
        if self.rec is not None:
            self.rec.fixed_iteration = int(it or 0)
        available = list(self.opponent.bench_available())
        results: Dict[str, dict] = {}
        steps_total, complete, t0 = 0, True, time.time()
        for r, members in enumerate(rounds):
            loaded = self._load_round(members) if members else {}
            if members:
                active = ([e for e in range(len(C.BENCH_ENTRIES)) if e not in LEARNED_ENTRIES] if r == 0 else [])
                active += [e for e, m in loaded.items() if "error" not in m]
            else:
                active = [e for e, ok in enumerate(available) if ok]
            steps, done = self._run_round(active, args.seed, f"round {r + 1}/{len(rounds)}")
            steps_total += steps
            complete = complete and done
            matrix, tainted = self.tally.matrix(), self.tally.tainted_counts()
            matrix_all = self.tally.matrix(every=True)
            stats = getattr(self.env, "_sumo_stats", None)
            snapshot = stats.bench_snapshot(clear=True) if stats is not None else {}
            for e, (name, style, slot) in enumerate(C.BENCH_ENTRIES):
                member = loaded.get(e)
                if members and e in LEARNED_ENTRIES and member is None:
                    continue                      # a learned slot this round left unused
                if members and r > 0 and e not in LEARNED_ENTRIES:
                    continue                      # scripted entries are counted in round 0 only
                key = member["name"] if member is not None else name
                rec = entry_record(matrix[e], self.mix_names, tainted[e])
                rec.update(bouts_per_env=self.quota[e], ended_all=sum(matrix_all[e]))
                rec.update(entry=e, bench_name=name, style=C.STYLE_NAMES[style], slot=slot, round=r + 1,
                           opponent=(member["name"] if member is not None else
                                     f"{C.VELSTAND_NAME}/{C.STYLE_NAMES[style]}" if style != C.STYLE_LEARNED
                                     else name))
                if member is not None:
                    rec.update(checkpoint=member["path"], error=member.get("error"))
                if (member is not None and "error" in member) or (member is None and not available[e]):
                    rec["na"] = True
                snap = snapshot.get(name) if isinstance(snapshot, Mapping) else None
                if snap:   # the stats term counts every ended bout: compare with the tally's full count
                    every = wdlv_from_mix(matrix_all[e], self.mix_names)
                    rec["stats_check"] = all(int(snap.get(k) or 0) == every[k] for k in ("w", "d", "l", "void"))
                results[key] = rec
        meta = {"checkpoint": str(checkpoint) if checkpoint is not None else None, "iteration": it,
                "init": checkpoint is None, "seed": args.seed, "scenario": args.scenario or None,
                "num_envs": args.num_envs, "bouts_per_entry": args.bouts_per_entry, "rounds": len(rounds),
                "steps": steps_total, "sim_s": steps_total * C.CTRL_DT, "wall_s": round(time.time() - t0, 1),
                "complete": complete, "device": self.device, "replay_envs": args.replay_envs,
                "replay": str(out / C.REPLAY_DIRNAME) if self.rec is not None else None,
                "entries_spec": args.entries or None,
                "sample": "each env's first ceil(bouts_per_entry / envs per entry) bouts after the round's reset"}
        if self.rec is not None:
            self.rec.flush()
            meta.update(self._replay_accounting(out, written0))
        report = bench_report(results, meta)
        write_json(out / "bench.json", report)
        mean = report["score_mean"]
        print(f"[eval_v2] {out / 'bench.json'}: mean score "
              f"{'n/a' if mean is None else f'{mean:.3f}'} (lb {report['score_lb']}), complete {complete}", flush=True)
        for name, e in results.items():
            score = "-" if e["score"] is None else f"{e['score']:.3f}"
            print(f"  {name:>14}: W {e['w']} D {e['d']} L {e['l']} void {e['void']} broken {e['broken']}  score "
                  f"{score}{' (n/a)' if e.get('na') else ''}", flush=True)
        return report

    def close(self) -> None:
        self.env.close()   # the recorder's close() flushes its last rows (replay.py)


def run_eval(args) -> int:
    run_dir = Path(args.sweep).expanduser().resolve() if args.sweep else None
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if checkpoint is not None and not checkpoint.is_file():
        raise SystemExit(f"[eval_v2] no checkpoint {checkpoint}")
    if run_dir is not None:
        todo = sweep_checkpoints(run_dir, args.every)
        if not args.redo:
            todo = [(n, p) for n, p in todo if not (default_out(p, args.scenario, False) / "bench.json").is_file()]
        if not todo:
            print(f"[eval_v2] sweep {run_dir}: nothing to evaluate (every {args.every}; --redo re-evaluates)",
                  flush=True)
            return 0
        jobs = [(p, default_out(p, args.scenario, False)) for _, p in todo]
    else:
        out = Path(args.out).expanduser().resolve() if args.out else default_out(checkpoint, args.scenario, args.init)
        jobs = [(checkpoint, out)]
    for _, out in jobs:
        _clear_out(out, args.overwrite or run_dir is not None)   # sweep dirs only ever hold this script's files
    _set_env(args, jobs[0][1])
    from duck_sumo.v2.archive import archive_roots

    self_dir = (checkpoint.parent if checkpoint is not None else run_dir)
    self_files = (self_checkpoints(self_dir, checkpoint_iteration(checkpoint) if checkpoint is not None else None)
                  if self_dir is not None and "self:" in (args.entries or "") else None)
    entries = parse_entries(args.entries, archive_roots(), self_dir, self_files)
    device = _device(args)
    if not _gpu_ok(device, args.num_envs, args.force_gpu):
        return 2
    ev = Evaluator(args, jobs[0][1])
    try:
        for ckpt, out in jobs:
            report = ev.evaluate(ckpt, out, entries)
            if run_dir is not None:
                append_jsonl(run_dir / C.EVAL_BENCH_LOG, sweep_row(checkpoint_iteration(ckpt), str(ckpt), str(out),
                                                                   report))
    finally:
        ev.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    check_root("eval_v2")
    args = parse_args(argv)
    return run_eval(args)


if __name__ == "__main__":
    sys.exit(main())
