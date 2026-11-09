"""The league's archive: every past fighter the history group can draw from (plan 5.8, `ArchiveIndex`).

The history group (spec section 4: "random checkpoints from all of R3/R4, aware1, and this run's own past;
redrawn every 50 its, spread so early and late eras both appear") fills one bank of 10 league slots from the
`model_N.pt` checkpoints of the R3, R4 and aware1 runs (the v1 tree, absolute paths: V1_LOGS) and of this run's
own directory. `SumoOpponentActionV2.rotate_history` (the only owner of archive results, plan 5.9) asks
`ArchiveIndex.draw` for 10 entries at every save, loads them with `read_actor_state`, and records the decayed
W/D/L each retired member earned with `record`.

A draw is stratified three ways:
- per tag, its HISTORY_QUOTA share (r3 1, r4 3, aware1 3, self 3). A tag with too few eligible files gives its
  deficit to the other tags, highest quota first (so the self quota goes to r4/aware1 until this run has
  checkpoints older than SELF_EXCLUDE_NEWEST_ITERS);
- per era bin (ERA_EDGES; this run's own files in thirds of their range): one member per bin, the first and last
  bin always in when a tag draws two or more, so early and late eras both appear;
- within a bin, by archive-level PFSP on the recorded results: the smooth-prior formula of league.pfsp_weights
  (w_hat = (W + D/2 + a/2) / (N + a), weight = max((1 - w_hat)^power, floor)), so an unseen entry has w_hat 0.5.
A draw is deterministic given the seed, the iteration, the files on disk and the recorded results.

Eligible files: `model_N.pt` with N >= HISTORY_MIN_IT (model_0 is VelStand / an init copy or a walker, never a
fighter), and for this run only N <= current_it - SELF_EXCLUDE_NEWEST_ITERS (the newest 250 its are the recent
group's). A checkpoint `read_actor_state` cannot use (no actor, other hidden sizes such as brain checkpoints, an
input wider than the pool) is blacklisted with a warning and never drawn again; the same holds for a missing or
unreadable file (plan risk 20).

Pure throughout (no mjlab marker): stdlib and torch only, Python 3.9 safe (plan ground rule 6). The fit check is
the rule of duck_sumo/widen.py:68-72 (same depth, hidden and output sizes, input no wider than the pool),
written here against v2.constants so this module imports nothing else from duck_sumo. Checkpoints are read as
aware.py:81-83 reads them: `torch.load(map_location="cpu", weights_only=False)["actor_state_dict"]`, files our
own runners wrote.

Keys. Results and the blacklist are keyed by "tag:it" (ArchiveEntry.key), not by path, so a manifest restored in
another checkout (plan D5) still finds them; `record` maps a path back to its entry.

"self" is a lineage, not one directory. mjlab writes every launch, a resume included, into a new dated run dir
(mjlab train.py:184-189), so after `--agent.resume` this run's past is spread over several dirs: R1 (its
model_0..N), then R2 (the resume from N, model_N.. onwards), and so on. `ArchiveIndex.self_lineage` lists them
oldest first, each with `upto`, the last iteration of that dir that belongs to the run (the iteration the next dir
resumed from; None for the newest). A scan merges their model_N.pt (for an N in two dirs the newer dir's file
wins; files past a dir's `upto` are an abandoned branch and left out), then applies HISTORY_MIN_IT, the
SELF_EXCLUDE_NEWEST_ITERS cutoff and the era thirds over the merged range. The lineage is saved with the manifest
(`to_json`) and extended at each restore (`from_json(..., self_dir=run_dir, upto=N)`) and at each launch (setting
`self_dir`). Dirs are stored resolved (absolute), so a cwd-relative resume path never reaches a manifest.
"""

from __future__ import annotations

import os
import random
import re
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from duck_sumo.v2.constants import (
    ACT_DIM,
    AWARE1_RUN,
    ENV_ARCHIVE,
    ERA_EDGES,
    HIDDEN_DIMS,
    HISTORY_MIN_IT,
    HISTORY_QUOTA,
    PFSP_FLOOR,
    PFSP_POWER,
    PFSP_PRIOR_A,
    R3_RUN,
    R4_RUN,
    SELF_EXCLUDE_NEWEST_ITERS,
    V2_OBS_DIM,
)

SELF_TAG = "self"                       # this run's own checkpoints (ArchiveIndex.self_dir)
SELF_ERAS = 3                           # this run's files (and any tag without ERA_EDGES) in thirds of their range
LRU_SIZE = 128                          # actor states kept in memory by read_actor_state (about 0.8 MB each)
ARCHIVE_FORMAT_VERSION = 1
MODEL_FILE_FMT = "model_{it}.pt"
_MODEL_FILE = re.compile(r"model_(\d+)\.pt")
_MLP_WEIGHT = re.compile(r"mlp\.(\d+)\.weight")
_NORMALIZER_KEYS = ("obs_normalizer._mean", "obs_normalizer._std")


class BadCheckpoint(ValueError):
    """A checkpoint the league cannot load (missing, unreadable, no rsl_rl actor, or a network that does not fit the
    pool). `read_actor_state` blacklists its path before raising."""


# --- Roots and eras -----------------------------------------------------------------------------------------


def default_roots() -> Dict[str, Path]:
    """The archive runs (constants R3_RUN, R4_RUN, AWARE1_RUN in the v1 tree), tag -> run dir, user expanded."""
    return {"r3": Path(R3_RUN).expanduser(), "r4": Path(R4_RUN).expanduser(),
            "aware1": Path(AWARE1_RUN).expanduser()}


def archive_roots(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Path]:
    """The archive roots: ENV_ARCHIVE ("tag=run_dir" entries joined by os.pathsep) when set, else
    `default_roots()`. Read once, at the opponent term's __init__ (never at import). The tag "self" is reserved for
    this run's own directory."""
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_ARCHIVE, "").strip()
    if not raw:
        return default_roots()
    roots: Dict[str, Path] = {}
    for item in raw.split(os.pathsep):
        item = item.strip()
        if not item:
            continue
        tag, sep, path = item.partition("=")
        tag, path = tag.strip(), path.strip()
        if not sep or not tag or not path:
            raise ValueError(f"{ENV_ARCHIVE}: entries are 'tag=run_dir' joined by {os.pathsep!r}, got {item!r}")
        if tag == SELF_TAG:
            raise ValueError(f"{ENV_ARCHIVE}: the tag {SELF_TAG!r} is reserved for this run's own checkpoints")
        roots[tag] = Path(path).expanduser()
    return roots


Lineage = List[Tuple[Path, Optional[int]]]   # (run dir, upto), oldest first (module docstring)


def _resolved(path) -> Path:
    return Path(path).expanduser().resolve()


def extend_lineage(lineage: Sequence[Tuple[Path, Optional[int]]], run_dir, upto: Optional[int] = None) -> Lineage:
    """`lineage` with `run_dir` (resolved) as its newest dir, capped at `upto` (None: uncapped). An earlier
    occurrence of the same dir is dropped; an earlier dir without a cap gets `upto` as its cap (the run continued
    from there, so its files past `upto` are another branch)."""
    new = _resolved(run_dir)
    out: Lineage = []
    for d, u in lineage:
        d = Path(d)
        if d == new:
            continue
        out.append((d, upto if u is None and upto is not None else u))
    out.append((new, None if upto is None else int(upto)))
    return out


def lineage_files(lineage: Sequence[Tuple[Path, Optional[int]]]) -> List[Tuple[int, Path]]:
    """(N, path) of every model_N.pt of a self lineage, merged by N (a newer dir's file wins; a dir's files past
    its `upto` are left out), sorted by N."""
    by_it: Dict[int, Path] = {}
    for d, upto in lineage:
        for it, path in model_iters(d):
            if upto is None or it <= int(upto):
                by_it[it] = path
    return sorted(by_it.items())


def lineage_from_json(d: Mapping) -> Lineage:
    """The saved lineage of a to_json dict: "self_lineage" [[dir, upto], ...], else the older "self_dir" alone."""
    rows = d.get("self_lineage")
    if rows is None:
        return [(Path(d["self_dir"]), None)] if d.get("self_dir") else []
    return [(Path(r[0]), None if r[1] is None else int(r[1])) for r in rows]


def model_iters(run_dir: Optional[Path]) -> List[Tuple[int, Path]]:
    """(N, path) of every model_N.pt directly in `run_dir`, sorted by N; [] when the directory is missing."""
    if run_dir is None:
        return []
    run_dir = Path(run_dir).expanduser()
    if not run_dir.is_dir():
        return []
    found = []
    for path in run_dir.iterdir():
        m = _MODEL_FILE.fullmatch(path.name)
        if m and path.is_file():
            found.append((int(m.group(1)), path))
    return sorted(found, key=lambda f: f[0])


def num_eras(tag: str, edges: Mapping[str, Sequence[int]] = ERA_EDGES) -> int:
    """How many era bins `tag` has: len(edges) - 1 for a tag with ERA_EDGES, SELF_ERAS otherwise."""
    return max(1, len(edges[tag]) - 1) if tag in edges else SELF_ERAS


def era_of(tag: str, it: int, edges: Mapping[str, Sequence[int]] = ERA_EDGES,
           self_range: Optional[Tuple[int, int]] = None) -> int:
    """The era bin of checkpoint `it` of `tag`, 0-based.

    A tag in `edges` (r3, r4, aware1): bins [e0, e1), [e1, e2), ...; an `it` below the first edge is era 0 and
    one at or past the last edge the last era. Any other tag (this run's "self"): thirds of `self_range` = (lowest,
    highest) eligible iteration, 0 without a range or with a single file."""
    if tag in edges:
        e = tuple(edges[tag])
        bins = max(1, len(e) - 1)
        return min(max(bisect_right(e, it) - 1, 0), bins - 1)
    if self_range is None:
        return 0
    lo, hi = self_range
    if hi <= lo:
        return 0
    return min(max(int(SELF_ERAS * (it - lo) / (hi - lo + 1)), 0), SELF_ERAS - 1)


def pfsp_weight(w: float, d: float, l: float, power: float = PFSP_POWER, floor: float = PFSP_FLOOR,
                a: float = PFSP_PRIOR_A) -> float:
    """The archive-level PFSP weight of one entry from its recorded results (the learner's W/D/L against it): the
    scalar form of duck_sumo.v2.league.pfsp_weights, w_hat = (W + D/2 + a/2) / (N + a) (unseen: 0.5),
    weight = max((1 - w_hat)^power, floor)."""
    n = w + d + l
    w_hat = (w + 0.5 * d + 0.5 * a) / (n + a)
    return max(max(1.0 - w_hat, 0.0) ** power, floor)


# --- Reading checkpoints --------------------------------------------------------------------------------------

_CACHE: "OrderedDict[Tuple[str, int, int], Dict[str, torch.Tensor]]" = OrderedDict()
_BAD: Dict[str, str] = {}      # resolved path -> reason (process-wide blacklist)


def actor_dims(state: Mapping[str, torch.Tensor]) -> Tuple[int, ...]:
    """(input, hidden..., output) of an rsl_rl MLPModel actor_state_dict, from mlp.{0,2,4,6}.weight. A BadCheckpoint
    when there is no MLP, a bias is missing or the layers do not chain."""
    idx = sorted(int(m.group(1)) for m in (_MLP_WEIGHT.fullmatch(k) for k in state) if m)
    if not idx:
        raise BadCheckpoint(f"no mlp.N.weight in the actor state ({sorted(state)[:6]}...): not an rsl_rl MLPModel")
    shapes = []
    for i in idx:
        weight, bias = state[f"mlp.{i}.weight"], state.get(f"mlp.{i}.bias")
        if weight.dim() != 2 or bias is None or tuple(bias.shape) != (weight.shape[0],):
            raise BadCheckpoint(f"mlp.{i}: weight {tuple(weight.shape)}, bias "
                                f"{None if bias is None else tuple(bias.shape)}")
        shapes.append(tuple(weight.shape))
    for prev, cur in zip(shapes[:-1], shapes[1:]):
        if cur[1] != prev[0]:
            raise BadCheckpoint(f"mlp layers {shapes} do not chain")
    return (shapes[0][1],) + tuple(s[0] for s in shapes)


def fits_pool(dims: Sequence[int], width: int = V2_OBS_DIM) -> bool:
    """Whether a network of layer sizes `dims` fits a league slot by widening its input (duck_sumo/widen.py:68-72):
    the pool's depth, hidden sizes and output, and an input no wider than `width`."""
    dims = tuple(int(d) for d in dims)
    return len(dims) == len(HIDDEN_DIMS) + 2 and dims[1:] == (*HIDDEN_DIMS, ACT_DIM) and 0 < dims[0] <= width


def check_actor_state(state: Mapping[str, torch.Tensor], width: int = V2_OBS_DIM) -> Tuple[int, ...]:
    """The actor's dims after checking that the league pool can run it (fits_pool) and that its normalizer, when
    present, has one statistic per input. BadCheckpoint otherwise."""
    dims = actor_dims(state)
    if not fits_pool(dims, width):
        raise BadCheckpoint(f"actor layers {dims} do not fit a league slot ({width} inputs at most, hidden "
                            f"{HIDDEN_DIMS}, {ACT_DIM} outputs)")
    for key in _NORMALIZER_KEYS:
        if key in state and state[key].numel() != dims[0]:
            raise BadCheckpoint(f"{key} has {state[key].numel()} values for a {dims[0]}-input actor")
    return dims


def blacklisted() -> Dict[str, str]:
    """The process-wide blacklist (resolved path -> reason), a copy."""
    return dict(_BAD)


def clear_cache(blacklist: bool = False) -> None:
    """Empty the actor-state cache (and the process-wide blacklist with `blacklist=True`). Tests use it."""
    _CACHE.clear()
    if blacklist:
        _BAD.clear()


def _blacklist_path(path: str, reason: str) -> None:
    if path not in _BAD:
        _BAD[path] = reason
        print(f"[sumo_v2] archive: {path} blacklisted ({reason})", flush=True)


def read_actor_state(path) -> Dict[str, torch.Tensor]:
    """The `actor_state_dict` of the checkpoint at `path` (CPU tensors), checked against the league pool.

    torch.load(map_location="cpu", weights_only=False) as aware.py:81-83 (trusted files our runners wrote); only
    the actor's keys are kept, in an LRU of LRU_SIZE entries keyed by (path, mtime, size), so a re-saved checkpoint
    (a resume re-runs its start iteration) is read again. A file that is missing, unreadable, has no rsl_rl actor
    or does not fit the pool is blacklisted with a warning and raises BadCheckpoint, now and on every later call.
    The returned dict is a fresh dict over shared tensors: read them, never write into them."""
    resolved = str(Path(path).expanduser().resolve())
    if resolved in _BAD:
        raise BadCheckpoint(f"{resolved}: blacklisted ({_BAD[resolved]})")
    try:
        st = os.stat(resolved)
    except OSError as e:
        _blacklist_path(resolved, f"{type(e).__name__}: {e}")
        raise BadCheckpoint(f"{resolved}: {e}") from None
    key = (resolved, st.st_mtime_ns, st.st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return dict(cached)
    try:
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)
        state = checkpoint.get("actor_state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            raise BadCheckpoint("no actor_state_dict")
        state = {k: v.detach() for k, v in state.items() if isinstance(v, torch.Tensor)}
        check_actor_state(state)
    except Exception as e:  # noqa: BLE001 - any failure blacklists the file; the draw falls back to others
        reason = str(e) if isinstance(e, BadCheckpoint) else f"{type(e).__name__}: {e}"
        _blacklist_path(resolved, reason)
        raise BadCheckpoint(f"{resolved}: {reason}") from None
    _CACHE[key] = state
    while len(_CACHE) > LRU_SIZE:
        _CACHE.popitem(last=False)
    return dict(state)


# --- The index ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchiveEntry:
    """One drawable checkpoint: its file, the run tag, its iteration and its era bin."""

    path: str
    tag: str
    it: int
    era: int

    @property
    def key(self) -> str:
        """"tag:it", the key of its results and of the blacklist (path independent)."""
        return entry_key(self.tag, self.it)


def entry_key(tag: str, it: int) -> str:
    return f"{tag}:{int(it)}"


class ArchiveIndex:
    """The drawable checkpoints of `roots` (tag -> run dir) plus this run's own (tag "self": the `self_lineage` of
    run dirs, module docstring; the runner sets `self_dir` once the run directory exists, which extends it), with
    the results recorded against them.

    Host-side only: it runs at build time and at the runner's saves, never in the rollout."""

    def __init__(self, roots: Mapping[str, Path], self_dir: Optional[Path] = None, seed: int = 0):
        if SELF_TAG in roots:
            raise ValueError(f"the archive tag {SELF_TAG!r} is reserved for self_dir")
        self.roots: Dict[str, Path] = {tag: Path(p).expanduser() for tag, p in roots.items()}
        self.self_lineage: Lineage = [] if self_dir is None else extend_lineage([], self_dir)
        self.seed = int(seed)
        self.entries: Dict[str, List[ArchiveEntry]] = {}
        self.results: Dict[str, List[float]] = {}          # key -> [W, D, L] (learner's view, decayed sums)
        self.bad: Dict[str, str] = {}                      # key -> reason (persisted in to_json)
        self.last_draw: List[ArchiveEntry] = []

    # --- this run's lineage -----------------------------------------------------------------------------------

    @property
    def self_dir(self) -> Optional[Path]:
        """The newest dir of the self lineage (this launch's run dir), None before the runner sets one."""
        return self.self_lineage[-1][0] if self.self_lineage else None

    @self_dir.setter
    def self_dir(self, value: Optional[Path]) -> None:
        """A launch writing into `value` (the runner's learn(), or a restore without archive data): it becomes the
        newest, uncapped dir of the lineage; earlier dirs keep theirs. None clears the lineage."""
        self.self_lineage = [] if value is None else extend_lineage(self.self_lineage, value)

    # --- scanning ---------------------------------------------------------------------------------------------

    def scan(self, current_it: Optional[int] = None) -> None:
        """Re-list every root and the self lineage. Keeps model_N.pt with N >= HISTORY_MIN_IT; for self only N <=
        ref - SELF_EXCLUDE_NEWEST_ITERS, ref = `current_it` (the newest self file when None), over the lineage's
        merged files. Era bins: ERA_EDGES for the tags that have them, thirds of the eligible range for the others."""
        tagged: Dict[str, List[Tuple[int, Path]]] = {}
        for tag, root in self.roots.items():
            tagged[tag] = [(it, p) for it, p in model_iters(root) if it >= HISTORY_MIN_IT]
        own = [(it, p) for it, p in lineage_files(self.self_lineage) if it >= HISTORY_MIN_IT]
        if own:
            ref = int(current_it) if current_it is not None else own[-1][0]
            own = [(it, p) for it, p in own if it <= ref - SELF_EXCLUDE_NEWEST_ITERS]
        tagged[SELF_TAG] = own
        self.entries = {}
        for tag, files in tagged.items():
            span = (files[0][0], files[-1][0]) if files else None
            self.entries[tag] = [ArchiveEntry(str(p), tag, it, era_of(tag, it, self_range=span)) for it, p in files]

    def eligible(self, tag: str) -> List[ArchiveEntry]:
        """The scanned entries of `tag` that are not blacklisted (here or process-wide)."""
        out = []
        for e in self.entries.get(tag, []):
            if e.key in self.bad or str(Path(e.path).resolve()) in _BAD:
                continue
            out.append(e)
        return out

    def counts(self) -> Dict[str, int]:
        """Eligible entries per tag (after the last scan)."""
        return {tag: len(self.eligible(tag)) for tag in self.entries}

    # --- drawing ----------------------------------------------------------------------------------------------

    def draw(self, current_it: int, quota: Sequence[Tuple[str, int]] = HISTORY_QUOTA,
             k: int = 10) -> List[ArchiveEntry]:
        """Up to `k` distinct entries for a history bank (module docstring): a fresh scan, quotas with fallback,
        one member per era bin (first and last always when a tag draws two or more), PFSP within a bin.
        Deterministic given seed, `current_it`, the files and the recorded results."""
        self.scan(current_it)
        rng = random.Random(self.seed * 1_000_003 + int(current_it))
        pools = {tag: self.eligible(tag) for tag in self.entries}
        want = allocate_quota(quota, {tag: len(v) for tag, v in pools.items()}, k)
        out: List[ArchiveEntry] = []
        for tag, q in want.items():
            if q > 0:
                out.extend(self._draw_tag(pools[tag], q, rng))
        self.last_draw = list(out)
        return out

    def _draw_tag(self, pool: List[ArchiveEntry], q: int, rng: random.Random) -> List[ArchiveEntry]:
        by_era: Dict[int, List[ArchiveEntry]] = {}
        for e in pool:
            by_era.setdefault(e.era, []).append(e)
        eras = sorted(by_era)
        if not eras:
            return []
        if q >= len(eras):
            seq = list(eras)
            extra = list(eras)
            while len(seq) < q:
                rng.shuffle(extra)
                seq.extend(extra[: q - len(seq)])
        elif q == 1:
            seq = [rng.choice(eras)]
        else:
            seq = [eras[0], eras[-1]] + rng.sample(eras[1:-1], q - 2)
        chosen: List[ArchiveEntry] = []
        for era in seq:
            cands = [e for e in by_era[era] if e not in chosen] or [e for e in pool if e not in chosen]
            if not cands:
                break
            weights = [pfsp_weight(*self.results.get(e.key, (0.0, 0.0, 0.0))) for e in cands]
            chosen.append(rng.choices(cands, weights=weights, k=1)[0])
        return chosen

    # --- results and blacklist --------------------------------------------------------------------------------

    def key_of(self, path: str) -> Optional[str]:
        """The key of the scanned entry at `path`, None when no entry has it."""
        target = str(Path(path).expanduser().resolve())
        for entries in self.entries.values():
            for e in entries:
                if str(Path(e.path).resolve()) == target:
                    return e.key
        return None

    def record(self, path: str, w: float, d: float, l: float, tag: Optional[str] = None,
               it: Optional[int] = None) -> None:
        """Add the learner's (decayed) wins, draws and losses against the checkpoint at `path`. Called only by
        `SumoOpponentActionV2.rotate_history`, which passes the member's tag and iteration as well (the exact key
        even when the path is from another checkout); without them the path is looked up among the entries."""
        key = entry_key(tag, it) if tag is not None and it is not None else (self.key_of(path) or str(path))
        acc = self.results.setdefault(key, [0.0, 0.0, 0.0])
        acc[0] += float(w)
        acc[1] += float(d)
        acc[2] += float(l)

    def blacklist(self, entry: ArchiveEntry, reason: object = "") -> None:
        """Never draw `entry` again (persisted in to_json)."""
        if entry.key not in self.bad:
            self.bad[entry.key] = str(reason)
            print(f"[sumo_v2] archive: {entry.key} ({entry.path}) left out of future draws ({reason})", flush=True)

    # --- persistence ------------------------------------------------------------------------------------------

    def to_json(self) -> dict:
        """The recorded results, the blacklist and the self lineage (plain JSON); roots and self_dir for
        information only."""
        return {
            "version": ARCHIVE_FORMAT_VERSION,
            "seed": self.seed,
            "roots": {tag: str(p) for tag, p in self.roots.items()},
            "self_dir": None if self.self_dir is None else str(self.self_dir),
            "self_lineage": [[str(d), None if u is None else int(u)] for d, u in self.self_lineage],
            "results": {k: [float(x) for x in v] for k, v in sorted(self.results.items())},
            "blacklist": dict(sorted(self.bad.items())),
        }

    @classmethod
    def from_json(cls, d: Mapping, roots: Mapping[str, Path], self_dir: Optional[Path] = None,
                  upto: Optional[int] = None) -> "ArchiveIndex":
        """An index over THIS run's `roots`, with the results, blacklist and self lineage `d` (a to_json) holds; the
        lineage is extended with `self_dir` (the restored checkpoint's run dir) capped at `upto` (its iteration),
        so a resume or an eval sees the whole run, not only the dir the checkpoint sits in."""
        index = cls(roots, None, seed=int(d.get("seed", 0)))
        lineage = lineage_from_json(d)
        index.self_lineage = extend_lineage(lineage, self_dir, upto) if self_dir is not None else lineage
        index.results = {str(k): [float(x) for x in v] for k, v in dict(d.get("results", {})).items()}
        bad = d.get("blacklist", {})
        index.bad = {str(k): str(v) for k, v in (bad.items() if isinstance(bad, Mapping) else ((b, "") for b in bad))}
        return index


def allocate_quota(quota: Sequence[Tuple[str, int]], available: Mapping[str, int], k: int) -> Dict[str, int]:
    """How many entries each tag gives: its quota (in quota order) capped by what it has, until `k` are given;
    then the rest one at a time to the tags with spare entries, highest quota first and round robin within a quota
    (so a missing "self" share goes to r4 and aware1 before r3). Tags without a quota come last. Pure."""
    order = [tag for tag, _ in quota] + sorted(t for t in available if t not in dict(quota))
    q = dict(quota)
    want = {tag: 0 for tag in order}
    total = 0
    for tag in order:
        give = min(q.get(tag, 0), available.get(tag, 0), k - total)
        want[tag] = max(give, 0)
        total += want[tag]
    tiers = sorted({q.get(tag, 0) for tag in order}, reverse=True)
    for tier in tiers:
        members = [t for t in order if q.get(t, 0) == tier]
        while total < k:
            spare = [t for t in members if want[t] < available.get(t, 0)]
            if not spare:
                break
            for t in spare:
                if total >= k:
                    break
                want[t] += 1
                total += 1
    return want
