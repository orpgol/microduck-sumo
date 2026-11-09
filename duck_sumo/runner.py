"""SumoRunner: the tug's runner plus the self-play snapshot hook.

rsl_rl has no per-iteration callback; `save()` is the hook. It runs at every `it % save_interval == 0`
(iteration 0 included: the warm-started walker becomes the first snapshot) and once more after the
last iteration, outside the rollout's `torch.inference_mode()`, after that iteration's PPO update. Each
save pushes the learner's current actor into the opponent pool's ring and writes the whole pool next
to the checkpoint (pool first, then model_N.pt), so a resume, a viewer reload or a later league run
gets back the exact opponents.
mjlab takes the runner from the task registry (`runner_cls`), never from RL_CFG's class_name.

It reaches the opponent through `env.unwrapped.action_manager.get_term("opponent")` and imports only
constants from duck_sumo, so the runner never pulls the env modules in.

CONTRACT DEVIATION: none in names or signatures. Additions: selfplay_table.json also keeps a
`history` list (iteration and SelfPlay scores of every save of this run, for picking the best
checkpoint by anchor score); a failure writing that table is a warning, while a failure pushing or
saving the pool stops the run (self-play silently freezing is worse). `load()` of a checkpoint not
named model_N.pt restores the newest pool file. With multi-GPU training only rank 0 saves, so the other
ranks' pools would not evolve; sumo runs on one GPU.
"""

import json
import os
import re
from pathlib import Path

import torch
from mjlab_microduck.tasks import MicroduckOnPolicyRunner

from duck_sumo.constants import (
    ACTOR_FREEZE_ITERS,
    CRITIC_WARMUP_LR,
    LEARNING_RATE,
    MAX_ACTION_STD,
    POOL_DIRNAME,
    POOL_FILE_FMT,
    SELFPLAY_TABLE,
)

_CHECKPOINT = re.compile(r"model_(\d+)\.pt$")
_POOL_PREFIX, _POOL_SUFFIX = POOL_FILE_FMT.split("{it}")


def newest_pool_file(pool_dir: Path, max_it: int | None = None) -> Path | None:
    """The pool_it{M}.pt in `pool_dir` with the largest M (<= max_it when given), or None."""
    if not pool_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for path in pool_dir.iterdir():
        name = path.name
        if not (path.is_file() and name.startswith(_POOL_PREFIX) and name.endswith(_POOL_SUFFIX)):
            continue
        digits = name[len(_POOL_PREFIX) : len(name) - len(_POOL_SUFFIX)]
        if not digits.isdigit() or (max_it is not None and int(digits) > max_it):
            continue
        if best is None or int(digits) > best[0]:
            best = (int(digits), path)
    return None if best is None else best[1]


def _scalar(value) -> float | None:
    """A logged value as a float (0-dim or (n,) tensors are averaged), None if it is not a number."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean()) if value.numel() else None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


class SumoRunner(MicroduckOnPolicyRunner):
    """MicroduckOnPolicyRunner (checkpoint + <run>.onnx on each save) that also keeps the pool."""

    def _opponent(self):
        """The sumo opponent term, or None (with a warning) when this env has none."""
        try:
            term = self.env.unwrapped.action_manager.get_term("opponent")
        except KeyError:
            term = None
        if term is None or not hasattr(term, "push_snapshot"):
            if not getattr(self, "_warned_no_pool", False):
                print("[sumo] env has no sumo opponent term: SumoRunner keeps no pool", flush=True)
                self._warned_no_pool = True
            return None
        return term

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Learn as the tug does, except that PPO trains only the critic for the run's first
        ACTOR_FREEZE_ITERS iterations: the warm-started walker stays as it is until the fresh critic can
        rank its actions. In R1, one update at lr 1e-3 against the untrained critic tipped it over.
        Through the freeze the learning rate is held at CRITIC_WARMUP_LR (the frozen actor's KL is
        not exactly 0, so the adaptive schedule would climb to its 1e-2 cap, as in R2); the actor's
        first update starts from LEARNING_RATE. A resume past that point trains both from the start."""
        update, actor, schedule = self.alg.update, self.alg.actor, self.alg.schedule
        it = [int(self.current_learning_iteration)]
        # The action noise (std_type "scalar": the std itself), capped after every update.
        stds = [p for name, p in actor.named_parameters() if name.endswith("std_param")]

        def set_lr(lr: float) -> None:
            self.alg.learning_rate = lr
            for group in self.alg.optimizer.param_groups:
                group["lr"] = lr

        def warm_update():
            frozen = [p for p in actor.parameters() if p.requires_grad] if it[0] < ACTOR_FREEZE_ITERS else []
            if frozen:
                set_lr(CRITIC_WARMUP_LR)
                self.alg.schedule = "fixed"  # the adaptive one also moves the lr within an update
            for p in frozen:
                p.requires_grad_(False)
            try:
                return update()
            finally:
                for p in frozen:
                    p.requires_grad_(True)
                self.alg.schedule = schedule
                with torch.no_grad():
                    for p in stds:
                        p.clamp_(max=MAX_ACTION_STD)
                it[0] += 1
                if it[0] == ACTOR_FREEZE_ITERS:
                    set_lr(LEARNING_RATE)
                    print(f"[sumo] it {it[0]}: critic warmed up, the actor trains from now on (lr {LEARNING_RATE:g})",
                          flush=True)

        if it[0] < ACTOR_FREEZE_ITERS:
            print(f"[sumo] actor frozen until iteration {ACTOR_FREEZE_ITERS} (critic warm-up)", flush=True)
        print(f"[sumo] action std capped at {MAX_ACTION_STD}" if stds else
              "[WARN] no std_param in the actor: action std not capped", flush=True)
        self.alg.update = warm_update
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = update

    def save(self, path: str, infos=None) -> None:
        """Snapshot the learner into the pool and persist it, then checkpoint as the tug does.

        Writes <run>/pool/pool_it{N}.pt (every slot, anchors included) and <run>/selfplay_table.json
        BEFORE model_N.pt and <run>.onnx: a viewer polling the run for its newest model_*.pt (follow_play)
        must never find model_N.pt while pool_it{N}.pt is still missing, or `load()` would pair it with
        the previous pool until the next checkpoint. Pushing a snapshot only reads the actor, so the
        checkpoint and the ONNX are the same either way."""
        term = self._opponent()
        if term is not None:
            it = int(self.current_learning_iteration)
            run_dir = Path(path).parent
            slot = term.push_snapshot(self.alg.get_policy(), it)
            pool_file = run_dir / POOL_DIRNAME / POOL_FILE_FMT.format(it=it)
            term.save_pool(pool_file)
            try:
                self._write_table(run_dir, term, it, slot, Path(path).name, pool_file)
            except Exception as e:  # noqa: BLE001 - the table is a report; training goes on
                print(f"[WARN] {SELFPLAY_TABLE} not written (training continues): {e!r}", flush=True)
            print(f"[sumo] it {it}: learner -> pool slot {slot}; {pool_file.name}", flush=True)
        super().save(path, infos)

    def _write_table(self, run_dir: Path, term, it: int, slot: int, checkpoint: str, pool_file: Path) -> None:
        """The pool's slots and the last SelfPlay/* values the referee logged (extras["log"] holds them
        from the last reset until the next one), plus this run's history of them."""
        log = self.env.unwrapped.extras.get("log", {}) or {}
        selfplay = {k: v for k, v in ((k, _scalar(v)) for k, v in log.items() if k.startswith("SelfPlay/")) if v is not None}
        table_path = run_dir / SELFPLAY_TABLE
        history = []
        if table_path.is_file():
            try:
                history = list(json.loads(table_path.read_text()).get("history", []))
            except (OSError, ValueError):
                history = []
        history = [h for h in history if h.get("iteration") != it] + [{"iteration": it, "selfplay": selfplay}]
        _write_json(
            table_path,
            {
                "iteration": it,
                "checkpoint": checkpoint,
                "pool_file": f"{POOL_DIRNAME}/{pool_file.name}",
                "pushed_slot": slot,
                "pool": term.pool.table(),
                "selfplay": selfplay,
                "history": history,
            },
        )

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None) -> dict:
        """Load as the tug does (play.py and follow_play's reload call this signature), then restore the
        pool saved with that checkpoint: the newest <checkpoint dir>/pool/pool_it{M}.pt with M <= N of
        model_N.pt. None found: the build-time pool stays (warning)."""
        infos = super().load(path, load_cfg, strict, map_location)
        term = self._opponent()
        if term is None:
            return infos
        match = _CHECKPOINT.search(os.path.basename(path))
        max_it = int(match.group(1)) if match else None
        pool_dir = Path(path).parent / POOL_DIRNAME
        pool_file = newest_pool_file(pool_dir, max_it)
        if pool_file is None:
            print(f"[WARN] no pool file at or below iteration {max_it} in {pool_dir}: keeping the build-time pool", flush=True)
            return infos
        term.load_pool(pool_file)
        return infos
