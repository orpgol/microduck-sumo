"""Prints the canonical JSON of every v1 Duck Sumo config, or the md5 of every v1 file, to stdout.

The golden files under tests/v2/golden/ come from here (plans/sumo_v2_impl_plan.md sections 5.16 and 7). It
runs over ssh stdin, so nothing is written on the server, and reads the repo root from argv: read from stdin,
`__file__` is `<stdin>` and `python -I` drops the cwd from sys.path. The root is always the v1 tree:

    ssh microduck 'cd ~/Developer/microduck_sumo && source ~/miniconda3/etc/profile.d/conda.sh \\
        && conda activate duck-sumo && CUDA_VISIBLE_DEVICES= nice -n 19 python -I - ~/Developer/microduck_sumo' \\
        < scripts/dump_v1_golden.py > tests/v2/golden/v1_cfgs.json
    ssh microduck 'cd ~/Developer/microduck_sumo && python3 -I - ~/Developer/microduck_sumo --md5' \\
        < scripts/dump_v1_golden.py > tests/v2/golden/v1_md5.json

Modes:
  (default)    v1 cfgs: make_sumo_env_cfg / make_aware_env_cfg / make_brain_env_cfg (train and play), RL_CFG,
               AWARE_RL_CFG, BRAIN_RL_CFG, and every v1 task id's registry entry (env cfg, play cfg, RL cfg,
               runner class). Needs mjlab, mjlab_microduck and microduck_challenges (the duck-sumo env).
  --md5        md5 of duck_sumo/*.py, scripts/*.py, tests/*.py and INTERFACES.md (stdlib only).
  --import-v2  first import every duck_sumo/v2 module, call duck_sumo.v2.tasks.register() and build every v2
               cfg (make_sumo_v2_env_cfg(False/True) with the default and the non-default switches, V2_RL_CFG,
               make_getup_gate_cfg A/B/C; V2_BUILDS), THEN dump the v1 cfgs.
               tests/v2/test_v1_golden.py runs this in a subprocess and compares with v1_cfgs.json.

Canonical form. Dataclasses become {"__type__": "module:qualname", field: value, ...} in field order; dicts keep
their insertion order (term order is execution order, so the test compares ordered pairs); tuples, sets,
functions, classes, partials, enums, slices, paths, tensors and non-finite floats are tagged; any other object
is its type plus its attributes, and a repr is stripped of memory addresses, so two processes print the same
text for the same cfg. Every `SUMO_*` environment variable is removed before duck_sumo is imported: aware.py
and brain.py read theirs at import (aware.py:59-65, brain.py:89-93), env.py reads SUMO_POOL_DIR in play
(env.py:248), constants.py reads SUMO_ANCHOR_MINE_ONNX (constants.py:102), so the dump is the defaults' cfg.

Everything mjlab or the v1 tree prints while it builds goes to stderr (file descriptor 1 is pointed at 2 for
the whole run, C-level writes included); stdout carries only the JSON.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import json
import math
import os
import pkgutil
import re
import sys
import types
from pathlib import Path, PurePath

V1_GLOBS = ("duck_sumo/*.py", "scripts/*.py", "tests/*.py")
V1_EXTRA_FILES = ("INTERFACES.md",)  # frozen too (ground rule 1); README.md is not (WP9 appends a section)
V1_TASK_IDS = (
    "Mjlab-Sumo-MicroDuck",
    "Mjlab-Sumo-MicroDuck-Play",
    "Mjlab-Sumo-Aware-MicroDuck",
    "Mjlab-Sumo-Aware-MicroDuck-Play",
    "Mjlab-Sumo-Brain-MicroDuck",
    "Mjlab-Sumo-Brain-MicroDuck-Play",
)
ENV_PREFIX = "SUMO_"
# Every non-default cfg-build switch at once (duck_sumo.v2.constants ENV_*; spelled out because this file must run
# against the v1 tree, which has no v2 package): all-collisions, the 30/50 solver, prone spawns, interval pushes,
# no recorder, no head servo. Passed as make_sumo_v2_env_cfg(play, environ=...), never set in os.environ.
V2_SWITCHES = {"SUMO_V2_COLLISION": "allcollisions", "SUMO_V2_SOLVER": "30/50", "SUMO_V2_PRONE_PROB": "0.3",
               "SUMO_V2_PUSH_MPS": "0.5", "SUMO_V2_RECORDER": "off", "SUMO_V2_HEAD_SERVO": "off"}
GATE_VARIANTS = ("A", "B", "C")
# What --import-v2 builds before the v1 dump, in order (tests/v2/test_v1_golden.py and smoke_v2 s0 require all).
V2_BUILDS = ([f"make_sumo_v2_env_cfg({p})" for p in (False, True)]
             + [f"make_sumo_v2_env_cfg({p}, switches)" for p in (False, True)] + ["V2_RL_CFG"]
             + [f"make_getup_gate_cfg({v})" for v in GATE_VARIANTS])
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


# --- Repo root and md5 manifest (stdlib only) ---------------------------------------------------------


def repo_root(arg: str | None) -> Path:
    """The repo root: argv if given, else this file's parent's parent, else the cwd (stdin run)."""
    if arg:
        return Path(arg).expanduser().resolve()
    here = globals().get("__file__", "<stdin>")
    if here and not here.startswith("<"):
        return Path(here).resolve().parents[1]
    return Path.cwd()


def v1_files(root: Path) -> list[str]:
    """Repo-relative paths of every v1 file the manifest covers, sorted."""
    found = {str(p.relative_to(root)) for pattern in V1_GLOBS for p in root.glob(pattern) if p.is_file()}
    found.update(name for name in V1_EXTRA_FILES if (root / name).is_file())
    return sorted(found)


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def md5_manifest(root: Path) -> dict:
    return {
        "_meta": {"root": str(root), "globs": list(V1_GLOBS), "extra": list(V1_EXTRA_FILES)},
        "files": {rel: md5_of(root / rel) for rel in v1_files(root)},
    }


# --- Canonical form ---------------------------------------------------------------------------------------


def _qualname(obj) -> str:
    module = getattr(obj, "__module__", None) or "?"
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None) or type(obj).__name__
    return f"{module}:{name}"


def _float(x: float):
    if math.isfinite(x):
        return x
    return {"__float__": repr(x)}


def _key(k) -> str:
    """A JSON object key for a dict key: strings as they are, anything else as its canonical JSON."""
    if isinstance(k, str):
        return k
    return "__key__:" + json.dumps(canon(k), sort_keys=True)


def canon(obj, _stack: tuple = ()):
    """A JSON-ready canonical form of `obj` (see the module docstring). Cycles become {"__cycle__": type}."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):  # before int: IntEnum members are ints
        return {"__enum__": f"{_qualname(type(obj))}.{obj.name}"}
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return _float(float(obj))
    if isinstance(obj, complex):
        return {"__complex__": [_float(obj.real), _float(obj.imag)]}
    if isinstance(obj, bytes):
        return {"__bytes_md5__": hashlib.md5(obj).hexdigest()}
    if isinstance(obj, PurePath):
        return {"__path__": str(obj)}
    if isinstance(obj, slice):
        return {"__slice__": [canon(obj.start), canon(obj.stop), canon(obj.step)]}
    if isinstance(obj, range):
        return {"__range__": [obj.start, obj.stop, obj.step]}
    if isinstance(obj, types.ModuleType):
        return {"__module__": obj.__name__}
    if isinstance(obj, type):
        return {"__class__": _qualname(obj)}
    if isinstance(obj, functools.partial):
        return {"__partial__": canon(obj.func, _stack), "args": canon(obj.args, _stack),
                "keywords": canon(obj.keywords, _stack)}
    if isinstance(obj, (types.MethodType, types.BuiltinMethodType)) and getattr(obj, "__self__", None) is not None \
            and not isinstance(obj.__self__, types.ModuleType):
        owner = obj.__self__
        owner_name = _qualname(owner) if isinstance(owner, type) else _qualname(type(owner))
        return {"__method__": f"{owner_name}.{obj.__name__}"}
    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)) or inspect.isroutine(obj):
        return {"__func__": _qualname(obj)}

    # Containers and objects: guard against cycles by identity.
    if id(obj) in _stack:
        return {"__cycle__": _qualname(type(obj))}
    stack = _stack + (id(obj),)

    tensor = _tensor_like(obj)
    if tensor is not None:
        return tensor
    if isinstance(obj, dict):
        return {_key(k): canon(v, stack) for k, v in obj.items()}
    if isinstance(obj, list):
        return [canon(v, stack) for v in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):  # NamedTuple
            return {"__namedtuple__": _qualname(type(obj)),
                    **{name: canon(getattr(obj, name), stack) for name in obj._fields}}
        return {"__tuple__": [canon(v, stack) for v in obj]}
    if isinstance(obj, (set, frozenset)):
        items = [canon(v, stack) for v in obj]
        return {"__set__": sorted(items, key=lambda c: json.dumps(c, sort_keys=True))}
    if dataclasses.is_dataclass(obj):
        out = {"__type__": _qualname(type(obj))}
        names = []
        for f in dataclasses.fields(obj):
            names.append(f.name)
            out[f.name] = canon(getattr(obj, f.name, "__unset__"), stack)
        extra = {k: v for k, v in getattr(obj, "__dict__", {}).items() if k not in names}
        for k in sorted(extra):
            out["__attr__:" + k] = canon(extra[k], stack)
        return out
    attrs = getattr(obj, "__dict__", None)
    if attrs is None and hasattr(type(obj), "__slots__"):
        attrs = {s: getattr(obj, s) for s in _slots(type(obj)) if hasattr(obj, s)}
    if attrs:
        return {"__object__": _qualname(type(obj)), **{k: canon(attrs[k], stack) for k in sorted(attrs)}}
    return {"__repr__": _qualname(type(obj)), "repr": _ADDRESS.sub("", repr(obj))}


def _slots(cls) -> list[str]:
    names = []
    for klass in cls.__mro__:
        slots = klass.__dict__.get("__slots__", ())
        names.extend([slots] if isinstance(slots, str) else list(slots))
    return [n for n in names if n not in ("__dict__", "__weakref__")]


def _tensor_like(obj):
    """Torch tensors and numpy arrays as dtype, shape and values (None for anything else)."""
    kind = type(obj).__module__.split(".", 1)[0]
    if kind == "torch" and hasattr(obj, "detach") and hasattr(obj, "dtype"):
        t = obj.detach().cpu()
        return {"__tensor__": str(t.dtype), "shape": list(t.shape), "values": canon(t.tolist())}
    if kind == "numpy" and hasattr(obj, "dtype") and hasattr(obj, "tolist"):
        return {"__ndarray__": str(obj.dtype), "shape": list(getattr(obj, "shape", ())),
                "values": canon(obj.tolist())}
    return None


# --- What gets dumped ---------------------------------------------------------------------------------


def pop_sumo_env() -> list[str]:
    """Remove every SUMO_* variable (module docstring); return their names (never their values)."""
    names = sorted(k for k in os.environ if k.startswith(ENV_PREFIX))
    for k in names:
        del os.environ[k]
    return names


def import_v2(root: Path) -> dict:
    """Import every duck_sumo/v2 module, register v2 and build every v2 cfg (section 7 item 2). What it
    did is returned for the meta block; a missing module or function is skipped (the package may not
    have landed yet), anything else that fails raises."""
    done = {"modules": [], "registered": False, "built": []}
    v2_dir = root / "duck_sumo" / "v2"
    if not (v2_dir / "__init__.py").is_file():
        return done
    for info in sorted(pkgutil.iter_modules([str(v2_dir)]), key=lambda m: m.name):
        name = f"duck_sumo.v2.{info.name}"
        importlib.import_module(name)
        done["modules"].append(name)
    tasks = sys.modules.get("duck_sumo.v2.tasks")
    if tasks is not None and hasattr(tasks, "register"):
        tasks.register()
        done["registered"] = True
    env = sys.modules.get("duck_sumo.v2.env")
    if env is not None:
        if hasattr(env, "make_sumo_v2_env_cfg"):
            for play in (False, True):
                env.make_sumo_v2_env_cfg(play)
                done["built"].append(f"make_sumo_v2_env_cfg({play})")
            for play in (False, True):
                env.make_sumo_v2_env_cfg(play, environ=dict(V2_SWITCHES))
                done["built"].append(f"make_sumo_v2_env_cfg({play}, switches)")
        if hasattr(env, "V2_RL_CFG"):
            canon(env.V2_RL_CFG)
            done["built"].append("V2_RL_CFG")
    gate = sys.modules.get("duck_sumo.v2.getup_gate")
    if gate is not None and hasattr(gate, "make_getup_gate_cfg"):
        for variant in GATE_VARIANTS:
            gate.make_getup_gate_cfg(variant, 4)
            done["built"].append(f"make_getup_gate_cfg({variant})")
    return done


def dump_v1_cfgs() -> dict:
    """Every v1 cfg by name, canonical. Importing duck_sumo.tasks registers the base ids; aware and brain
    register on request (aware.py:143-167, brain.py:811-825), idempotently."""
    from duck_sumo import aware, brain
    from duck_sumo import env as base_env
    from duck_sumo import tasks  # noqa: F401  registers Mjlab-Sumo-MicroDuck and -Play
    from mjlab.tasks import registry

    aware.register()
    brain.register()
    out = {}
    for play in (False, True):
        out[f"make_sumo_env_cfg({play})"] = canon(base_env.make_sumo_env_cfg(play))
        out[f"make_aware_env_cfg({play})"] = canon(aware.make_aware_env_cfg(play))
        out[f"make_brain_env_cfg({play})"] = canon(brain.make_brain_env_cfg(play))
    out["RL_CFG"] = canon(base_env.RL_CFG)
    out["AWARE_RL_CFG"] = canon(aware.AWARE_RL_CFG)
    out["BRAIN_RL_CFG"] = canon(brain.BRAIN_RL_CFG)
    # The registry holds the objects every launcher deep-copies (mjlab tasks/registry.py:20, 47-67).
    for task_id in V1_TASK_IDS:
        entry = registry._REGISTRY[task_id]
        out[f"registry[{task_id}]"] = canon(
            {"env_cfg": entry.env_cfg, "play_env_cfg": entry.play_env_cfg, "rl_cfg": entry.rl_cfg,
             "runner_cls": entry.runner_cls})
    return out


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    try:
        from importlib import metadata
        for dist in ("mjlab", "rsl-rl-lib", "torch", "mujoco", "mjlab_microduck", "microduck_challenges"):
            try:
                out[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                pass
    except ImportError:
        pass
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("root", nargs="?", default=None, help="repo root (required when run from stdin)")
    parser.add_argument("--md5", action="store_true", help="print the v1 file md5 manifest instead")
    parser.add_argument("--import-v2", action="store_true", help="import, register and build v2 first")
    args = parser.parse_args(argv)
    root = repo_root(args.root)

    # Point fd 1 at stderr for the whole run, keep a private copy of the real stdout for the JSON.
    sys.stdout.flush()
    real_stdout = os.dup(1)
    os.dup2(2, 1)
    try:
        if args.md5:
            payload = md5_manifest(root)
        else:
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            popped = pop_sumo_env()
            os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, always
            v2 = import_v2(root) if args.import_v2 else None
            payload = {
                "_meta": {"root": str(root), "popped_env": popped, "import_v2": v2, "versions": _versions()},
                "cfgs": dump_v1_cfgs(),
            }
        text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    finally:
        sys.stdout.flush()
        os.dup2(real_stdout, 1)
        os.close(real_stdout)
    with os.fdopen(os.dup(1), "w") as out:
        out.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
