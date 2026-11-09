"""v1 safety (plan section 7): no v1 file changed, and every v1 cfg is unchanged after v2 is imported, registered
and built.

The golden files were captured from the v1 tree on the server BEFORE any v2 package landed, over ssh stdin
(scripts/dump_v1_golden.py, plan 5.16):
  tests/v2/golden/v1_md5.json   md5 of duck_sumo/*.py, scripts/*.py, tests/*.py and INTERFACES.md
  tests/v2/golden/v1_cfgs.json  canonical JSON of make_sumo/aware/brain_env_cfg(False/True), RL_CFG,
                                AWARE_RL_CFG, BRAIN_RL_CFG and the six v1 registry entries

The md5 and canonical-form tests are stdlib (+ torch) and run on the laptop. The cfg comparison needs the
duck-sumo env (mjlab, mjlab_microduck, microduck_challenges, rsl_rl) and runs the dump script in a subprocess
with --import-v2, so neither duck_sumo.brain nor any registration enters the pytest process, and the SUMO_*
variables that aware.py / brain.py read at import are cleared before anything imports them.
    python3 -I -m pytest -q tests/v2/test_v1_golden.py
"""

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLDEN = Path(__file__).resolve().parent / "golden"
DUMP = ROOT / "scripts" / "dump_v1_golden.py"
# New files the plan adds next to v1 ones (plan section 1). Anything else new in these folders is a violation:
# v2 code lives in duck_sumo/v2/, v2 tests in tests/v2/.
V2_SCRIPTS = {"scripts/dump_v1_golden.py", "scripts/smoke_getup.py", "scripts/replay_viewer.py",
              "scripts/eval_v2.py", "scripts/train_sumo_v2.py", "scripts/smoke_v2.py"}
EXPECTED_CFGS = ([f"make_{k}_env_cfg({p})" for p in (False, True) for k in ("sumo", "aware", "brain")]
                 + ["RL_CFG", "AWARE_RL_CFG", "BRAIN_RL_CFG"]
                 + [f"registry[{t}]" for t in ("Mjlab-Sumo-MicroDuck", "Mjlab-Sumo-MicroDuck-Play",
                                               "Mjlab-Sumo-Aware-MicroDuck", "Mjlab-Sumo-Aware-MicroDuck-Play",
                                               "Mjlab-Sumo-Brain-MicroDuck", "Mjlab-Sumo-Brain-MicroDuck-Play")])
SERVER_DEPS = ("mjlab", "mjlab_microduck", "microduck_challenges", "rsl_rl")


def _load_dump_module():
    spec = importlib.util.spec_from_file_location("dump_v1_golden", DUMP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Obj(list):
    """A JSON object as its ordered (key, value) pairs: term order is execution order, so it must compare."""


def _ordered(text: str):
    return json.loads(text, object_pairs_hook=_Obj)


def _diff(a, b, path="", out=None, limit=12):
    """The first paths where two _ordered() trees differ."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, _Obj) and isinstance(b, _Obj):
        ka, kb = [k for k, _ in a], [k for k, _ in b]
        if ka != kb:
            out.append(f"{path}: keys {ka[:8]}... != {kb[:8]}...")
            return out
        for (k, va), (_, vb) in zip(a, b):
            _diff(va, vb, f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and not isinstance(a, _Obj) and not isinstance(b, _Obj):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return out
        for i, (va, vb) in enumerate(zip(a, b)):
            _diff(va, vb, f"{path}[{i}]", out, limit)
    elif a != b or type(a) is not type(b):
        out.append(f"{path}: {str(a)[:120]} != {str(b)[:120]}")
    return out


def _cfgs(tree):
    return dict(tree)["cfgs"]


# --- v1 files ---------------------------------------------------------------------------------------------


def test_v1_files_unchanged():
    golden = json.loads((GOLDEN / "v1_md5.json").read_text())["files"]
    assert len(golden) == 27 and "duck_sumo/referee.py" in golden and "INTERFACES.md" in golden
    changed = [rel for rel, md5 in golden.items()
               if not (ROOT / rel).is_file() or hashlib.md5((ROOT / rel).read_bytes()).hexdigest() != md5]
    assert not changed, f"v1 files changed or missing (plan ground rule 1): {changed}"


def test_no_new_files_beside_v1():
    golden = set(json.loads((GOLDEN / "v1_md5.json").read_text())["files"])
    dump = _load_dump_module()
    now = set(dump.v1_files(ROOT))
    extra = sorted(now - golden - V2_SCRIPTS)
    assert not extra, f"new files among the v1 ones (v2 code belongs in duck_sumo/v2, tests in tests/v2): {extra}"


def test_dump_md5_mode_matches_golden():
    """The script's --md5 mode (what captured the golden on the server) agrees on this tree; stdout is JSON only."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    out = subprocess.run([sys.executable, "-I", str(DUMP), str(ROOT), "--md5"], capture_output=True, text=True,
                         env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    files = json.loads(out.stdout)["files"]
    golden = json.loads((GOLDEN / "v1_md5.json").read_text())["files"]
    assert {k: files.get(k) for k in golden} == golden


# --- golden cfg file ------------------------------------------------------------------------------------------


def test_golden_cfgs_complete():
    tree = _ordered((GOLDEN / "v1_cfgs.json").read_text())
    meta = dict(dict(tree)["_meta"])
    assert meta["root"].endswith("/Developer/microduck_sumo")  # captured from the v1 tree
    assert meta["import_v2"] is None
    assert [k for k, _ in _cfgs(tree)] == EXPECTED_CFGS
    # the six v1 task cfgs differ train vs play and between the three families
    cfgs = dict(_cfgs(tree))
    assert cfgs["make_sumo_env_cfg(False)"] != cfgs["make_sumo_env_cfg(True)"]
    assert cfgs["make_sumo_env_cfg(False)"] != cfgs["make_aware_env_cfg(False)"]
    text = (GOLDEN / "v1_cfgs.json").read_text()
    assert " at 0x" not in text and "__cycle__" not in text and '"__repr__"' not in text


# --- the canonical form (laptop) -------------------------------------------------------------------------------


@dataclass
class _Inner:
    x: float = 1.5
    names: tuple = ("a", "b")


@dataclass
class _Outer:
    inner: _Inner = field(default_factory=_Inner)
    terms: dict = field(default_factory=dict)
    func: object = None


def _f(env, scale=1.0):
    return scale


def test_canonical_form():
    dump = _load_dump_module()
    obj = _Outer(terms={"b": 1, "a": float("nan"), "c": [slice(None, 3), Path("/x"), {3, 1, 2}]},
                 func=partial(_f, scale=2.0))
    c = dump.canon(obj)
    assert c["__type__"].endswith(":_Outer")
    assert list(c["terms"]) == ["b", "a", "c"]  # insertion order kept
    assert c["terms"]["a"] == {"__float__": "nan"}
    assert c["terms"]["c"][0] == {"__slice__": [None, 3, None]}
    assert c["terms"]["c"][2] == {"__set__": [1, 2, 3]}
    assert c["inner"]["names"] == {"__tuple__": ["a", "b"]}
    assert c["func"]["__partial__"] == {"__func__": f"{__name__}:_f"}
    assert c["func"]["keywords"] == {"scale": 2.0}
    assert dump.canon(_Inner) == {"__class__": f"{__name__}:_Inner"}
    text = json.dumps(c, allow_nan=False)
    assert text == json.dumps(dump.canon(obj), allow_nan=False)  # deterministic
    loop = {"k": None}
    loop["k"] = loop
    assert dump.canon(loop)["k"] == {"__cycle__": "builtins:dict"}

    class Plain:
        def __init__(self):
            self.b, self.a = 2, math.pi

    assert dump.canon(Plain())["__object__"].endswith("Plain")
    assert list(dump.canon(Plain()))[1:] == ["a", "b"]  # attributes sorted
    assert " at 0x" not in json.dumps(dump.canon(object()))


def test_canonical_form_tensor():
    torch = pytest.importorskip("torch")
    dump = _load_dump_module()
    c = dump.canon(torch.tensor([[1.0, 2.0]]))
    assert c == {"__tensor__": "torch.float32", "shape": [1, 2], "values": [[1.0, 2.0]]}


def test_v2_builds_list():
    """What --import-v2 must build (the server test above requires exactly this list)."""
    dump = _load_dump_module()
    assert dump.V2_BUILDS[:2] == ["make_sumo_v2_env_cfg(False)", "make_sumo_v2_env_cfg(True)"]
    assert "V2_RL_CFG" in dump.V2_BUILDS and "make_getup_gate_cfg(C)" in dump.V2_BUILDS
    assert all(k.startswith("SUMO_V2_") for k in dump.V2_SWITCHES)
    from duck_sumo.v2 import constants as C
    assert set(dump.V2_SWITCHES) == {C.ENV_COLLISION, C.ENV_SOLVER, C.ENV_PRONE_PROB, C.ENV_PUSH_MPS,
                                     C.ENV_RECORDER, C.ENV_HEAD_SERVO}


def test_pop_sumo_env(monkeypatch):
    dump = _load_dump_module()
    monkeypatch.setenv("SUMO_POOL_DIR", "/x")
    monkeypatch.setenv("SUMO_V2_BENCH", "off")
    popped = dump.pop_sumo_env()
    assert {"SUMO_POOL_DIR", "SUMO_V2_BENCH"} <= set(popped)
    assert "SUMO_POOL_DIR" not in os.environ


# --- v1 cfgs after v2 (server) -----------------------------------------------------------------------------------


def test_v1_cfgs_unchanged_after_v2_import():
    missing = [m for m in SERVER_DEPS if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"needs the duck-sumo env (missing {missing})")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run([sys.executable, "-I", str(DUMP), str(ROOT), "--import-v2"], capture_output=True,
                         text=True, env=env, timeout=900)
    assert out.returncode == 0, f"dump --import-v2 failed:\n{out.stderr[-4000:]}"
    now = _ordered(out.stdout)
    meta = dict(dict(now)["_meta"])
    v2 = dict(meta["import_v2"])
    print(f"v2 imported: {v2['modules']}, registered: {v2['registered']}, built: {v2['built']}")
    assert "duck_sumo.v2.constants" in v2["modules"] and "duck_sumo.v2.state" in v2["modules"]
    # the dump skips a missing hook silently (it also runs against trees without v2): prove v2 was registered and
    # every v2 cfg (default and non-default switches, the RL cfg, the G1 harness A/B/C) was built before the v1 dump
    expected_modules = sorted(f"duck_sumo.v2.{p.stem}" for p in (ROOT / "duck_sumo" / "v2").glob("*.py")
                              if p.stem != "__init__")
    assert sorted(v2["modules"]) == expected_modules
    assert v2["registered"] is True, "duck_sumo.v2.tasks.register() did not run"
    assert v2["built"] == _load_dump_module().V2_BUILDS, f"v2 cfgs built: {v2['built']}"
    golden = _ordered((GOLDEN / "v1_cfgs.json").read_text())
    differences = _diff(_cfgs(golden), _cfgs(now))
    assert not differences, "v1 cfgs changed after importing v2 (plan section 7):\n" + "\n".join(differences)
