"""The task-plugin import order (WP0 finding): imported first in a fresh process, mjlab_microduck.tasks loads
mjlab's task plugins, one of which (microduck_challenges) imports mjlab_microduck.tasks back while it is half
initialised: "[WARN] Failed to load task package microduck_challenges ... circular import", and an orphan
microduck_challenges.sprint_2m stays in sys.modules. Importing mjlab.tasks first avoids it, so every v2 module's
mjlab part imports mjlab.tasks before mjlab_microduck, microduck_challenges or a v1 duck_sumo module.

The static check runs on the laptop (ast only); the fresh-process imports need the duck-sumo env (server).
    python3 -I -m pytest -q tests/v2/test_import_order.py
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "duck_sumo" / "v2"
MARKER = "# >>> mjlab part <<<"
PLUGIN_USERS = ("mjlab_microduck", "microduck_challenges")


def _plugin_user(module: str) -> bool:
    v1 = module.startswith("duck_sumo.") and not module.startswith("duck_sumo.v2")
    return module.startswith(PLUGIN_USERS) or v1


def _first_imports(path: Path):
    """(line of `import mjlab.tasks`, (line, module) of the first plugin-user import) in the mjlab part."""
    src = path.read_text()
    head, tail = src.split(MARKER, 1)
    offset = head.count("\n")
    tasks_line, first_user = None, None
    for node in ast.parse(tail).body:
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            continue
        for m in mods:
            if m == "mjlab.tasks" and tasks_line is None:
                tasks_line = node.lineno + offset
            elif _plugin_user(m) and first_user is None:
                first_user = (node.lineno + offset, m)
    return tasks_line, first_user


@pytest.mark.parametrize("name", sorted(p.stem for p in V2.glob("*.py") if MARKER in p.read_text()))
def test_mjlab_tasks_imported_before_any_plugin_user(name):
    tasks_line, first_user = _first_imports(V2 / f"{name}.py")
    if first_user is None:
        return   # this module's mjlab part imports none of them
    assert tasks_line is not None and tasks_line < first_user[0], (
        f"duck_sumo/v2/{name}.py imports {first_user[1]} (line {first_user[0]}) before `import mjlab.tasks`")


SERVER_DEPS = ("mjlab", "mjlab_microduck", "microduck_challenges", "rsl_rl")


@pytest.mark.parametrize("name", ["pilots", "opponent", "league"])
def test_first_import_in_a_fresh_process_loads_every_plugin(name):
    """The three modules whose mjlab part opened with a plugin user, each imported FIRST in a fresh process."""
    missing = [m for m in SERVER_DEPS if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"needs the duck-sumo env (missing {missing})")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import duck_sumo.v2." + name + "\n"
            "orphans = [k for k in sys.modules if k.startswith('microduck_challenges.')]\n"
            "print('PARENT', 'microduck_challenges' in sys.modules, 'ORPHANS', len(orphans))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, env=env,
                         timeout=600)
    text = out.stdout + out.stderr
    assert out.returncode == 0, text[-3000:]
    assert "Failed to load task package" not in text, text[-3000:]
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("PARENT"))
    parent, orphans = line.split()[1] == "True", int(line.split()[3])
    assert parent or orphans == 0, f"an orphan microduck_challenges submodule without its package: {line}"
