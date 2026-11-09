"""duck_sumo/v2/velstand.py: the VelStand path, metadata parsing, the contract check, and (server) the loader against
onnxruntime.

The pure part (above the mjlab marker) runs on the laptop (Python 3.9) and the server alike; the loader tests need
mjlab / microduck_challenges / onnxruntime and the ONNX file, and skip without them. From the repo root:
    python3 -I -m pytest -q tests/v2/test_velstand.py
"""

import math
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from fakes import HOME_JOINT_POS as FAKE_HOME, JOINT_NAMES as FAKE_JOINTS  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"
ENV_VELSTAND = "SUMO_V2_VELSTAND"


def load_head(rel: str, name: str) -> types.ModuleType:
    """A module's source up to its mjlab marker, executed as a module registered in sys.modules (dataclasses
    look their module up there)."""
    path = ROOT / rel
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{rel} must hold exactly one mjlab marker line"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


V = load_head("duck_sumo/v2/velstand.py", "duck_sumo_v2_velstand_head")

# velstand.onnx's metadata_props, verbatim (read on the server with onnx, 2026-11-01).
REAL_PROPS = {
    "run_path": "None",
    "joint_names": "left_hip_yaw,left_hip_roll,left_hip_pitch,left_knee,left_ankle,neck_pitch,head_pitch,head_yaw,"
                   "head_roll,right_hip_yaw,right_hip_roll,right_hip_pitch,right_knee,right_ankle",
    "joint_stiffness": ",".join(["1.000"] * 14),
    "joint_damping": ",".join(["0.000"] * 14),
    "default_joint_pos": "0.000,-0.087,-0.458,-0.005,0.453,0.349,0.349,0.000,0.000,0.000,0.087,0.458,0.005,-0.453",
    "command_names": "twist,head_pose,body_pose",
    "observation_names": "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,"
                         "body_command",
    "action_scale": "1.0",
}
ACTOR_TERMS_V2 = list(V.OBS_TERM_NAMES) + ["percept_v2"]


def real_meta():
    return V.parse_metadata(REAL_PROPS, 61, 14)


# --- constants -------------------------------------------------------------------------------------------------


def test_joint_order_and_home_match_the_fakes():
    assert V.JOINT_ORDER == FAKE_JOINTS
    assert len(V.HOME_JOINT_POS) == 14
    assert max(abs(a - b) for a, b in zip(V.HOME_JOINT_POS, FAKE_HOME)) < 1e-12
    assert V.LAYER_DIMS == (61, 512, 256, 128, 14)


def test_home_from_patterns_resolves_the_home_frame_dict():
    # HOME_FRAME.joint_pos (microduck_constants.py:116-140), as the golden cfg dump shows it.
    patterns = {r".*hip_yaw.*": 0.0, r".*left_hip_roll.*": -0.0873, r".*right_hip_roll.*": 0.0873,
                r".*left_hip_pitch.*": -0.4579, r".*right_hip_pitch.*": 0.4579, r".*left_knee.*": -0.0049,
                r".*right_knee.*": 0.0049, r".*left_ankle.*": 0.453, r".*right_ankle.*": -0.453,
                r".*neck_pitch.*": 0.3491, r".*head_pitch.*": 0.3491, r".*head_yaw.*": 0.0, r".*head_roll.*": 0.0}
    assert V.home_from_patterns(patterns) == pytest.approx(V.HOME_JOINT_POS, abs=1e-12)
    with pytest.raises(ValueError, match="matches joint"):
        V.home_from_patterns({r".*hip.*": 0.0})


# --- path ----------------------------------------------------------------------------------------------------------


def test_velstand_path_env_override(tmp_path):
    f = tmp_path / "v.onnx"
    f.write_bytes(b"x")
    assert V.velstand_path({ENV_VELSTAND: str(f)}) == f
    with pytest.raises(FileNotFoundError, match=ENV_VELSTAND):
        V.velstand_path({ENV_VELSTAND: str(tmp_path / "missing.onnx")})


def test_velstand_path_default(tmp_path):
    default = Path(V.DEFAULT_VELSTAND).expanduser()
    if default.is_file():
        assert V.velstand_path({}) == default
    else:
        with pytest.raises(FileNotFoundError, match="velstand.onnx"):
            V.velstand_path({})


# --- metadata and contract ----------------------------------------------------------------------------------------


def test_parse_metadata_types():
    m = real_meta()
    assert m["input_dim"] == 61 and m["output_dim"] == 14
    assert tuple(m["joint_names"]) == V.JOINT_ORDER
    assert m["action_scale"] == 1.0
    assert m["default_joint_pos"][1] == pytest.approx(-0.087)
    assert tuple(m["observation_names"]) == V.OBS_TERM_NAMES
    assert tuple(m["command_names"]) == V.COMMAND_NAMES
    empty = V.parse_metadata({}, 61, 14)
    assert empty["joint_names"] == [] and math.isnan(empty["action_scale"])


def test_check_contract_passes_on_the_real_metadata():
    m = real_meta()
    worst = max(abs(a - b) for a, b in zip(m["default_joint_pos"], V.HOME_JOINT_POS))
    assert 1e-4 < worst <= V.CONTRACT_ATOL   # 3-decimal text vs 4-decimal HOME: exact equality would fail
    V.check_contract(m, V.HOME_JOINT_POS)
    V.check_contract(m, V.HOME_JOINT_POS, obs_term_names=ACTOR_TERMS_V2)   # extra terms after the 8 are fine
    V.check_contract(m, V.HOME_JOINT_POS, obs_term_names=list(V.OBS_TERM_NAMES))


@pytest.mark.parametrize("mutate,match", [
    (lambda m: m.update(joint_names=list(reversed(m["joint_names"]))), "joint order"),
    (lambda m: m["joint_names"].__setitem__(slice(0, 2), m["joint_names"][1::-1]), "joint order"),
    (lambda m: m.update(action_scale=0.5), "action_scale"),
    (lambda m: m.update(action_scale=float("nan")), "action_scale"),
    (lambda m: m.update(input_dim=69), "inputs"),
    (lambda m: m.update(output_dim=12), "outputs"),
    (lambda m: m.update(default_joint_pos=[x + (1e-3 if i == 3 else 0.0)
                                           for i, x in enumerate(m["default_joint_pos"])]), "HOME"),
    (lambda m: m.update(default_joint_pos=m["default_joint_pos"][:13]), "default joint positions"),
    (lambda m: m.update(observation_names=list(reversed(m["observation_names"]))), "observation_names"),
    (lambda m: m.update(command_names=["head_pose", "twist", "body_pose"]), "command_names"),
])
def test_check_contract_refuses(mutate, match):
    m = real_meta()
    mutate(m)
    with pytest.raises(ValueError, match=match):
        V.check_contract(m, V.HOME_JOINT_POS)


def test_check_contract_refuses_env_terms_out_of_order():
    m = real_meta()
    terms = list(V.OBS_TERM_NAMES)
    terms[0], terms[1] = terms[1], terms[0]
    with pytest.raises(ValueError, match="actor terms"):
        V.check_contract(m, V.HOME_JOINT_POS, obs_term_names=terms)


def test_check_contract_lists_every_problem():
    m = real_meta()
    m.update(action_scale=2.0, output_dim=13)
    with pytest.raises(ValueError) as e:
        V.check_contract(m, V.HOME_JOINT_POS)
    assert "action_scale" in str(e.value) and "outputs" in str(e.value)


# --- the loader (server) ---------------------------------------------------------------------------------------------


def _server():
    pytest.importorskip("mjlab")
    pytest.importorskip("microduck_challenges")
    pytest.importorskip("onnx")
    try:
        path = V.velstand_path()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    import mjlab.tasks  # noqa: F401  load order (WP0 note)

    import duck_sumo.v2.velstand as real
    return real, path


def test_home_matches_the_installed_home_frame():
    pytest.importorskip("mjlab")
    import mjlab.tasks  # noqa: F401
    from mjlab_microduck.robot.microduck_constants import HOME_FRAME

    assert V.home_from_patterns(HOME_FRAME.joint_pos) == pytest.approx(V.HOME_JOINT_POS, abs=1e-12)


def test_real_metadata_meets_the_contract():
    real, path = _server()
    meta = real.velstand_metadata(path)
    assert meta["input_dim"] == 61 and meta["output_dim"] == 14
    real.check_contract(meta, real.HOME_JOINT_POS, obs_term_names=ACTOR_TERMS_V2)
    for key in ("joint_names", "default_joint_pos", "observation_names", "command_names", "action_scale"):
        assert meta[key] == real_meta()[key], key   # the verbatim copy above is the file's


def test_load_velstand_matches_onnxruntime():
    real, path = _server()
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    seq = real.load_velstand("cpu")
    assert not seq.training and not any(p.requires_grad for p in seq.parameters())
    normalize = seq[0]
    g = torch.Generator().manual_seed(0)
    obs = normalize.mean.reshape(1, -1) + normalize.std.reshape(1, -1) * torch.randn(256, 61, generator=g)
    with torch.no_grad():
        ours = seq(obs).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    ref = np.concatenate([sess.run(None, {name: obs[i:i + 1].numpy()})[0] for i in range(256)])   # batch dim is 1
    assert float(np.abs(ours - ref).max()) <= 1e-5
    assert float(np.abs(ref).max()) > 0.1   # not a trivially zero comparison


def test_load_velstand_refuses_a_broken_contract(tmp_path):
    real, path = _server()
    import onnx

    model = onnx.load(str(path))
    for p in model.metadata_props:
        if p.key == "action_scale":
            p.value = "0.5"
    bad = tmp_path / "bad.onnx"
    onnx.save(model, str(bad))
    with pytest.raises(ValueError, match="action_scale"):
        real.load_velstand("cpu", path=bad)
    assert real.load_velstand("cpu", path=bad, check=False) is not None   # the graph itself still loads


def test_import_leaves_mjlab_task_packages_loadable():
    """Importing velstand.py first in a fresh process must not trip mjlab's task importer (the WP0 pitfall: a
    circular import that drops microduck_challenges' tasks with a [WARN])."""
    pytest.importorskip("mjlab")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import duck_sumo.v2.velstand; "
            "from mjlab.tasks.registry import list_tasks; print(len(list_tasks()))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUMO_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, env=env,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "Failed to load task package" not in out.stdout + out.stderr
