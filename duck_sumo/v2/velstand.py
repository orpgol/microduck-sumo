"""VelStand v8: where it lives, how it loads, and the contract it must meet (plan 5.10 and section 6 item 2).

Pollen's VelStand v8 (`velstand.onnx`, Hub `pollen-robotics/microduck-policies` tag v8) walks on twist commands,
stands at zero command, falls protectively and gets back up (spec section 0). v2 uses it three ways, always
through `load_velstand()`:
  - the opponent pool's slot 0 (scripted-style bodies and the takeover of a fallen opponent, plan 5.9);
  - the BC teacher of the get-up anchor, frozen at its original weights (getup.py, plan 5.11);
  - the learner's starting weights (actor.py, plan 5.10).

Loading goes through the tug's `load_actor` (tug opponent.py:47-72), which accepts exactly
`Sub(mean) -> Div(std) -> 3 x (Gemm transB=1 -> Elu alpha=1) -> Gemm` and nothing else, so a re-exported file
with another graph fails loudly. The returned Sequential is `Normalize, Linear, ELU, Linear, ELU, Linear, ELU,
Linear`; its Normalize std carries rsl_rl's normalizer eps (the exporter folds `_std + eps` into the Div,
rsl_rl normalization.py:46-48), and its mean/std buffers are (1, 61) as stored in the ONNX initializers.

The contract (`check_contract`), checked against the ONNX metadata_props every time the file is loaded:
  - 61 inputs, 14 outputs (the graph's declared shapes; the batch dimension is fixed at 1 in this export, so
    onnxruntime takes one row per run);
  - joint_names in the microduck's model order (JOINT_ORDER: mjlab_microduck tasks/symmetry.py:19-24);
  - action_scale == 1.0 (the tug's / Arena's ACTION_SCALE, tug opponent.py:108-110);
  - default_joint_pos == HOME to CONTRACT_ATOL = 6e-4: the metadata is 3-decimal text (-0.087 against HOME's
    -0.0873, microduck_constants.py:116-140), so exact equality cannot hold;
  - observation_names == OBS_TERM_NAMES (the 61-number layout, symmetry.py:9-17) and, when the caller passes
    the env's actor term names, their first 8 equal it too;
  - command_names == ("twist", "head_pose", "body_pose") (columns 48:61). This one goes beyond the plan's list:
    the command order fixes the meaning of columns 48:61 just as the observation order fixes 0:48.

HOME_JOINT_POS is HOME_FRAME (microduck_constants.py:116-140) resolved in JOINT_ORDER, copied here so the pure
part needs no mjlab; tests/v2/test_velstand.py checks it against the installed HOME_FRAME on the server.

The part above the mjlab marker is pure (stdlib only, Python 3.9). Below it, `velstand_metadata` reads the ONNX
with `onnx` and `load_velstand` imports the tug's loader, which pulls in mjlab and rsl_rl.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

from duck_sumo.v2.constants import ACT_DIM, ENV_VELSTAND, HIDDEN_DIMS, OBS_DIM, VELSTAND_ONNX_DEFAULT

DEFAULT_VELSTAND = VELSTAND_ONNX_DEFAULT   # shared with opponent.DEFAULT_VELSTAND_ONNX (one default, constants.py)

# The 14 actuated joints in model order (mjlab_microduck tasks/symmetry.py:19-24; velstand.onnx joint_names).
JOINT_ORDER = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
               "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
               "right_knee", "right_ankle")
# HOME_FRAME (microduck_constants.py:116-140) in JOINT_ORDER.
HOME_JOINT_POS = (0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
                  0.0, 0.0873, 0.4579, 0.0049, -0.4530)
# The actor observation terms, in order (symmetry.py:9-17; velstand.onnx observation_names).
OBS_TERM_NAMES = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
                  "head_command", "body_command")
COMMAND_NAMES = ("twist", "head_pose", "body_pose")
ACTION_SCALE = 1.0
CONTRACT_ATOL = 6e-4
LAYER_DIMS = (OBS_DIM, *HIDDEN_DIMS, ACT_DIM)   # 61 -> 512 -> 256 -> 128 -> 14


def velstand_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    """The VelStand ONNX: `$SUMO_V2_VELSTAND` when set, else DEFAULT_VELSTAND (user-expanded).

    A missing file is a FileNotFoundError that names the env var: every use of VelStand (pool slot 0, the BC
    teacher, the learner's init) must fail loudly rather than fall back to something else."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV_VELSTAND) or DEFAULT_VELSTAND
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"[sumo_v2] VelStand ONNX {path} does not exist: set {ENV_VELSTAND} to velstand.onnx "
            f"(Hub pollen-robotics/microduck-policies tag v8; default {DEFAULT_VELSTAND})")
    return path


def _split(text: str) -> list:
    return [s.strip() for s in str(text).split(",") if s.strip()]


def parse_metadata(props: Mapping[str, str], input_dim: int, output_dim: int) -> Dict[str, object]:
    """The ONNX metadata_props (all text, as attach_metadata_to_onnx writes them) as typed values.

    Missing keys come back as empty lists / NaN, so `check_contract` reports them instead of a KeyError."""
    def floats(key: str) -> list:
        return [float(x) for x in _split(props.get(key, ""))]

    scale = props.get("action_scale")
    return {
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "joint_names": _split(props.get("joint_names", "")),
        "default_joint_pos": floats("default_joint_pos"),
        "observation_names": _split(props.get("observation_names", "")),
        "command_names": _split(props.get("command_names", "")),
        "action_scale": float(scale) if scale not in (None, "") else float("nan"),
    }


def check_contract(meta: Mapping[str, object], home: Sequence[float], obs_term_names: Optional[Sequence[str]] = None,
                   joint_names: Sequence[str] = JOINT_ORDER, atol: float = CONTRACT_ATOL) -> None:
    """Raise ValueError listing every way `meta` (parse_metadata's dict) breaks the fighters' contract (module
    docstring). `home` is the default joint pose in `joint_names` order; `obs_term_names`, when given, are the
    env's actor observation terms (their first 8 must be VelStand's)."""
    problems = []
    if meta.get("input_dim") != OBS_DIM:
        problems.append(f"{meta.get('input_dim')} inputs, the contract has {OBS_DIM}")
    if meta.get("output_dim") != ACT_DIM:
        problems.append(f"{meta.get('output_dim')} outputs, the contract has {ACT_DIM}")
    names = tuple(meta.get("joint_names") or ())
    if names != tuple(joint_names):
        problems.append(f"joint order {list(names)} != {list(joint_names)}")
    scale = meta.get("action_scale")
    if not isinstance(scale, float) or not abs(scale - ACTION_SCALE) <= 1e-9:
        problems.append(f"action_scale {scale}, the contract has {ACTION_SCALE}")
    pos = list(meta.get("default_joint_pos") or ())
    if len(pos) != len(home):
        problems.append(f"{len(pos)} default joint positions for {len(home)} joints")
    else:
        worst = max(abs(a - b) for a, b in zip(pos, home))
        if not worst <= atol:
            problems.append(f"default_joint_pos differs from HOME by {worst:.2e} > {atol:g}: {pos}")
    obs_names = tuple(meta.get("observation_names") or ())
    if obs_names != OBS_TERM_NAMES:
        problems.append(f"observation_names {list(obs_names)} != {list(OBS_TERM_NAMES)}")
    if obs_term_names is not None and tuple(obs_term_names[:len(obs_names)]) != obs_names:
        problems.append(f"the env's actor terms {list(obs_term_names)[:len(obs_names)]} != {list(obs_names)}")
    cmd = tuple(meta.get("command_names") or ())
    if cmd != COMMAND_NAMES:
        problems.append(f"command_names {list(cmd)} != {list(COMMAND_NAMES)}")
    if problems:
        raise ValueError("[sumo_v2] velstand.onnx breaks the contract: " + "; ".join(problems))


def home_from_patterns(joint_pos: Mapping[str, float], names: Sequence[str] = JOINT_ORDER) -> tuple:
    """An EntityCfg.InitialStateCfg joint_pos dict ({regex: value}, e.g. HOME_FRAME's) resolved for `names`:
    the first pattern that fully matches a name gives its value (HOME_FRAME's patterns are disjoint, so the
    order does not matter for it). A name no pattern matches is a ValueError."""
    out = []
    for name in names:
        hit = next((v for pat, v in joint_pos.items() if re.fullmatch(pat, name)), None)
        if hit is None:
            raise ValueError(f"no pattern of {list(joint_pos)} matches joint {name!r}")
        out.append(float(hit))
    return tuple(out)


# >>> mjlab part <<<
# Below needs onnx, torch and microduck_challenges (which imports mjlab and rsl_rl). tests/v2/test_velstand.py
# executes only the part above the marker on the laptop.

import mjlab.tasks  # noqa: E402,F401  load order: mjlab's task registry before any mjlab_microduck / challenge import
import torch  # noqa: E402
from microduck_challenges.tug_of_war.opponent import Normalize, load_actor  # noqa: E402


def velstand_metadata(path: Optional[Path] = None) -> Dict[str, object]:
    """`parse_metadata` of the ONNX at `path` (default `velstand_path()`), plus "path". The input and output
    widths are the graph's declared last dimensions."""
    import onnx

    path = velstand_path() if path is None else Path(path).expanduser()
    model = onnx.load(str(path))
    props = {p.key: p.value for p in model.metadata_props}

    def last_dim(values) -> int:
        dims = values[0].type.tensor_type.shape.dim
        return int(dims[-1].dim_value) if dims else -1

    meta = parse_metadata(props, last_dim(model.graph.input), last_dim(model.graph.output))
    meta["path"] = str(path)
    return meta


def _check_layers(seq: torch.nn.Sequential, where: str) -> None:
    """Normalize then Linear/ELU of LAYER_DIMS, as the pool and the learner's MLP need it."""
    normalize, *layers = list(seq)
    linears = [m for m in layers[0::2]]
    elus = [m for m in layers[1::2]]
    dims = [linears[0].in_features] + [m.out_features for m in linears] if linears else []
    ok = (isinstance(normalize, Normalize) and all(isinstance(m, torch.nn.Linear) for m in linears)
          and all(isinstance(m, torch.nn.ELU) and m.alpha == 1.0 for m in elus)
          and tuple(dims) == LAYER_DIMS and normalize.mean.numel() == OBS_DIM and normalize.std.numel() == OBS_DIM)
    if not ok:
        raise ValueError(f"[sumo_v2] {where}: layers {[type(m).__name__ for m in seq]} dims {dims}, "
                         f"expected Normalize then Linear/ELU of {LAYER_DIMS}")


def load_velstand(device="cpu", path: Optional[Path] = None, check: bool = True) -> torch.nn.Sequential:
    """VelStand as torch (tug load_actor: Normalize, then Linear/ELU), on `device`, in eval mode, every parameter
    frozen (requires_grad False). With `check` (the default) the ONNX metadata must meet `check_contract` against
    HOME_JOINT_POS, and the layers must be LAYER_DIMS; any failure raises before anything uses the network."""
    path = velstand_path() if path is None else Path(path).expanduser()
    if check:
        check_contract(velstand_metadata(path), HOME_JOINT_POS)
    seq = load_actor(path)
    _check_layers(seq, str(path))
    seq = seq.to(device).eval()
    for p in seq.parameters():
        p.requires_grad_(False)
    return seq
