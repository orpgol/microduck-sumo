"""duck_sumo/v2/getup.py: the fallen gate, the teacher input, the BC pass with its upright trust region, and (server)
PpoWithGetupBc inside a real rsl_rl PPO update, its frozen / skipped keys and its optimizer state across save/load.

The pure part runs on the laptop (Python 3.9) with small torch networks: the student starts as the teacher widened
to 71 inputs (zero camera columns) and perturbed, as the v2 learner starts as VelStand and PPO then moves it.
From the repo root:
    python3 -I -m pytest -q tests/v2/test_getup.py

Measured trust-region strength (see test_trust_region_*): at the plan's original BC_TRUST_COEF = 1.0 one pass leaves
20-46 % of the no-trust upright drift on this data, not the plan's "<= 10 %" (plan 9.1); a coefficient of 10 gets under
10 %. WP9 adopted that measurement: constants.BC_TRUST_COEF = 10.0 (G3b still verifies it on the GPU, plan 9.3).
"""

import math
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

from duck_sumo.v2 import constants as C  # noqa: E402

MARKER = "\n# >>> mjlab part <<<"


def load_head(rel: str, name: str) -> types.ModuleType:
    path = ROOT / rel
    src = path.read_text()
    assert src.count(MARKER) == 1, f"{rel} must hold exactly one mjlab marker line"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src.split(MARKER, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102 - our own source
    return mod


G = load_head("duck_sumo/v2/getup.py", "duck_sumo_v2_getup_head")
KEYS = set(G.FROZEN_KEYS)


# --- synthetic data and networks ----------------------------------------------------------------------------------


def gravity(tilt_deg, az=None):
    t = torch.as_tensor(tilt_deg, dtype=torch.float32) * math.pi / 180.0
    az = torch.zeros_like(t) if az is None else az
    return torch.stack((torch.sin(t) * torch.cos(az), torch.sin(t) * torch.sin(az), -torch.cos(t)), dim=-1)


def frames(n: int, seed: int, fallen_frac: float = 0.3, between_frac: float = 0.1) -> torch.Tensor:
    """(n, 71): random columns, a twist, and a gravity block tilted 80 deg (fallen), 30 deg (between) or 5 deg."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 71, generator=g)
    x[:, 48:51] *= 0.3
    u = torch.rand(n, generator=g)
    tilt = torch.where(u < fallen_frac, torch.tensor(80.0),
                       torch.where(u < fallen_frac + between_frac, torch.tensor(30.0), torch.tensor(5.0)))
    x[:, 3:6] = gravity(tilt, torch.rand(n, generator=g) * 2 * math.pi)
    return x


def mlp(i: int, o: int = 14, h: int = 128, seed: int = 0) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(i, h), torch.nn.ELU(), torch.nn.Linear(h, h), torch.nn.ELU(),
                               torch.nn.Linear(h, o))


class Student(torch.nn.Module):
    """The teacher widened to 71 inputs (zero camera columns), perturbed by `noise` (PPO's drift), plus a std
    parameter the BC pass must never touch."""

    def __init__(self, teacher: torch.nn.Sequential, noise: float = 0.01, seed: int = 0):
        super().__init__()
        self.mlp = mlp(71, seed=seed)
        with torch.no_grad():
            for a, b in zip(self.mlp, teacher):
                if isinstance(a, torch.nn.Linear):
                    w = b.weight if a.weight.shape[1] == b.weight.shape[1] else torch.cat(
                        (b.weight, torch.zeros(b.weight.shape[0], 71 - b.weight.shape[1])), dim=1)
                    a.weight.copy_(w)
                    a.bias.copy_(b.bias)
            torch.manual_seed(1000 + seed)
            for p in self.mlp.parameters():
                p.add_(noise * torch.randn_like(p))
        self.std_param = torch.nn.Parameter(torch.full((14,), 0.3))

    def forward(self, x):
        return self.mlp(x)


def setup(seed: int = 0, n: int = 4096, noise: float = 0.01, **cfg):
    teacher = mlp(61, seed=200 + seed).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = Student(teacher, noise, seed)
    c = G.resolve_getup_cfg(cfg)
    opt = torch.optim.Adam(student.mlp.parameters(), lr=float(c["lr"]))
    return frames(n, seed), student, teacher, opt, c


def run_pass(x, student, teacher, opt, cfg, seed: int = 7):
    torch.manual_seed(seed)
    return G.getup_bc_pass(student, teacher, list(student.mlp.parameters()), opt, x, x, cfg, 1.0)


# --- gate, teacher input, cfg --------------------------------------------------------------------------------------


def test_fallen_mask_gate_and_renormalisation():
    tilts = torch.tensor([0.0, 25.0, 30.0, 34.9, 35.1, 60.0, 90.0, 150.0])
    obs = torch.zeros(len(tilts), 61)
    obs[:, 3:6] = gravity(tilts)
    assert G.fallen_mask_from_obs(obs, 35.0).tolist() == [False] * 4 + [True] * 4
    assert G.fallen_mask_from_obs(obs, 25.0).tolist() == [False, False] + [True] * 6
    obs2 = obs.clone()
    obs2[:, 3:6] *= 1.7   # noisy magnitude: renormalised (distill.py:96)
    assert torch.equal(G.fallen_mask_from_obs(obs2, 35.0), G.fallen_mask_from_obs(obs, 35.0))
    # distill.py:93-98's formula
    g = obs2[:, 3:6] / obs2[:, 3:6].norm(dim=1, keepdim=True).clamp_min(1e-6)
    assert torch.equal(G.fallen_mask_from_obs(obs2, 35.0), -g[:, 2] < math.cos(math.radians(35.0)))


def test_expert_input_zeroes_the_twist_only():
    x = torch.randn(9, 61)
    keep = x.clone()
    out = G.expert_input(x)
    assert torch.equal(x, keep)   # not in place
    assert bool((out[:, 48:51] == 0).all())
    assert torch.equal(out[:, :48], x[:, :48]) and torch.equal(out[:, 51:], x[:, 51:])   # head/body pass through


def test_resolve_getup_cfg():
    c = G.resolve_getup_cfg(None)
    assert c["coef"] == C.BC_COEF and c["trust_coef"] == C.BC_TRUST_COEF and c["lr"] == C.BC_LR
    assert c["min_fallen"] == C.BC_MIN_FALLEN and c["force"] is False and c["twist_slice"] == (48, 51)
    assert G.resolve_getup_cfg({"epochs": 2})["epochs"] == 2
    env = {C.ENV_BC_MIN_FALLEN: "16", C.ENV_BC_FORCE: "1"}
    c = G.resolve_getup_cfg({"min_fallen": 64}, env)
    assert c["min_fallen"] == 16 and c["force"] is True
    assert G.resolve_getup_cfg({}, {C.ENV_BC_FORCE: "0"})["force"] is False
    with pytest.raises(ValueError, match="unknown getup_cfg"):
        G.resolve_getup_cfg({"learning_rate": 1e-3})
    assert set(G.DEFAULT_GETUP_CFG) == {"coef", "trust_coef", "lr", "epochs", "mini_batches", "min_fallen",
                                        "min_minibatch", "upright_sample", "tilt_deg", "anchor_tilt_deg",
                                        "twist_slice", "force"}


# --- the BC pass -------------------------------------------------------------------------------------------------


def test_pass_keys_and_counts():
    x, student, teacher, opt, cfg = setup()
    out = run_pass(x, student, teacher, opt, cfg)
    assert set(out) == KEYS
    n_true = int(G.fallen_mask_from_obs(x[:, :61], 35.0).sum())
    assert out["getup_bc_n"] == n_true and out["getup_bc_frac"] == pytest.approx(n_true / len(x))
    assert out["getup_bc_skipped"] == 0 and out["getup_bc_frozen"] == 0
    assert all(math.isfinite(v) for v in out.values())


def test_fallen_loss_falls_over_passes():
    x, student, teacher, opt, cfg = setup(noise=0.03)
    fallen = G.fallen_mask_from_obs(x[:, :61], 35.0)
    with torch.no_grad():
        target = teacher(G.expert_input(x[fallen][:, :61]))
        before = torch.nn.functional.mse_loss(student(x[fallen]), target).item()
    losses = [run_pass(x, student, teacher, opt, cfg, seed=s)["getup_bc"] for s in range(4)]
    with torch.no_grad():
        after = torch.nn.functional.mse_loss(student(x[fallen]), target).item()
    assert after < 0.8 * before
    assert losses[-1] < losses[0]


def test_std_and_teacher_untouched():
    x, student, teacher, opt, cfg = setup()
    std0 = student.std_param.detach().clone()
    t0 = [p.clone() for p in teacher.parameters()]
    run_pass(x, student, teacher, opt, cfg)
    assert torch.equal(std0, student.std_param.detach())
    assert all(torch.equal(a, b) for a, b in zip(t0, teacher.parameters()))


def test_teacher_sees_the_fallen_frames_with_the_twist_zeroed():
    x, student, teacher, opt, cfg = setup(n=512)
    seen = []

    def recording_teacher(inp):
        seen.append(inp.clone())
        return teacher(inp)

    run_pass(x, student, recording_teacher, opt, cfg)
    assert len(seen) == 1
    inp = seen[0]
    fallen = G.fallen_mask_from_obs(x[:, :61], 35.0)
    assert inp.shape == (int(fallen.sum()), 61)
    assert bool((inp[:, 48:51] == 0).all())
    # the same rows as the fallen frames, other columns untouched (row order is shuffled)
    rows = {tuple(r.tolist()) for r in G.expert_input(x[fallen][:, :61])}
    assert {tuple(r.tolist()) for r in inp} == rows


def test_skipped_below_min_fallen_and_force():
    x, student, teacher, opt, cfg = setup(n=1000)
    x = x.clone()
    x[:, 3:6] = gravity(torch.full((1000,), 5.0))
    x[:10, 3:6] = gravity(torch.full((10,), 80.0))          # 10 fallen frames < 64
    w0 = [p.clone() for p in student.mlp.parameters()]
    out = run_pass(x, student, teacher, opt, cfg)
    assert set(out) == KEYS
    assert out["getup_bc_skipped"] == 1 and out["getup_bc_frozen"] == 0 and out["getup_bc_n"] == 10
    assert all(torch.equal(a, b) for a, b in zip(w0, student.mlp.parameters()))
    forced = G.resolve_getup_cfg({"force": True})
    out = run_pass(x, student, teacher, opt, forced)
    assert out["getup_bc_skipped"] == 0 and out["getup_bc_n"] == 10
    x[:, 3:6] = gravity(torch.full((1000,), 5.0))
    out = run_pass(x, student, teacher, opt, forced)          # forced, but no fallen frame at all
    assert out["getup_bc_skipped"] == 1 and out["getup_bc_n"] == 0


def test_all_fallen_runs_without_trust_term():
    x, student, teacher, opt, cfg = setup(n=600)
    x = x.clone()
    x[:, 3:6] = gravity(torch.full((600,), 80.0))
    out = run_pass(x, student, teacher, opt, cfg)
    assert out["getup_bc_skipped"] == 0 and out["getup_bc_trust"] == 0 and out["bc_upright_delta"] == 0
    assert out["getup_bc_frac"] == 1.0


def test_upright_sample_cap():
    x, student, teacher, opt, _ = setup(n=2000)
    cfg = G.resolve_getup_cfg({"upright_sample": 7})
    calls = []

    def counting(o):
        calls.append(o.shape[0])
        return student(o)

    torch.manual_seed(0)
    G.getup_bc_pass(counting, teacher, list(student.mlp.parameters()), opt, x, x, cfg, 1.0)
    assert calls[0] == 7 and calls[-1] == 7   # target_u and the final delta use the capped upright set


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trust_region_reduces_upright_drift_at_coef_1(seed):
    """At the plan's original coefficient 1.0 one pass leaves clearly less upright drift than without the trust term
    (measured 0.20-0.46 of it on this data; the plan's "<= 10 %" needs about 10, the adopted BC_TRUST_COEF)."""
    x, s1, teacher, o1, c1 = setup(seed, trust_coef=1.0)
    a = run_pass(x, s1, teacher, o1, c1)
    x, s0, teacher, o0, c0 = setup(seed, trust_coef=0.0)
    b = run_pass(x, s0, teacher, o0, c0)
    assert b["bc_upright_delta"] > 0
    assert a["bc_upright_delta"] < 0.6 * b["bc_upright_delta"]
    # getup_bc_trust is the measured upright loss during the pass (weighted 0 in the no-trust run)
    assert 0 < a["getup_bc_trust"] < b["getup_bc_trust"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trust_region_under_10_percent_at_the_adopted_coef(seed):
    """constants.BC_TRUST_COEF (10.0, WP9 adopted WP5's measurement) meets the plan's "<= 10 %" (plan 9.1)."""
    assert C.BC_TRUST_COEF == 10.0
    x, s1, teacher, o1, c1 = setup(seed, trust_coef=C.BC_TRUST_COEF)
    a = run_pass(x, s1, teacher, o1, c1)
    x, s0, teacher, o0, c0 = setup(seed, trust_coef=0.0)
    b = run_pass(x, s0, teacher, o0, c0)
    assert a["bc_upright_delta"] <= 0.10 * b["bc_upright_delta"]


def test_minibatch_size_rule():
    """mb = max(min_minibatch, n // mini_batches) (distill.py:189): with fewer than 512 fallen frames, one
    minibatch per epoch, so `epochs` optimizer steps per pass."""
    x, student, teacher, opt, cfg = setup(n=1200)
    steps = []
    orig = opt.step

    def counting_step(*a, **k):
        steps.append(1)
        return orig(*a, **k)

    opt.step = counting_step
    run_pass(x, student, teacher, opt, cfg)
    n = int(G.fallen_mask_from_obs(x[:, :61], 35.0).sum())
    assert n < 512 and len(steps) == C.BC_EPOCHS


# --- server: PpoWithGetupBc in rsl_rl -------------------------------------------------------------------------------


def _rsl(monkeypatch, real_teacher: bool = False):
    pytest.importorskip("rsl_rl")
    pytest.importorskip("mjlab")
    import mjlab.tasks  # noqa: F401  load order (WP0 note)

    import duck_sumo.v2.getup as getup
    if not real_teacher:
        teacher = mlp(61, seed=5).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        monkeypatch.setattr(getup, "load_velstand", lambda device="cpu": teacher.to(device))
    return getup


def make_alg(getup, getup_cfg, N: int = 64, T: int = 8, fallen_frac: float = 0.4, seed: int = 0,
             rollout: bool = True):
    """A tiny PPO with a 71-input actor, filled by T rollout steps of synthetic observations (rsl_rl's own act /
    process_env_step under inference mode, as on_policy_runner.py:82-94), returns computed. `rollout=False` gives
    the state a runner loads a checkpoint into (before any rollout: the rollout's normalizer updates rebind the
    normalizer buffers as inference tensors, normalization.py:66, which an out-of-mode load cannot write)."""
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    torch.manual_seed(seed)
    obs0 = TensorDict({"actor": torch.zeros(N, 71), "critic": torch.zeros(N, 9)}, batch_size=[N])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(obs0, groups, "actor", 14, hidden_dims=(64, 64), activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"})
    critic = MLPModel(obs0, groups, "critic", 1, hidden_dims=(64, 64), activation="elu", obs_normalization=True)
    storage = RolloutStorage("rl", N, T, obs0, [14], "cpu")
    alg = getup.PpoWithGetupBc(actor, critic, storage, device="cpu", num_learning_epochs=1, num_mini_batches=2,
                               getup_cfg=getup_cfg)
    alg.train_mode()
    if not rollout:
        return alg
    with torch.inference_mode():
        for t in range(T):
            x = frames(N, seed * 100 + t, fallen_frac=fallen_frac)
            obs = TensorDict({"actor": x, "critic": torch.randn(N, 9)}, batch_size=[N])
            alg.act(obs)
            alg.process_env_step(obs, torch.randn(N), torch.zeros(N, dtype=torch.long), {})
        alg.compute_returns(obs)
    return alg


def test_update_runs_bc_after_ppo(monkeypatch):
    getup = _rsl(monkeypatch)
    alg = make_alg(getup, dict(getup.DEFAULT_GETUP_CFG, min_fallen=16))
    std0 = alg.actor.distribution.std_param.detach().clone()
    out = alg.update()
    assert {"value", "surrogate", "entropy"} <= set(out) and KEYS <= set(out)
    assert out["getup_bc_skipped"] == 0 and out["getup_bc_frozen"] == 0 and out["getup_bc_n"] >= 16
    assert all(math.isfinite(out[k]) for k in KEYS)
    # PPO may move the std; BC must not: re-run only the BC pass and compare
    std1 = alg.actor.distribution.std_param.detach().clone()
    alg._getup_bc()
    assert torch.equal(std1, alg.actor.distribution.std_param.detach())
    del std0


def test_frozen_actor_logs_frozen_keys(monkeypatch):
    getup = _rsl(monkeypatch)
    alg = make_alg(getup, dict(getup.DEFAULT_GETUP_CFG, min_fallen=16))
    for p in alg.actor.parameters():   # what SumoRunner.warm_update does (duck_sumo/runner.py:110-114)
        p.requires_grad_(False)
    w0 = [p.clone() for p in alg.actor.mlp.parameters()]
    out = alg.update()
    assert {k: out[k] for k in KEYS} == getup.FROZEN_KEYS
    assert all(torch.equal(a, b) for a, b in zip(w0, alg.actor.mlp.parameters()))


def test_skipped_and_disabled_keep_the_key_set(monkeypatch):
    getup = _rsl(monkeypatch)
    out = make_alg(getup, dict(getup.DEFAULT_GETUP_CFG, min_fallen=10 ** 6)).update()
    assert KEYS <= set(out) and out["getup_bc_skipped"] == 1 and out["getup_bc_frozen"] == 0
    off = make_alg(getup, None)
    assert off.teacher is None and off.bc_optimizer is None
    out = off.update()
    assert {k: out[k] for k in KEYS} == getup.FROZEN_KEYS


def test_env_overrides(monkeypatch):
    getup = _rsl(monkeypatch)
    monkeypatch.setenv(C.ENV_BC_MIN_FALLEN, "16")
    monkeypatch.setenv(C.ENV_BC_FORCE, "1")
    alg = make_alg(getup, dict(getup.DEFAULT_GETUP_CFG))
    assert alg.getup_cfg["min_fallen"] == 16 and alg.getup_cfg["force"] is True


def test_save_load_carries_the_bc_optimizer(monkeypatch):
    getup = _rsl(monkeypatch)
    cfg = dict(getup.DEFAULT_GETUP_CFG, min_fallen=16)
    alg = make_alg(getup, cfg)
    alg.update()
    saved = alg.save()
    state = saved[getup.GETUP_OPTIMIZER_KEY]["state"]
    assert len(state) > 0 and all("exp_avg" in s for s in state.values())
    fresh = make_alg(getup, cfg, seed=1, rollout=False)
    assert len(fresh.bc_optimizer.state_dict()["state"]) == 0
    fresh.load(saved, None, True)
    got = fresh.bc_optimizer.state_dict()["state"]
    assert sorted(got) == sorted(state)
    for k in state:
        assert torch.equal(got[k]["exp_avg"], state[k]["exp_avg"])
    again = make_alg(getup, cfg, seed=2, rollout=False)
    again.load(saved, {"actor": True, "critic": True, "optimizer": False}, True)
    assert len(again.bc_optimizer.state_dict()["state"]) == 0   # optimizer not requested: not loaded


def test_cfg_constructs_the_plan_way(monkeypatch):
    """V2_RL_CFG's algorithm (plan 5.15): RL_CFG.algorithm's fields, gamma and getup_cfg passed once; rsl_rl's
    construct_algorithm path (resolve class_name, pop share_cnn_encoders, construct, ppo.py:476-504)."""
    getup = _rsl(monkeypatch)
    from dataclasses import asdict, fields

    from rsl_rl.utils import resolve_callable

    from duck_sumo.env import RL_CFG

    kw = {f.name: getattr(RL_CFG.algorithm, f.name) for f in fields(RL_CFG.algorithm) if f.name != "class_name"}
    kw.update(gamma=C.V2_GAMMA, getup_cfg=dict(coef=C.BC_COEF, trust_coef=C.BC_TRUST_COEF, lr=C.BC_LR,
                                               epochs=C.BC_EPOCHS, mini_batches=C.BC_MINI_BATCHES,
                                               min_fallen=C.BC_MIN_FALLEN, min_minibatch=C.BC_MIN_MINIBATCH,
                                               upright_sample=C.BC_UPRIGHT_SAMPLE, tilt_deg=C.BC_TILT_DEG,
                                               anchor_tilt_deg=C.BC_ANCHOR_TILT_DEG, twist_slice=C.BC_TWIST_SLICE,
                                               force=False))
    cfg = getup.PpoWithGetupBcCfg(**kw)
    assert cfg.gamma == 0.995 and cfg.class_name == "duck_sumo.v2.getup:PpoWithGetupBc"
    d = asdict(cfg)
    cls = resolve_callable(d.pop("class_name"))
    assert cls is getup.PpoWithGetupBc
    d.pop("share_cnn_encoders", None)
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    obs0 = TensorDict({"actor": torch.zeros(4, 71), "critic": torch.zeros(4, 9)}, batch_size=[4])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(obs0, groups, "actor", 14, hidden_dims=(16,), activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"})
    critic = MLPModel(obs0, groups, "critic", 1, hidden_dims=(16,), activation="elu", obs_normalization=True)
    alg = cls(actor, critic, RolloutStorage("rl", 4, 2, obs0, [14], "cpu"), device="cpu", **d, multi_gpu_cfg=None)
    assert alg.gamma == 0.995 and alg.getup_cfg["twist_slice"] == (48, 51)


def test_real_teacher_is_frozen_velstand(monkeypatch):
    getup = _rsl(monkeypatch, real_teacher=True)
    pytest.importorskip("microduck_challenges")
    try:
        from duck_sumo.v2.velstand import velstand_path
        velstand_path()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    alg = make_alg(getup, dict(getup.DEFAULT_GETUP_CFG, min_fallen=16), N=16, T=4)
    assert not alg.teacher.training and not any(p.requires_grad for p in alg.teacher.parameters())
    assert alg.teacher[1].in_features == 61
    out = alg.update()
    assert out["getup_bc_skipped"] == 0 and math.isfinite(out["getup_bc"])
