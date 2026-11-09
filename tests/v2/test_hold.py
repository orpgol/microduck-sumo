"""duck_sumo/v2/hold.py: the learner's start-line hold (plan 5.4 as amended by the user 2026-11-02, F1; plan 9.1).

What it must do. Held rows run VelStand at a zero walk command: the raw action is VelStand's on the observation the
policy saw (env.obs_buf["actor"][:, :61], twist 48:51 and head-yaw command 53 zeroed, read, never recomputed), the
target is offset + scale * that action (and the cfg's clip). Their slice of `action_manager.action` and the term's
raw buffer hold that action; the other terms' columns are untouched. Released rows are unchanged. The release
boundary matches the steps whose twist the v1 pilot zeroes.

Laptop (Python 3.9, torch 2.5): the part above hold.py's mjlab marker, executed as a namespace (the
tests/test_brain.py:27-32 pattern), plus a FakeEnv run of a stand-in term built from those functions with a fake
VelStand. Server (mjlab, velstand.onnx; skipped elsewhere): the real HeldJointPositionAction with the real VelStand
inside mjlab's real ActionManager: the same file as pool slot 0, the buffer identity the rewrite relies on
(`action.data_ptr()` unchanged across steps and resets), `last_action` and `action_rate_l2` seeing VelStand's action,
the clip, the exporter's isinstance check, the creator rule, and the same boundary run. tests/v2/
test_start_line_real_env.py shows the held ducks standing on a real CPU env.
    python3 -I -m pytest -q tests/v2/test_hold.py
"""

import importlib
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import HOME_JOINT_POS, NUM_JOINTS, FakeCommandTerm, FakeEnv, ids  # noqa: E402

from duck_sumo.state import SumoState  # noqa: E402
from duck_sumo.v2 import constants as C  # noqa: E402
from duck_sumo.v2.state import SumoStateV2  # noqa: E402

HOLD_PY = ROOT / "duck_sumo" / "v2" / "hold.py"
MARKER = "\n# >>> mjlab part <<<"
HOME = torch.tensor(HOME_JOINT_POS)


def _load_head() -> dict:
    """hold.py up to its mjlab marker, executed as a module namespace."""
    src = HOLD_PY.read_text()
    assert src.count(MARKER) == 1, "hold.py must hold exactly one mjlab marker line"
    ns = {"__name__": "duck_sumo_v2_hold_head", "__file__": str(HOLD_PY)}
    exec(compile(src.split(MARKER, 1)[0], str(HOLD_PY), "exec"), ns)  # noqa: S102 - our own source file
    return ns


H = _load_head()


@pytest.fixture(autouse=True)
def _no_sumo_env(monkeypatch):
    import os
    for name in list(os.environ):
        if name.startswith("SUMO_V2_"):
            monkeypatch.delenv(name, raising=False)


# --- Pure helpers ------------------------------------------------------------------------------------------------


def test_pure_part_imports_only_allowed_modules():
    """Plan ground rule 6: above the marker only stdlib, torch and duck_sumo.v2.constants."""
    import ast
    head = HOLD_PY.read_text().split(MARKER, 1)[0]
    found = set()
    for node in ast.walk(ast.parse(head)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module)
    assert found <= {"__future__", "typing", "torch", "duck_sumo.v2.constants"}, found


def test_held_mask_boundary_and_out():
    bout = torch.tensor([0, 24, 25, 26, 79, 80, 5], dtype=torch.int32)
    rel = torch.tensor([25, 25, 25, 25, 80, 80, C.HOLD_FOREVER], dtype=torch.int32)
    want = [True, True, False, False, True, False, True]
    assert H["held_mask"](bout, rel).tolist() == want
    out = torch.zeros(7, dtype=torch.bool)
    ptr = out.data_ptr()
    got = H["held_mask"](bout, rel, out=out)
    assert got is out and out.data_ptr() == ptr and out.tolist() == want


def test_standstill_input_zeroes_the_twist_and_the_head_yaw_command_only():
    """VelStand at a zero walk command: columns 48:51 (twist) and 53 (head yaw) zeroed, the rest of the first 61 kept
    (the percept columns 61-70 are not VelStand's), the observation itself never written."""
    assert tuple(C.BC_TWIST_SLICE) == (48, 51) and C.HEAD_YAW_CMD_COL == 53
    obs = torch.randn(5, C.V2_OBS_DIM) + 1.0
    keep = obs.clone()
    x = H["standstill_input"](obs)
    assert x.shape == (5, C.OBS_DIM) and torch.equal(obs, keep)
    zeroed = [48, 49, 50, 53]
    assert float(x[:, zeroed].abs().sum()) == 0.0
    others = [c for c in range(C.OBS_DIM) if c not in zeroed]
    assert torch.equal(x[:, others], obs[:, others])
    out = torch.full((5, C.OBS_DIM), 7.0)
    ptr = out.data_ptr()
    got = H["standstill_input"](obs, out=out)
    assert got is out and out.data_ptr() == ptr and torch.equal(out, x)
    with pytest.raises(ValueError):
        H["standstill_input"](torch.zeros(2, C.OBS_DIM - 1))


def test_hold_actions_takes_velstand_on_held_rows_only():
    n = 5
    actions, vs = torch.randn(n, NUM_JOINTS), torch.randn(n, NUM_JOINTS)
    keep_a, keep_v = actions.clone(), vs.clone()
    held = torch.tensor([True, False, True, False, False])
    out = H["hold_actions"](actions, held, vs)
    assert torch.equal(out[held], vs[held]) and torch.equal(out[~held], actions[~held])
    assert torch.equal(actions, keep_a) and torch.equal(vs, keep_v)  # a new tensor


def test_write_hold_raw_only_touches_held_rows_of_its_columns():
    n = 4
    buf = torch.randn(n, NUM_JOINTS + 3)
    keep = buf.clone()
    ptr = buf.data_ptr()
    held = torch.tensor([True, False, False, True])
    vs = torch.randn(n, NUM_JOINTS)
    H["write_hold_raw"](buf[:, 0:NUM_JOINTS], held, vs)
    assert buf.data_ptr() == ptr
    assert torch.equal(buf[held, :NUM_JOINTS], vs[held])
    assert torch.equal(buf[~held], keep[~held])
    assert torch.equal(buf[:, NUM_JOINTS:], keep[:, NUM_JOINTS:])
    H["write_hold_raw"](buf[:, 3:3 + NUM_JOINTS], held, HOME.repeat(n, 1))   # any column slice
    assert torch.equal(buf[held, 3:3 + NUM_JOINTS], HOME.repeat(2, 1))
    assert torch.equal(buf[held, :3], vs[held][:, :3])


def test_locate_slice_from_the_manager_order():
    env = FakeEnv(2, action_dims=(("other", 3), ("joint_pos", NUM_JOINTS), ("opponent", 0)))
    term = env.action_manager.get_term("joint_pos")
    assert H["locate_slice"](env.action_manager, term) == slice(3, 3 + NUM_JOINTS)
    assert H["locate_slice"](env.action_manager, env.action_manager.get_term("other")) == slice(0, 3)
    env2 = FakeEnv(2)
    assert H["locate_slice"](env2.action_manager, env2.action_manager.get_term("joint_pos")) == slice(0, NUM_JOINTS)
    with pytest.raises(RuntimeError):
        H["locate_slice"](env2.action_manager, object())


# --- The boundary against the v1 pilot (FakeEnv, mjlab's step order) ------------------------------------------------


class FakeVelStand:
    """A deterministic stand-in for VelStand on the laptop: a fixed affine map of its 61 inputs. The server tests
    use the real network."""

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(C.OBS_DIM, NUM_JOINTS, generator=g) * 0.1
        self.b = torch.randn(NUM_JOINTS, generator=g) * 0.1

    def __call__(self, x):
        return x @ self.w + self.b


class StandInHold:
    """HeldJointPositionAction.process_actions rebuilt from hold.py's head functions on the parent's affine map
    (actions.py:154-163, scale 1, offset HOME), with FakeVelStand. The server tests run the same scenario with the
    real class and the real VelStand."""

    action_dim = NUM_JOINTS

    def __init__(self, env, st, velstand=None):
        n = env.num_envs
        self._env, self._st = env, st
        self._velstand = velstand or FakeVelStand()
        self._offset = HOME.repeat(n, 1)
        self._raw_actions = torch.zeros(n, NUM_JOINTS)
        self._processed_actions = torch.zeros(n, NUM_JOINTS)
        self._held = torch.zeros(n, dtype=torch.bool)
        self._vs_in = torch.zeros(n, C.OBS_DIM)
        self._vs_action = torch.zeros(n, NUM_JOINTS)
        self._slice = None

    def process_actions(self, actions):
        held = H["held_mask"](self._st.bout_step, self._st.release_self, out=self._held)
        self._vs_action.copy_(self._velstand(H["standstill_input"](self._env.obs_buf["actor"], out=self._vs_in)))
        self._raw_actions[:] = H["hold_actions"](actions, held, self._vs_action)
        self._processed_actions = self._raw_actions * 1.0 + self._offset
        manager = self._env.action_manager
        if self._slice is None:
            self._slice = H["locate_slice"](manager, self)
        H["write_hold_raw"](manager.action[:, self._slice], held, self._vs_action)

    def held(self):
        return self._held

    def standstill_action(self):
        return self._vs_action

    def apply_actions(self):
        pass

    def reset(self, env_ids=None):
        self._raw_actions[env_ids] = 0.0


class Referee:
    """The referee's clock only: bout_step += 1 first thing in its termination call (plan 5.1 step 1, v1
    referee.py:159), zeroed at its reset (referee.py:328-330)."""

    def __init__(self, st):
        self.st = st

    def __call__(self, env):
        self.st.bout_step.add_(1)
        return torch.zeros(env.num_envs, dtype=torch.bool)

    def reset(self, env_ids=None):
        self.st.bout_step[env_ids] = 0


class V1PilotRule(FakeCommandTerm):
    """The v1 pilot's settle gate: twist zero where `bout_step < settle_steps`, evaluated in _update_command after
    the step's resets, for the next step (pilot.py:183-187). The twist is 1 otherwise."""

    def __init__(self, env, st):
        super().__init__(env, dim=3)
        self.st = st

    def _update_command(self):
        hold = self.st.bout_step < C.SETTLE_STEPS
        self._command[:] = torch.where(hold[:, None], 0.0, 1.0)


def random_actor_obs(env):
    """A fresh (n, 71) actor observation every compute, so each step's VelStand input is distinguishable."""
    return torch.randn(env.num_envs, C.V2_OBS_DIM)


def run_boundary(env, term, steps=200, reset_at=100, reset_ids=(1, 3)):
    """Steps `env` in mjlab's order with `term` as joint_pos, the Referee, the V1PilotRule and a random actor
    observation; envs `reset_ids` end their bout at `reset_at` (after the latest release, 80). Returns, per env and
    per bout, the sets of referee steps that were held and that ran on a zero twist, and every step's (action,
    manager buffer, held, reset, the actor observation the step's process_actions read)."""
    st = env._sumo
    env.termination_manager.add("referee", Referee(st))
    env.command_manager.add_term("twist", V1PilotRule(env, st))
    env.observation_manager.add("actor_obs", random_actor_obs, group="actor")
    env.reset()
    n = env.num_envs
    held_steps = [[set()] for _ in range(n)]
    zero_steps = [[set()] for _ in range(n)]
    buf_rows = []
    for t in range(steps):
        cmd_zero = (env.command_manager.get_command("twist").abs().sum(-1) == 0).tolist()
        step_idx = (st.bout_step + 1).tolist()  # the referee step about to be simulated
        obs_before = env.obs_buf["actor"].clone()
        a = torch.randn(n, env.action_manager.total_action_dim)
        terminate = None
        if t == reset_at:
            terminate = torch.zeros(n, dtype=torch.bool)
            terminate[list(reset_ids)] = True
        env.step(a, terminate=terminate)
        held = term.held().tolist()
        reset_now = env.reset_buf.clone()  # their buffer rows were zeroed by the action reset (action_manager.py:146)
        buf_rows.append((a, env.action_manager.action.clone(), term.held().clone(), reset_now, obs_before))
        for i in range(n):
            if held[i]:
                held_steps[i][-1].add(step_idx[i])
            if cmd_zero[i]:
                zero_steps[i][-1].add(step_idx[i])
        if terminate is not None:
            for i in reset_ids:
                held_steps[i].append(set())
                zero_steps[i].append(set())
    return held_steps, zero_steps, buf_rows


def check_boundary(env, term, velstand):
    """`velstand` is the reference network: held rows' raw action must be velstand(standstill_input(obs)) of the
    observation the policy saw on that step."""
    st = env._sumo
    releases = [C.SETTLE_STEPS, C.SETTLE_STEPS, 40, C.SETTLE_STEPS + C.LEAD_STEPS[1] + C.START_JITTER_STEPS[1]]
    st.release_self.copy_(torch.tensor(releases, dtype=torch.int32))
    held_steps, zero_steps, buf_rows = run_boundary(env, term)
    for i, rel in enumerate(releases):
        for bout, (h, z) in enumerate(zip(held_steps[i], zero_steps[i])):
            assert h == set(range(1, rel + 1)), (i, bout, sorted(h)[:3], sorted(h)[-3:])
            assert z == set(range(1, C.SETTLE_STEPS + 1)), (i, bout)
            if rel == C.SETTLE_STEPS:
                assert h == z  # exactly the steps the v1 pilot zeroed
    # Every step: held rows' joint columns of the manager buffer are VelStand's zero-command action on the
    # observation the policy saw, the rest is the policy's raw action (rows that reset on that step are all 0: the
    # manager's reset, not the hold).
    cols = term._slice
    other = torch.ones(env.action_manager.total_action_dim, dtype=torch.bool)
    other[cols] = False
    n_reset = n_held = 0
    for a, buf, held, reset_now, obs in buf_rows:
        n_reset += int(reset_now.sum())
        want = velstand(H["standstill_input"](obs))
        hold_rows = held & ~reset_now
        n_held += int(hold_rows.sum())
        assert torch.allclose(buf[hold_rows][:, cols], want[hold_rows], atol=1e-5)
        live = ~held & ~reset_now
        assert torch.equal(buf[live][:, cols], a[live][:, cols])
        assert torch.equal(buf[~reset_now][:, other], a[~reset_now][:, other])
        assert float(buf[reset_now].abs().sum()) == 0.0
    assert n_reset == 2 and n_held > 0


def test_release_boundary_matches_v1_pilot_zeroed_steps():
    env = FakeEnv(4, action_dims=(("joint_pos", NUM_JOINTS), ("opponent", 3)))
    env._sumo = SumoStateV2.create(4, "cpu")
    term = StandInHold(env, env._sumo)
    env.action_manager.set_term("joint_pos", term)
    check_boundary(env, term, term._velstand)
    assert term._slice == slice(0, NUM_JOINTS)


def test_stand_in_action_rate_at_release_is_the_jump_from_velstand():
    """action_rate_l2 = |action - prev_action|^2 on the raw buffer (rewards.py:58-65). At the release step,
    prev_action holds VelStand's action written during the hold, not the previous ignored sample."""
    env = FakeEnv(2, action_dims=(("joint_pos", NUM_JOINTS), ("opponent", 0)))
    st = env._sumo = SumoStateV2.create(2, "cpu")
    term = StandInHold(env, st)
    env.action_manager.set_term("joint_pos", term)
    env.obs_buf = {"actor": torch.randn(2, C.V2_OBS_DIM)}
    st.release_self.fill_(C.SETTLE_STEPS)
    st.bout_step.fill_(C.SETTLE_STEPS - 1)
    a1, a2 = torch.randn(2, NUM_JOINTS), torch.randn(2, NUM_JOINTS)
    env.action_manager.process_action(a1)          # held: buffer row -> VelStand's action
    vs = term._velstand(H["standstill_input"](env.obs_buf["actor"]))
    assert torch.allclose(env.action_manager.action, vs)
    st.bout_step.fill_(C.SETTLE_STEPS)
    env.action_manager.process_action(a2)          # released
    am = env.action_manager
    rate = ((am.action - am.prev_action) ** 2).sum(-1)
    assert torch.allclose(rate, ((a2 - vs) ** 2).sum(-1))


# --- The real term inside mjlab's ActionManager (server) ---------------------------------------------------------

VELSTAND_ONNX = Path("~/Developer/microduck_sims/official/microduck-policies/velstand.onnx").expanduser()


def _hold_module():
    pytest.importorskip("mjlab.envs.mdp.actions")
    pytest.importorskip("microduck_challenges.tug_of_war.opponent")
    pytest.importorskip("onnx")
    if not VELSTAND_ONNX.is_file():
        pytest.skip("velstand.onnx not on this machine")
    return importlib.import_module("duck_sumo.v2.hold")


def _velstand_ref():
    """VelStand loaded on its own (the BC teacher's loader, velstand.load_velstand): the network pool slot 0 holds."""
    from duck_sumo.v2.velstand import load_velstand
    return load_velstand("cpu")


def actuated_env(n=4, **kw):
    """A FakeEnv whose ducks also offer what mjlab's JointPositionAction needs (entity.py:502-524 actuator lookup,
    encoder_bias for apply_actions, set_joint_position_target), recording every target written."""
    env = FakeEnv(n, **kw)
    for name in ("robot", "opponent"):
        ent = env.scene[name]
        ent.find_joints_by_actuator_names = (lambda keys, ent=ent: ent.find_joints(keys))
        ent.data.encoder_bias = torch.zeros(n, NUM_JOINTS)
        ent.targets = []
        ent.set_joint_position_target = (lambda target, joint_ids=None, ent=ent:
                                         ent.targets.append((target.clone(), joint_ids)))
    return env


def real_manager(env, order=("joint_pos", "opponent"), **held_kw):
    hold = _hold_module()
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.action_manager import ActionManager
    cfgs = {"joint_pos": hold.HeldJointPositionActionCfg(entity_name="robot", actuator_names=(".*",), **held_kw),
            "opponent": JointPositionActionCfg(entity_name="opponent", actuator_names=(".*",))}
    mgr = ActionManager({k: cfgs[k] for k in order}, env)
    env.action_manager = mgr  # what manager_based_rl_env.py:315 does once the manager is built
    return mgr, mgr.get_term("joint_pos")


def test_real_term_in_real_action_manager():
    hold = _hold_module()
    from mjlab.envs.mdp.actions import JointPositionAction
    from mjlab.envs.mdp.observations import last_action

    from duck_sumo.v2.opponent import velstand_onnx_path

    env = actuated_env(4)
    mgr, term = real_manager(env)
    assert isinstance(term, hold.HeldJointPositionAction) and isinstance(term, JointPositionAction)  # exporter
    st = env._sumo
    assert isinstance(st, SumoStateV2)  # the term called sumo_state_v2 first
    assert isinstance(term._offset, torch.Tensor) and torch.equal(term._offset, HOME.repeat(4, 1))
    assert term.velstand_path == velstand_onnx_path("")   # the same file as the opponent's slot 0
    assert not any(p.requires_grad for p in term._velstand.parameters())

    st.bout_step.copy_(torch.tensor([0, 24, 25, 30], dtype=torch.int32))
    st.release_self.copy_(torch.tensor([25, 25, 25, 31], dtype=torch.int32))
    held = torch.tensor([True, True, False, True])
    env.scene["robot"].data.encoder_bias = 0.01 * torch.randn(4, NUM_JOINTS)
    obs = torch.randn(4, C.V2_OBS_DIM) * 0.3
    env.obs_buf = {"actor": obs, "critic": torch.zeros(4, 5)}
    keep_obs = obs.clone()
    a = torch.randn(4, 2 * NUM_JOINTS)
    buf = mgr.action
    ptr = buf.data_ptr()
    with torch.inference_mode():  # the rollout's mode (rsl_rl on_policy_runner.py:82)
        mgr.process_action(a)
        vs = _velstand_ref()(H["standstill_input"](obs))
    assert torch.equal(obs, keep_obs)                      # read, never written
    j = slice(0, NUM_JOINTS)
    assert term._slice == j
    assert torch.allclose(term.standstill_action(), vs, atol=1e-6)
    assert torch.allclose(term._processed_actions[held], vs[held] * 1.0 + term._offset[held], atol=1e-6)
    assert torch.equal(term._processed_actions[~held], a[~held, j] * 1.0 + term._offset[~held])
    assert mgr.action is buf and mgr.action.data_ptr() == ptr  # the property returns the buffer itself
    assert torch.allclose(mgr.action[held, j], vs[held], atol=1e-6)
    assert torch.equal(mgr.action[~held, j], a[~held, j])
    assert torch.equal(mgr.action[:, NUM_JOINTS:], a[:, NUM_JOINTS:])  # the opponent term's columns untouched
    assert torch.allclose(term.raw_action[held], vs[held], atol=1e-6) and torch.equal(term.raw_action[~held],
                                                                                        a[~held, j])
    assert term.held().tolist() == held.tolist() and term.held() is term.held()
    assert not term.held().is_inference() and not term.standstill_action().is_inference()
    # What the actor's `actions` term and a per-term reader see (observations.py:80-83).
    assert last_action(env) is mgr.action
    assert torch.allclose(last_action(env, "joint_pos")[held], vs[held], atol=1e-6)
    # apply_actions: target = processed - encoder_bias (actions.py:221-224), HOME + VelStand on held rows.
    mgr.apply_action()
    target, _ = env.scene["robot"].targets[-1]
    bias = env.scene["robot"].data.encoder_bias
    assert torch.allclose(target[held], HOME + vs[held] - bias[held], atol=1e-6)
    opp = mgr.get_term("opponent")
    assert torch.equal(opp._processed_actions, a[:, NUM_JOINTS:] + opp._offset)
    # The buffer identity survives resets and later steps (action_manager.py:140-147, 169).
    mgr.reset(ids(0, 2))
    st.bout_step.fill_(100)
    mgr.process_action(torch.randn(4, 2 * NUM_JOINTS))
    assert mgr.action is buf and mgr.action.data_ptr() == ptr
    assert term.held().tolist() == [False] * 4


def test_real_term_action_rate_at_release():
    _hold_module()
    from mjlab.envs.mdp.rewards import action_rate_l2

    env = actuated_env(3)
    mgr, term = real_manager(env)
    st = env._sumo
    env.obs_buf = {"actor": torch.randn(3, C.V2_OBS_DIM) * 0.3}
    st.release_self.fill_(C.SETTLE_STEPS)
    st.bout_step.copy_(torch.tensor([C.SETTLE_STEPS - 1, C.SETTLE_STEPS, C.SETTLE_STEPS - 1], dtype=torch.int32))
    a1, a2 = torch.randn(3, 2 * NUM_JOINTS), torch.randn(3, 2 * NUM_JOINTS)
    mgr.process_action(a1)
    vs = term.standstill_action().clone()
    st.bout_step.add_(1)
    mgr.process_action(a2)
    j = slice(0, NUM_JOINTS)
    prev_j = torch.where(torch.tensor([True, False, True])[:, None], vs, a1[:, j])
    want = ((a2[:, j] - prev_j) ** 2).sum(-1) + ((a2[:, NUM_JOINTS:] - a1[:, NUM_JOINTS:]) ** 2).sum(-1)
    assert torch.allclose(action_rate_l2(env), want, atol=1e-5)


def test_real_term_not_first_finds_its_columns():
    env = actuated_env(3)
    mgr, term = real_manager(env, order=("opponent", "joint_pos"))
    st = env._sumo
    env.obs_buf = {"actor": torch.randn(3, C.V2_OBS_DIM) * 0.3}
    st.bout_step.zero_()
    held = torch.ones(3, dtype=torch.bool)
    a = torch.randn(3, 2 * NUM_JOINTS)
    mgr.process_action(a)
    assert term._slice == slice(NUM_JOINTS, 2 * NUM_JOINTS)
    assert torch.allclose(mgr.action[held, NUM_JOINTS:], term.standstill_action()[held])
    assert torch.equal(mgr.action[:, :NUM_JOINTS], a[:, :NUM_JOINTS])


def test_real_term_release_boundary_matches_v1_pilot():
    """The laptop boundary run, with the real term (real VelStand) inside mjlab's real ActionManager."""
    env = actuated_env(4)
    env._sumo = SumoStateV2.create(4, "cpu")
    mgr, term = real_manager(env)
    check_boundary(env, term, _velstand_ref())


def test_real_term_clip_applies_to_the_held_rows():
    env = actuated_env(2)
    lo, hi = -0.2, 0.2
    mgr, term = real_manager(env, use_default_offset=True, clip={".*": (lo, hi)})
    st = env._sumo
    env.obs_buf = {"actor": torch.randn(2, C.V2_OBS_DIM)}
    st.bout_step.zero_()
    mgr.process_action(torch.randn(2, 2 * NUM_JOINTS))
    vs = term.standstill_action()
    want = (vs + term._offset).clamp(lo, hi)
    assert torch.allclose(term._processed_actions, want, atol=1e-6)


def test_real_term_needs_the_actor_observation_and_a_home_offset():
    hold = _hold_module()
    env = actuated_env(2)
    mgr, term = real_manager(env)
    env.obs_buf = {}
    with pytest.raises(RuntimeError, match="obs_buf has no 'actor'"):
        mgr.process_action(torch.randn(2, 2 * NUM_JOINTS))
    env2 = actuated_env(2)
    with pytest.raises(ValueError, match="use_default_offset"):
        hold.HeldJointPositionActionCfg(entity_name="robot", actuator_names=(".*",),
                                        use_default_offset=False).build(env2)


def test_real_term_creator_rule_and_v1_trap():
    hold = _hold_module()
    env = actuated_env(2)
    hold.HeldJointPositionActionCfg(entity_name="robot", actuator_names=(".*",)).build(env)
    assert isinstance(env._sumo, SumoStateV2)
    env2 = actuated_env(2)
    env2._sumo = SumoState.create(2, "cpu")
    with pytest.raises(TypeError, match="v1 state created first"):
        hold.HeldJointPositionActionCfg(entity_name="robot", actuator_names=(".*",)).build(env2)


def test_from_cfg_copies_every_field():
    hold = _hold_module()
    from dataclasses import fields

    from mjlab.envs.mdp.actions import JointPositionActionCfg
    base = JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale={".*knee.*": 0.5},
                                  use_default_offset=True)
    held = hold.HeldJointPositionActionCfg.from_cfg(base)
    assert type(held) is hold.HeldJointPositionActionCfg
    for f in fields(base):
        assert getattr(held, f.name) == getattr(base, f.name), f.name
    assert held.scale is not base.scale  # no dict shared with a v1 singleton (plan section 7)
    assert held.velstand_onnx == "" and held.obs_group == "actor"
    env = actuated_env(2)
    term = held.build(env)
    assert isinstance(term, hold.HeldJointPositionAction)


def test_full_module_head_matches_the_tested_head():
    hold = _hold_module()
    for name in ("held_mask", "standstill_input", "hold_actions", "write_hold_raw", "locate_slice"):
        assert getattr(hold, name).__code__.co_code == H[name].__code__.co_code, name
