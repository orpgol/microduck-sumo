"""The sumo referee: the bout's rules as one termination term, and the thin terms, rewards, critic
observations and SelfPlay/* metrics that read its verdicts (fast design sections 4-6, 10, 11).

CONTRACT DEVIATION: `env._sumo.draw` is not exclusive with `stall`. INTERFACES.md calls the five flags
mutually exclusive, but its own rule (and the reward table) makes `draw` the draw *reward* flag:
draw = (stall | unresolved time-up) & ~first_bout. So loss, win, void and stall are mutually exclusive
(priority loss > win > void > stall), and draw overlaps stall: a stall raises both, an unresolved time-up
raises draw alone, and neither is raised on an env's truncated first bout (the stall flag still is, so
the bout ends without a charge).

Notes that change nothing for a caller who follows the contract:
- `outcome` is rewritten on every referee call (OUT_NONE while a bout runs) and left alone by `reset`, so a
  caller can read, after env.step(), how each env's bout just ended (smoke S1). The flags are cleared.
- `sumo_stall` is also exported as `stall` (the termination's cfg key).
- Extra keys beside the contract's: `SelfPlay/slot/{k}`, the score against each pool slot k (stand bouts
  excluded). `SumoReferee.table()` and `SumoReferee.scores()` hand the same numbers to the runner's
  selfplay_table.json without going through the log dict.
- A score with no decided bout behind it yet reads 0.5 (even), not 0/0.

The rules (fast design section 4), judged once per control step on both ducks:
  out     trunk xy radius from the env origin > ring_radius
  down    held `down_hold_steps` straight steps of: any non-foot body on the floor (the duck's body-ground
          sensor), OR projected gravity z > down_gravity_z (tilt > 60 deg), OR trunk z < down_height_m
  live    after the settle: the referee's own bout_step > settle_steps
  loss    live and the learner out or down (both ducks bad on one step is still the learner's loss:
          no kamikaze), OR a dive: the opponent goes out or down while the learner's own down-hold has
          already started (> 0 steps) and is at least the opponent's, i.e. whoever went down first
          loses, a ring-out counting as going down that step (no win by throwing oneself down)
  win     live, the opponent out or down, duck-to-duck contact within contact_window_steps, not a loss
  void    the same with no recent contact (the opponent wandered out or tripped): ends the bout, pays
          nothing, kept out of the scores
  stall   live, no duck contact for stall_steps: a draw
  time-up the episode's last step with nothing else decided: a draw
The referee's own clock matters: train.py starts every env at a random episode length, so the settle is
gated on bout_step, never on episode_length_buf, and each env's first, truncated bout is kept out of the
scores and the draw charge (`first_bout`).

Where each part lives follows mjlab 1.3.0's step (INTERFACES.md section 0): the referee is the first
termination, so it updates env._sumo before the thin terms and the rewards read it; outcomes are counted
inside `__call__`, while each env's old opponent slot is still set (the opponent's action reset draws the
next slot before any termination reset); SelfPlay/* is written from `reset`, the only place it survives
(`_reset_idx` clears extras["log"] before the managers' resets, and the dict then stands, re-read by the
logger every step, until the next reset).
"""

from __future__ import annotations

import torch
from mjlab.managers import ManagerTermBase

from duck_sumo.constants import (
    CONTACT_STEPS_NORM,
    DOWN_HOLD_STEPS,
    OUT_DRAW_STALL,
    OUT_DRAW_TIME,
    OUT_LOSS_DOWN,
    OUT_LOSS_OUT,
    OUT_NONE,
    OUT_VOID,
    OUT_WIN_DOWN,
    OUT_WIN_OUT,
    OUTCOME_NAMES,
    RING_RADIUS_M,
    RING_SLOTS,
    SELFPLAY_DECAY_PER_STEP,
    SLOT_ANCHOR_MINE,
    SLOT_ANCHOR_WALKER,
)
from duck_sumo.pilot import bearing, yaw_of
from duck_sumo.state import sumo_state

# SelfPlay/score/* categories, in log order. `all` and `stander` are rows of their own; the other four
# are pool slots (stand bouts excluded), the two snapshot ones chosen from the ring at each write.
SCORE_NAMES = ("all", "anchor_walker", "anchor_mine", "snap_newest", "snap_oldest", "stander")
# SelfPlay/outcome/*: every outcome code but OUT_NONE, as the share of counted bouts that ended so.
MIX_CODES = tuple(range(1, len(OUTCOME_NAMES)))
# Behaviour sums kept per counted bout, in this order (see SumoReferee._count).
_BOUTS, _ENGAGED, _TOUCHED, _FIRST_CONTACT_S, _BOUT_S = range(5)
# One viewer line per bout (log_bouts): each outcome code's words.
_VERDICT = {
    OUT_WIN_OUT: "WIN ring-out", OUT_WIN_DOWN: "WIN knockdown", OUT_LOSS_OUT: "LOSS ring-out",
    OUT_LOSS_DOWN: "LOSS down", OUT_DRAW_TIME: "DRAW time-up", OUT_DRAW_STALL: "DRAW stall",
    OUT_VOID: "VOID (no contact)",
}


def _radius(data, origins: torch.Tensor) -> torch.Tensor:
    """(n,): a duck's trunk xy distance from its env origin, m."""
    return (data.root_link_pos_w[:, :2] - origins[:, :2]).norm(dim=-1)


class SumoReferee(ManagerTermBase):
    """The bout's judge, the first termination term. It never ends an episode itself (it returns all
    False): it updates env._sumo, and the thin terms after it (sumo_loss, sumo_win, sumo_void, stall)
    end the episode on its verdict, so Episode_Termination/* counts each outcome by name.

    State it keeps on env._sumo: its own bout clock, both radii, a down-hold counter per duck
    (ArenaFall._held's `add_(1).mul_(raw)`), contact now / ever / steps since / first step, the verdict
    flags and the outcome code. Of its own: the steps in contact this bout (engagement), and decayed
    counters (half-life SELFPLAY_HALF_LIFE_ITERS iterations) behind the SelfPlay/* metrics."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._st = sumo_state(env)
        # The scene elements it reads every step, resolved once (the call still receives the names).
        self._robot, self._opponent = env.scene["robot"], env.scene["opponent"]
        self._contact = env.scene[cfg.params["contact_sensor"]]
        self._ground_self, self._ground_opp = (env.scene[name] for name in cfg.params["ground_sensors"])

        n, device = env.num_envs, env.device
        self._never = torch.zeros(n, dtype=torch.bool, device=device)  # the term's own value, never written
        self._contact_steps = torch.zeros(n, dtype=torch.int32, device=device)

        # Decayed counters in one flat buffer, so one multiply decays them all each step:
        #   wdl   (P + 2, 3)  wins, draws, losses: one row per pool slot (stand bouts excluded), then the
        #                     `stander` row (stand bouts, any slot), then the `all` row (every scored bout)
        #   mix   (8,)        counted bouts by outcome code
        #   behav (5,)        bouts, engagement sum, bouts with contact, first-contact seconds, bout seconds
        self._num_slots = P = self._st.slot_iter.numel()
        self._row_stander, self._row_all = P, P + 1
        sizes = ((P + 2) * 3, len(OUTCOME_NAMES), 5)
        self._ema = torch.zeros(sum(sizes), device=device)
        wdl, self._mix, self._behav = torch.split(self._ema, sizes)
        self._wdl = wdl.view(P + 2, 3)
        # Each slot's iteration as last counted: a slot whose occupant changed (a snapshot pushed over
        # it, a pool loaded) starts its row afresh.
        self._seen_iter = self._st.slot_iter.clone()
        # Device-side constants for the log, so a write needs no host-to-device copy.
        self._ring = torch.zeros(P, dtype=torch.bool, device=device)
        self._ring[list(RING_SLOTS)] = True
        self._fixed_rows = torch.tensor(
            (self._row_all, SLOT_ANCHOR_WALKER, SLOT_ANCHOR_MINE, self._row_stander), device=device)

        self._log_keys = (
            [f"SelfPlay/score/{name}" for name in SCORE_NAMES]
            + [f"SelfPlay/outcome/{OUTCOME_NAMES[code]}" for code in MIX_CODES]
            + ["SelfPlay/engagement", "SelfPlay/first_contact_s", "SelfPlay/bout_s"]
            + ["SelfPlay/pool/size", "SelfPlay/pool/newest_iter"]
            + [f"SelfPlay/slot/{k}" for k in range(P)]
        )
        self._bouts_shown = 0  # log_bouts' running bout number

    def __call__(
        self,
        env,
        ring_radius: float,
        settle_steps: int,
        down_hold_steps: int,
        down_gravity_z: float,
        down_height_m: float,
        contact_window_steps: int,
        stall_steps: int,
        contact_sensor: str,
        ground_sensors: tuple[str, str],
        log_bouts: bool = False,
    ) -> torch.Tensor:
        del contact_sensor, ground_sensors  # resolved in __init__
        st = self._st
        st.bout_step.add_(1)

        # Duck-to-duck contact: any match between the two ducks this step.
        touch = (self._contact.data.found > 0).any(dim=-1)
        st.contact_now.copy_(touch)
        st.steps_since_contact.add_(1).masked_fill_(touch, 0)
        st.first_contact_step.copy_(
            torch.where(touch & ~st.contact_ever, st.bout_step, st.first_contact_step))
        st.contact_ever.logical_or_(touch)
        self._contact_steps.add_(touch.to(torch.int32))

        # Each duck's radius, and its down-hold count (reset by any step it is not down).
        origins = env.scene.env_origins
        for data, ground, r, held in (
            (self._robot.data, self._ground_self, st.r_self, st.down_held_self),
            (self._opponent.data, self._ground_opp, st.r_opp, st.down_held_opp),
        ):
            r.copy_(_radius(data, origins))
            raw_down = ((ground.data.found > 0).any(dim=-1)
                        | (data.projected_gravity_b[:, 2] > down_gravity_z)
                        | (data.root_link_pos_w[:, 2] - origins[:, 2] < down_height_m))
            held.add_(1).mul_(raw_down)

        # The verdict, in priority order: loss > win > void > stall > time-up.
        live = st.bout_step > settle_steps
        out_self, out_opp = st.r_self > ring_radius, st.r_opp > ring_radius
        loss = live & (out_self | (st.down_held_self >= down_hold_steps))
        opp_bad = live & (out_opp | (st.down_held_opp >= down_hold_steps)) & ~loss
        # A dive: the opponent goes out while the learner is already going down (its hold has started,
        # not yet confirmed) and went down no later than the opponent. Whoever went down first loses; a
        # ring-out counts as going down on its own step (the opponent's hold is then 0 unless it was
        # falling too). Against a confirmed opponent down the condition would mean the learner's own down
        # is confirmed too, already a loss, so in practice this only bites on ring-outs (wins or voids).
        # out_self is False here, so the code is OUT_LOSS_DOWN.
        dive = opp_bad & (st.down_held_self > 0) & (st.down_held_self >= st.down_held_opp)
        loss = loss | dive
        opp_bad = opp_bad & ~dive
        recent = st.contact_ever & (st.steps_since_contact < contact_window_steps)
        win = opp_bad & recent
        void = opp_bad & ~recent
        decided = loss | win | void
        stall = live & (st.steps_since_contact >= stall_steps) & ~decided
        time_up = (env.episode_length_buf >= env.max_episode_length) & ~decided & ~stall
        st.loss.copy_(loss)
        st.win.copy_(win)
        st.void.copy_(void)
        st.stall.copy_(stall)
        st.draw.copy_((stall | time_up) & ~st.first_bout)

        # The outcome code (masks are exclusive; written lowest priority first all the same).
        code = st.outcome.zero_()
        code.masked_fill_(time_up, OUT_DRAW_TIME)
        code.masked_fill_(stall, OUT_DRAW_STALL)
        code.masked_fill_(void, OUT_VOID)
        code.masked_fill_(win, OUT_WIN_DOWN)
        code.masked_fill_(win & out_opp, OUT_WIN_OUT)
        code.masked_fill_(loss, OUT_LOSS_DOWN)
        code.masked_fill_(loss & out_self, OUT_LOSS_OUT)

        self._count(env.step_dt)
        if log_bouts:
            self._show_bouts(env)
        return self._never

    def _count(self, step_dt: float) -> None:
        """Decay every counter one step, then add the bouts that ended this step, against the slot and
        stand flag they were fought with. No host sync: masks become 0/1 weights."""
        st = self._st
        self._ema.mul_(SELFPLAY_DECAY_PER_STEP)
        self._wdl[: self._num_slots].mul_((st.slot_iter == self._seen_iter).unsqueeze(-1))
        self._seen_iter.copy_(st.slot_iter)

        # Counted: every bout but an env's truncated first one. Scored: counted, decided (win, draw or
        # loss; void is neither) and not fought against a slot overwritten mid-bout.
        counted = (st.outcome != OUT_NONE) & ~st.first_bout
        scored = (counted & ~st.tainted & (st.win | st.loss | st.draw)).float()
        result = 1 + st.loss.long() - st.win.long()  # column: 0 win, 1 draw, 2 loss (exclusive flags)
        row = torch.where(st.stand, self._row_stander, st.slot)
        wdl = self._wdl.view(-1)
        wdl.index_add_(0, row * 3 + result, scored)
        wdl.index_add_(0, self._row_all * 3 + result, scored)

        c = counted.float()
        self._mix.index_add_(0, st.outcome.long(), c)
        bout = st.bout_step.float()
        touched = c * (st.first_contact_step >= 0).float()
        self._behav.add_(torch.stack((
            c.sum(),
            (c * self._contact_steps.float() / bout.clamp(min=1.0)).sum(),
            touched.sum(),
            (touched * st.first_contact_step.float()).sum() * step_dt,
            (c * bout).sum() * step_dt,
        )))

    def _show_bouts(self, env) -> None:
        """Viewer only (log_bouts): one stdout line per bout that ended this step, e.g.
        `[bout 17] env 2 vs snap_it650 (v=0.42, k=2.10) -> WIN ring-out 8.4 s`. Syncs with the host."""
        st = self._st
        ended = (st.outcome != OUT_NONE).nonzero().flatten().tolist()
        if not ended:
            return
        try:  # the opponent's pool names and its pilot's draw; the line still prints without them
            names = env.action_manager.get_term("opponent").pool.names
        except (AttributeError, KeyError):
            names = None
        try:
            pilot = env.command_manager.get_term("twist_opp")
            speed, gain = pilot.speed.tolist(), pilot.gain.tolist()
        except (AttributeError, KeyError):
            speed = gain = None
        slot, stand = st.slot.tolist(), st.stand.tolist()
        code, steps = st.outcome.tolist(), st.bout_step.tolist()
        first, tainted = st.first_bout.tolist(), st.tainted.tolist()
        for e in ended:
            self._bouts_shown += 1
            who = names[slot[e]] if names is not None else f"slot {slot[e]}"
            how = "stands" if stand[e] else (f"v={speed[e]:.2f}, k={gain[e]:.2f}" if speed else "pilot")
            notes = "".join((" [first bout]" if first[e] else "", " [tainted]" if tainted[e] else ""))
            print(f"[bout {self._bouts_shown}] env {e} vs {who} ({how}) -> {_VERDICT[code[e]]} "
                  f"{steps[e] * env.step_dt:.1f} s{notes}", flush=True)

    def _log_values(self) -> torch.Tensor:
        """Every SelfPlay/* value, in `_log_keys` order, as one freshly computed float tensor."""
        st, P = self._st, self._num_slots
        wdl = self._wdl
        decided = wdl.sum(dim=-1)
        score = torch.where(decided > 1e-6, (wdl[:, 0] + 0.5 * wdl[:, 1]) / decided.clamp(min=1e-6),
                            torch.full_like(decided, 0.5))

        # The ring's newest and oldest snapshot: learner snapshots (iter >= 0) when the ring holds any,
        # else whatever fills it (the walker seed in slot 2).
        filled = st.slot_filled & self._ring
        snap = filled & (st.slot_iter >= 0)
        pick = torch.where(snap.any(), snap, filled)
        big = torch.iinfo(torch.int64).max
        newest = torch.where(pick, st.slot_iter, -big).argmax().view(1)
        oldest = torch.where(pick, st.slot_iter, big).argmin().view(1)
        fixed = self._fixed_rows  # all, anchor_walker, anchor_mine, stander: SCORE_NAMES' order
        rows = torch.cat((fixed[:3], newest, oldest, fixed[3:]))

        mix = self._mix[MIX_CODES[0]:]
        b = self._behav
        behaviour = torch.stack((
            b[_ENGAGED] / b[_BOUTS].clamp(min=1e-6),
            b[_FIRST_CONTACT_S] / b[_TOUCHED].clamp(min=1e-6),
            b[_BOUT_S] / b[_BOUTS].clamp(min=1e-6),
        ))
        pool = torch.stack((
            st.slot_filled.sum().float(),
            torch.where(st.slot_filled, st.slot_iter, -2).max().float(),
        ))
        return torch.cat((
            score.index_select(0, rows),
            mix / mix.sum().clamp(min=1e-6),
            behaviour,
            pool,
            score[:P],
        ))

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Write SelfPlay/* into env.extras["log"] (fresh tensors: the dict is re-read by the logger
        every step until the next reset), then start a new bout for `env_ids`. Return values of class
        terms' reset are dropped by mjlab, so the log is written directly."""
        values = self._log_values()
        log = self._env.extras.setdefault("log", {})
        log.update({key: values[i] for i, key in enumerate(self._log_keys)})

        ids = slice(None) if env_ids is None else env_ids
        st = self._st
        st.first_bout[ids] &= st.bout_step[ids] == 0  # still True only for a reset before any step
        for buf in (st.bout_step, st.down_held_self, st.down_held_opp, st.steps_since_contact,
                    self._contact_steps):
            buf[ids] = 0
        for flag in (st.contact_now, st.contact_ever, st.tainted, st.loss, st.win, st.void, st.stall,
                     st.draw):
            flag[ids] = False
        st.first_contact_step[ids] = -1

    # --- For the runner (selfplay_table.json); host syncs, call outside the rollout --------------------

    def scores(self) -> dict[str, float]:
        """The current SelfPlay/* values by key, as floats."""
        return dict(zip(self._log_keys, self._log_values().tolist()))

    def table(self) -> list[dict]:
        """Per pool slot: the decayed wins, draws and losses of the bouts fought against it (stand bouts
        excluded) and the score they give."""
        rows = self._wdl[: self._num_slots].tolist()
        out = []
        for k, (w, d, l) in enumerate(rows):
            n = w + d + l
            out.append({"slot": k, "wins": w, "draws": d, "losses": l,
                        "score": (w + 0.5 * d) / n if n > 1e-6 else 0.5})
        return out


# --- Thin terminations: the referee's verdict of this step, by name --------------------------------


def sumo_loss(env) -> torch.Tensor:
    """(n,) bool: the learner went out or down after the settle."""
    return sumo_state(env).loss


def sumo_win(env) -> torch.Tensor:
    """(n,) bool: the opponent went out or down after recent contact, and the learner did not."""
    return sumo_state(env).win


def sumo_void(env) -> torch.Tensor:
    """(n,) bool: the opponent went out or down with no recent contact: no contest."""
    return sumo_state(env).void


def sumo_stall(env) -> torch.Tensor:
    """(n,) bool: no duck-to-duck contact for stall_steps: a draw."""
    return sumo_state(env).stall


stall = sumo_stall  # the termination's cfg key


# --- Rewards (win and loss are the tug's `ended_by` on sumo_win / sumo_loss, wired in env.py) ---------


def draw_reward(env) -> torch.Tensor:
    """(n,) float: 1 on a stall or an unresolved time-up, except on an env's truncated first bout."""
    return sumo_state(env).draw.float()


class PushPotential(ManagerTermBase):
    """(n,): the potential-based push, dPhi/dt with Phi = (r_opp - r_self) / scale: paid for driving
    the opponent towards the edge and for keeping oneself near the centre, and worth nothing over a
    cycle (no pay for shuffling back and forth). Reads the radii the referee measured this step. The
    first step after a reset pays 0: mjlab resets reward terms before it refreshes the kinematics, so
    the previous potential is a NaN sentinel until then (MarkerGround's pattern)."""

    def __init__(self, cfg, env):
        del cfg  # the scale comes with each call
        super().__init__(env)
        self._st = sumo_state(env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)

    def __call__(self, env, scale: float) -> torch.Tensor:
        phi = (self._st.r_opp - self._st.r_self) / scale
        prev = torch.where(self._prev.isnan(), phi, self._prev)
        self._prev.copy_(phi)
        return (phi - prev) / env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._prev[slice(None) if env_ids is None else env_ids] = float("nan")


# --- Critic observations (the actor stays 61-D) ------------------------------------------------------


def sumo_obs(env) -> torch.Tensor:
    """(n, 10): the bout as the critic sees it: own radius / R, the opponent's radius / R, the trunk gap
    (m), sin and cos of the opponent's bearing from the learner's heading, contact now, steps since
    contact / CONTACT_STEPS_NORM, time left (1 - episode_length_buf / max), the opponent's down-hold /
    DOWN_HOLD_STEPS and the learner's own down-hold / DOWN_HOLD_STEPS (each at most 1). The own hold is
    the only place the critic sees the body-on-floor and trunk-height parts of the down rule (the tug's
    critic terms have neither), right where the -20 loss lands. Radii, gap and bearing are measured here
    from the entities: observations run after the resets and the forward pass, when the referee's radii
    are a step old."""
    st = sumo_state(env)
    me, opp = env.scene["robot"].data, env.scene["opponent"].data
    origins = env.scene.env_origins
    p_me, p_opp = me.root_link_pos_w[:, :2], opp.root_link_pos_w[:, :2]
    beta = bearing(p_me, yaw_of(me.root_link_quat_w), p_opp)
    return torch.stack((
        _radius(me, origins) / RING_RADIUS_M,
        _radius(opp, origins) / RING_RADIUS_M,
        (p_opp - p_me).norm(dim=-1),
        torch.sin(beta),
        torch.cos(beta),
        st.contact_now.float(),
        st.steps_since_contact.float() / CONTACT_STEPS_NORM,
        1.0 - env.episode_length_buf.float() / env.max_episode_length,
        (st.down_held_opp.float() / DOWN_HOLD_STEPS).clamp(max=1.0),
        (st.down_held_self.float() / DOWN_HOLD_STEPS).clamp(max=1.0),
    ), dim=-1)


def opp_slot_onehot(env) -> torch.Tensor:
    """(n, P) float: which pool slot this env's opponent plays this bout."""
    st = sumo_state(env)
    return torch.nn.functional.one_hot(st.slot, st.slot_iter.numel()).float()
