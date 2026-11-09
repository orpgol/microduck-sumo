"""The sumo bout's shared state, `env._sumo`: one object the referee, the pilots, the opponent term
and the runner all read, so none of them imports another (INTERFACES.md §1).

The tug keeps its one piece of cross-term state on the env the same way (`env._heading_ref`).
`sumo_state(env)` builds the object on its first call, from any module and at any time, manager
construction included (the observation manager calls every term once to size it, before the
termination manager exists), and returns the same object after. Every field is allocated once and
only ever mutated in place, never rebound, so a term may keep a reference to any of them.

Writers (one per field):
  referee   bout_step, r_self, r_opp, down_held_self, down_held_opp, contact_now,
            steps_since_contact, contact_ever, first_contact_step, first_bout, outcome and the
            verdict flags loss, win, void, stall, draw; it also clears `tainted` at each reset
  opponent  slot, stand (at its reset), tainted (push_snapshot)
  pool      slot_iter, slot_filled (SlotPool, through the opponent term)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from duck_sumo.constants import POOL_SIZE


@dataclass(eq=False)
class SumoState:
    """Per-env (n,) and per-slot (P,) tensors on the env's device. See INTERFACES.md §1."""

    # --- Referee (per env) ---
    bout_step: torch.Tensor            # int32: control steps since this env's last reset (own clock)
    r_self: torch.Tensor               # float32: learner trunk xy distance from the env origin, m
    r_opp: torch.Tensor                # float32: opponent trunk xy distance from the env origin, m
    down_held_self: torch.Tensor       # int32: straight steps the learner has been down
    down_held_opp: torch.Tensor        # int32: straight steps the opponent has been down
    contact_now: torch.Tensor          # bool: the two ducks touch this step
    steps_since_contact: torch.Tensor  # int32: 0 at reset and on every contact step
    contact_ever: torch.Tensor         # bool: the ducks touched at least once this bout
    first_contact_step: torch.Tensor   # int32: bout_step of the first contact, -1 until then
    first_bout: torch.Tensor           # bool: this env's first (truncated) bout, kept out of stats
    tainted: torch.Tensor              # bool: this bout's opponent slot was overwritten mid-bout
    loss: torch.Tensor                 # bool verdicts of this step (see referee.py for the overlap
    win: torch.Tensor                  #   of `draw` with `stall`)
    void: torch.Tensor
    stall: torch.Tensor
    draw: torch.Tensor
    outcome: torch.Tensor              # int8: OUT_* code decided this step, OUT_NONE while running
    # --- Opponent term (per env) ---
    slot: torch.Tensor                 # int64: pool slot this env's opponent plays this bout
    stand: torch.Tensor                # bool: the opponent's pilot commands zero this bout
    # --- Pool (per slot) ---
    slot_iter: torch.Tensor            # int64 (P,): -1 anchor/seed, -2 empty, else learner iteration
    slot_filled: torch.Tensor          # bool (P,)

    @classmethod
    def create(cls, num_envs: int, device, num_slots: int = POOL_SIZE) -> "SumoState":
        """Fresh state: every bout counted as a first bout, no contact, an empty pool."""
        def zeros(dtype, size=num_envs):
            return torch.zeros(size, dtype=dtype, device=device)

        return cls(
            bout_step=zeros(torch.int32),
            r_self=zeros(torch.float32),
            r_opp=zeros(torch.float32),
            down_held_self=zeros(torch.int32),
            down_held_opp=zeros(torch.int32),
            contact_now=zeros(torch.bool),
            steps_since_contact=zeros(torch.int32),
            contact_ever=zeros(torch.bool),
            first_contact_step=torch.full((num_envs,), -1, dtype=torch.int32, device=device),
            first_bout=torch.ones(num_envs, dtype=torch.bool, device=device),
            tainted=zeros(torch.bool),
            loss=zeros(torch.bool),
            win=zeros(torch.bool),
            void=zeros(torch.bool),
            stall=zeros(torch.bool),
            draw=zeros(torch.bool),
            outcome=zeros(torch.int8),
            slot=zeros(torch.int64),
            stand=zeros(torch.bool),
            slot_iter=torch.full((num_slots,), -2, dtype=torch.int64, device=device),
            slot_filled=zeros(torch.bool, num_slots),
        )


def sumo_state(env) -> SumoState:
    """`env._sumo`, created on the first call from env.num_envs and env.device."""
    state = getattr(env, "_sumo", None)
    if state is None:
        state = SumoState.create(env.num_envs, env.device)
        env._sumo = state
    return state
