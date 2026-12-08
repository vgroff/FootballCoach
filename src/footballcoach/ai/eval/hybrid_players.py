"""Hybrid neural / rules players for probes and the UI (agent_plans/phase2_2v2_plan.md
probe P5): what would the network's own play gain from a rules behaviour?

- ``NeuralWithRulesPassesAI``: the network plays, but whenever it has the ball
  and the rules attacker (rules_ai.RulesAttackerAI) decides to pass, that
  PassOrder (a through ball) is played instead.
- ``RulesUntilPossessionAI``: the rules attacker drives the player off the
  ball (support runs, staying onside, receiving) until his first touch; from
  then on the network does.

Both are NeuralPlayerAI subclasses (the network keeps deciding at its own
cadence, so env / UI bookkeeping is unchanged); they only change what is
APPLIED in commit(). The engine executes a player's current_order right
after his commit(), so an order set there takes effect the same tick.
"""
from __future__ import annotations

import logging

from footballcoach.rules_ai import NeuralPlayerAI, RulesAttackerAI

log = logging.getLogger(__name__)


class NeuralWithRulesPassesAI(NeuralPlayerAI):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._rules = RulesAttackerAI()
        self.passes = 0

    def commit(self, player, match, trial_tick: int) -> None:
        from footballcoach.orders import PassOrder

        super().commit(player, match, trial_tick)
        if match.ball.possessed_by == player.player_id and not player.kicked_this_tick:
            saved = player.current_order
            # Only the rules AI's pass / no-pass lines reach the game log: its
            # other decisions (carry, shoot) are not played, logging them would mislead.
            cb = match.log_callback
            if cb is not None:
                match.log_callback = lambda lvl, msg, detail=None: (
                    cb(lvl, msg, detail) if ("no pass" in msg or "through ball" in msg) else None)
            try:
                self._rules.act(player, match, trial_tick)
            finally:
                match.log_callback = cb
            if isinstance(player.current_order, PassOrder) and player.current_order is not saved:
                self.passes += 1
                log.info(f"{player.player_id}: rules through ball to {player.current_order.target_player_id} "
                         f"at t={match.time_s:.2f}s")
            else:
                player.current_order = saved


class RulesUntilPossessionAI(NeuralPlayerAI):
    """``switch_on``: "possession" (default) = the network takes over at his
    first touch; "teammate_kick" = the moment a teammate kicks the ball (a
    pass) -- the network then has to receive it itself."""

    def __init__(self, *args, switch_on: str = "possession", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if switch_on not in ("possession", "teammate_kick"):
            raise ValueError(f"switch_on {switch_on!r}")
        self.switch_on = switch_on
        from footballcoach.ui.scenarios import _IdleFallbackAI
        self._rules = _IdleFallbackAI(RulesAttackerAI())  # never idle, as the training builder wraps it
        self.switched = False
        self._handover = False

    def commit(self, player, match, trial_tick: int) -> None:
        ball = match.ball
        last = match.player_by_id_or_none(ball.last_touched_by_player_id) if ball.last_touched_by_player_id else None
        teammate_kicked = (ball.possessed_by is None and last is not None and last.team == player.team
                           and last.player_id != player.player_id and ball.velocity.length() > 1.0)
        if not self.switched and (ball.possessed_by == player.player_id
                                  or (self.switch_on == "teammate_kick" and teammate_kicked)):
            self.switched = True
            self._handover = True
            self._ticks_since_decision = self.decision_interval_ticks  # the network decides next tick
            log.info(f"{player.player_id}: -> network at t={match.time_s:.2f}s ({self.switch_on})")
        if self.switched:
            if self._handover:
                if self._pending_result is None and self._precomputed_result is None:
                    self._rules.act(player, match, trial_tick)  # keep moving until its first decision
                    self._ticks_since_decision = self.decision_interval_ticks
                    return
                self._handover = False
                player.current_order = None
            super().commit(player, match, trial_tick)
            return
        self._pending_result = None  # drop the network's decision before his first touch
        self._precomputed_result = None
        self._rules.act(player, match, trial_tick)
