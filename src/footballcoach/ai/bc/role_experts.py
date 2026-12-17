"""Rules-AI experts that label a NEURAL player's states in a role-based phase.

For a neural player whose role has BC switched on, ``RulesExpert`` asks that
role's own rules AI (the one the scenario built for it) what it would do at
each of the player's decisions, and labels that order with
``order_labels.order_label`` (nothing in the real match changes).

Rules AIs remember things between decisions: the order they are carrying out
(a run to a target, a shot), and their own fields (the keeper's close-down
commitment and its cooldown, the attacker's progress check). The expert keeps
that memory -- a SHADOW of the order the rules AI would hold, and the AI
object itself -- and keeps it TRUE TO THE EPISODE AS ACTUALLY PLAYED by the
neural player, not to what the expert itself would have done:

- every decision is made on the real current state (the neural player's
  position, the real ball and opponents);
- the shadow order advances on that real state and is dropped when it
  completes or replaced when it hands over (ShootOrder -> MoveOrder), as in
  real rules play;
- a per-AI reconciler (RECONCILERS) corrects the AI's own memory where the
  neural player did something else: e.g. if the expert keeper decided to
  close down but the neural keeper did not, the expert is not left
  "committed"; if the neural keeper closes down on its own, the expert counts
  as committed; the close-down cooldown starts when the NEURAL keeper stops;
  if the neural attacker kicked, the expert's run/shot plan is over.

What the neural player actually did is read from its own last decision
(``NeuralPlayerAI._last_gating``) and the player's real kick count.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from footballcoach.ai.ppo.bc import BCLabel
    from footballcoach.engine.match import Match
    from footballcoach.entities.player import Player


def _unwrap(ai) -> list:
    """[ai, its wrapped inner AI, ...] (scenario wrappers such as
    _IdleFallbackAI keep the real AI in ``_inner``)."""
    chain = [ai]
    while getattr(chain[-1], "_inner", None) is not None:
        chain.append(chain[-1]._inner)
    return chain


def _neural_selected(player) -> Optional[object]:
    """The SelectedAction of the neural player's last decision, or None."""
    g = getattr(player.ai, "_last_gating", None)
    return getattr(g, "selected", None)


# --- reconcilers: correct a rules AI's memory to what the neural player did ---

def _reconcile_keeper(expert: "RulesExpert", player, match) -> None:
    """StagedGoalkeeperAI: its close-down commitment follows the NEURAL
    keeper's own choice (deciding to win the ball = closing down)."""
    from footballcoach.ai.action.gating import SelectedAction
    from footballcoach.orders import GetPossessionOrder

    ai = expert.core
    actual = _neural_selected(player) is SelectedAction.GET_POSSESSION
    was_actual = expert.state.get("actual_closing_down", False)
    if ai._closing_down and not actual:
        # The expert is committed but the neural keeper is not closing down:
        # drop the commitment. If the neural keeper WAS closing down and has
        # now stopped, that stop starts the cooldown; if it never went (the
        # expert only just decided to), there is nothing to cool down from.
        if was_actual:
            ai._close_down_ended_s = match.time_s
        ai._closing_down = False
        if isinstance(expert.shadow, GetPossessionOrder):
            expert.shadow = None
    elif actual and not ai._closing_down:
        # The neural keeper is closing down on its own: as far as the rules
        # keeper's memory goes, it is committed (its keep/exit test applies).
        ai._closing_down = True
        if not isinstance(expert.shadow, GetPossessionOrder):
            expert.shadow = GetPossessionOrder()
    expert.state["actual_closing_down"] = actual


def _reconcile_attacker(expert: "RulesExpert", player, match) -> None:
    """BallCarrierAttackerAI: the rules attacker's run is only ever ended by
    its own shot. If the neural attacker kicked since the last decision and
    the ball has gone (a shot, or a touch it did not recover), the run / shot
    plan is over, as after a rules shot, instead of the expert still running
    its old route. If it kicked but has the ball again (a dribble touch it
    recovered), the run goes on."""
    kicks = player.kick_count
    if kicks > expert.state.get("kick_count", kicks) and match.ball.possessed_by != player.player_id:
        expert.shadow = None
        expert.core._prev_dist_to_target = None
    expert.state["kick_count"] = kicks


def _reconcile_receiver(expert: "RulesExpert", player, match) -> None:
    """BallReceiverThenShootAI (phase 2's interim second attacker,
    agent_plans/phase2_2v2_plan.md): it decides "received" from the REAL
    possession at each call, so that memory follows the neural player by
    itself; after the receipt its embedded carrier AI runs the run / shot
    plan, which ends as in _reconcile_attacker when the neural player kicked
    and the ball has gone."""
    kicks = player.kick_count
    if kicks > expert.state.get("kick_count", kicks) and match.ball.possessed_by != player.player_id:
        expert.shadow = None
        expert.core._carrier_ai._prev_dist_to_target = None
    expert.state["kick_count"] = kicks


# Below this the neural player is not making a run (a walk / standing).
_NOT_RUNNING_SPEED_MPS = 1.0


def _reconcile_rules_attacker(expert: "RulesExpert", player, match) -> None:
    """RulesAttackerAI (phase 2's 2v2 attackers, agent_plans/phase2_2v2_plan.md
    section 3): its on/off-ball choice, carry and possession timers follow the
    REAL possession at each decision, so they track the neural player by
    themselves. What follows its own actions is the embedded carrier plan
    (ended as in _reconcile_attacker when the neural player kicked and the ball
    has gone) and the run-in-behind flag (dropped when the neural player is not
    running: he decides afresh whether to hold or run)."""
    kicks = player.kick_count
    if kicks > expert.state.get("kick_count", kicks) and match.ball.possessed_by != player.player_id:
        expert.shadow = None
        expert.core._carrier_ai._prev_dist_to_target = None
    if expert.core._running and player.speed_mps < _NOT_RUNNING_SPEED_MPS:
        expert.core._running = False
    expert.state["kick_count"] = kicks


def _reconcilers() -> dict:
    from footballcoach.rules_ai import (
        BallCarrierAttackerAI, BallReceiverThenShootAI, Phase1RulesAI, RulesAttackerAI, StagedGoalkeeperAI,
    )
    return {
        StagedGoalkeeperAI: _reconcile_keeper,
        BallCarrierAttackerAI: _reconcile_attacker,
        BallReceiverThenShootAI: _reconcile_receiver,
        RulesAttackerAI: _reconcile_rules_attacker,
        Phase1RulesAI: None,          # decides afresh every call; nothing to reconcile
    }


class RulesExpert:
    """See the module docstring. One per labelled neural player per episode.

    ``label(player, match)`` is a ``bc_label_fn`` (NeuralPlayerAI calls it at
    each of the player's decisions, at the instant its observation is
    encoded)."""

    def __init__(self, rules_ai, opening_order, player) -> None:
        reconcilers = _reconcilers()
        self.ai = rules_ai
        chain = _unwrap(rules_ai)
        self.core = chain[-1]
        if type(self.core) not in reconcilers:
            raise ValueError(f"no BC expert support for {type(self.core).__name__} (add a reconciler, "
                             "or None if it keeps no memory, in role_experts._reconcilers)")
        self._reconcile: Optional[Callable] = reconcilers[type(self.core)]
        # Decide at every call: the expert is asked once per neural decision,
        # which is already the rules AI's own cadence.
        for a in chain:
            if hasattr(a, "decision_interval_ticks"):
                a.decision_interval_ticks = 1
        self.shadow = opening_order
        self.state: dict = {"kick_count": player.kick_count}
        # > 0: the movement label of an off-ball decision is the action to HOLD
        # for this many ticks (ai/bc/held_label.py), not the order's one-tick
        # output. 0 = off.
        self.hold_ticks = 0
        # True: no label (invalid) while the ball is loose from THIS player's own
        # touch -- a dribble touch or his own kick on its way. The 2v2 run rows
        # are meant for a team-mate's pass on its way; the observation cannot
        # tell whose touch it was, the expert can. Without it the carrier was
        # taught the off-ball run (mostly: stand, never kick) right after each
        # of his own dribble touches (agent_plans/passing_2v2.md part 8).
        self.skip_own_loose_ball = False

    def label(self, player: "Player", match: "Match") -> "BCLabel":
        from footballcoach.ai.bc.order_labels import order_label
        from footballcoach.ai.ppo.bc import BCLabel
        from footballcoach.orders import GetPossessionOrder

        if self._reconcile is not None:
            self._reconcile(self, player, match)
        order = self._decide(player, match)
        if order is None:
            self.shadow = None
            return BCLabel.invalid()
        if isinstance(order, GetPossessionOrder):
            # Its possession callback is registered on the player inside each
            # counterfactual and removed again by the restore; let it register
            # afresh every time instead of believing it still is.
            order._callback_registered = False
        own_loose = (self.skip_own_loose_ball and match.ball.possessed_by is None
                     and match.ball.last_touched_by_player_id == player.player_id)
        held = None
        if self.hold_ticks > 0 and match.ball.possessed_by != player.player_id and not own_loose:
            from footballcoach.ai.bc.held_label import held_movement
            held = held_movement(player, match, order, self.hold_ticks)
        label, cf = order_label(player, match, order)
        if held is not None and label.valid:
            import numpy as np
            label.exec_move, label.sprint = held[0], held[1]
            label.move_direction = np.array(held[2:], dtype=np.float32)
        self.shadow = None if cf["completed"] else (cf["order_after"] or order)
        return BCLabel.invalid() if own_loose else label

    def _decide(self, player, match):
        """The rules AI's decision from the shadow order on the real current
        state, with everything the decision may touch restored (it can turn
        the player, draw from match.rng for a shot target, and log)."""
        saved_player, saved_ball = dict(vars(player)), dict(vars(match.ball))
        rng_state, log_cb = match.rng.getstate(), match.log_callback
        offside_state = match.offside_state.copy()   # a decision must not touch offside bookkeeping either
        match.log_callback = None
        player.current_order = self.shadow
        try:
            self.ai.act(player, match, 0)
            return player.current_order
        finally:
            match.rng.setstate(rng_state)
            match.offside_state = offside_state
            match.log_callback = log_cb
            for obj, saved in ((player, saved_player), (match.ball, saved_ball)):
                d = vars(obj)
                for k in [k for k in d if k not in saved]:
                    del d[k]
                d.update(saved)


def pass_teacher_config(phase_config_key: str) -> Optional[dict]:
    """curriculum.<phase>.pass_teacher (off when absent / null): {"model":
    path, "margin", "pessimism", "min_receive_prob", "max_pitch_deg",
    "players", "play_prob", "soft_temperature"}, see PassModelExpert."""
    from footballcoach.ai.config import load_ai_config
    cfg = ((load_ai_config().get("curriculum") or {}).get(phase_config_key) or {}).get("pass_teacher")
    if not cfg:
        return None
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    unknown = set(cfg) - {"model", "margin", "pessimism", "min_receive_prob", "max_pitch_deg", "players", "play_prob",
                         "soft_temperature"}
    if unknown or "model" not in cfg:
        raise ValueError(f"{phase_config_key}.pass_teacher: needs 'model'; unknown key(s) {sorted(unknown)}")
    return cfg


def expert_skip_own_loose_ball(phase_config_key: str) -> bool:
    """curriculum.<phase>.expert_skip_own_loose_ball (default false), see RulesExpert.skip_own_loose_ball."""
    from footballcoach.ai.config import load_ai_config
    return bool(((load_ai_config().get("curriculum") or {}).get(phase_config_key) or {}).get("expert_skip_own_loose_ball"))


def expert_hold_labels(phase_config_key: str) -> bool:
    """curriculum.<phase>.expert_hold_labels (default false), see RulesExpert.hold_ticks."""
    from footballcoach.ai.config import load_ai_config
    return bool(((load_ai_config().get("curriculum") or {}).get(phase_config_key) or {}).get("expert_hold_labels"))


def check_no_played_pass_teacher() -> None:
    """Raise if any curriculum phase plays the pass teacher's kicks
    (pass_teacher.play_prob > 0): only the distill refit may run like that."""
    from footballcoach.ai.config import load_ai_config
    for key, phase in (load_ai_config().get("curriculum") or {}).items():
        teacher = phase.get("pass_teacher") if isinstance(phase, dict) else None
        if teacher and float(teacher.get("play_prob") or 0.0) > 0.0:
            raise ValueError(f"curriculum.{key}.pass_teacher.play_prob > 0 is for --distill-pretrain-only: the recorded "
                             "actions would not be the ones played. Set pass_teacher to null for PPO.")


class PassModelExpert(RulesExpert):
    """RulesExpert for an attacker who has a teammate, except ON THE BALL: there
    the pass model (ai/bc/pass_model.py, agent_plans/passing_2v2.md) decides.
    When it prefers a pass by ``margin`` while the teammate is onside, the label
    is that kick, marked with the ``pass_`` head; otherwise the label is invalid
    (the refit keeps its network teacher on those rows). Off the ball and in
    trials without a teammate: the rules AI's own label, unchanged.

    ``players`` (ids, default all attackers): who gets pass labels; the model
    was trained on the opening carrier ("attacker") only. The others keep the
    network teacher on the ball (invalid label).

    ``play`` (rolled per episode by role_env from ``play_prob``): the labelled
    kick is also PLAYED instead of the network's own (``override_gating``, a
    NeuralPlayerAI.gating_override), so the teammate meets real passes to run
    onto while the network cannot pass yet. Refit only: the recorded action is
    the network's, so PPO must never see such episodes (train.py refuses).

    ``soft_temperature`` T (config, None = off): every on-ball decision with
    the teammate onside is labelled with the model's best kick, and ``pass_``
    / ``kick_this_tick`` = sigmoid((score - margin) / T) instead of a hard 1
    above the margin and an invalid label below it (score = the kick's goal
    chance minus the carrier's own play). A hard 0/1 step taught from a few
    thousand rows left the refit's kick gate at ~0.5 on both sides of it
    (agent_plans/passing_2v2.md part 11). Only kicks above the margin are
    played (``play``)."""

    def __init__(self, rules_ai, opening_order, player, cfg: dict, play: bool = False) -> None:
        super().__init__(rules_ai, opening_order, player)
        self._cfg = cfg
        self.play = play
        self._kick: Optional[dict] = None    # the last decision's wanted pass

    def override_gating(self, gating) -> None:
        """In place: this decision's kick becomes the wanted pass, if any."""
        if not self.play or self._kick is None:
            return
        import math

        import numpy as np
        k, c = self._kick, math.cos(self._kick["pitch"])
        gating.kick_this_tick = True
        gating.kick_direction = np.array([c * math.cos(k["yaw"]), c * math.sin(k["yaw"]), math.sin(k["pitch"])],
                                         dtype=np.float32)
        gating.kick_power_fraction = k["power"]
        gating.kick_spin_coeffs = None       # no spin

    def label(self, player: "Player", match: "Match") -> "BCLabel":
        label = super().label(player, match)   # always asked: its memory follows the episode
        self._kick = None
        if match.ball.possessed_by != player.player_id:
            return label
        wanted_of = self._cfg.get("players")
        kick = self._pass(player, match) if wanted_of is None or player.player_id in wanted_of else None
        if kick is None:
            from footballcoach.ai.ppo.bc import BCLabel
            return BCLabel.invalid()
        temp = self._cfg.get("soft_temperature")
        if temp is None:
            self._kick = kick
            return self._pass_label(player, match, kick)
        import math
        z = (kick["score"] - float(self._cfg.get("margin", 0.1))) / float(temp)
        self._kick = kick if z > 0.0 else None
        return self._pass_label(player, match, kick, 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z)))))

    def _pass(self, player, match) -> Optional[dict]:
        import numpy as np
        from footballcoach.ai.bc.pass_model import load_pass_model
        from footballcoach.engine.offside import attacking_direction_sign
        from footballcoach.rules_ai import RulesAttackerAI

        mates = [p for p in match.players if p.team == player.team and p is not player and not p.is_goalkeeper]
        opps = [p for p in match.players if p.team != player.team]
        keepers = [p for p in opps if p.is_goalkeeper]
        outfield = [p for p in opps if not p.is_goalkeeper]
        if len(mates) != 1 or len(keepers) != 1 or len(outfield) != 1 or not isinstance(self.core, RulesAttackerAI):
            return None
        beyond = self.core._beyond_line(mates[0], match)
        if beyond >= 0.0:
            return None     # offside if played now
        seed = int(abs(player.position.x * 1e4)) * 1_000_003 + int(abs(player.position.y * 1e4)) + match.tick_index
        c = self._cfg
        return load_pass_model(str(c["model"])).choose(
            {"carrier": player, "mate": mates[0], "defender": outfield[0], "keeper": keepers[0]},
            attacking_direction_sign(player.team), beyond, match.time_s, match.pitch.half_length, match.pitch.half_width,
            np.random.default_rng(seed), margin=float(c.get("margin", 0.1)), pessimism=float(c.get("pessimism", 1.0)),
            min_receive_prob=float(c.get("min_receive_prob", 0.0)), max_pitch_deg=c.get("max_pitch_deg"),
            always=c.get("soft_temperature") is not None)

    @staticmethod
    def _pass_label(player, match, kick: dict, p: float = 1.0) -> "BCLabel":
        import math

        import numpy as np

        from footballcoach.ai.bc.order_labels import _ai_type_of, _opponent_ai_type
        from footballcoach.ai.ppo.bc import BCLabel
        c = math.cos(kick["pitch"])
        return BCLabel(
            pass_=p, kick_this_tick=p,
            kick_direction=np.array([c * math.cos(kick["yaw"]), c * math.sin(kick["yaw"]), math.sin(kick["pitch"])],
                                    dtype=np.float32),
            kick_power_fraction=kick["power"], kick_spin=np.zeros(3, dtype=np.float32),
            ai_type=_ai_type_of(player.ai), opponent_ai_type=_opponent_ai_type(player, match),
            heading_sin=math.sin(player.heading_rad), heading_cos=math.cos(player.heading_rad),
        )
