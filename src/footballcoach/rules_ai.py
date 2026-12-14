"""Rules-based AI controllers.

Each class is a ``PlayerAI`` subclass — assign one to ``player.ai`` and
``Match.step()`` will call ``ai.act(player, match, tick)`` automatically
every physics tick.

Classes:
  Phase1RulesAI           — chase ball; when possessed, sprint to opponent box entry
  StagedGoalkeeperAI      — wait until goal-centre MoveOrder completes, then SaveOrder
  BallCarrierAttackerAI   — move to goal; switch to ShootOrder when progress stalls
  PassReceiverAI          — continue on current order until ball within radius, then GetPossession
  BallReceiverThenShootAI — wait for ball receipt, set up shot/run, then delegate
  SprintWaypointAI        — issue sequential MoveOrders along a waypoint list
  StopWhenIdleAI          — issue StopOrder whenever there's no active order; reusable
                            fallback so a player with a single fire-and-forget order
                            (KickOrder/PassOrder/...) decelerates to a stop afterward
                            instead of coasting forever on stale velocity
  NeuralPlayerAI          — wraps a PPO network; samples every N ticks, exposes
                            last_transition for the rollout buffer
  HybridPlayerAI          — NeuralPlayerAI + two independent human-override
                            channels: order override (issue_order) and
                            decision-neuron override (set_decision_override)
"""
from __future__ import annotations

import dataclasses
import math
import random

from footballcoach.config import load_orders_config, require_section
from footballcoach.entities.player import Player, PlayerAI, PlayerState, Team
from footballcoach.engine.match import Match
from footballcoach.engine.movement import effective_acceleration, effective_top_speed, sprint_eta
from footballcoach.mathutils import Vector3
from footballcoach.mathutils.tolerances import GEOM_ZERO_EPS
from footballcoach.orders import (
    plan_through_balls,
    GetPossessionOrder,
    MoveOrder,
    PassOrder,
    SaveOrder,
    ShootOrder,
    StopOrder,
)


def _opponent_clearly_wins_loose_ball_race(
    player: Player, match: Match, give_up_margin: float,
) -> "tuple[bool, Player | None, float | None]":
    """True (plus the winning opponent and their ETA) iff a real
    (non-immobile) opponent's sprint-ETA to the loose ball is COMFORTABLY
    better than ours -- i.e. self_eta > opp_eta * give_up_margin.
    give_up_margin > 1.0 means the opponent must be at least that much
    faster than merely tying us before we treat the race as lost.

    Deliberately a STRICTER bar than OrderLayerParams.sprint_to_ball_
    clearance_margin's own race check (which is built to say "sprint"
    liberally, not "give up" liberally) -- jockeying away from a genuinely
    contestable ball instead of contesting it would be a real net loss, not
    a gain, so this must only fire when the race is clearly lost, not
    merely close.

    Immobile opponents (opp.ai is None) are skipped entirely -- they can
    never truly "win" a race in the sense that matters here (they'd just
    coast to a stop near the ball, not actually control it purposefully).

    Returns (won, winning_opponent, winning_opponent_eta_to_ball) --
    (False, None, None) if no opponent clearly wins. The ETA is returned so
    _dynamic_jockey_target can reuse the exact same "opponent's ETA to the
    loose ball" figure as its own reachability bar, rather than a second,
    potentially-diverging solve.
    """
    ball_pos = match.ball.position
    dist_self = (ball_pos - player.position).length()
    self_top = effective_top_speed(match.movement_params, player.attributes.top_speed, player.stamina, has_ball=False)
    self_accel = effective_acceleration(match.movement_params, player.attributes.acceleration, player.stamina)
    self_eta = sprint_eta(dist_self, player.speed_mps, self_top, self_accel)

    for opp in match.players:
        if opp.player_id == player.player_id or opp.team == player.team or opp.ai is None:
            continue
        dist_opp = (ball_pos - opp.position).length()
        opp_top = effective_top_speed(match.movement_params, opp.attributes.top_speed, opp.stamina, has_ball=False)
        opp_accel = effective_acceleration(match.movement_params, opp.attributes.acceleration, opp.stamina)
        opp_eta = sprint_eta(dist_opp, opp.speed_mps, opp_top, opp_accel)
        if self_eta > opp_eta * give_up_margin:
            return True, opp, opp_eta
    return False, None, None


def _dynamic_jockey_target(
    player: Player, match: Match, opp: Player, opp_eta_to_ball: float,
    blend_candidates: "tuple[float, ...]",
) -> Vector3:
    """Defensive position between the loose ball and where `opp` will run
    once they gain possession -- approximated as their own scoring-box
    target point (_nearest_box_point, the SAME target Phase1RulesAI itself
    aims for once IT has the ball), since every opponent modelled here
    behaves deterministically on pickup (runs straight for its own box).

    Tries each candidate blend (0.0 = stand on the ball / most attacking,
    1.0 = stand on the opponent's own box target / most defensive) in the
    GIVEN order, and picks the first one reachable in sprint-ETA <=
    opp_eta_to_ball -- i.e. the first (by caller-chosen priority) position
    still reachable BEFORE the opponent actually gets the ball and starts
    running with it. The live config orders candidates ascending (most
    attacking/closest-to-ball first, escalating toward more defensive
    positions only if that isn't reachable in time) -- a caller preference,
    not something this function assumes. Falls back to whichever candidate
    has the LOWEST sprint-ETA (i.e. is actually closest to the player right
    now) if none qualify -- NOT simply the first-tried candidate: blend
    interpolates between the ball and the opponent's box target, so which
    candidate is geometrically nearest the player depends on where the
    player is currently standing relative to that line, not on try order. A
    middle blend value can easily be closer than either end.

    Called fresh from decide() every decision tick, not cached -- ball and
    opponent state keep changing, and Phase1RulesAI.decide() is deliberately
    memoryless/idempotent (see its own docstring).
    """
    self_top = effective_top_speed(match.movement_params, player.attributes.top_speed, player.stamina, has_ball=False)
    self_accel = effective_acceleration(match.movement_params, player.attributes.acceleration, player.stamina)
    ball_pt = match.ball.position
    opp_target_pt = _nearest_box_point(opp, match)

    closest_target = ball_pt
    closest_eta = float("inf")
    for blend in blend_candidates:
        target = ball_pt + (opp_target_pt - ball_pt) * blend
        dist = (target - player.position).length()
        self_eta = sprint_eta(dist, player.speed_mps, self_top, self_accel)
        if self_eta <= opp_eta_to_ball:
            return target
        if self_eta < closest_eta:
            closest_eta = self_eta
            closest_target = target
    return closest_target


def _default_decision_interval_ticks() -> int:
    """Ticks between decisions for rules-based AI, defaulting to MATCH the
    real trained policy's own decision cadence -- ai_config.json's
    observation.decision_interval_s / observation.sim_dt_s, computed exactly
    the way ScenarioEnv itself derives _ticks_per_decision for NeuralPlayerAI
    -- rather than a separately maintained number in some other config file
    that could silently drift out of sync with it. (0.239s / 0.06s -> 4
    ticks as of this writing.)"""
    from footballcoach.ai.config import load_ai_config
    cfg = load_ai_config()["observation"]
    return max(1, round(float(cfg["decision_interval_s"]) / float(cfg["sim_dt_s"])))


class _RulesBasedAI(PlayerAI):
    """Shared base for every rules-based AI in this module.

    Subclasses implement ``decide(player, match, trial_tick)`` (NOT
    ``act()`` -- see PlayerAI's own docstring for why) and get decision-
    cadence throttling for free, with no per-subclass boilerplate: ``act()``
    itself lives once, here, inherited unchanged by everyone below.

    ``decision_interval_ticks=None`` (the default for every rules-based AI
    constructor in this file) resolves to ``_default_decision_interval_
    ticks()`` -- the real trained policy's own cadence -- rather than
    "every tick" the way a bare PlayerAI defaults; pass an explicit value
    to override. This throttles WHICH order/target/sprint-flag the AI
    holds, not the continuous steering underneath it -- Match._process_
    orders calls order.execute() unconditionally every tick regardless of
    this cadence, so movement itself never freezes (see PlayerAI's own
    docstring for the full reasoning)."""

    def __init__(self, decision_interval_ticks: int | None = None) -> None:
        # True = the interval is the trained cadence counted in TRAINING ticks,
        # so a match ticked at another rate must rescale it
        # (retime_rules_ais); an explicit interval is the caller's own.
        self.uses_default_interval = decision_interval_ticks is None
        super().__init__(
            decision_interval_ticks=(
                decision_interval_ticks if decision_interval_ticks is not None
                else _default_decision_interval_ticks()
            )
        )

    def act(self, player: Player, match: Match, trial_tick: int) -> None:
        if player.current_order is None:
            # No order in effect at all -- never something to wait out the
            # decision interval for. Throttling is only meant to gate
            # "should I RECONSIDER my current order" (see this class's own
            # docstring); "should I even HAVE an order" is not optional --
            # a rules-based AI with current_order=None just sits there
            # (Match._process_orders skips execute() entirely when order is
            # None, leaving desired_speed_mode unset -- the player coasts
            # on stale velocity, same as a human letting go of the
            # controls). Confirmed a real bug via direct trace: an order
            # that self-completes mid-interval (e.g. GetPossessionOrder
            # reporting done the instant has_ball is confirmed, which can
            # land on any tick, not just a decision tick) left the player
            # coasting for up to decision_interval_ticks-1 ticks before the
            # next SCHEDULED decision, even though "I have no order" is
            # exactly the situation this AI exists to never leave
            # unresolved. Force a decision now, and resync the cadence
            # counter to it (not the original schedule) so the next
            # ROUTINE reconsideration is a full interval from this forced
            # one, not from wherever the old schedule happened to land.
            self._ticks_since_decision = 0
            self.decide(player, match, trial_tick)
            return
        super().act(player, match, trial_tick)


def retime_rules_ais(match: Match) -> None:
    """Give every rules AI in ``match`` (also inside scenario wrappers and the
    hybrid probe players) the trained decision interval in SECONDS at the
    match's own tick, ``match.dt_s``. The UI calls this after setting its tick
    rate: the default interval is counted in training ticks (0.04 s), which at
    the app's 60 Hz made the rules AIs decide every 0.1 s instead of 0.24 s.
    AIs given an explicit interval keep it. Call before the first step."""
    from footballcoach.ai.config import load_ai_config
    interval_s = float(load_ai_config()["observation"]["decision_interval_s"])
    ticks = max(1, round(interval_s / match.dt_s))
    for p in match.players:
        stack = [p.ai]
        while stack:
            ai = stack.pop()
            if ai is None:
                continue
            if isinstance(ai, _RulesBasedAI) and ai.uses_default_interval:
                ai.decision_interval_ticks = ticks
                ai._ticks_since_decision = ticks  # decide on the first tick, as when built
            stack.extend([getattr(ai, "_inner", None), getattr(ai, "_rules", None)])


class Phase1RulesAI(_RulesBasedAI):
    """Chase ball; when possessed, sprint toward the closest point on/in the
    opponent box (deterministic -- the true nearest point on the box
    rectangle to wherever we are, not a random point and not always the
    near edge).  Team-aware via player.team."""

    def decide(self, player: Player, match: Match, trial_tick: int) -> None:
        # Always recompute target_position fresh on every call -- decide()
        # is deliberately memoryless/idempotent given the current player/
        # match state, rather than locking a target in once and holding it
        # for the order's whole lifetime. A prior version only recomputed
        # the target when the order TYPE changed (or, for GetPossessionOrder,
        # when `sprint` flipped) -- confirmed via
        # tests/ai_scenario/test_rules_ai_fresh_vs_persistent_equivalence.py
        # to make a genuinely continuous, persistent Phase1RulesAI diverge
        # measurably (within a few seconds) from bc.py's phase1_labels(),
        # which asks a BRAND NEW Phase1RulesAI instance what it would do
        # once per real decision, with no memory of any previously-locked
        # target -- exactly the mechanism DAgger's rollout labelling and
        # PPO's on-policy BC-aux-loss both rely on. Always recomputing
        # removes the discrepancy at the source (this shared decision
        # function) instead of adding statefulness to every label-generation
        # call site that queries it. Order objects are still only
        # RECREATED (and the transition logged) when the order TYPE
        # actually changes -- recomputing target_position on an unchanged
        # order type is not itself a state transition worth logging.
        if match.ball.possessed_by == player.player_id:
            # Have the ball — run toward the closest point on the box
            # rectangle (deterministic: no rng draw here -- see
            # rng_state_before_kick_noise's docstring in
            # test_rules_ai_nn_replay_equivalence.py for why an order-layer
            # rng draw here was a real source of real/shadow replay
            # divergence whenever it landed on the same tick as another
            # rng-consuming physics event, e.g. a tackle roll).
            if not isinstance(player.current_order, MoveOrder):
                match._log_debug(f"[AI] {player.player_id}: MoveOrder (box run)")
            player.current_order = MoveOrder(
                target_position=_nearest_box_point(player, match),
                sprint=True,
                push_kick_enabled=True,
            )
        else:
            # Don't have the ball. If the ball has NEVER been touched yet
            # this match (the opening scramble) and a real (non-immobile)
            # opponent will clearly beat us to it, position defensively
            # ("jockey") instead of committing to a likely-hopeless chase --
            # see JockeyParams' own docstring for exactly what "clearly beat
            # us" and the target position mean. Deliberately restricted to
            # the opening scramble only, via Ball.last_touched_by_player_id
            # (None until the very first touch, by either side, then set
            # forever after -- Match._set_possession's single authoritative
            # write-path for this fact): once the ball has been live in play
            # at all, giving up on a loose-ball race and retreating instead
            # of contesting it is a real net loss, not the same "clearly
            # hopeless, no point chasing" situation the opening scramble is.
            # This check is itself a pure function of (player, match) -- no
            # new instance state -- so it stays consistent with decide()'s
            # own memoryless contract (see this method's own docstring
            # above).
            if match.ball.possessed_by is None and match.ball.last_touched_by_player_id is None:
                jp = match.jockey_params
                opponent_wins, winning_opp, opp_eta = _opponent_clearly_wins_loose_ball_race(
                    player, match, jp.give_up_margin,
                )
                if opponent_wins:
                    target = _dynamic_jockey_target(player, match, winning_opp, opp_eta, jp.blend_candidates)
                    if not isinstance(player.current_order, MoveOrder):
                        match._log_info(f"[AI] {player.player_id}: MoveOrder (jockey)")
                    player.current_order = MoveOrder(
                        target_position=target, sprint=True, max_speed_on_arrival_mps=0.0,
                    )
                    return

            # Chase it.  Recalculate sprint every tick so the decision
            # tracks changing distances.
            #
            # Against an immobile opponent (can never move or contest the
            # ball), _should_sprint_to_ball's opponent-relative race check
            # is structurally always "no threat, jog is fine" -- but that's
            # wrong here: it also throttles the chase back to a ball THIS
            # player just push-kicked away, which is exactly when speed
            # matters most. Confirmed empirically: one kick, then ~16.6s of
            # JOG-paced chasing back to the player's own kicked ball before
            # recatching it, in a real traced episode. Skip the race check
            # entirely and always sprint when the opponent can't threaten.
            opponent_is_immobile = any(
                opp.player_id != player.player_id and opp.team != player.team and opp.ai is None
                for opp in match.players
            )
            should_sprint = opponent_is_immobile or _should_sprint_to_ball(player, match)
            # Push-kick target: same nearest-point-on-box logic as the
            # has-ball branch above, and the SAME field GetPossessionOrder
            # shares with MoveOrder (orders.py's _try_push_kick).
            if not isinstance(player.current_order, GetPossessionOrder):
                match._log_info(f"[AI] {player.player_id}: GetPossession")
            player.current_order = GetPossessionOrder(
                sprint=should_sprint,
                target_position=_nearest_box_point(player, match),
                push_kick_enabled=True,
            )


class StopWhenIdleAI(PlayerAI):
    """Reusable fallback: whenever the player has no active order, issues a
    ``StopOrder`` so they decelerate to a standstill through their normal
    braking physics, rather than coasting forever on stale velocity.

    ``Match._apply_movement`` deliberately leaves velocity/heading untouched
    on any tick with no movement intent set (``desired_speed_mode is None``)
    — that's a real signal used elsewhere (e.g. BC label generation) to mean
    "no order was in effect this tick", so the engine can't just always
    auto-brake there. For a player driven by a single fire-and-forget order
    (``KickOrder``, ``PassOrder``, a self-cancelling ``SaveOrder``, ...) with
    no AI to decide what's next, that gap is permanent rather than momentary
    — assign this class as ``player.ai`` (instead of leaving ``ai=None``) to
    close it. Any richer AI wanting the same "stop when there's nothing else
    to do" fallback (e.g. after a one-off task completes) can reuse the same
    one-line pattern directly in its own ``act()`` — see ``PassReceiverAI``.
    """

    def act(self, player: Player, match: Match, trial_tick: int) -> None:
        if player.current_order is None:
            player.current_order = StopOrder()


class CarryThenPassAI(PlayerAI):
    """Scripted passer (the UI 2v2, the through-ball tuning): carry the ball
    toward ``carry_target`` for ``delay_s`` (0 = pass on the first tick), then
    play ONE ``PassOrder`` to ``receiver_id`` (a through ball when
    ``through_ball`` is set, else the ordinary led pass scaled by
    ``power_multiplier``), then stop. If the ball is lost before the pass, it
    just stops."""

    def __init__(self, receiver_id: str, carry_target: Vector3, delay_s: float = 0.0,
                 through_ball=None, power_multiplier: float = 1.0) -> None:
        self.receiver_id = receiver_id
        self.carry_target = carry_target
        self.delay_s = delay_s
        self.through_ball = through_ball
        self.power_multiplier = power_multiplier
        self._passed = False
        self._start_s = None  # match time of the first act() (the UI's match.step() has no trial tick)

    def act(self, player: Player, match: Match, trial_tick: int) -> None:
        if not self._passed and match.ball.possessed_by == player.player_id:
            if self._start_s is None:
                self._start_s = match.time_s
            if match.time_s - self._start_s >= self.delay_s:
                receiver = match.player_by_id(self.receiver_id)
                player.current_order = PassOrder(
                    target_position=receiver.position, target_player_id=self.receiver_id,
                    power_multiplier=self.power_multiplier, through_ball=self.through_ball,
                )
                self._passed = True
            elif not isinstance(player.current_order, MoveOrder):
                player.current_order = MoveOrder(target_position=self.carry_target, sprint=False)
            return
        if not self._passed:
            # Lost the ball before passing: stop carrying toward goal.
            self._passed = True
            player.current_order = StopOrder()
        elif player.current_order is None:
            player.current_order = StopOrder()


_BOX_AIM_SHRINK_FRAC = 0.05  # aim at a box 5% smaller than the real one, not
# right on its true edges -- a corner target (esp. the end-line edge, which
# IS the pitch boundary) is delicate: small overshoot/timing variance can
# carry the ball past the real line. Shrinking the box uniformly around its
# own center pulls every edge a bit inward, trading a negligible amount of
# box depth/width for a real margin of error. Simple deliberately -- not a
# per-axis "nudge 1m in whichever direction" special case.


def _nearest_box_point(player: Player, match: Match) -> Vector3:
    """Nearest point on/in a box 5% smaller than the real opponent box
    (see _BOX_AIM_SHRINK_FRAC) to the player's current position --
    independently clamp x and y to that shrunk box's own range. Clamping x
    to ONLY the near edge is wrong whenever the player already happens to
    be within the box's x-range (e.g. gained possession already deep
    upfield) -- that would send them back out to the shallow edge first, a
    visibly backwards detour instead of the true shortest path in.
    Team-aware via player.team. Used as the shared target for both the
    has-ball box-run MoveOrder and the pre-possession GetPossessionOrder
    push-kick (see Phase1RulesAI.act())."""
    pitch = match.pitch
    half_box_w = (pitch.box_width_m / 2.0) * (1.0 - _BOX_AIM_SHRINK_FRAC)
    if player.team == Team.LEFT:
        box_x_min = pitch.half_length - pitch.box_length_m
        box_x_max = pitch.half_length
    else:
        box_x_min = -pitch.half_length
        box_x_max = -(pitch.half_length - pitch.box_length_m)
    box_center_x = (box_x_min + box_x_max) / 2.0
    half_box_length = (box_x_max - box_x_min) / 2.0 * (1.0 - _BOX_AIM_SHRINK_FRAC)
    box_x_min = box_center_x - half_box_length
    box_x_max = box_center_x + half_box_length
    target_x = max(box_x_min, min(box_x_max, player.position.x))
    target_y = max(-half_box_w, min(half_box_w, player.position.y))
    return Vector3(target_x, target_y, 0.0)


def _should_sprint_to_ball(player: Player, match: Match) -> bool:
    """Return True if any active opponent would reach the ball before us at jog pace.

    Compares each opponent's sprint ETA to the ball against our own jog ETA.
    If even one opponent can beat us while they sprint and we jog, we sprint.
    Falls back to sprinting when no opponents are present (safe default).
    """
    ball_pos = match.ball.position
    dist_self = (ball_pos - player.position).length()
    if dist_self < 0.1:
        return False  # already at the ball

    jog_speed = effective_top_speed(
        match.movement_params,
        player.attributes.top_speed,
        player.stamina,
        has_ball=False,
    ) * 0.5
    jog_speed = max(jog_speed, 0.1)
    # Self ETA at jog: already moving (use current speed, capped to jog target)
    self_v0 = min(player.speed_mps, jog_speed)
    # No accel shortcut for jog — treat as cruising at jog_speed from v0
    eta_self_jog = dist_self / jog_speed if self_v0 >= jog_speed else sprint_eta(
        dist_self, self_v0, jog_speed,
        effective_acceleration(match.movement_params, player.attributes.acceleration, player.stamina),
    )

    has_opponents = False
    for opp in match.players:
        if opp.player_id == player.player_id:
            continue
        if opp.team == player.team:
            continue
        if opp.state == PlayerState.INACTIVE_TACKLED:
            continue
        has_opponents = True
        dist_opp = (ball_pos - opp.position).length()
        opp_v_top = max(
            effective_top_speed(
                match.movement_params,
                opp.attributes.top_speed,
                opp.stamina,
                has_ball=False,
            ),
            0.1,
        )
        opp_accel = effective_acceleration(
            match.movement_params, opp.attributes.acceleration, opp.stamina,
        )
        opp_eta = sprint_eta(dist_opp, opp.speed_mps, opp_v_top, opp_accel)
        if opp_eta * match.order_params.sprint_to_ball_clearance_margin < eta_self_jog:
            return True  # opponent wins the race if we jog

    # Sprint if the ball is heading out of bounds before we can jog there.
    ball_vel_xy = match.ball.velocity.xy()
    ball_speed_xy = ball_vel_xy.length()
    if ball_speed_xy > 0.5 and match.ball.possessed_by is None:
        pitch = match.pitch
        t_out = float("inf")
        bx, by = match.ball.position.x, match.ball.position.y
        vx, vy = ball_vel_xy.x, ball_vel_xy.y
        if abs(vx) > 1e-6:
            tx = ((pitch.half_length if vx > 0 else -pitch.half_length) - bx) / vx
            if tx > 0:
                t_out = min(t_out, tx)
        if abs(vy) > 1e-6:
            ty = ((pitch.half_width if vy > 0 else -pitch.half_width) - by) / vy
            if ty > 0:
                t_out = min(t_out, ty)
        if t_out * match.order_params.sprint_to_ball_clearance_margin < eta_self_jog:
            return True  # ball leaves play before we can jog there

    # No opponents present — default to sprinting.
    return has_opponents is False


_GK_PARKED_TOLERANCE_M = 0.5  # matches MoveOrder's widened arrival tolerance for max_speed_on_arrival_mps=0.0


class StagedGoalkeeperAI(_RulesBasedAI):
    """GK AI: jogs to goal centre, then reacts to shots.

    Enters SaveOrder only when the ball's trajectory is aimed at the GK's goal
    (linear projection to the goal-line x).  Exits SaveOrder as soon as the ball
    becomes possessed by anyone — even an attacker receiving a pass — and jogs
    back to goal centre.  Once parked at goal centre it faces outfield (see
    ``_outfield_heading``) rather than whatever heading the final approach
    step happened to leave it at.

    Closing down (orders.json goalkeeper_ai, added 2026-11-16): a keeper that
    only reacts to loose balls can be dribbled past into the net. It commits
    to winning the ball (GetPossessionOrder, the rules defender's carrier
    chase and tackle) when an opponent has the ball within
    close_down_entry_dist_m of goal centre and no outfield teammate is nearer
    the goal than the carrier. Once committed it stays committed while an
    opponent holds the ball, or the ball is loose, within the larger
    close_down_exit_dist_m (the last-line check is not re-tested), so it does
    not flip back and forth. It returns to goalkeeping at once when the ball
    is loose and heading for goal (a shot: SaveOrder), or when it or a
    teammate wins the ball; after leaving it waits close_down_cooldown_s
    before it can commit again. The entry distance is deliberately short:
    measured on 2000 rules-vs-rules 1v2 seeds, closing down anywhere in the
    box turned 182 saves into goals (the rules attacker shoots, and an
    off-line keeper is out of position), while within ~6 m the rules
    attacker's outcomes are unchanged and a dribbling attacker is stopped.
    """

    def __init__(self, jog_to_centre: bool = True, decision_interval_ticks: int | None = None) -> None:
        super().__init__(decision_interval_ticks=decision_interval_ticks)
        self._jog_to_centre = jog_to_centre  # kept for API compat; behaviour unchanged
        self._closing_down = False
        self._close_down_ended_s = float("-inf")

    def _goal_centre(self, player: Player, match: Match) -> Vector3:
        from footballcoach.entities.player import Team
        if player.team == Team.LEFT:
            return match.pitch.left_goal_centre
        return match.pitch.right_goal_centre

    def _outfield_heading(self, player: Player) -> float:
        """Heading facing away from the GK's own goal line, into the pitch."""
        from footballcoach.entities.player import Team
        return 0.0 if player.team == Team.LEFT else math.pi

    def _ball_aimed_at_goal(self, player: Player, match: Match) -> bool:
        """True if the loose ball's straight-line path projects into the goal
        mouth (engine/goalkeeping.ball_aimed_at_goal, shared with the keeper's
        save-target shaping)."""
        from footballcoach.engine.goalkeeping import ball_aimed_at_goal
        return ball_aimed_at_goal(match, player.team)

    def _face_outfield_if_parked(self, player: Player, match: Match) -> None:
        """If already stationary at goal centre, snap heading to face outfield.

        Physics never turns a stationary player (no movement intent to turn
        towards), so without this the GK keeps whatever heading its last
        approach step happened to leave it at -- including, by default,
        heading_rad=0.0 (facing +x), which for a Team.RIGHT GK means facing
        straight into their own net.
        """
        target = self._goal_centre(player, match)
        dist = player.position.xy().distance_to(target.xy())
        if dist <= _GK_PARKED_TOLERANCE_M and player.speed_mps < 0.05:
            player.heading_rad = self._outfield_heading(player)

    def _close_down_cfg(self) -> dict:
        return require_section(load_orders_config(), "goalkeeper_ai", "orders.json")

    def _guard_target(self, player: Player, match: Match) -> Vector3:
        """Where the keeper stands when not saving or closing down: goal centre,
        or -- with orders.json goalkeeper_ai.angle_positioning -- on the line
        from goal centre toward the ball, off its line by angle_advance_fraction
        of the ball's distance (capped at angle_advance_max_m), while the ball
        is within angle_activate_dist_m."""
        centre = self._goal_centre(player, match)
        cfg = self._close_down_cfg()
        if not cfg["angle_positioning"]:
            return centre
        b = match.ball.position
        dx, dy = b.x - centre.x, b.y - centre.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6 or dist > float(cfg["angle_activate_dist_m"]):
            return centre
        adv = min(float(cfg["angle_advance_max_m"]), float(cfg["angle_advance_fraction"]) * dist)
        tx, ty = centre.x + dx / dist * adv, centre.y + dy / dist * adv
        # Never behind the goal line (a ball wide of the post can point the
        # line backwards): keep the spot at least 0.3 m in front of it.
        inward = 1.0 if centre.x < 0 else -1.0
        if (tx - centre.x) * inward < 0.3:
            tx = centre.x + inward * 0.3
        return Vector3(tx, ty, 0.0)

    def _guard(self, player: Player, match: Match) -> None:
        """Angle-positioning mode only: hold the guard spot (``_guard_target``),
        re-targeted every decision as the ball moves. Settled there it stops
        (StopOrder keeps movement intent set) and faces the ball."""
        cfg = self._close_down_cfg()
        target = self._guard_target(player, match)
        dist = player.position.xy().distance_to(target.xy())
        if dist <= _GK_PARKED_TOLERANCE_M and player.speed_mps < 0.3:
            if not isinstance(player.current_order, StopOrder):
                player.current_order = StopOrder()
            b = match.ball.position
            player.heading_rad = math.atan2(b.y - player.position.y, b.x - player.position.x)
            return
        player.current_order = MoveOrder(
            target_position=target, sprint=bool(cfg["angle_sprint"]), max_speed_on_arrival_mps=0.0,
        )

    def _opponent_carrier(self, player: Player, match: Match) -> Player | None:
        holder = match.ball.possessed_by
        if holder is None or holder == player.player_id:
            return None
        carrier = match.player_by_id_or_none(holder)
        return carrier if carrier is not None and carrier.team != player.team else None

    def _should_start_closing_down(self, player: Player, match: Match) -> bool:
        """Entry test (see the class docstring): enabled, out of cooldown, an
        opponent has the ball within the entry distance of goal centre, and no
        outfield teammate is nearer the goal than the carrier."""
        cfg = self._close_down_cfg()
        if not cfg["close_down_carrier_in_box"]:
            return False
        if match.time_s - self._close_down_ended_s < float(cfg["close_down_cooldown_s"]):
            return False
        carrier = self._opponent_carrier(player, match)
        if carrier is None:
            return False
        goal = self._goal_centre(player, match).xy()
        carrier_dist = carrier.position.xy().distance_to(goal)
        if carrier_dist > float(cfg["close_down_entry_dist_m"]):
            return False
        return not any(
            p.team == player.team and not p.is_goalkeeper and p.player_id != player.player_id
            and p.position.xy().distance_to(goal) < carrier_dist
            for p in match.players
        )

    def _should_keep_closing_down(self, player: Player, match: Match) -> bool:
        """Stay committed while an opponent holds the ball, or the ball is loose
        but not heading for goal, within the exit distance of goal centre."""
        ball = match.ball
        exit_dist = float(self._close_down_cfg()["close_down_exit_dist_m"])
        goal = self._goal_centre(player, match).xy()
        if ball.possessed_by is not None:
            carrier = self._opponent_carrier(player, match)
            return carrier is not None and carrier.position.xy().distance_to(goal) <= exit_dist
        if self._ball_aimed_at_goal(player, match):
            return False
        return ball.position.xy().distance_to(goal) <= exit_dist

    def decide(self, player: Player, match: Match, trial_tick: int) -> None:
        ball = match.ball

        if self._closing_down:
            if self._should_keep_closing_down(player, match):
                if not isinstance(player.current_order, GetPossessionOrder):
                    player.current_order = GetPossessionOrder()
                return
            # Back to goalkeeping: drop the chase and let the branches below
            # pick SaveOrder (a shot) or the walk back to goal centre.
            self._closing_down = False
            self._close_down_ended_s = match.time_s
            if isinstance(player.current_order, GetPossessionOrder):
                player.current_order = None
            match._log_debug(f"[AI] {player.player_id}: stop closing down")
        elif self._should_start_closing_down(player, match):
            self._closing_down = True
            player.current_order = GetPossessionOrder()
            match._log_debug(f"[AI] {player.player_id}: closing down {ball.possessed_by}")
            return

        # Ball is held by anyone → cease SaveOrder and jog back to goal centre.
        if ball.possessed_by is not None:
            if self._close_down_cfg()["angle_positioning"]:
                self._guard(player, match)
            elif isinstance(player.current_order, SaveOrder):
                target = self._goal_centre(player, match)
                player.current_order = MoveOrder(
                    target_position=target, sprint=False, max_speed_on_arrival_mps=0.0,
                )
                match._log_debug(f"[AI] {player.player_id}: back to goal centre (ball possessed)")
            elif player.current_order is None:
                # Idle while someone else has the ball (e.g. the attacker's
                # build-up run) -- same fallback as the "ball loose but not
                # threatening" branch below: park at goal centre if not
                # already there, otherwise just fix heading. Every player
                # needs an active order/AI setting movement intent every
                # tick (see Match._apply_movement) -- previously this branch
                # only fixed heading once already parked and left the GK
                # with no order (and thus no intent) the rest of the time.
                target = self._goal_centre(player, match)
                dist = player.position.xy().distance_to(target.xy())
                if dist <= _GK_PARKED_TOLERANCE_M and player.speed_mps < 0.05:
                    self._face_outfield_if_parked(player, match)
                else:
                    player.current_order = MoveOrder(
                        target_position=target, sprint=False, max_speed_on_arrival_mps=0.0,
                    )
            return

        # Ball is loose — enter SaveOrder if aimed at our goal.
        if self._ball_aimed_at_goal(player, match):
            if not isinstance(player.current_order, SaveOrder):
                _gk = self._close_down_cfg()
                player.current_order = SaveOrder(
                    auto_sprint=True,
                    snap=bool(_gk.get("save_snap", True)),
                    arrival_brake=bool(_gk.get("save_arrival_brake", False)),
                    arrival_brake_offset_m=float(_gk.get("save_arrival_brake_offset_m", 0.0)),
                    settle_radius_m=float(_gk.get("save_settle_radius_m", 0.0)),
                    lead_velocity_s=float(_gk.get("save_lead_velocity_s", 0.0)),
                    settle_speed_s=float(_gk.get("save_settle_speed_s", 0.0)),
                )
                match._log_info(f"[AI] {player.player_id}: SaveOrder")
            return

        # Ball is loose but not threatening — fill None with goal-centre jog
        # (or track the angle, with angle positioning).
        if self._close_down_cfg()["angle_positioning"] and not isinstance(player.current_order, SaveOrder):
            self._guard(player, match)
            return
        if player.current_order is None:
            target = self._goal_centre(player, match)
            dist = player.position.xy().distance_to(target.xy())
            if dist <= _GK_PARKED_TOLERANCE_M and player.speed_mps < 0.05:
                self._face_outfield_if_parked(player, match)
            else:
                player.current_order = MoveOrder(
                    target_position=target, sprint=False, max_speed_on_arrival_mps=0.0,
                )


class BallCarrierAttackerAI(_RulesBasedAI):
    """Ball carrier runs toward goal; if their MoveOrder progress stalls
    (distance to target starts increasing), the order completes, or the
    player is already at least as close to goal as the MoveOrder's own
    target (see below), switches to a ShootOrder.

    The shot target is resolved lazily via ``resolve_aim_point()`` -- see
    its docstring: pass a fixed ``aim_point`` for deterministic behaviour
    (tests, or scenarios that don't want smart aiming), or leave it ``None``
    (default) to pick a live, goalkeeper-aware corner at the moment of
    shooting via ``shot_selection.choose_shot_target()``.
    """

    def __init__(
        self, aim_point: Vector3 | None = None, power_fraction: float = 0.9,
        decision_interval_ticks: int | None = None,
    ) -> None:
        super().__init__(decision_interval_ticks=decision_interval_ticks)
        self.aim_point = aim_point
        self.power_fraction = power_fraction
        self._prev_dist_to_target: float | None = None

    def _goal_centre(self, player: Player, match: Match) -> Vector3:
        return match.pitch.right_goal_centre if player.team == Team.LEFT else match.pitch.left_goal_centre

    def resolve_aim_point(self, player: Player, match: Match) -> Vector3:
        """Returns the fixed ``aim_point`` given at construction, if any;
        otherwise computes a smart, goalkeeper-aware corner live (see
        ``shot_selection.choose_shot_target``) using the shooter's and
        opposing goalkeeper's CURRENT positions -- called right at the
        moment of shooting, not baked in at scenario-build time, so it
        reacts to how the play has actually developed."""
        if self.aim_point is not None:
            return self.aim_point
        from footballcoach.shot_selection import choose_shot_target
        gk = next((p for p in match.players if p.team != player.team and p.is_goalkeeper), None)
        return choose_shot_target(player, self.power_fraction, gk, match.pitch, match.rng)

    def decide(self, player: Player, match: Match, trial_tick: int) -> None:
        if match.ball.possessed_by != player.player_id:
            self._prev_dist_to_target = None
            # This AI only manages the "carrying the ball" phase -- whoever
            # doesn't have the ball needs SOME fallback so they still have
            # movement intent every tick (see Match._apply_movement). A
            # caller that wants this player actively doing something else
            # while not carrying (chasing, marking, ...) should give them an
            # order for that themselves; this is just the safe default.
            if player.current_order is None:
                player.current_order = StopOrder()
            return
        order = player.current_order
        if isinstance(order, MoveOrder):
            # Repulsion steering (see steering.py) can push the ball carrier
            # around an obstacle in a way that carries them closer to goal
            # than the MoveOrder's own target -- e.g. dodging wide of a
            # defender overshoots the intended run. Continuing to chase the
            # now-relatively-behind target would mean moving BACKWARDS
            # (away from goal) just to satisfy the literal waypoint. Once
            # that happens there's no reason to keep running: shoot from
            # here instead, same as a normal arrival/stall. Measured against
            # true goal centre (not the eventual shot target, which may be
            # an off-centre corner picked only once shooting is decided).
            goal_centre = self._goal_centre(player, match)
            goal_dist = player.position.xy().distance_to(goal_centre.xy())
            target_goal_dist = order.target_position.xy().distance_to(goal_centre.xy())
            if goal_dist <= target_goal_dist:
                player.current_order = ShootOrder(
                    aim_point=self.resolve_aim_point(player, match), power_fraction=self.power_fraction,
                    compensate_for_run=False,
                )
                match._log_info(f"[AI] {player.player_id}: ShootOrder (overtook move target)")
                return
            dist = player.position.xy().distance_to(order.target_position.xy())
            prev = self._prev_dist_to_target
            self._prev_dist_to_target = dist
            if prev is not None and dist > prev:
                player.current_order = ShootOrder(
                    aim_point=self.resolve_aim_point(player, match), power_fraction=self.power_fraction,
                    compensate_for_run=False,
                )
                match._log_info(f"[AI] {player.player_id}: ShootOrder (stalled)")
        elif order is None:
            self._prev_dist_to_target = None
            player.current_order = ShootOrder(
                aim_point=self.resolve_aim_point(player, match), power_fraction=self.power_fraction,
                compensate_for_run=False,
            )
            match._log_info(f"[AI] {player.player_id}: ShootOrder")


class PassReceiverAI(PlayerAI):
    """Continues on whatever order the player currently holds until the loose
    ball comes within ``get_possession_radius_m``, then switches to
    ``GetPossessionOrder``.  Once possession is gained, delegates to
    ``after_receipt_ai`` (if provided) for all subsequent ticks; if no
    ``after_receipt_ai`` was given, falls back to ``StopWhenIdleAI``'s
    behaviour (decelerate to a standstill via ``StopOrder``) so the receiver
    doesn't coast forever on stale velocity once ``GetPossessionOrder``
    completes.

    Typical usage — pair with an initial ``MoveOrder`` set at scenario-build
    time so the receiver runs toward a useful position and only commits to
    chasing the ball when it is realistically catchable::

        receiver.current_order = MoveOrder(target_position=..., sprint=True)
        receiver.ai = PassReceiverAI(get_possession_radius_m=8.0,
                                     after_receipt_ai=BallCarrierAttackerAI(aim))
    """

    def __init__(
        self,
        get_possession_radius_m: float = 8.0,
        after_receipt_ai: "PlayerAI | None" = None,
    ) -> None:
        self.get_possession_radius_m = get_possession_radius_m
        self.after_receipt_ai = after_receipt_ai
        self._switched_to_gp = False
        self._received = False

    def act(self, player: Player, match: Match, trial_tick: int) -> None:
        if self._received:
            if self.after_receipt_ai is not None:
                self.after_receipt_ai.act(player, match, trial_tick)
            elif player.current_order is None:
                player.current_order = StopOrder()
            return

        if match.ball.possessed_by == player.player_id:
            self._received = True
            return

        if not self._switched_to_gp:
            ball_dist = (match.ball.position - player.position).length()
            if ball_dist <= self.get_possession_radius_m:
                player.current_order = GetPossessionOrder(sprint=True)
                self._switched_to_gp = True


class BallReceiverThenShootAI(PlayerAI):
    """AI for a player waiting to receive a pass, then shooting or running.

    Phase 1: continues on whatever order the player holds at build time;
    switches to ``GetPossessionOrder`` when the ball comes within
    ``get_possession_radius_m`` (default 8 m).
    Phase 2: once possession is gained, either shoots immediately or runs
    ``run_fraction`` of the way toward the goal first.
    Phase 3: delegates to ``BallCarrierAttackerAI`` for the rest.
    """

    def __init__(
        self,
        goal_aim_point: Vector3 | None = None,
        shoot_immediately: bool = False,
        run_fraction: float = 0.3,
        power_fraction: float = 0.85,
        get_possession_radius_m: float = 8.0,
    ) -> None:
        """``goal_aim_point``: fixed shot target, or ``None`` (default) for
        a live, goalkeeper-aware corner pick at the moment of shooting --
        see ``BallCarrierAttackerAI.resolve_aim_point()``, which this class
        delegates to via its internal ``_carrier_ai``."""
        self.goal_aim_point = goal_aim_point
        self._shoot_immediately = shoot_immediately
        self._run_fraction = run_fraction
        self._get_possession_radius_m = get_possession_radius_m
        self._received = False
        self._switched_to_gp = False
        self._carrier_ai = BallCarrierAttackerAI(goal_aim_point, power_fraction=power_fraction)

    def act(self, player: Player, match: Match, trial_tick: int) -> None:
        if not self._received:
            if match.ball.possessed_by == player.player_id:
                self._received = True
                if self._shoot_immediately:
                    player.current_order = ShootOrder(
                        aim_point=self._carrier_ai.resolve_aim_point(player, match),
                        power_fraction=self._carrier_ai.power_fraction,
                        compensate_for_run=False,
                    )
                    match._log_info(f"[AI] {player.player_id}: ShootOrder (immediate)")
                else:
                    # goal centre (not the eventual shot target -- see
                    # resolve_aim_point) just to gauge how far to run first.
                    goal_x = self._carrier_ai._goal_centre(player, match).x
                    run_target = Vector3(
                        player.position.x
                        + (goal_x - player.position.x) * self._run_fraction,
                        player.position.y,
                        0.0,
                    )
                    player.current_order = MoveOrder(target_position=run_target, sprint=True)
                    match._log_debug(f"[AI] {player.player_id}: MoveOrder (pre-shot run)")
            elif not self._switched_to_gp:
                ball_dist = (match.ball.position - player.position).length()
                if ball_dist <= self._get_possession_radius_m:
                    player.current_order = GetPossessionOrder(sprint=True)
                    self._switched_to_gp = True
                    match._log_info(f"[AI] {player.player_id}: GetPossession (ball nearby)")
        self._carrier_ai.act(player, match, trial_tick)


def _rules_attacker_cfg() -> dict:
    return require_section(load_orders_config(), "rules_attacker", "orders.json")


class RulesAttackerAI(_RulesBasedAI):
    """One rules AI for EVERY attacker, on or off the ball, any number of
    attackers (agent_plans/phase2_2v2_plan.md section 3). Roles swap freely:
    whoever has the ball runs the on-ball logic, everyone else the off-ball
    logic, decided afresh every decision tick.

    On the ball: carry toward goal (BallCarrierAttackerAI's carry-then-shoot
    rules, delegated); shoot at once inside ``shoot_now_goal_dist_m``; after
    ``min_carry_s``, pass a through ball (PassOrder.through_ball,
    engine/through_ball.py) to the teammate with the best chance when it beats
    the carrier's own by ``pass_advantage_m`` (``pass_advantage_urgent_m``
    when the receiver is about to run offside), the receiver is onside
    (engine/offside.py's line, single source) and no opponent can get to the
    ball first.

    Off the ball (a teammate has it): hold just onside of the line, then run
    in behind on a lane away from the carrier (a sprinting MoveOrder with no
    arrival speed, so the through-ball planner predicts the run and its
    braking overrun); drop back if offside. Loose ball: a teammate's pass is
    received inside ``receive_radius_m`` (as PassReceiverAI); any other loose
    ball is chased by the closest attacker. A RESTRICTED player (offside at a
    teammate's touch) never goes for the ball: he moves back onside.
    Opponent has the ball: the closest attacker presses.

    Deterministic: no rng draws of its own (shooting uses
    choose_shot_target's existing draw, as BallCarrierAttackerAI). All
    thresholds in orders.json "rules_attacker"; ``through_ball`` overrides
    that section's ThroughBallParams (the UI 2v2 menu)."""

    def __init__(self, through_ball=None, decision_interval_ticks: int | None = None) -> None:
        super().__init__(decision_interval_ticks=decision_interval_ticks)
        from footballcoach.engine.through_ball import ThroughBallParams
        self.cfg = _rules_attacker_cfg()
        tb = self.cfg["through_ball"]
        self.through_ball = through_ball or ThroughBallParams(
            arrival_speed_mps=float(tb["arrival_speed_mps"]), lead_scale=float(tb["lead_scale"]),
            max_lead_s=float(tb["max_lead_s"]), pitch_margin_m=float(tb["pitch_margin_m"]),
        )
        self._carrier_ai = BallCarrierAttackerAI(power_fraction=float(self.cfg["shot_power_fraction"]))
        self._carry_start_s: float | None = None
        self._team_poss_start_s: float | None = None
        self._last_carrier_id: str | None = None
        self._running = False
        # Diagnostics (tests / the rules-vs-rules check): the last decision taken.
        self.last_decision: str = ""
        self.no_pass_reason: str = ""
        self._last_no_pass_logged: str | None = None

    # --- geometry helpers ---------------------------------------------------
    @staticmethod
    def _sign(player: Player) -> int:
        return 1 if player.team == Team.LEFT else -1

    @staticmethod
    def _goal_centre(player: Player, match: Match) -> Vector3:
        return match.pitch.right_goal_centre if player.team == Team.LEFT else match.pitch.left_goal_centre

    def _line_x(self, player: Player, match: Match) -> float:
        from footballcoach.engine.offside import offside_line_x
        return offside_line_x(match.players, player.team, match.ball.position.x, match.pitch.half_length)

    def _beyond_line(self, p: Player, match: Match) -> float:
        from footballcoach.engine.offside import offside_line_distance
        return offside_line_distance(p, match.players, match.ball.position.x, match.pitch.half_length)

    def _chance(self, pos: Vector3, player: Player, match: Match) -> float:
        """q(pos) = -distance to goal + space_weight * min(nearest outfield opponent, cap)."""
        goal = self._goal_centre(player, match)
        cap = float(self.cfg["space_cap_m"])
        opp = [o for o in match.players if o.team != player.team and not o.is_goalkeeper
               and o.state == PlayerState.ACTIVE]
        space = min((o.position.xy().distance_to(pos.xy()) for o in opp), default=cap)
        return -pos.xy().distance_to(goal.xy()) + float(self.cfg["space_weight"]) * min(space, cap)

    @staticmethod
    def _sprint_eta(p: Player, dist: float, match: Match) -> float:
        mp = match.movement_params
        top = effective_top_speed(mp, p.attributes.top_speed, p.stamina, has_ball=False,
                                  is_goalkeeper=p.is_goalkeeper)
        acc = effective_acceleration(mp, p.attributes.acceleration, p.stamina, p.is_goalkeeper)
        return sprint_eta(dist, p.speed_mps, top, acc)

    @staticmethod
    def _ticks_to_next_decision(p: Player) -> int:
        """Ticks until ``p``'s AI next decides (it reacts to a kick no sooner):
        read from the AI's own cadence counter (rules and network AIs alike,
        through scenario wrappers). At least 1: a kick this tick is seen at
        the next decision at the earliest."""
        ai = p.ai
        while ai is not None:
            if hasattr(ai, "decision_interval_ticks") and hasattr(ai, "_ticks_since_decision"):
                return max(1, int(ai.decision_interval_ticks) - int(ai._ticks_since_decision))
            ai = getattr(ai, "_inner", None)
        return 1

    def _eta_to(self, p: Player, tx: float, ty: float, reach: float, match: Match) -> float:
        """Time for ``p`` to get within ``reach`` of (tx, ty) after a kick NOW:
        until his next decision he keeps his current velocity; then only his
        velocity component TOWARD the point counts (running away, he first
        brakes to a stop at the engine's braking rate, drifting further away),
        and he sprints the rest (movement.sprint_eta: flat acceleration to top
        speed). The perpendicular part of his velocity is ignored (generous to
        him)."""
        mp = match.movement_params
        top = effective_top_speed(mp, p.attributes.top_speed, p.stamina, has_ball=False,
                                  is_goalkeeper=p.is_goalkeeper)
        acc = effective_acceleration(mp, p.attributes.acceleration, p.stamina, p.is_goalkeeper)
        brake = acc * mp.standstill_decel_multiplier
        delay = self._ticks_to_next_decision(p) * match.dt_s
        x = p.position.x + p.velocity.x * delay
        y = p.position.y + p.velocity.y * delay
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy) - reach
        if dist <= 0.0:
            return delay
        ux, uy = dx / (dist + reach), dy / (dist + reach)
        v_par = p.velocity.x * ux + p.velocity.y * uy
        if v_par >= 0.0:
            return delay + sprint_eta(dist, v_par, top, acc)
        t_stop = -v_par / max(brake, GEOM_ZERO_EPS)
        drift = v_par * v_par / (2.0 * max(brake, GEOM_ZERO_EPS))
        return delay + t_stop + sprint_eta(dist + drift, 0.0, top, acc)

    # --- on the ball ----------------------------------------------------------
    def _pass_is_safe(self, passer: Player, plan, match: Match) -> bool:
        return self._pass_unsafe_reason(passer, plan, match) is None

    def _pass_unsafe_reason(self, passer: Player, plan, match: Match) -> "str | None":
        """None when the pass is safe, else why not (for the no-pass log)."""
        margin = float(self.cfg["opponent_eta_margin_s"])
        clearance = float(self.cfg["lane_clearance_m"])
        a = passer.position.xy()
        b = plan.aim_point.xy()
        abx, aby = b.x - a.x, b.y - a.y
        ab_len2 = abx * abx + aby * aby
        # The receiver gets to the meeting point at travel_time * lead_scale
        # (he runs onto it); every opponent must be clearly later than him,
        # counting his reach (a keeper claims with his hands).
        receiver_t = plan.travel_time_s * max(self.through_ball.lead_scale, 1.0)
        after = float(self.cfg["opponent_after_receiver_margin_s"])
        opponents = [o for o in match.players if o.team != passer.team and o.state == PlayerState.ACTIVE]
        # The meeting point: name the opponent who would get there FIRST (not
        # just the first one listed who beats the receiver).
        first = None
        for o in opponents:
            reach = float(self.cfg["keeper_reach_m"] if o.is_goalkeeper else self.cfg["outfield_reach_m"])
            eta = self._eta_to(o, b.x, b.y, reach, match)
            if eta < receiver_t + after and (first is None or eta < first[0]):
                first = (eta, o)
        if first is not None:
            return f"{'keeper' if first[1].is_goalkeeper else first[1].player_id} gets to the meeting point first"
        for o in opponents:
            who = "keeper" if o.is_goalkeeper else o.player_id
            if ab_len2 > GEOM_ZERO_EPS:
                ox, oy = o.position.x - a.x, o.position.y - a.y
                u = max(0.0, min(1.0, (ox * abx + oy * aby) / ab_len2))
                cx, cy = a.x + abx * u, a.y + aby * u
                perp = math.hypot(o.position.x - cx, o.position.y - cy)
                if 0.0 < u < 1.0 and perp <= clearance:
                    return f"{who} standing in the lane"
                if self._eta_to(o, cx, cy, clearance, match) < plan.travel_time_s * u - margin:
                    return f"{who} cuts the lane"
        return None

    def _best_pass(self, player: Player, match: Match):
        """(PassOrder, advantage) for the best safe, onside teammate, or None.
        ``self.no_pass_reason`` is set to why there is none (the no-pass log)."""
        import collections
        cfg = self.cfg
        own_q = self._chance(player.position, player, match)
        sign = self._sign(player)
        onside_margin = float(cfg["onside_margin_m"])
        min_goalward = float(cfg["through_ball_min_receiver_goalward_mps"])
        best = None
        reasons: "collections.Counter[str]" = collections.Counter()
        best_short = None  # (adv, need) of the best safe pass below the threshold
        for mate in match.players:
            if (mate.team != player.team or mate.player_id == player.player_id or mate.is_goalkeeper
                    or mate.state != PlayerState.ACTIVE):
                continue
            beyond = self._beyond_line(mate, match)
            if beyond > -onside_margin:
                reasons[f"{mate.player_id} offside / within {onside_margin:g} m of the line ({beyond:+.1f} m)"] += 100
                continue  # offside (or too close to it) at the moment of the pass
            # Only a runner already moving toward goal (at least a little) gets
            # a through ball (user, 2026-12-08).
            g = self._goal_centre(mate, match)
            gx, gy = g.x - mate.position.x, g.y - mate.position.y
            gl = math.hypot(gx, gy)
            goalward = (mate.velocity.x * gx + mate.velocity.y * gy) / gl if gl > GEOM_ZERO_EPS else 0.0
            if goalward < min_goalward:
                reasons[f"{mate.player_id} not running toward goal ({goalward:+.1f} m/s)"] += 100
                continue
            urgent = beyond + sign * mate.velocity.x * float(cfg["urgency_lookahead_s"]) > -onside_margin
            need = float(cfg["pass_advantage_urgent_m"] if urgent else cfg["pass_advantage_m"])
            # The planner's meeting point for each travel-time cap (shorter =
            # earlier on the run); keep the safe one with the best chance.
            arrivals = [self.through_ball.arrival_speed_mps] + [
                float(a) for a in cfg["extra_arrival_speeds_mps"] if float(a) != self.through_ball.arrival_speed_mps]
            leads = [self.through_ball.lead_scale] + [
                float(x) for x in cfg["extra_lead_scales"] if float(x) != self.through_ball.lead_scale]
            tbs = [dataclasses.replace(self.through_ball, arrival_speed_mps=arrival, lead_scale=lead,
                                       max_lead_s=min(float(lead_s), self.through_ball.max_lead_s),
                                       break_extra_angles_deg=tuple(cfg["break_extra_angles_deg"]))
                   for arrival in arrivals for lead in leads for lead_s in cfg["max_lead_candidates_s"]]
            breaks = self._will_break(mate, match)
            plans = plan_through_balls(player, mate, match, tbs, breaks)  # all variants in one batch
            for tb, plan in zip(tbs, plans):
                order = PassOrder(target_position=mate.position, target_player_id=mate.player_id, through_ball=tb,
                                  receiver_breaks=breaks)
                if plan is None:
                    reasons["no reachable meeting point"] += 1
                    continue
                if plan.arrival_speed_mps > float(cfg["max_arrival_speed_mps"]):
                    reasons["ball would arrive too fast"] += 1
                    continue
                if match.pitch.half_length - sign * plan.aim_point.x < float(cfg["min_meeting_goal_line_m"]):
                    reasons["meeting point too close to the goal line"] += 1
                    continue
                unsafe = self._pass_unsafe_reason(player, plan, match)
                if unsafe is not None:
                    reasons[unsafe] += 1
                    continue
                adv = self._chance(plan.aim_point, player, match) - own_q
                if adv >= need and (best is None or adv > best[1]):
                    best = (order, adv)
                elif adv < need and (best_short is None or adv > best_short[0]):
                    best_short = (adv, need)
        if best is not None:
            self.no_pass_reason = ""
        elif best_short is not None:
            self.no_pass_reason = f"safe pass but not better enough (advantage {best_short[0]:.1f} < {best_short[1]:.1f} m)"
        elif reasons:
            self.no_pass_reason = reasons.most_common(1)[0][0]
        else:
            self.no_pass_reason = "no teammate"
        return best

    def _log_no_pass(self, player: Player, match: Match, reason: str) -> None:
        """Game-log line when the reason for not passing CHANGES (user,
        2026-12-08). Compared without its numbers (a distance or speed that
        moves every tick is the same reason), shown with them."""
        import re
        key = re.sub(r"\(.*?\)", "", reason).strip()
        if key != self._last_no_pass_logged:
            self._last_no_pass_logged = key
            if reason:
                match._log_info(f"[AI] {player.player_id}: no pass -- {reason}")

    def _on_ball(self, player: Player, match: Match, trial_tick: int) -> None:
        if self._carry_start_s is None:
            self._carry_start_s = match.time_s
        order = player.current_order
        if isinstance(order, (ShootOrder, PassOrder)):
            return
        if match.time_s - self._carry_start_s >= float(self.cfg["min_carry_s"]):
            best = self._best_pass(player, match)
            if best is not None:
                player.current_order = best[0]
                self.last_decision = f"pass->{best[0].target_player_id}"
                self._last_no_pass_logged = None
                match._log_info(
                    f"[AI] {player.player_id}: through ball to {best[0].target_player_id} (adv {best[1]:.1f})")
                return
            self._log_no_pass(player, match, self.no_pass_reason)
        else:
            self._log_no_pass(player, match, f"carrying (< {float(self.cfg['min_carry_s']):g} s)")
        goal = self._goal_centre(player, match)
        goal_dist = player.position.xy().distance_to(goal.xy())
        if goal_dist <= float(self.cfg["shoot_now_goal_dist_m"]):
            player.current_order = ShootOrder(
                aim_point=self._carrier_ai.resolve_aim_point(player, match),
                power_fraction=self._carrier_ai.power_fraction, compensate_for_run=False,
            )
            self.last_decision = "shoot"
            return
        if not isinstance(order, MoveOrder):
            keep = float(self.cfg["carry_target_goal_dist_m"])
            frac = max(0.0, (goal_dist - keep) / max(goal_dist, GEOM_ZERO_EPS))
            target = Vector3(player.position.x + (goal.x - player.position.x) * frac,
                             player.position.y + (goal.y - player.position.y) * frac, 0.0)
            player.current_order = MoveOrder(target_position=target, sprint=True)
            self.last_decision = "carry"
        # BallCarrierAttackerAI's shoot-on-arrival / stall / overtake rules.
        self._carrier_ai.decide(player, match, trial_tick)
        if isinstance(player.current_order, ShootOrder):
            self.last_decision = "shoot"

    # --- off the ball -----------------------------------------------------------
    def _closest_attacker_to_ball(self, player: Player, match: Match) -> bool:
        ball = match.ball.position.xy()
        mates = [p for p in match.players if p.team == player.team and not p.is_goalkeeper
                 and p.state == PlayerState.ACTIVE and not match.offside_state.is_restricted(p.player_id)]
        if not mates:
            return False
        best = min(mates, key=lambda p: (p.position.xy().distance_to(ball), p.player_id))
        return best.player_id == player.player_id

    @staticmethod
    def _move(player: Player, target: Vector3, sprint: bool, arrival: float | None) -> None:
        cur = player.current_order
        if (isinstance(cur, MoveOrder) and cur.sprint == sprint and cur.max_speed_on_arrival_mps == arrival
                and cur.target_position.xy().distance_to(target.xy()) < 0.5):
            return  # the same order: keep its progress state
        player.current_order = MoveOrder(target_position=target, sprint=sprint, max_speed_on_arrival_mps=arrival)

    def _drop_onside(self, player: Player, match: Match) -> None:
        x = self._line_x(player, match) - self._sign(player) * float(self.cfg["support"]["hold_behind_line_m"])
        self._move(player, Vector3(x, player.position.y, 0.0), sprint=True, arrival=0.0)

    def _will_break(self, mate: Player, match: Match) -> bool:
        """True when ``mate`` is not already running forward hard (a holding
        runner): a pass to him is planned for a runner who breaks when it is
        played (PassOrder.receiver_breaks)."""
        from footballcoach.engine.movement import effective_top_speed
        top = effective_top_speed(match.movement_params, mate.attributes.top_speed, mate.stamina, has_ball=False)
        forward = self._sign(mate) * mate.velocity.x
        return forward < float(self.cfg["support"]["running_forward_fraction"]) * top

    def _support(self, player: Player, carrier: Player, match: Match) -> None:
        sup = self.cfg["support"]
        sign = self._sign(player)
        beyond = self._beyond_line(player, match)
        if sup.get("mode", "timed") == "timed":
            # Hold just onside of the line (tracking it as it moves), in a lane
            # away from the carrier; the run is made when the ball is played
            # (decide()'s loose-ball branch), never before -- so he is onside
            # at the pass.
            self._running = False
            sep = float(sup["lane_min_sep_from_carrier_m"])
            y = player.position.y
            if abs(y - carrier.position.y) < sep:
                y = carrier.position.y + (sep if y >= carrier.position.y else -sep)
            lim = float(sup["lane_max_abs_y_m"])
            y = max(-lim, min(lim, y))
            # Timing: hang back hold_behind_line_m while the carrier settles,
            # then (once the team has had the ball creep_start_s) creep up to
            # creep_behind_line_m behind the line -- moving toward goal, still
            # onside, when the pass comes.
            start = self._team_poss_start_s if self._team_poss_start_s is not None else match.time_s
            creeping = match.time_s - start >= float(sup["creep_start_s"])
            behind = float(sup["creep_behind_line_m"] if creeping else sup["hold_behind_line_m"])
            x = self._line_x(player, match) - sign * behind
            far = abs(player.position.x - x) > float(sup["hold_sprint_if_off_by_m"])
            self._move(player, Vector3(x, y, 0.0), sprint=far, arrival=0.0)
            self.last_decision = "creep" if creeping else "hold"
            return
        if self._running and beyond > 0.0:
            self._running = False  # ran offside without a pass: drop back
        if not self._running and beyond <= -float(sup["restart_run_onside_margin_m"]):
            start = self._team_poss_start_s if self._team_poss_start_s is not None else match.time_s
            carrier_goal = carrier.position.xy().distance_to(self._goal_centre(player, match).xy())
            if (match.time_s - start >= float(sup["run_trigger_possession_s"])
                    or carrier_goal <= float(sup["run_trigger_goal_dist_m"])):
                self._running = True
        # Lane: own y, kept away from the carrier, clamped.
        sep = float(sup["lane_min_sep_from_carrier_m"])
        y = player.position.y
        if abs(y - carrier.position.y) < sep:
            y = carrier.position.y + (sep if y >= carrier.position.y else -sep)
        lim = float(sup["lane_max_abs_y_m"])
        y = max(-lim, min(lim, y))
        if self._running:
            x = sign * match.pitch.half_length - sign * float(sup["run_end_goal_dist_m"])
            if sign * (player.position.x - x) >= -float(sup["run_end_reached_m"]):
                # Run done (reached or overrunning its end): pull up there,
                # rather than turning back to the point.
                if not (isinstance(player.current_order, MoveOrder)
                        and player.current_order.max_speed_on_arrival_mps == 0.0):
                    player.current_order = MoveOrder(target_position=player.position, sprint=True,
                                                     max_speed_on_arrival_mps=0.0)
                self.last_decision = "run_end"
                return
            self._move(player, Vector3(x, y, 0.0), sprint=True, arrival=None)
            self.last_decision = "run"
        else:
            x = self._line_x(player, match) - sign * float(sup["hold_behind_line_m"])
            self._move(player, Vector3(x, y, 0.0), sprint=False, arrival=0.0)
            self.last_decision = "hold"

    def _best_placed_receiver(self, player: Player, kicker: Player, match: Match) -> bool:
        """Am I the unrestricted teammate (not the kicker) who can intercept
        the loose ball soonest? ETA = straight-line sprint to the engine's
        intercept point (Match._intercept_target, ball deceleration included)."""
        from footballcoach.engine.movement import effective_top_speed
        ball = match.ball
        decel = match.interception_params.assumed_ball_decel_mps2

        def eta(p: Player) -> float:
            target = match._intercept_target(p, ball.position, ball.velocity, target_decel_mps2=decel)
            top = effective_top_speed(match.movement_params, p.attributes.top_speed, p.stamina, has_ball=False)
            return p.position.xy().distance_to(target.xy()) / max(top, GEOM_ZERO_EPS)

        mates = [p for p in match.players if p.team == player.team and not p.is_goalkeeper
                 and p.player_id != kicker.player_id and p.state == PlayerState.ACTIVE
                 and not match.offside_state.is_restricted(p.player_id)]
        if not mates:
            return False
        best = min(mates, key=lambda p: (eta(p), p.player_id))
        return best.player_id == player.player_id

    def _track_possession(self, player: Player, carrier: Player | None, match: Match) -> None:
        """Team-possession clock for the run trigger; resets the run when the
        other team gets the ball."""
        if carrier is None:
            return
        prev = match.player_by_id_or_none(self._last_carrier_id) if self._last_carrier_id else None
        if carrier.team == player.team:
            if prev is None or prev.team != player.team:
                self._team_poss_start_s = match.time_s
        else:
            self._team_poss_start_s = None
            self._running = False
        self._last_carrier_id = carrier.player_id

    def decide(self, player: Player, match: Match, trial_tick: int) -> None:
        ball = match.ball
        carrier = match.player_by_id_or_none(ball.possessed_by) if ball.possessed_by else None
        self._track_possession(player, carrier, match)

        if carrier is not None and carrier.player_id == player.player_id:
            self._on_ball(player, match, trial_tick)
            return
        self._carry_start_s = None
        self._carrier_ai._prev_dist_to_target = None

        if match.offside_state.is_restricted(player.player_id):
            self._running = False
            self._drop_onside(player, match)
            self.last_decision = "restricted"
            return

        if carrier is not None and carrier.team == player.team:
            self._support(player, carrier, match)
            return

        if carrier is not None:  # an opponent has it: the closest attacker presses
            if self._closest_attacker_to_ball(player, match):
                if not isinstance(player.current_order, GetPossessionOrder):
                    player.current_order = GetPossessionOrder(sprint=True)
                self.last_decision = "press"
            elif player.current_order is None:
                player.current_order = StopOrder()
            return

        # Loose ball.
        if isinstance(player.current_order, GetPossessionOrder):
            return
        last_id = ball.last_touched_by_player_id
        last = match.player_by_id_or_none(last_id) if last_id else None
        if last is not None and last.player_id == player.player_id:
            # My own kick: chase it again only once it has slowed and I'm the closest.
            if (ball.velocity.length() < float(self.cfg["loose_chase_speed_mps"])
                    and self._closest_attacker_to_ball(player, match)):
                player.current_order = GetPossessionOrder(sprint=True)
                self.last_decision = "chase"
            elif player.current_order is None:
                player.current_order = StopOrder()
            return
        if last is not None and last.team == player.team:
            # A teammate's kick in flight. Timed support: the best-placed
            # (soonest-intercepting) unrestricted teammate breaks for it NOW --
            # the run starts when the ball is played. Early-run mode: keep the
            # run, receive once the ball is close.
            timed = self.cfg["support"].get("mode", "timed") == "timed"
            if (timed and self._best_placed_receiver(player, last, match)) or (
                    ball.position.xy().distance_to(player.position.xy()) <= float(self.cfg["receive_radius_m"])):
                player.current_order = GetPossessionOrder(sprint=True)
                self.last_decision = "receive"
            elif player.current_order is None:
                player.current_order = StopOrder()
            return
        if self._closest_attacker_to_ball(player, match):
            player.current_order = GetPossessionOrder(sprint=True)
            self.last_decision = "chase"
        elif player.current_order is None:
            player.current_order = StopOrder()


class SprintWaypointAI(_RulesBasedAI):
    """Issue sequential MoveOrders along a pre-computed waypoint list.
    The first waypoint and ``start_idx`` should be set during scenario build::

        player.current_order = MoveOrder(target_position=waypoints[0], sprint=True)
        player.ai = SprintWaypointAI(waypoints, start_idx=1)
    """

    def __init__(
        self, waypoints: list[Vector3], start_idx: int = 1,
        decision_interval_ticks: int | None = None,
    ) -> None:
        super().__init__(decision_interval_ticks=decision_interval_ticks)
        self.waypoints = waypoints
        self._next_idx = start_idx

    def course_complete(self, player: Player) -> bool:
        """True once the runner has arrived at the final waypoint: no more
        waypoints left to issue AND the last MoveOrder has finished
        (current_order cleared by the engine on arrival)."""
        return self._next_idx >= len(self.waypoints) and player.current_order is None

    def decide(self, player: Player, match: Match, trial_tick: int) -> None:
        if self._next_idx >= len(self.waypoints):
            # Course complete -- fall back to StopOrder so the runner still
            # has movement intent every tick (see Match._apply_movement)
            # instead of being left with no order at all once the last
            # waypoint's MoveOrder clears itself.
            if player.current_order is None:
                player.current_order = StopOrder()
            return
        if player.current_order is None:
            player.current_order = MoveOrder(
                target_position=self.waypoints[self._next_idx], sprint=True
            )
            self._next_idx += 1


class NeuralPlayerAI(PlayerAI):
    """Drives a player with a PPO neural network.

    Assign to ``player.ai`` — ``Match.step()`` calls ``act()`` every physics
    tick.  Only samples a new action every ``decision_interval_ticks`` ticks;
    the rest of the time the current order persists unchanged.

    After each decision tick, ``last_transition`` holds the data needed to
    fill the PPO rollout buffer::

        player.ai = NeuralPlayerAI(trainer._sample_action, max_episode_s=120.0)
        ...
        match.step()
        if player.ai.last_transition:
            buffer.add(**player.ai.last_transition, reward=..., done=...)

    ``reset()`` must be called at the start of each episode (done by
    ``ScenarioEnv.reset()`` automatically).
    """

    def __init__(
        self,
        sample_action_fn,
        decision_interval_ticks: int = 15,
        max_episode_s: float = 120.0,
        ema_smoothed: float = 0.0,
        rng=None,
        bc_label_fn=None,
        kick_one_shot: bool | None = None,
        task_phase: int | None = None,
    ) -> None:
        self.sample_action_fn = sample_action_fn
        # Curriculum phase whose task-id one-hot this player's observations
        # carry (None = all task ids 0, only for callers outside any phase).
        # Training/eval envs pass env.phase, the UI curriculum.envs.ui_task_phase.
        self.task_phase = task_phase
        # One decision = at most one kick (config action.kick_one_shot; None =
        # read it). Without it the cached action is re-applied every tick of
        # the decision interval, so a kick decided while in possession
        # re-arms and re-fires after the ball is released (measured: ~3 kicks
        # per decision, kick_armed set at the interval boundary).
        if kick_one_shot is None:
            from footballcoach.ai.action.apply_nn_action import action_flag
            kick_one_shot = action_flag("kick_one_shot")
        self.kick_one_shot = bool(kick_one_shot)
        self._kick_count_at_decision: int | None = None
        self.decision_interval_ticks = decision_interval_ticks
        self.max_episode_s = max_episode_s
        self.ema_smoothed = ema_smoothed
        self._rng = rng or random.Random()
        self._ticks_since_decision: int = decision_interval_ticks  # act on first tick
        self._episode_ticks: int = 0
        self.last_transition = None
        self._last_gating = None  # cached gating result; re-applied every tick
        # Set by prepare() when it returns a non-None obs_dict, consumed and
        # cleared by the following apply() call -- see both methods' own
        # docstrings for the required prepare()/apply() call order.
        self._pending_obs_dict = None
        self._pending_bc_label = None
        # Set by an external batching caller (ai/ppo/batched_rollout_worker.py)
        # that already called prepare()+sample_action_fn() itself (as part of
        # a batched network call spanning multiple players/environments)
        # BEFORE this tick's act() runs -- see act()'s own docstring for the
        # exact mechanism and why this is the only hook batching needs.
        self._precomputed_result = None
        # Set by plan() when it samples a fresh decision (see plan()/commit()
        # below) -- Match._process_orders' own two-pass tick split
        # (PlayerAI's class docstring) means the ACTUAL apply() (which can
        # mutate shared state, e.g. an immediate kick when already
        # possessing the ball) must wait until every player has planned
        # this tick, not happen inline inside act()/plan(). None on a
        # non-decision tick (nothing to apply) or once commit() has
        # consumed it.
        self._pending_result = None
        # Optional Callable[[Player, Match], BCLabel] (e.g.
        # footballcoach.ai.ppo.bc.phase1_labels_for_player), called from
        # WITHIN act() -- see its call site below for why: it must run at
        # the exact same instant the observation is encoded, before
        # Match._apply_movement() advances the player for this tick, or the
        # resulting label describes a state one physics tick later than the
        # observation it's meant to accompany (see phase1_labels_for_player's
        # own "CRITICAL -- CALLER-SIDE TIMING" docstring section for the
        # full story -- this is exactly the fix for that bug). None
        # (default) = no label computed, preserving prior behaviour for
        # every caller that doesn't need one (pure PPO fine-tuning phases,
        # eval, etc).
        self.bc_label_fn = bc_label_fn
        # Optional Callable[[GatingResult], None]: edits the decision about to
        # be applied, in place (role_experts.PassModelExpert.override_gating).
        # last_transition still records the network's own action.
        self.gating_override = None

    def reset(self) -> None:
        self._ticks_since_decision = self.decision_interval_ticks
        self._episode_ticks = 0
        self.last_transition = None
        self._last_gating = None
        self._kick_count_at_decision = None
        self._pending_obs_dict = None
        self._pending_bc_label = None
        self._precomputed_result = None
        self._pending_result = None

    def _time_remaining_s(self, match: "Match") -> float:
        """The time-remaining input for this tick's observation: the true
        seconds left, matching the env's own observation (_episode_ticks
        already counts this tick, so the elapsed time is one tick less). Until
        2026-11-16 this was max_episode_s - _episode_ticks / 30, i.e. ticks
        counted as 1/30 s whatever the match tick (0.04 s in training): see
        ai/ppo/time_input_remap.py for how older checkpoints are adapted."""
        return max(0.0, self.max_episode_s - (self._episode_ticks - 1) * match.dt_s)

    def _drop_fired_kick(self, player: "Player") -> None:
        """kick_one_shot: once the kick this decision asked for has executed
        (possession kick on the decision tick, or an armed kick auto-firing on
        first touch later in the interval), stop re-applying it."""
        g = self._last_gating
        if (
            self.kick_one_shot
            and g is not None
            and g.kick_this_tick
            and self._kick_count_at_decision is not None
            and player.kick_count > self._kick_count_at_decision
        ):
            g.kick_this_tick = False

    def _reapply_cached_gating(self, player: "Player", match: "Match") -> None:
        """Between-decision tick: re-apply the last decision so
        desired_direction/speed_mode (and any held kick/tackle intent) persist."""
        from footballcoach.ai.action.apply_nn_action import apply_action_to_player

        if self._last_gating is None:
            return
        # Holding the ball at the moment this player's kick intent is (re)applied = a kick
        # opportunity (entities/action_opportunity.py), evaluated whether or not a kick is
        # pending so it cannot depend on the kick bit.
        player.note_kick_opportunity(match)
        self._drop_fired_kick(player)
        apply_action_to_player(
            gating=self._last_gating,
            player=player,
            match=match,
            slot_player_ids=[None] * 21,
        )

    def is_due_for_decision(self) -> bool:
        """True if the NEXT ``act()``/``prepare()`` call on this instance
        will hit the real decision branch (encode a fresh observation)
        rather than the cached-gating re-apply branch.

        Exists so a caller can check due-ness WITHOUT consuming/incrementing
        anything -- ``prepare()`` increments ``_ticks_since_decision``
        unconditionally on every call (its very first action), so calling it
        just to "peek" would itself count as one tick's worth of the
        countdown, silently desyncing the cadence. Used by
        ``ai/ppo/batched_rollout_worker.py``'s ``BatchedEnvGroup.collect()``:
        that module's whole design rests on the assumption that a fresh
        ``env.step()`` call always starts with the trainee due for a
        decision, which mostly holds (``ScenarioEnv``'s per-tick loop bound
        equals ``decision_interval_ticks`` by construction) but is NOT
        guaranteed -- ``ScenarioEnv.step()`` has at least one legitimate
        early-exit (trainee already in the opponent box with possession)
        that can end a decision interval several ticks short, leaving the
        NEXT ``env.step()`` call's trainee not-yet-due partway through it
        (since 2026-11-16 only when that step also ends the episode, so in
        practice no longer; see batched_rollout_worker.py's top docstring).
        Before this method existed, that case hit an ``assert`` in
        ``collect()`` and crashed real training -- see that method's
        docstring for the graceful (batch this env's decision only when it's
        actually due, let ``env.step()``'s own per-tick ``act()`` calls
        handle the cached-gating ticks exactly like the unbatched path
        already does) fix built on top of this.
        """
        return self._ticks_since_decision + 1 >= self.decision_interval_ticks

    def prepare(self, player: "Player", match: "Match", trial_tick: int):
        """First half of ``act()``: advance internal counters, and if a
        decision is due this call, encode the observation and return its
        torch-dict (ready to feed to ``sample_action_fn`` -- or to be
        batched together with other players'/envs' pending observations by
        a caller that wants ONE network call to cover many decisions at
        once, e.g. ``ai/ppo/batched_rollout_worker.py``). If no decision is
        due, just re-applies the cached gating exactly like today and
        returns ``None``.

        Must be followed by a call to ``apply()`` with whatever
        ``sample_action_fn`` (or an equivalent batched substitute) returns
        for this obs_dict, before ``prepare()`` is called again for this
        player -- ``act()`` below does exactly that, back-to-back, for the
        normal (unbatched) case.
        """
        self._episode_ticks += 1
        self._ticks_since_decision += 1

        if self._ticks_since_decision < self.decision_interval_ticks:
            # Re-apply last cached gating so desired_direction/speed_mode
            # are set every tick (not just on decision ticks).
            self._reapply_cached_gating(player, match)
            return None

        from footballcoach.ai.obs.encoder import encode_observation

        # New decision interval — clear stale transition, then sample.
        self.last_transition = None
        self._ticks_since_decision = 0

        time_remaining = self._time_remaining_s(match)
        obs = encode_observation(
            match=match,
            player_id=player.player_id,
            time_remaining_s=time_remaining,
            attack_defence_smoothed=self.ema_smoothed,
            rng=self._rng,
            phase=self.task_phase,
            episode_length_s=self.max_episode_s,
        )
        obs_dict = obs.to_torch_dict()

        # Compute the BC label (if configured) RIGHT HERE, before anything
        # else this tick touches the player -- this is the exact instant
        # `obs` was encoded from, still inside Match._process_orders(),
        # BEFORE Match._apply_movement() advances position/velocity/heading
        # for this tick. See bc_label_fn's own docstring (__init__ above)
        # and phase1_labels_for_player's "CRITICAL -- CALLER-SIDE TIMING"
        # section for why this specific placement (not "any time before
        # act() returns", and definitely not from a caller after a whole
        # env.step() has already resolved) is the actual fix, not just a
        # convenient one. sample_action_fn/apply_action_to_player below only
        # ever set desired_direction/desired_speed_mode/kicked_this_tick/
        # kick_armed/tackle_armed -- never position/velocity/heading -- and
        # phase1_labels_for_player()'s own snapshot/reset/restore already
        # protects against those specific flags regardless of call order, so
        # computing the label before vs. after sample_action_fn runs is
        # equivalent; before is simplest to reason about.
        self._pending_bc_label = None
        if self.bc_label_fn is not None:
            self._pending_bc_label = self.bc_label_fn(player, match).to_array()
        self._pending_obs_dict = obs_dict

        return obs_dict

    def apply(self, player: "Player", match: "Match", result: tuple) -> None:
        """Second half of ``act()``: given the ``(action, log_prob, value,
        ...)`` tuple ``sample_action_fn`` would have returned for the
        obs_dict ``prepare()`` just handed back, applies the gating and
        stores ``last_transition``. See ``prepare()``'s docstring for the
        required call order (always immediately after a ``prepare()`` call
        that returned non-``None``, for the SAME player).
        """
        from footballcoach.ai.action.apply_nn_action import apply_action_to_player
        from footballcoach.ai.action.gating import select_action
        from footballcoach.ai.obs.encoder import MAX_OTHER_PLAYERS

        (action, log_prob, value, decision_probs, exec_phys,
         target_slots, raw_exec, head_log_probs) = result

        slot_player_ids = [None] * MAX_OTHER_PLAYERS  # safe default; NeuralPlayerAI does not need target resolution
        gating = select_action(decision_probs, exec_phys, target_slots)
        if self.gating_override is not None:
            self.gating_override(gating)
        self._last_gating = gating  # cache so between-decision ticks can re-apply direction/speed
        self._kick_count_at_decision = player.kick_count
        # A fresh decision opens a new opportunity interval (read by ScenarioEnv at the end of the
        # step); holding the ball right now is the first possible kick opportunity, before
        # apply_action_to_player below can fire (and release) a kick.
        player.opportunity.begin_interval(match.tick_index, player.kick_count, player.tackle_fire_count)
        player.note_kick_opportunity(match)
        translation = apply_action_to_player(
            gating=gating,
            player=player,
            match=match,
            slot_player_ids=slot_player_ids,
        )
        self._drop_fired_kick(player)

        obs_dict = self._pending_obs_dict
        self._pending_obs_dict = None
        bc_label_arr = self._pending_bc_label
        self._pending_bc_label = None

        self.last_transition = {
            "obs": {k: v.numpy() for k, v in obs_dict.items()},
            "action": action,
            "log_prob": float(log_prob),
            "value": float(value),
            "bc_label": bc_label_arr,
            "raw_exec": raw_exec,
            "head_log_probs": head_log_probs,
            "illegal_action": translation.illegal_action,
        }

    def act(self, player: "Player", match: "Match", trial_tick: int) -> None:
        """Drive one physics tick: ``prepare()`` then, if a decision is due,
        ``sample_action_fn()`` then ``apply()`` -- exactly today's original
        behavior, now expressed as those two halves called back-to-back.

        Batching hook: if ``self._precomputed_result`` is already set (an
        external caller -- ``ai/ppo/batched_rollout_worker.py`` -- already
        called ``prepare()`` on this SAME instance itself, pooled the
        resulting obs_dict with other players'/environments' pending
        observations, and ran ONE batched ``sample_action_fn``-equivalent
        call for all of them), this consumes that result via ``apply()``
        directly and does NOT call ``prepare()`` again -- calling it twice
        for the same tick would double-increment ``_ticks_since_decision``
        and silently desync the decision cadence. This is the ONLY hook
        batching needs; ``Match._process_orders()`` calls this method
        completely unchanged, once per physics tick, exactly as always.
        """
        if self._precomputed_result is not None:
            result = self._precomputed_result
            self._precomputed_result = None
            self.apply(player, match, result)
            return
        obs_dict = self.prepare(player, match, trial_tick)
        if obs_dict is None:
            return
        result = self.sample_action_fn(obs_dict)
        self.apply(player, match, result)

    def plan(self, player: "Player", match: "Match", trial_tick: int) -> None:
        """First pass of Match._process_orders' two-pass tick (see
        PlayerAI's own class docstring in entities/player.py): compute --
        but do NOT yet apply -- this tick's decision. apply() can mutate
        shared/other-player-visible state immediately (e.g. kicking the
        ball right now when this player already possesses it --
        apply_action_to_player()'s synchronous kick_with_direction() call),
        so it must wait for commit() (every player's SECOND pass), not run
        here where a later-processed player's OWN plan() this same tick
        could still observe it. If an external batching caller (ai/ppo/
        batched_rollout_worker.py) already set _precomputed_result, there's
        nothing to compute here -- commit() consumes that directly, same as
        it always has."""
        if self._precomputed_result is not None:
            return
        obs_dict = self.prepare(player, match, trial_tick)
        if obs_dict is None:
            self._pending_result = None
            return
        self._pending_result = self.sample_action_fn(obs_dict)

    def commit(self, player: "Player", match: "Match", trial_tick: int) -> None:
        """Second pass: apply whatever plan() (or an external batching
        caller, via _precomputed_result) computed this tick. No-op on a
        non-decision tick -- plan()'s own prepare() call already re-applied
        cached movement gating in that case (see prepare()'s "ticks_since_
        decision < decision_interval_ticks" branch), which only ever
        touches movement intent (desired_direction/desired_speed_mode),
        already safe/deferred to Match._apply_movement -- nothing further
        to commit here."""
        if self._precomputed_result is not None:
            result = self._precomputed_result
            self._precomputed_result = None
            self.apply(player, match, result)
            return
        if self._pending_result is None:
            return
        result = self._pending_result
        self._pending_result = None
        self.apply(player, match, result)


def maybe_assign_neural_opponent(
    match, player_id: str, sample_action_fn, *,
    decision_interval_ticks: int = 15,
    max_episode_s: float = 120.0,
    ema_smoothed: float = 0.0,
    rng=None,
    bc_label_fn=None,
    task_phase: int | None = None,
) -> bool:
    """Assign ``NeuralPlayerAI`` to ``player_id`` IFF the match's own
    opponent-type roll (``build_1v1_scenario``'s ``_opponent_use_rules_ai``/
    ``_opponent_is_immobile`` flags) picked "neural" for it. Rules-based and
    immobile opponents already have their ``ai``/order set directly by the
    scenario build function and are left untouched. Returns whether an
    assignment was made, so a caller that also wants a fallback (e.g. "if
    still None, hold position") can tell the difference from "already
    rules/immobile, nothing to do here".

    The single source of truth for "is this episode's opponent supposed to
    be neural, and if so who drives it" -- shared by ``ScenarioEnv.reset()``
    (RL training/eval self-play, ``ai/env/scenario_env.py``) and the UI's
    scenario-launch path (``ui/app.py``), which used to leave the opponent's
    ``ai`` at its build-time ``None`` with nothing ever assigning it a real
    AI (silently inert, indistinguishable from a crashed/immobile opponent)
    since the UI's ``ScenarioLoop`` builds a ``Match`` directly and was never
    routed through ``ScenarioEnv``, the only place this used to live.
    """
    # A scenario build function that already gave every player its own
    # final, explicit .ai (e.g. the UI's checkpoint-picker scenario) can set
    # match._ai_fully_wired = True to opt out unconditionally, regardless of
    # what build_1v1_scenario's own opponent-type roll flags happen to say --
    # those flags can be forced to "neural" purely to get a clean
    # current_order slate, with the actual .ai choice made elsewhere.
    if getattr(match, "_ai_fully_wired", False):
        return False
    # Require the flag to be explicitly PRESENT, not just falsy-by-absence:
    # a scenario that never participates in the rules/immobile/neural roll
    # at all (anything other than build_1v1_scenario's own convention) must
    # be a no-op here, not misread as "rolled neural" and have some
    # unrelated player's already-intentional ai silently overwritten.
    if not hasattr(match, "_opponent_use_rules_ai"):
        return False
    if getattr(match, "_opponent_use_rules_ai") or getattr(match, "_opponent_is_immobile", False):
        return False
    try:
        player = match.player_by_id(player_id)
    except KeyError:
        return False
    player.ai = NeuralPlayerAI(
        sample_action_fn,
        decision_interval_ticks=decision_interval_ticks,
        max_episode_s=max_episode_s,
        ema_smoothed=ema_smoothed,
        rng=rng,
        bc_label_fn=bc_label_fn,
        task_phase=task_phase,
    )
    return True


class HybridPlayerAI(NeuralPlayerAI):
    """``NeuralPlayerAI`` plus two independent human/rules-based override
    channels, so a single player can be a mix of neural network control and
    direct human/rules intervention.  Both channels are opt-in and orthogonal
    — using one does not disable the other::

        player.ai = HybridPlayerAI(trainer._sample_action)

        # Channel 1 — order override: bypass the neural net entirely and run
        # a real Order (MoveOrder, ShootOrder, ...) through the normal engine
        # order machinery, exactly like a rules-based AI would.  Useful for
        # "take direct control" style human intervention.
        player.ai.issue_order(MoveOrder(target_position=..., sprint=True))

        # Channel 2 — decision-neuron override: force one or more decision
        # heads' probabilities before the winner-take-all gating rule runs,
        # while the execution network still supplies the physical motor
        # output (move_direction, sprint, kick, tackle).  This is "give the
        # neural net an order via its own decision neurons" rather than
        # bypassing it — e.g. force the 'move' head to fire this tick:
        player.ai.set_decision_override("move", 1.0)
        # Clear a single override, or all of them:
        player.ai.set_decision_override("move", None)
        player.ai.clear_decision_overrides()

    **Order override** (channel 1) takes priority over the decision-neuron
    override and over the network's own decision sampling for as long as the
    override order is in progress — ``act()`` assigns it to
    ``player.current_order`` and returns without touching the network at all
    that tick (mirrors how ``Phase1RulesAI``/other rules AIs work — the
    engine's own ``_process_orders`` then calls ``order.execute()`` right
    after ``act()`` returns).  Once the order completes (engine clears
    ``player.current_order`` back to ``None``), control reverts to the
    neural network automatically on the following tick — no manual
    "hand back control" step needed.

    **Decision-neuron override** (channel 2) only affects ticks where the
    network actually samples a fresh decision (every
    ``decision_interval_ticks`` ticks) and only when no order override is
    in progress.  Forcing a head's probability to ``1.0`` guarantees it wins
    ``select_action``'s winner-take-all rule (barring another forced head
    with higher `_HEAD_ORDER` priority); forcing to ``0.0`` guarantees it
    cannot fire.  Valid head names: ``shoot``, ``pass_``, ``move``,
    ``tackle``, ``get_possession``, ``mark``, ``hold_position`` — see
    ``ai/action/gating.py``'s ``_HEAD_ORDER``.

    This class is deliberately generic/extensible: it does not know or care
    whether the override values come from a human clicking in the UI, from a
    rules-based `PlayerAI`, or from a scripted test — anything that can call
    ``issue_order``/``set_decision_override`` can drive it.  See
    ``ai/knowledge.md``'s "HybridPlayerAI" section for the full design
    rationale and the Orders-vs-execution-network boundary this respects.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._order_override: object | None = None
        self._order_override_assigned: bool = False
        self._decision_overrides: dict[str, float] = {}

    def reset(self) -> None:
        super().reset()
        self._order_override = None
        self._order_override_assigned = False
        self._decision_overrides = {}

    # -- channel 1: order override -------------------------------------------

    def issue_order(self, order) -> None:
        """Take direct control this tick: assign *order* and let the engine's
        normal order machinery execute it, bypassing the neural network
        entirely until the order completes."""
        self._order_override = order
        self._order_override_assigned = False

    def clear_order_override(self) -> None:
        """Cancel any in-progress order override and return control to the
        neural network immediately (the player's current order, if any, is
        left as-is; it will simply no longer be refreshed by this AI)."""
        self._order_override = None
        self._order_override_assigned = False

    @property
    def order_override_active(self) -> bool:
        return self._order_override is not None

    # -- channel 2: decision-neuron override ---------------------------------

    def set_decision_override(self, head_name: str, value: float | None) -> None:
        """Force decision head *head_name*'s probability to *value* (e.g. 1.0
        to guarantee it fires, 0.0 to suppress it) on the next decision tick.
        Pass ``value=None`` to clear the override for that head.

        Raises ``ValueError`` for a name that is not a decision head (see
        gating.DECISION_HEAD_NAMES). Before 2026-11-15 an unknown name,
        e.g. ``"pass"`` for ``"pass_"``, was stored and then silently ignored
        by select_action."""
        from footballcoach.ai.action.gating import DECISION_HEAD_NAMES
        if head_name not in DECISION_HEAD_NAMES:
            raise ValueError(
                f"unknown decision head {head_name!r}; expected one of {DECISION_HEAD_NAMES}"
            )
        if value is None:
            self._decision_overrides.pop(head_name, None)
        else:
            self._decision_overrides[head_name] = float(value)

    def clear_decision_overrides(self) -> None:
        self._decision_overrides = {}

    # -- act() ----------------------------------------------------------------

    def act(self, player: "Player", match: "Match", trial_tick: int) -> None:
        # NOTE: unlike NeuralPlayerAI, this class does not override
        # plan()/commit() -- PlayerAI's default plan() -> act() means
        # channel 2's immediate apply_action_to_player() call below runs
        # during Match._process_orders' FIRST (plan) pass, not deferred to
        # commit() (see PlayerAI's class docstring in entities/player.py).
        # Left as-is deliberately: HybridPlayerAI is UI/human-interactive-
        # override only (issue_order/set_decision_override), never used in
        # PPO training rollouts or eval self-play, so it doesn't need the
        # same-tick isolation fix that motivated plan()/commit() -- revisit
        # if that ever changes.
        # Channel 1 takes priority: while an order override is active, skip
        # the neural network entirely (no sampling, no last_transition) and
        # let the engine's normal order-execution machinery run it.
        if self._order_override is not None:
            if not self._order_override_assigned:
                player.current_order = self._order_override
                self._order_override_assigned = True
                return
            if player.current_order is None:
                # The override order completed (or was cleared externally) —
                # hand control back to the neural network from here on.
                self._order_override = None
                self._order_override_assigned = False
            else:
                return  # still in progress; do nothing further this tick

        if not self._decision_overrides:
            super().act(player, match, trial_tick)
            return

        # Channel 2: sample normally, but patch decision_probs before gating
        # on decision ticks only (between-decision ticks just re-apply the
        # last cached gating, same as NeuralPlayerAI).
        from footballcoach.ai.obs.encoder import encode_observation, MAX_OTHER_PLAYERS
        from footballcoach.ai.action.apply_nn_action import apply_action_to_player
        from footballcoach.ai.action.gating import select_action

        self._episode_ticks += 1
        self._ticks_since_decision += 1

        if self._ticks_since_decision < self.decision_interval_ticks:
            self._reapply_cached_gating(player, match)
            return

        self.last_transition = None
        self._ticks_since_decision = 0

        time_remaining = self._time_remaining_s(match)
        obs = encode_observation(
            match=match,
            player_id=player.player_id,
            time_remaining_s=time_remaining,
            attack_defence_smoothed=self.ema_smoothed,
            rng=self._rng,
            phase=self.task_phase,
            episode_length_s=self.max_episode_s,
        )
        obs_dict = obs.to_torch_dict()

        result = self.sample_action_fn(obs_dict)
        (action, log_prob, value, decision_probs, exec_phys,
         target_slots, raw_exec, head_log_probs) = result

        decision_probs = dict(decision_probs)
        decision_probs.update(self._decision_overrides)

        slot_player_ids = [None] * MAX_OTHER_PLAYERS
        gating = select_action(decision_probs, exec_phys, target_slots)
        self._last_gating = gating
        self._kick_count_at_decision = player.kick_count
        translation = apply_action_to_player(
            gating=gating,
            player=player,
            match=match,
            slot_player_ids=slot_player_ids,
        )
        self._drop_fired_kick(player)

        self.last_transition = {
            "obs": {k: v.numpy() for k, v in obs_dict.items()},
            "action": action,
            "log_prob": float(log_prob),
            "value": float(value),
            "raw_exec": raw_exec,
            "head_log_probs": head_log_probs,
            "illegal_action": translation.illegal_action,
        }
