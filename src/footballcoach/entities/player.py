"""The player entity: a cylinder in the sim, with position, velocity, heading,
stamina, attributes, and current order/state machine hooks."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

from footballcoach.config import load_attributes_config, load_physics_config
from footballcoach.entities.action_opportunity import ActionOpportunity
from footballcoach.entities.attributes import PlayerAttributes
from footballcoach.mathutils import Vector3
from footballcoach.mathutils.tolerances import GEOM_ZERO_EPS

if TYPE_CHECKING:
    from footballcoach.engine.match import Match
    from footballcoach.engine.movement import SpeedMode
    from footballcoach.orders import Order


class PlayerAI:
    """Base class for all player AI controllers.

    Two ways to hook in, depending on whether the AI needs to actively
    drive the player on EVERY tick or can tolerate a coarser decision
    cadence:

    - Override ``act(player, match, trial_tick)`` directly for full control
      every tick. Needed by anything that sets movement intent itself with
      no Order object behind it (e.g. NeuralPlayerAI/HybridPlayerAI, which
      must re-apply their last sampled action on ticks they don't sample a
      fresh one -- nothing else would keep the player moving).
    - Override ``decide(player, match, trial_tick)`` instead and leave
      ``act()`` as this base implementation, to get decision-cadence
      throttling for free, with no per-subclass boilerplate: this base
      ``act()`` calls ``decide()`` once every ``decision_interval_ticks``
      ticks and does nothing on the ticks in between. Safe for anything
      whose actual moment-to-moment movement is driven by an Order object
      (rules-based AI), since ``Match._process_orders`` calls
      ``order.execute()`` unconditionally every tick regardless of this
      AI's own decision cadence -- throttling here only delays how often
      the AI reconsiders WHICH order/target to use, not the continuous
      steering underneath it. See rules_ai.py's ``_RulesBasedAI``, which
      every rules-based AI in this codebase is built on, for the actual
      base most subclasses use (it also resolves a sensible config-driven
      default for ``decision_interval_ticks`` -- matching the real trained
      policy's own decision cadence -- rather than everyone defaulting to
      "every tick" independently).

    ``Match.step()`` calls ``player.ai.act(...)`` once per physics tick for
    every player that has an AI assigned. The default implementation (no
    subclass override at all) is a no-op (stationary / order-driven
    player).

    Separately, ``Match._process_orders`` splits each tick into two full
    per-player passes -- ``plan()`` for everyone, THEN ``commit()`` for
    everyone -- so no player's decision can observe another player's
    same-tick action results (see ``engine/knowledge.md`` "decisions use
    tick-start state" and the incident this fixed: a player who currently
    possesses the ball had its kick resolved immediately inside ``act()``,
    visible to a later-processed player's observation on the SAME tick).
    This is an ORTHOGONAL axis to ``act()``/``decide()`` above (which is
    about decision-cadence throttling within one player's own turn, not
    about ordering across players): ``plan()`` defaults to calling
    ``self.act(player, match, trial_tick)`` (today's full per-tick
    behavior) and ``commit()`` defaults to a no-op -- exactly preserving
    current behavior for any AI that doesn't override them. An AI whose
    ``act()``/``decide()`` only ever sets ``player.current_order`` (every
    rules-based AI in this codebase) needs no override at all: its actual
    execution already happens via the separate, already-deferred
    ``order.execute()`` call ``_process_orders`` makes in its own second
    pass. Only an AI that mutates shared/other-player-visible state
    directly inside ``act()`` (``NeuralPlayerAI``, via ``apply_action_to_
    player()``'s immediate kick-while-possessing path) needs to override
    ``plan()``/``commit()`` to split that mutation out of the first pass.
    """

    def __init__(self, decision_interval_ticks: int = 1) -> None:
        self.decision_interval_ticks = max(1, decision_interval_ticks)
        self._ticks_since_decision = self.decision_interval_ticks  # decide on first tick

    def act(self, player: "Player", match: "Match", trial_tick: int) -> None:
        self._ticks_since_decision += 1
        if self._ticks_since_decision < self.decision_interval_ticks:
            return
        self._ticks_since_decision = 0
        self.decide(player, match, trial_tick)

    def decide(self, player: "Player", match: "Match", trial_tick: int) -> None:  # noqa: ARG002
        pass

    def plan(self, player: "Player", match: "Match", trial_tick: int) -> None:
        """First pass of Match._process_orders' two-pass tick (see class
        docstring): default just calls act() -- safe for any AI whose
        act()/decide() only ever sets player.current_order, since that's
        pure decision with no immediate side effect. Override alongside
        commit() only if act() also mutates shared/cross-player-visible
        state directly."""
        self.act(player, match, trial_tick)

    def commit(self, player: "Player", match: "Match", trial_tick: int) -> None:  # noqa: ARG002
        """Second pass of Match._process_orders' two-pass tick (see class
        docstring): no-op by default. order.execute() (Match._process_
        orders' own job, not this method) is the actual second-pass
        resolution step for any Order-driven AI."""
        pass


class Team(Enum):
    LEFT = auto()
    RIGHT = auto()

    @property
    def opponent(self) -> "Team":
        return Team.RIGHT if self is Team.LEFT else Team.LEFT


class PlayerState(Enum):
    """High-level state machine for a player, used to gate actions."""
    ACTIVE = auto()          # normal play
    INACTIVE_TACKLED = auto()  # just been tackled, reduced capability
    CONTROLLING_BALL = auto()  # mid first-touch control-time delay


@dataclass
class Player:
    player_id: str
    team: Team
    attributes: PlayerAttributes
    position: Vector3 = field(default_factory=Vector3.zero)
    velocity: Vector3 = field(default_factory=Vector3.zero)
    heading_rad: float = 0.0
    is_goalkeeper: bool = False

    stamina: float = 1.0  # current stamina fraction, drains/regens over time
    state: PlayerState = PlayerState.ACTIVE
    state_timer_s: float = 0.0  # remaining time in current transient state

    # Order handling (move/kick/tackle) is layered on via orders.py.
    current_order: Order | None = None

    # Optional AI controller. If set, Match.step() calls ai.act(player, match, tick)
    # once per physics tick before processing orders.  None = purely order-driven.
    ai: PlayerAI | None = field(default=None, repr=False)

    # Optional event callbacks — called by the engine at the exact moment the
    # action executes (not when the order is set).  Signature: (player) -> None.
    # Useful for recording, logging, UI effects, stats, etc.
    on_kick: object | None = field(default=None, repr=False)     # fired when a kick/shoot/pass lands
    on_tackle: object | None = field(default=None, repr=False)   # fired when a tackle attempt executes (before the skill roll)
    # Fired right after the skill roll resolves, on BOTH the tackler and the
    # tacklee, with the boolean tackler_won result AND whether THIS player was
    # the tackler (was_tackler) or the tacklee for this specific attempt.
    # Signature: (player, tackler_won, was_tackler) -> None. was_tackler lets
    # callers pair this with on_tackle (which only fires on the tackler, i.e.
    # counts ATTEMPTS initiated) without double-counting a tacklee's outcome
    # as if they had attempted a tackle themselves.
    # Distinct from on_tackle (which fires unconditionally on attempt, before
    # the outcome is known) — lets callers (e.g. BC recording) tally success/fail.
    on_tackle_result: object | None = field(default=None, repr=False)
    # Analogous to on_tackle_result but for the AUTO-TACKLE (collision)
    # fallback path only (_check_head_on_tackles) -- fires on both the
    # tackler and tacklee with the same (player, tackler_won, was_tackler)
    # signature. on_tackle/on_tackle_result never fire for auto-tackles (see
    # test_tackle.py's auto-tackle-vs-armed-path tests), but possession still
    # transfers exactly the same way, so callers who want to also see/count
    # THOSE events (e.g. BC recording stats) use this separate callback
    # instead of conflating them with intentional/armed tackle attempts.
    on_auto_tackle_result: object | None = field(default=None, repr=False)
    on_possession_gained: object | None = field(default=None, repr=False)  # fired by match._set_possession() when this player gains the ball

    # Unconditional per-tick kick flag — set True inside kick_direct() every
    # time it actually executes kick physics, regardless of on_kick being set
    # and regardless of which Order (or no Order, e.g. MoveOrder's push-kick)
    # triggered it. Match._process_orders() resets this to False for every
    # player at the start of each tick, so any code that runs after order
    # processing (e.g. BC label derivation) can check "did this player kick
    # THIS tick" without caring about order-type bookkeeping.
    kicked_this_tick: bool = field(default=False, repr=False, compare=False)
    # Monotonic count of kicks this player has executed (never reset). Lets
    # NeuralPlayerAI tell whether the kick it decided has already fired --
    # kicked_this_tick can't, since it is cleared at the start of every tick.
    kick_count: int = field(default=0, repr=False, compare=False)
    # Monotonic count of ARMED tackles by this player that reached contact resolution
    # (Match._check_armed_tackles -> _attempt_tackle_contact; win or lose). Head-on auto-tackles
    # are not counted. Never reset. See entities/action_opportunity.py.
    tackle_fire_count: int = field(default=0, repr=False, compare=False)
    # Per-decision-interval record of whether a kick / armed tackle could have taken effect
    # (agent_plans/masked_action_training_plan.md). Fed by Match hooks and NeuralPlayerAI;
    # read by ScenarioEnv at the end of each decision interval.
    opportunity: ActionOpportunity = field(default_factory=ActionOpportunity, repr=False, compare=False)
    # Set by GetPossessionOrder / neural AI; engine fires on_tackle on next contact.
    tackle_armed: bool = field(default=False, repr=False, compare=False)
    # A kick an order recorded this tick (engine/kick_intent.KickIntent),
    # applied by Match._process_orders right after that order's execute().
    pending_kick: object = field(default=None, repr=False, compare=False)
    # The player_id an order chose to tackle this tick (ChaseTackleOrder on
    # contact), resolved by Match._process_orders right after execute().
    pending_tackle: object = field(default=None, repr=False, compare=False)
    # Set by rules AI (orders.py's _try_push_kick, via MoveOrder /
    # GetPossessionOrder) or neural AI (apply_nn_action.py) during approach;
    # engine fires the kick on first-touch (_update_loose_ball_pickup),
    # skipping CONTROLLING_BALL entirely -- a true one-touch, no
    # control-time delay, no control_speed_multiplier slowdown. Analogous to
    # tackle_armed. Reset each tick in _process_orders.
    #
    # kick_armed_direction: a 3D unit direction -> fired via
    # Player.kick_with_direction(), the same no-ballistic-solve
    # direct-direction kick used for every other kick (rules AI and neural
    # AI alike), so an armed-then-triggered kick behaves identically to one
    # taken with the ball already in hand.
    # kick_armed_power_fraction is the FINAL value fired later via
    # kick_with_direction's default compensate_for_run=False -- for
    # push-kicks (orders.py's _try_push_kick) it's already run-compensated
    # using arm-time velocity as the estimate, computed once at the point
    # the arm decision is made, not re-compensated fresh at fire time. That
    # matters for BC/replay consumers: bc.py's phase1_labels() reads this
    # same field on approach ("armed but not yet fired") ticks, so it must
    # already equal what actually gets fired -- compensating at fire time
    # instead would make the recorded "intent" and the "actual kick" carry
    # two different power values for the same touch, a real discontinuity
    # a learner would have to paper over. Arm and fire are typically the
    # same or an adjacent tick, so using arm-time velocity as the estimate
    # costs essentially no accuracy for the win of never diverging from the
    # label at all.
    kick_armed: bool = field(default=False, repr=False, compare=False)
    kick_armed_direction: "Vector3 | None" = field(default=None, repr=False, compare=False)
    kick_armed_power_fraction: float = field(default=0.85, repr=False, compare=False)
    kick_armed_spin: "Vector3 | None" = field(default=None, repr=False, compare=False)
    # Set by _update_loose_ball_pickup when CONTROLLING_BALL begins; read by kick_direct/
    # kick_with_direction to inflate first-touch error automatically. 0.0 when not controlling.
    firsttime_difficulty: float = field(default=0.0, repr=False, compare=False)

    # Unconditional per-tick kick output capture — set inside kick_direct() every
    # time it actually executes kick physics, regardless of on_kick being set and
    # regardless of which Order (or no Order, e.g. MoveOrder's push-kick)
    # triggered it. Mirrors kicked_this_tick's rationale (see its docstring) but
    # captures the actual kick VECTOR, not just the boolean fact of kicking, so
    # BC label derivation can supervise kick_direction/kick_power/kick_spin for
    # ANY AI that kicks (rules-based, human, future neural variants) with no
    # per-AI wiring. All three are None/unset when the player did not kick this
    # tick (reset alongside kicked_this_tick in Match._process_orders()).
    last_kick_direction: Vector3 | None = field(default=None, repr=False, compare=False)  # 3D unit vector of actual ball velocity
    last_kick_power_fraction: float | None = field(default=None, repr=False, compare=False)
    last_kick_spin: Vector3 | None = field(default=None, repr=False, compare=False)

    # XY unit vector from this player toward whoever they just attempted a tackle on, set by the
    # engine (Match._attempt_tackle_contact) immediately before firing on_tackle -- mirrors
    # last_kick_direction's rationale: gives any on_tackle callback (currently just the UI's
    # kick/tackle swing-animation trigger) the tackle's actual direction with no per-caller wiring,
    # rather than changing on_tackle's own call signature to also pass the target player.
    last_tackle_direction: Vector3 | None = field(default=None, repr=False, compare=False)

    # Display hint: set by the engine when an action fires (kick, tackle,
    # first-touch control, GK save).  The UI layer polls this each frame,
    # records the icon with a wall-clock expiry, then clears it.  Engine
    # logic must not depend on this field.
    action_icon: str | None = field(default=None, repr=False, compare=False)

    # Movement intent — set by execute() / AI each tick, consumed by match._apply_movement().
    # Orders/AI MUST NOT call step_player_towards directly; they set these two fields and the
    # engine applies them via step_player_towards.  desired_speed_mode=None means no movement.
    # Backing field for the `desired_direction` property below (enforces unit-or-zero) —
    # assign via `player.desired_direction = ...`, never this private name directly.
    _desired_direction: Vector3 = field(default_factory=Vector3.zero, repr=False, compare=False)
    desired_speed_mode: SpeedMode | None = field(default=None, repr=False, compare=False)

    # Mirrors desired_speed_mode but is NEVER reset to None by
    # match._apply_movement() -- it always holds whichever SpeedMode was most
    # recently actually consumed, surviving across the ticks where
    # desired_speed_mode reads back None. Exists solely so ai/obs/encoder.py
    # can read "what speed mode is this player's last decision currently
    # asking for" as an observation input (desired_speed_mode itself is
    # unusable for that -- see match._apply_movement()). Never read by any
    # engine/order logic, only by the AI observation layer.
    last_desired_speed_mode: SpeedMode | None = field(default=None, repr=False, compare=False)
    # Gated keeper dive (physics.json movement.goalkeeper_dive_gating; see
    # Match._apply_movement): seconds left in the current dive (0 = not
    # diving) and seconds until the keeper may dive again. Always 0 for
    # outfielders and when gating is off.
    gk_dive_remaining_s: float = field(default=0.0, repr=False, compare=False)
    gk_dive_recovery_s: float = field(default=0.0, repr=False, compare=False)

    radius_m: float = 0.3
    height_m: float = 1.8

    @staticmethod
    def create(
        player_id: str,
        team: Team,
        attributes: PlayerAttributes,
        position: Vector3 | None = None,
        is_goalkeeper: bool = False,
    ) -> "Player":
        cfg = load_attributes_config()["body"]
        return Player(
            player_id=player_id,
            team=team,
            attributes=attributes,
            position=position or Vector3.zero(),
            is_goalkeeper=is_goalkeeper,
            radius_m=cfg["radius_m"],
            height_m=cfg["height_m"],
        )

    @property
    def speed_mps(self) -> float:
        return self.velocity.length_xy()

    @property
    def desired_direction(self) -> Vector3:
        return self._desired_direction

    @desired_direction.setter
    def desired_direction(self, value: Vector3) -> None:
        """Enforces the unit-xy-or-exactly-zero invariant every consumer of
        this field already assumes: step_player_towards() only ever cares
        about direction (it normalizes internally regardless -- magnitude
        here is never physically meaningful), and ai/obs/encoder.py's
        PlayerFeatures.desired_dir_x/y passes this straight through as a
        live observation feature documented as a unit vector. A rules-AI
        order handing this a raw, un-normalized target/velocity vector (as
        orders.py's target_direction docstring explicitly allows for ITS
        OWN local parameter) silently corrupted that observation feature
        for any rules-AI-driven player -- confirmed 2026-09 via the frozen
        player-physics-encoder's live inference blowing up (400+ metre
        horizon predictions) specifically for a Phase1RulesAI-driven
        trainee. Fixed at the two shared chokepoints every Order assignment
        goes through (orders.py's _compute_movement_intent/
        _continue_current_motion, both now normalize their own return
        value) -- this setter is the backstop that turns any FUTURE
        violation (a new call site, a refactor that skips those helpers)
        into an immediate, loud failure instead of another silent
        out-of-distribution observation bug.
        """
        # Tolerance 1e-2, not float-exact: the network path normalizes via
        # raw/(||raw||+eps) (execution_network.py), never a true division by
        # exact norm, so its output deviates from 1.0 by an amount that
        # grows as ||raw|| shrinks (e.g. ||raw||=0.06, a real value seen
        # during grad-norm debugging, gives ||d||=0.999983 -- deviation
        # 1.7e-5; ||raw||=0.001 gives deviation ~1e-3) -- a tight tolerance
        # here would false-positive on ordinary, healthy network output. A
        # genuinely wrong (unnormalized) vector is off by orders of
        # magnitude more than this (the bug this setter exists to catch had
        # length_xy()=4.2), so 1e-2 stays comfortably below any real bug
        # while clearing legitimate eps-normalized outputs down to a fairly
        # small ||raw||~1e-4 before it starts rejecting genuinely-degenerate
        # near-zero raw vectors (also a real thing worth catching).
        length = value.length_xy()
        if length > GEOM_ZERO_EPS and abs(length - 1.0) > 1e-2:
            raise ValueError(
                f"Player.desired_direction must be a unit xy-vector or exactly zero "
                f"(zero = stop) -- got {value!r} with length_xy()={length!r}. "
                f"Normalize before assigning (Vector3.xy().normalized())."
            )
        self._desired_direction = value

    def is_available_to_tackle(self) -> bool:
        return self.state != PlayerState.INACTIVE_TACKLED

    def can_kick(self, match: "Match") -> bool:
        """SINGLE SOURCE OF TRUTH for "a kick by this player can execute right now": it holds the ball.
        (A kick decided without the ball is armed instead and executes at first touch in
        Match._update_loose_ball_pickup.) Used by both kick executors below, by
        ai/action/apply_nn_action.py's fire-vs-arm choice, and by the action-opportunity accounting
        (note_kick_opportunity), so what counts as an opportunity can never drift from what the engine accepts."""
        return match.ball.possessed_by == self.player_id

    def note_kick_opportunity(self, match: "Match") -> None:
        """Record a kick opportunity for this tick iff a kick could execute now (see can_kick and
        entities/action_opportunity.py). Called wherever this player's kick intent is (re)applied."""
        if self.can_kick(match):
            self.opportunity.note_kick_opp(match.tick_index)

    # ------------------------------------------------------------------
    # Atomic action methods — the only correct way to assign Orders.
    # Rules-based PlayerAI subclasses, HybridPlayerAI's order-override
    # channel, and tests all call these. The neural network's execution
    # path (ai/action/apply_nn_action.py) does NOT call these -- it sets
    # desired_direction/desired_speed_mode/tackle_armed directly and never
    # issues an Order at all.
    # Never set player.current_order to an Order dataclass directly
    # from outside this class.
    # ------------------------------------------------------------------

    def kick(self, aim_point: Vector3, power_fraction: float, spin: Vector3) -> None:
        """Issue a KickOrder. Used by the rules-based AI and human input only."""
        from footballcoach.orders import KickOrder
        self.current_order = KickOrder(aim_point=aim_point, power_fraction=power_fraction, spin=spin)

    def _finish_kick(
        self, match: "Match", is_first_touch: bool, log_label: str,
        log_power_fraction: float, adjusted_power: float, spin: "Vector3",
    ) -> None:
        """Shared bookkeeping tail for both direct-physics kick methods
        (kick_direct, kick_with_direction), called AFTER the ball has
        actually been launched (kick_ball/kick_ball_from_direction already
        ran and set match.ball.velocity). The two callers differ only in
        HOW they aim (ballistic solve to a point vs. a raw direction,
        with/without run compensation) -- everything downstream of "the
        ball is now in flight" is identical: clear first-touch control
        state, record last_kick_* for BC/replay consumers, set
        kicked_this_tick, and fire on_kick.

        log_power_fraction is the ORIGINAL (pre-compensation) power_fraction
        the caller passed in, for the debug log line; last_kick_power_fraction
        stores adjusted_power (what was actually passed to the physics
        function), matching each method's prior individual behaviour.
        """
        if is_first_touch:
            self.state = PlayerState.ACTIVE
            self.state_timer_s = 0.0
        match._log_debug(f"{self.player_id} kicked ({log_label})  power={log_power_fraction:.2f}")
        self.kicked_this_tick = True
        self.kick_count += 1
        _vel = match.ball.velocity
        _vel_len = _vel.length()
        self.last_kick_direction = (_vel * (1.0 / _vel_len)) if _vel_len > 1e-6 else None
        self.last_kick_power_fraction = float(adjusted_power)
        self.last_kick_spin = spin
        # Every kick path ends here: the one place a kick is reported as a
        # touch of the ball (offside, engine/offside.py).
        from footballcoach.engine.offside import TOUCH_KICK
        match._on_ball_touched(self, TOUCH_KICK)
        if self.on_kick is not None:
            self.on_kick(self)

    def kick_direct(self, match: "Match", aim_point: Vector3, power_fraction: float, spin: Vector3,
                    compensate_for_run: bool = True, release: bool = True):
        """Execute kick physics immediately WITHOUT issuing a KickOrder.

        THE NEURAL NETWORK CALLS THIS DIRECTLY — no Order is created.
        KickOrder.execute() also delegates here so all kick logic lives in one place.
        Only has effect if this player currently has possession.

        compensate_for_run=True (default, used by neural net): pre-divides
        power_fraction by run_mult so the ball leaves at the intended speed
        regardless of running direction.
        compensate_for_run=False: power_fraction is used raw, so sprinting in
        line with the kick adds the full running boost to ball speed.
        """
        from footballcoach.engine.kicking import kick_ball, compensate_power_for_run_mult, firsttime_difficulty_multiplier, running_power_multiplier
        from footballcoach.engine.movement import effective_top_speed
        if not self.can_kick(match):
            return
        is_first_touch = self.state == PlayerState.CONTROLLING_BALL
        diff_mult = (
            firsttime_difficulty_multiplier(match.kicking_params, self.attributes.kick_precision, self.firsttime_difficulty)
            if is_first_touch else 1.0
        )
        top_speed = effective_top_speed(
            match.movement_params, self.attributes.top_speed, self.stamina,
            has_ball=True, ball_control_attr=self.attributes.ball_control,
        )
        run_mult = running_power_multiplier(
            match.kicking_params.running_power_coefficient, self.velocity,
            aim_point - self.position, top_speed,
        )
        adjusted_power = (
            compensate_power_for_run_mult(power_fraction, run_mult)
            if compensate_for_run
            else power_fraction
        )
        plan = kick_ball(
            match.ball,
            self.position,
            aim_point,
            adjusted_power,
            self.attributes.kick_precision,
            self.attributes.kick_power,
            spin,
            match.rng_reduction,
            match.rng,
            match.kicking_params,
            difficulty_multiplier=diff_mult,
            kicker_velocity=self.velocity,
            kicker_top_speed_mps=top_speed,
            release=release,
        )
        if not release:
            return plan   # the kick as planned; nothing launched, no bookkeeping
        self._finish_kick(match, is_first_touch, "direct", power_fraction, adjusted_power, spin)

    def kick_with_direction(
        self, match: "Match", direction_3d: "Vector3", power_fraction: float, spin: "Vector3",
        compensate_for_run: bool = False, release: bool = True,
    ):
        """Execute a kick with an explicit 3D unit direction vector (no ballistic solve).

        Used by the neural network (default compensate_for_run=False --
        raw power, unchanged) and by rules-AI push-kicks (orders.py's
        _try_push_kick, compensate_for_run=True).

        compensate_for_run=False (default): power_fraction is used raw, so
        sprinting in line with the kick direction adds the full running
        boost to ball speed (kick_ball_from_direction's own run_mult,
        uncancelled) -- same semantics kick_direct's compensate_for_run=False
        has.
        compensate_for_run=True: pre-divides power_fraction by run_mult (same
        formula/inputs kick_ball_from_direction will independently recompute
        internally) so the ball leaves at the intended speed regardless of
        running direction -- mirrors kick_direct's own compensation exactly.
        Without this, a push-kick fired while sprinting dead-in-line with its
        own target (guaranteed by _try_push_kick's heading gate) launches at
        up to (1 + running_power_coefficient) x the speed speed_factor alone
        implies -- confirmed empirically: with running_power_coefficient=0.6,
        a push-kick's actual launch speed was ~1.5x its intended
        (reference_speed * speed_factor) value, making speed_factor changes
        alone barely move the observed kick distance.
        """
        from footballcoach.engine.kicking import (
            kick_ball_from_direction, firsttime_difficulty_multiplier,
            running_power_multiplier, compensate_power_for_run_mult,
        )
        from footballcoach.engine.movement import effective_top_speed
        if not self.can_kick(match):
            return
        is_first_touch = self.state == PlayerState.CONTROLLING_BALL
        diff_mult = (
            firsttime_difficulty_multiplier(match.kicking_params, self.attributes.kick_precision, self.firsttime_difficulty)
            if is_first_touch else 1.0
        )
        top_speed = effective_top_speed(
            match.movement_params, self.attributes.top_speed, self.stamina,
            has_ball=True, ball_control_attr=self.attributes.ball_control,
        )
        if compensate_for_run:
            run_mult = running_power_multiplier(
                match.kicking_params.running_power_coefficient, self.velocity,
                direction_3d, top_speed,
            )
            adjusted_power = compensate_power_for_run_mult(power_fraction, run_mult)
        else:
            adjusted_power = power_fraction
        plan = kick_ball_from_direction(
            match.ball,
            self.position,
            direction_3d,
            adjusted_power,
            self.attributes.kick_precision,
            self.attributes.kick_power,
            spin,
            match.rng_reduction,
            match.rng,
            match.kicking_params,
            difficulty_multiplier=diff_mult,
            kicker_velocity=self.velocity,
            kicker_top_speed_mps=top_speed,
            release=release,
        )
        if not release:
            return plan   # the kick as planned; nothing launched, no bookkeeping
        self._finish_kick(match, is_first_touch, "direct 3D", power_fraction, adjusted_power, spin)

    def pass_ball(
        self,
        target_position: Vector3,
        target_player_id: str | None = None,
        power_fraction: float | None = None,
    ) -> None:
        """Issue a PassOrder toward a position or a specific teammate."""
        from footballcoach.orders import PassOrder
        self.current_order = PassOrder(
            target_position=target_position,
            power_fraction=power_fraction,
            target_player_id=target_player_id,
        )

    def get_possession(self) -> None:
        """Chase the ball / dispossess the carrier."""
        from footballcoach.orders import GetPossessionOrder
        self.current_order = GetPossessionOrder()

    def tackle_player(self, target_player_id: str) -> None:
        """Chase and tackle a specific opposing player."""
        from footballcoach.orders import ChaseTackleOrder
        self.current_order = ChaseTackleOrder(target_player_id=target_player_id)

    def mark_player(self, target_player_id: str) -> None:
        """Mark a specific opposing player."""
        from footballcoach.orders import MarkOrder
        self.current_order = MarkOrder(target_player_id=target_player_id)

    def stop(self) -> None:
        """Decelerate to a standstill."""
        from footballcoach.orders import StopOrder
        self.current_order = StopOrder()

    def save_goal(self) -> None:
        """Goalkeeper only: track incoming shot and move to intercept."""
        from footballcoach.orders import SaveOrder
        self.current_order = SaveOrder()

    def move_to(
        self,
        target_position: Vector3,
        sprint: bool = True,
        max_speed_on_arrival_mps: float | None = None,
    ) -> None:
        """Move toward a target position.

        Used by the rules-based AI and BC label generation.
        The neural execution network drives movement via move_direction,
        applied by setting desired_direction/desired_speed_mode directly in
        ai/action/apply_nn_action.py -- no MoveOrder or call to this method
        is involved.
        """
        from footballcoach.orders import MoveOrder
        self.current_order = MoveOrder(
            target_position=target_position,
            sprint=sprint,
            max_speed_on_arrival_mps=max_speed_on_arrival_mps,
        )

    @property
    def is_inactive(self) -> bool:
        """True while the player is temporarily out of active play (just
        tackled/dispossessed, or having just failed a tackle attempt - see
        engine/tackling.py). Inactive players don't participate in
        player-player collision (others can run straight through them, see
        engine/collision.py's `resolve_player_overlap`), though they can
        still block a shot struck from outside their cylinder that flies
        through it (see `engine/collision.py`'s
        `resolve_ball_block_by_inactive_players`)."""
        return self.state == PlayerState.INACTIVE_TACKLED
