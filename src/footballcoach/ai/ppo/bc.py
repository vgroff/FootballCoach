"""Behavioural cloning (BC) support for rules-based AI bootstrapping.

Two modes, both configurable via ai_config.json['bc']:

1. **Pre-training** (before PPO starts):
   Run ``BCPretrainer.pretrain(env, n_steps)`` which rolls the rules-based AI
   in the environment and trains the network via pure supervised cross-entropy
   on the resulting (obs, label) pairs. This gives the network a decent
   starting point before PPO exploration begins.

2. **Auxiliary loss during PPO** (annealed to zero):
   At each PPO rollout-collection step, ``label_fn(env)`` is called to get a
   ``BCLabel`` for the current state. These labels are stored in the rollout
   buffer and later used in ``_ppo_update()`` as an auxiliary cross-entropy
   term weighted by ``bc_aux_coeff`` (linearly annealed to 0.0).

   This keeps the network from drifting too far from sensible behaviour early
   in PPO training while still letting the RL signal take over as it matures.

Design rule: BC labels do NOT go through the PPO importance ratio / clipping.
They are a separate, additive loss term. This means they can use actions taken
by the rules-based AI (which has no π_old) without corrupting PPO's math.

Flat tensor layout for stored BC labels (27 floats per step):
  [0]  shoot
  [1]  pass_
  [2]  move
  [3]  tackle
  [4]  get_possession_extra
  [5]  mark
  [6]  hold_position
  [7]  move_dir_x        (unit vector component; 0.0 if dir not applicable)
  [8]  move_dir_y
  [9]  sprint
  [10] move_region_x_m   (physical x of move target in metres; 0.0 if not applicable)
  [11] move_region_y_m   (physical y of move target in metres; 0.0 if not applicable)
  [12] kick_this_tick    (1.0 = player is kicking this step, 0.0 otherwise)
  [13] tackle_attempt    (1.0 = player is tackling this step, 0.0 otherwise)
  [14] valid             (1.0 = use this label, 0.0 = skip BC loss for this step)
  [15] exec_move         (1.0 = player is moving, 0.0 = standstill)
  [16] ai_type           (0.0=rules, 1.0=immobile, 2.0=neural [reserved, unused] -
                          which AI controlled this player when the label was
                          recorded; visible to the VALUE head only, never the
                          policy heads - see ai/knowledge.md)
  [17] opponent_ai_type  (same 0/1/2 coding as [16], but for the OTHER player
                          in the match at this same tick. In 1v1 phases this is
                          unambiguous - the single other player. Recorded
                          directly at demo-recording time rather than joined
                          across rows after the fact, since the two players'
                          rows are not otherwise correlatable once interleaved.
                          Used to build the value-only ``other_ai_type``
                          side-channel for BC/value pretraining - see
                          ai/knowledge.md "Opponent-AI-type (value-only)".)
  [18] kick_dir_x        (unit vector component of the kick target direction;
                          0.0 if not applicable. Read from
                          Player.last_kick_direction, set inside kick_direct().)
  [19] kick_dir_y
  [20] kick_power        (power_fraction actually used for the kick, [0, 1];
                          0.0 if not applicable. Read from
                          Player.last_kick_power_fraction.)
  [21] kick_spin_x       (raw kick spin vector; 0.0 if not applicable. Read
                          from Player.last_kick_spin.)
  [22] kick_spin_y
  [23] kick_spin_z
  [24] kick_dir_z         (3D unit vector's z component -- see [18]/[19])
  [25] heading_sin        (sin(player.heading_rad) -- CURRENT state, read
                          directly, not derived from any Order/execute()
                          simulation. Always populated whenever `player` was
                          resolved, regardless of which order branch below
                          fires.)
  [26] heading_cos
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from footballcoach.ai.action.distributions import configured_kick_power_floor, kick_power_from_raw
from footballcoach.ai.config import load_ai_config


def _kick_power_physical(raw: "torch.Tensor") -> "torch.Tensor":
    """The kick_power head's raw output as the executed power fraction
    (ppo.kick_power_floor + (1 - floor) * sigmoid(raw)) -- what BC labels/targets are in."""
    return kick_power_from_raw(raw, configured_kick_power_floor())

# Columns of bc_loss_from_tensor(..., return_group_rows=True)["rows"]: the
# per-row loss split the per-phase / per-role BC coefficients act on
# (ai/ppo/bc_sources.py). kick_aim = kick direction + spin.
GROUP_ROW_COLUMNS: tuple[str, ...] = ("other", "kick_gate", "kick_power", "kick_aim", "tackle")


def kick_power_bce(raw: "torch.Tensor", target_power: "torch.Tensor") -> "torch.Tensor":
    """Per-row soft-target BCE for the kick_power head, as KL(y || s): the
    target power fraction mapped past the floor to y in [0, 1] (the same map
    kick_power_from_raw inverts), s = sigmoid(raw). Its gradient on raw is
    exactly s - y (the sigmoid's slope cancels, unlike an MSE on the power
    fraction), it is bounded and needs no clamping at y = 0 or 1, and its
    minimum is s = y. Reported as BCE - H(y), the KL, so a matched head reads
    0 (same gradient as the plain BCE)."""
    floor = configured_kick_power_floor()
    y = ((target_power - floor) / (1.0 - floor)).clamp(0.0, 1.0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(raw, y, reduction="none")
    entropy = -(torch.xlogy(y, y) + torch.xlogy(1.0 - y, 1.0 - y))
    return bce - entropy


log = logging.getLogger("footballcoach.ai.bc")

BC_LABEL_DIM = 27  # elements in the flat label vector (see module docstring)

# Single source of truth: ai/obs/encoder.py normalizes live BallFeatures
# spin_x/y/z by this same config value. Read once at import time (NOT
# hardcoded here) so this can never silently drift out of sync with the live
# encoder the way it previously did -- ai_config.json's own
# ball_spin_nn_norm_rad_s comment warns this exact drift will happen if the
# config value changes without a matching hand-edit here. Deliberately NOT
# the same as physics_pretrain's BALL_SPIN_NORM_DIVISOR_RAD_S (=30.0,
# ball_episode_gen.py) -- that constant is intentionally decoupled from this
# config value for its own reasons (dataset-shard normalization stability);
# this module operates on live BC data in the live encoder's normalization
# space, not physics_pretrain's. Not a physical spin bound: kick_spin is an
# unsquashed/unbounded regression head (plain Normal, no SquashedNormalHead --
# see ppo_trainer.py's _kick_spin_dist), so this only calibrates the BC MSE
# loss scale, it does not clip or limit what the network can represent.
_SPIN_NN_NORM_RAD_S: float = float(load_ai_config()["observation"]["ball_spin_nn_norm_rad_s"])

# Indices into the flat label vector
_I_SHOOT          = 0
_I_PASS           = 1
_I_MOVE           = 2
_I_TACKLE         = 3
_I_GP_EXTRA       = 4
_I_MARK           = 5
_I_HOLD           = 6
_I_DIR_X          = 7
_I_DIR_Y          = 8
_I_SPRINT         = 9
_I_REGION_X       = 10
_I_REGION_Y       = 11
_I_KICK_THIS_TICK = 12
_I_TACKLE_ATTEMPT = 13
_I_VALID          = 14
_I_EXEC_MOVE      = 15
_I_AI_TYPE        = 16
_I_OPPONENT_AI_TYPE = 17
_I_KICK_DIR_X     = 18
_I_KICK_DIR_Y     = 19
_I_KICK_POWER     = 20
_I_KICK_SPIN_X    = 21
_I_KICK_SPIN_Y    = 22
_I_KICK_SPIN_Z    = 23
_I_KICK_DIR_Z     = 24  # kick_direction z component (3D unit vector with indices 18, 19, 24)
_I_HEADING_SIN    = 25
_I_HEADING_COS    = 26

# ai_type integer codes (see module docstring layout table)
AI_TYPE_RULES    = 0.0
AI_TYPE_IMMOBILE = 1.0
AI_TYPE_NEURAL   = 2.0  # reserved, unused - no neural demo-recording mode yet

# Standard pitch half-dimensions used to normalise move_region supervision.
# Kept as constants here so bc_loss_from_tensor doesn't need a pitch object.
_PITCH_HALF_LENGTH_M = 52.5
_PITCH_HALF_WIDTH_M  = 34.0


@dataclass
class BCLabel:
    """Rules-based supervision label for one decision step.

    All Bernoulli targets are floats in {0.0, 1.0}.
    ``move_direction`` is a (dx, dy) unit vector or ``None`` to skip the
    direction loss (e.g. when movement is not the selected action).
    ``valid=False`` skips BC loss entirely for this step.
    """
    shoot: float = 0.0
    pass_: float = 0.0
    move: float = 0.0
    tackle: float = 0.0
    get_possession_extra: float = 0.0  # raw gp head, not derived gp_prob
    mark: float = 0.0
    hold_position: float = 0.0
    move_direction: Optional[np.ndarray] = None  # shape (2,) unit vector
    sprint: float = 1.0
    move_region_center_m: Optional[np.ndarray] = None  # shape (2,) physical metres
    kick_this_tick: float = 0.0   # execution: 1.0 if player is kicking this step
    tackle_attempt: float = 0.0   # execution: 1.0 if player is attempting a tackle
    exec_move: float = 1.0        # execution: 1.0 if player is moving, 0.0 = standstill
    valid: bool = True
    ai_type: float = AI_TYPE_RULES  # which AI produced this label (see AI_TYPE_* constants)
    opponent_ai_type: float = AI_TYPE_IMMOBILE  # which AI controls the OTHER player (see AI_TYPE_* constants)
    kick_direction: Optional[np.ndarray] = None      # shape (3,) 3D unit vector of actual launch direction
    kick_power_fraction: Optional[float] = None       # [0, 1], None if not kicking
    kick_spin: Optional[np.ndarray] = None            # shape (3,), None if not kicking
    heading_sin: float = 0.0  # sin(player.heading_rad) -- current state, not order-simulated
    heading_cos: float = 0.0

    def to_array(self) -> np.ndarray:
        """Pack into a flat float32 array of length BC_LABEL_DIM."""
        arr = np.zeros(BC_LABEL_DIM, dtype=np.float32)
        arr[_I_SHOOT]    = self.shoot
        arr[_I_PASS]     = self.pass_
        arr[_I_MOVE]     = self.move
        arr[_I_TACKLE]   = self.tackle
        arr[_I_GP_EXTRA] = self.get_possession_extra
        arr[_I_MARK]     = self.mark
        arr[_I_HOLD]     = self.hold_position
        if self.move_direction is not None:
            arr[_I_DIR_X] = float(self.move_direction[0])
            arr[_I_DIR_Y] = float(self.move_direction[1])
        arr[_I_SPRINT]         = self.sprint
        if self.move_region_center_m is not None:
            arr[_I_REGION_X] = float(self.move_region_center_m[0])
            arr[_I_REGION_Y] = float(self.move_region_center_m[1])
        arr[_I_KICK_THIS_TICK] = self.kick_this_tick
        arr[_I_TACKLE_ATTEMPT] = self.tackle_attempt
        arr[_I_VALID]          = 1.0 if self.valid else 0.0
        arr[_I_EXEC_MOVE]      = self.exec_move
        arr[_I_AI_TYPE]        = self.ai_type
        arr[_I_OPPONENT_AI_TYPE] = self.opponent_ai_type
        if self.kick_direction is not None:
            arr[_I_KICK_DIR_X] = float(self.kick_direction[0])
            arr[_I_KICK_DIR_Y] = float(self.kick_direction[1])
            arr[_I_KICK_DIR_Z] = float(self.kick_direction[2]) if len(self.kick_direction) > 2 else 0.0
        if self.kick_power_fraction is not None:
            arr[_I_KICK_POWER] = float(self.kick_power_fraction)
        if self.kick_spin is not None:
            arr[_I_KICK_SPIN_X] = float(self.kick_spin[0])
            arr[_I_KICK_SPIN_Y] = float(self.kick_spin[1])
            arr[_I_KICK_SPIN_Z] = float(self.kick_spin[2])
        arr[_I_HEADING_SIN] = self.heading_sin
        arr[_I_HEADING_COS] = self.heading_cos
        return arr

    @staticmethod
    def invalid() -> "BCLabel":
        """A label that contributes zero BC loss."""
        return BCLabel(valid=False)


def _smooth_target(target: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Pull a Bernoulli target towards 0.5. Shared by the BCE loss and its analytic floor."""
    return target * (1.0 - smoothing) + 0.5 * smoothing


# ---------------------------------------------------------------------------
# Rules-based label generators
# ---------------------------------------------------------------------------

def _ai_type_of(ai) -> float:
    """Classify a ``player.ai`` instance into an AI_TYPE_* code for the
    value-only ``ai_type``/``opponent_ai_type`` side channel. Checked in this
    order: rules-based first (``Phase1RulesAI``), then neural
    (``NeuralPlayerAI`` — also matches ``HybridPlayerAI``, a subclass), else
    immobile (``ai is None`` or anything else)."""
    from footballcoach.rules_ai import Phase1RulesAI, NeuralPlayerAI
    if isinstance(ai, Phase1RulesAI):
        return AI_TYPE_RULES
    if isinstance(ai, NeuralPlayerAI):
        return AI_TYPE_NEURAL
    return AI_TYPE_IMMOBILE


def phase1_labels(env, player_id: str = None) -> BCLabel:
    """``env``-based convenience wrapper around ``phase1_labels_for_player()``
    -- resolves ``player``/``match`` off ``env`` and delegates. Safe to call
    at ANY point where ``env.match``'s CURRENT state is the state you want a
    label for (e.g. record_demonstrations.py's recording loop, which always
    calls this either BEFORE that decision interval's own env.step() or
    synchronously from inside an on_kick/on_tackle callback -- both points
    where "current state" and "the state the observation was captured from"
    are the same instant).

    Do NOT use this to label a transition captured earlier (e.g. via
    NeuralPlayerAI's own last_transition/obs) -- ``env.match`` has moved on
    by the time such a transition is available to a caller (env.step() has
    already returned, meaning a full tick's worth of _apply_movement has
    already run past the instant the observation was captured at -- see
    phase1_labels_for_player()'s own docstring for why this matters and
    NeuralPlayerAI's bc_label_fn mechanism, which computes the label
    DURING act(), at the same instant as the observation, specifically to
    avoid this). Returns BCLabel.invalid() when ``env.match`` is None; an
    unknown player id raises KeyError (it used to return an invalid label
    silently, which no caller relied on -- checked 2026-11-15).
    """
    match = env.match
    if player_id is None:
        player_id = env.trainee_player_id
    if match is None:
        return BCLabel.invalid()
    player = match.player_by_id(player_id)
    return phase1_labels_for_player(player, match)


def _counterfactual_execution(player: "Player", match: "Match", order) -> dict:
    """Run ``order.execute()`` ONCE on ``player`` as it stands, read back every
    execution-level field it produced (movement intent, push-kick fire/arm,
    tackle arm), and restore EVERYTHING it touched, so the call has zero effect
    on the real match (positions, flags, callbacks, ball, and the shared
    ``match.rng``). Shared by phase1_labels_for_player and the role-based BC
    experts (ai/bc/role_experts.py); see phase1_labels_for_player's docstring
    for why each field is read from this counterfactual, never from the real
    (possibly neural-driven) player, and why the per-tick flags are reset first.

    Returns {move_direction, sprint_label, exec_move_label, kick_this_tick,
    kick_direction, kick_power_fraction, kick_spin, tackle_attempt, completed
    (execute()'s return: the order finished this tick), order_after (the order
    the player would hold next: ``order`` itself unless it handed over to
    another, e.g. a ShootOrder pausing for a blocker)}. ``order``'s own
    internal state (status, reached_target, ...) does advance: callers pass a
    fresh order (phase 1) or the expert's shadow order, whose progress should
    track the real player (ai/bc/role_experts.py).
    """
    move_direction = None
    sprint_label = 0.0
    exec_move_label = 0.0
    kick_this_tick = 0.0
    kick_direction = None
    kick_power_fraction = None
    kick_spin = None
    tackle_attempt = 0.0

    # Snapshot everything execute() might mutate, so this exploratory
    # call has ZERO effect on the real simulation.
    _snap_pos = player.position
    _snap_vel = player.velocity
    _snap_heading = player.heading_rad
    _snap_desired_dir = player.desired_direction
    _snap_desired_speed = player.desired_speed_mode
    _snap_kicked_this_tick = player.kicked_this_tick
    _snap_kick_count = player.kick_count
    _snap_last_kick_dir = player.last_kick_direction
    _snap_last_kick_power = player.last_kick_power_fraction
    _snap_last_kick_spin = player.last_kick_spin
    _snap_kick_armed = player.kick_armed
    _snap_kick_armed_dir = player.kick_armed_direction
    _snap_kick_armed_power = player.kick_armed_power_fraction
    _snap_kick_armed_spin = player.kick_armed_spin
    _snap_tackle_armed = player.tackle_armed
    _snap_current_order = player.current_order
    _snap_on_possession_gained = player.on_possession_gained
    _snap_on_kick = player.on_kick
    _snap_on_tackle = player.on_tackle
    _snap_on_tackle_result = player.on_tackle_result
    _snap_on_auto_tackle_result = player.on_auto_tackle_result
    _snap_ball_possessed_by = match.ball.possessed_by
    _snap_ball_velocity = match.ball.velocity
    _snap_ball_position = match.ball.position
    # match.rng: Player.kick_direct() -> kicking._launch_ball()/
    # kick_ball_from_direction() -> _release_kick() draws its yaw/pitch
    # noise from match.rng (a SINGLE Random instance shared by the whole
    # simulation -- see entities/player.py's kick_direct(), which passes
    # match.rng straight through). If this exploratory execute() call
    # causes a real push-kick to fire, it draws 2 real rng.gauss() calls
    # from that SAME shared stream -- silently desyncing every
    # subsequent REAL random draw in this match (kick noise, tackle
    # rolls, anything else keyed off match.rng) from what it would have
    # been had this label never been computed. getstate()/setstate()
    # (not just noting "a kick happened") is the only way to undo this
    # exactly -- there's no way to know in advance how many draws (0, 2,
    # or more via retries) execute() will consume.
    _snap_rng_state = match.rng.getstate()
    # A counterfactual kick or pickup is a ball touch: Match._on_ball_touched
    # would update the REAL match's offside restrictions / call.
    _snap_offside_state = match.offside_state.copy()
    # Every attribute of the player and the ball, restored wholesale below on
    # top of the named fields above. The named list missed fields a kick also
    # writes: Player._finish_kick ends a first touch (state CONTROLLING_BALL ->
    # ACTIVE, state_timer_s -> 0) and the launch sets ball.spin, so before
    # 2026-11-16 a counterfactual push-kick could cut the REAL trainee's ball
    # control short or overwrite the ball's spin (measured on checkpoint 763:
    # 4 control cuts and 33 spin overwrites in 5746 phase-1 label calls; 8 of
    # 60 fully seeded episodes diverged with labels on vs off, 0 after this).
    # tests/ai_unit/test_counterfactual_is_invisible.py diffs every attribute.
    _snap_player_vars = dict(vars(player))
    _snap_ball_vars = dict(vars(match.ball))
    # order is a FRESH object from Phase1RulesAI().act() above (not
    # current_exec), so its own internal state starts clean.
    player.current_order = order
    # Reset the same three per-tick flags Match._process_orders() itself
    # resets before running a REAL order's execute() (see that method:
    # "Reset before this tick's AI/order execution so kick_direct() ...
    # can set it fresh"). This exploratory execute() call bypasses
    # _process_orders entirely, so without this reset it would evaluate
    # the hypothetical order on top of whatever kicked_this_tick/
    # kick_armed/tackle_armed the REAL tick's REAL order already left
    # behind -- contaminating "would the rules AI arm/fire right now"
    # with leftover state from whichever AI is actually driving the
    # player. Matching the real per-tick reset makes this genuinely
    # stateless, independent of real history, exactly like decide().
    player.kicked_this_tick = False
    player.kick_armed = False
    player.tackle_armed = False
    # Prevent on_kick/on_tackle/on_tackle_result from firing real callbacks
    # during this exploratory execute() (e.g. record_demonstrations.py wires
    # these to _record_now(), which would otherwise recursively re-enter here).
    player.on_kick = None
    player.on_tackle = None
    player.on_tackle_result = None
    player.on_auto_tackle_result = None
    # The game log is not part of the match state, but a counterfactual's log
    # lines ("shot at goal", "push-kick ...") describe things that never
    # happened, so the UI's log must not see them.
    _snap_log_callback = match.log_callback
    match.log_callback = None
    _completed, _order_after = False, order
    try:
        _dt = match.dt_s
        _completed = bool(order.execute(player, match, _dt))
        # The order the player would hold next: normally ``order`` itself,
        # but an order may hand over to another one (ShootOrder pausing for a
        # blocker installs a MoveOrder). Read before the restore below.
        _order_after = player.current_order
        # The order's kick intent (engine/kick_intent.py) is READ, not carried
        # out: kick_label_fields asks the same kick functions for the planned
        # launch with release=False (no ball, no rng, no bookkeeping). Since
        # 2026-11-16 the kick-direction label is that intended launch direction,
        # before the random kick error (it used to be the noisy direction the
        # ball actually left at, from a real counterfactual kick).
        _kick = None
        # Likewise a tackle intent (ChaseTackleOrder on contact) is read, not
        # resolved: the network's equivalent is arming a tackle.
        _tackle_intent = player.pending_tackle is not None
        player.pending_tackle = None
        if player.pending_kick is not None:
            from footballcoach.engine.kick_intent import kick_label_fields
            _intent, player.pending_kick = player.pending_kick, None
            _kick = kick_label_fields(player, match, _intent)
        if player.desired_speed_mode is not None:
            from footballcoach.engine.movement import SpeedMode
            move_direction_raw = player.desired_direction
            if move_direction_raw.length_xy() > 1e-6:
                _n = move_direction_raw.normalized()
                move_direction = np.array([_n.x, _n.y], dtype=np.float32)
            sprint_label = 1.0 if player.desired_speed_mode is SpeedMode.SPRINT else 0.0
            exec_move_label = 0.0 if player.desired_speed_mode is SpeedMode.STANDSTILL else 1.0
        # kick_this_tick / kick_direction / kick_power_fraction /
        # kick_spin: same formula this function used to apply to the
        # REAL executed state, now applied to the COUNTERFACTUAL
        # post-execute() state -- a genuine "did the rules AI's own
        # hypothetical order actually fire or arm a push-kick right
        # now" answer, independent of whoever is really driving
        # *player*. See Player.kicked_this_tick's docstring: kick_direct()
        # sets it unconditionally whenever it actually executes kick
        # physics, including MoveOrder's push-kick path (rules_ai.py's
        # box-run), which never creates a separate Shoot/Kick/PassOrder.
        if _kick is not None:
            kick_this_tick = 1.0
            _d, _s = _kick["direction"], _kick["spin"]
            kick_direction = np.array([_d.x, _d.y, _d.z], dtype=np.float32)
            kick_power_fraction = _kick["power_fraction"]
            kick_spin = np.array([_s.x, _s.y, _s.z], dtype=np.float32)
        elif player.kicked_this_tick:
            # A kick some code path still fired directly (no order does since
            # kick intents): real post-physics values.
            kick_this_tick = 1.0
            if player.last_kick_direction is not None:
                kick_direction = np.array(
                    [player.last_kick_direction.x, player.last_kick_direction.y, player.last_kick_direction.z],
                    dtype=np.float32,
                )
            kick_power_fraction = player.last_kick_power_fraction
            if player.last_kick_spin is not None:
                kick_spin = np.array(
                    [player.last_kick_spin.x, player.last_kick_spin.y, player.last_kick_spin.z],
                    dtype=np.float32,
                )
        elif player.kick_armed and player.kick_armed_direction is not None:
            # Approach tick: arm intent with the pre-computed direction/power.
            kick_this_tick = 1.0
            _d = player.kick_armed_direction
            kick_direction = np.array([_d.x, _d.y, _d.z], dtype=np.float32)
            kick_power_fraction = player.kick_armed_power_fraction
            kick_spin = np.zeros(3, dtype=np.float32)
        # tackle_attempt: an armed tackle (GetPossessionOrder / MarkOrder, via
        # Match._run_get_possession_behaviour) or a ChaseTackleOrder's tackle
        # intent on contact -- both are what the network expresses by arming.
        if player.tackle_armed or _tackle_intent:
            tackle_attempt = 1.0
    finally:
        # Restore EVERYTHING — this call must be perfectly invisible to
        # the real simulation.
        player.position = _snap_pos
        player.velocity = _snap_vel
        player.heading_rad = _snap_heading
        player.desired_direction = _snap_desired_dir
        player.desired_speed_mode = _snap_desired_speed
        player.kicked_this_tick = _snap_kicked_this_tick
        player.kick_count = _snap_kick_count
        player.last_kick_direction = _snap_last_kick_dir
        player.last_kick_power_fraction = _snap_last_kick_power
        player.last_kick_spin = _snap_last_kick_spin
        player.kick_armed = _snap_kick_armed
        player.kick_armed_direction = _snap_kick_armed_dir
        player.kick_armed_power_fraction = _snap_kick_armed_power
        player.kick_armed_spin = _snap_kick_armed_spin
        player.tackle_armed = _snap_tackle_armed
        player.current_order = _snap_current_order
        player.on_possession_gained = _snap_on_possession_gained
        player.on_kick = _snap_on_kick
        player.on_tackle = _snap_on_tackle
        player.on_tackle_result = _snap_on_tackle_result
        player.on_auto_tackle_result = _snap_on_auto_tackle_result
        match.ball.possessed_by = _snap_ball_possessed_by
        match.ball.velocity = _snap_ball_velocity
        match.ball.position = _snap_ball_position
        match.rng.setstate(_snap_rng_state)
        match.offside_state = _snap_offside_state
        match.log_callback = _snap_log_callback
        for _obj, _saved in ((player, _snap_player_vars), (match.ball, _snap_ball_vars)):
            _d = vars(_obj)
            for _k in [k for k in _d if k not in _saved]:
                del _d[_k]
            _d.update(_saved)

    return dict(
        move_direction=move_direction,
        sprint_label=sprint_label,
        exec_move_label=exec_move_label,
        kick_this_tick=kick_this_tick,
        kick_direction=kick_direction,
        kick_power_fraction=kick_power_fraction,
        kick_spin=kick_spin,
        tackle_attempt=tackle_attempt,
        completed=_completed,
        order_after=_order_after,
    )


def phase1_labels_for_player(player: "Player", match: "Match") -> BCLabel:
    """Derive BC labels for Phase 1 by asking Phase1RulesAI what it would do,
    from ``player``'s CURRENT state in ``match`` (whatever that state is at
    the moment this is called -- see the CRITICAL timing note below).

    Instantiates a temporary Phase1RulesAI, calls act() on the current match
    state, and reads back the order it sets — so the labels are always exactly
    in sync with the rules AI behaviour, with no duplicated logic here.

    EVERY execution-level field (move_direction, sprint, exec_move,
    kick_this_tick, kick_direction, kick_power_fraction, kick_spin,
    tackle_attempt) comes from ONE counterfactual run of the decided order's
    execute() -- fully snapshotted/reset/restored so it has ZERO effect on
    the real match (see the block below) -- and is read back from whatever
    actually landed on the player. No execution field is ever read from the
    REAL, already-executed state of whichever AI is really driving *player*
    right now. An earlier version of this function did exactly that for
    kick_this_tick/kick_direction/kick_power_fraction/kick_spin/
    tackle_attempt specifically (reasoning: Phase1RulesAI only expresses
    kick/tackle intent through real physics execution, so there was no
    "just ask it" shortcut the way there is for move_direction) -- but since
    those fields are keyed off Player-level flags (kicked_this_tick,
    kick_armed, tackle_armed) that are equally real regardless of WHICH ai
    set them, that meant during on-policy PPO/DAgger training (the trainee's
    own NeuralPlayerAI physically driving the player) these five fields
    silently echoed the STUDENT's own kick/tackle behaviour back at it
    instead of the rules AI's — providing no corrective signal at all for
    "should I be kicking/tackling here". Fixed by running the SAME
    counterfactual execute() move_direction/sprint/exec_move already use,
    and reading these five fields off ITS result instead.

    CRITICAL -- CALLER-SIDE TIMING (fixed 2026-09, second bug in the same
    area): this function reads ``player``'s CURRENT position/velocity/
    heading/ball-state, exactly as they stand at the moment THIS FUNCTION is
    called. ``Match.step()`` runs ``_process_orders(dt)`` (where a REAL
    decision -- and the observation NeuralPlayerAI encodes for it --
    happens, using state as of the START of that tick) and ONLY AFTERWARD
    runs ``_apply_movement(dt)`` (which actually advances position/
    velocity/heading for that tick, via ``step_player_towards``). Calling
    this function AFTER a full ``env.step()`` has already returned means it
    sees POST-movement state -- one physics tick (1/30s) further along than
    whatever observation the label is meant to accompany. This mismatch is
    small for move_direction (a multi-metre-away target heading barely
    changes over 33ms) but can be large for kick/tackle, whose gates
    (``_try_push_kick``'s ``min_dist_m``/``max_heading_error_deg``,
    run-compensated power) are sensitive to instantaneous position/heading/
    velocity and can even flip a boolean fire/no-fire decision right at a
    threshold. FIXED by moving the call site: ``NeuralPlayerAI.act()`` now
    calls its own ``bc_label_fn`` (this function, via
    ``bc_label_fn_for_phase_player()``) INTERNALLY, at the exact instant it
    encodes the observation -- see that method's own ``bc_label_fn``
    parameter. Any caller that instead calls this function later, after a
    full ``env.step()`` has returned (the OLD, now-fixed pattern), is back
    to the same bug.

    CRITICAL -- SHARED RNG STREAM (fixed 2026-09, third bug in the same
    area): if the counterfactual ``order.execute()`` below causes a real
    push-kick to fire, ``Player.kick_direct()`` draws its yaw/pitch noise
    from ``match.rng`` -- a SINGLE ``random.Random`` instance shared by the
    ENTIRE simulation (every kick, tackle roll, etc. in this match). Without
    protecting it, this exploratory call would silently consume real draws
    from that shared stream, desyncing every subsequent genuine random
    outcome in the match from what it would have been had this label never
    been computed -- a real determinism leak, not just a label-accuracy
    issue. Fixed the same way as every other field this function must leave
    untouched: ``match.rng.getstate()``/``setstate()`` around the whole
    counterfactual block (see below).

    See ``tests/ai_unit/test_phase1_labels_timing.py`` for regression tests
    covering both bugs (they fail loudly if either invariant is ever broken
    again), and ``ai/knowledge.md``'s "Orders vs execution-network labels
    boundary" for the full history of all three timing/leak bugs in this
    area.

    All quantities returned here (``move_direction``, ``move_region_center_m``,
    ``kick_direction``, ``kick_spin``, ...) are in raw WORLD/ENGINE-FRAME
    coordinates, matching the world-frame observations from ``obs/encoder.py``.
    No canonical-AI-frame mirroring happens here — that transform is applied
    later, as a thin wrapper around network forward calls (see
    ``ai/obs/canonical.py``), not baked into recorded/generated labels.
    """
    from footballcoach.rules_ai import Phase1RulesAI
    from footballcoach.orders import MoveOrder, GetPossessionOrder

    # heading_sin/cos: CURRENT player state, read directly -- same category as
    # player.stamina/player.position elsewhere in this function, not an
    # execution-simulation artifact like move_direction below (see the
    # snapshot/execute()/restore block's own docstring note), so no
    # snapshot/restore dance is needed here.
    heading_sin = math.sin(player.heading_rad)
    heading_cos = math.cos(player.heading_rad)

    # ai_type reflects which AI actually controls *player* right now (rules
    # vs neural vs immobile) — NOT which AI the label was derived from (this
    # function always queries Phase1RulesAI internally regardless of the
    # caller).
    ai_type = _ai_type_of(player.ai)

    # opponent_ai_type: which AI controls the OTHER player in the match right
    # now. Phase 1 is strictly 1v1, so "the other player" is unambiguous —
    # any player in match.players that isn't `player`. Falls back to
    # AI_TYPE_IMMOBILE if no other player is found (should not happen in a
    # well-formed 1v1 scenario).
    opponent_ai_type = AI_TYPE_IMMOBILE
    for _p in match.players:
        if _p.player_id != player.player_id:
            opponent_ai_type = _ai_type_of(_p.ai)
            break

    current_exec = player.current_order

    # Decision heads reflect what the rules AI DECIDES next.
    # Temporarily clear current_order so the AI always produces a fresh decision.
    #
    # decision_interval_ticks=1 (bypassing Phase1RulesAI's own config-driven
    # default) is deliberate, not an oversight: this ephemeral instance is
    # constructed fresh on every call, so it never accumulates decision-
    # cadence state across ticks the way the REAL match's persistent
    # Phase1RulesAI instance does -- and this function is already only
    # invoked once per real decision (see ppo_trainer.py's training loop,
    # which calls bc_label_fn only on ticks env.last_trainee_transition is
    # non-None, i.e. exactly the ticks a real decision was just made). A
    # throttled default here would silently disagree with the real match's
    # own decision about WHEN to decide, breaking replay equivalence
    # (confirmed: test_rules_ai_nn_replay_equivalence.py failed with the
    # class default before this fix). Always decide immediately when asked.
    player.current_order = None
    try:
        Phase1RulesAI(decision_interval_ticks=1).act(player, match, trial_tick=0)
        order = player.current_order
    finally:
        player.current_order = current_exec  # always restore

    # Execution-level fields (move_direction / sprint / exec_move / kick_* /
    # tackle_attempt) must NEVER be hand-derived from Order fields (bypasses
    # braking/repulsion/turn-limiting/push-kick logic in
    # _compute_movement_intent()/_try_push_kick()). Instead, run the decided
    # order's execute() once (fully snapshotted/reset/restored so it has
    # ZERO effect on the real match) and read back what actually landed on
    # the player. See ai/knowledge.md "Orders vs execution-network labels
    # boundary".
    move_direction = None
    sprint_label = 0.0
    exec_move_label = 0.0
    move_region_center = None
    kick_this_tick = 0.0
    kick_direction = None
    kick_power_fraction = None
    kick_spin = None
    tackle_attempt = 0.0

    if isinstance(order, (MoveOrder, GetPossessionOrder)):
        _cf = _counterfactual_execution(player, match, order)
        move_direction = _cf["move_direction"]
        sprint_label = _cf["sprint_label"]
        exec_move_label = _cf["exec_move_label"]
        kick_this_tick = _cf["kick_this_tick"]
        kick_direction = _cf["kick_direction"]
        kick_power_fraction = _cf["kick_power_fraction"]
        kick_spin = _cf["kick_spin"]
        tackle_attempt = _cf["tackle_attempt"]
    if isinstance(order, MoveOrder):
        move_region_center = np.array(
            [order.target_position.x, order.target_position.y], dtype=np.float32
        )
        return BCLabel(
            move=1.0,
            sprint=sprint_label,
            move_direction=move_direction,
            move_region_center_m=move_region_center,
            kick_this_tick=kick_this_tick,
            tackle_attempt=tackle_attempt,
            exec_move=exec_move_label,
            ai_type=ai_type,
            opponent_ai_type=opponent_ai_type,
            kick_direction=kick_direction,
            kick_power_fraction=kick_power_fraction,
            kick_spin=kick_spin,
            heading_sin=heading_sin,
            heading_cos=heading_cos,
        )
    elif isinstance(order, GetPossessionOrder):
        ball = match.ball
        move_region_center = np.array([ball.position.x, ball.position.y], dtype=np.float32)
        return BCLabel(
            get_possession_extra=1.0,
            sprint=sprint_label,
            move_direction=move_direction,
            move_region_center_m=move_region_center,
            kick_this_tick=kick_this_tick,
            tackle_attempt=tackle_attempt,
            exec_move=exec_move_label,
            ai_type=ai_type,
            opponent_ai_type=opponent_ai_type,
            kick_direction=kick_direction,
            kick_power_fraction=kick_power_fraction,
            kick_spin=kick_spin,
            heading_sin=heading_sin,
            heading_cos=heading_cos,
        )
    else:
        return BCLabel.invalid()


def phase1_labels_from_teacher(env, teacher_trainer, player_id: str = None) -> BCLabel:
    """Derive BC labels for Phase 1 from a neural teacher's own forward pass,
    instead of ``phase1_labels()``'s Phase1RulesAI order-simulation
    counterfactual.

    Every head — decision Bernoulli probabilities, move_direction/
    kick_direction unit vectors, sprint/exec_move/kick_this_tick/
    tackle_attempt probabilities, kick_power, kick_spin, move_region_center —
    comes directly from ONE forward call through
    ``teacher_trainer.decision_net``/``teacher_trainer.execution_net``, fully
    decoupled from whatever ``player.ai`` is physically doing to *player*
    this tick — the same "driver decides where to go, teacher decides what
    the label is" separation ``phase1_labels()`` uses (its own snapshot/
    reset/restore counterfactual around the decided order's ``execute()``,
    covering kick/tackle too as of 2026-09; see that function's docstring
    and ai/knowledge.md "Orders vs execution-network labels boundary"), just
    sourced from a neural forward pass instead of a rules-AI order
    simulation.

    Labels are SOFT (the teacher's own sigmoid probabilities / raw outputs,
    not hard 0/1) — ``bc_loss_from_tensor()``'s BCE/cosine/MSE terms accept
    continuous targets directly, no BCLabel schema change needed.

    This is the intended mechanism for neural-to-neural distillation /
    DAgger-style dataset generation: whoever/whatever physically drives
    *player* (rules AI, immobile, or another neural checkpoint via
    ``record_demonstrations.py --driver-checkpoint``) determines which states
    get visited; ``teacher_trainer`` supplies what to imitate at each visited
    state, independent of the driver's identity — so this works whether the
    driver and teacher are the same checkpoint, different checkpoints (e.g.
    across an architecture change), or the driver is rules-based/immobile.

    ``teacher_trainer`` must be a ``PPOTrainer`` with real ``decision_net``/
    ``execution_net`` weights loaded (e.g. via
    ``PPOTrainer.load_for_inference()``) — called directly, under
    ``torch.no_grad()``, regardless of its own ``.training``/``.eval()``
    mode.

    All quantities returned here are decanonicalized back to raw WORLD/
    ENGINE-FRAME coordinates before storage, matching ``phase1_labels()``'s
    own convention (the network's raw outputs are in CANONICAL frame per
    ``CanonicalNetworkWrapper`` — see ai/knowledge.md "Canonical AI frame") —
    the stored dataset stays plain world-frame; ``canonicalize_bc_labels()``
    re-canonicalizes at consumption time, same as every other label source.
    """
    from footballcoach.ai.obs.canonical import x_sign_of, mirror_x

    match = env.match
    if player_id is None:
        player_id = env.trainee_player_id
    if match is None:
        return BCLabel.invalid()
    player = match.player_by_id(player_id)

    ai_type = _ai_type_of(player.ai)
    opponent_ai_type = AI_TYPE_IMMOBILE
    for _p in match.players:
        if _p.player_id != player.player_id:
            opponent_ai_type = _ai_type_of(_p.ai)
            break

    obs = env._get_obs(player_id=player_id)
    device = next(teacher_trainer.decision_net.parameters()).device
    obs_dict = {k: v.unsqueeze(0).to(device) for k, v in obs.to_torch_dict().items()}
    x_sign = float(x_sign_of(obs.self_feat))

    with torch.no_grad():
        d_heads = teacher_trainer.decision_net(
            obs_dict["self_feat"], obs_dict["other_feat"], obs_dict["exists_mask"],
            obs_dict["ball_feat"], obs_dict["global_feat"],
            obs_dict["self_ai_type"], obs_dict["other_ai_type"],
        )
        e_heads = teacher_trainer.execution_net(
            obs_dict["self_feat"], obs_dict["other_feat"], obs_dict["exists_mask"],
            obs_dict["ball_feat"], obs_dict["global_feat"],
            d_heads, obs_dict["self_ai_type"], obs_dict["other_ai_type"],
        )

    move_direction = mirror_x(e_heads.move_direction.squeeze(0), x_sign).cpu().numpy().astype(np.float32)
    kick_direction = mirror_x(e_heads.kick_direction.squeeze(0), x_sign).cpu().numpy().astype(np.float32)
    mv_center_phys = torch.tanh(d_heads.move_region_center) * torch.tensor(
        [[_PITCH_HALF_LENGTH_M, _PITCH_HALF_WIDTH_M]], device=device
    )
    move_region_center = mirror_x(mv_center_phys.squeeze(0), x_sign).cpu().numpy().astype(np.float32)
    # kick_spin is left unmirrored, matching PPOTrainer._sample_action()'s own
    # direct-drive decanonicalize step (which mirrors move_direction/
    # kick_direction but not kick_spin) — kick_spin's PPO sampling is
    # currently frozen (see agent_plans/spin_implementation_plan.md section 0)
    # and no call site in the codebase mirrors it, so this stays consistent
    # rather than introducing a new, unvalidated transform.
    #
    # A LIVE spin head (2 coefficients) has no place in the 3-column world-
    # frame spin label and is excluded from BC anyway (see bc_loss_from_tensor):
    # its label is zero spin.
    from footballcoach.ai.action.schema import kick_spin_is_live
    kick_spin = (np.zeros(3, dtype=np.float32) if kick_spin_is_live(e_heads.kick_spin)
                 else e_heads.kick_spin.squeeze(0).cpu().numpy().astype(np.float32))

    return BCLabel(
        shoot=float(torch.sigmoid(d_heads.shoot_logit)),
        pass_=float(torch.sigmoid(d_heads.pass_logit)),
        move=float(torch.sigmoid(d_heads.move_logit)),
        tackle=float(torch.sigmoid(d_heads.tackle_logit)),
        get_possession_extra=float(torch.sigmoid(d_heads.get_possession_raw)),
        mark=float(torch.sigmoid(d_heads.mark_logit)),
        hold_position=float(torch.sigmoid(d_heads.hold_position_logit)),
        move_direction=move_direction,
        sprint=float(torch.sigmoid(e_heads.sprint_logit)),
        move_region_center_m=move_region_center,
        kick_this_tick=float(torch.sigmoid(e_heads.kick_logit)),
        tackle_attempt=float(torch.sigmoid(e_heads.tackle_attempt_logit)),
        exec_move=float(torch.sigmoid(e_heads.exec_move_logit)),
        valid=True,
        ai_type=ai_type,
        opponent_ai_type=opponent_ai_type,
        kick_direction=kick_direction,
        kick_power_fraction=float(_kick_power_physical(e_heads.kick_power)),
        kick_spin=kick_spin,
    )


# ---------------------------------------------------------------------------
# BC loss floor (analytic minimum achievable loss under label smoothing)
# ---------------------------------------------------------------------------

def compute_bc_loss_floor_components(
    labels: torch.Tensor,
    pos_weight_kick: float = 1.0,
    pos_weight_tackle_attempt: float = 1.0,
    dec_label_smoothing: float = 0.0,
    exec_label_smoothing: float = 0.0,
    has_exec: bool = True,
) -> dict:
    """Per-component analytic BC loss floors, unweighted — i.e. matching the
    scale of ``bc_loss_from_tensor(..., return_breakdown=True)``'s dict
    *before* ``dec_weight``/``exec_weight`` are applied (those breakdown
    entries are raw, unweighted per-group means — see that function).

    Label smoothing (and, for positive rows, ``pos_weight``) makes the
    BCE-optimal prediction ``p* = y'`` (the smoothed target) rather than the
    hard 0/1 label, so the achievable minimum loss per smoothed Bernoulli
    head is no longer 0 — it's the (weighted) binary entropy of the smoothed
    target: ``H(y') = -y'*ln(y') - (1-y')*ln(1-y')``, scaled by
    ``pos_weight`` on positive-labelled rows (matching
    ``F.binary_cross_entropy_with_logits``'s ``pos_weight`` semantics, which
    multiplies the WHOLE per-sample loss on positive rows, not just the
    ``-log(p)`` term). Note ``H(y')`` is symmetric in the hard label ``y``
    (``H(0.5*eps) == H(1-0.5*eps)``), so each head's floor depends only on
    its smoothing constant (and mildly on ``pos_weight``), not on how
    balanced its labels are — this is what makes per-component floors cheap
    to reason about without touching the underlying dataset.

    Only the smoothed Bernoulli BCE components (``decision``, ``exec_bce``,
    and its constituents ``sprint``/``move``/``tackle_attempt``/``kick``)
    have a nonzero floor — the cosine (``direction``/``kick_direction``) and
    MSE (``region``/``kick_power``/``kick_spin``) components have a true
    floor of 0 regardless of smoothing, since they aren't binary-target BCE.

    Subtracting these per-component floors from a logged breakdown (e.g.
    ppo_trainer.py's per-epoch "breakdown  decision=... exec_bce=..." line)
    keeps components directly comparable to each other and to zero-floor
    components like ``direction`` — without it, summed multi-head terms
    (``exec_bce`` sums 4 smoothed heads) look disproportionately large next
    to unfloored ones purely from the smoothing offset, not real residual
    error. See ai_trainer_knowledge.md's BC loss / label smoothing
    discussion, and ``compute_bc_loss_floor`` below (the pre-existing
    single-scalar total, now a thin wrapper over this function).

    Args:
        labels: (N, BC_LABEL_DIM) float32 tensor, same batch passed to
            ``bc_loss_from_tensor``.
        has_exec: whether the caller passed a real ``exec_heads`` (i.e.
            Phase 1/2/3, not Phase 0's decision-only path) — mirrors
            ``bc_loss_from_tensor``'s ``exec_heads is None`` branch.

    Returns:
        Dict with keys {decision, exec_bce, sprint, move, tackle_attempt,
        kick, direction, region, kick_direction, kick_power, kick_spin} —
        the last five always 0.0 (true zero floor). All-zero dict if no
        valid rows.
    """
    zero = {
        "decision": 0.0, "exec_bce": 0.0, "sprint": 0.0, "move": 0.0,
        "tackle_attempt": 0.0, "direction": 0.0, "region": 0.0,
        "kick": 0.0, "kick_direction": 0.0, "kick_power": 0.0, "kick_spin": 0.0,
    }
    valid = labels[:, _I_VALID] > 0.5
    if not valid.any():
        return zero

    def _floor_bce(col: int, pos_weight: float = 1.0, smoothing: float = 0.0) -> torch.Tensor:
        y = labels[:, col]
        if smoothing <= 0.0:
            return torch.zeros_like(y)
        y_prime = _smooth_target(y, smoothing)
        eps = 1e-12
        h = -(
            y_prime * torch.log(y_prime.clamp_min(eps))
            + (1.0 - y_prime) * torch.log((1.0 - y_prime).clamp_min(eps))
        )
        if pos_weight != 1.0:
            w = torch.where(y > 0.5, torch.full_like(y, pos_weight), torch.ones_like(y))
            h = h * w
        return h

    dec_floor = (
        _floor_bce(_I_SHOOT,    smoothing=dec_label_smoothing)
        + _floor_bce(_I_PASS,    smoothing=dec_label_smoothing)
        + _floor_bce(_I_MOVE,    smoothing=dec_label_smoothing)
        + _floor_bce(_I_TACKLE,  smoothing=dec_label_smoothing)
        + _floor_bce(_I_GP_EXTRA, smoothing=dec_label_smoothing)
        + _floor_bce(_I_MARK,    smoothing=dec_label_smoothing)
        + _floor_bce(_I_HOLD,    smoothing=dec_label_smoothing)
    )
    result = dict(zero)
    result["decision"] = float(dec_floor[valid].mean())

    if has_exec:
        move_floor = _floor_bce(_I_EXEC_MOVE, smoothing=exec_label_smoothing)
        sprint_floor = _floor_bce(_I_SPRINT, smoothing=exec_label_smoothing)
        kick_floor = _floor_bce(_I_KICK_THIS_TICK, pos_weight_kick, smoothing=exec_label_smoothing)
        tackle_attempt_floor = _floor_bce(
            _I_TACKLE_ATTEMPT, pos_weight_tackle_attempt, smoothing=exec_label_smoothing
        )
        result["move"] = float(move_floor[valid].mean())
        result["sprint"] = float(sprint_floor[valid].mean())
        result["kick"] = float(kick_floor[valid].mean())
        result["tackle_attempt"] = float(tackle_attempt_floor[valid].mean())
        result["exec_bce"] = float(
            (move_floor + sprint_floor + kick_floor + tackle_attempt_floor)[valid].mean()
        )

    return result


def compute_bc_loss_floor(
    labels: torch.Tensor,
    pos_weight_kick: float = 1.0,
    pos_weight_tackle_attempt: float = 1.0,
    dec_weight: float = 1.0,
    exec_weight: float = 1.0,
    dec_label_smoothing: float = 0.0,
    exec_label_smoothing: float = 0.0,
    has_exec: bool = True,
) -> float:
    """Analytic minimum achievable ``bc_loss_from_tensor`` value for this batch.

    Thin wrapper over ``compute_bc_loss_floor_components`` (see its
    docstring for the ``H(y')`` derivation) that applies ``dec_weight``/
    ``exec_weight`` and sums to the single scalar comparable against
    ``bc_loss_from_tensor``'s (weighted) total, useful as
    ``bc_adj = bc_loss - floor`` so epoch-to-epoch / config-to-config loss
    comparisons aren't confounded by a smoothing-only additive offset (see
    ai_trainer_knowledge.md discussion on BC loss and label smoothing).

    Args:
        labels: (N, BC_LABEL_DIM) float32 tensor, same batch passed to
            ``bc_loss_from_tensor``.
        has_exec: whether the caller passed a real ``exec_heads`` (i.e.
            Phase 1/2/3, not Phase 0's decision-only path) — mirrors
            ``bc_loss_from_tensor``'s ``exec_heads is None`` branch.

    Returns:
        Scalar float floor value, or 0.0 if no valid rows.
    """
    components = compute_bc_loss_floor_components(
        labels,
        pos_weight_kick=pos_weight_kick,
        pos_weight_tackle_attempt=pos_weight_tackle_attempt,
        dec_label_smoothing=dec_label_smoothing,
        exec_label_smoothing=exec_label_smoothing,
        has_exec=has_exec,
    )
    total_floor = dec_weight * components["decision"]
    if has_exec:
        total_floor += exec_weight * components["exec_bce"]
    return total_floor


# ---------------------------------------------------------------------------
# BC loss computation
# ---------------------------------------------------------------------------

def direction_magnitude_reg(exec_heads, coef: float) -> torch.Tensor:
    """``coef * (||raw|| - 1)^2`` on the PRE-normalize output of both
    move_direction and kick_direction, meaned over the batch and unweighted
    by any BC label mask.

    ``move_direction``/``kick_direction`` each work by outputting a raw
    vector from a plain Linear layer, then L2-normalizing it to get the
    Gaussian mean used for PPO sampling/log_prob. That normalize op's
    Jacobian scales as ``~1/||raw||`` -- whenever the raw vector's own
    magnitude collapses toward 0 (nothing in the ordinary training losses
    constrains it to stay near 1: the cosine BC loss is scale-invariant in
    ||raw||, and PPO's own log_prob is computed on the already-normalized
    mean), that division amplifies whatever gradient is already flowing
    through the mean by the same factor. Confirmed directly (2026-09-02
    grad-norm investigation, see debug_grad_norms.py): across several real
    spiky PPO minibatch steps, the gap between a hand-derived "expected"
    weight-gradient norm and the actually-observed one tracked
    ``1/||raw pre-normalize output||`` almost exactly (e.g. ||raw||=0.064
    -> ~15x underestimate without this factor).

    Deliberately a STANDALONE, unconditional function (previously this
    lived inside ``bc_loss_from_tensor`` as an optional
    ``direction_mag_reg_coef`` parameter, gated by each row's own BC label
    mask AND scaled by whatever coefficient/schedule was weighting the BC
    loss itself) -- the failure mode this guards against is a property of
    the network's OWN output, not of any particular loss or label, so it
    needs to apply in every training context that runs a real backward
    pass through move_direction/kick_direction: PPO's own policy-gradient
    update, Phase 1 BC pretrain, BC-repair, and the bc-only continuation
    (see call sites in ppo_trainer.py -- search "direction_magnitude_reg").
    Coupling it to the BC-aux-loss anneal meant it silently went to zero
    exactly when PPO's own policy gradient (the thing actually driving
    training once BC anneals off) most needed it.

    ``coef <= 0.0`` (e.g. the default ``bc.direction_mag_reg_coef`` config
    value) returns an inert zero tensor -- callers can always add this
    unconditionally to their loss without an ``if coef > 0`` guard of their
    own.
    """
    device = exec_heads.move_direction.device
    if coef <= 0.0:
        return torch.zeros((), device=device)
    move_mag_sq = (exec_heads.move_direction_unnormalized.norm(dim=-1) - 1.0) ** 2
    kick_mag_sq = (exec_heads.kick_direction_unnormalized.norm(dim=-1) - 1.0) ** 2
    return coef * (move_mag_sq.mean() + kick_mag_sq.mean())


def bounded_head_edge_penalty(
    exec_heads,
    coef: float,
    low: float = 0.01,
    high: float = 0.99,
    row_weights: Optional[torch.Tensor] = None,
    return_stats: bool = False,
):
    """One-sided edge penalty on the bounded scalar heads' raw MEANS
    (agent_plans/bounded_action_heads_plan.md section 3): kick_power and, when
    the spin head is live, both spin coefficients. Each is a squashed Gaussian
    whose squashed value is sigmoid(raw) (power: floor + (1 - floor) *
    sigmoid; spin: 2 * sigmoid - 1), so the band [low, high] of that sigmoid is
    raw in [logit(low), logit(high)] (+-4.6 at 0.01 / 0.99), and

        penalty = coef * weighted-mean over rows of
                  sum over components (relu(raw - logit(high))^2 + relu(logit(low) - raw)^2)

    Exactly zero (value and gradient) inside the band, so behaviour there is
    untouched; outside it a gentle pull back that grows with the distance. It
    stops the raw mean running off towards +-infinity when the best action
    sits at the edge (full power), where the gradient otherwise never stops
    pushing. No pull towards the middle (user, 2026-11-26).

    ``row_weights`` (N,): the rows where the heads are live -- kick rows / the
    teacher's kick probability (callers pass them); None = every row. Like
    ``direction_magnitude_reg`` this is about the network's own output, so it
    is added in every training path (PPO, the distill refit, BC), but only on
    live rows, so non-kick rows (whose means nothing else constrains) do not
    drag the trunk. ``coef <= 0`` returns an inert zero (no stats needed then
    unless ``return_stats``).

    ``return_stats``: also return ``{"power_out", "spin_out"}``, the (no-grad,
    0-dim tensor -- no device sync here) weighted fraction of live rows with
    a component outside the band (spin_out NaN while the spin head is
    frozen), for the training log.
    """
    from footballcoach.ai.action.schema import kick_spin_is_live
    device = exec_heads.kick_power.device
    zero = torch.zeros((), device=device)
    if coef <= 0.0 and not return_stats:
        return zero
    lo = math.log(low / (1.0 - low))
    hi = math.log(high / (1.0 - high))
    comps = [exec_heads.kick_power.reshape(exec_heads.kick_power.shape[0], -1)]
    spin_live = kick_spin_is_live(exec_heads.kick_spin)
    if spin_live:
        comps.append(exec_heads.kick_spin)
    raw = torch.cat(comps, dim=-1)                                     # (N, 1 or 3)
    per_comp = torch.relu(raw - hi) ** 2 + torch.relu(lo - raw) ** 2
    per_row = per_comp.sum(dim=-1)
    if row_weights is None:
        w = torch.ones_like(per_row)
    else:
        w = row_weights.reshape(-1).to(per_row.dtype)
    den = w.sum().clamp(min=1e-12)
    pen = coef * (per_row * w).sum() / den if coef > 0.0 else zero
    if not return_stats:
        return pen
    with torch.no_grad():
        out = (raw < lo) | (raw > hi)
        power_out = (out[:, 0].to(w.dtype) * w).sum() / den
        spin_out = ((out[:, 1:].any(dim=-1).to(w.dtype) * w).sum() / den if spin_live
                    else torch.full((), float("nan"), device=device))
    return pen, {"power_out": power_out, "spin_out": spin_out}


GATE_LOGIT_KEYS = ("exec_move_logit", "sprint_logit", "kick_logit", "tackle_attempt_logit")


def gate_logit_bound(p_min: float) -> float:
    """The logit bound for gate probabilities in [p_min, 1 - p_min]."""
    return math.log((1.0 - p_min) / p_min)


def gate_logit_edge_penalty(exec_heads, coef: float, p_min: float, return_stats: bool = False):
    """Soft edge penalty on the four execution GATES (move, sprint, kick,
    tackle_attempt; agent_plans/phase3_3v3_plan.md, gate saturation, user
    2026-12-17): with B = logit(1 - p_min),

        penalty = coef * sum over gates of mean over rows of relu(|logit| - B)^2

    Exactly zero (value and gradient) inside [-B, B], so play inside the band
    is untouched; outside, a pull back that grows with the distance. Soft, not
    a clamp in the network: a hard clamp has no gradient past the bound, so the
    raw logit could keep running off underneath it. Why: a gate at logit -20
    is never sampled the other way (P ~ 2e-9), so PPO can never find out the
    other action pays, and the entropy bonus cannot help (its gradient ~
    p(1 - p)); at p_min = 1e-4 a common situation still gets its rare action
    tried dozens of times per rollout. Every row (a gate's logit is one
    function of the state; bounding it everywhere also bounds it where it
    becomes live). ``coef <= 0`` = an inert zero.

    ``return_stats``: also {gate: fraction of rows outside the band} (no-grad
    0-dim tensors) for the training log."""
    device = exec_heads.kick_logit.device
    zero = torch.zeros((), device=device)
    if coef <= 0.0 and not return_stats:
        return zero
    bound = gate_logit_bound(p_min)
    pen = zero
    stats = {}
    for k in GATE_LOGIT_KEYS:
        lg = getattr(exec_heads, k).reshape(-1)
        if coef > 0.0:
            pen = pen + (torch.relu(lg.abs() - bound) ** 2).mean()
        if return_stats:
            with torch.no_grad():
                stats[k] = (lg.abs() > bound).float().mean()
    pen = coef * pen if coef > 0.0 else zero
    return (pen, stats) if return_stats else pen


def bc_edge_penalty(trainer, exec_heads, labels: torch.Tensor) -> torch.Tensor:
    """``bounded_head_edge_penalty`` for a BC training path: the trainer's
    configured coef / band (ppo.bounded_head_edge_penalty_*, read in
    PPOTrainer.__init__; absent = off), on the rows whose label kicks
    (kick_this_tick > 0.5 -- where the kick heads are trained)."""
    return bounded_head_edge_penalty(
        exec_heads,
        float(getattr(trainer, "bounded_head_edge_penalty_coef", 0.0)),
        float(getattr(trainer, "bounded_head_edge_low", 0.01)),
        float(getattr(trainer, "bounded_head_edge_high", 0.99)),
        row_weights=(labels[:, _I_KICK_THIS_TICK] > 0.5).float(),
    )


def bc_loss_from_tensor(
    labels: torch.Tensor,
    decision_heads,
    exec_heads=None,
    direction_loss_weight: float = 3.0,
    direction_loss_mode: str = "cosine",
    region_loss_weight: float = 1.0,
    pos_weight_kick: float = 1.0,
    pos_weight_tackle_attempt: float = 1.0,
    return_breakdown: bool = False,
    dec_weight: float = 1.0,
    exec_weight: float = 1.0,
    dec_label_smoothing: float = 0.0,
    exec_label_smoothing: float = 0.0,
    split_kick: bool = False,
    split_tackle: bool = False,
    return_group_rows: bool = False,
    kick_power_loss: str = "mse",
    log_exclude_decision_heads: tuple = (),
    direction_moving_only: bool = False,
):
    """Compute BC loss for a minibatch, given packed label tensors.

    ``direction_moving_only`` (distill_pretrain.role_bc_direction_moving_only,
    off by default): fit the move_direction only on rows whose label MOVES
    (exec_move = 1). A standing player's direction is a real command too --
    step_player_towards() turns a STANDSTILL player to face it -- so this
    drops genuine facing signal; kept as an opt-in switch only.

    ``log_exclude_decision_heads`` (logging only, never changes the loss): with
    ``return_group_rows``, ``split["rows_logged"]`` is ``split["rows"]`` with
    these decision heads' terms (e.g. the phase's frozen heads, which train
    the shared trunk but cannot act) taken out of the "other" column.

    ``kick_power_loss`` (ai_config bc.kick_power_loss): "mse" = squared error
    on the power fraction (the gradient on the head's raw output carries the
    sigmoid's slope, ~0.05 at a power near the floor, so power learns ~10x
    slower than the kick gate); "bce" = soft-target binary cross-entropy
    between sigmoid(raw) and the target power mapped to [0, 1] past the floor
    (``kick_power_bce``): gradient on raw = (s - y), the power error itself.

    Args:
        labels: (N, BC_LABEL_DIM) float32 tensor from the rollout buffer.
        decision_heads: DecisionHeadsRaw from decision_net forward pass.
        exec_heads: ExecutionHeadsRaw from execution_net forward pass, or
            ``None`` to compute a decision-heads-only loss (skips all
            exec-dependent terms: exec_move/sprint/kick/tackle_attempt BCE
            and the move_direction cosine loss). Used by Phase 0 of
            ``PPOTrainer.pretrain_combined()``, which only trains
            ``decision_net`` — see ai/knowledge.md "Phase 0" note.
        direction_loss_weight: Multiplier on the move_direction loss (cosine
            or mse, see direction_loss_mode). From ai_config.json['bc']
            ['direction_loss_weight'] (default 3.0). Upweights direction
            relative to ~11 Bernoulli BCE heads so it gets proportional
            gradient pressure. Ignored when exec_heads is None.
        direction_loss_mode: "cosine" (default) = current behaviour: fit
            exec_heads.move_direction (already L2-normalized in
            ExecutionNetwork.forward()) via 1 - cosine_similarity. This loss
            is scale-invariant in the raw pre-normalize vector's magnitude,
            so nothing constrains that magnitude to stay well-conditioned,
            and the loss's own gradient w.r.t. the raw vector scales as
            1/||raw|| -- confirmed live (debug_policy_net.py) to let ||raw||
            drift unbounded over training while gradient norm shrinks in
            lockstep. "mse" = fit exec_heads.move_direction_unnormalized
            (the pre-normalize raw vector) directly via plain MSE against
            the (genuinely unit-length) target -- no division-by-norm
            anywhere in this loss's backward pass, so gradient magnitude is
            just linear in the residual, same well-conditioned shape as any
            ordinary regression. For two vectors that are both unit length,
            ||a-b||^2 == 2(1-cos(a,b)) -- same fixed point as "cosine", just
            better-conditioned gradients getting there. From
            ai_config.json['bc']['direction_loss_mode']. See
            direction_magnitude_reg() (below) for the raw-vector-magnitude
            regularizer that used to live here as an optional param --
            pulled out to a standalone, unconditionally-applied function so
            it isn't coupled to whatever coefficient/schedule is scaling
            THIS loss (e.g. PPO's BC-aux-loss anneal), since the failure
            mode it guards against (||raw|| collapsing toward 0, amplifying
            gradients through the L2-normalize op by ~1/||raw||) applies
            regardless of which loss is currently training the network.
        region_loss_weight: Multiplier on the move_region_center MSE loss.
            From ai_config.json['bc']['region_loss_weight'] (default 1.0).
            Separate from direction_loss_weight: in Phase 1 the region target
            (ball position proxy) is noisy and less critical.
        pos_weight_kick: Positive-class weight (``F.binary_cross_entropy_with_logits``
            ``pos_weight`` semantics) applied to the ``kick_this_tick`` BCE
            term only, to counter class imbalance (rare positives). Default
            1.0 = no reweighting. See ``DemonstrationDataset.compute_pos_weights()``.
            Ignored when exec_heads is None.
        pos_weight_tackle_attempt: Same as ``pos_weight_kick`` but for the
            ``tackle_attempt`` BCE term. Ignored when exec_heads is None.
        dec_label_smoothing: Label smoothing applied to the 7 decision Bernoulli
            targets (shoot/pass/move/tackle/gp_extra/mark/hold) before BCE:
            target = target*(1-eps) + 0.5*eps. 0.0 (default) = no smoothing.
            From ai_config.json['bc']['dec_label_smoothing']. Softens
            overconfident BC-primed decision probabilities.
        exec_label_smoothing: Same, applied to the 4 execution Bernoulli
            targets (exec_move, sprint, kick_this_tick, tackle_attempt).
            Ignored when exec_heads is None. From
            ai_config.json['bc']['exec_label_smoothing']. Motivated by PPO's
            per-minibatch KL early-stop firing on minibatch 0 of the very
            first rollout — exec_move/sprint sit at confident (~0.68-0.79)
            post-BC probabilities where Bernoulli KL is highly nonlinear, so
            even a small logit shift from the first gradient step overshoots
            target_kl. Smoothing these targets toward 0.5 pre-PPO reduces
            that initial overconfidence.
        return_breakdown: If True, also return a dict of per-group mean losses
            {decision, exec_bce, sprint, move, direction, region} for diagnostics.
            When exec_heads is None, the exec-dependent entries are all 0.0.
        split_kick: If True, also return a dict of two *differentiable*
            (non-detached) group-loss tensors: {"kick_group_loss",
            "other_group_loss"}. "kick_group_loss" is the mean (over valid
            rows) of kick_this_tick BCE + kick_direction cosine + kick_power
            MSE + kick_spin MSE, each already scaled by exec_weight;
            "other_group_loss" is everything else in `total` (decision BCEs,
            move_region_center MSE, exec_move/sprint/tackle_attempt BCE,
            move_direction cosine). Unlike return_breakdown's dict (whose
            values are `float(...)`-cast and carry no gradient — diagnostic
            only), these are plain tensors still attached to the autograd
            graph, so a caller can do
            ``coeff_kick * split["kick_group_loss"] + coeff_other *
            split["other_group_loss"]`` and backprop through it. Combine
            freely with return_breakdown and/or split_tackle (independent
            flags) — when either split flag is set, one extra dict is
            appended to the return tuple (see Returns below); "other_group_loss"
            always excludes whichever of the kick/tackle groups are split out.
        split_tackle: If True, also return "tackle_group_loss" in the same
            split dict as split_kick (created even if split_kick is False):
            the mean (over valid rows) of the tackle_attempt BCE term alone,
            scaled by exec_weight — tackle has no direction/power/spin
            sub-heads the way kicking does, so this is a single-term group.
            Same differentiable-tensor rationale as split_kick.

    Returns:
        Scalar BC loss (mean over valid steps). If return_breakdown and/or
        (split_kick or split_tackle) are True, additionally returns their
        dict(s) in that order: (loss[, breakdown_dict][, split_dict]).
        split_dict always has "other_group_loss"; "kick_group_loss" is
        present iff split_kick, "tackle_group_loss" iff split_tackle.
        Returns zero tensor(s) if no valid steps.
    """
    valid = labels[:, _I_VALID] > 0.5  # (N,) bool
    _zero = torch.zeros(1, device=labels.device)
    if not valid.any():
        result = (_zero,)
        if return_breakdown:
            result += ({
                "decision": 0.0, "exec_bce": 0.0, "sprint": 0.0, "move": 0.0,
                "tackle_attempt": 0.0, "direction": 0.0, "region": 0.0,
                "kick": 0.0, "kick_direction": 0.0, "kick_power": 0.0, "kick_spin": 0.0,
            },)
        if split_kick or split_tackle:
            _zero_split = {"other_group_loss": _zero}
            if split_kick:
                _zero_split["kick_group_loss"] = _zero
            if split_tackle:
                _zero_split["tackle_group_loss"] = _zero
            if return_group_rows:
                _zero_split["rows"] = torch.zeros(labels.shape[0], len(GROUP_ROW_COLUMNS), device=labels.device)
                _zero_split["valid"] = valid
            result += (_zero_split,)
        return result if len(result) > 1 else result[0]

    loss = torch.zeros(labels.shape[0], device=labels.device)

    # --- Bernoulli decision heads (BCE from logits) ---
    def _bce(logit: torch.Tensor, col: int, pos_weight: float = 1.0, smoothing: float = 0.0) -> torch.Tensor:
        target = labels[:, col]
        smoothed_target = _smooth_target(target, smoothing) if smoothing > 0.0 else target
        loss = F.binary_cross_entropy_with_logits(
            logit.squeeze(-1), smoothed_target, reduction="none"
        )
        # pos_weight scales loss on HARD-positive rows only (target > 0.5, pre-smoothing) —
        # torch's built-in pos_weight= multiplies the (possibly smoothed) target itself,
        # so raising pos_weight also inflates the optimal sigmoid for true negatives
        # (their smoothed target has a nonzero residual y=0.5*smoothing) and destroys
        # precision. Weighting by the hard label avoids that leak.
        if pos_weight != 1.0:
            w = torch.where(target > 0.5, torch.full_like(target, pos_weight), torch.ones_like(target))
            loss = loss * w
        return loss

    dec_terms = {
        "shoot_logit": _bce(decision_heads.shoot_logit, _I_SHOOT, smoothing=dec_label_smoothing),
        "pass_logit": _bce(decision_heads.pass_logit, _I_PASS, smoothing=dec_label_smoothing),
        "move_logit": _bce(decision_heads.move_logit, _I_MOVE, smoothing=dec_label_smoothing),
        "tackle_logit": _bce(decision_heads.tackle_logit, _I_TACKLE, smoothing=dec_label_smoothing),
        "get_possession_raw": _bce(decision_heads.get_possession_raw, _I_GP_EXTRA, smoothing=dec_label_smoothing),
        "mark_logit": _bce(decision_heads.mark_logit, _I_MARK, smoothing=dec_label_smoothing),
        "hold_position_logit": _bce(decision_heads.hold_position_logit, _I_HOLD, smoothing=dec_label_smoothing),
    }
    dec_loss = sum(dec_terms.values())
    loss += dec_weight * dec_loss

    exec_bce_loss = torch.zeros(labels.shape[0], device=labels.device)
    sprint_loss = torch.zeros(labels.shape[0], device=labels.device)
    move_loss = torch.zeros(labels.shape[0], device=labels.device)
    tackle_attempt_loss = torch.zeros(labels.shape[0], device=labels.device)
    kick_loss = torch.zeros(labels.shape[0], device=labels.device)
    dir_loss_per = torch.zeros(labels.shape[0], device=labels.device)
    kick_dir_loss_per = torch.zeros(labels.shape[0], device=labels.device)
    kick_power_loss_per = torch.zeros(labels.shape[0], device=labels.device)
    kick_spin_loss_per = torch.zeros(labels.shape[0], device=labels.device)

    if exec_heads is not None:
        # --- Execution BCE heads: exec_move, sprint, kick, tackle_attempt ---
        sprint_loss        = _bce(exec_heads.sprint_logit,          _I_SPRINT,          smoothing=exec_label_smoothing)
        move_loss          = _bce(exec_heads.exec_move_logit,       _I_EXEC_MOVE,       smoothing=exec_label_smoothing)
        tackle_attempt_loss = _bce(exec_heads.tackle_attempt_logit, _I_TACKLE_ATTEMPT, pos_weight_tackle_attempt, smoothing=exec_label_smoothing)
        kick_loss           = _bce(exec_heads.kick_logit,           _I_KICK_THIS_TICK, pos_weight_kick, smoothing=exec_label_smoothing)
        exec_bce_loss = (
            move_loss
            + sprint_loss
            + kick_loss
            + tackle_attempt_loss
        )
        loss += exec_weight * exec_bce_loss

        # --- Execution: move_direction loss (cosine or mse, see
        # direction_loss_mode's docstring above for the full rationale) ---
        # Upweighted by direction_loss_weight so the single continuous head gets
        # proportional gradient against ~11 Bernoulli heads.
        has_dir = (labels[:, _I_DIR_X].abs() + labels[:, _I_DIR_Y].abs()) > 1e-6
        if direction_moving_only:
            has_dir = has_dir & (labels[:, _I_EXEC_MOVE] > 0.5)
        if has_dir.any():
            target_dir = labels[:, _I_DIR_X:_I_DIR_Y + 1]  # (N, 2), genuinely unit-length
            eps = 1e-6
            if direction_loss_mode == "mse":
                pred_dir_raw = exec_heads.move_direction_unnormalized  # (N, 2) true raw, pre-normalize
                mse = ((pred_dir_raw - target_dir) ** 2).sum(dim=-1)
                dir_loss_per = direction_loss_weight * torch.where(has_dir, mse, torch.zeros_like(mse))
            else:
                # "cosine" (default). 1 - cosine_similarity -> 0 when aligned, 2 when opposite.
                pred_dir = exec_heads.move_direction  # (N, 2) already L2-normalized in forward()
                pred_norm = pred_dir / (pred_dir.norm(dim=-1, keepdim=True) + eps)
                cos_loss = 1.0 - (pred_norm * target_dir).sum(dim=-1)
                dir_loss_per = direction_loss_weight * torch.where(has_dir, cos_loss, torch.zeros_like(cos_loss))
            loss += exec_weight * dir_loss_per

        # --- Execution: kick_direction cosine loss (3D, only on kick ticks) ---
        has_kick_dir = (
            (labels[:, _I_KICK_DIR_X].abs() + labels[:, _I_KICK_DIR_Y].abs() + labels[:, _I_KICK_DIR_Z].abs()) > 1e-6
        ) & (labels[:, _I_KICK_THIS_TICK] > 0.5)
        if has_kick_dir.any():
            eps = 1e-6
            target_kdir = torch.stack(
                [labels[:, _I_KICK_DIR_X], labels[:, _I_KICK_DIR_Y], labels[:, _I_KICK_DIR_Z]], dim=-1
            )  # (N, 3)
            pred_kdir = exec_heads.kick_direction  # (N, 3) already L2-normalized in forward()
            pred_kdir_norm = pred_kdir / (pred_kdir.norm(dim=-1, keepdim=True) + eps)
            kdir_cos_loss = 1.0 - (pred_kdir_norm * target_kdir).sum(dim=-1)
            kick_dir_loss_per = direction_loss_weight * torch.where(
                has_kick_dir, kdir_cos_loss, torch.zeros_like(kdir_cos_loss)
            )
            loss += exec_weight * kick_dir_loss_per

        # --- Execution: kick_power (MSE) and kick_spin (MSE, normalized) ---
        kicked_mask = labels[:, _I_KICK_THIS_TICK] > 0.5
        if kicked_mask.any():
            target_power = labels[:, _I_KICK_POWER]
            if kick_power_loss == "bce":
                power_err = kick_power_bce(exec_heads.kick_power.squeeze(-1), target_power)
            elif kick_power_loss == "mse":
                power_err = (_kick_power_physical(exec_heads.kick_power.squeeze(-1)) - target_power) ** 2
            else:
                raise ValueError(f"unknown kick_power_loss {kick_power_loss!r} (expected 'mse' or 'bce')")
            kick_power_loss_per = torch.where(kicked_mask, power_err, torch.zeros_like(power_err))
            loss += exec_weight * kick_power_loss_per

            # The LIVE spin head (2 coefficients, ppo.kick_spin_live) is left out
            # of BC entirely: every label has zero spin (the rules AI never
            # spins), so a spin BC term would only teach "never spin"
            # (agent_plans/pre_2v2_plan.md section 3.2). kick_spin_loss_per stays
            # zero. The frozen legacy 3-vector keeps its old MSE (its head is
            # frozen, so this only ever reached the trunk -- unchanged).
            from footballcoach.ai.action.schema import kick_spin_is_live
            if not kick_spin_is_live(exec_heads.kick_spin):
                target_spin = labels[:, _I_KICK_SPIN_X:_I_KICK_SPIN_Z + 1] / _SPIN_NN_NORM_RAD_S
                pred_spin = exec_heads.kick_spin / _SPIN_NN_NORM_RAD_S
                spin_mse = ((pred_spin - target_spin) ** 2).sum(dim=-1)
                kick_spin_loss_per = torch.where(kicked_mask, spin_mse, torch.zeros_like(spin_mse))
                loss += exec_weight * kick_spin_loss_per

    # --- Decision: move_region_center MSE (normalised to [-1, 1]) ---
    # Weighted by region_loss_weight (default 1.0, separate from direction).
    # In Phase 1 the region target is a noisy proxy for ball position; keep
    # weight low so it does not inflate the BC loss floor unnecessarily.
    region_loss_per = torch.zeros(labels.shape[0], device=labels.device)
    has_region = (labels[:, _I_REGION_X].abs() + labels[:, _I_REGION_Y].abs()) > 1e-6
    if has_region.any():
        pitch_scale = torch.tensor(
            [[_PITCH_HALF_LENGTH_M, _PITCH_HALF_WIDTH_M]], device=labels.device
        )
        target_region = labels[:, _I_REGION_X:_I_REGION_Y + 1]  # (N, 2) physical m
        target_norm = (target_region / pitch_scale).clamp(-1.0, 1.0)
        pred_norm_region = torch.tanh(decision_heads.move_region_center)  # (N, 2) in [-1,1]
        region_mse = ((pred_norm_region - target_norm) ** 2).sum(dim=-1)
        region_loss_per = region_loss_weight * torch.where(has_region, region_mse, torch.zeros_like(region_mse))
        loss += region_loss_per

    # Mask to valid steps only and mean
    valid_loss = loss[valid]
    total = valid_loss.mean() if len(valid_loss) > 0 else _zero

    split = None
    if split_kick or split_tackle:
        # The per-row component tensors below (kick_loss, kick_dir_loss_per,
        # kick_power_loss_per, kick_spin_loss_per, tackle_attempt_loss) are
        # already zeroed on non-applicable rows by the torch.where(...) gates
        # above -- exactly the row-level structure that return_breakdown's
        # detached scalar means throw away. Scale each by exec_weight
        # (matching how they were folded into `loss` above) and sum per-row
        # *before* reducing to a mean, so the resulting scalars stay attached
        # to the autograd graph.
        kick_group_per_row = torch.zeros(labels.shape[0], device=labels.device)
        tackle_group_per_row = torch.zeros(labels.shape[0], device=labels.device)
        if split_kick:
            kick_group_per_row = exec_weight * (
                kick_loss + kick_dir_loss_per + kick_power_loss_per + kick_spin_loss_per
            )
        if split_tackle:
            tackle_group_per_row = exec_weight * tackle_attempt_loss
        other_group_per_row = loss - kick_group_per_row - tackle_group_per_row

        def _group_mean(per_row: torch.Tensor) -> torch.Tensor:
            v = per_row[valid]
            return v.mean() if len(v) > 0 else _zero

        split = {"other_group_loss": _group_mean(other_group_per_row)}
        if split_kick:
            split["kick_group_loss"] = _group_mean(kick_group_per_row)
        if split_tackle:
            split["tackle_group_loss"] = _group_mean(tackle_group_per_row)
        if return_group_rows:
            # Per-row losses by GROUP_ROW_COLUMNS (differentiable; the kick
            # group split into its gate, power and aim parts) and the valid
            # mask, for per-row coefficients (ai/ppo/bc_sources.py).
            _zr = torch.zeros(labels.shape[0], device=labels.device)
            split["rows"] = torch.stack([
                other_group_per_row,
                exec_weight * kick_loss if split_kick else _zr,
                exec_weight * kick_power_loss_per if split_kick else _zr,
                exec_weight * (kick_dir_loss_per + kick_spin_loss_per) if split_kick else _zr,
                tackle_group_per_row,
            ], dim=1)
            split["valid"] = valid
            excl = [dec_terms[h] for h in log_exclude_decision_heads if h in dec_terms]
            if excl:
                logged = split["rows"].detach().clone()
                logged[:, 0] = logged[:, 0] - dec_weight * sum(excl).detach()
                split["rows_logged"] = logged
                # The same with gradients: for a caller that must NOT train the
                # shared trunk on heads that cannot act (distill role_bc,
                # role_bc_train_frozen_heads false).
                no_frozen = split["rows"].clone()
                no_frozen[:, 0] = no_frozen[:, 0] - dec_weight * sum(excl)
                split["rows_without_excluded"] = no_frozen
            else:
                split["rows_logged"] = split["rows"].detach()
                split["rows_without_excluded"] = split["rows"]

    if return_breakdown:
        # kick_direction/kick_power/kick_spin are gated to zero on non-kick
        # rows (see kicked_mask above) — averaging over ALL valid rows
        # dilutes them ~pos_weight_kick:1 by hard zeros, making genuine loss
        # changes invisible in logs. Report their mean over KICKED rows only
        # (within the valid set) instead, falling back to 0.0 (not NaN) when
        # no kicks occurred in this batch. NOTE: "kick" (the BCE for
        # did/should-kick) has a well-defined target on EVERY row, so it
        # keeps all-valid-rows averaging — do not change that one.
        kicked_valid_mask = valid & (labels[:, _I_KICK_THIS_TICK] > 0.5)
        _n_kicked_valid = int(kicked_valid_mask.sum().item())

        def _kicked_mean(per_row_loss: torch.Tensor) -> float:
            if _n_kicked_valid == 0:
                return 0.0
            return float(per_row_loss[kicked_valid_mask].mean())

        breakdown = {
            "decision":       float(dec_loss[valid].mean()),
            "exec_bce":       float(exec_bce_loss[valid].mean()),
            "sprint":         float(sprint_loss[valid].mean()),
            "move":           float(move_loss[valid].mean()),
            "tackle_attempt": float(tackle_attempt_loss[valid].mean()),
            "direction":      float(dir_loss_per[valid].mean()),
            "region":         float(region_loss_per[valid].mean()),
            "kick":           float(kick_loss[valid].mean()),
            "kick_direction": _kicked_mean(kick_dir_loss_per),
            "kick_power":     _kicked_mean(kick_power_loss_per),
            "kick_spin":      _kicked_mean(kick_spin_loss_per),
        }
        if split_kick or split_tackle:
            return total, breakdown, split
        return total, breakdown
    if split_kick or split_tackle:
        return total, split
    return total


# ---------------------------------------------------------------------------
# Pre-training
# ---------------------------------------------------------------------------

class BCPretrainer:
    """Runs a short supervised pre-training phase before PPO begins.

    For each step:
      1. Encode the current match observation.
      2. Compute rules-based BC labels for the trainee.
      3. Forward pass both networks.
      4. Compute BC loss; backprop; optimizer step.
      5. Advance one decision interval in the env (using the label's implied
         action, NOT the network's sampled action) so the env state changes.

    The env is stepped with a dummy rules-based action derived from the label
    so the trainee actually moves toward the ball, producing a varied stream
    of states rather than replaying the same initial state forever.
    """

    def __init__(self, decision_net, execution_net, cfg: dict, device: torch.device):
        self.decision_net = decision_net
        self.execution_net = execution_net
        self.device = device
        bc_cfg = cfg.get("bc", {})
        lr = float(bc_cfg.get("bc_learning_rate", bc_cfg.get("pretrain_lr", 1e-3)))
        self._online_batch_size = int(bc_cfg.get("bc_online_batch_size", bc_cfg.get("pretrain_online_batch_size", 16)))
        all_params = (
            list(decision_net.parameters()) + list(execution_net.parameters())
        )
        self.optimizer = torch.optim.Adam(all_params, lr=lr, eps=1e-5)

    def pretrain(
        self,
        env,
        n_steps: int,
        label_fn: Callable,
        dataset=None,
        n_epochs: int = 1,
        batch_size: int = 64,
    ) -> None:
        """Run BC pre-training.

        Two modes:
          - **Online** (default, ``dataset=None``): step the env with rules-based
            AI, compute labels on-the-fly, one gradient step per env step.
            Simple but noisy (single-sample updates, oscillates on episode reset).
          - **Offline** (``dataset`` provided): sample minibatches from a pre-recorded
            ``DemonstrationDataset`` for ``n_epochs`` epochs of ``n_steps`` steps.
            Stable, low-variance gradients; decoupled from env randomness.

        Args:
            env: ScenarioEnv — used only in online mode.
            n_steps: Online steps OR offline steps-per-epoch.
            label_fn: Callable(env) -> BCLabel — online mode only.
            dataset: Optional DemonstrationDataset for offline mode.
            n_epochs: Offline mode only — number of passes over the dataset.
            batch_size: Offline mode only — minibatch size.
        """
        if n_steps <= 0:
            return

        if dataset is not None:
            self._pretrain_offline(dataset, n_steps, n_epochs, batch_size)
        else:
            self._pretrain_online(env, n_steps, label_fn)

    def _pretrain_offline(self, dataset, n_steps: int, n_epochs: int, batch_size: int) -> None:
        """Offline BC pre-training from a DemonstrationDataset."""
        log.info(
            f"BC pre-training (offline): {n_epochs} epoch(s), "
            f"batch_size={batch_size}, dataset={len(dataset):,} steps"
        )
        import torch.nn as nn

        total_steps_done = 0
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            epoch_batches = 0
            for obs_dict, labels in dataset.iterate_minibatches(
                batch_size=batch_size, shuffle=True, device=self.device, valid_only=True
            ):
                self.optimizer.zero_grad()
                from footballcoach.ai.ppo.trainer_common import _ai_types
                _sat, _oat = _ai_types(obs_dict)
                d_heads = self.decision_net(
                    obs_dict["self_feat"], obs_dict["other_feat"],
                    obs_dict["exists_mask"], obs_dict["ball_feat"], obs_dict["global_feat"],
                    _sat, _oat,
                )
                e_heads = self.execution_net(
                    obs_dict["self_feat"], obs_dict["other_feat"],
                    obs_dict["exists_mask"], obs_dict["ball_feat"], obs_dict["global_feat"],
                    d_heads, _sat, _oat,
                )
                loss = bc_loss_from_tensor(labels, d_heads, e_heads)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.decision_net.parameters()) + list(self.execution_net.parameters()),
                    1.0,
                )
                self.optimizer.step()
                epoch_loss += float(loss.item())
                epoch_batches += 1
                total_steps_done += 1

            mean_loss = epoch_loss / max(1, epoch_batches)
            log.info(
                f"BC pre-train epoch {epoch + 1}/{n_epochs} | "
                f"mean_bc_loss={mean_loss:.4f} ({epoch_batches} batches)"
            )

        log.info("BC pre-training (offline) complete.")

    def _pretrain_online(self, env, n_steps: int, label_fn: Callable) -> None:
        """Online BC pre-training: accumulate a mini-batch, then gradient step.

        Collects ``pretrain_online_batch_size`` (obs, label) pairs before each
        update.  This gives low-variance gradients at the cost of slightly
        fewer updates per step, which is a much better trade-off than the
        previous 1-sample-per-update scheme.
        """
        batch_size = max(1, self._online_batch_size)
        log.info(f"BC pre-training (online): {n_steps} steps, batch_size={batch_size}")
        import torch.nn as nn
        from footballcoach.rules_ai import Phase1RulesAI
        obs = env.reset()
        try:
            env._loop.match.player_by_id(env.trainee_player_id).ai = Phase1RulesAI()
        except (AttributeError, KeyError):
            pass
        total_loss = 0.0
        valid_steps = 0

        # Accumulators for the current mini-batch
        batch_obs: list[dict] = []
        batch_labels: list = []

        for step in range(n_steps):
            label = label_fn(env)
            obs_dict = {k: v.to(self.device) for k, v in obs.to_torch_dict().items()}
            batch_obs.append(obs_dict)
            batch_labels.append(torch.from_numpy(label.to_array()).to(self.device))
            if label.valid:
                valid_steps += 1

            # Gradient step once the mini-batch is full (or at the last step)
            if len(batch_obs) >= batch_size or step == n_steps - 1:
                # Stack into batched tensors
                stacked = {
                    k: torch.stack([b[k] for b in batch_obs], dim=0)
                    for k in batch_obs[0]
                }
                label_t = torch.stack(batch_labels, dim=0)

                self.optimizer.zero_grad()
                from footballcoach.ai.ppo.trainer_common import _ai_types
                _sat, _oat = _ai_types(stacked)
                d_heads = self.decision_net(
                    stacked["self_feat"], stacked["other_feat"],
                    stacked["exists_mask"], stacked["ball_feat"], stacked["global_feat"],
                    _sat, _oat,
                )
                e_heads = self.execution_net(
                    stacked["self_feat"], stacked["other_feat"],
                    stacked["exists_mask"], stacked["ball_feat"], stacked["global_feat"],
                    d_heads, _sat, _oat,
                )
                loss = bc_loss_from_tensor(label_t, d_heads, e_heads)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.decision_net.parameters()) + list(self.execution_net.parameters()),
                    1.0,
                )
                self.optimizer.step()
                total_loss += float(loss.item())
                batch_obs.clear()
                batch_labels.clear()

            next_obs, _reward, done, _info = env.step()
            if done:
                obs = env.reset()
                try:
                    env._loop.match.player_by_id(env.trainee_player_id).ai = Phase1RulesAI()
                except (AttributeError, KeyError):
                    pass
            else:
                obs = next_obs

            if (step + 1) % 200 == 0:
                updates = (step + 1) // batch_size
                mean_loss = total_loss / max(1, updates)
                log.info(
                    f"BC pre-train step {step + 1}/{n_steps} | "
                    f"mean_bc_loss={mean_loss:.4f} (over {valid_steps} valid steps)"
                )
                total_loss = 0.0
                valid_steps = 0

        log.info("BC pre-training complete.")
