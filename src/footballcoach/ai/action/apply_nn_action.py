"""Apply neural network execution outputs directly to a player.

This module is the ONLY point where neural network outputs touch engine state.
It sets player.desired_direction, player.desired_speed_mode, calls
player.kick_with_direction(), and sets player.tackle_armed.

No Orders are created here. Orders exist for the rules-based AI only.
The only connection between Orders and the neural network is that BC labels
read what order a rules AI would issue and translate that into equivalent
physical targets for imitation.

Tackle intent is communicated via player.tackle_armed — the engine resolves
it on contact in _check_armed_tackles, firing on_tackle for BC recording.

Gating's ``move_direction``/``kick_direction`` here are already in raw
world/engine-frame coordinates by the time this module sees them — any
canonical-AI-frame de-mirroring happens earlier, at the network-forward
boundary (see ``ai/obs/canonical.py``), not here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from footballcoach.ai.action.gating import GatingResult
from footballcoach.engine.match import Match
from footballcoach.entities.player import Player
from footballcoach.mathutils import Vector3


def action_flag(name: str) -> bool:
    """Read a boolean from ai_config.json's ``action`` section (absent = False)."""
    from footballcoach.ai.config import load_ai_config
    return bool(load_ai_config().get("action", {}).get(name, False))


@dataclass
class OrderTranslationResult:
    """Result of applying neural network outputs to a player."""
    illegal_action: bool = False
    illegal_reason: str = ""


def _kick_direction_vector(kick_dir) -> Vector3:
    """A kick decision must carry a real direction; anything else is an upstream bug."""
    # Finiteness is checked first: a NaN norm fails every threshold comparison.
    if kick_dir is None or not np.all(np.isfinite(kick_dir)) or not np.linalg.norm(kick_dir) > 1e-6:
        raise ValueError(f"kick decided with unusable kick_direction={kick_dir!r}")
    return Vector3(float(kick_dir[0]), float(kick_dir[1]), float(kick_dir[2]) if len(kick_dir) > 2 else 0.0)


def _kick_spin_vector(coeffs, direction_3d: Vector3, player: Player, match: Match) -> Vector3:
    """The kick's spin vector (rad/s). ``coeffs`` = GatingResult.kick_spin_coeffs:
    None (frozen spin head) = no spin, exactly the pre-2026-12-08 behaviour.
    Live: world-frame (topspin, sidespin) in [-1, 1] -> square-to-disc -> the
    kicker's own max spin in the kick direction's spin basis, all in the
    engine (kicking.spin_from_coefficients, single source with the engine's
    max_spin_rad_s cap; the kick then pays kicking.spin_cost_factors). An
    armed kick keeps the direction it was armed with, so the spin built from
    that same direction stays consistent when it fires."""
    if coeffs is None:
        return Vector3.zero()
    if not np.all(np.isfinite(coeffs)):
        raise ValueError(f"kick decided with non-finite kick_spin_coeffs={coeffs!r}")
    from footballcoach.engine.kicking import spin_from_coefficients
    return spin_from_coefficients(
        match.kicking_params, direction_3d, float(coeffs[0]), float(coeffs[1]), player.attributes.kick_precision,
    )


def apply_action_to_player(
    gating: GatingResult,
    player: Player,
    match: Match,
    slot_player_ids: list[Optional[str]],
    *,
    arm_tackle_without_carrier: Optional[bool] = None,
) -> OrderTranslationResult:
    """Apply execution-network outputs DIRECTLY to the player — no Orders.

    Movement: set player.desired_direction and player.desired_speed_mode.
    Kick: call player.kick_with_direction(), or arm it, if kick_this_tick is True.
    Tackle: set player.tackle_armed if tackle_attempt is True.

    The decision network heads (shoot/pass/move/etc.) are INPUTS to the
    execution network and are used for BC label generation only. They do
    not trigger any Orders here.
    """
    from footballcoach.engine.movement import SpeedMode

    # --- Movement: exec_move decides standstill vs moving; sprint decides speed ---
    # move_direction is set from gating.move_direction regardless of exec_move:
    # step_player_towards() turns a STANDSTILL player to face a nonzero
    # target_direction while decelerating to a stop (turn-in-place), same as
    # a rules-AI order sitting at SpeedMode.STANDSTILL with a real
    # desired_direction (e.g. settling into first-touch ball control). The BC
    # label already supervises move_direction unconditionally (phase1_labels()
    # captures it whenever player.desired_direction is nonzero post-execute(),
    # not gated on exec_move; bc_loss_from_tensor's cosine loss is gated only
    # on the label having a direction, never on exec_move) -- this was pure
    # inference-time information loss, discarding an already-trained signal.
    d = gating.move_direction
    if d is not None and np.linalg.norm(d) > 1e-6:
        player.desired_direction = Vector3(float(d[0]), float(d[1]), 0.0)
    else:
        player.desired_direction = Vector3.zero()
    player.desired_speed_mode = (
        (SpeedMode.SPRINT if gating.sprint else SpeedMode.JOG) if gating.exec_move else SpeedMode.STANDSTILL
    )

    # --- Kick: immediate physics via 3D direction, no ballistic solve ---
    # Fires only when the player actually has the ball. When it doesn't
    # (e.g. still chasing a loose ball), the intent is ARMED instead of
    # dropped: Player.kick_armed_direction/kick_armed_power_fraction are set
    # here, and _update_loose_ball_pickup fires the same kick_with_direction
    # call the instant the ball becomes reachable, skipping CONTROLLING_BALL
    # entirely -- a true one-touch (no control-time delay, no
    # control_speed_multiplier slowdown), matching what orders.py's
    # _try_push_kick already does for the rules AI. Previously this branch
    # only fired the ball-in-hand case and silently dropped the chase-phase
    # intent, so a neural player could never one-touch a ball it was still
    # running onto -- it had to fully pick up (and get slowed by control)
    # first, unlike the rules AI. First-touch difficulty is applied
    # automatically by kick_with_direction when the player is in
    # CONTROLLING_BALL state (kick fired with the ball already in hand).
    if gating.kick_this_tick:
        direction_3d = _kick_direction_vector(gating.kick_direction)
        # A kick decision must carry a real power. The head's ppo.kick_power_floor
        # keeps it > 0; a 0/negative/NaN here is a bug upstream, so fail loudly
        # instead of silently substituting a (previously full-ish, 0.85) power.
        power_fraction = float(gating.kick_power_fraction)
        if not power_fraction > 0.0:
            raise ValueError(
                f"kick decided with non-positive/NaN kick_power_fraction={gating.kick_power_fraction!r} "
                f"(check ppo.kick_power_floor and whatever built this GatingResult)"
            )
        spin = _kick_spin_vector(gating.kick_spin_coeffs, direction_3d, player, match)
        if player.can_kick(match):
            player.kick_with_direction(match, direction_3d, power_fraction, spin)
        else:
            player.kick_armed = True
            player.kick_armed_direction = direction_3d
            player.kick_armed_power_fraction = power_fraction
            player.kick_armed_spin = spin

    # --- Tackle: arm intent; _check_armed_tackles resolves on contact ---
    # Target slot is not used — the engine finds the ball carrier directly.
    # With arm_tackle_without_carrier (config action.arm_tackle_without_carrier)
    # the intent is armed -- and so charged by the armed-tackle reward -- on
    # every sampled attempt, even before an opponent has the ball (so a player
    # can pre-arm and run into the tackle as the ball arrives); the engine
    # already resolves an armed tackle only against an opposing carrier in
    # range. Off: an attempt with no opposing carrier is a free, unarmed no-op.
    if gating.tackle_attempt:
        if not player.is_available_to_tackle():
            return OrderTranslationResult(illegal_action=True, illegal_reason="tackle_while_inactive")
        if arm_tackle_without_carrier is None:
            arm_tackle_without_carrier = action_flag("arm_tackle_without_carrier")
        if not arm_tackle_without_carrier:
            carrier = match.ball_carrier()
            if carrier is None:
                return OrderTranslationResult(illegal_action=True, illegal_reason="tackle_no_carrier")
            if carrier.team == player.team:
                return OrderTranslationResult(illegal_action=True, illegal_reason="tackle_own_team_carrier")
        player.tackle_armed = True

    return OrderTranslationResult()
