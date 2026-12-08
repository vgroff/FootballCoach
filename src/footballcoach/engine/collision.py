"""Player-player collision resolution ("soft-body" overlap push-apart), plus
loose-ball blocking by inactive players' cylinders.

Players are cylinders viewed from above as circles of radius `radius_m`.
Per the design spec: the distance between the centres of any two players
must be >= r1 + r2. If violated, both players are pushed apart along the
line connecting their centres, weighted by their velocity component along
that line - this lets a faster-moving/harder-charging player "win" more of
the push, approximating momentum without a full mass/impulse system.

Inactive players (just tackled, or having just failed a tackle - see
`Player.is_inactive`) are excluded from both this push-apart logic AND the
velocity damping below entirely: per the design spec you can run straight
through an inactive player rather than being blocked by them or getting
stuck to them - a player who just failed a tackle (or just got tackled)
should be "pushable past", not an obstacle. They can, however, still
physically block a loose ball that flies through their cylinder from
outside it (see `resolve_ball_block_by_inactive_players`) - a player lying
on the ground after a tackle can still deflect a stray shot, they just
can't obstruct other *players*' movement.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from footballcoach.config import load_physics_config, require_section
from footballcoach.entities.ball import Ball
from footballcoach.entities.player import Player
from footballcoach.mathutils import Vector3
from footballcoach.mathutils.tolerances import GEOM_ZERO_EPS

log = logging.getLogger("footballcoach.collision")


@dataclass(frozen=True)
class CollisionParams:
    """Config-driven constants for player-player collision resolution."""
    collision_velocity_retention: float   # fraction of closing speed retained per tick (0.5 = 50% reduction)
    collision_damping_min_closing_speed_mps: float  # closing speeds below this are not damped

    @staticmethod
    def from_config() -> "CollisionParams":
        d = require_section(load_physics_config(), "collision")
        return CollisionParams(
            collision_velocity_retention=d["collision_velocity_retention"],
            collision_damping_min_closing_speed_mps=d["collision_damping_min_closing_speed_mps"],
        )


def _damp_overlap_velocity(
    player_a: Player,
    player_b: Player,
    params: CollisionParams,
) -> None:
    """Damps the closing velocity components for a potentially overlapping
    player pair. Only applies when the pair is actually overlapping AND the
    closing component exceeds the floor threshold, so it self-limits to a
    few ticks of sustained contact (see the worked example in the phase D
    design doc for the compounding analysis).

    Like the position push-apart, this is skipped entirely for pairs where
    either player is inactive — see `resolve_all_overlaps`'s docstring.

    Note: position z is preserved; only xy closing components are damped.
    """
    delta = player_b.position.xy() - player_a.position.xy()
    distance = delta.length()
    min_distance = player_a.radius_m + player_b.radius_m

    if distance >= min_distance:
        return  # not overlapping, nothing to damp

    if distance < GEOM_ZERO_EPS:
        direction = Vector3(1.0, 0.0, 0.0)
    else:
        direction = delta / distance  # unit vector from a toward b (xy, z=0)

    retention = params.collision_velocity_retention
    floor_speed = params.collision_damping_min_closing_speed_mps

    # Player A's closing component toward player B (positive = moving toward B)
    closing_a = player_a.velocity.xy().dot(direction)
    if closing_a > floor_speed:
        reduction_a = closing_a * (1.0 - retention)
        player_a.velocity = player_a.velocity - direction * reduction_a

    # Player B's closing component toward player A (positive = moving toward A)
    closing_b = -player_b.velocity.xy().dot(direction)
    if closing_b > floor_speed:
        reduction_b = closing_b * (1.0 - retention)
        player_b.velocity = player_b.velocity + direction * reduction_b


def resolve_player_overlap(player_a: Player, player_b: Player) -> bool:
    """Mutates both players' positions to resolve any overlap between them.

    Returns True if the pair was overlapping (and was pushed apart), False
    if they were already clear -- lets resolve_all_overlaps() skip further
    iterations once a full pass finds nothing left to resolve.
    """
    delta = player_b.position.xy() - player_a.position.xy()
    distance = delta.length()
    min_distance = player_a.radius_m + player_b.radius_m

    if distance >= min_distance:
        return False

    if distance < GEOM_ZERO_EPS:
        # Degenerate case: identical positions, push apart along an arbitrary axis.
        direction = Vector3(1.0, 0.0, 0.0)
        distance = 0.0
    else:
        direction = delta / distance

    overlap = min_distance - distance

    # Weight the push by each player's velocity component along the
    # separation axis (clamped to >= 0, since a player moving *away* along
    # this axis shouldn't be blamed for the overlap). A player charging hard
    # into another is pushed back less; the other is displaced more.
    speed_a_towards_b = max(0.0, player_a.velocity.xy().dot(direction))
    speed_b_towards_a = max(0.0, -player_b.velocity.xy().dot(direction))
    total_speed = speed_a_towards_b + speed_b_towards_a

    if total_speed < GEOM_ZERO_EPS:
        # Neither is moving into the other (e.g. both stationary) - split evenly.
        weight_a = 0.5
    else:
        # The player pushing harder (moving faster into the other) yields less
        # ground: weight_a is how much *player_a* gets pushed back.
        weight_a = speed_b_towards_a / total_speed

    weight_b = 1.0 - weight_a

    push_a = direction * (-overlap * weight_a)
    push_b = direction * (overlap * weight_b)

    log.debug(
        "[collision] %s<->%s  dist=%.3f  min=%.3f  overlap=%.3f  "
        "weight_a=%.3f  push_a=(%.3f,%.3f)  push_b=(%.3f,%.3f)",
        player_a.player_id, player_b.player_id,
        distance, min_distance, overlap, weight_a,
        push_a.x, push_a.y, push_b.x, push_b.y,
    )

    player_a.position = player_a.position + push_a
    player_b.position = player_b.position + push_b
    return True


def resolve_all_overlaps(
    players: list[Player],
    iterations: int = 2,
    collision_params: CollisionParams | None = None,
) -> None:
    """Resolves overlaps across all player pairs. Multiple iterations help
    settle chains of overlapping players (e.g. 3+ players bunched up).

    Both position push-apart and velocity damping (applied once after all
    push-apart iterations) are skipped entirely for pairs where either
    player is currently `is_inactive` - per the design spec, you can run
    straight through an inactive player (or push past one you just tackled,
    or one who just failed to tackle you) rather than being blocked by them
    or stuck gliding against them.
    """
    params = collision_params or CollisionParams.from_config()

    for _ in range(iterations):
        # Track whether this pass actually pushed anyone apart -- most ticks
        # have zero overlapping pairs (players spread across the pitch), so
        # running every configured iteration unconditionally wastes an O(n^2)
        # pass for nothing. resolve_player_overlap() returning early on
        # non-overlapping pairs is cheap, but skipping the whole 2nd+
        # iteration when the 1st already found nothing to resolve avoids that
        # cost entirely instead of merely making each individual check cheap.
        any_overlap = False
        for i in range(len(players)):
            if players[i].is_inactive:
                continue
            for j in range(i + 1, len(players)):
                if players[j].is_inactive:
                    continue
                if resolve_player_overlap(players[i], players[j]):
                    any_overlap = True
        if not any_overlap:
            break

    # Velocity damping — single pass over all pairs, skipping inactive ones
    # the same way the position push-apart loop above does (see this
    # function's docstring for rationale). Compounding is self-limiting
    # because the floor threshold stops damping once closing speed drops below
    # collision_damping_min_closing_speed_mps.
    for i in range(len(players)):
        if players[i].is_inactive:
            continue
        for j in range(i + 1, len(players)):
            if players[j].is_inactive:
                continue
            _damp_overlap_velocity(players[i], players[j], params)


def are_touching(player_a: Player, player_b: Player, tolerance_m: float = 0.05) -> bool:
    """Returns True if two players are close enough to be considered
    "touching" (e.g. for tackle eligibility)."""
    distance = player_a.position.xy().distance_to(player_b.position.xy())
    return distance <= player_a.radius_m + player_b.radius_m + tolerance_m


def can_tackle(tackler: Player, tacklee: Player) -> bool:
    """True iff *tackler* may attempt a tackle on *tacklee* right now:
    they're touching (see `are_touching`) and NEITHER player is currently
    `INACTIVE_TACKLED` (e.g. mid tackle-cooldown from a previous contest).

    Single source of truth for tackle eligibility -- use this everywhere a
    tackle attempt is gated via an Order (rules-AI `ChaseTackleOrder`/
    `GetPossessionOrder` execution in orders.py) or BC label generation, so
    they can never drift apart. NOT used by the neural network's
    tackle_armed path -- `Match._check_armed_tackles()` inlines its own
    (deliberately different, wider) overlap-radius check instead; see its
    docstring.
    """
    return (
        are_touching(tackler, tacklee)
        and tackler.is_available_to_tackle()
        and tacklee.is_available_to_tackle()
    )


def resolve_ball_block_by_inactive_players(
    ball: Ball,
    players: list[Player],
    previous_ball_position: Vector3,
    block_restitution: float = 0.35,
) -> Player | None:
    """Blocks a loose, in-flight ball against any *inactive* player's
    cylinder that it passed through this tick, per the design spec: "you
    shouldn't be able to bump into inactive players... however they can
    still block the ball from being shot if it is shot from outside their
    cylinder and crosses in (but not if it is shot from inside the
    cylinder)".

    Checks the ball's ground-plane movement segment (`previous_ball_position`
    -> `ball.position`) against each inactive player's circle. If the
    segment starts outside the cylinder and ends inside/beyond it (i.e. it
    was struck from outside and is crossing in), the ball is stopped at the
    entry point and its velocity is reflected/damped (a simple deflection,
    not a full rebound simulation) - it does NOT block a ball that started
    the tick already inside the cylinder (e.g. the ball being dribbled past
    them or just released at their feet), matching "not if it is shot from
    inside the cylinder".

    Only meaningful for a loose ball (this is a no-op if `ball.possessed_by`
    is set, since a possessed ball doesn't undergo free-flight physics
    anyway).

    Returns the player the ball deflected off (a touch: Match routes it to
    its _on_ball_touched hook for offside), or None if nothing was hit.
    """
    if ball.possessed_by is not None:
        return None

    start = previous_ball_position.xy()
    end = ball.position.xy()
    segment = end - start
    segment_len = segment.length()
    if segment_len < GEOM_ZERO_EPS:
        return None
    direction = segment / segment_len

    for player in players:
        if not player.is_inactive:
            continue

        centre = player.position.xy()
        radius = player.radius_m

        start_offset = start - centre
        # Distance from segment start to the circle boundary along `direction`,
        # via the standard ray-circle intersection quadratic.
        b = start_offset.dot(direction)
        c = start_offset.dot(start_offset) - radius * radius

        if c <= 0.0:
            # Ball started inside the cylinder this tick - per the spec,
            # don't block in this case (e.g. it was already at their feet).
            continue

        discriminant = b * b - c
        if discriminant < 0.0:
            continue  # ray never reaches the circle

        t_entry = -b - math.sqrt(discriminant)
        if t_entry < 0.0 or t_entry > segment_len:
            continue  # entry point isn't within this tick's travel segment

        # Struck from outside and crossing in this tick: stop the ball at
        # the entry point and deflect it (damped reflection off the
        # cylinder's surface normal at the entry point).
        entry_point_xy = start + direction * t_entry
        normal = (entry_point_xy - centre)
        normal_len = normal.length()
        normal = normal / normal_len if normal_len > GEOM_ZERO_EPS else direction * -1.0

        velocity_xy = ball.velocity.xy()
        reflected_xy = velocity_xy - normal * (2.0 * velocity_xy.dot(normal))
        ball.velocity = (reflected_xy * block_restitution).with_z(ball.velocity.z * block_restitution)
        ball.position = Vector3(entry_point_xy.x, entry_point_xy.y, ball.position.z)
        return player  # only block against the first inactive player hit this tick
    return None
