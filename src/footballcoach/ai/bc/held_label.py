"""Off-ball movement labels for a player who HOLDS each decision.

A rules order steers every physics tick; the network picks one movement action
(stand / jog / sprint + a direction) and holds it for a whole decision interval
(6 ticks in training). order_label reads the order's output at ONE tick, so a
one-tick brake to turn becomes "stand still for 0.24 s": a B who copied those
labels exactly received 55% of the pass teacher's passes, the rules AI itself
~90% (agent_plans/passing_2v2.md, part 6).

``held_movement`` instead plays the order forward for the interval (this player
and a free ball only; nobody else moves, nothing in the real match changes) and
returns the one held action that ends up closest to it in position and velocity.
"""
from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from footballcoach.engine.match import Match
    from footballcoach.entities.player import Player

VELOCITY_WEIGHT_S = 0.4      # 1 m/s of velocity error counts as this many metres
_COARSE_DIRECTIONS = 24


def _roll(player, direction, mode, ticks: int, match, has_ball: bool = False) -> tuple:
    from footballcoach.engine.movement import step_player_towards
    p = copy.copy(player)
    for _ in range(ticks):
        step_player_towards(p, direction, mode, match.dt_s, match.movement_params, has_ball)
    return p.position.x, p.position.y, p.velocity.x, p.velocity.y


def _reference(player: "Player", match: "Match", order, ticks: int) -> Optional[tuple]:
    """(x, y, vx, vy) after ``ticks`` ticks of ``order``, or None if it kicks
    or sets no movement. Everything touched is restored."""
    from footballcoach.engine.ball_physics import step_ball
    from footballcoach.engine.movement import step_player_towards

    ball = match.ball
    saved_player, saved_ball = dict(vars(player)), dict(vars(ball))
    rng_state, log_cb, offside = match.rng.getstate(), match.log_callback, match.offside_state.copy()
    order = copy.copy(order)
    match.log_callback = None
    try:
        for name in ("on_kick", "on_tackle", "on_tackle_result", "on_auto_tackle_result"):
            setattr(player, name, None)
        if hasattr(order, "_callback_registered"):
            order._callback_registered = False
        player.current_order = order
        done = False
        for _ in range(ticks):
            player.kicked_this_tick = player.kick_armed = player.tackle_armed = False
            if not done:
                player.desired_speed_mode = None
                done = bool(order.execute(player, match, match.dt_s))
                if player.pending_kick is not None or player.kicked_this_tick or player.current_order is not order:
                    return None
                player.pending_tackle = None
                if player.desired_speed_mode is None:
                    return None
                direction, mode = player.desired_direction, player.desired_speed_mode
            step_player_towards(player, direction, mode, match.dt_s, match.movement_params, False)
            if ball.possessed_by is None:
                step_ball(ball, match.dt_s, match.ball_physics_params)
        return player.position.x, player.position.y, player.velocity.x, player.velocity.y
    finally:
        match.rng.setstate(rng_state)
        match.offside_state = offside
        match.log_callback = log_cb
        for obj, saved in ((player, saved_player), (ball, saved_ball)):
            d = vars(obj)
            for k in [k for k in d if k not in saved]:
                del d[k]
            d.update(saved)


def held_movement(player: "Player", match: "Match", order, ticks: int) -> Optional[tuple[float, float, float, float]]:
    """(exec_move, sprint, dir x, dir y) to hold for ``ticks`` ticks in place
    of ``order``, or None when the order is not plain off-ball movement."""
    from footballcoach.engine.movement import SpeedMode
    from footballcoach.mathutils.vector3 import Vector3

    ref = _reference(player, match, order, ticks)
    if ref is None:
        return None

    def cost(angle: float, mode) -> float:
        x, y, vx, vy = _roll(player, Vector3(math.cos(angle), math.sin(angle), 0.0), mode, ticks, match)
        return ((x - ref[0]) ** 2 + (y - ref[1]) ** 2
                + VELOCITY_WEIGHT_S ** 2 * ((vx - ref[2]) ** 2 + (vy - ref[3]) ** 2))

    best = None
    for mode in (SpeedMode.SPRINT, SpeedMode.JOG, SpeedMode.STANDSTILL):
        step = 2 * math.pi / _COARSE_DIRECTIONS
        c, a = min((cost(i * step, mode), i * step) for i in range(_COARSE_DIRECTIONS))
        for step in (step / 2, step / 4, step / 8):
            c, a = min((c, a), (cost(a - step, mode), a - step), (cost(a + step, mode), a + step))
        if best is None or c < best[0] - 1e-9:      # a tie keeps the faster mode
            best = (c, a, mode)
    _, a, mode = best
    return (0.0 if mode is SpeedMode.STANDSTILL else 1.0, 1.0 if mode is SpeedMode.SPRINT else 0.0, math.cos(a), math.sin(a))
