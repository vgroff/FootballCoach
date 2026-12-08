"""Through-ball planning: where to play a grounded pass ahead of a running
teammate, and how hard, so the ball meets him at a chosen arrival speed.

Why this exists (2026-12-08): the default led pass (``PassOrder`` with a
``target_player_id``, ``Match._leading_pass_target``) estimates the ball's
travel time as distance / launch speed (a ball that never slows down) and
then picks its pace for the distance to the receiver's CURRENT position, not
the led point. With the sliding-to-rolling ground model the real ball slows a
lot, so led passes fall short and arrive nearly dead ("flaccid"); the UI 2v2
compensated with ``pass_power_multiplier`` up to 3.4.

The planner instead uses the engine's own ball physics (``step_ball``, the
same call ``Match.step`` makes every tick; single source, no fitted formula):
it rolls a spin-free flat pass for each candidate launch speed, finds where
the ball first reaches the receiver's projected run, and keeps the speed whose
ball arrives there closest to ``arrival_speed_mps``.

Receiver model: a straight run at his current speed, toward ``receiver_target``
when given (the end of his MoveOrder; with ``receiver_sprints_through`` he
reaches it at full speed and only then brakes to a stop at
``receiver_brake_mps2``, overrunning it; otherwise he stops there), else
along his current velocity. A receiver already past his target (moving away
from it) is braking along his velocity from now on. The meeting point is that run's point scaled by
``lead_scale`` from his position (1 = exactly onto the run, < 1 = behind it
toward his feet, > 1 = further into space ahead of him).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

from footballcoach.engine.ball_physics import BallPhysicsParams, step_ball
from footballcoach.entities.ball import Ball
from footballcoach.mathutils import Vector3
from footballcoach.mathutils.tolerances import GEOM_ZERO_EPS


@dataclass(frozen=True)
class ThroughBallParams:
    """Tuning knobs (the UI 2v2 scenario exposes them; defaults in
    scenarios.json "2v2")."""
    arrival_speed_mps: float = 4.0   # target ball speed when it meets the runner
    lead_scale: float = 1.0          # 1 = onto the projected run; <1 behind, >1 ahead
    max_lead_s: float = 3.0          # longest ball travel time considered
    min_lead_s: float = 0.2          # shortest (a pass that arrives instantly is no through ball)
    pitch_margin_m: float = 2.0      # the meeting point stays this far inside the touch / goal lines
    speed_step_mps: float = 0.25     # launch-speed search resolution


@dataclass(frozen=True)
class ThroughBallPlan:
    aim_point: Vector3       # on the ground, where the ball meets the run
    launch_speed_mps: float
    travel_time_s: float
    arrival_speed_mps: float


@functools.lru_cache(maxsize=4096)
def _roll_profile(launch_speed_mps: float, dt_s: float, max_t_s: float,
                  params: BallPhysicsParams) -> tuple[tuple[float, float], ...]:
    """(distance travelled, ball speed) after each tick for a spin-free flat
    pass launched at ``launch_speed_mps`` (a pass's launch: pitch 0 at
    pass_aim_height = ball radius, see kicking.pass_ball / _launch_ball)."""
    ball = Ball(position=Vector3(0.0, 0.0, params.ball_radius_m),
                velocity=Vector3(launch_speed_mps, 0.0, 0.0),
                spin=Vector3.zero(), radius_m=params.ball_radius_m, mass_kg=params.ball_mass_kg)
    out = []
    for _ in range(int(max_t_s / dt_s) + 1):
        step_ball(ball, dt_s, params)
        out.append((ball.position.xy().length(), ball.velocity.length()))
    return tuple(out)


def plan_through_ball(
    passer_pos: Vector3,
    receiver_pos: Vector3,
    receiver_vel: Vector3,
    tb: ThroughBallParams,
    *,
    dt_s: float,
    ball_params: BallPhysicsParams,
    min_speed_mps: float,
    max_speed_mps: float,
    half_length_m: float = float("inf"),
    half_width_m: float = float("inf"),
    receiver_target: Optional[Vector3] = None,
    receiver_brake_mps2: Optional[float] = None,
    receiver_sprints_through: bool = True,
) -> Optional[ThroughBallPlan]:
    """Best plan, or None when no launch speed in [min, max] meets the run
    within ``max_lead_s`` at a point inside the pitch (``pitch_margin_m``
    inside the lines; the caller falls back to an ordinary led pass)."""
    lim_x = half_length_m - tb.pitch_margin_m
    lim_y = half_width_m - tb.pitch_margin_m
    rx, ry = receiver_pos.x, receiver_pos.y
    speed_r = (receiver_vel.x ** 2 + receiver_vel.y ** 2) ** 0.5
    if receiver_target is not None:
        dx, dy = receiver_target.x - rx, receiver_target.y - ry
        run_len = (dx * dx + dy * dy) ** 0.5
        ux, uy = (dx / run_len, dy / run_len) if run_len > GEOM_ZERO_EPS else (0.0, 0.0)
        past_target = speed_r > GEOM_ZERO_EPS and receiver_vel.x * dx + receiver_vel.y * dy <= 0.0
        if past_target:
            # Already past his target (moving away from it): he is braking --
            # along his velocity, from now on, whatever the order's arrival speed.
            run_len = 0.0
            ux, uy = receiver_vel.x / speed_r, receiver_vel.y / speed_r
    else:
        past_target = False
        run_len = float("inf")
        ux, uy = (receiver_vel.x / speed_r, receiver_vel.y / speed_r) if speed_r > GEOM_ZERO_EPS else (0.0, 0.0)
    # Overrun: a runner who reaches his target at full speed (a MoveOrder with
    # no arrival speed) only starts braking there, at receiver_brake_mps2 (the
    # engine's flat braking rate), and stops v^2 / 2a further on. None = he
    # stops dead at the target.
    t_reach = run_len / speed_r if speed_r > GEOM_ZERO_EPS else 0.0
    brake = None
    if receiver_brake_mps2 and receiver_target is not None and (receiver_sprints_through or past_target):
        brake = receiver_brake_mps2

    def _along(t: float) -> float:
        if t <= t_reach or run_len == float("inf"):
            return speed_r * t
        if brake is None:
            return run_len
        tb_ = min(t - t_reach, speed_r / brake)
        return run_len + speed_r * tb_ - 0.5 * brake * tb_ * tb_

    px, py = passer_pos.x, passer_pos.y
    best: Optional[ThroughBallPlan] = None
    n = int((max_speed_mps - min_speed_mps) / tb.speed_step_mps) + 1
    for i in range(n):
        v = min_speed_mps + i * tb.speed_step_mps
        profile = _roll_profile(round(v, 6), dt_s, tb.max_lead_s, ball_params)
        prev_gap = None
        for k, (dist, speed) in enumerate(profile):
            t = (k + 1) * dt_s
            along = _along(t) * tb.lead_scale
            mx, my = rx + ux * along, ry + uy * along
            gap = dist - ((mx - px) ** 2 + (my - py) ** 2) ** 0.5
            # Every sign change of (ball distance - distance to the runner's
            # point at the same time) is a meeting: the ball catching the run
            # (gap - -> +), or the runner catching a ball played ahead of him
            # that has slowed down (gap + -> -: the classic through ball).
            if (prev_gap is not None and (prev_gap < 0.0) != (gap < 0.0) and t >= tb.min_lead_s
                    and abs(mx) <= lim_x and abs(my) <= lim_y):
                cand = ThroughBallPlan(Vector3(mx, my, 0.0), v, t, speed)
                if best is None or abs(speed - tb.arrival_speed_mps) < abs(best.arrival_speed_mps - tb.arrival_speed_mps):
                    best = cand
            prev_gap = gap
            if speed < 0.05:
                break  # the ball has stopped
    return best


def time_to_cover_s(distance_m: float, u0_mps: float, accel_mps2: float, top_speed_mps: float) -> float:
    """Time for a runner starting at ``u0_mps`` (along his run) to cover
    ``distance_m`` accelerating at a flat ``accel_mps2`` up to ``top_speed_mps``
    (the engine's flat-acceleration ETA model, movement.effective_acceleration)."""
    u0 = max(0.0, min(u0_mps, top_speed_mps))
    if distance_m <= 0.0:
        return 0.0
    if accel_mps2 <= GEOM_ZERO_EPS or u0 >= top_speed_mps:
        return distance_m / max(top_speed_mps, GEOM_ZERO_EPS)
    s_acc = (top_speed_mps ** 2 - u0 ** 2) / (2.0 * accel_mps2)
    if distance_m <= s_acc:
        return (-u0 + (u0 * u0 + 2.0 * accel_mps2 * distance_m) ** 0.5) / accel_mps2
    return (top_speed_mps - u0) / accel_mps2 + (distance_m - s_acc) / top_speed_mps


def plan_through_ball_to_break(
    passer_pos: Vector3,
    receiver_pos: Vector3,
    receiver_vel: Vector3,
    run_dirs: "list[tuple[float, float]]",
    tb: ThroughBallParams,
    *,
    receiver_accel_mps2: float,
    receiver_top_speed_mps: float,
    dt_s: float,
    ball_params: BallPhysicsParams,
    min_speed_mps: float,
    max_speed_mps: float,
    half_length_m: float = float("inf"),
    half_width_m: float = float("inf"),
    run_step_m: float = 0.5,
) -> Optional[ThroughBallPlan]:
    """A through ball for a runner who BREAKS when the pass is played (he was
    holding the line): he accelerates from his current speed (its component
    along the run) at ``receiver_accel_mps2`` up to ``receiver_top_speed_mps``
    along one of ``run_dirs`` (unit (x, y) directions, e.g. straight in behind
    and toward the goal). For every point M on those runs (inside the pitch
    margin), the runner reaches M at T; the ball is played so it reaches M at
    T / lead_scale (lead_scale > 1: the ball gets there first and he runs onto
    it), within [min_lead_s, max_lead_s]. Keeps the point whose ball arrives
    closest to ``arrival_speed_mps``. None when no point works."""
    import bisect

    lim_x = half_length_m - tb.pitch_margin_m
    lim_y = half_width_m - tb.pitch_margin_m
    n = int((max_speed_mps - min_speed_mps) / tb.speed_step_mps) + 1
    speeds = [min_speed_mps + i * tb.speed_step_mps for i in range(n)]
    profiles = [_roll_profile(round(v, 6), dt_s, tb.max_lead_s, ball_params) for v in speeds]
    dists = [[d for d, _ in p] for p in profiles]
    best: Optional[ThroughBallPlan] = None
    best_key = None
    max_run_m = receiver_top_speed_mps * tb.max_lead_s * max(tb.lead_scale, 1.0)
    for ux, uy in run_dirs:
        u0 = receiver_vel.x * ux + receiver_vel.y * uy
        k = 1
        while k * run_step_m <= max_run_m:
            s = k * run_step_m
            k += 1
            mx, my = receiver_pos.x + ux * s, receiver_pos.y + uy * s
            if abs(mx) > lim_x or abs(my) > lim_y:
                break
            t_ball = time_to_cover_s(s, u0, receiver_accel_mps2, receiver_top_speed_mps) / max(tb.lead_scale, GEOM_ZERO_EPS)
            if t_ball < tb.min_lead_s:
                continue
            if t_ball > tb.max_lead_s:
                break
            need = ((mx - passer_pos.x) ** 2 + (my - passer_pos.y) ** 2) ** 0.5
            tick = max(0, round(t_ball / dt_s) - 1)
            # The launch speed whose ball has covered `need` by that tick (the
            # slowest one that gets there: distance at a fixed tick grows with v).
            lo, hi = 0, n - 1
            if dists[hi][min(tick, len(dists[hi]) - 1)] < need:
                continue
            while lo < hi:
                mid = (lo + hi) // 2
                if dists[mid][min(tick, len(dists[mid]) - 1)] >= need:
                    hi = mid
                else:
                    lo = mid + 1
            prof = profiles[lo]
            j = bisect.bisect_left(dists[lo], need)
            if j >= len(prof):
                continue
            arrive = prof[j][1]
            if arrive < 0.05:
                continue  # it would stop short
            key = (abs(arrive - tb.arrival_speed_mps), t_ball)
            if best_key is None or key < best_key:
                best_key = key
                best = ThroughBallPlan(Vector3(mx, my, 0.0), speeds[lo], (j + 1) * dt_s, arrive)
    return best
