"""The original one-at-a-time through-ball planners (engine/through_ball.py
before the 2026-12-08 vectorised rewrite), kept ONLY as the reference the
batch planners are tested against (tests/unit/test_through_ball.py)."""
from typing import Optional

from footballcoach.engine.ball_physics import BallPhysicsParams
from footballcoach.engine.through_ball import ThroughBallParams, ThroughBallPlan, _roll_profile, time_to_cover_s
from footballcoach.mathutils import Vector3
from footballcoach.mathutils.tolerances import GEOM_ZERO_EPS


def ref_plan_through_ball(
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



def ref_plan_through_ball_to_break(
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
