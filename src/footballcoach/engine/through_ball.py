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
    # Breaking runner (plan_through_ball_to_break): extra run directions, in
    # degrees from straight in behind (signed: + toward +y), besides straight,
    # toward the goal centre and halfway between.
    break_extra_angles_deg: tuple = ()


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
    **kw,
) -> Optional[ThroughBallPlan]:
    """Best plan, or None when no launch speed in [min, max] meets the run
    within max_lead_s at a point inside the pitch (pitch_margin_m
    inside the lines; the caller falls back to an ordinary led pass). Every
    sign change of (ball distance - distance to the runner's point at the same
    time) is a meeting: the ball catching the run, or the runner catching a
    ball played ahead of him that has slowed down; the one arriving closest to
    arrival_speed_mps is kept. One variant of plan_through_ball_batch."""
    return plan_through_ball_batch(passer_pos, receiver_pos, receiver_vel, [tb], **kw)[0]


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
    **kw,
) -> Optional[ThroughBallPlan]:
    """A through ball for a runner who BREAKS when the pass is played (he was
    holding the line): he accelerates from his current speed (its component
    along the run) at receiver_accel_mps2 up to receiver_top_speed_mps
    along one of run_dirs (unit (x, y) directions). For every point M on
    those runs (inside the pitch margin, every run_step_m), the runner
    reaches M at T; the ball is played so it reaches M at T / lead_scale
    (lead_scale > 1: the ball gets there first and he runs onto it), within
    [min_lead_s, max_lead_s], at the slowest launch speed that gets there.
    Keeps the point whose ball arrives closest to arrival_speed_mps
    (ties: the earlier one). None when no point works. One variant of
    plan_through_ball_to_break_batch."""
    return plan_through_ball_to_break_batch(passer_pos, receiver_pos, receiver_vel, run_dirs, [tb], **kw)[0]


# ---------------------------------------------------------------------------
# Vectorised batch planners (2026-12-08). The rules attacker tries many
# through-ball variants (arrival speed x lead x travel-time cap) per decision;
# planning each separately repeated the same work and took up to ~0.2 s in
# pure Python. These compute everything shared ONCE with numpy and pick, for
# every variant, exactly the plan the one-at-a-time functions above pick
# (same candidates, same selection and tie-break order; tested against them in
# tests/unit/test_through_ball.py).
# ---------------------------------------------------------------------------
import numpy as _np


@functools.lru_cache(maxsize=64)
def _roll_tables(min_speed_mps: float, max_speed_mps: float, step_mps: float, dt_s: float, max_t_s: float,
                 params: BallPhysicsParams):
    """(speeds, D, S): launch speeds and, per speed (rows) and tick (columns),
    the distance travelled and ball speed -- _roll_profile stacked."""
    n = int((max_speed_mps - min_speed_mps) / step_mps) + 1
    speeds = [min_speed_mps + i * step_mps for i in range(n)]
    profs = [_roll_profile(round(v, 6), dt_s, max_t_s, params) for v in speeds]
    d = _np.array([[x for x, _ in p] for p in profs], dtype=float)
    s = _np.array([[y for _, y in p] for p in profs], dtype=float)
    return _np.array(speeds, dtype=float), d, s


def _n_ticks(cap_s: float, dt_s: float) -> int:
    return int(cap_s / dt_s) + 1


def _check_shared(variants: "list[ThroughBallParams]") -> ThroughBallParams:
    tb0 = variants[0]
    for tb in variants:
        if (tb.min_lead_s, tb.pitch_margin_m, tb.speed_step_mps) != (tb0.min_lead_s, tb0.pitch_margin_m, tb0.speed_step_mps):
            raise ValueError("batch variants must share min_lead_s, pitch_margin_m and speed_step_mps")
    return tb0


def plan_through_ball_to_break_batch(
    passer_pos: Vector3,
    receiver_pos: Vector3,
    receiver_vel: Vector3,
    run_dirs: "list[tuple[float, float]]",
    variants: "list[ThroughBallParams]",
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
) -> "list[Optional[ThroughBallPlan]]":
    """plan_through_ball_to_break for every variant at once (one result each)."""
    if not variants:
        return []
    tb0 = _check_shared(variants)
    lim_x = half_length_m - tb0.pitch_margin_m
    lim_y = half_width_m - tb0.pitch_margin_m
    max_cap = max(tb.max_lead_s for tb in variants)
    speeds, D, S = _roll_tables(min_speed_mps, max_speed_mps, tb0.speed_step_mps, dt_s, max_cap, ball_params)
    a, top = receiver_accel_mps2, receiver_top_speed_mps
    out: "list[Optional[ThroughBallPlan]]" = [None] * len(variants)
    for lead in sorted({tb.lead_scale for tb in variants}):
        lead_eff = max(lead, GEOM_ZERO_EPS)
        s_max = top * max_cap * max(lead, 1.0)
        n_steps = int(s_max / run_step_m + GEOM_ZERO_EPS)
        if n_steps < 1:
            continue
        s = run_step_m * _np.arange(1, n_steps + 1)
        mxs, mys, ts = [], [], []
        for ux, uy in run_dirs:
            u0 = max(0.0, min(receiver_vel.x * ux + receiver_vel.y * uy, top))
            mx = receiver_pos.x + ux * s
            my = receiver_pos.y + uy * s
            inb = _np.cumprod((_np.abs(mx) <= lim_x) & (_np.abs(my) <= lim_y)).astype(bool)  # stop at the first point outside
            # time_to_cover_s, vectorised
            if a <= GEOM_ZERO_EPS or u0 >= top:
                tr = s / max(top, GEOM_ZERO_EPS)
            else:
                s_acc = (top * top - u0 * u0) / (2.0 * a)
                tr = _np.where(s <= s_acc, (-u0 + _np.sqrt(u0 * u0 + 2.0 * a * s)) / a,
                               (top - u0) / a + (s - s_acc) / top)
            tr = _np.where(inb, tr, _np.inf)
            mxs.append(mx); mys.append(my); ts.append(tr)
        mx = _np.concatenate(mxs); my = _np.concatenate(mys)
        t_ball = _np.concatenate(ts) / lead_eff
        order = _np.arange(mx.size)
        finite = _np.isfinite(t_ball) & (t_ball <= max_cap)
        idx = _np.nonzero(finite)[0]
        if idx.size == 0:
            continue
        need = _np.hypot(mx[idx] - passer_pos.x, my[idx] - passer_pos.y)
        tick = _np.maximum(0, _np.round(t_ball[idx] / dt_s).astype(int) - 1)
        tick = _np.minimum(tick, D.shape[1] - 1)
        reach = D[:, tick] >= need[None, :]               # (speeds, points)
        has = reach[-1, :]
        lo = _np.argmax(reach, axis=0)                    # slowest speed that gets there by that tick
        jrow = D[lo, :] >= need[:, None]                  # (points, ticks)
        j = _np.argmax(jrow, axis=1)
        jok = jrow[_np.arange(idx.size), j]
        arrive = S[lo, j]
        for vi, tb in enumerate(variants):
            if tb.lead_scale != lead:
                continue
            nt = _n_ticks(tb.max_lead_s, dt_s)
            ok = (has & jok & (j < nt) & (arrive >= 0.05)
                  & (t_ball[idx] >= tb.min_lead_s) & (t_ball[idx] <= tb.max_lead_s))
            if not ok.any():
                continue
            cand = _np.nonzero(ok)[0]
            keys = (order[idx[cand]], t_ball[idx[cand]], _np.abs(arrive[cand] - tb.arrival_speed_mps))
            k = cand[_np.lexsort(keys)[0]]
            p = idx[k]
            out[vi] = ThroughBallPlan(Vector3(float(mx[p]), float(my[p]), 0.0), float(speeds[lo[k]]),
                                      float((j[k] + 1) * dt_s), float(arrive[k]))
    return out


def plan_through_ball_batch(
    passer_pos: Vector3,
    receiver_pos: Vector3,
    receiver_vel: Vector3,
    variants: "list[ThroughBallParams]",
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
) -> "list[Optional[ThroughBallPlan]]":
    """plan_through_ball (a receiver already on his run) for every variant at once."""
    if not variants:
        return []
    tb0 = _check_shared(variants)
    lim_x = half_length_m - tb0.pitch_margin_m
    lim_y = half_width_m - tb0.pitch_margin_m
    max_cap = max(tb.max_lead_s for tb in variants)
    speeds, D, S = _roll_tables(min_speed_mps, max_speed_mps, tb0.speed_step_mps, dt_s, max_cap, ball_params)
    nt_all = D.shape[1]
    rx, ry = receiver_pos.x, receiver_pos.y
    speed_r = (receiver_vel.x ** 2 + receiver_vel.y ** 2) ** 0.5
    if receiver_target is not None:
        dx, dy = receiver_target.x - rx, receiver_target.y - ry
        run_len = (dx * dx + dy * dy) ** 0.5
        ux, uy = (dx / run_len, dy / run_len) if run_len > GEOM_ZERO_EPS else (0.0, 0.0)
        past_target = speed_r > GEOM_ZERO_EPS and receiver_vel.x * dx + receiver_vel.y * dy <= 0.0
        if past_target:
            run_len = 0.0
            ux, uy = receiver_vel.x / speed_r, receiver_vel.y / speed_r
    else:
        past_target = False
        run_len = float("inf")
        ux, uy = (receiver_vel.x / speed_r, receiver_vel.y / speed_r) if speed_r > GEOM_ZERO_EPS else (0.0, 0.0)
    t_reach = run_len / speed_r if speed_r > GEOM_ZERO_EPS else 0.0
    brake = receiver_brake_mps2 if (receiver_brake_mps2 and receiver_target is not None
                                    and (receiver_sprints_through or past_target)) else None
    t = (_np.arange(nt_all) + 1) * dt_s
    if run_len == float("inf"):
        along = speed_r * t
    else:
        before = t <= t_reach
        if brake is None:
            after = _np.full_like(t, run_len)
        else:
            tb_ = _np.minimum(t - t_reach, speed_r / brake)
            after = run_len + speed_r * tb_ - 0.5 * brake * tb_ * tb_
        along = _np.where(before, speed_r * t, after)
    # Ticks after the ball has stopped never count (the scalar loop breaks
    # right after the stopping tick).
    stopped = S < 0.05
    first_stop = _np.where(stopped.any(axis=1), _np.argmax(stopped, axis=1), nt_all)  # per speed
    live = _np.arange(nt_all)[None, :] <= first_stop[:, None]
    out: "list[Optional[ThroughBallPlan]]" = [None] * len(variants)
    for lead in sorted({tb.lead_scale for tb in variants}):
        al = along * lead
        mx, my = rx + ux * al, ry + uy * al
        need = _np.hypot(mx - passer_pos.x, my - passer_pos.y)
        neg = (D - need[None, :]) < 0.0
        cross = _np.zeros_like(neg)
        cross[:, 1:] = neg[:, 1:] != neg[:, :-1]
        inb = (_np.abs(mx) <= lim_x) & (_np.abs(my) <= lim_y)
        for vi, tb in enumerate(variants):
            if tb.lead_scale != lead:
                continue
            nt = _n_ticks(tb.max_lead_s, dt_s)
            ok = cross & live & (inb & (t >= tb.min_lead_s))[None, :]
            ok[:, nt:] = False
            if not ok.any():
                continue
            diff = _np.where(ok, _np.abs(S - tb.arrival_speed_mps), _np.inf)
            flat = int(_np.argmin(diff))  # first minimum in (speed, tick) order, as the scalar loops
            vi_s, k = divmod(flat, nt_all)
            out[vi] = ThroughBallPlan(Vector3(float(mx[k]), float(my[k]), 0.0), float(speeds[vi_s]),
                                      float(t[k]), float(S[vi_s, k]))
    return out
