"""engine/through_ball.py: the planner's meeting point / pace come from the
engine's own ball physics, and PassOrder / CarryThenPassAI use it."""
import pytest

from footballcoach.engine.ball_physics import BallPhysicsParams, step_ball
from footballcoach.engine.kicking import PassingParams
from footballcoach.engine.through_ball import ThroughBallParams, plan_through_ball
from footballcoach.entities.ball import Ball
from footballcoach.entities.pitch import Pitch
from footballcoach.mathutils import Vector3

DT = 1.0 / 30.0


def _plan(passer, recv, vel, tb=ThroughBallParams(), **kw):
    pp = PassingParams.from_config()
    pitch = Pitch.standard()
    return plan_through_ball(
        passer, recv, vel, tb, dt_s=DT, ball_params=BallPhysicsParams.from_config(),
        min_speed_mps=pp.min_speed_mps, max_speed_mps=pp.max_speed_mps,
        half_length_m=pitch.half_length, half_width_m=pitch.half_width, **kw,
    )


def test_planned_ball_reaches_the_meeting_point_at_the_planned_time():
    passer, recv, vel = Vector3(30.0, -5.0, 0.0), Vector3(28.0, 5.0, 0.0), Vector3(7.0, 0.0, 0.0)
    plan = _plan(passer, recv, vel)
    assert plan is not None
    bp = BallPhysicsParams.from_config()
    d = (plan.aim_point - passer).with_z(0.0)
    u = d * (1.0 / d.length())
    ball = Ball(position=Vector3(passer.x, passer.y, bp.ball_radius_m), velocity=u * plan.launch_speed_mps,
                radius_m=bp.ball_radius_m, mass_kg=bp.ball_mass_kg)
    for _ in range(round(plan.travel_time_s / DT)):
        step_ball(ball, DT, bp)
    assert ball.position.xy().distance_to(plan.aim_point.xy()) < 0.5
    assert ball.velocity.length() == pytest.approx(plan.arrival_speed_mps, abs=0.3)
    # The runner is there too (straight run at constant velocity).
    runner = recv + vel * plan.travel_time_s
    assert runner.xy().distance_to(plan.aim_point.xy()) < 0.5


@pytest.mark.parametrize("arrival", [3.0, 6.0, 9.0])
def test_arrival_speed_is_matched_when_reachable(arrival):
    # A 4 m/s runner: all three targets are reachable within max_lead_s.
    plan = _plan(Vector3(0.0, -5.0, 0.0), Vector3(-2.0, 5.0, 0.0), Vector3(4.0, 0.0, 0.0),
                 ThroughBallParams(arrival_speed_mps=arrival))
    assert plan is not None
    assert plan.arrival_speed_mps == pytest.approx(arrival, abs=0.6)


def test_unreachable_slow_arrival_gives_the_slowest_reachable_not_a_faster_one():
    # A 6 m/s runner: a ball arriving at 2 m/s cannot meet him within 3 s;
    # the plan is the slowest reachable arrival, never faster than for a higher target.
    p_slow = _plan(Vector3(0.0, -5.0, 0.0), Vector3(-2.0, 5.0, 0.0), Vector3(6.0, 0.0, 0.0),
                   ThroughBallParams(arrival_speed_mps=2.0))
    p_mid = _plan(Vector3(0.0, -5.0, 0.0), Vector3(-2.0, 5.0, 0.0), Vector3(6.0, 0.0, 0.0),
                  ThroughBallParams(arrival_speed_mps=6.0))
    assert p_slow is not None and p_mid is not None
    assert p_slow.arrival_speed_mps <= p_mid.arrival_speed_mps


def test_meeting_point_stays_inside_the_pitch():
    tb = ThroughBallParams(arrival_speed_mps=2.0, pitch_margin_m=2.0)
    plan = _plan(Vector3(40.0, -5.0, 0.0), Vector3(38.0, 5.0, 0.0), Vector3(9.0, 0.0, 0.0), tb)
    pitch = Pitch.standard()
    assert plan is None or abs(plan.aim_point.x) <= pitch.half_length - 2.0 + 1e-6


def test_receiver_target_stops_the_run():
    target = Vector3(10.0, 5.0, 0.0)
    plan = _plan(Vector3(0.0, -5.0, 0.0), Vector3(0.0, 5.0, 0.0), Vector3(8.0, 0.0, 0.0),
                 ThroughBallParams(arrival_speed_mps=2.0), receiver_target=target)
    assert plan is not None
    assert plan.aim_point.x <= target.x + 1e-6


def test_2v2_scenario_through_ball_reaches_b():
    from footballcoach.ui.scenarios import build_2v2_scenario
    received = 0
    for _ in range(10):
        m = build_2v2_scenario(pass_mode="through", tb_arrival_speed_mps=6.0, pass_delay_s=0.0)
        for _ in range(240):
            m.step()
            if m.ball.possessed_by == "atk_b":
                received += 1
                break
    assert received >= 8


def test_2v2_scenario_late_pass_restricts_b():
    # A carries 1 s while B sprints beyond the defender: at the pass B is in an
    # offside position, so he is restricted (called if he then touches it).
    from footballcoach.ui.scenarios import build_2v2_scenario
    restricted = 0
    for _ in range(5):
        m = build_2v2_scenario(pass_mode="through", pass_delay_s=1.0)
        for _ in range(120):
            m.step()
            if (m.ball.possessed_by is None and m.ball.last_touched_by_player_id == "atk_a"
                    and m.ball.velocity.length() > 6.0):
                restricted += "atk_b" in m.offside_state.restricted
                break
    assert restricted == 5


def test_overrun_past_the_run_end_is_predicted():
    # A runner sprinting through his target brakes there and stops v^2 / 2a
    # further on; the meeting point may lie in that overrun, never beyond it.
    target = Vector3(10.0, 5.0, 0.0)
    v, a = 8.0, 12.0
    plan = _plan(Vector3(0.0, -5.0, 0.0), Vector3(6.0, 5.0, 0.0), Vector3(v, 0.0, 0.0),
                 ThroughBallParams(arrival_speed_mps=3.0), receiver_target=target, receiver_brake_mps2=a)
    assert plan is not None
    assert plan.aim_point.x <= target.x + v * v / (2 * a) + 1e-6


def test_2v2_carry_then_through_ball_reaches_b():
    # Regression (user, 2026-12-08): with a carry delay B is near his run end
    # when the pass is played; the ball used to go behind him (planner assumed
    # he stops dead at the target, he actually overruns it while braking).
    from footballcoach.ui.scenarios import build_2v2_scenario
    received = 0
    for _ in range(10):
        m = build_2v2_scenario(pass_mode="through", pass_delay_s=0.5, tb_lead_scale=1.05, tb_arrival_speed_mps=8.0)
        for _ in range(240):
            m.step()
            if m.ball.possessed_by == "atk_b":
                received += 1
                break
    assert received >= 8


def test_receiver_past_his_target_is_planned_along_his_velocity():
    # He is moving AWAY from his target (overrunning it): the run is his
    # braking along his velocity, never back toward the target point.
    target = Vector3(10.0, 5.0, 0.0)
    plan = _plan(Vector3(0.0, -5.0, 0.0), Vector3(11.0, 5.0, 0.0), Vector3(8.0, 0.0, 0.0),
                 ThroughBallParams(arrival_speed_mps=4.0), receiver_target=target, receiver_brake_mps2=12.0,
                 receiver_sprints_through=False)
    assert plan is not None
    assert 11.0 - 0.5 <= plan.aim_point.x <= 11.0 + 8.0 * 8.0 / (2 * 12.0) + 1e-6


def test_break_plan_ball_and_runner_meet():
    # A holding runner who breaks on the pass: at the plan's travel time the
    # ball is at the meeting point, and the runner (flat acceleration from
    # his current speed along the run) gets there at travel_time * lead_scale.
    import math
    from footballcoach.engine.through_ball import plan_through_ball_to_break, time_to_cover_s
    bp = BallPhysicsParams.from_config()
    pp = PassingParams.from_config()
    passer, recv, vel = Vector3(20.0, -6.0, 0.0), Vector3(24.0, 6.0, 0.0), Vector3(0.5, 0.0, 0.0)
    tb = ThroughBallParams(arrival_speed_mps=6.0, lead_scale=1.05)
    a, top = 4.5, 8.5
    plan = plan_through_ball_to_break(passer, recv, vel, [(1.0, 0.0), (math.cos(0.3), -math.sin(0.3))], tb,
                                      receiver_accel_mps2=a, receiver_top_speed_mps=top, dt_s=DT, ball_params=bp,
                                      min_speed_mps=pp.min_speed_mps, max_speed_mps=pp.max_speed_mps,
                                      half_length_m=52.5, half_width_m=34.0)
    assert plan is not None
    d = (plan.aim_point - passer).with_z(0.0)
    ball = Ball(position=Vector3(passer.x, passer.y, bp.ball_radius_m), velocity=d * (plan.launch_speed_mps / d.length()),
                radius_m=bp.ball_radius_m, mass_kg=bp.ball_mass_kg)
    for _ in range(round(plan.travel_time_s / DT)):
        step_ball(ball, DT, bp)
    assert ball.position.xy().distance_to(plan.aim_point.xy()) < 0.6
    run = plan.aim_point - recv
    u = run * (1.0 / run.length())
    t_runner = time_to_cover_s(run.length(), vel.x * u.x + vel.y * u.y, a, top)
    assert t_runner == pytest.approx(plan.travel_time_s * tb.lead_scale, abs=0.1)


def test_time_to_cover_matches_constant_acceleration():
    from footballcoach.engine.through_ball import time_to_cover_s
    assert time_to_cover_s(8.0, 0.0, 4.0, 100.0) == pytest.approx(2.0)          # s = a t^2 / 2
    assert time_to_cover_s(10.0, 5.0, 1.0, 5.0) == pytest.approx(2.0)           # already at top speed
    t = time_to_cover_s(20.0, 0.0, 4.0, 8.0)                                     # 8 m to reach 8 m/s in 2 s, then 12 m at 8
    assert t == pytest.approx(2.0 + 12.0 / 8.0)


def _reference():
    """tests/unit/_through_ball_reference.py (the pre-vectorisation planners), by path."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("_through_ball_reference", Path(__file__).with_name("_through_ball_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rand_case(rng):
    passer = Vector3(rng.uniform(-10, 40), rng.uniform(-25, 25), 0.0)
    recv = Vector3(passer.x + rng.uniform(-8, 15), passer.y + rng.uniform(-18, 18), 0.0)
    vel = Vector3(rng.uniform(-3, 9), rng.uniform(-4, 4), 0.0)
    return passer, recv, vel


def _variants():
    out = []
    for arr in (5.0, 6.5, 8.0, 10.0):
        for lead in (0.9, 1.05, 1.2, 1.4):
            for cap in (3.0, 1.5, 0.8):
                out.append(ThroughBallParams(arrival_speed_mps=arr, lead_scale=lead, max_lead_s=cap))
    return out


def _same(p, q):
    if p is None or q is None:
        return p is None and q is None
    return (p.aim_point.xy().distance_to(q.aim_point.xy()) < 1e-6 and abs(p.launch_speed_mps - q.launch_speed_mps) < 1e-9
            and abs(p.travel_time_s - q.travel_time_s) < 1e-9 and abs(p.arrival_speed_mps - q.arrival_speed_mps) < 1e-9)


def test_break_batch_matches_the_one_at_a_time_reference():
    # The vectorised batch planner picks exactly the reference loop's plan
    # for every variant (same candidates, selection and tie-break order).
    import math
    import random
    ref_plan_through_ball_to_break = _reference().ref_plan_through_ball_to_break
    from footballcoach.engine.through_ball import plan_through_ball_to_break_batch
    bp, pp = BallPhysicsParams.from_config(), PassingParams.from_config()
    rng = random.Random(7)
    variants = _variants()
    checked = found = 0
    for _ in range(60):
        passer, recv, vel = _rand_case(rng)
        dirs = [(1.0, 0.0), (math.cos(0.4), math.sin(-0.4)), (math.cos(0.8), math.sin(0.8))]
        kw = dict(receiver_accel_mps2=rng.uniform(3, 6), receiver_top_speed_mps=rng.uniform(7, 9.5), dt_s=DT,
                  ball_params=bp, min_speed_mps=pp.min_speed_mps, max_speed_mps=pp.max_speed_mps,
                  half_length_m=52.5, half_width_m=34.0)
        batch = plan_through_ball_to_break_batch(passer, recv, vel, dirs, variants, **kw)
        for tb, got in zip(variants, batch):
            want = ref_plan_through_ball_to_break(passer, recv, vel, dirs, tb, **kw)
            assert _same(got, want), (tb, got, want)
            checked += 1
            found += want is not None
    assert found > checked // 4  # the cases are not all trivially empty


def test_run_batch_matches_the_one_at_a_time_reference():
    import random
    ref_plan_through_ball = _reference().ref_plan_through_ball
    from footballcoach.engine.through_ball import plan_through_ball_batch
    bp, pp = BallPhysicsParams.from_config(), PassingParams.from_config()
    rng = random.Random(11)
    variants = _variants()
    checked = found = 0
    for case in range(40):
        passer, recv, vel = _rand_case(rng)
        target = None if case % 3 == 0 else Vector3(recv.x + rng.uniform(-5, 20), recv.y + rng.uniform(-6, 6), 0.0)
        kw = dict(dt_s=DT, ball_params=bp, min_speed_mps=pp.min_speed_mps, max_speed_mps=pp.max_speed_mps,
                  half_length_m=52.5, half_width_m=34.0, receiver_target=target,
                  receiver_brake_mps2=rng.choice([None, 12.0]), receiver_sprints_through=rng.random() < 0.5)
        batch = plan_through_ball_batch(passer, recv, vel, variants, **kw)
        for tb, got in zip(variants, batch):
            want = ref_plan_through_ball(passer, recv, vel, tb, **kw)
            assert _same(got, want), (tb, got, want)
            checked += 1
            found += want is not None
    assert found > checked // 4
