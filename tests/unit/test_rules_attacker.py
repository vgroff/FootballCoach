"""RulesAttackerAI (rules_ai.py): one rules AI for every attacker, on and off
the ball (agent_plans/phase2_2v2_plan.md section 3)."""
import copy
import random

import pytest

from footballcoach.engine.offside import offside_line_distance
from footballcoach.orders import GetPossessionOrder, MoveOrder, PassOrder
from footballcoach.rules_ai import RulesAttackerAI, _rules_attacker_cfg
from footballcoach.mathutils import Vector3
from footballcoach.ui.scenarios import build_2v2_scenario


def _varied_kwargs(seed: int) -> dict:
    r = random.Random(seed)
    return dict(attacker_a_dist_from_goal_m=r.uniform(16, 32), attacker_a_y_m=r.uniform(-10, 10),
                attacker_b_x_offset_m=r.uniform(-6, 6), attacker_b_y_fraction=r.uniform(0.3, 1.4),
                attacker_b_running=r.random() < 0.5, defender_dist_from_goal_m=r.uniform(5, 16),
                defender_y_m=r.uniform(-6, 6))


def test_both_attackers_get_the_rules_ai_in_rules_mode():
    m = build_2v2_scenario(attacker_ai="rules")
    assert isinstance(m.player_by_id("atk_a").ai, RulesAttackerAI)
    assert isinstance(m.player_by_id("atk_b").ai, RulesAttackerAI)
    # Scripted stays the default.
    m2 = build_2v2_scenario()
    assert not isinstance(m2.player_by_id("atk_a").ai, RulesAttackerAI)


def test_roles_swap_after_a_pass():
    """A passes, B receives: B then runs the on-ball logic, A the off-ball one.
    Played in the phase-2 2v2 viewer layout (seeded, B starts onside), all
    rules; passes are selective, so the first trial with a received pass is used."""
    from footballcoach.ui.scenarios import SCENARIOS
    d = {x.key: x for x in SCENARIOS}["phase2_2v2_viewer"]
    received = False
    for i in range(60):
        m = d.build(attacker_a="rules", attacker_b="rules", defender_ctrl="rules", keeper_ctrl="rules", seed_index=i)
        a, b = m.player_by_id("attacker"), m.player_by_id("attacker_2")
        a_ai, b_ai = getattr(a.ai, "_inner", a.ai), getattr(b.ai, "_inner", b.ai)
        passed = False
        for _ in range(300):
            m.step()
            passed = passed or a_ai.last_decision.startswith("pass->")
            if passed and m.ball.possessed_by == "attacker_2":
                received = True
                break
        if received:
            break
    assert received
    for _ in range(8):  # a couple of decision ticks
        m.step()
    if m.ball.possessed_by == "attacker_2":
        assert b_ai.last_decision in ("carry", "shoot") or b_ai.last_decision.startswith("pass->")
    assert a_ai.last_decision in ("hold", "creep", "run", "run_end", "chase", "restricted", "receive", "")


@pytest.mark.parametrize("seed", range(40))
def test_passes_are_only_played_to_an_onside_receiver(seed):
    m = build_2v2_scenario(attacker_ai="rules", **_varied_kwargs(seed))
    margin = float(_rules_attacker_cfg()["onside_margin_m"])
    for _ in range(240):
        before = {p.player_id: p.current_order for p in m.players}
        m.step()
        for p in m.players:
            o = p.current_order
            if isinstance(o, PassOrder) and o is not before.get(p.player_id):
                recv = m.player_by_id(o.target_player_id)
                d = offside_line_distance(recv, m.players, m.ball.position.x, m.pitch.half_length)
                # Judged at the decision tick; one physics tick of movement may follow.
                assert d <= -margin + 0.5
        if m.offside_state.call is not None:
            pytest.fail(f"a rules pass led to an offside call: {m.offside_state.call}")
        if m.ball.possessed_by in ("defender", "keeper"):
            break


def test_restricted_player_does_not_play_the_ball():
    m = build_2v2_scenario(attacker_ai="rules")
    b = m.player_by_id("atk_b")
    # A loose ball right next to B, B restricted (offside at a teammate's touch).
    m.ball.possessed_by = None
    m.ball.position = b.position + Vector3(1.0, 0.0, 0.0)
    m.ball.velocity = Vector3.zero()
    m.offside_state.restricted = {"atk_b"}
    b.ai.decide(b, m, 0)
    assert b.ai.last_decision == "restricted"
    assert not isinstance(b.current_order, GetPossessionOrder)
    assert isinstance(b.current_order, MoveOrder)
    # He moves back toward onside: his target is not beyond the line.
    from footballcoach.engine.offside import offside_line_x
    line = offside_line_x(m.players, b.team, m.ball.position.x, m.pitch.half_length)
    assert b.current_order.target_position.x <= line


def test_decisions_are_deterministic_and_draw_no_rng():
    """The same match state gives the same orders, and an off-ball / pass
    decision consumes no match rng (replay determinism)."""
    m = build_2v2_scenario(attacker_ai="rules")
    for _ in range(10):
        m.step()
    m2 = copy.deepcopy(m)
    for pid in ("atk_a", "atk_b"):
        p1, p2 = m.player_by_id(pid), m2.player_by_id(pid)
        state = m.rng.getstate()
        p1.ai.decide(p1, m, 10)
        p2.ai.decide(p2, m2, 10)
        assert type(p1.current_order) is type(p2.current_order)
        if hasattr(p1.current_order, "target_position"):
            assert p1.current_order.target_position == p2.current_order.target_position
        if p1.ai.last_decision != "shoot":
            assert m.rng.getstate() == state


def test_timed_support_is_onside_when_the_pass_is_played_and_breaks_after():
    # Timed mode (orders.json rules_attacker.support.mode): the runner holds
    # the line, so a rules pass never leaves him restricted (offside at the
    # touch), and right after the pass he goes for the ball (GetPossessionOrder)
    # instead of waiting for it to come close.
    from footballcoach.orders import GetPossessionOrder
    from footballcoach.ui.scenarios import SCENARIOS
    d = {x.key: x for x in SCENARIOS}["phase2_2v2_viewer"]
    passes = broke = 0
    for i in range(40):
        m = d.build(attacker_a="rules", attacker_b="rules", defender_ctrl="rules", keeper_ctrl="rules", seed_index=i)
        b = m.player_by_id("attacker_2")
        a_ai = m.player_by_id("attacker").ai
        a_ai = getattr(a_ai, "_inner", a_ai)
        had_ball, passed_at = False, None
        for t in range(300):
            m.step()
            ball = m.ball
            if (passed_at is None and had_ball and ball.possessed_by is None
                    and ball.last_touched_by_player_id == "attacker" and ball.velocity.length() > 4.0
                    and a_ai.last_decision.startswith("pass")):  # a shot may leave him beyond the line
                assert not m.offside_state.is_restricted("attacker_2")
                passes += 1
                passed_at = t
            had_ball = ball.possessed_by == "attacker"
            if passed_at is not None and t - passed_at <= 15 and isinstance(b.current_order, GetPossessionOrder):
                broke += 1
                break
    assert passes >= 3
    assert broke == passes
