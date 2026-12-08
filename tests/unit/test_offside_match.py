"""Offside wired into Match: every ball touch goes through Match._on_ball_touched
(kicks, possession gains, deflections), restrictions and calls live on
Match.offside_state, and the trial ends with the "offside" outcome."""
from __future__ import annotations

import pytest

from footballcoach.ai.env.outcome import (
    ATTACK_DEFENCE_OUTCOME_KEYS,
    ATTACK_DEFENCE_TERMINAL_RAW_OUTCOMES,
    RAW_OUTCOME_KEYS,
    classify_attack_defence_outcome,
    detect_trial_outcome,
)
from footballcoach.engine.offside import OffsideCall, TOUCH_DEFLECTION
from footballcoach.entities.player import PlayerState, Team
from footballcoach.mathutils import Vector3
from footballcoach.rules_ai import StopWhenIdleAI
from footballcoach.ui.scenarios import build_2v2_scenario


def _setup(runner_x: float = 40.0, defender_x: float = 30.0):
    """atk_a (LEFT, attacks +x) on the ball at x=20; atk_b at runner_x;
    the defender at defender_x, the keeper on his line."""
    m = build_2v2_scenario()
    for p in m.players:
        p.ai, p.current_order = StopWhenIdleAI(), None
        p.velocity = Vector3.zero()
        p.state, p.state_timer_s = PlayerState.ACTIVE, 0.0
    a, b = m.player_by_id("atk_a"), m.player_by_id("atk_b")
    d, k = m.player_by_id("defender"), m.player_by_id("keeper")
    a.position = Vector3(20.0, 0.0, 0.0)
    b.position = Vector3(runner_x, 10.0, 0.0)
    d.position = Vector3(defender_x, -5.0, 0.0)
    k.position = Vector3(m.pitch.half_length - 1.0, 0.0, 0.0)
    a.heading_rad = 0.0
    m.ball.position = Vector3(20.3, 0.0, m.ball.radius_m)
    m._set_possession("atk_a")
    m._sync_possessed_ball()
    return m, a, b, d, k


def _pass_forward(m, a):
    a.kick_with_direction(m, Vector3(1.0, 0.3, 0.0).normalized(), 0.5, Vector3.zero())
    assert m.ball.possessed_by is None     # it really kicked


def _detect(m):
    return detect_trial_outcome(
        m, initial_scoreboard=(m.scoreboard.left_goals, m.scoreboard.right_goals),
        initial_carrier_id="atk_a", ball_released=True, box_possession_terminal=False,
        trial_tick=1, timeout_ticks=10**6,
    )[0]


def test_a_kick_restricts_a_teammate_in_offside_position():
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    assert m.offside_state.restricted == {"atk_b"}


def test_a_kick_does_not_restrict_an_onside_teammate():
    m, a, b, d, k = _setup(runner_x=28.0)
    _pass_forward(m, a)
    assert m.offside_state.restricted == set()


def test_restricted_receiver_is_called_and_the_trial_ends_offside():
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    b.position = Vector3(25.0, 10.0, 0.0)          # back onside: does not matter
    m._set_possession("atk_b")
    call = m.offside_state.call
    assert isinstance(call, OffsideCall) and call.player_id == "atk_b" and call.team == Team.LEFT
    assert _detect(m) == "offside"
    assert classify_attack_defence_outcome("offside", m, attacking_team=Team.LEFT) == "offside"


def test_offside_is_checked_before_a_goal():
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    m._set_possession("atk_b")
    m.scoreboard.record_goal_against(Team.RIGHT)
    assert _detect(m) == "offside"


def test_defender_winning_the_ball_clears_the_restriction():
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    m._set_possession("defender")
    assert m.offside_state.restricted == set()
    m._set_possession("atk_b")                     # later reception: no call
    assert m.offside_state.call is None


def test_a_deflection_off_the_defender_does_not_clear_it():
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    m._on_ball_touched(d, TOUCH_DEFLECTION)
    assert m.offside_state.restricted == {"atk_b"}


def test_the_ball_block_on_an_inactive_player_is_routed_as_a_touch():
    """A loose ball crossing into an inactive player's cylinder this tick is a
    deflection touch (Match.step -> resolve_ball_block_by_inactive_players)."""
    m, a, b, d, k = _setup(runner_x=40.0)
    _pass_forward(m, a)
    touches = []
    orig = m._on_ball_touched
    m._on_ball_touched = lambda p, kind: (touches.append((p.player_id, kind)), orig(p, kind))[1]
    d.state, d.state_timer_s = PlayerState.INACTIVE_TACKLED, 5.0
    d.position = Vector3(m.ball.position.x + 0.9, m.ball.position.y, 0.0)
    m.ball.velocity = Vector3(25.0, 0.0, 0.0)
    m.step()
    assert ("defender", TOUCH_DEFLECTION) in touches
    assert m.offside_state.restricted == {"atk_b"}     # an opponent's deflection keeps it


def test_offside_disabled_never_restricts_or_calls():
    m, a, b, d, k = _setup(runner_x=40.0)
    m.offside_enabled = False
    _pass_forward(m, a)
    m._set_possession("atk_b")
    assert m.offside_state.restricted == set() and m.offside_state.call is None
    assert _detect(m) != "offside"


def test_a_call_against_the_defence_is_not_an_attack_defence_outcome():
    m, a, b, d, k = _setup()
    m.offside_state.call = OffsideCall("defender", Team.RIGHT, 0, 0.0, "possession")
    with pytest.raises(ValueError):
        classify_attack_defence_outcome("offside", m, attacking_team=Team.LEFT)


def test_offside_is_in_every_outcome_vocabulary():
    assert "offside" in RAW_OUTCOME_KEYS
    assert "offside" in ATTACK_DEFENCE_OUTCOME_KEYS
    assert "offside" in ATTACK_DEFENCE_TERMINAL_RAW_OUTCOMES


def test_phase1_never_produces_offside():
    """No teammate in phase 1: a whole seeded rules-vs-rules episode leaves
    offside_state empty."""
    from footballcoach.ai.curriculum.envs import build_env
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    env = build_env(PHASES_BY_ID[1])
    from footballcoach.rules_ai import Phase1RulesAI
    env.reset(seed=3)
    m = env._loop.match
    touches = []
    orig = m._on_ball_touched
    m._on_ball_touched = lambda p, kind: (touches.append(kind), orig(p, kind))[1]
    for p in m.players:                            # rules vs rules
        p.ai = Phase1RulesAI()
    for _ in range(600):
        m.step()
        assert m.offside_state.restricted == set() and m.offside_state.call is None
    assert touches                                 # the hook really ran (pickups / kicks)
