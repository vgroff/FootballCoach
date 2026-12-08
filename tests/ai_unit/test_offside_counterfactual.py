"""A BC label's counterfactual order execution must not change the real match's
offside bookkeeping: a counterfactual kick is a ball touch, which would
restrict (or call) players in the REAL match without the snapshot/restore of
Match.offside_state in ai/ppo/bc._counterfactual_execution."""
from __future__ import annotations

from footballcoach.ai.ppo.bc import _counterfactual_execution
from footballcoach.engine.movement import SpeedMode
from footballcoach.entities.player import PlayerState
from footballcoach.mathutils import Vector3
from footballcoach.rules_ai import StopWhenIdleAI
from footballcoach.ui.scenarios import build_2v2_scenario


class _DirectKickOrder:
    """An order whose execute() kicks the ball directly (the 'some code path
    still fired directly' branch of _counterfactual_execution)."""
    on_complete = None

    def execute(self, player, match, dt):
        player.desired_direction, player.desired_speed_mode = Vector3(1.0, 0.0, 0.0), SpeedMode.JOG
        player.kick_with_direction(match, Vector3(1.0, 0.3, 0.0).normalized(), 0.5, Vector3.zero())
        return True


def test_counterfactual_kick_leaves_offside_state_untouched():
    m = build_2v2_scenario()
    for p in m.players:
        p.ai, p.current_order = StopWhenIdleAI(), None
        p.velocity = Vector3.zero()
        p.state, p.state_timer_s = PlayerState.ACTIVE, 0.0
    a = m.player_by_id("atk_a")
    a.position, a.heading_rad = Vector3(20.0, 0.0, 0.0), 0.0
    m.player_by_id("atk_b").position = Vector3(40.0, 10.0, 0.0)          # offside position
    m.player_by_id("defender").position = Vector3(30.0, -5.0, 0.0)
    m.player_by_id("keeper").position = Vector3(m.pitch.half_length - 1.0, 0.0, 0.0)
    m.ball.position = Vector3(20.3, 0.0, m.ball.radius_m)
    m._set_possession("atk_a")
    m._sync_possessed_ball()
    before = m.offside_state.copy()
    cf = _counterfactual_execution(a, m, _DirectKickOrder())
    assert cf["kick_this_tick"] == 1.0                      # the counterfactual really kicked
    assert m.offside_state.restricted == before.restricted == set()
    assert m.offside_state.call is None
    assert m.ball.possessed_by == "atk_a"
