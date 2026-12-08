"""Offside position and the offside line (engine/offside.py, Law 11)."""
from __future__ import annotations

import pytest

from footballcoach.engine.offside import (
    OffsideState,
    TOUCH_DEFLECTION,
    TOUCH_KICK,
    TOUCH_POSSESSION,
    TOUCH_SAVE,
    is_offside_position,
    offside_line_distance,
    offside_line_x,
)
from footballcoach.entities.player import Team
from footballcoach.mathutils import Vector3
from tests.conftest import make_player

HALF = 52.5


def _p(pid, team, x, y=0.0, gk=False):
    return make_player(pid, team, position=Vector3(x, y, 0), is_goalkeeper=gk)


# --- the line -------------------------------------------------------------------

def test_keeper_and_one_defender_the_defender_sets_the_line():
    keeper = _p("gk", Team.RIGHT, 50.0, gk=True)
    defender = _p("d", Team.RIGHT, 20.0)
    attacker = _p("a", Team.LEFT, 0.0)
    assert offside_line_x([keeper, defender, attacker], Team.LEFT, ball_x=0.0, half_length=HALF) == 20.0


def test_the_keeper_counts_as_a_defender():
    # Keeper OUT of his goal, ahead of the defender: the keeper is then the
    # second-last opponent and the defender (deepest) is the last.
    keeper = _p("gk", Team.RIGHT, 25.0, gk=True)
    defender = _p("d", Team.RIGHT, 40.0)
    assert offside_line_x([keeper, defender], Team.LEFT, 0.0, HALF) == 25.0


def test_right_team_attacks_minus_x():
    keeper = _p("gk", Team.LEFT, -50.0, gk=True)
    defender = _p("d", Team.LEFT, -20.0)
    assert offside_line_x([keeper, defender], Team.RIGHT, 0.0, HALF) == -20.0


def test_ball_beyond_the_defenders_is_the_line():
    keeper = _p("gk", Team.RIGHT, 50.0, gk=True)
    defender = _p("d", Team.RIGHT, 20.0)
    assert offside_line_x([keeper, defender], Team.LEFT, ball_x=30.0, half_length=HALF) == 30.0


def test_line_never_behind_halfway():
    keeper = _p("gk", Team.RIGHT, 50.0, gk=True)
    defender = _p("d", Team.RIGHT, -10.0)     # defender in the attackers' half
    assert offside_line_x([keeper, defender], Team.LEFT, ball_x=-20.0, half_length=HALF) == 0.0


def test_one_opponent_sets_the_line_none_means_goal_line():
    assert offside_line_x([_p("d", Team.RIGHT, 15.0)], Team.LEFT, 0.0, HALF) == 15.0
    assert offside_line_x([], Team.LEFT, 0.0, HALF) == HALF


# --- position -------------------------------------------------------------------

def _two_defenders():
    return [_p("gk", Team.RIGHT, 50.0, gk=True), _p("d", Team.RIGHT, 20.0)]


def test_beyond_second_last_defender_is_offside():
    a = _p("a", Team.LEFT, 25.0)
    assert is_offside_position(a, _two_defenders() + [a], ball_x=0.0, half_length=HALF)


def test_level_is_onside():
    a = _p("a", Team.LEFT, 20.0, y=10.0)
    assert not is_offside_position(a, _two_defenders() + [a], 0.0, HALF)
    assert offside_line_distance(a, _two_defenders() + [a], 0.0, HALF) == 0.0


def test_own_half_is_never_offside():
    defs = [_p("gk", Team.RIGHT, 50.0, gk=True), _p("d", Team.RIGHT, -30.0)]
    a = _p("a", Team.LEFT, -5.0)      # beyond the defender, but in his own half
    assert not is_offside_position(a, defs + [a], ball_x=-40.0, half_length=HALF)


def test_behind_the_ball_is_onside():
    a = _p("a", Team.LEFT, 25.0)
    assert not is_offside_position(a, _two_defenders() + [a], ball_x=30.0, half_length=HALF)


def test_distance_is_signed_along_the_attacking_direction():
    a = _p("a", Team.LEFT, 23.0)
    assert offside_line_distance(a, _two_defenders() + [a], 0.0, HALF) == pytest.approx(3.0)
    b = _p("b", Team.LEFT, 12.0)
    assert offside_line_distance(b, _two_defenders() + [b], 0.0, HALF) == pytest.approx(-8.0)
    # Right team: line at -20 attacking -x; a player at -26 is 6 m beyond it.
    defs = [_p("gk", Team.LEFT, -50.0, gk=True), _p("d", Team.LEFT, -20.0)]
    r = _p("r", Team.RIGHT, -26.0)
    assert offside_line_distance(r, defs + [r], 0.0, HALF) == pytest.approx(6.0)


# --- restriction state machine ---------------------------------------------------

def _scene():
    passer = _p("a", Team.LEFT, 10.0)
    runner = _p("b", Team.LEFT, 25.0)       # beyond the defender at 20
    keeper = _p("gk", Team.RIGHT, 50.0, gk=True)
    defender = _p("d", Team.RIGHT, 20.0)
    return passer, runner, keeper, defender, [passer, runner, keeper, defender]


def _touch(state, who, kind, players, ball_x=None):
    bx = who.position.x if ball_x is None else ball_x
    return state.on_touch(who, kind, players, Vector3(bx, 0, 0), HALF, tick_index=7, time_s=1.0)


def test_teammate_kick_restricts_players_in_offside_position():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    assert _touch(st, passer, TOUCH_KICK, players) is None
    assert st.restricted == {"b"}


def test_own_touch_never_makes_him_offside():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, runner, TOUCH_KICK, players)          # the runner kicks it himself
    assert "b" not in st.restricted
    assert _touch(st, runner, TOUCH_POSSESSION, players) is None


def test_restricted_player_touching_is_called():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_KICK, players)
    call = _touch(st, runner, TOUCH_POSSESSION, players)
    assert call is not None and call.player_id == "b" and call.team == Team.LEFT
    assert st.call == call and st.restricted == set()


def test_running_back_onside_does_not_clear_until_the_next_teammate_touch():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_KICK, players)
    runner.position = Vector3(15.0, 0, 0)            # now onside, but judged at the kick
    assert st.is_restricted("b")
    _touch(st, passer, TOUCH_KICK, players)          # re-judged at the next teammate touch
    assert not st.is_restricted("b")


def test_deliberate_opponent_play_clears_restriction():
    for kind in (TOUCH_POSSESSION, TOUCH_KICK):
        passer, runner, _, defender, players = _scene()
        st = OffsideState()
        _touch(st, passer, TOUCH_KICK, players)
        _touch(st, defender, kind, players)
        assert st.restricted == set(), kind


def test_deflection_or_save_by_opponent_does_not_clear():
    for kind in (TOUCH_DEFLECTION, TOUCH_SAVE):
        passer, runner, keeper, defender, players = _scene()
        st = OffsideState()
        _touch(st, passer, TOUCH_KICK, players)
        _touch(st, keeper if kind == TOUCH_SAVE else defender, kind, players)
        assert st.restricted == {"b"}, kind


def test_teammate_deflection_is_a_judging_touch():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_DEFLECTION, players)
    assert st.restricted == {"b"}


def test_teammate_possession_is_not_a_judging_touch():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_POSSESSION, players)
    assert st.restricted == set()


def test_restricted_player_deflection_is_called():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_KICK, players)
    assert _touch(st, runner, TOUCH_DEFLECTION, players) is not None


def test_first_call_is_kept():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_KICK, players)
    first = _touch(st, runner, TOUCH_POSSESSION, players)
    _touch(st, runner, TOUCH_KICK, players)          # play goes on (no restart) ...
    _touch(st, passer, TOUCH_KICK, players)          # passer at 10, runner at 25 again restricted
    second = _touch(st, runner, TOUCH_POSSESSION, players)
    assert second is not None and st.call == first


def test_copy_is_independent():
    passer, runner, _, _, players = _scene()
    st = OffsideState()
    _touch(st, passer, TOUCH_KICK, players)
    snap = st.copy()
    _touch(st, runner, TOUCH_POSSESSION, players)
    assert snap.restricted == {"b"} and snap.call is None


def test_unknown_touch_kind_raises():
    passer, _, _, _, players = _scene()
    with pytest.raises(ValueError):
        _touch(OffsideState(), passer, "header", players)
