"""Per-player positional shaping potentials (ai/env/positional_shaping.py) and
their RoleScenarioEnv wiring (reward.<phase>.shaping.player)."""
from __future__ import annotations

import pytest

from footballcoach.ai.curriculum.envs import build_role_env
from footballcoach.ai.curriculum.phases import PHASES_BY_ID
from footballcoach.ai.env.positional_shaping import (TERMS, PositionalShapingConfig, huber, player_potentials,
                                                     player_shaping_config, possession_team)
from footballcoach.engine.offside import offside_line_distance
from footballcoach.entities.player import Team
from footballcoach.mathutils import Vector3
from footballcoach.ui.scenarios import build_1v2_scenario

PHASE3 = PHASES_BY_ID[3]
ALL = PositionalShapingConfig(offside_per_m=0.01, behind_per_m=0.01, crowd_coef=0.1, mark_per_m=0.01,
                              goalside_per_m=0.01)


@pytest.fixture
def m():
    """3v3 (LEFT attacks +x, attacker on the ball) with everyone placed by hand."""
    m = build_1v2_scenario(seed=1, second_attacker_prob=1.0, second_defender_prob=1.0, attacking_keeper_prob=1.0,
                           no_keeper_prob=0.0)
    place = {"attacker": (0.0, 0.0), "attacker_2": (5.0, 15.0), "defender": (10.0, 0.0),
             "defender_2": (12.0, 15.0), "keeper": (50.0, 0.0), "keeper_att": (-50.0, 0.0)}
    for pid, (x, y) in place.items():
        p = m.player_by_id(pid)
        p.position = Vector3(x, y, 0.0)
    _hold(m, "attacker")
    return m


def _hold(m, pid):
    m.ball.possessed_by = pid
    m.ball.last_touched_by_player_id = pid
    m.ball.position = Vector3(m.player_by_id(pid).position.x, m.player_by_id(pid).position.y, m.ball.radius_m)


def _at(m, pid, x, y):
    m.player_by_id(pid).position = Vector3(x, y, 0.0)


def _phi(m, cfg=ALL):
    return player_potentials(m, cfg)


# ----- pieces ------------------------------------------------------------------------

def test_huber_is_quadratic_then_linear_and_continuous():
    assert huber(-3.0, 2.0) == 0.0
    assert huber(1.0, 2.0) == pytest.approx(0.25)
    assert huber(2.0, 2.0) == pytest.approx(1.0)
    assert huber(2.0 + 1e-9, 2.0) == pytest.approx(1.0)
    assert huber(10.0, 2.0) - huber(9.0, 2.0) == pytest.approx(1.0)


def test_possession_team_is_holder_then_last_toucher_then_none(m):
    assert possession_team(m) == m.player_by_id("attacker").team
    m.ball.possessed_by = None
    m.ball.last_touched_by_player_id = "defender"
    assert possession_team(m) == m.player_by_id("defender").team
    m.ball.last_touched_by_player_id = None
    assert possession_team(m) is None
    assert all(v == 0.0 for terms in _phi(m).values() for v in terms.values())


def test_only_outfield_players_get_potentials_and_the_holder_no_attack_terms(m):
    phi = _phi(m)
    assert set(phi) == {"attacker", "attacker_2", "defender", "defender_2"}
    assert phi["attacker"]["offside"] == phi["attacker"]["behind"] == phi["attacker"]["crowd"] == 0.0


def test_unknown_key_raises_and_all_zero_config_is_off():
    with pytest.raises(ValueError):
        PositionalShapingConfig.from_dict({"offside_per_metre": 1.0})
    assert player_shaping_config({}, {}) is None
    assert player_shaping_config({"shaping": {"player": {"offside_per_m": 0.0}}}, {}) is None
    assert player_shaping_config({"shaping": {"player": {"offside_per_m": 0.01, "scale": 0.0}}}, {}) is None
    cfg = player_shaping_config({"shaping": {"player": {"offside_per_m": 0.01, "_comment": "x"}}}, {"gamma": 0.97})
    assert cfg.gamma == 0.97 and cfg.offside_per_m == 0.01


# ----- attacking-side terms ----------------------------------------------------------

def test_offside_term_is_zero_onside_and_uses_the_engine_offside_distance(m):
    p = m.player_by_id("attacker_2")
    assert offside_line_distance(p, m.players, m.ball.position.x, m.pitch.half_length) < 0
    assert _phi(m)["attacker_2"]["offside"] == 0.0
    _at(m, "attacker_2", 20.0, 15.0)        # beyond the second-last opponent (defender_2 at 12)
    d = offside_line_distance(p, m.players, m.ball.position.x, m.pitch.half_length)
    assert d == pytest.approx(8.0)
    assert _phi(m)["attacker_2"]["offside"] == pytest.approx(-0.01 * huber(d, ALL.offside_huber_m))


def test_behind_term_has_a_free_band_then_grows(m):
    _hold(m, "attacker")
    _at(m, "attacker", 20.0, 0.0)
    _hold(m, "attacker")
    vals = []
    for depth in (0.0, ALL.behind_free_m, ALL.behind_free_m + 3.0, ALL.behind_free_m + 20.0):
        _at(m, "attacker_2", 20.0 - depth, 15.0)
        vals.append(_phi(m)["attacker_2"]["behind"])
    assert vals[0] == vals[1] == 0.0
    assert 0.0 > vals[2] > vals[3]
    assert vals[3] == pytest.approx(-0.01 * huber(20.0, ALL.behind_huber_m))


def test_crowd_term_counts_outfield_opponents_only(m):
    _at(m, "attacker_2", 11.0, 1.0)         # ~1.4 m from the defender at (10, 0)
    assert _phi(m)["attacker_2"]["crowd"] < 0.0
    _at(m, "attacker_2", 48.0, 1.0)         # next to the keeper only
    _at(m, "defender", -20.0, 0.0)
    _at(m, "defender_2", -20.0, 20.0)
    assert _phi(m)["attacker_2"]["crowd"] == 0.0


# ----- defending-side terms ----------------------------------------------------------

def test_marking_is_one_to_one_even_when_both_defenders_are_near_one_attacker(m):
    _at(m, "defender", 1.0, 0.0)
    _at(m, "defender_2", 1.0, 2.0)          # both by the carrier; attacker_2 at (5, 15) is free
    phi = _phi(m)
    # Best one-to-one: defender (1 m, inside the free radius) takes the carrier, defender_2 takes
    # attacker_2; the team cost is shared equally.
    d2 = ((5.0 - 1.0) ** 2 + (15.0 - 2.0) ** 2) ** 0.5
    team = -0.01 * huber(d2 - ALL.mark_free_m, ALL.mark_huber_m)
    assert phi["defender"]["mark"] == pytest.approx(team / 2)
    assert phi["defender_2"]["mark"] == pytest.approx(team / 2)


def test_marking_potential_is_continuous_where_the_best_assignment_flips(m):
    # Two attackers 20 m apart, defender_2 parked on attacker_2; slide the defender across the
    # midpoint between them: the assignment flips there, the potential must not jump.
    _at(m, "attacker", 0.0, 0.0); _hold(m, "attacker")
    _at(m, "attacker_2", 0.0, 20.0)
    _at(m, "defender_2", 0.0, 14.0)        # 6 m from attacker_2, 14 m from the carrier
    # The best assignment flips where d(defender, carrier) - d(defender, attacker_2) = 8 m, i.e.
    # near y = 14.55 on x = 5: there "distance to MY man" would jump by 8 m.
    flips = []
    vals = []
    for k in range(201):
        _at(m, "defender", 5.0, 14.0 + k * 0.005)
        p = m.player_by_id("defender").position.xy()
        flips.append(p.distance_to(m.player_by_id("attacker").position.xy())
                     - p.distance_to(m.player_by_id("attacker_2").position.xy()) > 8.0)
        vals.append(_phi(m)["defender"]["mark"])
    assert not flips[0] and flips[-1]       # the sweep does cross the flip
    assert max(abs(a - b) for a, b in zip(vals, vals[1:])) < 1e-3


def test_goalside_term_fires_only_when_the_man_is_nearer_our_goal(m):
    # The defending team (RIGHT) defends the +x goal: a man at larger x than his marker is past him.
    cfg = PositionalShapingConfig(goalside_per_m=0.01)
    assert m.player_by_id("defender").team == Team.RIGHT
    assert all(_phi(m, cfg)[p]["goalside"] == 0.0 for p in ("defender", "defender_2"))   # both goal-side
    _at(m, "defender", -3.0, 0.0)      # the carrier at x=0 is now 3 m past him
    _at(m, "defender_2", 40.0, 15.0)   # attacker_2 at x=5: well goal-side
    assert _phi(m, cfg)["defender"]["goalside"] == pytest.approx(-0.01 * 3.0 / 2)


def test_roles_follow_possession_not_the_starting_side(m):
    _hold(m, "defender")
    phi = _phi(m)
    assert phi["attacker"]["mark"] < 0.0 or phi["attacker_2"]["mark"] < 0.0
    assert all(phi[p]["mark"] == 0.0 for p in ("defender", "defender_2"))


def test_scale_multiplies_every_term(m):
    _at(m, "attacker_2", 20.0, 15.0)
    a = _phi(m)
    b = _phi(m, PositionalShapingConfig(**{**ALL.__dict__, "scale": 0.5}))
    for pid in a:
        for t in TERMS:
            assert b[pid][t] == pytest.approx(0.5 * a[pid][t])


# ----- env wiring -----------------------------------------------------------------------

def _rules_env(cfg):
    env = build_role_env(PHASE3, controller_weights={r: {"rules": 1} for r in set(PHASE3.roles.values())})
    env._player_shaping = cfg
    return env


def test_env_shaping_telescopes_per_player_with_gamma_one():
    cfg = PositionalShapingConfig(**{**ALL.__dict__, "gamma": 1.0})
    env = _rules_env(cfg)
    for seed in range(4):
        env.reset(seed=seed)
        # Paid to a defender (the default trainee is the carrier, whose potential is 0 on the ball).
        env.trainee_player_id = pid = "defender"
        phi0 = sum(env._pos_phi_prev.get(pid, {}).values())
        assert phi0 < 0.0
        total, done = 0.0, False
        while not done:
            _, _, done, _ = env.step()
            total += env.last_reward_components.get("pos_shaping", 0.0)
        assert total == pytest.approx(-phi0, abs=1e-9)


def test_env_shaping_step_is_gamma_phi_next_minus_phi():
    cfg = PositionalShapingConfig(**{**ALL.__dict__, "gamma": 0.9})
    env = _rules_env(cfg)
    env.reset(seed=2)
    env.trainee_player_id = pid = "defender"
    prev = dict(env._pos_phi_prev[pid])
    _, _, done, _ = env.step()
    assert not done
    nxt = env._pos_phi_prev[pid]
    comps = env.last_reward_components
    assert any(v != 0.0 for v in prev.values())
    for t in TERMS:
        assert comps[f"pos_{t}"] == pytest.approx(0.9 * nxt[t] - prev[t])
    assert comps["pos_shaping"] == pytest.approx(sum(0.9 * nxt[t] - prev[t] for t in TERMS))


def test_off_by_default_leaves_rewards_untouched():
    env = build_role_env(PHASE3, controller_weights={r: {"rules": 1} for r in set(PHASE3.roles.values())})
    if env._player_shaping is not None:
        pytest.skip("shaping.player is switched on in the live config")
    env.reset(seed=0)
    env.step()
    assert not any(k.startswith("pos_") for k in env.last_reward_components)
