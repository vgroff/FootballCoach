"""Phase 3, the 3v3 play-out (agent_plans/phase3_3v3_plan.md step 3): trial
detection with turnovers playing on, the team-view outcome classifier,
zero-sum team rewards and shaping, and the task-id column copy."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from footballcoach.ai.config import load_ai_config
from footballcoach.ai.curriculum.envs import (build_env, build_role_env, phase_reward_table, team_reward_table,
                                              ui_task_phase)
from footballcoach.ai.curriculum.phases import PHASES_BY_ID
from footballcoach.ai.env.outcome import PLAYOUT_OUTCOME_KEYS, classify_playout_outcome, detect_trial_outcome
from footballcoach.ai.env.role_env import RoleScenarioEnv
from footballcoach.engine.offside import OffsideCall
from footballcoach.entities.player import Team
from footballcoach.mathutils import Vector3
from footballcoach.ui.scenarios import build_1v2_scenario

PHASE3 = PHASES_BY_ID[3]
ROLES = sorted(set(PHASE3.roles.values()))
ALL_RULES = {r: {"rules": 1} for r in ROLES}


@pytest.fixture
def m():
    return build_1v2_scenario(seed=1, second_attacker_prob=1.0, second_defender_prob=1.0, attacking_keeper_prob=1.0,
                              no_keeper_prob=0.0)


def _classify(m, raw, prev=None):
    return classify_playout_outcome(raw, m, attacking_team=Team.LEFT, previous_possessor_id=prev)


def _hold(m, pid):
    m.ball.possessed_by = pid
    m.ball.last_touched_by_player_id = pid


def _loose_out(m, x, y, toucher):
    m.ball.possessed_by = None
    m.ball.last_touched_by_player_id = toucher
    m.ball.position = Vector3(x, y, m.ball.radius_m)


# ----- the scenario ---------------------------------------------------------------

def test_all_six_players_with_their_phase3_roles(m):
    assert {p.player_id for p in m.players} == set(PHASE3.roles)
    teams = {p.player_id: p.team for p in m.players}
    for pid, role in PHASE3.roles.items():
        assert (teams[pid] == Team.LEFT) == (role in PHASE3.attack_roles), pid


def test_phase3_is_buildable_and_its_scenario_maps_to_task_3():
    assert isinstance(build_env(PHASE3), RoleScenarioEnv)
    assert ui_task_phase("3v3_playout") == 3


# ----- classifier -----------------------------------------------------------------

@pytest.mark.parametrize("left,right,expected", [(1, 0, "goal"), (0, 1, "conceded")])
def test_goal_is_split_by_the_scoring_side(m, left, right, expected):
    m.scoreboard.left_goals, m.scoreboard.right_goals = left, right
    assert _classify(m, "goal") == expected


def test_goal_with_a_level_scoreboard_raises(m):
    with pytest.raises(ValueError):
        _classify(m, "goal")


@pytest.mark.parametrize("keeper,prev,expected", [
    ("keeper", "attacker", "saved"),
    ("keeper", "attacker_2", "saved"),
    ("keeper", "defender", "def_keeper_back"),
    ("keeper", None, "def_keeper_back"),
    ("keeper_att", "defender_2", "att_keeper_save"),
    ("keeper_att", "attacker", "att_keeper_back"),
])
def test_keeper_hold_is_split_by_keeper_and_previous_possessor(m, keeper, prev, expected):
    _hold(m, keeper)
    assert _classify(m, "keeper_hold", prev) == expected


def test_keeper_hold_by_an_outfield_player_raises(m):
    _hold(m, "defender")
    with pytest.raises(ValueError):
        _classify(m, "keeper_hold", "attacker")


@pytest.mark.parametrize("x,y,toucher,expected", [
    (60.0, 0.0, "attacker", "shot_off_target"),       # over the line LEFT attacks
    (10.0, 40.0, "attacker_2", "attacker_out"),       # touchline
    (-60.0, 0.0, "attacker", "attacker_out"),         # over its own goal line
    (-60.0, 0.0, "defender", "def_shot_off_target"),  # over the line RIGHT attacks
    (60.0, 0.0, "defender_2", "defender_out"),        # over its own goal line
    (0.0, -40.0, "keeper", "defender_out"),
])
def test_ball_out_is_charged_to_the_last_possessors_team(m, x, y, toucher, expected):
    _loose_out(m, x, y, toucher)
    assert _classify(m, "miss") == expected


def test_carried_over_the_goal_line_is_out_not_a_shot(m):
    _hold(m, "attacker")
    m.ball.position = Vector3(60.0, 0.0, m.ball.radius_m)
    assert _classify(m, "miss") == "attacker_out"


@pytest.mark.parametrize("team,expected", [(Team.LEFT, "offside"), (Team.RIGHT, "def_offside")])
def test_offside_is_split_by_the_called_players_team(m, team, expected):
    pid = "attacker_2" if team == Team.LEFT else "defender"
    m.offside_state.call = OffsideCall(player_id=pid, team=team, tick_index=1, time_s=0.04, touch_kind="possession")
    assert _classify(m, "offside") == expected


def test_timeout_passes_through_and_unknown_raw_outcomes_raise(m):
    assert _classify(m, "timeout") == "timeout"
    for raw in ("dispossessed", "saved", "received"):
        with pytest.raises(ValueError):
            _classify(m, raw)


def test_every_classifier_outcome_is_a_vocabulary_key():
    assert set(PLAYOUT_OUTCOME_KEYS) == {
        "goal", "conceded", "saved", "def_keeper_back", "att_keeper_save", "att_keeper_back", "shot_off_target",
        "attacker_out", "def_shot_off_target", "defender_out", "offside", "def_offside", "timeout"}


# ----- trial detection ------------------------------------------------------------

def _detect(m, playout, released=True):
    return detect_trial_outcome(m, initial_scoreboard=(0, 0), initial_carrier_id="attacker", ball_released=released,
                                box_possession_terminal=False, trial_tick=1, timeout_ticks=10**9,
                                playout=playout)[0]


@pytest.mark.parametrize("holder", ["defender", "defender_2", "attacker_2"])
def test_playout_plays_on_through_outfield_possession_changes(m, holder):
    _hold(m, holder)
    assert _detect(m, playout=True) is None


def test_the_attack_defence_trial_still_ends_on_a_turnover(m):
    _hold(m, "defender")
    assert _detect(m, playout=False) == "dispossessed"


@pytest.mark.parametrize("keeper", ["keeper", "keeper_att"])
def test_playout_ends_when_either_keeper_holds(m, keeper):
    _hold(m, keeper)
    assert _detect(m, playout=True) == "keeper_hold"
    assert _detect(m, playout=True, released=False) is None


# ----- rewards --------------------------------------------------------------------

def test_team_table_is_zero_sum_by_side():
    table = team_reward_table(PHASE3, {"goal": 4.0, "conceded": -4.0})
    for role in ROLES:
        sign = 1.0 if role in PHASE3.attack_roles else -1.0
        assert table[role] == {"goal": 4.0 * sign, "conceded": -4.0 * sign}


def test_reward_section_needs_exactly_one_table_kind():
    with pytest.raises(ValueError):
        phase_reward_table(PHASE3, {})
    with pytest.raises(ValueError):
        phase_reward_table(PHASE3, {"terminal": {}, "team_terminal": {}})


def test_configured_phase3_table_covers_the_vocabulary():
    team = load_ai_config()["reward"]["phase3"]["team_terminal"]
    assert set(team) == set(PLAYOUT_OUTCOME_KEYS)
    assert team["goal"] == -team["conceded"]


def _rules_env(**shaping):
    env = build_role_env(PHASE3, controller_weights=ALL_RULES)
    if shaping:
        env._possession_per_s = shaping.get("possession_per_s", 0.0)
        env._progress_coef = shaping.get("progress_coef", 0.0)
        env._progress_gamma = shaping.get("gamma", 1.0)
    return env


def test_rules_playthrough_ends_on_playout_outcomes_and_pays_both_sides_opposite():
    env = _rules_env()
    seen = set()
    for seed in range(12):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, done, info = env.step()
        seen.add(info.trial_outcome)
        assert info.trial_outcome in PLAYOUT_OUTCOME_KEYS
        by_player = env.episode_rewards_by_player(info.trial_outcome)
        att = {v for pid, v in by_player.items() if env.roles[pid] in PHASE3.attack_roles}
        dfn = {v for pid, v in by_player.items() if env.roles[pid] not in PHASE3.attack_roles}
        assert len(att) == 1 and dfn == {-next(iter(att))}
    assert "goal" in seen


def test_progress_potential_telescopes_with_gamma_one():
    env = _rules_env(progress_coef=0.2, gamma=1.0)
    for seed in range(4):
        env.reset(seed=seed)
        phi0 = env._phi_prev
        assert phi0 != 0.0
        total, done = 0.0, False
        while not done:
            _, _, done, _ = env.step()
            total += env.last_reward_components["team_progress"] * (
                1.0 if env.roles[env.trainee_player_id] in PHASE3.attack_roles else -1.0)
        assert total == pytest.approx(-phi0, abs=1e-9)


def test_possession_shaping_pays_the_team_that_last_possessed():
    env = _rules_env(possession_per_s=0.5)
    env.reset(seed=3)
    _, _, done, _ = env.step()
    comps = env.last_reward_components
    # The attackers hold the ball at kick-off: the trainee (first rules player in
    # role order: the attacker) gets +c*dt for every tick of the decision.
    assert comps["team_possession"] == pytest.approx(0.5 * env._dt_s * env._ticks_per_decision)


# ----- task-id column copy --------------------------------------------------------

def test_copy_task_id_column_makes_the_new_phase_read_like_the_old():
    from footballcoach.ai.obs.schema import GlobalFeatures
    from footballcoach.ai.ppo.new_phase_inputs import GLOBAL_INPUT_LAYERS, _layers, _networks, copy_task_id_column
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    names = [f.name for f in dataclasses.fields(GlobalFeatures)]
    c2, c3 = names.index("task_id_1"), names.index("task_id_2")
    before = {(n, l): w.detach().clone() for n, net in _networks(trainer).items() for l, w in _layers(net, GLOBAL_INPUT_LAYERS)}
    report = copy_task_id_column(trainer, src_phase=2, dst_phase=3)
    assert report
    for n, net in _networks(trainer).items():
        for l, w in _layers(net, GLOBAL_INPUT_LAYERS):
            old = before[(n, l)]
            assert torch.equal(w[:, c3], old[:, c2])
            keep = [i for i in range(w.shape[1]) if i != c3]
            assert torch.equal(w[:, keep], old[:, keep])
    with pytest.raises(ValueError):
        copy_task_id_column(trainer, src_phase=2, dst_phase=2)
