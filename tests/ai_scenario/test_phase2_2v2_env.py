"""Phase 2 "2v2" (agent_plans/phase2_2v2_plan.md): the second attacker
``attacker_2`` (build_1v2_scenario's second_attacker_prob), several players
per role in RoleScenarioEnv (optional players, per-player controller pins,
episode tags), team-based outcomes for both attackers, and the 2v2 eval specs.
"""
from __future__ import annotations

import collections

import pytest
import torch

from footballcoach.ai.config import load_ai_config
from footballcoach.ai.curriculum.envs import build_role_env
from footballcoach.ai.curriculum.phases import PHASES_BY_ID
from footballcoach.ai.env.outcome import classify_attack_defence_outcome, detect_trial_outcome
from footballcoach.ai.eval import role_phase_eval as rpe
from footballcoach.engine.offside import OffsideCall, offside_line_distance
from footballcoach.entities.player import Team
from footballcoach.mathutils import Vector3
from footballcoach.rules_ai import NeuralPlayerAI, StopWhenIdleAI
from footballcoach.ui.scenarios import build_1v2_scenario

PHASE2 = PHASES_BY_ID[2]
RULES = {r: {"rules": 1} for r in ("attacker", "defender", "goalkeeper")}
TABLE = load_ai_config()["reward"]["phase2"]["terminal"]
SPECS = {s["name"]: s for s in PHASE2.eval_specs}
VARIETY = dict(attribute_tiers={"attacker": ["boosted"], "defender": ["patsy"], "keeper": ["patsy"]},
               stamina_range=[0.6, 1.0], random_initial_velocity=True, no_keeper_prob=0.2)


def _fingerprint(p):
    return (p.position, p.velocity, p.heading_rad, p.stamina, p.attributes, type(p.ai).__name__,
            type(p.current_order).__name__)


def _env(prob: float, controllers=RULES):
    env = build_role_env(PHASE2, controller_weights=controllers)
    env.scenario_kwargs = {**env.scenario_kwargs, "second_attacker_prob": prob, "no_keeper_prob": 0.0,
                           "second_defender_prob": 0.0}
    return env


def _play(env, seed):
    env.reset(seed=seed)
    done, info = False, None
    while not done:
        _, _, done, info = env.step()
    return info


# ----- builder --------------------------------------------------------------------

def test_the_second_attacker_never_changes_the_rest_of_the_seed():
    present = 0
    for seed in range(200):
        base = build_1v2_scenario(seed=seed, **VARIETY)
        two = build_1v2_scenario(seed=seed, second_attacker_prob=0.5, **VARIETY)
        others = [p for p in two.players if p.player_id != "attacker_2"]
        assert [p.player_id for p in others] == [p.player_id for p in base.players]
        assert [_fingerprint(p) for p in others] == [_fingerprint(p) for p in base.players]
        assert two.rng.getstate() == base.rng.getstate()          # the engine's dice too
        present += two.player_by_id_or_none("attacker_2") is not None
    assert 75 <= present <= 125   # 100 expected; binomial sd ~7


def test_the_attacking_keeper_never_changes_the_rest_of_the_seed():
    present = 0
    for seed in range(200):
        base = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, **VARIETY)
        own = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, attacking_keeper_prob=0.5, **VARIETY)
        others = [p for p in own.players if p.player_id != "keeper_att"]
        assert [_fingerprint(p) for p in others] == [_fingerprint(p) for p in base.players]
        assert own.rng.getstate() == base.rng.getstate()
        ka = own.player_by_id_or_none("keeper_att")
        if ka is not None:
            present += 1
            assert own.players[-1] is ka and ka.team == Team.LEFT and ka.is_goalkeeper
            assert ka.position.x == own.pitch.left_goal_centre.x and ka.velocity.length() == 0.0
    assert 75 <= present <= 125   # 100 expected; binomial sd ~7


def test_the_second_defender_field_spawn():
    """second_defender_field_prob: that share of defender_2 trials start him
    anywhere within 65 m of his goal line (full width less 2 m); the rest are
    exactly the box trials of the same seed, and nobody else moves."""
    field = 0
    for seed in range(200):
        kw = dict(seed=seed, second_attacker_prob=1.0, second_defender_prob=1.0, **VARIETY)
        box = build_1v2_scenario(**kw)
        mix = build_1v2_scenario(**kw, second_defender_field_prob=0.5)
        assert [_fingerprint(p) for p in mix.players if p.player_id != "defender_2"] == \
               [_fingerprint(p) for p in box.players if p.player_id != "defender_2"]
        assert mix.rng.getstate() == box.rng.getstate()
        d_box, d_mix = box.player_by_id_or_none("defender_2"), mix.player_by_id_or_none("defender_2")
        if _fingerprint(d_mix) == _fingerprint(d_box):
            continue
        field += 1
        half, hw = mix.pitch.half_length, mix.pitch.half_width
        assert half - 65.0 <= d_mix.position.x <= half - 1.0 and abs(d_mix.position.y) <= hw - 2.0
        others = [p for p in mix.players if p is not d_mix]
        assert all(d_mix.position.xy().distance_to(p.position.xy()) > 1.1 for p in others)
    assert 75 <= field <= 125   # 100 expected (a field spot landing back in the box is ~never exact)


def test_the_second_defender_never_changes_the_rest_of_the_seed():
    """agent_plans/phase3_3v3_plan.md step 2: defender_2 comes from his own
    stream, appended last, in the defended box, clear of everyone; passive =
    standing still with no chase order."""
    present = 0
    for seed in range(200):
        base = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, attacking_keeper_prob=0.5, **VARIETY)
        for passive in (False, True):
            two = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, attacking_keeper_prob=0.5,
                                     second_defender_prob=0.5, second_defender_passive=passive, **VARIETY)
            others = [p for p in two.players if p.player_id != "defender_2"]
            assert [_fingerprint(p) for p in others] == [_fingerprint(p) for p in base.players]
            assert two.rng.getstate() == base.rng.getstate()
            d2 = two.player_by_id_or_none("defender_2")
            if d2 is None:
                continue
            present += passive
            half = two.pitch.half_length
            assert two.players[-1] is d2 and d2.team == Team.RIGHT and not d2.is_goalkeeper
            assert half - 16.5 <= d2.position.x <= half - 1.0 and abs(d2.position.y) <= 20.16
            assert all(d2.position.xy().distance_to(p.position.xy()) > 1.1 for p in others)
            assert (d2.velocity.length() == 0.0) if passive else True
            assert isinstance(d2.ai, StopWhenIdleAI) == passive
    assert 75 <= present <= 125   # 100 expected; binomial sd ~7


def test_role_env_plays_with_the_attacking_keeper_as_a_rules_extra():
    env = _env(1.0)
    env.scenario_kwargs = {**env.scenario_kwargs, "attacking_keeper_prob": 1.0}
    outcomes = collections.Counter()
    for seed in range(12):
        info = _play(env, seed)
        match = env._loop.match
        ka = match.player_by_id_or_none("keeper_att")
        assert ka is not None and "keeper_att" not in env.episode_roles     # no role: no reward, no labels
        assert not isinstance(ka.ai, NeuralPlayerAI)
        outcomes[info.trial_outcome] += 1
    assert sum(outcomes.values()) == 12


def test_default_builder_has_no_second_attacker():
    assert all(build_1v2_scenario(seed=s).player_by_id_or_none("attacker_2") is None for s in range(30))


def test_second_attacker_placement():
    onside = 0
    n = 300
    for seed in range(n):
        m = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, **VARIETY)
        b, a = m.player_by_id("attacker_2"), m.player_by_id("attacker")
        assert b.team == Team.LEFT and m.ball.possessed_by == "attacker"
        assert m.pitch.is_in_bounds(b.position)
        d = offside_line_distance(b, m.players, m.ball.position.x, m.pitch.half_length)
        onside += d <= 0.0
        assert -3.0 - 1e-6 <= d <= 2.0 + 1e-6 or abs(b.position.x) >= m.pitch.half_length - 1.0 - 1e-6
        defender = m.player_by_id("defender")
        # width: on the far side of the defender from the carrier, 6-14 m off him (before the touchline clamp)
        if abs(b.position.y) < m.pitch.half_width - 1.0 - 1e-6:
            assert 6.0 - 1e-6 <= abs(b.position.y - defender.position.y) <= 14.0 + 1e-6
            assert (b.position.y - defender.position.y) * (a.position.y - defender.position.y) <= 0.0
    assert 0.72 * n <= onside <= 0.88 * n   # 0.8 configured


def test_second_attacker_prob_one_always_builds_him():
    assert all(build_1v2_scenario(seed=s, second_attacker_prob=1.0).player_by_id_or_none("attacker_2")
               for s in range(20))


# ----- env ------------------------------------------------------------------------

def test_phase2_roles_include_the_second_attacker_as_an_attacker():
    assert PHASE2.roles["attacker_2"] == "attacker"
    assert "attacker_2" in PHASE2.optional_players and "attacker" not in PHASE2.optional_players


def test_episode_without_the_second_attacker_keeps_the_old_tag():
    env = _env(0.0)
    env.reset(seed=3)
    assert "attacker_2" not in env.episode_roles
    assert env.episode_tag == "phase2_1v2[attacker=rules,defender=rules,goalkeeper=rules]"


def test_episode_with_the_second_attacker_lists_him_by_id():
    env = _env(1.0)
    env.reset(seed=3)
    assert env.episode_roles["attacker_2"] == "attacker"
    assert env.episode_tag == "phase2_1v2[attacker=rules,defender=rules,goalkeeper=rules,attacker_2=rules]"


def test_both_attackers_get_the_same_terminal_reward_for_every_outcome():
    env = _env(1.0)
    seen = collections.Counter()
    for seed in range(40):
        info = _play(env, seed)
        seen[info.trial_outcome] += 1
        rw = env.episode_rewards_by_player(info.trial_outcome)
        assert rw["attacker"] == rw["attacker_2"] == TABLE["attacker"][info.trial_outcome]
    assert len(seen) >= 2, seen


def test_seeded_2v2_episodes_replay_exactly():
    a, b = _env(1.0), _env(1.0)
    for seed in range(4):
        ia, ib = _play(a, seed), _play(b, seed)
        assert (ia.trial_outcome, ia.ticks_elapsed) == (ib.trial_outcome, ib.ticks_elapsed)


def test_a_missing_player_is_an_error_unless_optional():
    env = _env(0.0)
    env.roles = {**env.roles, "ghost": "attacker"}
    with pytest.raises(ValueError, match="no player for roles"):
        env.reset(seed=0)
    env.optional_players = env.optional_players | {"ghost"}
    env.reset(seed=0)
    assert "ghost" not in env.episode_roles


def test_unknown_controller_override_key_is_rejected():
    env = _env(1.0)
    env.controller_overrides = {"attacker": "rules", "nobody": "neural"}
    with pytest.raises(ValueError, match="neither a role nor a player id"):
        env.reset(seed=0)


@pytest.fixture(scope="module")
def trainer():
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    torch.manual_seed(0)
    t = PPOTrainer.from_config(device=torch.device("cpu"))
    t.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    return t


def test_a_role_pin_covers_every_player_of_the_role(trainer):
    env = _env(1.0)
    env.sample_action_fn = trainer._sample_action
    env.controller_overrides = {"attacker": "neural", "defender": "rules", "goalkeeper": "rules"}
    env.reset(seed=5)
    assert env.trainee_player_id == "attacker" and env.secondary_player_ids == ["attacker_2"]
    assert isinstance(env.match.player_by_id("attacker_2").ai, NeuralPlayerAI)
    assert env.episode_tag == "phase2_1v2[attacker=neural,defender=rules,goalkeeper=rules,attacker_2=neural]"


def test_a_player_pin_wins_over_his_roles_pin(trainer):
    env = _env(1.0)
    env.sample_action_fn = trainer._sample_action
    env.controller_overrides = {"attacker": "rules", "attacker_2": "neural", "defender": "rules", "goalkeeper": "rules"}
    env.reset(seed=5)
    assert env.episode_controllers == {"attacker": "rules", "defender": "rules", "keeper": "rules", "attacker_2": "neural"}
    assert env.trainee_player_id == "attacker_2" and env.secondary_player_ids == []
    assert not isinstance(env.match.player_by_id("attacker").ai, NeuralPlayerAI)


def test_both_neural_attackers_carry_the_attacker_reward(trainer):
    env = _env(1.0)
    env.sample_action_fn = trainer._sample_action
    env.controller_overrides = {"attacker": "neural", "defender": "rules", "goalkeeper": "rules"}
    env.reset(seed=8)
    done, sec = False, None
    while not done:
        _, reward, done, info = env.step()
        for s in env.last_secondary_results:
            sec = s
    assert sec is not None and sec["player_id"] == "attacker_2"
    assert reward == sec["reward"] == TABLE["attacker"][info.trial_outcome]


def test_a_neural_second_defender_carries_the_defender_reward(trainer):
    """agent_plans/phase3_3v3_plan.md step 2: defender_2 is a second "defender"
    (the role's pin covers him, he is paid from the defender's table)."""
    env = _env(1.0)
    env.scenario_kwargs = {**env.scenario_kwargs, "second_defender_prob": 1.0}
    env.sample_action_fn = trainer._sample_action
    env.controller_overrides = {"attacker": "rules", "defender": "neural", "goalkeeper": "rules"}
    env.reset(seed=8)
    assert env.episode_roles["defender_2"] == "defender"
    assert env.trainee_player_id == "defender" and env.secondary_player_ids == ["defender_2"]
    assert isinstance(env.match.player_by_id("defender_2").ai, NeuralPlayerAI)
    done, sec = False, None
    while not done:
        _, reward, done, info = env.step()
        for s in env.last_secondary_results:
            sec = s
    assert sec is not None and sec["player_id"] == "defender_2"
    assert reward == sec["reward"] == TABLE["defender"][info.trial_outcome]


def test_no_second_defender_without_the_second_attacker():
    for seed in range(40):
        m = build_1v2_scenario(seed=seed, second_attacker_prob=0.5, second_defender_prob=1.0)
        assert (m.player_by_id_or_none("defender_2") is None) == (m.player_by_id_or_none("attacker_2") is None)


# ----- outcomes with two attackers -------------------------------------------------

@pytest.fixture
def m2():
    return build_1v2_scenario(seed=2, second_attacker_prob=1.0)


def _loose(match, x, y, toucher):
    match.ball.possessed_by = None
    match.ball.last_touched_by_player_id = toucher
    match.ball.position = Vector3(x, y, match.ball.radius_m)


@pytest.mark.parametrize("toucher", ["attacker", "attacker_2"])
def test_ball_out_off_either_attacker_is_the_same_outcome(m2, toucher):
    _loose(m2, m2.pitch.half_length + 1.0, 6.0, toucher)
    assert classify_attack_defence_outcome("miss", m2, attacking_team=Team.LEFT) == "shot_off_target"
    _loose(m2, 10.0, m2.pitch.half_width + 1.0, toucher)
    assert classify_attack_defence_outcome("miss", m2, attacking_team=Team.LEFT) == "attacker_out"


def test_second_attacker_holding_the_ball_is_not_a_defensive_end(m2):
    m2.ball.possessed_by = "attacker_2"
    with pytest.raises(ValueError, match="not a defending player"):
        classify_attack_defence_outcome("dispossessed", m2, attacking_team=Team.LEFT)


def test_an_offside_call_against_the_second_attacker_is_offside(m2):
    m2.offside_state.call = OffsideCall(player_id="attacker_2", team=Team.LEFT, tick_index=0, time_s=0.0, touch_kind="possession")
    assert classify_attack_defence_outcome("offside", m2, attacking_team=Team.LEFT) == "offside"


@pytest.mark.parametrize("called,expected", [("defender", "defence_possession"), ("keeper", "saved")])
def test_an_offside_call_against_the_defence_is_the_defence_winning_the_ball(m2, called, expected):
    """defender_2's field spawn can put a defender in the attackers' half; a
    defence teammate's deflection reaching him there is called offside
    (crashed specialists run 1). That is the defence winning the ball."""
    m2.offside_state.call = OffsideCall(player_id=called, team=Team.RIGHT, tick_index=0, time_s=0.0,
                                        touch_kind="possession")
    assert classify_attack_defence_outcome("offside", m2, attacking_team=Team.LEFT) == expected


def test_a_pass_received_by_the_second_attacker_does_not_end_the_trial(m2):
    m2.ball.possessed_by = "attacker_2"
    out, _ = detect_trial_outcome(
        m2, initial_scoreboard=(m2.scoreboard.left_goals, m2.scoreboard.right_goals),
        initial_carrier_id="attacker", ball_released=True, box_possession_terminal=False,
        trial_tick=1, timeout_ticks=10**6,
    )
    assert out is None
    m2.ball.possessed_by = "defender"
    out, _ = detect_trial_outcome(
        m2, initial_scoreboard=(m2.scoreboard.left_goals, m2.scoreboard.right_goals),
        initial_carrier_id="attacker", ball_released=True, box_possession_terminal=False,
        trial_tick=1, timeout_ticks=10**6,
    )
    assert out == "dispossessed"


# ----- eval specs -------------------------------------------------------------------

def test_existing_specs_pin_the_1v2_and_2v2_specs_pin_the_second_attacker():
    for name, spec in SPECS.items():
        prob = spec["scenario_kwargs"]["second_attacker_prob"]
        assert prob == (1.0 if name.endswith("_2v2") else 0.0), name


def test_rules_baseline_2v2_runs_with_the_second_attacker():
    res = rpe.run_role_phase_eval(PHASE2, SPECS["rules_baseline_2v2"], None, seeds=[5000, 5001])
    assert len(res.outcomes) == 2
    assert res.episode_tag == "phase2_1v2[attacker=rules,defender=rules,goalkeeper=rules,attacker_2=rules]"


def test_player_id_spec_keys_count_as_their_role():
    assert rpe._role_of_key(PHASE2, "attacker_2") == "attacker"
    with pytest.raises(ValueError):
        rpe._role_of_key(PHASE2, "nobody")
    with pytest.raises(ValueError, match="must pin every role"):
        rpe.run_role_phase_eval(PHASE2, {"name": "x", "controllers": {"attacker_2": "rules", "defender": "rules",
                                                                      "goalkeeper": "rules"}}, None, seeds=[1])


def test_build_role_scenario_counts():
    from footballcoach.ui.scenarios import build_role_scenario
    ids = lambda m: {p.player_id for p in m.players}
    assert ids(build_role_scenario(seed=1)) == {"attacker", "defender", "keeper"}
    assert ids(build_role_scenario(seed=1, attackers=2)) == {"attacker", "attacker_2", "defender", "keeper"}
    assert ids(build_role_scenario(seed=1, defending_keeper=False)) == {"attacker", "defender"}
    assert ids(build_role_scenario(seed=1, attackers=2, defenders=2)) == {
        "attacker", "attacker_2", "defender", "defender_2", "keeper"}
    with pytest.raises(NotImplementedError):
        build_role_scenario(seed=1, defenders=3)
    assert ids(build_role_scenario(seed=1, attackers=2, attacking_keeper=True)) == {
        "attacker", "attacker_2", "defender", "keeper", "keeper_att"}


def test_attacker_2_own_attribute_tier_overrides_the_attackers():
    from footballcoach.ui.scenarios import build_1v2_scenario
    base = {"attacker": ["patsy"], "defender": ["patsy"], "keeper": ["patsy"]}
    for seed in range(20):
        m0 = build_1v2_scenario(seed=seed, second_attacker_prob=1.0, attribute_tiers=base)
        m1 = build_1v2_scenario(seed=seed, second_attacker_prob=1.0,
                                attribute_tiers={**base, "attacker_2": ["premier_league"]})
        # The carrier and the defence are unchanged; only attacker_2's attributes differ.
        for pid in ("attacker", "defender", "keeper"):
            assert m0.player_by_id(pid).attributes == m1.player_by_id(pid).attributes
            assert m0.player_by_id(pid).position == m1.player_by_id(pid).position
        assert m0.player_by_id("attacker_2").position == m1.player_by_id("attacker_2").position


def test_attribute_tiers_2v2_apply_only_to_trials_with_the_second_attacker():
    from footballcoach.ui.scenarios import build_1v2_scenario
    base = {"attacker": ["boosted"], "defender": ["patsy"], "keeper": ["patsy"]}
    t2 = {"attacker": ["championship"], "attacker_2": ["premier_league"], "defender": ["premier_league"], "keeper": ["patsy"]}
    seen2 = seen1 = 0
    for seed in range(60):
        plain = build_1v2_scenario(seed=seed, second_attacker_prob=0.5, attribute_tiers=base)
        m = build_1v2_scenario(seed=seed, second_attacker_prob=0.5, attribute_tiers=base, attribute_tiers_2v2=t2)
        # Positions never depend on the tiers.
        for p, q in zip(plain.players, m.players):
            assert p.position == q.position
        if m.player_by_id_or_none("attacker_2") is None:
            seen1 += 1
            for p, q in zip(plain.players, m.players):
                assert p.attributes == q.attributes  # 1v2 trial: unchanged
        else:
            seen2 += 1
    assert seen1 > 10 and seen2 > 10


def test_no_second_attacker_draw_is_unchanged_by_moving_the_presence_draw():
    # second_attacker_prob 0: byte-identical to the original 1v2 (no extra draws).
    from footballcoach.ui.scenarios import build_1v2_scenario
    for seed in range(20):
        a = build_1v2_scenario(seed=seed)
        b = build_1v2_scenario(seed=seed, attribute_tiers_2v2={"attacker": ["patsy"]})
        assert [(p.player_id, p.position, p.attributes) for p in a.players] == [(p.player_id, p.position, p.attributes) for p in b.players]
        assert a.rng.random() == b.rng.random()


def test_controllers_2v2_replace_the_role_weights_only_in_2v2_trials():
    import random
    from footballcoach.ai.curriculum.envs import build_role_env
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    env = build_role_env(PHASES_BY_ID[2])
    env.controller_weights = {"attacker": {"rules": 1, "neural": 1}, "defender": {"rules": 1, "neural": 0},
                              "goalkeeper": {"rules": 1, "neural": 1}}
    env.controller_weights_2v2 = {"defender": {"rules": 0, "neural": 1}}
    env.sample_action_fn = lambda obs, **kw: (_ for _ in ()).throw(AssertionError("not called at reset"))
    two = one = 0
    for k in range(40):
        env.scenario_kwargs = {**env.scenario_kwargs, "second_attacker_prob": 0.5, "no_keeper_prob": 0.0}
        env.rng = random.Random(k)
        env.reset(seed=900 + k)
        if "attacker_2" in env.episode_roles:
            two += 1
            assert env.episode_controllers["defender"] == "neural"
        else:
            one += 1
            assert env.episode_controllers["defender"] == "rules"
    assert two > 5 and one > 5
