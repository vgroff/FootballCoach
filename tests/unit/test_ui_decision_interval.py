"""The UI's network players must decide at the trained cadence in match seconds,
at the rate the app really ticks the match (gameplay.json ui.physics_tick_hz)."""
import pytest

from footballcoach.ai.config import load_ai_config
from footballcoach.config import load_gameplay_config
from footballcoach.ui import scenarios


class _FakeTrainer:
    def _sample_action(self, *_a, **_k):
        raise AssertionError("no decision is made in this test")


def _assert_trained_cadence(ai):
    tick_s = 1.0 / float(load_gameplay_config()["ui"]["physics_tick_hz"])
    trained_s = float(load_ai_config()["observation"]["decision_interval_s"])
    # Nearest whole tick: at most half a tick away.
    assert ai.decision_interval_ticks * tick_s == pytest.approx(trained_s, abs=tick_s / 2)


@pytest.mark.parametrize("key", ["phase2_2v2_viewer", "phase2_neural_attacker"])
def test_network_players_decide_at_the_trained_interval(monkeypatch, key):
    monkeypatch.setattr(scenarios, "_load_trainer", lambda _path: (_FakeTrainer(), None))
    definition = next(d for d in scenarios.SCENARIOS if d.key == key)
    cache = getattr(definition.build, "trainer_cache", None)
    if cache is not None:
        cache.clear()
    try:
        kwargs = {"seed": 1}
        if key == "phase2_2v2_viewer":
            kwargs.update(attacker_b="network", random_trial=True)
        match = definition.build(0.3, **kwargs)
        network = [p.ai for p in match.players if type(p.ai).__name__ == "NeuralPlayerAI"]
        if not network:
            pytest.skip("no checkpoints on this machine")
        for ai in network:
            _assert_trained_cadence(ai)
    finally:
        if cache is not None:
            cache.clear()


def test_interval_follows_the_configured_tick_rate(monkeypatch):
    for hz, ticks in ((30, 7), (60, 15), (120, 30)):
        monkeypatch.setattr(scenarios, "load_gameplay_config", lambda hz=hz: {"ui": {"physics_tick_hz": hz}})
        assert scenarios._ui_decision_interval_ticks(249.9) == ticks


def test_retime_rules_ais_follows_the_match_tick_and_keeps_explicit_intervals():
    from footballcoach.rules_ai import Phase1RulesAI, RulesAttackerAI, retime_rules_ais

    match = scenarios.build_1v2_scenario(seed=3, second_attacker_prob=1.0)
    by_id = {p.player_id: p for p in match.players}
    by_id["defender"].ai = Phase1RulesAI(decision_interval_ticks=1)

    match.dt_s = 1.0 / 60.0
    retime_rules_ais(match)
    wrapped = by_id["attacker"].ai._inner
    assert isinstance(wrapped, RulesAttackerAI)
    assert wrapped.decision_interval_ticks == 15
    assert by_id["defender"].ai.decision_interval_ticks == 1

    # At the training tick nothing changes.
    match.dt_s = float(load_ai_config()["observation"]["sim_dt_s"])
    retime_rules_ais(match)
    assert wrapped.decision_interval_ticks == RulesAttackerAI().decision_interval_ticks
