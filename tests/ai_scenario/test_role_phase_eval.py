"""Per-phase seeded evals for role-based phases (ai/eval/role_phase_eval.py and
PPOTrainer._eval_role_phases)."""
from __future__ import annotations

import logging

import pytest
import torch

import footballcoach.ai.eval.role_phase_eval as rpe
from footballcoach.ai.config import load_ai_config
from footballcoach.ai.curriculum.envs import build_role_env
from footballcoach.ai.curriculum.phases import PHASES_BY_ID

PHASE2 = PHASES_BY_ID[2]
SPECS = {s["name"]: s for s in PHASE2.eval_specs}
TABLE = load_ai_config()["reward"]["phase2"]["terminal"]


@pytest.fixture(scope="module")
def trainer():
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    torch.manual_seed(0)
    t = PPOTrainer.from_config(device=torch.device("cpu"))
    t.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    return t


NEURAL_ATTACKER = {"attacker": {"rules": 0, "neural": 1}, "defender": {"rules": 1, "neural": 0},
                   "goalkeeper": {"rules": 1, "neural": 0}}


@pytest.fixture
def controllers(monkeypatch):
    cfg = load_ai_config()["curriculum"]["phase2"]

    def _set(value):
        monkeypatch.setitem(cfg, "controllers", value)
    return _set


def test_the_eval_plan_is_the_phase1_budget_on_the_phase_seed_range():
    cfg = load_ai_config()
    seeds, repeats = rpe.eval_plan(PHASE2)
    assert seeds[0] == cfg["curriculum"]["phase2"]["eval_seed_offset"]
    assert len(seeds) == cfg["eval"]["eval_n_seeds"] and repeats == cfg["eval"]["eval_repeats_per_seed"]


def _names(specs, two_v_two=False):
    return [s["name"] for s in specs if s["name"].endswith("_2v2") == two_v_two]


def test_only_specs_of_trained_roles_are_evaluated(controllers):
    controllers(NEURAL_ATTACKER)
    assert _names(rpe.specs_to_evaluate(PHASE2), two_v_two=True) == [
        "rules_baseline_2v2", "attackers_vs_rules_2v2", "b_neural_a_rules_2v2"]
    controllers({r: {"rules": 1, "neural": 1} for r in ("attacker", "defender", "goalkeeper")})
    assert _names(rpe.specs_to_evaluate(PHASE2), two_v_two=True) == [
        n for n in SPECS if n.endswith("_2v2")]
    # The 1v2 specs, as before the 2v2 existed:
    controllers(NEURAL_ATTACKER)
    assert _names(rpe.specs_to_evaluate(PHASE2)) == [
        "rules_baseline", "attacker_vs_rules", "rules_baseline_no_keeper", "attacker_vs_rules_no_keeper"]
    controllers({**NEURAL_ATTACKER, "defender": {"rules": 1, "neural": 2}})
    keeper_specs = ["goalkeeper_vs_rules", "attacker_vs_ai_keeper"]
    assert _names(rpe.specs_to_evaluate(PHASE2)) == [
        n for n in SPECS if n not in keeper_specs + ["all_neural"] and not n.endswith("_2v2")]
    controllers({**NEURAL_ATTACKER, "goalkeeper": {"rules": 1, "neural": 1}})
    assert _names(rpe.specs_to_evaluate(PHASE2)) == [
        "rules_baseline", "attacker_vs_rules", *keeper_specs, "rules_baseline_no_keeper", "attacker_vs_rules_no_keeper"]
    controllers({**NEURAL_ATTACKER, "defender": {"rules": 1, "neural": 2}, "goalkeeper": {"rules": 1, "neural": 1}})
    assert _names(rpe.specs_to_evaluate(PHASE2)) == [n for n in SPECS if not n.endswith("_2v2")]   # all_neural needs all three
    controllers({r: {"rules": 1, "neural": 0} for r in ("attacker", "defender", "goalkeeper")})
    assert [s["name"] for s in rpe.specs_to_evaluate(PHASE2)] == [
        "rules_baseline", "rules_baseline_no_keeper", "rules_baseline_2v2"]


def test_explicit_seeds_with_repeats():
    res = rpe.run_role_phase_eval(PHASE2, SPECS["rules_baseline"], None, seeds=[5000, 5001], repeats_per_seed=3)
    assert len(res.outcomes) == 6


def test_rules_baseline_matches_the_training_env_on_the_same_seeds():
    seeds = list(range(5000, 5012))
    res = rpe.run_role_phase_eval(PHASE2, SPECS["rules_baseline"], sample_action_fn=None, seeds=seeds)
    env = build_role_env(PHASE2, controller_weights={r: {"rules": 1} for r in ("attacker", "defender", "goalkeeper")})
    env.scenario_kwargs = {**env.scenario_kwargs, "second_attacker_prob": 0.0}   # the spec pins the 1v2
    expected = []
    for s in seeds:
        env.reset(seed=s)
        done = False
        while not done:
            _, _, done, info = env.step()
        expected.append(info.trial_outcome)
    assert res.outcomes == expected
    assert res.rewards == [TABLE["attacker"][o] for o in expected]
    assert res.episode_tag == "phase2_1v2[attacker=rules,defender=rules,goalkeeper=rules]"


@pytest.mark.parametrize("spec,role", [("attacker_vs_rules", "attacker"), ("defender_vs_rules", "defender")])
def test_neural_spec_reports_the_neural_roles_reward(trainer, spec, role):
    res = rpe.run_role_phase_eval(PHASE2, SPECS[spec], trainer._sample_action, seeds=[7, 8, 9])
    assert len(res.outcomes) == 3
    assert res.rewards == [TABLE[role][o] for o in res.outcomes]
    assert f"{role}=neural" in res.episode_tag
    assert res.summary().startswith(res.episode_tag + "(3): goal=")


def test_a_spec_must_pin_every_role():
    with pytest.raises(ValueError, match="must pin every role"):
        rpe.run_role_phase_eval(PHASE2, {"name": "x", "controllers": {"attacker": "rules"}}, None, seeds=[1])


def test_trainer_runs_every_spec_and_caches_the_rules_baseline(trainer, monkeypatch, caplog, controllers):
    controllers({**NEURAL_ATTACKER, "defender": {"rules": 1, "neural": 1}})
    calls = []
    real = rpe.run_role_phase_eval

    def _counting(phase, spec, fn, seeds=None, repeats_per_seed=None):
        calls.append(spec["name"])
        return real(phase, spec, fn, seeds=[11, 12])
    monkeypatch.setattr(rpe, "run_role_phase_eval", _counting)
    trainer.phase_mix = {1: 3.0, 2: 1.0}
    trainer._role_eval_cache = {}
    try:
        with caplog.at_level(logging.INFO, logger="footballcoach"):
            trainer._eval_role_phases()
            trainer._eval_role_phases()
    finally:
        trainer.phase_mix = None
    # Rules-only specs run once (cached); the neural ones every time.
    assert [c for c in calls if not c.endswith("_2v2")] == [
        "rules_baseline", "attacker_vs_rules", "defender_vs_rules",
        "rules_baseline_no_keeper", "attacker_vs_rules_no_keeper",
        "attacker_vs_rules", "defender_vs_rules", "attacker_vs_rules_no_keeper"]
    assert [c for c in calls if c.endswith("_2v2")] == [
        "rules_baseline_2v2", "attackers_vs_rules_2v2", "b_neural_a_rules_2v2", "defender_vs_rules_2v2",
        "attackers_vs_rules_2v2", "b_neural_a_rules_2v2", "defender_vs_rules_2v2"]
    for name in set(calls):
        assert caplog.text.count(f"[eval phase2_1v2/{name}]") == 2


def _dispatch(trainer, monkeypatch, phase_mix, train_phase):
    calls = []
    monkeypatch.setattr(trainer, "rollout_eval_trials", 1)
    monkeypatch.setattr(trainer, "phase_mix", phase_mix)
    monkeypatch.setattr(trainer, "_train_phase_id", train_phase)
    monkeypatch.setattr(trainer, "_eval_vs_rules", lambda s: calls.append("phase1_vs_rules"))
    monkeypatch.setattr(trainer, "_maybe_run_neural_snapshot_eval", lambda s: calls.append("phase1_snapshots"))
    monkeypatch.setattr(trainer, "_eval_role_phases", lambda: calls.append(("role", tuple(trainer._trained_phase_ids()))))
    trainer._run_rollout_evals(15.0)
    return calls


def test_rollout_evals_cover_exactly_the_trained_phases(trainer, monkeypatch):
    assert _dispatch(trainer, monkeypatch, None, 1) == ["phase1_vs_rules", "phase1_snapshots", ("role", (1,))]
    assert _dispatch(trainer, monkeypatch, None, 2) == [("role", (2,))]
    assert _dispatch(trainer, monkeypatch, {2: 1.0}, 2) == [("role", (2,))]
    assert _dispatch(trainer, monkeypatch, {1: 3.0, 2: 1.0}, 1) == ["phase1_vs_rules", "phase1_snapshots", ("role", (1, 2))]
    assert _dispatch(trainer, monkeypatch, None, None) == ["phase1_vs_rules", "phase1_snapshots", ("role", ())]


def test_phase1_evals_use_phase1_episode_length(trainer, monkeypatch):
    """A --phase 2 run with phase 1 in the mix passes phase 2's episode length
    to the rollout evals; the phase-1 evals must still use phase 1's."""
    p1 = float(PHASES_BY_ID[1].env_kwargs["max_episode_s"])
    seen = []
    monkeypatch.setattr(trainer, "rollout_eval_trials", 1)
    monkeypatch.setattr(trainer, "phase_mix", {1: 0.8, 2: 0.2})
    monkeypatch.setattr(trainer, "_train_phase_id", 2)
    monkeypatch.setattr(trainer, "_eval_vs_rules", lambda s: seen.append(("rules", s)))
    monkeypatch.setattr(trainer, "_maybe_run_neural_snapshot_eval", lambda s: seen.append(("snapshots", s)))
    monkeypatch.setattr(trainer, "_eval_role_phases", lambda: None)
    trainer._run_rollout_evals(15.0)
    assert seen == [("rules", p1), ("snapshots", p1)]
    seen.clear()
    monkeypatch.setattr(trainer, "phase_mix", None)
    monkeypatch.setattr(trainer, "_train_phase_id", 1)
    trainer._run_rollout_evals(33.0)                        # a phase-1 run: its own value, unchanged
    assert seen == [("rules", 33.0), ("snapshots", 33.0)]


def test_a_phase2_only_run_without_a_mix_runs_the_role_evals(trainer, monkeypatch, caplog, controllers):
    controllers(NEURAL_ATTACKER)
    real = rpe.run_role_phase_eval
    monkeypatch.setattr(rpe, "run_role_phase_eval",
                        lambda phase, spec, fn, seeds=None, repeats_per_seed=None: real(phase, spec, fn, seeds=[11]))
    monkeypatch.setattr(trainer, "phase_mix", None)
    monkeypatch.setattr(trainer, "_train_phase_id", 2)
    trainer._role_eval_cache = {}
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer._eval_role_phases()
    assert "[eval phase2_1v2/attacker_vs_rules]" in caplog.text
    assert "[eval phase2_1v2/defender_vs_rules]" not in caplog.text


def test_a_phase1_only_run_runs_no_role_evals(trainer, monkeypatch, caplog):
    monkeypatch.setattr(trainer, "phase_mix", None)
    monkeypatch.setattr(trainer, "_train_phase_id", 1)
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer._eval_role_phases()
    assert "[eval phase2" not in caplog.text


def test_the_persistent_pool_gives_the_in_process_result(trainer):
    """Rules-only episodes are deterministic per seed, so the pool must
    reproduce the in-process run exactly (seeds dealt round-robin, merged
    back per worker); a neural spec returns every episode."""
    from footballcoach.ai.eval.eval_worker import close_eval_workers, spawn_eval_workers
    seeds = list(range(5000, 5007))
    # Spawned eval workers load the run config from disk (the session
    # fixtures patch only this process), so pin the run-only start settings
    # in the specs themselves: both sides then build the same scenario.
    pin = {"no_keeper_prob": 0.0, "attacker_start_min_m": 18.0, "attacker_start_max_m": 32.0,
           "random_initial_velocity": False}
    rules_spec = {**SPECS["rules_baseline"], "scenario_kwargs": pin}
    neural_spec = {**SPECS["attacker_vs_rules"], "scenario_kwargs": pin}
    local = rpe.run_role_phase_eval(PHASE2, rules_spec, None, seeds=seeds, repeats_per_seed=2)
    workers = spawn_eval_workers(2)
    try:
        pooled = rpe.run_role_phase_eval_on_workers(workers, PHASE2, rules_spec, seeds=seeds,
                                                    repeats_per_seed=2)
        d, e, v = trainer._cpu_state_dicts()
        for w in workers:
            w.set_weights(d, e, v)
        neural = rpe.run_role_phase_eval_on_workers(workers, PHASE2, neural_spec, seeds=seeds[:3],
                                                    repeats_per_seed=2)
    finally:
        close_eval_workers(workers)
    order = seeds[0::2] + seeds[1::2]                     # worker 0's seeds, then worker 1's
    by_seed = {s: local.outcomes[2 * i:2 * i + 2] for i, s in enumerate(seeds)}
    assert pooled.outcomes == [o for s in order for o in by_seed[s]]
    assert sorted(pooled.rewards) == sorted(local.rewards)
    assert len(neural.outcomes) == 6 and "attacker=neural" in neural.episode_tag


# --- cross-checkpoint evals (eval.cross_checkpoint_eval) ---------------------

def test_sample_action_fn_by_role_routes_each_roles_players():
    """The env plays a role's neural players with that role's network; every
    other neural player (both attackers here) stays on the env's own."""
    def cur(*a, **k):
        raise AssertionError("not called in reset")

    def ref(*a, **k):
        raise AssertionError("not called in reset")
    spec = SPECS["all_neural_two_defenders_2v2"]
    env = build_role_env(PHASE2, controller_weights={r: {"neural": 1} for r in set(PHASE2.roles.values())})
    env.controller_overrides = dict(spec["controllers"])
    env.sample_action_fn_by_role = {"defender": ref, "goalkeeper": ref}
    env.sample_action_fn = cur
    env.scenario_kwargs = {**env.scenario_kwargs, **spec["scenario_kwargs"], "seed": 5}
    env.reset()
    match = env._loop.match
    fns = {pid: match.player_by_id(pid).ai.sample_action_fn for pid in env.episode_roles}
    assert set(env.episode_roles) == {"attacker", "attacker_2", "defender", "defender_2", "keeper"}
    assert {pid for pid, fn in fns.items() if fn is ref} == {"defender", "defender_2", "keeper"}
    assert {pid for pid, fn in fns.items() if fn is cur} == {"attacker", "attacker_2"}


def test_cross_checkpoint_eval_plays_each_side_against_the_reference(trainer, monkeypatch, caplog, tmp_path):
    """Two extra lines per listed spec: current attack vs the reference's
    defence and keeper, and the reverse; the reference network is a real
    second network, not the live one. Off without a checkpoint."""
    ckpt = tmp_path / "ref.pt"
    torch.save({"step": 123, "decision_net": trainer.decision_net.state_dict(),
                "execution_net": trainer.execution_net.state_dict()}, ckpt)
    seen = []

    def _record(phase, spec, fn, seeds=None, repeats_per_seed=None, sample_action_fn_by_role=None):
        by_role = dict(sample_action_fn_by_role or {})
        seen.append((spec["name"], sorted(by_role)))
        assert fn == trainer._sample_action
        assert all(f != trainer._sample_action for f in by_role.values())
        return rpe.RolePhaseEvalResult(phase_name=phase.name, spec_name=spec["name"],
                                       episode_tag="tag", outcomes=["goal"], rewards=[4.0])
    monkeypatch.setattr(rpe, "run_role_phase_eval", _record)
    trainer._cross_ckpt_cfg = {}
    trainer._eval_cross_checkpoint(PHASE2, None)
    assert seen == []
    trainer._cross_ckpt_cfg = {"checkpoint": str(ckpt), "specs": ["all_neural_2v2", "attacker_vs_rules", "nope"]}
    trainer._cross_ckpt_ref = None
    try:
        with caplog.at_level(logging.INFO, logger="footballcoach"):
            trainer._eval_cross_checkpoint(PHASE2, None)
    finally:
        trainer._cross_ckpt_cfg, trainer._cross_ckpt_ref, trainer._cross_ckpt_ref_trainer = {}, None, None
    assert seen == [("all_neural_2v2", ["defender", "goalkeeper"]), ("all_neural_2v2", ["attacker"])]
    assert "[eval phase2_1v2/all_neural_2v2:new_attack_vs_ref_defence]" in caplog.text
    assert "[eval phase2_1v2/all_neural_2v2:ref_attack_vs_new_defence]" in caplog.text
    assert "attacker_vs_rules] cross-checkpoint needs an all-neural spec" in caplog.text


def test_role_evals_run_every_n_rollouts(trainer, monkeypatch):
    """eval.role_eval_every_n_rollouts: rollouts 1, 1+n, ... (default every one)."""
    calls = []
    monkeypatch.setattr(trainer, "_eval_role_phases", lambda: calls.append(trainer._role_eval_rollouts))
    monkeypatch.setattr(trainer, "_eval_vs_rules", lambda s: None)
    monkeypatch.setattr(trainer, "_maybe_run_neural_snapshot_eval", lambda s: None)
    monkeypatch.setattr(trainer, "rollout_eval_trials", 1)
    trainer.phase_mix, trainer._role_eval_rollouts = {1: 1.0, 2: 3.0}, 0
    try:
        trainer._role_eval_every_n = 3
        for _ in range(7):
            trainer._run_rollout_evals(15.0)
        assert calls == [1, 4, 7]
        calls.clear()
        trainer._role_eval_every_n, trainer._role_eval_rollouts = 1, 0
        for _ in range(3):
            trainer._run_rollout_evals(15.0)
        assert calls == [1, 2, 3]
    finally:
        trainer.phase_mix, trainer._role_eval_every_n, trainer._role_eval_rollouts = None, 1, 0


def test_listed_specs_run_every_n_rounds(trainer, monkeypatch, controllers):
    """eval.role_eval_every_n_by_spec: a listed spec runs on rounds 1, 1+n, ...;
    unlisted ones every round."""
    controllers({**NEURAL_ATTACKER, "defender": {"rules": 1, "neural": 1}})
    calls = []

    def _fake(phase, spec, fn, seeds=None, repeats_per_seed=None, **_k):
        calls.append((trainer._role_eval_rollouts, spec["name"]))
        return rpe.RolePhaseEvalResult(phase_name=phase.name, spec_name=spec["name"], episode_tag="t",
                                       outcomes=["goal"], rewards=[1.0])
    monkeypatch.setattr(rpe, "run_role_phase_eval", _fake)
    monkeypatch.setattr(trainer, "_eval_vs_rules", lambda s: None)
    monkeypatch.setattr(trainer, "_maybe_run_neural_snapshot_eval", lambda s: None)
    monkeypatch.setattr(trainer, "rollout_eval_trials", 1)
    trainer.phase_mix, trainer._role_eval_rollouts, trainer._role_eval_cache = {1: 1.0, 2: 3.0}, 0, {}
    trainer._role_eval_every_n_by_spec = {"defender_vs_rules": 3}
    try:
        for _ in range(4):
            trainer._run_rollout_evals(15.0)
    finally:
        trainer.phase_mix, trainer._role_eval_every_n_by_spec, trainer._role_eval_rollouts = None, {}, 0
    assert [r for r, n in calls if n == "defender_vs_rules"] == [1, 4]
    assert [r for r, n in calls if n == "attacker_vs_rules"] == [1, 2, 3, 4]
