"""End-to-end plumbing smoke test for mixed-phase training: one real
PPOTrainer.train() cycle through the batched multi-process path with a 1:1
phase-1/phase-2 mix. Spawned workers read ai_config.json from disk, so this
points FOOTBALLCOACH_AI_CONFIG_PATH at a temporary copy (phase 2 attacker and
defender neural, tiny rollout) taken from this process's live config dict, and
applies the same overrides to that dict with monkeypatch for the main process.

It must NOT clear the config cache: tests/ai_scenario/conftest.py mutates the
cached dict for the whole session (e.g. switching action masking off), and a
cache clear silently drops those mutations for every later test in this
pytest worker (it did: five unrelated tests failed in the full run).

A wiring check, not training: one ~1k-step rollout, one PPO epoch, no
checkpoint written.
"""
from __future__ import annotations

import json
import logging

import pytest
import torch

from footballcoach.ai.config import load_ai_config


_OVERRIDES = {
    ("curriculum", "phase2", "controllers"): {
        "attacker": {"neural": 1}, "defender": {"neural": 1}, "goalkeeper": {"rules": 1},
    },
    ("network", "ball_physics_encoder_checkpoint"): None,
    ("network", "player_physics_encoder_checkpoint"): None,
    **{("ppo", k): v for k, v in {
        "n_processes": 2, "envs_per_process": 4, "batched_rollout": True, "rollout_steps": 1200,
        "n_epochs": 1, "minibatch_size": 512, "rollout_eval_trials": 0, "worker_torch_threads": 1,
    }.items()},
}


@pytest.fixture
def mixed_config(tmp_path, monkeypatch):
    live = load_ai_config()
    for path, value in _OVERRIDES.items():
        node = live
        for key in path[:-1]:
            node = node[key]
        monkeypatch.setitem(node, path[-1], value)
    cfg_path = tmp_path / "ai_config.json"
    cfg_path.write_text(json.dumps(live))
    monkeypatch.setenv("FOOTBALLCOACH_AI_CONFIG_PATH", str(cfg_path))
    yield live


def test_one_mixed_cycle_collects_both_phases_and_logs_them(mixed_config, monkeypatch, tmp_path, caplog):
    # 1v2 trials with one line-up, whatever the live config's 2v2 share: the run is too short to draw every one.
    import json as _json
    p2 = mixed_config["curriculum"]["phase2"]
    monkeypatch.setitem(p2, "scenario_kwargs", {**p2["scenario_kwargs"], "second_attacker_prob": 0.0})
    monkeypatch.setitem(p2, "controllers", {"attacker": {"neural": 1}, "defender": {"neural": 1}, "goalkeeper": {"rules": 1}})
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    from footballcoach.ai.curriculum.mix import validate_training_mix
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    assert load_ai_config()["ppo"]["n_processes"] == 2   # the temporary config is live here
    mix = {1: 1.0, 2: 1.0}
    validate_training_mix(mix)
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = mix
    trainer._ppg_interleave_enabled = False
    trainer._eval_n_parallel_workers = 1
    trainer.checkpoint_dir = None
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=500, phase_id=1)
    text = caplog.text
    assert "phase mix phase1=4/8 env slots  phase2=4/8 env slots" in text
    assert "phase2_1v2[attacker=neural,defender=neural,goalkeeper=rules](" in text
    assert trainer._total_steps >= 500


_PPG_OVERRIDES = {
    **{("ppo", k): v for k, v in {
        "value_pretrain_n_processes": 2, "value_pretrain_batched_rollout": True,
        "value_pretrain_envs_per_process": 4, "value_pretrain_chunk_steps": 0,
    }.items()},
    **{("bc", k): v for k, v in {
        "ppg_epochs": 1, "ppg_episode_replay_enabled": True, "ppg_loss_diagnostics": False,
        "ppg_compare_to_original": False, "ppg_val_episode_fraction": 0.0,
    }.items()},
}


def test_ppg_refit_collects_both_phases_and_replays_per_phase(mixed_config, monkeypatch, tmp_path, caplog):
    """The PPG value refit over a phase mix: its worker pool runs both phases,
    logs the role-based phase's outcomes, and its second cycle replays seeds
    selected per phase."""
    import json as _json
    import os
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    for path, value in _PPG_OVERRIDES.items():
        monkeypatch.setitem(mixed_config[path[0]], path[1], value)
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    assert os.environ["FOOTBALLCOACH_AI_CONFIG_PATH"] == str(tmp_path / "ai_config.json")
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    trainer.checkpoint_dir = None
    from footballcoach.ai.curriculum.mix import untag_seed
    queued = []
    real = trainer._ppg_update_episode_replay

    def _capture(seed_mse, pending):
        out = real(seed_mse, pending)
        queued.append((sorted({untag_seed(s)[1] for s, _ in seed_mse}), out[1]))
        return out
    trainer._ppg_update_episode_replay = _capture
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.ppg_value_refit(None, n_steps=8000, phase_id=1, num_rollouts=2)
    text = caplog.text
    assert "[value pretrain rollout] phase mix phase1=4/8 env slots  phase2=4/8 env slots" in text
    assert "[value pretrain rollout] phase2_1v2[attacker=neural,defender=neural,goalkeeper=rules](" in text
    assert len(queued) == 1                      # selected after cycle 1, for cycle 2
    phases_seen, next_seeds = queued[0]
    assert phases_seen == [1, 2]                 # both phases' episodes were ranked
    assert sorted({untag_seed(s)[1] for s in next_seeds}) == [1, 2]   # and both got replay slots


def test_one_mixed_cycle_with_phase1_distillation(mixed_config, monkeypatch, tmp_path, caplog):
    """Phase-1 teacher distillation (ai/ppo/distill.py) through the real
    multi-process training path: the teacher is loaded, its KL applied to the
    phase-1 rows and logged."""
    import json as _json
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    teacher = tmp_path / "teacher.pt"
    trainer._save_checkpoint_to(teacher)
    monkeypatch.setitem(mixed_config["curriculum"], "distill", {
        "1": {"teacher": str(teacher), "coeff_start": 1.0, "coeff_end": 1.0, "anneal_fraction": 1.0}})
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    trainer._ppg_interleave_enabled = False
    trainer._eval_n_parallel_workers = 1
    trainer.checkpoint_dir = None
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=500, phase_id=1)
    assert "distill [phase1_get_possession] kl=" in caplog.text
    assert "distill agree [phase1_get_possession] move_dir err=" in caplog.text


def test_distill_pretrain_over_a_mix(mixed_config, monkeypatch, tmp_path, caplog):
    """Multi-teacher distillation (ai/ppo/distill_pretrain.py) through the real
    worker pool over a 1:1 mix: both phases' rows (trainee and secondary)
    collected, real and counterfactual copies fitted, per-group report logged,
    checkpoint saved."""
    import json as _json
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.distill_pretrain import distill_pretrain
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    for path, value in _PPG_OVERRIDES.items():
        monkeypatch.setitem(mixed_config[path[0]], path[1], value)
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    teacher = tmp_path / "teacher.pt"
    trainer._save_checkpoint_to(teacher)
    cfg = {"teachers": {1: str(teacher), 2: str(teacher)}, "counterfactual": True, "counterfactual_weight": 1.0,
           "kl_coef": 5.0, "value_coef": 1.0, "epochs": 1, "lr": 1e-4, "batch_size": 512,
           "rollout_steps": 4000, "num_rollouts": 2, "aggregate_cycles": 2}
    out = tmp_path / "distilled.pt"
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        report = distill_pretrain(trainer, phase_id=1, cfg=cfg, checkpoint_path=out)
    text = caplog.text
    assert "[distill pretrain] rollout: phase 1: " in text and "secondary" in text
    assert "phase-1 episodes vs rules" in text
    assert "+ 1 earlier cycle(s)" in text                 # cycle 2 fitted on both cycles' rows
    assert set(report) == {(1, "real"), (1, "cf"), (2, "real"), (2, "cf")}
    assert out.exists()


def test_ppg_over_a_mix_refuses_the_single_process_path(mixed_config, monkeypatch):
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    monkeypatch.setitem(mixed_config["ppo"], "value_pretrain_n_processes", 1)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    with pytest.raises(NotImplementedError, match="phase mix"):
        trainer._collect_value_pretrain_rollout(None, 100, 1)


def test_one_mixed_cycle_with_attacker_kick_bc(mixed_config, monkeypatch, tmp_path, caplog):
    """Phase-2 attacker kick BC through the real multi-process training path:
    labels made by the attacker's rules expert in the workers, the source id
    stored per row, the per-row loss applied and logged."""
    import json as _json
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    monkeypatch.setitem(mixed_config["curriculum"]["phase2"], "bc", {
        "attacker": {"kick": {"coeff_start": 0.5, "coeff_end": 0.5, "anneal_fraction": 1.0}}})
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    trainer._ppg_interleave_enabled = False
    trainer._eval_n_parallel_workers = 1
    trainer.checkpoint_dir = None
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=500, phase_id=1)
    assert "bc[phase2_1v2/attacker]=kick_gate " in caplog.text and "/kick_power " in caplog.text
    assert "bc agree [phase2_1v2/attacker] expert kick-now=" in caplog.text
    assert "bc pull  main |g_bc|=" in caplog.text


def test_distill_pretrain_with_a_rules_taught_keeper(mixed_config, monkeypatch, tmp_path, caplog):
    """distill_pretrain role_bc through the real worker pool: the phase-2
    goalkeeper is neural, labelled in the workers by its rules AI (curriculum
    phase2 bc lists it, zero PPO coefficients), and those rows are fitted by
    label-smoothed BC (kl weight 0) while every other row follows the frozen
    self-teacher; the role-BC loss is logged and falls."""
    import json as _json
    import re
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.distill_pretrain import distill_pretrain
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    for path, value in _PPG_OVERRIDES.items():
        monkeypatch.setitem(mixed_config[path[0]], path[1], value)
    zero = {"coeff_start": 0.0, "coeff_end": 0.0, "anneal_fraction": 1.0}
    monkeypatch.setitem(mixed_config["curriculum"]["phase2"], "bc",
                        {"goalkeeper": {"other": zero, "kick": zero, "tackle": zero}})
    monkeypatch.setitem(mixed_config["curriculum"]["phase2"], "controllers",
                        {"attacker": {"neural": 1}, "defender": {"rules": 1}, "goalkeeper": {"neural": 1}})
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    teacher = tmp_path / "teacher.pt"
    trainer._save_checkpoint_to(teacher)
    cfg = {"teachers": {1: str(teacher), 2: str(teacher)}, "counterfactual": False, "kl_coef": 5.0,
           "value_coef": 1.0, "epochs": 3, "lr": 1e-3, "batch_size": 512, "rollout_steps": 4000,
           "num_rollouts": 1, "aggregate_cycles": 1, "role_bc": {"goalkeeper": 0.5}, "bc_label_smoothing": 0.01}
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        distill_pretrain(trainer, phase_id=1, cfg=cfg, checkpoint_path=tmp_path / "out.pt")
    text = caplog.text
    n_rows = int(re.search(r"role BC rows: (\d+)", text).group(1))
    before = float(re.search(r"bc loss before=([0-9.]+)", text).group(1))
    after = float(re.search(r"bc loss after=([0-9.]+)", text).group(1))
    after_unweighted = float(re.search(r"bc loss after=[0-9.]+ \(unweighted ([0-9.]+)\)", text).group(1))
    assert n_rows > 0
    assert after < before, (before, after)
    # every keeper row carries the role_bc coefficient 0.5: the plain loss is twice the logged one
    assert after_unweighted == pytest.approx(after / 0.5, abs=2e-3)


def test_role_bc_rows_get_no_counterfactual_copy_and_no_teacher_kl():
    """role_bc with counterfactuals on (2026-12-08): the rules-taught rows
    keep bc_w = coeff and kl_w = 0, and build_copies is told to leave them out
    of the task-id-swapped copies (such a copy would have no teacher)."""
    from footballcoach.ai.ppo.distill_pretrain import attach_role_bc, build_copies, role_bc_rows
    from footballcoach.ai.ppo.bc_sources import source_id
    from footballcoach.ai.obs.schema import GLOBAL_FEATURE_DIM, PLAYER_FEATURE_DIM, MAX_OTHER_PLAYERS
    from footballcoach.ai.ppo.distill import task_id_column
    n = 6
    obs = {"self_feat": torch.zeros(n, PLAYER_FEATURE_DIM), "other_feat": torch.zeros(n, MAX_OTHER_PLAYERS, PLAYER_FEATURE_DIM),
           "global_feat": torch.zeros(n, GLOBAL_FEATURE_DIM)}
    obs["global_feat"][:, task_id_column(2)] = 1.0
    sid = source_id(2, "goalkeeper")
    src = torch.tensor([sid, 0, sid, 0, 0, sid])
    from footballcoach.ai.ppo.bc import BC_LABEL_DIM
    batch = {"bc_sources": src, "bc_labels": torch.zeros(n, BC_LABEL_DIM)}
    mask, _ = role_bc_rows(obs, batch, {"goalkeeper": 2.0})
    assert mask.tolist() == [True, False, True, False, False, True]
    d = build_copies(obs, torch.zeros(n), (1, 2), True, 0.3, counterfactual_rows=~mask)
    attach_role_bc(d, batch, {"goalkeeper": 2.0})
    assert int(d["is_cf"].sum()) == 3                       # only the 3 teacher-taught rows are copied
    assert d["bc_w"][:n].tolist() == [2.0, 0, 2.0, 0, 0, 2.0]
    assert d["kl_w"][:n][mask].tolist() == [0.0, 0.0, 0.0]
    assert float(d["bc_w"][n:].abs().sum()) == 0.0         # copies are never BC-taught


def test_role_bc_off_ball_with_teammate_only_selects_supporting_attackers():
    """Only supporting play: no ball, an outfield teammate, and the teammate
    has it or it is loose after an own-team touch (not pressing the opponents)."""
    from footballcoach.ai.ppo.distill_pretrain import _ball_field, _player_field, role_bc_rows
    from footballcoach.ai.ppo.bc_sources import source_id
    from footballcoach.ai.obs.schema import BALL_FEATURE_DIM, PLAYER_FEATURE_DIM, MAX_OTHER_PLAYERS
    # The filter does not depend on the role: use the keeper's (always configured) BC source.
    sid = source_id(2, "goalkeeper")
    n = 6
    sf = torch.zeros(n, PLAYER_FEATURE_DIM)
    sf[:, _player_field("attacking_direction")] = 1.0
    of = torch.zeros(n, MAX_OTHER_PLAYERS, PLAYER_FEATURE_DIM)
    bf = torch.zeros(n, BALL_FEATURE_DIM)
    for r in range(n):                                       # every row has an outfield teammate in slot 0
        of[r, 0, _player_field("exists")] = 1.0
        of[r, 0, _player_field("is_own_team")] = 1.0
    of[0, 0, _player_field("has_possession")] = 1.0          # 0: teammate on the ball -> yes
    sf[1, _player_field("has_possession")] = 1.0             # 1: I have the ball -> no
    bf[2, _ball_field("is_loose")] = 1.0                     # 2: loose after OUR touch -> yes
    bf[2, _ball_field("last_touch_team_direction")] = 1.0
    bf[3, _ball_field("is_loose")] = 1.0                     # 3: loose after THEIR touch -> no
    bf[3, _ball_field("last_touch_team_direction")] = -1.0
    # 4: an opponent has the ball (nothing set for us) -> no
    of[5, 0, _player_field("is_goalkeeper")] = 1.0           # 5: the only teammate is a keeper -> no
    of[5, 0, _player_field("has_possession")] = 1.0
    mask, coeff = role_bc_rows({"self_feat": sf, "other_feat": of, "ball_feat": bf},
                               {"bc_sources": torch.full((n,), sid)}, {"goalkeeper": (1.5, True)})
    assert mask.tolist() == [True, False, True, False, False, False]
    assert coeff[0] == 1.5


def _neural_keeper_no_keeper_config(mixed_config, monkeypatch, tmp_path):
    """Neural keeper (labelled by its rules AI) and half the phase-2 trials
    without one -- the combination that crashed the 2026-11-19 keeper pretrain
    twice; the session fixture strips no_keeper_prob, so set it here."""
    import json as _json
    zero = {"coeff_start": 0.0, "coeff_end": 0.0, "anneal_fraction": 1.0}
    p2 = mixed_config["curriculum"]["phase2"]
    monkeypatch.setitem(p2, "bc", {"goalkeeper": {"other": zero, "kick": zero, "tackle": zero}})
    monkeypatch.setitem(p2, "controllers", {"attacker": {"rules": 1, "neural": 4}, "defender": {"rules": 3, "neural": 7},
                                            "goalkeeper": {"rules": 1, "neural": 1}})
    monkeypatch.setitem(p2, "scenario_kwargs", {**(p2.get("scenario_kwargs") or {}), "no_keeper_prob": 0.5})
    (tmp_path / "ai_config.json").write_text(_json.dumps(mixed_config))


def test_keeper_pretrain_with_no_keeper_trials_runs(mixed_config, monkeypatch, tmp_path, caplog):
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.distill_pretrain import distill_pretrain
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    for path, value in _PPG_OVERRIDES.items():
        monkeypatch.setitem(mixed_config[path[0]], path[1], value)
    _neural_keeper_no_keeper_config(mixed_config, monkeypatch, tmp_path)
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    teacher = tmp_path / "teacher.pt"
    trainer._save_checkpoint_to(teacher)
    cfg = {"teachers": {1: str(teacher), 2: str(teacher)}, "counterfactual": False, "epochs": 1, "batch_size": 512,
           "rollout_steps": 6000, "num_rollouts": 2, "aggregate_cycles": 2, "role_bc": {"goalkeeper": 1.0},
           "bc_label_smoothing": 0.01}
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        distill_pretrain(trainer, phase_id=1, cfg=cfg, checkpoint_path=tmp_path / "out.pt")
    assert "role BC rows:" in caplog.text and (tmp_path / "out.pt").exists()


def test_ppo_cycle_with_a_neural_keeper_and_no_keeper_trials_runs(mixed_config, monkeypatch, tmp_path, caplog):
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    monkeypatch.setitem(mixed_config["ppo"], "rollout_steps", 3000)
    _neural_keeper_no_keeper_config(mixed_config, monkeypatch, tmp_path)
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[1].frozen_heads)
    trainer.phase_mix = {1: 1.0, 2: 1.0}
    trainer._ppg_interleave_enabled = False
    trainer._eval_n_parallel_workers = 1
    trainer.checkpoint_dir = None
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=3000, phase_id=1)
    assert "goalkeeper=neural" in caplog.text
