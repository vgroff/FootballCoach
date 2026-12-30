"""End-to-end plumbing smoke tests for phase 3 (the 3v3 play-out): one real
PPOTrainer.train() cycle on phase 3 alone (single process), and one through the
batched multi-process path with a phase-2 / phase-3 mix (two worker processes).
Same config-override pattern as test_mixed_phase_training_smoke.py (a temporary
config copy for spawned workers, monkeypatched live dict for this process; never
clear the config cache).

Wiring checks, not training: tiny rollouts, one PPO epoch, no checkpoint.
"""
from __future__ import annotations

import json
import logging

import torch

from footballcoach.ai.config import load_ai_config

_PPO = {"envs_per_process": 4, "batched_rollout": True, "rollout_steps": 600, "n_epochs": 1, "minibatch_size": 256,
        "rollout_eval_trials": 0, "worker_torch_threads": 1}


def _config(tmp_path, monkeypatch, n_processes):
    live = load_ai_config()
    overrides = {("network", "ball_physics_encoder_checkpoint"): None,
                 ("network", "player_physics_encoder_checkpoint"): None,
                 **{("ppo", k): v for k, v in {**_PPO, "n_processes": n_processes}.items()}}
    for path, value in overrides.items():
        node = live
        for key in path[:-1]:
            node = node[key]
        monkeypatch.setitem(node, path[-1], value)
    cfg_path = tmp_path / "ai_config.json"
    cfg_path.write_text(json.dumps(live))
    monkeypatch.setenv("FOOTBALLCOACH_AI_CONFIG_PATH", str(cfg_path))
    return live


def _trainer(frozen_from_phase):
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"))
    trainer.set_frozen_heads(PHASES_BY_ID[frozen_from_phase].frozen_heads)
    trainer._ppg_interleave_enabled = False
    trainer._eval_n_parallel_workers = 1
    trainer.checkpoint_dir = None
    return trainer


def test_one_single_process_phase3_cycle(tmp_path, monkeypatch, caplog):
    _config(tmp_path, monkeypatch, n_processes=1)
    from footballcoach.ai.curriculum.envs import build_role_env
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    trainer = _trainer(3)
    env = build_role_env(PHASES_BY_ID[3])
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(env, total_steps=300, phase_id=3)
    assert trainer._total_steps >= 300
    assert "Training complete" in caplog.text


def test_one_mixed_phase2_phase3_cycle_through_the_batched_workers(tmp_path, monkeypatch, caplog):
    """Two worker processes: do not run next to a live training run."""
    # Short episode caps so every env hits its timeout inside the tiny rollout: with the
    # real 15 s / 60 s caps a random-init policy often ends no phase-3 episode at all,
    # and the per-phase episode row below only appears for completed episodes.
    cfg = _config(tmp_path, monkeypatch, n_processes=2)
    for phase in ("phase2", "phase3"):
        monkeypatch.setitem(cfg["curriculum"][phase], "max_episode_s", 3.0)
    (tmp_path / "ai_config.json").write_text(json.dumps(cfg))
    from footballcoach.ai.curriculum.mix import validate_training_mix
    mix = {2: 1.0, 3: 1.0}
    validate_training_mix(mix)
    trainer = _trainer(2)
    trainer.phase_mix = mix
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=600, phase_id=2)
    text = caplog.text
    assert "phase2=4/8 env slots" in text and "phase3=4/8 env slots" in text
    assert "phase3_playout[" in text
    assert trainer._total_steps >= 600


_SHAPING = {"scale": 1.0, "offside_per_m": 0.01, "behind_per_m": 0.006, "crowd_coef": 0.05, "mark_per_m": 0.008,
            "goalside_per_m": 0.004}


def _with_player_shaping(cfg, monkeypatch, tmp_path):
    monkeypatch.setitem(cfg["reward"]["phase3"].setdefault("shaping", {}), "player", dict(_SHAPING))
    (tmp_path / "ai_config.json").write_text(json.dumps(cfg))


def test_one_single_process_phase3_cycle_with_player_shaping(tmp_path, monkeypatch, caplog):
    cfg = _config(tmp_path, monkeypatch, n_processes=1)
    # Short episodes (more teammate-on-ball rows and finished episodes in one 600-step rollout).
    monkeypatch.setitem(cfg["curriculum"]["phase3"], "max_episode_s", 3.0)
    monkeypatch.setitem(cfg["ppo"], "offball_stats_log", True)
    _with_player_shaping(cfg, monkeypatch, tmp_path)
    from footballcoach.ai.curriculum.envs import build_role_env
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    trainer = _trainer(3)
    env = build_role_env(PHASES_BY_ID[3])
    assert env._player_shaping is not None and env._player_shaping.mark_per_m == _SHAPING["mark_per_m"]
    assert env._offball_stats
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(env, total_steps=600, phase_id=3)   # one full rollout -> one summary
    assert "Training complete" in caplog.text
    assert "offball  phase3" in caplog.text


def test_one_mixed_phase2_phase3_cycle_with_player_shaping(tmp_path, monkeypatch, caplog):
    """Two worker processes (they read the shaping from the config file): do not run next to a live run."""
    cfg = _config(tmp_path, monkeypatch, n_processes=2)
    for phase in ("phase2", "phase3"):
        monkeypatch.setitem(cfg["curriculum"][phase], "max_episode_s", 3.0)
    monkeypatch.setitem(cfg["ppo"], "offball_stats_log", True)
    _with_player_shaping(cfg, monkeypatch, tmp_path)
    trainer = _trainer(2)
    trainer.phase_mix = {2: 1.0, 3: 1.0}
    with caplog.at_level(logging.INFO, logger="footballcoach"):
        trainer.train(None, total_steps=600, phase_id=2)
    assert "phase3_playout[" in caplog.text
    assert "offball  phase3" in caplog.text   # summed across worker processes
    assert trainer._total_steps >= 600
