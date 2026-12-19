"""Selector teacher for the main network's refit (specialists/refit.py): which
rows it labels, that only the kick heads of those rows change, that the labels
are the specialists' own mean kick in the anchor's head space, and the spin
KL switch."""
from __future__ import annotations

import dataclasses
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from footballcoach.ai.config import load_ai_config
from footballcoach.ai.obs.schema import MAX_OTHER_PLAYERS, GlobalFeatures, PlayerFeatures
from footballcoach.ai.ppo.distill import task_id_column
from footballcoach.ai.ppo.distill_pretrain import _player_field, build_copies, kl_globals
from footballcoach.ai.specialists import RUN_ARMS, SPECIALISTS
from footballcoach.ai.specialists.refit import SelectorTeacher, attach_selector_targets, label_rows

P = len(dataclasses.fields(PlayerFeatures))
G = len(dataclasses.fields(GlobalFeatures))

# (phase, has ball, teammate: None / "onside" / "offside" / "keeper") -> (label at min 2, at min 1)
CASES = [
    (2, True, "onside", (True, True)),
    (2, True, "offside", (False, False)),
    (2, True, None, (False, True)),
    (2, True, "keeper", (False, True)),     # the own goalkeeper is never the runner
    (1, True, "onside", (False, False)),    # phase 1 rows are not the specialists'
    (2, False, "onside", (False, False)),   # off the ball
]


def _synthetic_obs():
    n = len(CASES)
    sf = torch.zeros(n, P)
    of = torch.zeros(n, MAX_OTHER_PLAYERS, P)
    gf = torch.zeros(n, G)
    f = _player_field
    for i, (phase, ball, mate, _) in enumerate(CASES):
        gf[i, task_id_column(phase)] = 1.0
        sf[i, f("has_possession")] = float(ball)
        of[i, 0, f("exists")] = 1.0                       # an opponent, always
        of[i, 0, f("offside_line_dist")] = 0.5            # (an opponent's own line: must not matter)
        if mate is not None:
            of[i, 1, f("exists")] = 1.0
            of[i, 1, f("is_own_team")] = 1.0
            of[i, 1, f("is_goalkeeper")] = float(mate == "keeper")
            of[i, 1, f("offside_line_dist")] = 0.1 if mate == "offside" else -0.1
    return {"self_feat": sf, "other_feat": of, "global_feat": gf,
            "exists_mask": (of[:, :, f("exists")] > 0.5).float(), "ball_feat": torch.zeros(n, 4)}


def test_label_rows_are_the_carriers_phase2_states_with_an_onside_teammate():
    obs = _synthetic_obs()
    assert label_rows(obs, 2).tolist() == [c[3][0] for c in CASES]
    assert label_rows(obs, 1).tolist() == [c[3][1] for c in CASES]


class _FakeTeacher:
    """label(): row i's kick = (100 + i) everywhere, choice cycles."""
    def __init__(self):
        self.seen = None

    def label(self, obs, batch_size=4096):
        n = len(obs["self_feat"])
        self.seen = obs
        v = 100.0 + torch.arange(n, dtype=torch.float32).unsqueeze(1)
        return {"choice": torch.arange(n) % len(SPECIALISTS), "scores": torch.zeros(n, 3),
                "kick_direction": v.repeat(1, 3), "kick_power": v.clone(), "kick_spin": v.repeat(1, 2)}


def test_only_the_selected_rows_kick_heads_change():
    obs = _synthetic_obs()
    n = len(CASES)
    data = build_copies(obs, torch.zeros(n), (1, 2), counterfactual=True, counterfactual_weight=1.0)
    m = len(data["returns"])
    g = torch.Generator().manual_seed(0)
    data["anchor"] = {"kick_direction": torch.randn(m, 3, generator=g), "kick_power": torch.randn(m, 1, generator=g),
                      "kick_spin": torch.randn(m, 2, generator=g), "kick_logit": torch.randn(m, 1, generator=g),
                      "move_direction": torch.randn(m, 2, generator=g)}
    data["bc_pass"][0] = 0.0
    before = {k: v.clone() for k, v in data["anchor"].items()}
    kl_before = data["kl_w"].clone()
    teacher = _FakeTeacher()
    st = attach_selector_targets(data, teacher, weight=4.0, min_attackers=2)
    want = torch.tensor([c[3][0] for c in CASES] + [False] * (m - n))       # real rows first, cf copies untouched
    assert st["rows"] == int(want.sum()) == 1
    assert torch.equal(data["bc_kick"] > 0, want)
    assert torch.equal(data["kl_w"], torch.where(want, torch.tensor(4.0), kl_before))
    for k in ("kick_logit", "move_direction"):                              # the gate and the rest: the network teacher
        assert torch.equal(data["anchor"][k], before[k]), k
    for k in ("kick_direction", "kick_power", "kick_spin"):
        assert torch.equal(data["anchor"][k][~want], before[k][~want]), k
        assert torch.all(data["anchor"][k][want] == 100.0), k
    assert len(teacher.seen["self_feat"]) == 1


def test_pass_teacher_rows_are_left_to_the_pass_teacher():
    obs = _synthetic_obs()
    data = build_copies(obs, torch.zeros(len(CASES)), (1, 2), counterfactual=False, counterfactual_weight=1.0)
    m = len(data["returns"])
    data["anchor"] = {"kick_direction": torch.zeros(m, 3), "kick_power": torch.zeros(m, 1)}
    data["bc_pass"][0] = 1.0
    assert attach_selector_targets(data, _FakeTeacher(), weight=4.0)["rows"] == 0
    assert data["bc_kick"].sum() == 0


def test_spin_joins_the_refit_kl_only_when_asked():
    net = SimpleNamespace(**{k: torch.zeros(1) for k in ("move_dir_log_kappa", "kick_dir_log_kappa",
                                                          "kick_dir_z_log_std", "kick_power_log_std",
                                                          "kick_spin_log_std")})
    tr = SimpleNamespace(execution_net=net, _kick_spin_frozen=False)
    assert "kick_spin_log_std" not in kl_globals(tr)
    tr._distill_fit_kick_spin = True
    assert "kick_spin_log_std" in kl_globals(tr)
    tr._kick_spin_frozen = True
    assert "kick_spin_log_std" not in kl_globals(tr)


@pytest.fixture
def real():
    """A real SelectorTeacher (bypassing the checkpoint load) on fresh
    specialists, and real carrier obs from a 2v2 trial's takeovers."""
    from footballcoach.ai.curriculum.envs import build_role_env
    from footballcoach.ai.curriculum.phases import PHASE_2_1V2
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    from footballcoach.ai.specialists.episode import run_episode
    from footballcoach.ai.specialists.policy import specialists_from_trainer
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"), inference_only=True)
    cfg = dict(load_ai_config()["specialists"], takeover_prob=1.0, run_kick_conditioned=False)
    teacher = object.__new__(SelectorTeacher)
    main = PPOTrainer.from_config(device=torch.device("cpu"), inference_only=True)
    main.decision_net.load_state_dict(trainer.decision_net.state_dict())
    main.execution_net.load_state_dict(trainer.execution_net.state_dict())
    teacher.trainer, teacher.policies = main, specialists_from_trainer(main, cfg, SPECIALISTS)
    teacher.iteration = 0
    rows = []
    for seed in range(4):
        env = build_role_env(PHASE_2_1V2)
        env.scenario_kwargs = {**env.scenario_kwargs, "second_attacker_prob": 1.0}
        rec = run_episode(env, main._sample_action, teacher.policies, lambda n: "shooter", cfg,
                          rng=random.Random(seed), seed=seed, deterministic=True)
        if rec is not None:
            rows.append(rec["kicker_obs"])
    assert rows
    obs = {k: torch.as_tensor(np.stack([r[k] for r in rows])) for k in rows[0]}
    return trainer, teacher, obs


def test_untouched_specialists_label_exactly_the_teacher_anchor(real):
    from footballcoach.ai.ppo.distill_pretrain import _teacher_obs
    trainer, teacher, obs = real
    lab = teacher.label(obs)
    anc = trainer._ppg_snapshot_anchor(_teacher_obs(obs, False), 4096)
    for k in ("kick_direction", "kick_power", "kick_spin"):
        if k in anc:
            torch.testing.assert_close(lab[k], anc[k].cpu(), rtol=0, atol=1e-6)


def test_selector_choice_is_the_best_outcome_and_needs_a_teammate_for_a_run(real):
    _, teacher, obs = real
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for i, n in enumerate(SPECIALISTS):                 # passer > wildcard > shooter, and distinct kicks
            teacher.policies[n].extras.outcome_value[2].weight.zero_()
            teacher.policies[n].extras.outcome_value[2].bias.fill_({"passer": 1.0, "wildcard": 0.5}.get(n, 0.0))
            for p in teacher.policies[n].ex.parameters():
                p.add_(0.02 * torch.randn(p.shape, generator=g))
    lab = teacher.label(obs)
    assert all(SPECIALISTS[int(c)] == "passer" for c in lab["choice"])
    e, _, _ = teacher.policies["passer"]._forward(obs)
    w, _, _ = teacher.policies["wildcard"]._forward(obs)
    for k in ("kick_direction", "kick_power"):
        torch.testing.assert_close(lab[k], getattr(e, k).detach().cpu(), rtol=0, atol=1e-6)
        assert not torch.allclose(lab[k], getattr(w, k).detach().cpu(), atol=1e-4), k
    alone = {k: v.clone() for k, v in obs.items()}         # hide every outfield teammate
    of = alone["other_feat"]
    mate = ((of[:, :, _player_field("exists")] > 0.5) & (of[:, :, _player_field("is_own_team")] > 0.5)
            & (of[:, :, _player_field("is_goalkeeper")] < 0.5))
    assert bool(mate.any(dim=1).all())
    of[mate] = 0.0
    alone["exists_mask"] = alone["exists_mask"].masked_fill(mate, 0)
    lab = teacher.label(alone)
    assert all(SPECIALISTS[int(c)] == "shooter" for c in lab["choice"])
    e, _, _ = teacher.policies["shooter"]._forward(alone)
    torch.testing.assert_close(lab["kick_direction"], e.kick_direction.detach().cpu(), rtol=0, atol=1e-6)


def test_refit_gate_bound_can_follow_the_ppo_edge_band():
    from footballcoach.ai.ppo.distill_pretrain import gate_target_bound
    tr = SimpleNamespace(gate_logit_edge_p=0.003)
    assert gate_target_bound(tr, "edge_p") == 0.003
    assert gate_target_bound(tr, 0.01) == 0.01
    assert gate_target_bound(tr, None) == 0.0
    with pytest.raises(ValueError):
        gate_target_bound(tr, "edge")
    from footballcoach.ai.config import load_ai_config
    assert load_ai_config()["distill_pretrain"]["gate_target_bound_p"] == "edge_p"
