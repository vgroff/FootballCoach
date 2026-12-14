"""The pass teacher (ai/bc/pass_model.py, role_experts.PassModelExpert) and its
refit rows (distill_pretrain.attach_pass_bc)."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from footballcoach.ai.bc.pass_model import PassNet, kick_features, state_features
from footballcoach.ai.bc.role_experts import PassModelExpert, pass_teacher_config
from footballcoach.ui.scenarios import build_1v2_scenario


def _match(seed=3):
    return build_1v2_scenario(0.3, sim_dt_s=0.04, seed=seed, second_attacker_prob=1.0, no_keeper_prob=0.0,
                              second_attacker_onside_prob=1.0)


def _slots(m):
    return {"carrier": m.player_by_id("attacker"), "mate": m.player_by_id("attacker_2"),
            "defender": m.player_by_id("defender"), "keeper": m.player_by_id("keeper")}


def _model_file(tmp_path, m, goal_bias, own_bias):
    sf, frame = state_features(_slots(m), 1, -1.0, 0.2, 52.5)
    k = kick_features(frame, np.zeros(1), np.zeros(1), np.full(1, .5), 1, 52.5)
    nets = {}
    for name, n_in, n_out, b in (("K", len(sf) + 1 + k.shape[1], 2, goal_bias), ("O", len(sf), 1, own_bias)):
        net = PassNet(n_in, n_out, 8)
        with torch.no_grad():
            net.n[-1].weight.zero_()
            net.n[-1].bias.fill_(b)
        nets[name] = [net.state_dict()] * 2     # an ensemble: its spread is the pessimism
    p = tmp_path / f"pm_{goal_bias}_{own_bias}.pt"
    torch.save(nets, p)
    return str(p)


def _expert(m, path, **kw):
    a = m.player_by_id("attacker")
    return a, PassModelExpert(a.ai, a.current_order, a, {"model": path, "margin": 0.1, **kw})


def test_label_is_the_kick_when_the_model_prefers_a_pass(tmp_path):
    m = _match()
    a, ex = _expert(m, _model_file(tmp_path, m, 3.0, -3.0))
    lab = ex.label(a, m)
    assert lab.valid and lab.pass_ == 1.0 and lab.kick_this_tick == 1.0
    assert np.linalg.norm(lab.kick_direction) == pytest.approx(1.0, abs=1e-5)
    assert 0.1 <= lab.kick_power_fraction <= 0.9
    assert m.ball.possessed_by == "attacker" and a.kick_count == 0      # the real match is untouched


def test_no_label_when_own_play_is_better_or_the_mate_is_offside(tmp_path):
    m = _match()
    a, ex = _expert(m, _model_file(tmp_path, m, -3.0, 3.0))
    assert not ex.label(a, m).valid
    m = _match()
    a, ex = _expert(m, _model_file(tmp_path, m, 3.0, -3.0))
    b, d = m.player_by_id("attacker_2"), m.player_by_id("defender")
    from footballcoach.engine.offside import attacking_direction_sign
    sg = attacking_direction_sign(a.team)
    b.position = b.position.with_z(b.position.z)
    b.position = type(b.position)(sg * 51.0, b.position.y, b.position.z)
    d.position = type(d.position)(sg * 20.0, d.position.y, d.position.z)
    assert not ex.label(a, m).valid


def test_kick_features_mirror_invariance():
    """The other attacking direction (pitch rotated 180 degrees) gives the same features."""
    frame = {"carrier": (30., 2., 1., 0.), "mate": (32., 9., 2., 0.), "defender": (36., 4., 0., 1.), "keeper": (51., 0., 0., 0.)}
    y, p, w = np.array([.3, -.2]), np.array([.02, .4]), np.array([.4, .6])
    np.testing.assert_allclose(kick_features(frame, y, p, w, 1, 52.5), kick_features(frame, y + math.pi, p, w, -1, 52.5), atol=1e-5)


def test_pass_teacher_config_is_off_by_default():
    assert pass_teacher_config("no_such_phase") is None


def test_pass_rows_train_only_the_kick_groups():
    from footballcoach.ai.ppo.bc import GROUP_ROW_COLUMNS, _I_PASS, _I_VALID, BC_LABEL_DIM
    from footballcoach.ai.ppo.distill_pretrain import _player_field, attach_pass_bc
    n = 4
    sf = torch.zeros(n, 80)
    sf[[0, 1], _player_field("has_possession")] = 1.0
    labels = torch.zeros(n, BC_LABEL_DIM)
    labels[[0, 2], _I_PASS] = 1.0
    labels[[0, 1, 2], _I_VALID] = 1.0
    data = {"obs": {"self_feat": torch.cat([sf, sf])}, "is_cf": torch.tensor([False] * n + [True] * n),
            "bc_pass": torch.zeros(2 * n), "bc_w": torch.zeros(2 * n), "kl_w": torch.ones(2 * n)}
    attach_pass_bc(data, {"bc_labels": labels}, 0.0)
    assert float(data["bc_w"].sum()) == 0.0
    attach_pass_bc(data, {"bc_labels": labels}, 0.5)
    assert data["bc_pass"].tolist() == [1.0] + [0.0] * 7
    assert data["bc_w"].tolist() == [0.5] + [0.0] * 7
    assert data["kl_w"].tolist() == [0.0] + [1.0] * 7
    assert [g for g in GROUP_ROW_COLUMNS if g.startswith("kick")] == ["kick_gate", "kick_power", "kick_aim"]
