"""The pass teacher (ai/bc/pass_model.py, role_experts.PassModelExpert) and its
refit rows (distill_pretrain.attach_pass_targets)."""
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


def test_pass_rows_get_the_pass_kick_as_their_kl_target():
    from types import SimpleNamespace

    from footballcoach.ai.ppo.bc import (
        BC_LABEL_DIM, _I_KICK_DIR_X, _I_KICK_DIR_Z, _I_KICK_POWER, _I_PASS, _I_VALID)
    from footballcoach.ai.ppo.distill_pretrain import _player_field, attach_pass_targets
    n = 4
    sf, of = torch.zeros(n, 80), torch.zeros(n, 3, 80)
    sf[[0, 1, 3], _player_field("has_possession")] = 1.0
    of[:3, 0, _player_field("exists")] = of[:3, 0, _player_field("is_own_team")] = 1.0     # row 3: no teammate
    labels = torch.zeros(n, BC_LABEL_DIM)
    labels[[0, 2], _I_PASS] = 1.0
    labels[[0, 1, 2], _I_VALID] = 1.0
    labels[0, _I_KICK_DIR_X], labels[0, _I_KICK_DIR_Z], labels[0, _I_KICK_POWER] = 0.8, 0.6, 0.515
    trainer = SimpleNamespace(kick_power_floor=0.03)

    def data():
        return {"obs": {"self_feat": torch.cat([sf, sf]), "other_feat": torch.cat([of, of])},
                "is_cf": torch.tensor([False] * n + [True] * n), "bc_labels": torch.cat([labels, labels * 0]),
                "bc_pass": torch.zeros(2 * n), "bc_w": torch.zeros(2 * n), "kl_w": torch.ones(2 * n),
                "anchor": {"kick_logit": torch.zeros(2 * n, 1), "kick_power": torch.zeros(2 * n, 1) + 9,
                           "kick_direction": torch.zeros(2 * n, 3), "move_logit": torch.ones(2 * n, 1)}}
    d = data()      # weight 0: the pass rows leave the fit, the carrier's other rows keep the on-ball weight
    attach_pass_targets(trainer, d, {"bc_labels": labels}, 0.0, 4.0)
    assert float(d["bc_pass"].sum()) == 0.0 and d["kl_w"].tolist() == [0.0, 4.0, 1.0, 1.0] + [1.0] * 4
    d = data()
    attach_pass_targets(trainer, d, {"bc_labels": labels}, 5.0, 4.0)
    assert d["bc_pass"].tolist() == [1.0] + [0.0] * 7          # row 2 is off the ball
    assert d["kl_w"].tolist() == [5.0, 4.0, 1.0, 1.0] + [1.0] * 4
    assert torch.sigmoid(d["anchor"]["kick_logit"][0]).item() == pytest.approx(0.98, abs=1e-4)
    assert d["anchor"]["kick_direction"][0].tolist() == pytest.approx([1.0, 0.0, 0.75], abs=1e-5)   # z = tan(pitch)
    assert 0.03 + 0.97 * torch.sigmoid(d["anchor"]["kick_power"][0]).item() == pytest.approx(0.515, abs=1e-4)
    assert d["anchor"]["kick_power"][1].item() == 9.0 and d["anchor"]["move_logit"].eq(1).all()


def test_flat_only_passes_and_player_restriction(tmp_path):
    m = _match()
    path = _model_file(tmp_path, m, 3.0, -3.0)
    a, ex = _expert(m, path, max_pitch_deg=4.0)
    assert 0.0 <= ex.label(a, m).kick_direction[2] <= math.sin(math.radians(4.0)) + 1e-6
    a, ex = _expert(m, path, players=["attacker_2"])
    assert not ex.label(a, m).valid


def test_the_wanted_pass_is_played_only_when_asked(tmp_path):
    from types import SimpleNamespace
    m = _match()
    path = _model_file(tmp_path, m, 3.0, -3.0)
    for play in (False, True):
        a = m.player_by_id("attacker")
        ex = PassModelExpert(a.ai, a.current_order, a, {"model": path, "margin": 0.1}, play=play)
        lab = ex.label(a, m)
        g = SimpleNamespace(kick_this_tick=False, kick_direction=None, kick_power_fraction=0.0, kick_spin_coeffs=np.ones(2))
        ex.override_gating(g)
        assert g.kick_this_tick is play
        if play:
            assert np.allclose(g.kick_direction, lab.kick_direction) and g.kick_power_fraction == lab.kick_power_fraction
            assert g.kick_spin_coeffs is None


def test_ppo_refuses_played_teacher_passes(monkeypatch):
    from footballcoach.ai import config
    from footballcoach.ai.bc import role_experts
    cfg = {"curriculum": {"_comment": "x", "phase2": {"pass_teacher": {"model": "m", "play_prob": 0.5}}}}
    monkeypatch.setattr(config, "load_ai_config", lambda *a, **k: cfg)
    with pytest.raises(ValueError, match="play_prob"):
        role_experts.check_no_played_pass_teacher()
    cfg["curriculum"]["phase2"]["pass_teacher"] = None
    role_experts.check_no_played_pass_teacher()


def test_run_rows_get_the_rules_run_as_their_kl_target():
    from footballcoach.ai.ppo.bc import BC_LABEL_DIM, _I_DIR_X, _I_DIR_Y, _I_EXEC_MOVE, _I_SPRINT, _I_VALID
    from footballcoach.ai.ppo.distill_pretrain import attach_run_targets
    lab = torch.zeros(4, BC_LABEL_DIM)          # 0 = sprints, 1 = stands, 2 = invalid label, 3 = not a run row
    lab[[0, 1, 3], _I_VALID] = 1.0
    lab[[0, 3], _I_EXEC_MOVE] = lab[[0, 3], _I_SPRINT] = 1.0
    lab[:, _I_DIR_X], lab[:, _I_DIR_Y] = 0.6, 0.8

    def data():
        return {"bc_w": torch.tensor([.1, .1, .1, 0.]), "kl_w": torch.tensor([0., 0., 0., 1.]), "bc_labels": lab,
                "bc_run": torch.zeros(4),
                "anchor": {"exec_move_logit": torch.zeros(4, 1), "sprint_logit": torch.zeros(4, 1),
                           "move_direction": torch.ones(4, 2), "kick_logit": torch.ones(4, 1)}}
    d = data()
    attach_run_targets(d, 0.0)
    assert d["bc_run"].sum() == 0 and d["bc_w"][0] > 0                   # off = unchanged
    attach_run_targets(d, 2.0)
    assert d["kl_w"].tolist() == [2., 2., 1., 1.] and d["bc_w"].sum() == 0 and d["bc_run"].tolist() == [1., 1., 0., 0.]
    assert torch.sigmoid(d["anchor"]["exec_move_logit"]).reshape(-1).tolist() == pytest.approx([.98, .02, .5, .5], abs=1e-4)
    assert torch.allclose(d["anchor"]["move_direction"][:2], torch.tensor([[.6, .8], [.6, .8]]))
    assert d["anchor"]["move_direction"][2:].eq(1).all()
    assert torch.sigmoid(d["anchor"]["kick_logit"][:2]).reshape(-1).tolist() == pytest.approx([.02, .02], abs=1e-4)  # no armed kick
    assert d["anchor"]["kick_logit"][2:].eq(1).all()


def test_slice_parts_gives_the_concatenated_rows():
    from footballcoach.ai.ppo.distill_pretrain import _DATA_DICTS, _DATA_TENSORS, _slice, concat_data, slice_parts

    def part(a, n):
        x = torch.arange(a, a + n).float()
        return {**{k: x.clone() for k in _DATA_TENSORS}, **{d: {"v": x[:, None] * 2} for d in _DATA_DICTS}}
    parts = [part(0, 5), part(5, 3), part(8, 4)]
    idx = torch.tensor([11, 0, 6, 4, 8])
    got, want = slice_parts(parts, idx, "cpu"), _slice(concat_data(parts), idx.sort().values, "cpu")
    order = got["returns"].argsort()
    for k in want:
        if isinstance(want[k], dict):
            assert torch.equal(got[k]["v"][order], want[k]["v"])
        else:
            assert torch.equal(got[k][order], want[k]), k


def test_held_label_reproduces_the_order_and_leaves_the_match_alone():
    """The held action ends up closer to the order's own six ticks than the order's one-tick output does."""
    import copy

    from footballcoach.ai.bc.held_label import _reference, _roll, held_movement
    from footballcoach.engine.movement import SpeedMode
    from footballcoach.mathutils.vector3 import Vector3
    from footballcoach.orders import GetPossessionOrder, MoveOrder
    m = _match()
    b = m.player_by_id("attacker_2")
    b.velocity = Vector3(-4.0, 3.0, 0.0)
    m.ball.possessed_by = None
    m.ball.velocity = Vector3(6.0, 5.0, 0.0)
    before, rng = (copy.copy(vars(b)), copy.copy(vars(m.ball))), m.rng.getstate()
    for order in (GetPossessionOrder(sprint=True), MoveOrder(target_position=b.position + Vector3(3.0, -2.0, 0.0), sprint=True)):
        go, sprint, x, y = held_movement(b, m, order, 6)
        assert (dict(vars(b)), dict(vars(m.ball))) == before and m.rng.getstate() == rng
        ref = _reference(b, m, order, 6)
        mode = SpeedMode.STANDSTILL if go < .5 else SpeedMode.SPRINT if sprint > .5 else SpeedMode.JOG
        end = _roll(b, Vector3(x, y, 0.0), mode, 6, m)
        stand = _roll(b, Vector3(x, y, 0.0), SpeedMode.STANDSTILL, 6, m)
        err = lambda e: math.hypot(e[0] - ref[0], e[1] - ref[1])
        assert err(end) < 0.25 and err(end) <= err(stand) + 1e-9


def test_lr_falls_within_a_cycle_only_when_asked():
    from footballcoach.ai.ppo.distill_pretrain import cycle_lr_factor
    assert [cycle_lr_factor(i, 11, 1.0) for i in (0, 5, 10)] == [1.0, 1.0, 1.0]
    assert [cycle_lr_factor(i, 11, 0.1) for i in (0, 5, 10)] == pytest.approx([1.0, 0.55, 0.1])


def test_the_kl_cap_tames_only_taught_rows():
    """Gradient of a capped taught row = plain gradient / (1 + kl / cap); plain rows keep theirs exactly."""
    from footballcoach.ai.ppo.distill_pretrain import minibatch_loss
    from types import SimpleNamespace

    from footballcoach.ai.ppo import distill_pretrain as dp

    class T:
        execution_net = SimpleNamespace(**{k: torch.zeros(1) for k in dp._SPREAD_KEYS})
        _kick_spin_frozen = True

        def _ppg_kl_penalty(self, d, e, anchor, g, actions, exists, row_weights, return_per_row=False, **kw):
            per = e.x ** 2
            m = (per * row_weights).sum() / row_weights.sum()
            return (m, {}, per.detach(), {}) if return_per_row else (m, {})
    x = torch.tensor([10.0, 10.0, 1.0], requires_grad=True)
    e = SimpleNamespace(x=x, value=torch.zeros(3, 1), kick_spin=torch.zeros(3, 2), kick_logit=torch.zeros(3, 1))
    mb = {"obs": {"exists_mask": None}, "anchor": {}, "actions": {"kick": torch.zeros(3, 1)}, "kl_w": torch.ones(3),
          "bc_w": torch.zeros(3), "value_w": torch.zeros(3), "returns": torch.zeros(3),
          "bc_run": torch.tensor([1.0, 0.0, 0.0]), "bc_pass": torch.zeros(3)}
    grads = {}
    orig = dp._student_forward
    dp._student_forward = lambda *a, **k: (None, e)
    import footballcoach.ai.ppo.bc as bc
    mag, edge = bc.direction_magnitude_reg, bc.bounded_head_edge_penalty
    bc.direction_magnitude_reg = bc.bounded_head_edge_penalty = lambda *a, **k: torch.zeros(())
    try:
        for cap in (None, 10.0):
            loss = minibatch_loss(T(), mb, 1.0, 1.0, 0.0, taught_row_kl_cap=cap)[0]
            grads[cap] = torch.autograd.grad(loss, x)[0]
    finally:
        dp._student_forward, bc.direction_magnitude_reg, bc.bounded_head_edge_penalty = orig, mag, edge
    assert grads[10.0][0].item() == pytest.approx(grads[None][0].item() / 11.0)      # kl 100, cap 10
    assert torch.allclose(grads[10.0][1:], grads[None][1:])


def test_no_rules_label_while_the_ball_is_loose_from_my_own_touch():
    """skip_own_loose_ball: invalid while the ball is loose from the labelled player's own touch, the usual label
    from a team-mate's touch or with the flag off."""
    from footballcoach.ai.bc.role_experts import RulesExpert
    from footballcoach.mathutils.vector3 import Vector3
    m = _match()
    b = m.player_by_id("attacker_2")
    m.ball.possessed_by = None
    m.ball.velocity = Vector3(3.0, 0.0, 0.0)
    m.ball.position = b.position + Vector3(1.0, 0.0, 0.0)
    for skip, toucher, valid in ((True, "attacker_2", False), (True, "attacker", True), (False, "attacker_2", True)):
        ex = RulesExpert(b.ai, b.current_order, b)
        ex.skip_own_loose_ball = skip
        m.ball.last_touched_by_player_id = toucher
        assert bool(ex.label(b, m).valid) == valid, (skip, toucher)


def test_the_per_head_cap_tames_each_head_on_its_own():
    """taught_kl_cap_per_head: on a taught row head h's gradient = plain / (1 + kl_h / cap), whatever the other heads'
    KL; plain rows keep theirs exactly."""
    from footballcoach.ai.ppo.distill_pretrain import minibatch_loss
    from types import SimpleNamespace

    from footballcoach.ai.ppo import distill_pretrain as dp

    class T:
        execution_net = SimpleNamespace(**{k: torch.zeros(1) for k in dp._SPREAD_KEYS})
        _kick_spin_frozen = True

        def _ppg_kl_penalty(self, d, e, anchor, g, actions, exists, row_weights, return_per_row=False,
                            head_row_weights=None, **kw):
            heads = {"kick_dir": e.x ** 2, "kick": e.y ** 2}
            if head_row_weights:
                heads = {k: v * head_row_weights[k] for k, v in heads.items()}
            per = sum(heads.values())
            m = (per * row_weights).sum() / row_weights.sum()
            return (m, {}, per.detach(), {k: v.detach() for k, v in heads.items()}) if return_per_row else (m, {})
    x = torch.tensor([10.0, 10.0], requires_grad=True)     # kick_dir KL 100 on both rows
    y = torch.tensor([1.0, 1.0], requires_grad=True)       # kick KL 1
    e = SimpleNamespace(x=x, y=y, value=torch.zeros(2, 1), kick_spin=torch.zeros(2, 2), kick_logit=torch.zeros(2, 1))
    mb = {"obs": {"exists_mask": None}, "anchor": {}, "actions": {"kick": torch.zeros(2, 1)}, "kl_w": torch.ones(2),
          "bc_w": torch.zeros(2), "value_w": torch.zeros(2), "returns": torch.zeros(2),
          "bc_run": torch.zeros(2), "bc_pass": torch.tensor([1.0, 0.0])}
    grads = {}
    orig = dp._student_forward
    dp._student_forward = lambda *a, **k: (None, e)
    import footballcoach.ai.ppo.bc as bc
    mag, edge = bc.direction_magnitude_reg, bc.bounded_head_edge_penalty
    bc.direction_magnitude_reg = bc.bounded_head_edge_penalty = lambda *a, **k: torch.zeros(())
    try:
        for cap in (None, 10.0):
            loss = minibatch_loss(T(), mb, 1.0, 1.0, 0.0, taught_row_kl_cap=cap, taught_kl_cap_per_head=True)[0]
            grads[cap] = torch.autograd.grad(loss, (x, y))
    finally:
        dp._student_forward, bc.direction_magnitude_reg, bc.bounded_head_edge_penalty = orig, mag, edge
    (gx0, gy0), (gx, gy) = grads[None], grads[10.0]
    assert gx[0].item() == pytest.approx(gx0[0].item() / 11.0)      # kl 100, cap 10
    assert gy[0].item() == pytest.approx(gy0[0].item() / 1.1)       # kl 1: nearly untouched
    assert gx[1].item() == pytest.approx(gx0[1].item()) and gy[1].item() == pytest.approx(gy0[1].item())


def test_epoch_rows_repeat_the_on_ball_rows_across_parts():
    from footballcoach.ai.ppo.distill_pretrain import _player_field, epoch_rows

    def part(n, on_ball, cf=()):
        sf, of = torch.zeros(n, 80), torch.zeros(n, 3, 80)
        of[:, 0, _player_field("exists")] = of[:, 0, _player_field("is_own_team")] = 1.0
        sf[list(on_ball), _player_field("has_possession")] = 1.0
        is_cf = torch.zeros(n, dtype=torch.bool)
        is_cf[list(cf)] = True
        return {"returns": torch.zeros(n), "is_cf": is_cf, "obs": {"self_feat": sf, "other_feat": of}}
    parts = [part(4, [1], cf=[3]), part(3, [0, 2])]
    parts[0]["obs"]["self_feat"][3, _player_field("has_possession")] = 1.0     # a counterfactual copy: not repeated
    assert epoch_rows(parts, 1).tolist() == list(range(7))
    assert sorted(epoch_rows(parts, 3).tolist()) == sorted(list(range(7)) + [1, 4, 6] * 2)


def test_soft_label_below_the_margin_is_the_best_kick_with_a_soft_probability(tmp_path):
    m = _match()
    a, ex = _expert(m, _model_file(tmp_path, m, -3.0, 3.0), soft_temperature=0.05)
    lab = ex.label(a, m)
    assert lab.valid and 0.0 < lab.pass_ < 0.5 and lab.kick_this_tick == lab.pass_
    assert np.linalg.norm(lab.kick_direction) == pytest.approx(1.0, abs=1e-5)
    assert ex._kick is None                                   # below the margin: never played
    m = _match()
    a, ex = _expert(m, _model_file(tmp_path, m, 3.0, -3.0), soft_temperature=0.05)
    lab = ex.label(a, m)
    assert lab.valid and lab.pass_ > 0.5 and ex._kick is not None
    assert pass_teacher_config.__doc__ and "soft_temperature" in pass_teacher_config.__doc__


def test_soft_rows_teach_the_gate_only_where_they_beat_the_teacher():
    from types import SimpleNamespace

    from footballcoach.ai.ppo.bc import BC_LABEL_DIM, _I_KICK_DIR_X, _I_KICK_POWER, _I_PASS, _I_VALID
    from footballcoach.ai.ppo.distill_pretrain import SOFT_PASS_ROW, _player_field, attach_pass_targets
    n = 4
    sf, of = torch.zeros(n, 80), torch.zeros(n, 3, 80)
    sf[[0, 1, 2], _player_field("has_possession")] = 1.0                  # row 3: off the ball
    of[:, 0, _player_field("exists")] = of[:, 0, _player_field("is_own_team")] = 1.0
    labels = torch.zeros(n, BC_LABEL_DIM)
    labels[:, _I_VALID] = 1.0
    labels[:, _I_PASS] = torch.tensor([1.0, 0.3, 0.3, 0.3])
    labels[:, _I_KICK_DIR_X], labels[:, _I_KICK_POWER] = 1.0, 0.5
    d = {"obs": {"self_feat": sf, "other_feat": of}, "is_cf": torch.zeros(n, dtype=torch.bool), "bc_labels": labels,
         "bc_pass": torch.zeros(n), "bc_w": torch.zeros(n), "kl_w": torch.ones(n),
         "anchor": {"kick_logit": torch.tensor([[-3.0], [0.0], [-3.0], [-3.0]]), "kick_power": torch.zeros(n, 1) + 9,
                    "kick_direction": torch.zeros(n, 3)}}
    attach_pass_targets(SimpleNamespace(kick_power_floor=0.03), d, {"bc_labels": labels}, 5.0, 4.0)
    assert d["bc_pass"].tolist() == [1.0, 0.0, SOFT_PASS_ROW, 0.0]       # row 1: the teacher kicks more (a shot)
    assert d["kl_w"].tolist() == [5.0, 4.0, 4.0, 1.0]                    # soft rows keep the on-ball weight
    g = torch.sigmoid(d["anchor"]["kick_logit"]).reshape(-1).tolist()
    assert g[0] == pytest.approx(0.98, abs=1e-4) and g[1] == pytest.approx(0.5) and g[2] == pytest.approx(0.3, abs=1e-5)
    assert d["anchor"]["kick_direction"][2].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert d["anchor"]["kick_power"][1].item() == 9.0 and d["anchor"]["kick_power"][3].item() == 9.0
