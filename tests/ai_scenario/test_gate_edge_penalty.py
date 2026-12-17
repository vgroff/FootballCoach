"""Gate edge penalty (bc.gate_logit_edge_penalty) and the refit's gate target cap
(distill_pretrain.cap_gate_targets): zero inside the band, a pull back outside,
only the four execution gates."""
from __future__ import annotations

import math
import types

import pytest
import torch

from footballcoach.ai.ppo.bc import GATE_LOGIT_KEYS, gate_logit_bound, gate_logit_edge_penalty
from footballcoach.ai.ppo.distill_pretrain import cap_gate_targets


def _heads(values):
    return types.SimpleNamespace(**{k: torch.tensor(values, dtype=torch.float32, requires_grad=True)
                                    for k in GATE_LOGIT_KEYS})


def test_bound_is_the_logit_of_one_minus_p():
    assert gate_logit_bound(1e-4) == pytest.approx(math.log(9999.0))
    assert torch.sigmoid(torch.tensor(gate_logit_bound(1e-3))).item() == pytest.approx(1 - 1e-3, rel=1e-6)


def test_zero_value_and_gradient_inside_the_band():
    h = _heads([-9.0, 0.0, 3.0, 9.2])
    pen, stats = gate_logit_edge_penalty(h, 1.0, 1e-4, return_stats=True)
    assert pen.item() == 0.0
    pen.backward()
    for k in GATE_LOGIT_KEYS:
        assert torch.equal(getattr(h, k).grad, torch.zeros(4))
        assert stats[k].item() == 0.0


def test_pull_back_outside_the_band_on_both_sides():
    b = gate_logit_bound(1e-4)
    h = _heads([-20.0, 0.0, b + 2.0])
    pen, stats = gate_logit_edge_penalty(h, 0.5, 1e-4, return_stats=True)
    per_gate = ((20.0 - b) ** 2 + 2.0 ** 2) / 3
    assert pen.item() == pytest.approx(0.5 * 4 * per_gate, rel=1e-5)
    pen.backward()
    g = h.kick_logit.grad
    assert g[0] < 0 and g[1] == 0 and g[2] > 0      # descending the loss moves both ends inwards
    assert stats["kick_logit"].item() == pytest.approx(2 / 3)


def test_off_is_an_inert_zero():
    assert gate_logit_edge_penalty(_heads([-50.0, 50.0]), 0.0, 1e-4).item() == 0.0


def test_target_cap_only_touches_the_gates():
    anchor = {k: torch.tensor([-30.0, 1.0, 30.0]) for k in GATE_LOGIT_KEYS}
    anchor["pass_logit"] = torch.tensor([-30.0, 1.0, 30.0])
    out = cap_gate_targets(anchor, 1e-3)
    b = gate_logit_bound(1e-3)
    for k in GATE_LOGIT_KEYS:
        assert torch.allclose(out[k], torch.tensor([-b, 1.0, b]))
    assert torch.equal(out["pass_logit"], anchor["pass_logit"])
    assert cap_gate_targets(anchor, 0.0) is anchor


def test_a_ppo_update_pulls_the_gates_in_and_logs_them(tmp_path, monkeypatch):
    """Through the REAL _ppo_update: the same weights updated with the penalty
    off / on (a tight band, so most rows are outside) -- on ends with smaller
    gate logits on the same rows, and the update reports the gates."""
    import copy
    from tests.ai_scenario.test_dual_clip_ppo import (_ROLLOUT_STEPS, _build_batch_with_forced_ratio_blowup,
                                                      _make_fast_trainer)
    from footballcoach.ai.ppo.distill_pretrain import _student_forward
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    t_off = _make_fast_trainer(n_epochs=2, minibatch_size=_ROLLOUT_STEPS + 5)
    batch = _build_batch_with_forced_ratio_blowup(t_off, log_prob_offset=0.0)
    t_on = copy.deepcopy(t_off)
    t_on.gate_logit_edge_penalty_coef, t_on.gate_logit_edge_p = 5.0, 0.45
    m_off = t_off._ppo_update(copy.deepcopy(batch), progress=0.0)
    m_on = t_on._ppo_update(copy.deepcopy(batch), progress=0.0)
    assert "gate_out" in m_on["bounded_heads"] and m_on["bounded_heads"]["gate_penalty"] > 0.0
    assert m_off["bounded_heads"]["gate_penalty"] == 0.0
    obs = {k[len("obs/"):]: v[:200] for k, v in batch.items() if k.startswith("obs/")}
    with torch.no_grad():
        _, e_off = _student_forward(t_off, obs)
        _, e_on = _student_forward(t_on, obs)
    tot = lambda e: sum(float(torch.relu(getattr(e, k).abs() - gate_logit_bound(0.45)).pow(2).mean())
                        for k in GATE_LOGIT_KEYS)
    assert tot(e_on) < tot(e_off)
