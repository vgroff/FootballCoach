"""Kick-gate-factored PPO, pure tensor maths (ai/ppo/kick_gate_factored.py,
agent_plans/kick_gate_factored_plan.md): the gap head recovers Q(s, kick) -
Q(s, no kick); the conditioned advantage is unbiased and lower-variance on
kick rows; the split surrogate equals the joint one at ratio 1 and no longer
lets a clipped gate switch the other heads' gradient off; the masking / grad
scaling matches the trainer's total log-prob."""
from __future__ import annotations

import math

import pytest
import torch

from footballcoach.ai.ppo import kick_gate_factored as kgf


def _no_dual(min_surr, adv):
    return min_surr


def test_config_defaults_and_validation():
    assert kgf.parse_config(None)["mode"] == "off"
    assert kgf.parse_config({"mode": "shadow", "_comment": "x"})["mode"] == "shadow"
    with pytest.raises(ValueError):
        kgf.parse_config({"mode": "maybe"})
    with pytest.raises(ValueError):
        kgf.parse_config({"mode": "on", "gap_lrr": 1e-3})


def test_behaviour_kick_prob_from_the_sampled_log_prob():
    p = torch.tensor([0.2, 0.2, 0.9])
    k = torch.tensor([1.0, 0.0, 0.0])
    lp = torch.where(k > 0.5, p.log(), (1 - p).log())
    torch.testing.assert_close(kgf.behaviour_kick_prob(lp, k), p)


def _synthetic(n=200_000, seed=0):
    """8 states, each with its own P(kick), Q(s, kick), Q(s, no kick); the
    advantage is A = Q(s, k) - V(s) + noise (V = p Q1 + (1-p) Q0)."""
    g = torch.Generator().manual_seed(seed)
    S = 8
    p_s = torch.tensor([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    q1 = torch.randn(S, generator=g) * 1.5
    q0 = torch.randn(S, generator=g) * 0.5
    s = torch.randint(0, S, (n,), generator=g)
    p = p_s[s]
    k = (torch.rand(n, generator=g) < p).float()
    v = p * q1[s] + (1 - p) * q0[s]
    adv = torch.where(k > 0.5, q1[s], q0[s]) - v + torch.randn(n, generator=g) * 1.0
    feats = torch.nn.functional.one_hot(s, S).float()
    return s, p, k, adv, feats, q1 - q0


def test_gap_regression_recovers_q_kick_minus_q_no_kick():
    torch.manual_seed(0)
    s, p, k, adv, feats, true_gap = _synthetic()
    head = kgf.KickGapHead(feats.shape[1], 32)
    assert float(head(feats).detach().abs().max()) == 0.0   # zero init = today's baseline
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    elig = torch.ones_like(k, dtype=torch.bool)
    var = float(adv.var())
    for _ in range(600):
        opt.zero_grad()
        kgf.gap_loss(head(feats), k, p, adv, elig, var).backward()
        opt.step()
    est = torch.stack([head(feats[s == i][:1]).squeeze() for i in range(8)]).detach()
    # The rarest-kick state (p = 0.02) has the fewest informative rows; all within ~0.15.
    torch.testing.assert_close(est, true_gap, atol=0.15, rtol=0)


def test_conditioned_advantage_is_unbiased_given_the_gate_and_cuts_kick_row_variance():
    s, p, k, adv, _, true_gap = _synthetic()
    gap = true_gap[s]
    elig = torch.ones_like(k, dtype=torch.bool)
    ac = kgf.conditioned_advantage(adv, k, p, gap, elig)
    for i in range(8):
        for kv in (0.0, 1.0):
            rows = (s == i) & (k == kv)
            if int(rows.sum()) > 500:
                assert abs(float(ac[rows].mean())) < 0.1          # E[A_cond | s, k] = 0
    kick = k > 0.5
    assert float(ac[kick].var()) < 0.7 * float(adv[kick].var())
    # Ineligible rows keep the plain advantage.
    none = torch.zeros_like(elig)
    torch.testing.assert_close(kgf.conditioned_advantage(adv, k, p, gap, none), adv)


def _losses(theta_g, theta_r, adv, adv_cond, clip=0.2):
    old_total = torch.tensor([-3.0, -2.0, -4.0])
    gate_old = torch.tensor([-1.0, -0.5, -2.0])
    new_total = old_total + theta_g + theta_r
    gate_new = gate_old + theta_g
    w = torch.ones(3)
    split, _ = kgf.split_policy_loss(torch.exp, _no_dual, new_total, old_total, gate_new, gate_old,
                                     adv, adv_cond, w, clip)
    r = torch.exp(new_total - old_total)
    joint = -(torch.min(r * adv, torch.clamp(r, 1 - clip, 1 + clip) * adv)).mean()
    return split, joint


def test_split_surrogate_matches_the_joint_gradient_at_ratio_one():
    adv = torch.tensor([1.0, -0.5, 2.0])
    tg = torch.zeros(3, requires_grad=True)
    tr = torch.zeros(3, requires_grad=True)
    split, joint = _losses(tg, tr, adv, adv)
    gs = torch.autograd.grad(split, (tg, tr))
    gj = torch.autograd.grad(joint, (tg, tr))
    for a, b in zip(gs, gj):
        torch.testing.assert_close(a, b)


def test_a_clipped_gate_no_longer_switches_the_other_heads_off():
    """Joint ratio 1.5 > 1 + clip with A > 0 (the gate moved): the joint
    surrogate gives the rest's parameters zero gradient; the split one still
    trains them (and stops only the gate)."""
    adv = torch.tensor([1.0, 1.0, 1.0])
    tg = torch.full((3,), math.log(1.5), requires_grad=True)
    tr = torch.zeros(3, requires_grad=True)
    split, joint = _losses(tg, tr, adv, adv)
    gj = torch.autograd.grad(joint, (tg, tr))
    gs = torch.autograd.grad(split, (tg, tr))
    assert float(gj[1].abs().sum()) == 0.0                  # starved under the joint clip
    assert float(gs[1].abs().sum()) > 0.0                   # trains under the split
    assert float(gs[0].abs().sum()) == 0.0                  # the gate itself is clipped


def test_gate_term_matches_the_masked_grad_scaled_total():
    cols = torch.randn(4, 15, requires_grad=True)
    old = torch.randn(4, 15)
    mask = torch.ones(4, 15)
    mask[1, 9] = 0.0                                         # kick not possible on row 1
    scale = torch.ones(15)
    scale[9] = 3.0
    new, o = kgf.gate_terms(cols, old, 9, mask, scale)
    torch.testing.assert_close(new.detach(), cols[:, 9].detach() * mask[:, 9])
    torch.testing.assert_close(o, old[:, 9] * mask[:, 9])
    g, = torch.autograd.grad(new.sum(), cols)
    assert torch.equal(g[:, 9], torch.tensor([3.0, 0.0, 3.0, 3.0]))
    assert float(g[:, :9].abs().sum() + g[:, 10:].abs().sum()) == 0.0
    # The product of the two ratios is the joint ratio.
    total_new, total_old = cols.sum(-1), old.sum(-1)
    r = torch.exp(new - o) * torch.exp((total_new - new) - (total_old - o))
    torch.testing.assert_close(r, torch.exp(total_new - total_old))


def test_probe_counts_starved_kick_rows():
    joint = torch.tensor([1.5, 1.5, 0.5, 1.0, 1.5])
    rest = torch.tensor([1.0, 1.5, 1.0, 1.0, 1.0])
    adv = torch.tensor([1.0, 1.0, -1.0, 1.0, 1.0])
    k = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    elig = torch.tensor([True, True, True, True, True])
    st = kgf.probe_stats(joint, rest, adv, adv, k, elig, 0.2)
    # kick rows 0-3: joint zero-grad on 0, 1, 2; rest not zero-grad on 0, 2 -> starved 2.
    assert (st["n"], st["joint_zero"], st["starved"]) == (4.0, 3.0, 2.0)
    out = kgf.summarise_probes([st])
    assert out["starved_pct"] == 50.0 and out["joint_zero_pct"] == 75.0
