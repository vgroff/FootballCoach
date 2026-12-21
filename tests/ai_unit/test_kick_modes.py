"""Kick modes (ppo.kick_modes; agent_plans/kick_specialists_plan.md "Kick modes").

M copies of the kick direction / power / spin heads plus an M-way mode head; the
kick played is the argmax mode's. Covers: off = unchanged network, a new /
migrated network plays exactly the single head's kick, routing picks the right
mode, the specialists' drop_kick_modes (and its refusal once modes are trained),
y-mirroring of the per-mode outputs, and the refit's kick_mode_terms (teacher
forcing, CE, the other modes' kick-only KL against their own specialist).
"""
from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from footballcoach.ai.models.decision_network import DecisionNetwork
from footballcoach.ai.models.execution_network import ExecutionNetwork, route_kick_modes
from footballcoach.ai.obs.schema import BALL_FEATURE_DIM, GLOBAL_FEATURE_DIM, MAX_OTHER_PLAYERS, PLAYER_FEATURE_DIM
from footballcoach.ai.obs.y_canonical import flip_exec_heads_y
from footballcoach.ai.ppo.checkpoint_io import migrate_kick_modes
from footballcoach.ai.ppo.distill_pretrain import _KICK_MODE_KL_HEADS, concat_data, kick_mode_terms
from footballcoach.ai.ppo.rollout_buffer import HEAD_LP_KEYS

M = 3


def _obs(n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, PLAYER_FEATURE_DIM, generator=g), torch.randn(n, MAX_OTHER_PLAYERS, PLAYER_FEATURE_DIM, generator=g),
            torch.ones(n, MAX_OTHER_PLAYERS), torch.randn(n, BALL_FEATURE_DIM, generator=g),
            torch.randn(n, GLOBAL_FEATURE_DIM, generator=g))


@pytest.fixture(scope="module")
def dnet():
    torch.manual_seed(0)
    return DecisionNetwork().eval()


def _run(dnet, enet, obs):
    sf, of, em, bf, gf = obs
    with torch.no_grad():
        return enet(sf, of, em, bf, gf, dnet(sf, of, em, bf, gf))


def _pair(spin_live=False):
    """A single-head network and a FRESH mode network given the same shared
    weights (everything but the mode heads, which keep their own new init)."""
    torch.manual_seed(1)
    single = ExecutionNetwork(kick_spin_live=spin_live).eval()
    modes = ExecutionNetwork(kick_spin_live=spin_live, kick_modes=M).eval()
    missing, unexpected = modes.load_state_dict(single.state_dict(), strict=False)
    assert not unexpected and all("_modes." in k or k.startswith("kick_mode_logit.") for k in missing)
    modes.copy_single_kick_into_modes()       # what the constructor does with its own single head
    return single, modes


def test_off_has_no_mode_heads(dnet):
    net = ExecutionNetwork().eval()
    assert net.kick_modes == 0 and not hasattr(net, "kick_mode_logit")
    e = _run(dnet, net, _obs())
    assert e.kick_mode_logit is None and e.kick_direction_modes is None


@pytest.mark.parametrize("spin_live", [False, True])
def test_new_mode_network_plays_the_single_heads_kick(dnet, spin_live):
    single, modes = _pair(spin_live)
    obs = _obs()
    a, b = _run(dnet, single, obs), _run(dnet, modes, obs)
    for f in dataclasses.fields(a):
        x = getattr(a, f.name)
        if torch.is_tensor(x):
            assert torch.equal(x, getattr(b, f.name)), f.name
    assert b.kick_direction_modes.shape == (24, M, 3)
    assert b.kick_spin_modes.shape[-1] == single.kick_spin.out_features
    assert modes.kick_modes_are_copies()


def test_routing_follows_the_mode_head(dnet):
    _, net = _pair()
    with torch.no_grad():
        net.kick_direction_modes.weight[3:6] += torch.randn(3, net.kick_direction_modes.weight.shape[1])
        net.kick_power_modes.bias[2] += 1.0
        net.kick_mode_logit.bias.copy_(torch.tensor([0.0, 5.0, 0.0]))     # every row -> mode 1
    e = _run(dnet, net, _obs())
    raw = e.kick_direction_modes[:, 1]
    assert torch.allclose(e.kick_direction_unnormalized, raw)
    assert torch.allclose(e.kick_direction, raw / (raw.norm(dim=-1, keepdim=True) + 1e-6))
    assert torch.equal(e.kick_power, e.kick_power_modes[:, 1])
    assert not torch.allclose(e.kick_direction_modes[:, 0], raw)             # the modes really differ
    forced = route_kick_modes(e, torch.tensor([2] * 12 + [0] * 12))
    assert torch.equal(forced.kick_power[:12], e.kick_power_modes[:12, 2])
    assert torch.equal(forced.kick_direction_unnormalized[12:], e.kick_direction_modes[12:, 0])


@pytest.mark.parametrize("spin_live", [False, True])
def test_migration_from_a_single_head_checkpoint(dnet, spin_live):
    single, _ = _pair(spin_live)
    with torch.no_grad():
        for p in single.parameters():
            p.add_(0.01 * torch.randn_like(p))      # not the fresh init: the copies must come from the checkpoint
    torch.manual_seed(7)
    target = ExecutionNetwork(kick_spin_live=spin_live, kick_modes=M).eval()
    sd = copy.deepcopy(single.state_dict())
    assert migrate_kick_modes(sd, target, "test")
    target.load_state_dict(sd)
    obs = _obs()
    a, b = _run(dnet, single, obs), _run(dnet, target, obs)
    for k in ("kick_direction", "kick_power", "kick_spin", "kick_logit", "move_direction", "value"):
        assert torch.equal(getattr(a, k), getattr(b, k)), k
    assert float(target.kick_mode_logit.weight.detach().abs().max()) == 0.0
    # Already-mode checkpoint, or a single-head network: nothing to migrate.
    assert not migrate_kick_modes(copy.deepcopy(target.state_dict()), target, "test")
    assert not migrate_kick_modes(copy.deepcopy(single.state_dict()), single, "test")


def test_drop_kick_modes_and_refusal_once_trained(dnet):
    single, modes = _pair()
    keep = copy.deepcopy(modes)
    modes.drop_kick_modes()
    assert modes.kick_modes == 0 and not hasattr(modes, "kick_mode_logit")
    assert set(modes.state_dict()) == set(single.state_dict())
    obs = _obs()
    assert torch.equal(_run(dnet, single, obs).kick_direction, _run(dnet, modes, obs).kick_direction)
    with torch.no_grad():
        keep.kick_power_modes.bias[1] += 0.5
    with pytest.raises(RuntimeError):
        keep.drop_kick_modes()


def test_y_flip_commutes_with_routing(dnet):
    _, net = _pair(spin_live=True)
    with torch.no_grad():
        for p in (net.kick_direction_modes.weight, net.kick_spin_modes.weight, net.kick_mode_logit.weight):
            p.add_(torch.randn_like(p))
    e = _run(dnet, net, _obs())
    mask = torch.arange(24) % 2 == 0
    mode = e.kick_mode_logit.argmax(dim=-1)
    a = flip_exec_heads_y(route_kick_modes(e, mode), mask)
    b = route_kick_modes(flip_exec_heads_y(e, mask), mode)
    for k in ("kick_direction", "kick_direction_unnormalized", "kick_spin"):
        assert torch.allclose(getattr(a, k), getattr(b, k)), k
    # and it really mirrors (y column of every mode negated on masked rows only)
    f = flip_exec_heads_y(e, mask)
    assert torch.equal(f.kick_direction_modes[mask][:, :, 1], -e.kick_direction_modes[mask][:, :, 1])
    assert torch.equal(f.kick_direction_modes[~mask], e.kick_direction_modes[~mask])


class _T:
    _selector_mode_weights = {"mode_ce_weight": 1.0, "other_modes_weight": 1.0}


def _mb(e, n=24):
    g = torch.Generator().manual_seed(3)
    choice = torch.randint(0, M, (n,), generator=g)
    choice[:6] = -1                                          # not selector rows
    kicks = {"kick_direction": torch.randn(n, M, 3, generator=g), "kick_power": torch.randn(n, M, 1, generator=g),
             "kick_spin": torch.randn(n, M, e.kick_spin.shape[-1], generator=g)}
    anchor = {"kick_direction": torch.randn(n, 3, generator=g), "kick_power": torch.randn(n, 1, generator=g),
              "kick_spin": torch.randn(n, e.kick_spin.shape[-1], generator=g), "kick_logit": torch.randn(n, 1, generator=g)}
    return {"sel_choice": choice, "sel_kicks": kicks, "anchor": anchor, "kl_w": torch.full((n,), 2.0)}


def test_kick_mode_terms_off_is_a_no_op(dnet):
    single, modes = _pair()
    e = _run(dnet, single, _obs())
    out, loss, stats = kick_mode_terms(_T(), None, e, _mb(_run(dnet, modes, _obs())), lambda *a: 1 / 0)
    assert out is e and float(loss) == 0.0 and stats == {}
    e2 = _run(dnet, modes, _obs())
    mb = _mb(e2)
    del mb["sel_choice"]
    out, loss, _ = kick_mode_terms(_T(), None, e2, mb, lambda *a: 1 / 0)
    assert out is e2 and float(loss) == 0.0


def test_kick_mode_terms_route_ce_and_other_modes(dnet):
    _, net = _pair()
    with torch.no_grad():
        for p in (net.kick_direction_modes.weight, net.kick_mode_logit.weight, net.kick_power_modes.bias):
            p.add_(torch.randn_like(p))
    e = _run(dnet, net, _obs())
    mb = _mb(e)
    c = mb["sel_choice"]
    rows = c >= 0
    calls = []

    def kl_fn(em, anchor, w, hw):
        calls.append((em, anchor, w, hw))
        return torch.tensor(0.25)

    routed, loss, stats = kick_mode_terms(_T(), None, e, mb, kl_fn)
    # Teacher forcing on the selector's rows, argmax elsewhere.
    want = torch.where(rows, c, e.kick_mode_logit.argmax(dim=-1))
    assert torch.equal(routed.kick_power, e.kick_power_modes[torch.arange(24), want])
    # CE weighted like a KL head: sum_r kl_w CE_r / sum kl_w.
    ce_rows = torch.nn.functional.cross_entropy(e.kick_mode_logit[rows], c[rows], reduction="none")
    ce = (ce_rows * 2.0).sum() / (2.0 * 24)
    assert len(calls) == M
    assert torch.allclose(loss, ce + 0.25 * M)
    assert stats["mode_acc"] == pytest.approx(float((e.kick_mode_logit[rows].argmax(-1) == c[rows]).float().mean()))
    for m, (em, anchor, w, hw) in enumerate(calls):
        other = rows & (c != m)
        # mode m's own outputs on every row ...
        assert torch.equal(em.kick_power, e.kick_power_modes[:, m])
        # ... against specialist m's kick where m is NOT the choice, the old anchor elsewhere (weight 0 there)
        assert torch.equal(anchor["kick_power"][other], mb["sel_kicks"]["kick_power"][other, m])
        assert torch.equal(anchor["kick_direction"][~other], mb["anchor"]["kick_direction"][~other])
        assert torch.equal(anchor["kick_logit"], mb["anchor"]["kick_logit"])
        for h in HEAD_LP_KEYS:
            expect = other.float() if h in _KICK_MODE_KL_HEADS else torch.zeros(24)
            assert torch.equal(hw[h], expect), h
        assert torch.equal(w, mb["kl_w"])


def test_concat_data_carries_the_mode_labels():
    def part(n, off):
        return {"returns": torch.zeros(n), "sel_choice": torch.arange(n) + off,
                "obs": {"x": torch.zeros(n, 2)}, "anchor": {}, "actions": {},
                "sel_kicks": {"kick_power": torch.full((n, M, 1), float(off))}}
    out = concat_data([part(3, 0), part(2, 10)])
    assert out["sel_choice"].tolist() == [0, 1, 2, 10, 11]
    assert out["sel_kicks"]["kick_power"].shape == (5, M, 1)
    plain = concat_data([{k: v for k, v in part(3, 0).items() if not k.startswith("sel_")},
                         {k: v for k, v in part(2, 0).items() if not k.startswith("sel_")}])
    assert "sel_kicks" not in plain and "sel_choice" not in plain
