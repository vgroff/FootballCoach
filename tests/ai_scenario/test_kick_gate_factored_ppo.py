"""Kick-gate-factored PPO inside the real trainer (ppo.kick_gate_factored,
agent_plans/kick_gate_factored_plan.md), on a real rollout with action-
opportunity masks (the masked-action recipe, shared value head):

* off builds and hooks nothing;
* the captured features are exactly the critic's input;
* shadow mode trains the gap head and logs the probes but leaves every
  policy / value parameter bit-identical to mode off after a full update;
* on mode runs, stays finite and changes the update;
* the gap head survives a checkpoint round trip, and an old checkpoint
  (no gap head) loads into a factored trainer with the zero-init head.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from footballcoach.ai.curriculum.phases import PHASES_BY_ID
from footballcoach.ai.ppo import kick_gate_factored as kgf
from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
from tests.ai_scenario.test_masked_action_training import _collect


def _trainer(mode: str, state=None) -> PPOTrainer:
    torch.manual_seed(0)
    t = PPOTrainer.from_config(device=torch.device("cpu"), separate_value_net=False)
    fh = PHASES_BY_ID[1].frozen_heads
    if fh:
        t.set_frozen_heads(fh)
    t.mask_untriggered_actions = True
    if state is None:
        with torch.no_grad():
            t.execution_net.kick_logit.bias.fill_(0.5)
            t.execution_net.tackle_attempt_logit.bias.fill_(0.5)
    else:
        t.decision_net.load_state_dict(state[0])
        t.execution_net.load_state_dict(state[1])
    kgf.setup_trainer(t, {"mode": mode}, inference_only=False)
    return t


@pytest.fixture(scope="module")
def _small_nets():
    """The conftest shrinks the networks per FUNCTION; this module-scoped rollout trainer must be built with the same
    shapes as the per-test trainers, so apply the same overrides for the whole module."""
    from footballcoach.ai.config import load_ai_config
    from tests.ai_scenario.conftest import _TEST_NETWORK_OVERRIDES
    net = load_ai_config().setdefault("network", {})
    orig = {k: net.get(k, "__absent__") for k in _TEST_NETWORK_OVERRIDES}
    net.update(_TEST_NETWORK_OVERRIDES)
    yield
    for k, v in orig.items():
        if v == "__absent__":
            net.pop(k, None)
        else:
            net[k] = v


@pytest.fixture(scope="module")
def base(_small_nets):
    t = _trainer("off")
    batch = _collect(t, 700)
    assert int((batch["action/kick"].reshape(-1) > 0.5).sum()) >= 10
    return (copy.deepcopy(t.decision_net.state_dict()), copy.deepcopy(t.execution_net.state_dict())), batch


def _params(t):
    return {**{f"d.{k}": v.detach().clone() for k, v in t.decision_net.state_dict().items()},
            **{f"e.{k}": v.detach().clone() for k, v in t.execution_net.state_dict().items()}}


def _update(t, batch):
    torch.manual_seed(1)
    return t._ppo_update(copy.copy(batch), progress=0.0)


def test_off_builds_and_hooks_nothing(base):
    t = _trainer("off", base[0])
    assert t.kick_factored_mode == "off" and t.kick_gap_head is None and t.kick_value_capture is None
    assert len(t.execution_net.value_head._forward_pre_hooks) == 0


def test_captured_features_are_the_critic_input(base):
    t = _trainer("shadow", base[0])
    batch = base[1]
    t.execution_net.eval()
    t.decision_net.eval()
    idx = torch.arange(0, 32)
    mb_obs = t._minibatch_obs(batch, idx)
    from footballcoach.ai.ppo.ppo_update import _obs_parts
    parts = _obs_parts(mb_obs)
    sf, of, em, bf, gf, sat, oat = parts
    with torch.no_grad():
        d = t._ppo_decision_forward(mb_obs, parts)
        e = t.execution_net(sf, of, em, bf, gf, d, sat, oat)
        f = t.kick_value_capture.take()
        torch.testing.assert_close(t.execution_net.value_head(f), e.value)
    assert not f.requires_grad


def test_shadow_trains_the_gap_head_but_leaves_the_update_bit_identical(base, caplog):
    off, shadow = _trainer("off", base[0]), _trainer("shadow", base[0])
    _update(off, base[1])
    head0 = copy.deepcopy(shadow.kick_gap_head.state_dict())
    with caplog.at_level("INFO"):
        _update(shadow, base[1])
    po, ps = _params(off), _params(shadow)
    assert po.keys() == ps.keys()
    for k in po:
        assert torch.equal(po[k], ps[k]), k
    moved = any(not torch.equal(head0[k], v) for k, v in shadow.kick_gap_head.state_dict().items())
    assert moved, "the gap head did not train"
    lines = [r.message for r in caplog.records if "[kick factored]" in r.message]
    assert lines and "mode=shadow" in lines[0]
    out = shadow._last_kick_factored
    assert out["kick_rows"] >= 1 and np.isfinite(out["gap_loss"])


def test_on_mode_runs_finite_and_changes_the_update(base, caplog):
    off, on = _trainer("off", base[0]), _trainer("on", base[0])
    # A non-zero gap head, so the conditioned advantage differs from A.
    with torch.no_grad():
        on.kick_gap_head.net[-1].bias.fill_(1.0)
    _update(off, base[1])
    with caplog.at_level("INFO"):
        metrics = _update(on, base[1])
    assert all(np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float)))
    assert any("mode=on" in r.message for r in caplog.records if "[kick factored]" in r.message)
    po, pn = _params(off), _params(on)
    assert any(not torch.equal(po[k], pn[k]) for k in po)


def test_gap_head_checkpoint_round_trip_and_old_checkpoints(base, tmp_path):
    a = _trainer("shadow", base[0])
    with torch.no_grad():
        for p in a.kick_gap_head.parameters():
            p.add_(0.1)
    path = tmp_path / "ckpt.pt"
    a._save_checkpoint_to(path)
    b = _trainer("shadow")
    b.load_checkpoint(path)
    for (k, v), w in zip(a.kick_gap_head.state_dict().items(), b.kick_gap_head.state_dict().values()):
        assert torch.equal(v, w), k
    # A trainer with the mode off ignores the key.
    _trainer("off").load_checkpoint(path)
    # A checkpoint without a gap head: the factored trainer keeps its zero init.
    old = tmp_path / "old.pt"
    _trainer("off", base[0])._save_checkpoint_to(old)
    assert kgf.CKPT_KEY not in torch.load(old, map_location="cpu", weights_only=False)
    c = _trainer("on")
    c.load_checkpoint(old)
    assert float(c.kick_gap_head.net[-1].weight.detach().abs().sum()) == 0.0
