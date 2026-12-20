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


# ---------------------------------------------------------------------------
# D fit inside the PPG value refit (ppo.kick_gate_factored.refit_epochs)

@pytest.fixture(scope="module")
def big(base):
    """A larger rollout (the 700-step one has only ~40 kick-eligible rows),
    split into train / held-out halves by row."""
    t = _trainer("shadow", base[0])
    b = _collect(t, 4000, seed=11)
    k, p, elig, _ = t._kick_factored_rows(b, t._opp_head_mask_matrix(b))
    assert int(elig.sum()) >= 120 and int((k[elig] > 0.5).sum()) >= 40, (int(elig.sum()), int((k[elig] > 0.5).sum()))
    return b, k, p, elig


def _with_adv(batch: dict, adv: torch.Tensor, lo: int, hi: int) -> dict:
    """Rows [lo, hi) with the planted advantage, written the way the refit reads it
    (A = returns - values; the stored "advantages" are zeros under bc.ppg_mc_returns)."""
    out = {key: v[lo:hi] for key, v in batch.items() if isinstance(v, torch.Tensor)}
    out["returns"] = out["values"] + adv[lo:hi]
    out["advantages"] = torch.zeros(hi - lo)
    return out


def _refit_trainer(base, epochs: int):
    t = _trainer("shadow", base[0])
    t.kick_gap_refit_epochs = epochs
    return t


def test_gap_refit_recovers_a_planted_gap_and_says_go(base, big):
    b, k, p, elig = big
    torch.manual_seed(3)
    adv = (k - p) * 3.0 + 0.3 * torch.randn(len(k))
    n = len(k)
    tr, va = _with_adv(b, adv, 0, n * 6 // 10), _with_adv(b, adv, n * 6 // 10, n)
    t = _refit_trainer(base, 300)
    out = t._kick_gap_refit(tr, len(tr["advantages"]), va, 64)
    v = out["val"]
    assert out["val_before"]["msq_removed_pct"] == 0.0  # zero-init D removes nothing
    assert v["gap_mean"] == pytest.approx(3.0, abs=0.6), v
    assert v["msq_removed_pct"] > 60.0 and v["ci_lo"] > 0.0, v
    assert t._last_kick_gap_refit is out


def test_gap_refit_on_noise_says_no_go(base, big):
    b, k, p, elig = big
    torch.manual_seed(4)
    adv = torch.randn(len(k))  # independent of the kick
    n = len(k)
    tr, va = _with_adv(b, adv, 0, n * 6 // 10), _with_adv(b, adv, n * 6 // 10, n)
    out = _refit_trainer(base, 300)._kick_gap_refit(tr, len(tr["advantages"]), va, 64)
    assert not out["val"]["ci_lo"] > 0.0, out["val"]


def test_gap_refit_touches_only_the_gap_head(base, big):
    b, k, p, elig = big
    adv = (k - p) * 3.0
    n = len(k)
    tr, va = _with_adv(b, adv, 0, n // 2), _with_adv(b, adv, n // 2, n)
    t = _refit_trainer(base, 20)
    before = _params(t)
    head0 = copy.deepcopy(t.kick_gap_head.state_dict())
    t._kick_gap_refit(tr, len(tr["advantages"]), va, 64)
    after = _params(t)
    for key in before:
        assert torch.equal(before[key], after[key]), key
    assert any(not torch.equal(head0[key], v) for key, v in t.kick_gap_head.state_dict().items())
    assert t.execution_net.training and t.decision_net.training  # modes restored


def test_gap_refit_off_is_a_no_op(base, big):
    b, k, p, elig = big
    tr = _with_adv(b, torch.zeros(len(k)), 0, len(k))
    assert _refit_trainer(base, 0)._kick_gap_refit(tr, len(k), None, 64) is None
    off = _trainer("off", base[0])
    assert off.kick_gap_refit_epochs == 0 and off._kick_gap_refit(tr, len(k), None, 64) is None


def test_gap_refit_rows_match_an_independent_recomputation(base, big):
    """The refit's (features, k, p, A, centre) on kick-eligible rows equal an
    independent recomputation row for row (the alignment the fit relies on;
    fit_gap's own row handling is unit-tested on synthetic data)."""
    b, k, p, elig = big
    t = _refit_trainer(base, 1)
    n = len(k)
    adv = torch.arange(n, dtype=torch.float32)  # a row id, so any misalignment shows
    batch = _with_adv(b, adv, 0, n)
    f, kk, pp, aa, centre = t._kick_gap_eligible_rows(batch, 0, n, 64)
    with torch.no_grad():
        feats = torch.cat([x.float().cpu() for x in t._iter_critic_features(batch, n, 37)])  # other chunking
    torch.testing.assert_close(f, feats[elig])
    assert torch.equal(kk, k[elig]) and torch.equal(pp, p[elig])
    torch.testing.assert_close(aa, adv[elig])  # (values + a) - values: float rounding only
    assert centre == pytest.approx(float(adv.mean()), rel=1e-5)


def test_gap_refit_holds_out_its_own_episodes_when_the_refit_has_none(base, big):
    """bc.ppg_val_episode_fraction is 0 in the live config: D then holds out the
    last ~20% of the cycle's rows, cut at an episode end, and still reports."""
    b, k, p, elig = big
    dones = b["dones"]
    cut = t_cut = type(_trainer("off", base[0]))._kick_gap_holdout_cut(dones)
    assert int(0.8 * len(dones)) <= cut < len(dones) and float(dones[cut - 1]) > 0.5  # whole episodes held out
    torch.manual_seed(6)
    adv = (k - p) * 3.0 + 0.3 * torch.randn(len(k))
    tr = _with_adv(b, adv, 0, len(k))
    out = _refit_trainer(base, 300)._kick_gap_refit(tr, len(k), None, 64)
    assert "val" in out and out["val"]["eligible_rows"] == int(elig[t_cut:].sum())
    assert out["train"]["eligible_rows"] == int(elig[:t_cut].sum())
    assert out["val"]["ci_lo"] > 0.0, out["val"]


def _kick_rich_env(trainer, seed: int):
    """The masked-action test's env, with its kick-rich episode starts (trainee on the ball / loose ball at its
    feet / opponent carrying next to it, in turn): plain short 1v1 episodes give only ~0-3 kick-eligible rows per
    1500 steps, too few to fit or hold out anything."""
    from footballcoach.mathutils import Vector3
    from tests.ai_scenario.test_masked_action_training import _make_env
    env = _make_env(trainer, seed)
    episode = {"i": 0}
    orig_reset = env.reset

    def reset(*a, **k):
        out = orig_reset(*a, **k)
        m = env._loop.match
        tr, op = m.player_by_id("trainee"), m.player_by_id("opponent")
        kind = episode["i"] % 3
        episode["i"] += 1
        m.ball.velocity = Vector3.zero()
        if kind == 0:
            m.ball.position = Vector3(tr.position.x, tr.position.y, m.ball.radius_m)
            m._set_possession("trainee")
        elif kind == 1:
            m.ball.position = Vector3(tr.position.x, tr.position.y, m.ball.radius_m)
            m._set_possession(None)
        else:
            op.position = Vector3(tr.position.x + 0.3, tr.position.y, 0.0)
            op.velocity = Vector3.zero()
            m.ball.position = Vector3(op.position.x, op.position.y, m.ball.radius_m)
            m._set_possession("opponent")
        return out

    env.reset = reset
    return env


def test_ppg_value_refit_fits_d_and_checkpoints_it(base, caplog, tmp_path):
    """End to end through the real ppg_value_refit call site (one cycle): the
    [kick gap refit] line is logged with held-out numbers, and the cycle's
    checkpoint carries the fitted D (what the PPO run will load)."""
    t = _refit_trainer(base, 5)
    t.checkpoint_dir = tmp_path
    env = _kick_rich_env(t, 7)
    with caplog.at_level("INFO"):
        t.ppg_value_refit(env, n_steps=2500, phase_id=None, epochs=1, kl_coef=1.0, lr=1e-4, num_rollouts=1)
    lines = [r.message for r in caplog.records if "[kick gap refit]" in r.message]
    assert len(lines) == 1, lines
    out = t._last_kick_gap_refit
    assert out is not None and "val" in out and out["train"]["eligible_rows"] >= 10, out
    assert "HELD-OUT" in lines[0]
    ck = torch.load(tmp_path / "checkpoint_pretrained.pt", map_location="cpu", weights_only=False)
    saved = ck[kgf.CKPT_KEY]["head"]
    for key, v in t.kick_gap_head.state_dict().items():
        assert torch.equal(saved[key], v), key
