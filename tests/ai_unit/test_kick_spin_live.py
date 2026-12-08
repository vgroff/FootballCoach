"""The kick_spin head, frozen (default) and live (ppo.kick_spin_live), and the
bounded-head edge penalty -- agent_plans/pre_2v2_plan.md sections 3.2 / 4,
agent_plans/spin_implementation_plan.md section 0.4 (its "zero while frozen /
non-zero once live" pair and the augmentation trap).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from footballcoach.ai.action.gating import GatingResult, SelectedAction
from footballcoach.ai.action.apply_nn_action import apply_action_to_player
from footballcoach.ai.action.schema import (
    KICK_SPIN_LEGACY_DIM,
    KICK_SPIN_LIVE_DIM,
    DecisionHeadsRaw,
    ExecutionHeadsRaw,
    kick_spin_coeffs_from_raw,
    kick_spin_flip_y_cols,
)
from footballcoach.ai.config import load_ai_config
from footballcoach.ai.models.execution_network import ExecutionNetwork
from footballcoach.ai.obs.augment import augment_batch
from footballcoach.ai.obs.schema import MAX_OTHER_PLAYERS
from footballcoach.ai.obs.y_canonical import flip_exec_heads_y
from footballcoach.ai.ppo.bc import BC_LABEL_DIM, bc_loss_from_tensor, bounded_head_edge_penalty
from footballcoach.ai.ppo.checkpoint_io import migrate_kick_spin_head
from footballcoach.ai.ppo.consistency import mirror_anchor_y
from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
from footballcoach.engine.kicking import max_spin_rad_s, spin_basis, square_to_disc
from footballcoach.mathutils import Vector3

_IDX_KICK_SPIN = 14   # HEAD_LP_KEYS


def _make_trainer(live: bool) -> PPOTrainer:
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(load_ai_config()["ppo"], "kick_spin_live", live)
        t = PPOTrainer.from_config(device=torch.device("cpu"), inference_only=True)
    t.decision_net.eval()
    t.execution_net.eval()
    return t


@pytest.fixture(scope="module")
def frozen_trainer() -> PPOTrainer:
    return _make_trainer(False)


@pytest.fixture(scope="module")
def live_trainer() -> PPOTrainer:
    return _make_trainer(True)


def _heads(K: int, spin_dim: int, *, kick_logits, seed: int = 0, spin_scale: float = 0.5):
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.5

    d = DecisionHeadsRaw(
        shoot_logit=r(K, 1), pass_logit=r(K, 1), move_logit=r(K, 1), tackle_logit=r(K, 1),
        get_possession_raw=r(K, 1), mark_logit=r(K, 1), hold_position_logit=r(K, 1),
        pass_target_logits=r(K, MAX_OTHER_PLAYERS), tackle_target_logits=r(K, MAX_OTHER_PLAYERS),
        mark_target_logits=r(K, MAX_OTHER_PLAYERS),
        move_region_center=r(K, 2), move_region_size=r(K, 1), move_arrival_speed=r(K, 1),
        region_of_play_center=r(K, 2), region_of_play_size=r(K, 1), attack_defence_raw=r(K, 1),
        latent_vector=r(K, 8), value=r(K, 1),
    )
    e = ExecutionHeadsRaw(
        move_direction=r(K, 2), move_direction_unnormalized=r(K, 2),
        exec_move_logit=r(K, 1), sprint_logit=r(K, 1),
        kick_logit=torch.tensor(kick_logits, dtype=torch.float32).view(K, 1),
        kick_direction=r(K, 3), kick_direction_unnormalized=r(K, 3),
        kick_power=r(K, 1), kick_spin=torch.randn(K, spin_dim, generator=g) * spin_scale,
        tackle_attempt_logit=r(K, 1), value=r(K, 1),
    )
    return d, e


def _actions(K: int, spin_dim: int, kick: list[float], seed: int = 1) -> dict:
    g = torch.Generator().manual_seed(seed)
    ones = torch.ones(K, 1)
    return {
        "shoot": ones * 0, "pass_": ones * 0, "move": ones, "tackle": ones * 0,
        "get_possession_extra": ones * 0, "mark": ones * 0, "hold_position": ones * 0,
        "pass_target": ones * 0, "tackle_target": ones * 0, "mark_target": ones * 0,
        "exec_move": ones, "sprint": ones * 0,
        "kick": torch.tensor(kick, dtype=torch.float32).view(K, 1),
        "tackle_attempt": ones * 0,
        "move_dir_raw": torch.randn(K, 2, generator=g), "kick_dir_raw": torch.randn(K, 3, generator=g),
        "kick_power_raw": torch.randn(K, 1, generator=g), "kick_spin_raw": torch.randn(K, spin_dim, generator=g),
    }


# ---------------------------------------------------------------------------
# Network layout
# ---------------------------------------------------------------------------

class TestNetworkLayout:
    def test_default_is_frozen_legacy(self, frozen_trainer):
        en = frozen_trainer.execution_net
        assert en.kick_spin.out_features == KICK_SPIN_LEGACY_DIM
        assert tuple(en.kick_spin_log_std.shape) == (KICK_SPIN_LEGACY_DIM,)
        assert frozen_trainer._kick_spin_frozen
        assert not en.kick_spin.weight.requires_grad
        assert not en.kick_spin_log_std.requires_grad

    def test_live_layout_starts_at_zero_spin(self, live_trainer):
        en = live_trainer.execution_net
        assert en.kick_spin.out_features == KICK_SPIN_LIVE_DIM
        assert torch.count_nonzero(en.kick_spin.weight) == 0
        assert torch.count_nonzero(en.kick_spin.bias) == 0
        assert tuple(en.kick_spin_log_std.shape) == (KICK_SPIN_LIVE_DIM,)
        init = load_ai_config()["ppo"].get("kick_spin_live_log_std_init", -1.2)
        assert torch.allclose(en.kick_spin_log_std.detach(), torch.full((2,), float(init)))
        assert not live_trainer._kick_spin_frozen
        assert en.kick_spin.weight.requires_grad and en.kick_spin_log_std.requires_grad

    def test_config_default_off(self):
        assert load_ai_config()["ppo"].get("kick_spin_live", False) is False


# ---------------------------------------------------------------------------
# Freeze / live: log_prob and entropy (spin plan section 0.4 step 6)
# ---------------------------------------------------------------------------

class TestFreezeVsLive:
    def test_frozen_spin_contributes_exactly_zero(self, frozen_trainer):
        K = 6
        d, e = _heads(K, KICK_SPIN_LEGACY_DIM, kick_logits=[3.0] * K)
        a = _actions(K, KICK_SPIN_LEGACY_DIM, kick=[1.0] * K)
        lp = frozen_trainer._per_head_new_log_probs(d, e, a, torch.ones(K, MAX_OTHER_PLAYERS))
        assert torch.all(lp[:, _IDX_KICK_SPIN] == 0.0)
        _, bkdn = frozen_trainer._compute_entropy(d, e, torch.ones(K, MAX_OTHER_PLAYERS), return_breakdown=True)
        assert bkdn["kick_spin"] == 0.0
        assert "kick_spin" in frozen_trainer._inactive_head_lp_keys()

    def test_live_spin_is_nonzero_on_kick_rows_only(self, live_trainer):
        K = 6
        kick = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
        d, e = _heads(K, KICK_SPIN_LIVE_DIM, kick_logits=[3.0] * K)
        a = _actions(K, KICK_SPIN_LIVE_DIM, kick=kick)
        lp = live_trainer._per_head_new_log_probs(d, e, a, torch.ones(K, MAX_OTHER_PLAYERS))[:, _IDX_KICK_SPIN]
        assert torch.isfinite(lp).all()
        for i, k in enumerate(kick):
            assert (lp[i] != 0.0) if k else (lp[i] == 0.0)
        # The same as a 2-D Normal on the raw values at the live log_std.
        std = live_trainer.execution_net.kick_spin_log_std.detach().exp()
        ref = torch.distributions.Normal(e.kick_spin, std).log_prob(a["kick_spin_raw"]).sum(-1)
        assert torch.allclose(lp[0], ref[0])
        _, bkdn = live_trainer._compute_entropy(d, e, torch.ones(K, MAX_OTHER_PLAYERS), return_breakdown=True)
        assert math.isfinite(bkdn["kick_spin"]) and bkdn["kick_spin"] != 0.0
        assert "kick_spin" not in live_trainer._inactive_head_lp_keys()

    def test_recompute_matches_per_head_sum(self, live_trainer):
        K = 5
        d, e = _heads(K, KICK_SPIN_LIVE_DIM, kick_logits=[2.0] * K, seed=3)
        a = _actions(K, KICK_SPIN_LIVE_DIM, kick=[1, 0, 1, 1, 0], seed=4)
        em = torch.ones(K, MAX_OTHER_PLAYERS)
        total = live_trainer._recompute_log_prob(d, e, a, em)
        per = live_trainer._per_head_new_log_probs(d, e, a, em).sum(-1)
        assert torch.allclose(total, per, atol=1e-5)


# ---------------------------------------------------------------------------
# Sampling: world-frame coefficients
# ---------------------------------------------------------------------------

class TestSampling:
    def _sample(self, trainer, spin_dim: int, x_sign: float, spin_raw):
        d, e = _heads(1, spin_dim, kick_logits=[5.0])
        e.kick_spin = torch.tensor([spin_raw], dtype=torch.float32)
        rows = trainer._sample_action_from_heads_batch(
            d, e, torch.zeros(1), torch.tensor([x_sign]), torch.ones(1, MAX_OTHER_PLAYERS), deterministic=True,
        )
        return rows[0][4]   # execution_physical

    def test_frozen_has_no_spin(self, frozen_trainer):
        phys = self._sample(frozen_trainer, KICK_SPIN_LEGACY_DIM, 1.0, [0.3, -0.2, 0.9])
        assert phys["kick_spin_coeffs"] is None

    def test_live_coefficients_and_decanonicalization(self, live_trainer):
        raw = [0.8, -1.3]
        left = self._sample(live_trainer, KICK_SPIN_LIVE_DIM, 1.0, raw)["kick_spin_coeffs"]
        right = self._sample(live_trainer, KICK_SPIN_LIVE_DIM, -1.0, raw)["kick_spin_coeffs"]
        expect = (2.0 * torch.sigmoid(torch.tensor(raw)) - 1.0).numpy()
        np.testing.assert_allclose(left, expect, atol=1e-6)
        # A right-team player's canonical frame is an x-mirror: topspin kept, sidespin negated.
        np.testing.assert_allclose(right, [expect[0], -expect[1]], atol=1e-6)
        assert np.all(np.abs(left) < 1.0)

    def test_single_row_reference_agrees(self, live_trainer):
        d, e = _heads(1, KICK_SPIN_LIVE_DIM, kick_logits=[5.0], seed=9)
        out = live_trainer._sample_action_from_heads(
            d, e, 0.0, -1.0, torch.ones(1, MAX_OTHER_PLAYERS), deterministic=True,
        )
        batch = live_trainer._sample_action_from_heads_batch(
            d, e, torch.zeros(1), torch.tensor([-1.0]), torch.ones(1, MAX_OTHER_PLAYERS), deterministic=True,
        )[0]
        np.testing.assert_allclose(out[4]["kick_spin_coeffs"], batch[4]["kick_spin_coeffs"], atol=1e-6)
        assert out[1] == pytest.approx(batch[1], abs=1e-4)


# ---------------------------------------------------------------------------
# Applying a live kick
# ---------------------------------------------------------------------------

def _kick_gating(coeffs) -> GatingResult:
    return GatingResult(
        selected=SelectedAction.NONE, target_slot=None, exec_move=False,
        move_direction=np.array([1.0, 0.0]), sprint=False, kick_this_tick=True,
        kick_direction=np.array([1.0, 0.0, 0.0]), kick_power_fraction=0.6,
        kick_spin=np.zeros(3), kick_spin_coeffs=coeffs, tackle_attempt=False,
    )


class TestApply:
    def test_no_coeffs_means_no_spin(self, duel_match):
        p1 = duel_match.player_by_id("p1")
        apply_action_to_player(_kick_gating(None), p1, duel_match, [None] * 21)
        s = duel_match.ball.spin
        assert (s.x, s.y, s.z) == (0.0, 0.0, 0.0)

    def test_sidespin_coefficient_becomes_engine_spin(self, duel_match):
        p1 = duel_match.player_by_id("p1")
        apply_action_to_player(_kick_gating(np.array([0.0, 0.5])), p1, duel_match, [None] * 21)
        max_spin = max_spin_rad_s(duel_match.kicking_params, p1.attributes.kick_precision)
        _, side = spin_basis(Vector3(1.0, 0.0, 0.0))
        s = duel_match.ball.spin
        assert (s.x, s.y, s.z) == pytest.approx((side.x * 0.5 * max_spin, side.y * 0.5 * max_spin,
                                                 side.z * 0.5 * max_spin))

    def test_armed_kick_keeps_the_spin(self, standard_pitch):
        import random as _random

        from footballcoach.engine.match import Match
        from footballcoach.entities.attributes import PlayerAttributes
        from footballcoach.entities.ball import Ball
        from footballcoach.entities.player import Player, Team
        from footballcoach.mathutils import Vector3
        p1 = Player.create("p1", Team.LEFT, PlayerAttributes.average(), position=Vector3(0, 0, 0))
        ball = Ball.at_rest(Vector3(8, 0, 0))
        m = Match(pitch=standard_pitch, players=[p1], ball=ball, rng_reduction=1.0, rng=_random.Random(0))
        apply_action_to_player(_kick_gating(np.array([1.0, 0.0])), p1, m, [None] * 21)
        assert p1.kick_armed
        u, v = square_to_disc(1.0, 0.0)
        assert p1.kick_armed_spin.length() == pytest.approx(
            math.hypot(u, v) * max_spin_rad_s(m.kicking_params, p1.attributes.kick_precision))

    def test_non_finite_coeffs_raise(self, duel_match):
        p1 = duel_match.player_by_id("p1")
        with pytest.raises(ValueError):
            apply_action_to_player(_kick_gating(np.array([np.nan, 0.0])), p1, duel_match, [None] * 21)


# ---------------------------------------------------------------------------
# Flip rules (augmentation trap)
# ---------------------------------------------------------------------------

def _tiny_batch(spin: torch.Tensor) -> dict:
    from footballcoach.ai.obs.schema import BALL_FEATURE_DIM, GLOBAL_FEATURE_DIM, PLAYER_FEATURE_DIM
    N = spin.shape[0]
    z = torch.zeros(N, 1)
    return {
        "obs/self_feat": torch.zeros(N, PLAYER_FEATURE_DIM),
        "obs/other_feat": torch.zeros(N, MAX_OTHER_PLAYERS, PLAYER_FEATURE_DIM),
        "obs/exists_mask": torch.zeros(N, MAX_OTHER_PLAYERS),
        "obs/ball_feat": torch.zeros(N, BALL_FEATURE_DIM),
        "obs/global_feat": torch.zeros(N, GLOBAL_FEATURE_DIM),
        "log_probs": z.squeeze(-1), "values": z.squeeze(-1), "rewards": z.squeeze(-1),
        "advantages": z.squeeze(-1), "returns": z.squeeze(-1), "dones": z.squeeze(-1),
        "sample_weights": torch.ones(N),
        "action/kick_spin_raw": spin,
        "action/kick_power_raw": torch.full((N, 1), 0.7),
    }


class TestFlips:
    def test_flip_cols(self):
        assert kick_spin_flip_y_cols(KICK_SPIN_LIVE_DIM) == [1]
        assert kick_spin_flip_y_cols(KICK_SPIN_LEGACY_DIM) == [0, 2]

    def test_augment_live_negates_sidespin_only(self):
        import random as _random
        spin = torch.tensor([[0.4, -0.9], [-1.2, 0.3]])
        out = augment_batch(_tiny_batch(spin), 1, _random.Random(0))
        n = spin.shape[0]
        assert torch.equal(out["action/kick_spin_raw"][:n], spin)                       # identity copy
        assert torch.equal(out["action/kick_spin_raw"][n:], spin * torch.tensor([1.0, -1.0]))  # flip_y
        assert torch.equal(out["action/kick_power_raw"][n:], out["action/kick_power_raw"][:n])

    def test_augment_legacy_unchanged(self):
        import random as _random
        spin = torch.tensor([[0.4, -0.9, 0.2]])
        out = augment_batch(_tiny_batch(spin), 1, _random.Random(0))
        assert torch.equal(out["action/kick_spin_raw"][1:], spin)

    def test_squash_is_odd_so_raw_negation_negates_the_coefficient(self):
        raw = torch.tensor([[0.4, -0.9]])
        flipped = raw * torch.tensor([1.0, -1.0])
        assert torch.allclose(kick_spin_coeffs_from_raw(flipped),
                              kick_spin_coeffs_from_raw(raw) * torch.tensor([1.0, -1.0]))

    def test_y_canonical_and_consistency_mirror(self):
        _, e = _heads(3, KICK_SPIN_LIVE_DIM, kick_logits=[0.0] * 3)
        mask = torch.tensor([True, False, True])
        f = flip_exec_heads_y(e, mask)
        assert torch.equal(f.kick_spin[:, 0], e.kick_spin[:, 0])
        assert torch.equal(f.kick_spin[mask, 1], -e.kick_spin[mask, 1])
        assert torch.equal(f.kick_spin[~mask, 1], e.kick_spin[~mask, 1])
        m = mirror_anchor_y({"kick_spin": e.kick_spin})
        assert torch.equal(m["kick_spin"], e.kick_spin * torch.tensor([1.0, -1.0]))
        legacy = torch.tensor([[1.0, 2.0, 3.0]])
        assert torch.equal(mirror_anchor_y({"kick_spin": legacy})["kick_spin"], torch.tensor([[-1.0, 2.0, -3.0]]))


# ---------------------------------------------------------------------------
# BC and KL exclusions
# ---------------------------------------------------------------------------

class TestExclusions:
    def test_bc_ignores_live_spin(self):
        K = 4
        d, e = _heads(K, KICK_SPIN_LIVE_DIM, kick_logits=[0.0] * K)
        labels = torch.zeros(K, BC_LABEL_DIM)
        labels[:, 12] = 1.0   # kick_this_tick
        labels[:, 14] = 1.0   # valid
        e.kick_spin.requires_grad_(True)
        e.kick_power.requires_grad_(True)      # so the loss has a graph at all
        loss, bkdn = bc_loss_from_tensor(labels, d, e, return_breakdown=True)
        assert bkdn["kick_spin"] == 0.0
        assert loss.requires_grad
        (g_spin,) = torch.autograd.grad(loss.sum(), e.kick_spin, allow_unused=True)
        assert g_spin is None                  # spin is not in the BC loss at all

    def _kl(self, trainer, with_spin_spread: bool):
        K = 4
        d, e = _heads(K, KICK_SPIN_LIVE_DIM, kick_logits=[2.0] * K, seed=5)
        anchor = trainer._snapshot_row(d, e)
        anchor = dict(anchor)
        anchor["kick_spin"] = anchor["kick_spin"] + 1.0
        en = trainer.execution_net
        g = {k: getattr(en, k).detach() for k in
             ("move_dir_log_kappa", "kick_dir_log_kappa", "kick_dir_z_log_std", "kick_power_log_std")}
        if with_spin_spread:
            g["kick_spin_log_std"] = en.kick_spin_log_std.detach()
        acts = _actions(K, KICK_SPIN_LIVE_DIM, kick=[1.0] * K)
        _, per_head = trainer._ppg_kl_penalty(d, e, anchor, g, acts, torch.ones(K, MAX_OTHER_PLAYERS))
        return float(per_head["kick_spin"])

    def test_ppg_kl_includes_live_spin(self, live_trainer):
        assert self._kl(live_trainer, True) > 0.0

    def test_distillation_spreads_leave_spin_out(self, live_trainer):
        assert self._kl(live_trainer, False) == 0.0


# ---------------------------------------------------------------------------
# Checkpoint migration
# ---------------------------------------------------------------------------

class TestMigration:
    def test_legacy_checkpoint_into_live_network(self):
        legacy = ExecutionNetwork(kick_spin_live=False)
        live = ExecutionNetwork(kick_spin_live=True, kick_spin_log_std_init=-1.2)
        with torch.no_grad():
            legacy.kick_spin.weight.normal_()
            legacy.kick_spin.bias.normal_()
        sd = dict(legacy.state_dict())
        assert migrate_kick_spin_head(sd, live, "test")
        live.load_state_dict(sd)
        assert torch.count_nonzero(live.kick_spin.weight) == 0
        assert torch.count_nonzero(live.kick_spin.bias) == 0
        assert torch.allclose(live.kick_spin_log_std, torch.full((2,), -1.2))
        for k, v in legacy.state_dict().items():
            if not k.startswith("kick_spin"):
                assert torch.equal(live.state_dict()[k], v), k

    def test_same_layout_is_untouched(self):
        a = ExecutionNetwork(kick_spin_live=True)
        b = ExecutionNetwork(kick_spin_live=True)
        sd = dict(a.state_dict())
        assert not migrate_kick_spin_head(sd, b, "test")
        legacy = ExecutionNetwork(kick_spin_live=False)
        sd2 = dict(legacy.state_dict())
        assert not migrate_kick_spin_head(sd2, ExecutionNetwork(kick_spin_live=False), "test")


# ---------------------------------------------------------------------------
# Bounded-head edge penalty
# ---------------------------------------------------------------------------

def _edge_heads(power, spin=None):
    p = torch.tensor(power, dtype=torch.float32).view(-1, 1).requires_grad_(True)
    K = p.shape[0]
    s = (torch.zeros(K, 3) if spin is None else torch.tensor(spin, dtype=torch.float32)).requires_grad_(True)
    _, e = _heads(K, s.shape[-1], kick_logits=[0.0] * K)
    e.kick_power, e.kick_spin = p, s
    return e


class TestEdgePenalty:
    HI = math.log(0.99 / 0.01)

    def test_zero_inside_band_value_and_grad(self):
        e = _edge_heads([0.0, 4.5, -4.5], spin=[[0.0, 1.0], [4.0, -4.0], [-2.0, 2.0]])
        pen = bounded_head_edge_penalty(e, 1.0)
        assert float(pen) == 0.0
        pen.backward()
        assert torch.count_nonzero(e.kick_power.grad) == 0
        assert torch.count_nonzero(e.kick_spin.grad) == 0

    def test_outside_band_value_and_gradient_direction(self):
        e = _edge_heads([self.HI + 2.0, -(self.HI + 1.0)])
        pen = bounded_head_edge_penalty(e, 0.5)
        assert float(pen) == pytest.approx(0.5 * (4.0 + 1.0) / 2)
        pen.backward()
        g = e.kick_power.grad.view(-1)
        assert g[0] > 0 and g[1] < 0           # descent pulls both back into the band

    def test_live_spin_components_count(self):
        e = _edge_heads([0.0], spin=[[self.HI + 1.0, 0.0]])
        assert float(bounded_head_edge_penalty(e, 1.0)) == pytest.approx(1.0)
        legacy = _edge_heads([0.0], spin=None)
        with torch.no_grad():
            legacy.kick_spin.fill_(100.0)      # frozen legacy head is never penalised
        assert float(bounded_head_edge_penalty(legacy, 1.0)) == 0.0

    def test_masked_rows_do_not_contribute(self):
        e = _edge_heads([self.HI + 3.0, self.HI + 1.0])
        pen = bounded_head_edge_penalty(e, 1.0, row_weights=torch.tensor([0.0, 1.0]))
        assert float(pen) == pytest.approx(1.0)
        pen.backward()
        assert float(e.kick_power.grad[0]) == 0.0

    def test_coef_zero_is_inert(self):
        e = _edge_heads([50.0])
        pen = bounded_head_edge_penalty(e, 0.0)
        assert float(pen) == 0.0 and not pen.requires_grad

    def test_stats(self):
        e = _edge_heads([self.HI + 1.0, 0.0, 0.0, -(self.HI + 1.0)], spin=[[0, 0], [0, self.HI + 2], [0, 0], [0, 0]])
        _, st = bounded_head_edge_penalty(e, 0.0, return_stats=True, row_weights=torch.tensor([1.0, 1.0, 1.0, 0.0]))
        assert float(st["power_out"]) == pytest.approx(1 / 3)
        assert float(st["spin_out"]) == pytest.approx(1 / 3)
        legacy = _edge_heads([0.0])
        _, st2 = bounded_head_edge_penalty(legacy, 0.0, return_stats=True)
        assert math.isnan(float(st2["spin_out"]))

    def test_config_default_off(self):
        ppo = load_ai_config()["ppo"]
        assert ppo.get("bounded_head_edge_penalty_coef", 0.0) == 0.0
        assert ppo["bounded_head_edge_low"] == 0.01 and ppo["bounded_head_edge_high"] == 0.99
