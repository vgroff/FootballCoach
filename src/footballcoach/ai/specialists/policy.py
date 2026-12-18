"""SpecialistPolicy: one specialist network (a copy of the main checkpoint).

The decision network is a frozen feature extractor; the execution network
(trunk + heads + its global spread parameters) trains. Two extra heads read the
execution trunk's output ``h`` (captured with a forward hook):

- ``run_duration``: the teammate's sprint time (passer / wildcard), a squashed
  normal on [0, run_max_s] with its own global log-std;
- ``outcome_value``: the trial's actual attacker reward when this specialist
  acts from this state (selector input; agent_plans/kick_specialists_plan.md).

Kick and run directions use the same distribution heads as the main trainer
(PPOTrainer._kick_dir_head / _kick_power_head / _kick_spin_dist /
_move_dir_head), so frames, bounds and log-probs are single-source.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from footballcoach.ai.action.distributions import SquashedNormalHead, _von_mises_entropy
from footballcoach.ai.obs.canonical import mirror_x, x_sign_of
from footballcoach.ai.ppo.trainer_common import _ai_types

OBS_KEYS_SKIP: frozenset = frozenset()


def log_kappa_for_deg(deg: float) -> float:
    """von Mises log-concentration whose angular std is ~deg (kappa = 1/sigma^2)."""
    return float(math.log(1.0 / math.radians(deg) ** 2))


def log_std_z_for_deg(deg: float) -> float:
    """Kick elevation: the z component's log-std for an elevation std of ~deg."""
    return float(math.log(math.sin(math.radians(deg))))


def _value_mlp(trunk_hidden: int, hidden: int) -> nn.Sequential:
    head = nn.Sequential(nn.Linear(trunk_hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    nn.init.zeros_(head[2].weight)
    nn.init.zeros_(head[2].bias)
    return head


class SpecialistExtras(nn.Module):
    """The specialist-only heads on the execution trunk's output ``h``.

    ``value`` (the PPO baseline, on the specialist's own reward) and
    ``outcome_value`` (the trial's actual attacker reward) read ``h.detach()``:
    one-decision rewards are noisy, and in the first multi-process test
    (2026-12-18) the value gradient through the shared trunk dominated the
    clipped gradient (norm 100-170) and moved the kick heads (KL 0.1-0.17 in
    2-4 minibatches). So only the policy trains the trunk."""

    def __init__(self, trunk_hidden: int, run_duration_init_frac: float, run_duration_log_std: float,
                 value_hidden: int = 128):
        super().__init__()
        self.run_duration = nn.Linear(trunk_hidden, 1)
        nn.init.zeros_(self.run_duration.weight)
        frac = min(max(float(run_duration_init_frac), 1e-3), 1.0 - 1e-3)
        nn.init.constant_(self.run_duration.bias, math.log(frac / (1.0 - frac)))
        self.run_duration_log_std = nn.Parameter(torch.full((1,), float(run_duration_log_std)))
        self.value = _value_mlp(trunk_hidden, value_hidden)
        self.outcome_value = _value_mlp(trunk_hidden, value_hidden)


class SpecialistPolicy:
    """One specialist: its OWN execution network (a copy of the main one) and
    SpecialistExtras, on a shared PPOTrainer that supplies the frozen decision
    network, the distribution-head helpers and their bounds. Several
    specialists in one process share one trainer (the decision network is
    frozen and identical for all of them)."""

    def __init__(self, trainer, execution_net, cfg: dict, *, has_run: bool):
        self.trainer = trainer
        self.ex = execution_net.to(trainer.device)
        self.cfg = cfg
        self.has_run = bool(has_run)
        self.device = trainer.device
        self.run_max_s = float(cfg.get("run_max_s", 3.0))
        ex = self.ex
        trunk_hidden = int(ex.trunk[-2].out_features) if isinstance(ex.trunk[-2], nn.Linear) else 256
        self.extras = SpecialistExtras(trunk_hidden, float(cfg.get("run_duration_init_frac", 0.4)),
                                       math.log(float(cfg.get("init_run_duration_std", 0.5)))).to(self.device)
        self._h = None
        ex.trunk.register_forward_hook(self._capture_h)
        for p in trainer.decision_net.parameters():
            p.requires_grad_(False)

    def _capture_h(self, _module, _inp, out) -> None:
        self._h = out

    # ------------------------------------------------------------------
    # initial spreads

    def set_initial_spreads(self) -> None:
        """Loose starting spreads (config specialists.init_*), in place."""
        c, ex = self.cfg, self.ex
        with torch.no_grad():
            ex.kick_dir_log_kappa.fill_(log_kappa_for_deg(float(c.get("init_kick_sideways_deg", 10.0))))
            ex.kick_dir_z_log_std.fill_(log_std_z_for_deg(float(c.get("init_kick_elevation_deg", 8.0))))
            ex.kick_power_log_std.fill_(math.log(float(c.get("init_kick_power_std", 0.35))))
            ex.kick_spin_log_std.fill_(math.log(float(c.get("init_kick_spin_std", 0.6))))
            ex.move_dir_log_kappa.fill_(log_kappa_for_deg(float(c.get("init_run_dir_deg", 20.0))))

    def spread_summary(self) -> dict:
        ex = self.ex
        t = self.trainer
        lk = float(ex.kick_dir_log_kappa.clamp(t.kick_dir_log_kappa_min, t.kick_dir_log_kappa_max))
        lz = float(ex.kick_dir_z_log_std.clamp(t.kick_dir_z_log_std_min, t.kick_dir_z_log_std_max))
        lm = float(ex.move_dir_log_kappa.clamp(t.move_dir_log_kappa_min, t.move_dir_log_kappa_max))
        return {
            "kick_sideways_deg": math.degrees(math.exp(-lk / 2.0)),
            "kick_elevation_deg": math.degrees(math.asin(min(1.0, math.exp(lz)))),
            "kick_power_std": math.exp(float(ex.kick_power_log_std.clamp(-5.0, 2.0))),
            "kick_spin_std": math.exp(float(ex.kick_spin_log_std.clamp(-5.0, 2.0).mean())),
            "run_dir_deg": math.degrees(math.exp(-lm / 2.0)),
            "run_duration_std": math.exp(float(self.extras.run_duration_log_std.clamp(-5.0, 2.0))),
        }

    # ------------------------------------------------------------------
    # forward

    def _forward(self, obs: dict):
        """Batched forward on canonical obs tensors -> (e_heads, h, x_sign)."""
        dev = self.device
        sf = obs["self_feat"].to(dev)
        of = obs["other_feat"].to(dev)
        em = obs["exists_mask"].to(dev)
        bf = obs["ball_feat"].to(dev)
        gf = obs["global_feat"].to(dev)
        sat, oat = _ai_types(obs)
        sat = sat.to(dev) if sat is not None else None
        oat = oat.to(dev) if oat is not None else None
        with torch.no_grad():
            d_heads = self.trainer.decision_net(sf, of, em, bf, gf, sat, oat)
        self._h = None
        e_heads = self.ex(sf, of, em, bf, gf, d_heads, sat, oat)
        h = self._h
        assert h is not None, "execution trunk hook did not fire"
        return e_heads, h, x_sign_of(sf)

    def _kick_dists(self, e_heads):
        t, ex = self.trainer, self.ex
        kd = t._kick_dir_head(e_heads.kick_direction, ex.kick_dir_log_kappa, ex.kick_dir_z_log_std)
        kp = t._kick_power_head(e_heads.kick_power, ex.kick_power_log_std)
        ks = t._kick_spin_dist(e_heads.kick_spin, ex.kick_spin_log_std)
        return kd, kp, ks

    def _run_dists(self, e_heads, h):
        t, ex = self.trainer, self.ex
        md = t._move_dir_head(e_heads.move_direction, ex.move_dir_log_kappa)
        dur = SquashedNormalHead(self.extras.run_duration(h), self.extras.run_duration_log_std,
                                 low=0.0, high=self.run_max_s, squash="sigmoid")
        return md, dur

    # ------------------------------------------------------------------
    # acting (no grad, one row)

    @torch.no_grad()
    def act(self, kicker_obs: dict, runner_obs: Optional[dict], deterministic: bool = False) -> dict:
        """Sample this specialist's action for one takeover.

        Obs dicts are the encoder's unbatched torch dicts (ObservationBatch
        .to_torch_dict()); a batch dim is added here. Returns world-frame
        physical values for the engine plus the raw samples and log-prob
        PPO needs."""
        ko = {k: v.unsqueeze(0) for k, v in kicker_obs.items()}
        e, h, xs = self._forward(ko)
        kd, kp, ks = self._kick_dists(e)
        if deterministic:
            kdir_raw, kpow_raw, kspin_raw = kd.mode_physical(), kp.dist.mean, ks.mean
        else:
            kdir_raw, kpow_raw, kspin_raw = kd.sample_raw(), kp.sample_raw(), ks.sample()
        lp = kd.log_prob(kdir_raw) + kp.log_prob(kpow_raw)
        if not self.trainer._kick_spin_frozen:
            lp = lp + ks.log_prob(kspin_raw).sum(dim=-1)
        kdir_phys = kdir_raw / (kdir_raw.norm(dim=-1, keepdim=True) + 1e-6)
        x_sign = float(xs.reshape(-1)[0])
        coeffs = self.trainer._kick_spin_world_coeffs(kspin_raw.squeeze(0), x_sign)
        out = {
            "kick_direction": mirror_x(kdir_phys.squeeze(0), x_sign).cpu().numpy().astype(np.float32),
            "kick_power_fraction": float(kp.to_physical(kpow_raw)),
            "kick_spin_coeffs": None if coeffs is None else coeffs.cpu().numpy().astype(np.float32),
            "kick_dir_raw": kdir_raw.squeeze(0).cpu().numpy().astype(np.float32),
            "kick_power_raw": kpow_raw.squeeze(0).cpu().numpy().astype(np.float32),
            "kick_spin_raw": kspin_raw.squeeze(0).cpu().numpy().astype(np.float32),
            "value": float(self.extras.value(h.detach()).reshape(-1)[0]),
            "outcome_value": float(self.extras.outcome_value(h.detach()).reshape(-1)[0]),
        }
        if self.has_run and runner_obs is not None:
            ro = {k: v.unsqueeze(0) for k, v in runner_obs.items()}
            re, rh, rxs = self._forward(ro)
            md, dur = self._run_dists(re, rh)
            if deterministic:
                mdir_raw, dur_raw = md.mode_physical(), dur.dist.mean
            else:
                mdir_raw, dur_raw = md.sample_raw(), dur.sample_raw()
            lp = lp + md.log_prob(mdir_raw) + dur.log_prob(dur_raw)
            r_sign = float(rxs.reshape(-1)[0])
            mphys = mdir_raw / (mdir_raw.norm(dim=-1, keepdim=True) + 1e-6)
            out.update({
                "run_direction": mirror_x(mphys.squeeze(0), r_sign).cpu().numpy().astype(np.float32),
                "run_duration_s": float(dur.to_physical(dur_raw)),
                "run_dir_raw": mdir_raw.squeeze(0).cpu().numpy().astype(np.float32),
                "run_duration_raw": dur_raw.squeeze(0).cpu().numpy().astype(np.float32),
            })
        out["log_prob"] = float(lp.reshape(-1)[0])
        return out

    # ------------------------------------------------------------------
    # training (batched, with grad)

    def evaluate(self, batch: dict) -> dict:
        """Log-prob, entropy, value and outcome value of stored actions.

        ``batch``: "kicker_obs" (dict of (B, ...) tensors), "kick_dir_raw"
        (B, 3), "kick_power_raw" (B, 1), "kick_spin_raw" (B, S); with a run
        also "runner_obs", "run_dir_raw" (B, 2), "run_duration_raw" (B, 1)."""
        e, h, _ = self._forward(batch["kicker_obs"])
        kd, kp, ks = self._kick_dists(e)
        dev = self.device
        lp = kd.log_prob(batch["kick_dir_raw"].to(dev)) + kp.log_prob(batch["kick_power_raw"].to(dev))
        ent = kd.entropy() + kp.entropy()
        if not self.trainer._kick_spin_frozen:
            lp = lp + ks.log_prob(batch["kick_spin_raw"].to(dev)).sum(dim=-1)
            ent = ent + ks.entropy().sum(dim=-1)
        value = self.extras.value(h.detach()).reshape(-1)
        outcome_value = self.extras.outcome_value(h.detach()).reshape(-1)
        if self.has_run:
            re, rh, _ = self._forward(batch["runner_obs"])
            md, dur = self._run_dists(re, rh)
            lp = lp + md.log_prob(batch["run_dir_raw"].to(dev)) + dur.log_prob(batch["run_duration_raw"].to(dev))
            ent = ent + md.entropy() + dur.entropy()
        ent = ent.reshape(-1) if ent.dim() > 0 else ent.expand(value.shape[0])
        if ent.shape[0] != value.shape[0]:
            ent = ent.expand(value.shape[0])
        return {"log_prob": lp.reshape(-1), "entropy": ent, "value": value, "outcome_value": outcome_value}

    # ------------------------------------------------------------------
    # parameters / state

    def spread_parameters(self) -> list:
        ex = self.ex
        return [ex.kick_dir_log_kappa, ex.kick_dir_z_log_std, ex.kick_power_log_std, ex.kick_spin_log_std,
                ex.move_dir_log_kappa, self.extras.run_duration_log_std]

    def trainable_parameters(self) -> tuple[list, list]:
        """(network params, spread params), both requiring grad."""
        spread_ids = {id(p) for p in self.spread_parameters()}
        net = [p for p in list(self.ex.parameters()) + list(self.extras.parameters())
               if id(p) not in spread_ids and p.requires_grad]
        spread = self.spread_parameters()
        for p in spread:
            p.requires_grad_(True)
        return net, spread

    def state(self) -> dict:
        """CPU state dicts a worker needs (the decision net is the main one)."""
        return {
            "execution": {k: v.detach().cpu() for k, v in self.ex.state_dict().items()},
            "extras": {k: v.detach().cpu() for k, v in self.extras.state_dict().items()},
        }

    def load_state(self, state: dict) -> None:
        self.ex.load_state_dict(state["execution"])
        self.extras.load_state_dict(state["extras"])


def build_specialists(checkpoint: str, cfg: dict, names, *, device: str = "cpu"):
    """(main trainer, {name: SpecialistPolicy}) from a main checkpoint on
    ``device``. The trainer IS the frozen main network (its own
    execution_net untouched); each specialist gets a deep copy of that
    execution network, taken before any hook is registered."""
    from pathlib import Path
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    trainer = PPOTrainer.from_config(device=torch.device(device), inference_only=True)
    trainer.load_checkpoint(Path(checkpoint), reset_optimizer=True)
    return trainer, specialists_from_trainer(trainer, cfg, names)


def specialists_from_trainer(trainer, cfg: dict, names) -> dict:
    """{name: SpecialistPolicy} on ``trainer`` (left as the frozen main
    network); each specialist gets a deep copy of its execution network."""
    import copy
    from footballcoach.ai.specialists import RUN_ARMS

    trainer.decision_net.eval()
    trainer.execution_net.eval()
    copies = {name: copy.deepcopy(trainer.execution_net) for name in names}
    return {name: SpecialistPolicy(trainer, copies[name], cfg, has_run=name in RUN_ARMS) for name in names}
