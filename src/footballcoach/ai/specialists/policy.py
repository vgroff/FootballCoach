"""SpecialistPolicy: one specialist network (a copy of the main checkpoint).

The decision network is a frozen feature extractor; the execution network
(trunk + heads + its global spread parameters) trains. Two extra heads read the
execution trunk's output ``h`` (captured with a forward hook):

- ``run_duration``: the teammate's sprint time (passer / wildcard), a squashed
  normal on [0, run_max_s] with its own global log-std;
- ``outcome_value``: the trial's actual attacker reward when this specialist
  acts from this state (selector input; agent_plans/kick_specialists_plan.md);
- ``run_kick`` (opt-in, config ``run_kick_conditioned``): the teammate's run
  sees the ACTUAL kick. An MLP on [runner h, kick features] -> (turn of the run
  direction in radians, shift of the run-duration logit), last layer zero-init
  so a warm-started specialist acts exactly as before until it learns to use
  it. Kick features (KICK_FEAT_DIM, in the runner's canonical frame): sampled
  and mean kick direction (3 + 3, unit vectors, so elevation included),
  sampled and mean power fraction (1 + 1), sampled and mean spin coefficients
  (topspin, sidespin; 2 + 2, zeros while the spin head is frozen);
  computed at act time and stored, so the PPO update sees the same inputs.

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
KICK_FEAT_DIM = 12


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
                 value_hidden: int = 128, run_kick_conditioned: bool = False, run_kick_hidden: int = 64):
        super().__init__()
        self.run_duration = nn.Linear(trunk_hidden, 1)
        nn.init.zeros_(self.run_duration.weight)
        frac = min(max(float(run_duration_init_frac), 1e-3), 1.0 - 1e-3)
        nn.init.constant_(self.run_duration.bias, math.log(frac / (1.0 - frac)))
        self.run_duration_log_std = nn.Parameter(torch.full((1,), float(run_duration_log_std)))
        self.value = _value_mlp(trunk_hidden, value_hidden)
        self.outcome_value = _value_mlp(trunk_hidden, value_hidden)
        self.run_kick = None
        if run_kick_conditioned:
            self.run_kick = nn.Sequential(nn.Linear(trunk_hidden + KICK_FEAT_DIM, run_kick_hidden), nn.ReLU(),
                                          nn.Linear(run_kick_hidden, 2))
            nn.init.zeros_(self.run_kick[2].weight)
            nn.init.zeros_(self.run_kick[2].bias)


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
                                       math.log(float(cfg.get("init_run_duration_std", 0.5))),
                                       run_kick_conditioned=self.has_run and bool(cfg.get("run_kick_conditioned", False)),
                                       ).to(self.device)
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

    def _run_dists(self, e_heads, h, kick_feat: Optional[torch.Tensor] = None):
        t, ex = self.trainer, self.ex
        move = e_heads.move_direction
        dur_mean = self.extras.run_duration(h)
        if self.extras.run_kick is not None:
            assert kick_feat is not None, "run_kick_conditioned needs the kick features"
            d = self.extras.run_kick(torch.cat([h, kick_feat.to(h.device, h.dtype)], dim=-1))
            c, s_ = torch.cos(d[:, 0:1]), torch.sin(d[:, 0:1])
            move = torch.cat([move[:, 0:1] * c - move[:, 1:2] * s_, move[:, 0:1] * s_ + move[:, 1:2] * c], dim=-1)
            dur_mean = dur_mean + d[:, 1:2]
        md = t._move_dir_head(move, ex.move_dir_log_kappa)
        dur = SquashedNormalHead(dur_mean, self.extras.run_duration_log_std,
                                 low=0.0, high=self.run_max_s, squash="sigmoid")
        return md, dur

    def _kick_feat(self, kd, kp, ks, kdir_raw, kpow_raw, kspin_raw, x_sign: float, r_sign: float) -> torch.Tensor:
        """(1, KICK_FEAT_DIM) kick features in the runner's canonical frame."""
        def to_runner(v):
            v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
            return mirror_x(mirror_x(v.squeeze(0), x_sign), r_sign).reshape(1, -1)
        mean_dir = kd.mode_physical()
        sampled_pow = kp.to_physical(kpow_raw).reshape(1, 1)
        mean_pow = kp.to_physical(kp.dist.mean).reshape(1, 1)

        def spin(raw):
            # Physical (topspin, sidespin) in [-1, 1]; a horizontal mirror
            # negates sidespin (PPOTrainer._kick_spin_world_coeffs).
            if self.trainer._kick_spin_frozen or raw.shape[-1] != 2:
                return torch.zeros(1, 2, device=raw.device)
            c = 2.0 * torch.sigmoid(raw.reshape(1, 2)) - 1.0
            return torch.cat([c[:, 0:1], c[:, 1:2] * (x_sign * r_sign)], dim=-1)
        return torch.cat([to_runner(kdir_raw), to_runner(mean_dir), sampled_pow, mean_pow,
                          spin(kspin_raw), spin(ks.mean)], dim=-1).float()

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
            r_sign = float(rxs.reshape(-1)[0])
            kfeat = None
            if self.extras.run_kick is not None:
                kfeat = self._kick_feat(kd, kp, ks, kdir_raw, kpow_raw, kspin_raw, x_sign, r_sign)
                out["run_kick_feat"] = kfeat.squeeze(0).cpu().numpy().astype(np.float32)
            md, dur = self._run_dists(re, rh, kfeat)
            if deterministic:
                mdir_raw, dur_raw = md.mode_physical(), dur.dist.mean
            else:
                mdir_raw, dur_raw = md.sample_raw(), dur.sample_raw()
            lp = lp + md.log_prob(mdir_raw) + dur.log_prob(dur_raw)
            mphys = mdir_raw / (mdir_raw.norm(dim=-1, keepdim=True) + 1e-6)
            out.update({
                "run_direction": mirror_x(mphys.squeeze(0), r_sign).cpu().numpy().astype(np.float32),
                "run_duration_s": float(dur.to_physical(dur_raw)),
                "run_dir_raw": mdir_raw.squeeze(0).cpu().numpy().astype(np.float32),
                "run_duration_raw": dur_raw.squeeze(0).cpu().numpy().astype(np.float32),
            })
        out["log_prob"] = float(lp.reshape(-1)[0])
        return out

    @torch.no_grad()
    def predict_outcome(self, kicker_obs: dict) -> float:
        """The outcome-value head's prediction of the trial's actual attacker
        reward if this specialist takes this takeover (selector v0 input)."""
        ko = {k: v.unsqueeze(0) for k, v in kicker_obs.items()}
        _, h, _ = self._forward(ko)
        return float(self.extras.outcome_value(h.detach()).reshape(-1)[0])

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
            kf = batch.get("run_kick_feat")
            md, dur = self._run_dists(re, rh, kf.to(dev) if kf is not None else None)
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
        """Strict, except that a state saved before run_kick existed loads
        into a run_kick policy (the head then starts at its zero init)."""
        self.ex.load_state_dict(state["execution"])
        missing, unexpected = self.extras.load_state_dict(state["extras"], strict=False)
        bad = [k for k in missing if not k.startswith("run_kick.")] + list(unexpected)
        if bad:
            raise RuntimeError(f"specialist extras state mismatch: {bad}")


def build_specialists(checkpoint: str, cfg: dict, names, *, device: str = "cpu", keep_kick_modes: bool = False):
    """(main trainer, {name: SpecialistPolicy}) from a main checkpoint on
    ``device``. The trainer IS the frozen main network (its own
    execution_net untouched); each specialist gets a deep copy of that
    execution network, taken before any hook is registered."""
    from pathlib import Path
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    trainer = PPOTrainer.from_config(device=torch.device(device), inference_only=True)
    trainer.load_checkpoint(Path(checkpoint), reset_optimizer=True)
    return trainer, specialists_from_trainer(trainer, cfg, names, keep_kick_modes=keep_kick_modes)


def specialists_from_trainer(trainer, cfg: dict, names, keep_kick_modes: bool = False) -> dict:
    """{name: SpecialistPolicy} on ``trainer`` (left as the frozen main
    network); each specialist gets a deep copy of its execution network.
    ``keep_kick_modes``: leave the copies' kick modes (ppo.kick_modes) in place,
    for an arm that plays a mode network's OWN kick and is never trained or
    saved as a specialist (eval_selector's student_kick). Default: drop them
    (specialists are single-head networks)."""
    import copy
    from footballcoach.ai.specialists import RUN_ARMS

    trainer.decision_net.eval()
    trainer.execution_net.eval()
    copies = {name: copy.deepcopy(trainer.execution_net) for name in names}
    for c in copies.values():
        # Specialists are single-kick-head networks (their saved states have no
        # kick modes); a main network migrated to ppo.kick_modes still plays its
        # single head's kick, which is what each copy keeps. Refuses trained modes.
        if getattr(c, "kick_modes", 0) and not keep_kick_modes:
            c.drop_kick_modes()
    return {name: SpecialistPolicy(trainer, copies[name], cfg, has_run=name in RUN_ARMS) for name in names}
