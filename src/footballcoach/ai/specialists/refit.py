"""Selector teacher for the main network's refit (agent_plans/kick_specialists_plan.md, Refit).

On the ball carrier's phase-2 rows of a distill refit (ppo/distill_pretrain.py),
the kick the selector would play becomes the anchor's KICK HEADS (direction,
power, spin: the specialist's mean, in the same raw head space, because every
specialist is a copy of the main execution network). Every other head, the
kick gate included, keeps the network teacher: WHEN to kick stays PPO's, WHAT
kick to play comes from the specialists. The KL's kick sub-heads are already
weighted by the teacher's kick probability (distill_pretrain.soft_actions), so
the label counts where the main network would actually kick.

Rows (the states the selector was trained and evaluated on, episode.run_episode):
real (not counterfactual) rows with the phase-2 task id, the player in
possession, and ``min_attackers`` = 2 (default): a non-goalkeeper teammate on
the pitch who is not in an offside position (offside_line_dist > 0 is the same
offside_line_distance test as skip_offside_runner's; takeovers never happen
there, so no specialist was trained on those states).

Selector v0: argmax over the specialists' outcome_value heads, the run arms
(passer, wildcard) only with a teammate (the same rule as episode.py's
"selector" arm).

Config, ``distill_pretrain.selector_teacher`` (absent / null = off)::

    {"specialists": "checkpoints/specialists_run10/iter120.pt",
     "main_checkpoint": "checkpoints/phase2_run111/checkpoint16.pt",
     "weight": 4.0, "min_attackers": 2, "fit_kick_spin": true}

``main_checkpoint`` must be the main network the specialists were trained
against (its decision net is theirs). ``fit_kick_spin`` adds the spin head to
the refit KL on every row (distill_pretrain leaves it out otherwise).

Kick modes (the student built with ppo.kick_modes = number of specialists;
agent_plans/kick_specialists_plan.md "Kick modes"): mode i is specialist i
(SPECIALISTS order). On the selector's rows the KL's kick sub-heads are taken
from the CHOSEN specialist's mode (teacher forcing, so the label trains its
own mode), the mode head gets ``mode_ce_weight`` x cross-entropy to the
selector's choice, and every other mode gets the same kick-only KL to its own
specialist's kick, x ``other_modes_weight`` (so each mode is a whole
specialist, not only where it is chosen: a misrouted near-tie still plays a
good kick). Defaults 1.0 / 1.0.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from footballcoach.ai.specialists import RUN_ARMS, SPECIALISTS

_REQUIRED = {"specialists", "main_checkpoint", "weight"}
_OPTIONAL = {"min_attackers", "fit_kick_spin", "batch_size", "mode_ce_weight", "other_modes_weight"}


def validate(cfg: dict) -> dict:
    cfg = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    missing = _REQUIRED - set(cfg)
    if missing:
        raise ValueError(f"selector_teacher: needs {sorted(missing)}")
    unknown = set(cfg) - _REQUIRED - _OPTIONAL
    if unknown:
        raise ValueError(f"selector_teacher: unknown key(s) {sorted(unknown)}")
    if int(cfg.get("min_attackers", 2)) not in (1, 2):
        raise ValueError("selector_teacher: min_attackers must be 1 or 2")
    return cfg


def _field(name: str) -> int:
    from footballcoach.ai.ppo.distill_pretrain import _player_field
    return _player_field(name)


def teammate_columns(obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """((N,) bool any outfield teammate on the pitch, (N,) bool one of them onside).
    Outfield teammate = exists, own team, not a goalkeeper (keeper_att is the
    attacking side's goalkeeper, never the runner)."""
    of = obs["other_feat"]
    mate = ((of[:, :, _field("exists")] > 0.5) & (of[:, :, _field("is_own_team")] > 0.5)
            & (of[:, :, _field("is_goalkeeper")] < 0.5))
    onside = mate & (of[:, :, _field("offside_line_dist")] <= 0.0)
    return mate.any(dim=1), onside.any(dim=1)


def label_rows(obs: dict, min_attackers: int = 2) -> torch.Tensor:
    """(N,) bool: the rows the selector labels (see module docstring). ``obs``
    are real rollout rows (no counterfactual copies)."""
    from footballcoach.ai.ppo.distill import phase_row_mask
    has_ball = obs["self_feat"][:, _field("has_possession")] > 0.5
    not_gk = obs["self_feat"][:, _field("is_goalkeeper")] < 0.5
    mate, onside = teammate_columns(obs)
    rows = phase_row_mask(obs["global_feat"], 2) & has_ball & not_gk
    if min_attackers >= 2:
        rows &= onside
    else:
        rows &= onside | ~mate
    return rows


class SelectorTeacher:
    """The three specialists on their own frozen copy of the main network
    (never the refit's student: SpecialistPolicy freezes its trainer's
    decision net), inference only."""

    def __init__(self, specialists_path: str, main_checkpoint: str, device):
        from footballcoach.ai.config import load_ai_config
        from footballcoach.ai.specialists.policy import build_specialists
        ck = torch.load(specialists_path, map_location="cpu", weights_only=False)
        scfg = dict(ck.get("config") or load_ai_config()["specialists"])
        self.iteration = ck.get("iteration")
        self.trainer, self.policies = build_specialists(main_checkpoint, scfg, SPECIALISTS, device=str(device))
        for name in SPECIALISTS:
            self.policies[name].load_state(ck["policies"][name])
            self.policies[name].ex.eval()
            self.policies[name].extras.eval()
            for p in list(self.policies[name].ex.parameters()) + list(self.policies[name].extras.parameters()):
                p.requires_grad_(False)

    @torch.no_grad()
    def label(self, obs: dict, batch_size: int = 4096) -> dict:
        """On every row of ``obs``: {"scores": (N, 3) outcome values in
        SPECIALISTS order, "choice": (N,) index of the selected specialist,
        "kick_direction" / "kick_power" / "kick_spin": its raw head outputs
        (the anchor layout), on CPU}. Run arms are excluded on rows without a
        teammate."""
        n = len(obs["self_feat"])
        mate, _ = teammate_columns(obs)
        keys = [k for k in obs if not k.endswith("physics_full")]     # what a teacher is shown (_teacher_obs)
        scores, heads = [], {k: [] for k in ("kick_direction", "kick_power", "kick_spin")}
        for s in range(0, n, batch_size):
            mb = {k: obs[k][s:s + batch_size] for k in keys}
            sc, hd = [], {k: [] for k in heads}
            for name in SPECIALISTS:
                e, h, _ = self.policies[name]._forward(mb)
                sc.append(self.policies[name].extras.outcome_value(h).reshape(-1).cpu())
                for k in hd:
                    hd[k].append(getattr(e, k).cpu())
            scores.append(torch.stack(sc, dim=1))
            for k in heads:
                heads[k].append(torch.stack(hd[k], dim=1))     # (b, 3, dim)
        scores = torch.cat(scores)
        heads = {k: torch.cat(v) for k, v in heads.items()}
        run_cols = torch.tensor([name in RUN_ARMS for name in SPECIALISTS])
        masked = scores.masked_fill(run_cols.unsqueeze(0) & ~mate.cpu().unsqueeze(1), -math.inf)
        choice = masked.argmax(dim=1)
        ar = torch.arange(n)
        return {"scores": scores, "choice": choice, **{k: v[ar, choice] for k, v in heads.items()},
                "per_spec": heads}


def attach_selector_targets(data: dict, teacher: SelectorTeacher, weight: float, min_attackers: int = 2,
                            batch_size: int = 4096, per_mode: bool = False) -> dict:
    """In place, after the teacher anchor (and any run / pass targets): on the
    selector's rows the anchor's kick direction / power / spin become the
    selected specialist's, kl_w = ``weight``, bc_kick = 1. The kick gate and
    every other head keep the network teacher. Returns {"rows": n,
    "mix": {specialist: share}} for the log.

    ``per_mode`` (a kick-modes student): also ``data["sel_choice"]`` ((N,)
    long, the chosen specialist, -1 off the selector's rows) and
    ``data["sel_kicks"]`` ({kick key: (N, n_specialists, dim)}, every
    specialist's raw kick), see distill_pretrain.kick_mode_terms."""
    n_real = int((~data["is_cf"]).sum())
    obs = {k: v[:n_real] for k, v in data["obs"].items()}
    rows = label_rows(obs, min_attackers) & (data["bc_pass"][:n_real] == 0) & (data["bc_run"][:n_real] == 0)
    idx = torch.nonzero(rows).squeeze(-1)
    if len(idx) == 0:
        return {"rows": 0, "mix": {}}
    lab = teacher.label({k: v[idx] for k, v in obs.items()}, batch_size)
    anchor = data["anchor"]
    for k in ("kick_direction", "kick_power", "kick_spin"):
        if k in anchor:
            anchor[k][idx] = lab[k].to(anchor[k].dtype)
    data["kl_w"][idx] = float(weight)
    data["bc_kick"][idx] = 1.0
    if per_mode:
        n = len(data["kl_w"])
        data["sel_choice"] = torch.full((n,), -1, dtype=torch.long)
        data["sel_choice"][idx] = lab["choice"].long()
        data["sel_kicks"] = {}
        for k, v in lab["per_spec"].items():
            if k in anchor:
                data["sel_kicks"][k] = torch.zeros((n,) + tuple(v.shape[1:]), dtype=anchor[k].dtype)
                data["sel_kicks"][k][idx] = v.to(anchor[k].dtype)
    counts = torch.bincount(lab["choice"], minlength=len(SPECIALISTS)).float()
    return {"rows": len(idx), "mix": {name: float(counts[i] / len(idx)) for i, name in enumerate(SPECIALISTS)}}


def kick_label_errors(e, anchor: dict) -> dict:
    """Per row: the angle (deg) between the student's and the label's mean
    kick direction (KickDirectionHead: azimuth from raw (x, y), elevation
    z = tan(pitch)), and |raw power diff|, |raw spin diff| (summed)."""
    def unit(raw):
        xy = raw[:, :2]
        hor = xy / xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v = torch.cat([hor, raw[:, 2:3]], dim=-1)
        return v / v.norm(dim=-1, keepdim=True)
    cos = (unit(e.kick_direction.float()) * unit(anchor["kick_direction"].float())).sum(-1).clamp(-1.0, 1.0)
    out = {"angle_deg": torch.rad2deg(torch.acos(cos)),
           "power_raw": (e.kick_power.float() - anchor["kick_power"].float()).abs().reshape(-1)}
    if "kick_spin" in anchor:
        out["spin_raw"] = (e.kick_spin.float() - anchor["kick_spin"].float()).abs().sum(-1)
    return out
