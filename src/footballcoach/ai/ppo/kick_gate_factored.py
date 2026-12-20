"""Kick-gate-factored PPO: a kick-conditioned baseline and a split clip
(agent_plans/kick_gate_factored_plan.md).

The policy factors as pi(kick | s) * pi(rest | s, kick). The kick gate keeps
today's advantage A (baseline V). Every other head (kick direction / power /
spin, move heads, other gates) uses the baseline Q(s, k) for the gate sample k
that row actually took, which is unbiased for them, via

    Q(s, k) = V(s) + (k - p) D(s),   D(s) ~= Q(s, kick) - Q(s, no kick),

p = the behaviour policy's P(kick). So A_cond = A - (k - p) D(s) (only the
time-t baseline of the GAE sum changes). D is a small head on the critic's
input features, detached from the trunk, fit by least squares of (k - p) D on
A (minimiser: exactly Q1 - Q0). The two groups get their own clipped ratios, so
a large move of the gate can no longer switch the kick heads' gradient off.

Config ``ppo.kick_gate_factored`` (absent = off)::

    {"mode": "off" | "shadow" | "on", "gap_lr": 1e-3, "gap_hidden": 64,
     "refit_epochs": 0, "refit_patience": 3, "refit_minibatch": 256}

"shadow": D is trained and the probes are logged, the policy update is exactly
today's. "on": the conditioned advantage and the split surrogate are used.
refit_epochs > 0 (with mode shadow / on): the PPG value refit also fits D after
every cycle (PPOUpdateMixin._kick_gap_refit), on that cycle's kick-eligible
train rows with the final network's critic features, early-stopped on the
held-out episodes, and logs the held-out go / no-go numbers (refit_report).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

MODES = ("off", "shadow", "on")
_KEYS = {"mode", "gap_lr", "gap_hidden", "refit_epochs", "refit_patience", "refit_minibatch"}
DEFAULTS = {"mode": "off", "gap_lr": 1e-3, "gap_hidden": 64, "refit_epochs": 0, "refit_patience": 3,
            "refit_minibatch": 256}


def parse_config(raw: Optional[dict]) -> dict:
    cfg = {k: v for k, v in (raw or {}).items() if not str(k).startswith("_")}
    unknown = set(cfg) - _KEYS
    if unknown:
        raise ValueError(f"ppo.kick_gate_factored: unknown key(s) {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if cfg["mode"] not in MODES:
        raise ValueError(f"ppo.kick_gate_factored.mode must be one of {MODES} (got {cfg['mode']!r})")
    return cfg


class KickGapHead(nn.Module):
    """D(s): MLP on the critic's input features, last layer zero-initialised
    (D = 0 = today's baseline until it has learned something)."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class ValueInputCapture:
    """Forward pre-hook on execution_net.value_head: keeps the critic's input
    features of the latest forward pass (detached)."""

    def __init__(self, value_head: nn.Module):
        self.features: Optional[torch.Tensor] = None
        self._handle = value_head.register_forward_pre_hook(self._hook)

    def _hook(self, _module, inputs) -> None:
        self.features = inputs[0].detach()

    def take(self) -> torch.Tensor:
        f = self.features
        if f is None:
            raise RuntimeError("kick_gate_factored: the value head did not run in this forward pass")
        self.features = None
        return f

    def remove(self) -> None:
        self._handle.remove()


def behaviour_kick_prob(kick_lp: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """P(kick) under the behaviour policy from the stored log-prob of the
    gate's sampled value k (log P(k))."""
    q = kick_lp.exp().clamp(0.0, 1.0)
    return torch.where(k > 0.5, q, 1.0 - q)


def conditioned_advantage(adv: torch.Tensor, k: torch.Tensor, p: torch.Tensor, gap: torch.Tensor,
                          eligible: torch.Tensor) -> torch.Tensor:
    """A - (k - p) D on eligible rows, A elsewhere (raw, unnormalised scale)."""
    return torch.where(eligible, adv - (k - p) * gap, adv)


def gap_loss(gap: torch.Tensor, k: torch.Tensor, p: torch.Tensor, adv: torch.Tensor,
             eligible: torch.Tensor, adv_var: float) -> torch.Tensor:
    """Least squares of (k - p) D on the raw advantage over eligible rows,
    divided by var(A) there (scale-free). 0 (with grad) when no row is eligible."""
    w = eligible.float()
    err = ((k - p) * gap - adv) ** 2
    return (err * w).sum() / w.sum().clamp(min=1.0) / max(adv_var, 1e-8)


def gate_terms(new_cols: torch.Tensor, old_cols: torch.Tensor, kick_col: int, opp_mask: Optional[torch.Tensor],
               grad_scale: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """(new, old) log-prob of the kick gate's term as it sits inside the
    (opportunity-masked, grad-scaled) total: mask * col, with the same
    value-preserving gradient scaling as PPOUpdateMixin._mask_total_log_probs."""
    new = new_cols[:, kick_col]
    old = old_cols[:, kick_col]
    if grad_scale is not None:
        s = grad_scale[kick_col]
        new = new.detach() + s * (new - new.detach())
    if opp_mask is not None:
        new = new * opp_mask[:, kick_col]
        old = old * opp_mask[:, kick_col]
    return new, old


def zero_grad_region(ratio: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    """Rows where PPO's clipped surrogate gives zero gradient (the ratio is
    past the clip on the side the advantage pushes)."""
    return ((adv > 0) & (ratio > 1.0 + clip)) | ((adv < 0) & (ratio < 1.0 - clip))


def split_policy_loss(loss_ratio_fn, dual_clip_fn, new_total: torch.Tensor, old_total: torch.Tensor,
                      gate_new: torch.Tensor, gate_old: torch.Tensor, adv: torch.Tensor, adv_cond: torch.Tensor,
                      weights: torch.Tensor, clip: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of two clipped surrogates: the gate's ratio with ``adv``, the rest's
    (total minus the gate's term) with ``adv_cond``. Returns (loss, per-sample).
    ``loss_ratio_fn`` / ``dual_clip_fn`` = the trainer's _loss_ratio /
    _apply_dual_clip, so overflow capping and dual-clip stay single-source."""
    def surr(r, a):
        return dual_clip_fn(torch.min(r * a, torch.clamp(r, 1.0 - clip, 1.0 + clip) * a), a)
    r_gate = loss_ratio_fn(gate_new - gate_old)
    r_rest = loss_ratio_fn((new_total - gate_new) - (old_total - gate_old))
    per_sample = -(surr(r_gate, adv) + surr(r_rest, adv_cond)) * weights
    return per_sample.mean(), per_sample


def probe_stats(joint_ratio: torch.Tensor, rest_ratio: torch.Tensor, adv: torch.Tensor, adv_cond: torch.Tensor,
                k: torch.Tensor, eligible: torch.Tensor, clip: float) -> dict:
    """Per-minibatch probe sums over the rows that kicked (k = 1, eligible):
    n, joint ratio in the zero-gradient region, ... while the rest-only ratio
    is not (starved), sum / sum of squares of A and A_cond (variance share)."""
    rows = eligible & (k > 0.5)
    zj = zero_grad_region(joint_ratio, adv, clip) & rows
    zr = zero_grad_region(rest_ratio, adv_cond, clip)
    a, c = adv[rows], adv_cond[rows]
    return {
        "n": float(rows.sum()),
        "joint_zero": float(zj.sum()),
        "starved": float((zj & ~zr).sum()),
        "a_sum": float(a.sum()), "a_sq": float((a ** 2).sum()),
        "c_sum": float(c.sum()), "c_sq": float((c ** 2).sum()),
    }


def summarise_probes(parts: list) -> dict:
    """Totals of probe_stats dicts -> shares and the noise reduction.

    msq_removed_pct (primary): on kick rows, 100 * (1 - sum A_cond^2 / sum A^2)
    of the NORMALISED advantages (centred on the whole batch's mean, as PPO uses
    them): the kick params' policy-gradient noise scales with this second moment,
    including the rows' common offset Q(s, kick) - V(s), which is exactly what D
    removes. var_removed_pct (secondary): the same with variances centred on the
    kick rows' own means, i.e. ignoring that offset."""
    if not parts:
        return {}
    tot = {k: sum(p[k] for p in parts) for k in parts[0]}
    n = tot["n"]
    if n < 2:
        return {"kick_rows": n}
    var_a = tot["a_sq"] / n - (tot["a_sum"] / n) ** 2
    var_c = tot["c_sq"] / n - (tot["c_sum"] / n) ** 2
    return {"kick_rows": n, "joint_zero_pct": 100.0 * tot["joint_zero"] / n,
            "starved_pct": 100.0 * tot["starved"] / n,
            "msq_removed_pct": 100.0 * (1.0 - tot["c_sq"] / tot["a_sq"]) if tot["a_sq"] > 0 else math.nan,
            "var_removed_pct": 100.0 * (1.0 - var_c / var_a) if var_a > 0 else math.nan}


def fit_gap(head: nn.Module, opt: torch.optim.Optimizer, train: tuple, val: Optional[tuple], epochs: int,
            patience: int, chunk: int, device) -> tuple[int, float]:
    """Fit D by minibatch least squares on fixed features (pure; no trainer).
    train / val = (features, k, p, adv) on kick-eligible rows (CPU tensors).
    Early stopping on the val gap loss, best state restored; without val, all
    epochs run. Returns (epochs run, best val loss or nan). Leaves head in eval mode."""
    import copy
    f_tr, k_tr, p_tr, a_tr = train
    var_tr = float(a_tr.var())

    def _val_loss() -> float:
        if val is None or len(val[3]) < 2:
            return math.nan
        f, k, p, a = val
        with torch.no_grad():
            gap = torch.cat([head(f[i:i + chunk].to(device)).float().cpu() for i in range(0, len(f), chunk)])
        return float(gap_loss(gap, k, p, a, torch.ones(len(a), dtype=torch.bool), float(a.var())))

    head.eval()
    best_loss, best_state, bad, done = _val_loss(), copy.deepcopy(head.state_dict()), 0, 0
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(a_tr))
        for i in range(0, len(a_tr), chunk):
            idx = perm[i:i + chunk]
            gl = gap_loss(head(f_tr[idx].to(device)), k_tr[idx].to(device), p_tr[idx].to(device),
                          a_tr[idx].to(device), torch.ones(len(idx), dtype=torch.bool, device=device), var_tr)
            opt.zero_grad(set_to_none=True)
            gl.backward()
            opt.step()
        done += 1
        head.eval()
        vl = _val_loss()
        if math.isnan(vl):
            continue
        if math.isnan(best_loss) or vl < best_loss - 1e-4:
            best_loss, best_state, bad = vl, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if not math.isnan(best_loss):
        head.load_state_dict(best_state)
    head.eval()
    return done, best_loss


def refit_report(gap: torch.Tensor, k: torch.Tensor, p: torch.Tensor, adv: torch.Tensor, center: float = 0.0,
                 n_boot: int = 200, seed: int = 0) -> dict:
    """Held-out go / no-go numbers for a fitted D, on kick-ELIGIBLE rows only
    (all inputs already restricted to them; raw advantage scale; ``center`` =
    the mean advantage over the WHOLE batch, the centre PPO normalises with):

    - msq_removed_pct (primary): on the rows that kicked (k = 1),
      100 * (1 - sum (A_cond - center)^2 / sum (A - center)^2), A_cond = A -
      (1 - p) D: the share of the kick params' policy-gradient noise (second
      moment of their advantage, offset included) that D removes, = the PPO
      probe of the same name; bootstrap 95% interval over those rows (ci_lo /
      ci_hi). D = 0 gives exactly 0.
    - var_removed_pct (secondary): the same with variances centred on the kick
      rows' own mean (ignores the common offset Q(s, kick) - V(s)).
    - r2_pct: 100 * (1 - sum (A - (k - p) D - center)^2 / sum (A - center)^2) over
      all eligible rows: the share of the eligible rows' A^2 the regression
      explains, relative to D = 0 (which gives exactly 0).
    - kick_rows, eligible_rows, gap_mean, gap_std.
    "Clearly helps" = ci_lo > 0."""
    out = {"eligible_rows": int(len(adv)), "kick_rows": int((k > 0.5).sum())}
    if len(adv) > 1:
        sse = float(((adv - (k - p) * gap - center) ** 2).sum())
        sst = float(((adv - center) ** 2).sum())
        out["r2_pct"] = 100.0 * (1.0 - sse / sst) if sst > 0 else math.nan
        out["gap_mean"], out["gap_std"] = float(gap.mean()), float(gap.std())
    kick = k > 0.5
    a, c = adv[kick].double() - center, (adv - (k - p) * gap)[kick].double() - center
    if len(a) < 3 or float((a ** 2).sum()) <= 0:
        return {**out, "msq_removed_pct": math.nan, "var_removed_pct": math.nan, "ci_lo": math.nan, "ci_hi": math.nan}
    out["msq_removed_pct"] = 100.0 * (1.0 - float((c ** 2).sum()) / float((a ** 2).sum()))
    out["var_removed_pct"] = 100.0 * (1.0 - float(c.var()) / float(a.var())) if float(a.var()) > 0 else math.nan
    g = torch.Generator().manual_seed(seed)
    boots = []
    for _ in range(n_boot):
        i = torch.randint(0, len(a), (len(a),), generator=g)
        sa = float((a[i] ** 2).sum())
        if sa > 0:
            boots.append(100.0 * (1.0 - float((c[i] ** 2).sum()) / sa))
    if boots:
        b = torch.tensor(boots)
        out["ci_lo"], out["ci_hi"] = float(b.quantile(0.025)), float(b.quantile(0.975))
    else:
        out["ci_lo"] = out["ci_hi"] = math.nan
    return out


# ----------------------------------------------------------------------------
# trainer wiring (one call each from PPOTrainer.__init__ and checkpoint_io)

CKPT_KEY = "kick_gate_factored"


def setup_trainer(trainer, raw_cfg: Optional[dict], inference_only: bool) -> None:
    """Sets trainer.kick_factored_mode ("off" / "shadow" / "on") and, unless
    off or inference-only, the gap head, its optimizer and the value-input
    capture hook. Off = nothing is built or hooked."""
    cfg = parse_config(raw_cfg)
    trainer.kick_factored_mode = "off" if inference_only else cfg["mode"]
    trainer.kick_gap_head = trainer.kick_gap_opt = trainer.kick_value_capture = None
    trainer.kick_gap_refit_epochs = int(cfg["refit_epochs"])
    trainer.kick_gap_refit_patience = int(cfg["refit_patience"])
    trainer.kick_gap_refit_minibatch = int(cfg["refit_minibatch"])
    if trainer.kick_factored_mode == "off":
        return
    if getattr(trainer, "separate_value_net", False):
        raise NotImplementedError("ppo.kick_gate_factored: separate_value_net is not supported")
    first = next(m for m in trainer.execution_net.value_head.modules() if isinstance(m, nn.Linear))
    trainer.kick_gap_head = KickGapHead(first.in_features, int(cfg["gap_hidden"])).to(trainer.device)
    trainer.kick_gap_opt = torch.optim.Adam(trainer.kick_gap_head.parameters(), lr=float(cfg["gap_lr"]), eps=1e-5)
    trainer.kick_value_capture = ValueInputCapture(trainer.execution_net.value_head)


def checkpoint_state(trainer) -> dict:
    """{CKPT_KEY: {...}} for a trainer checkpoint, {} when off."""
    head = getattr(trainer, "kick_gap_head", None)
    if head is None:
        return {}
    return {CKPT_KEY: {"head": head.state_dict(), "optimizer": trainer.kick_gap_opt.state_dict()}}


def load_checkpoint_state(trainer, ckpt: dict, reset_optimizer: bool) -> bool:
    """Restore the gap head (and optimizer unless reset_optimizer) when both
    the trainer and the checkpoint have it. Returns True if restored; a
    checkpoint without it leaves the fresh zero-init head (= today's baseline)."""
    head = getattr(trainer, "kick_gap_head", None)
    if head is None or CKPT_KEY not in ckpt:
        return False
    head.load_state_dict(ckpt[CKPT_KEY]["head"])
    if not reset_optimizer:
        trainer.kick_gap_opt.load_state_dict(ckpt[CKPT_KEY]["optimizer"])
    return True
