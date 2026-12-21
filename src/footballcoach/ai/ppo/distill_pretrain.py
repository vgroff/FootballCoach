"""Multi-teacher distillation pretraining: one student network mimicking a
frozen teacher per phase, with no PPO (``train.py --distill-pretrain-only``).

Why: PPO with BC and a phase mix pulled the shared network several ways at
once (phase-2 shooting leaked into phase 1; BC's kick gate raced its power).
This fits the student, supervised, to the teachers' action distributions on
the states the STUDENT visits (DAgger-style rollouts over the phase mix), and
fits the value head to Monte Carlo returns on the side so PPO can resume later
with a warm critic.

Each rollout row is used twice when ``counterfactual`` is on:

- the real copy: its own task id, target = its own phase's teacher, plus the
  value loss (the return is only valid for the task actually played);
- the counterfactual copy: the task id switched to the other phase, target =
  THAT phase's teacher on this copy, no value loss.

So on every state the task id alone decides which teacher's behaviour the
student produces. Each teacher always sees its own task id (the copy it is the
target of), which matters for a teacher trained with task ids (e.g. a mixed
run). Two phases only, for now (the swap needs a partner phase).

The KL is the PPG refit's analytic per-head KL (``_ppg_kl_penalty``), means
only (the student's global spreads kappa / log_std are detached, so two
teachers with different spreads do not fight over them), with the kick and
move sub-heads weighted by the TEACHER's kick / move probabilities, so power
and aim are matched where the teacher would kick, not only where the student
already does.

Config ``distill_pretrain`` (ai_config.json)::

    {"teachers": {"1": <checkpoint>, "2": <checkpoint>}, "counterfactual": true,
     "counterfactual_weight": 1.0, "kl_coef": 5.0, "value_coef": 1.0,
     "epochs": 6, "lr": 1e-4, "batch_size": 8000, "rollout_steps": 540000,
     "num_rollouts": 4}
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import torch

log = logging.getLogger("footballcoach.ai.ppo")

_SPREAD_KEYS = ("move_dir_log_kappa", "kick_dir_log_kappa", "kick_dir_z_log_std", "kick_power_log_std")


DEFAULTS = {"counterfactual": True, "counterfactual_weight": 1.0, "kl_coef": 5.0, "value_coef": 1.0,
            "label_smoothing": 0.0, "epochs": 6, "lr": 1e-4, "lr_warmup_steps": 0, "batch_size": 8000,
            "rollout_steps": 540000, "num_rollouts": 4, "aggregate_cycles": 1,
            "counterfactual_kick_only_phases": (), "holdout_episode_fraction": 0.0, "holdout_reference": None,
            "teacher_hide_attacking_keeper": False, "gate_target_bound_p": 0.0}


def kl_globals(trainer) -> dict:
    """The student's own (detached) spreads for the means-only KL. The kick
    spin head is in it only with ``trainer._distill_fit_kick_spin`` (config
    selector_teacher.fit_kick_spin) and a live spin head: before that, every
    refit left spin out of the KL (no kick_spin_log_std -> zero spin term)."""
    keys = _SPREAD_KEYS
    if getattr(trainer, "_distill_fit_kick_spin", False) and not getattr(trainer, "_kick_spin_frozen", True):
        keys = keys + ("kick_spin_log_std",)
    return {k: getattr(trainer.execution_net, k).detach() for k in keys}


def hide_attacking_keeper(obs: dict) -> dict:
    """``obs`` as if the attacking side's goalkeeper were not on the pitch: his
    other-player slot (a goalkeeper attacking +x -- Team.LEFT, the attacking
    side of the role trials: ``keeper_att``, ui/scenarios.build_1v2_scenario)
    is masked out and zeroed. Measured on phase2_run100 checkpoint45 (scratchpad
    maskeq.py): every head identical to removing him from the match before
    encoding. Rows without such a slot are unchanged.

    For a refit teacher that never saw an own keeper
    (``teacher_hide_attacking_keeper``, agent_plans/phase3_3v3_plan.md step 1):
    the student, seeing him, is taught to play exactly as before."""
    of = obs["other_feat"]
    hit = ((of[..., _player_field("exists")] > 0.5) & (of[..., _player_field("is_goalkeeper")] > 0.5)
           & (of[..., _player_field("attacking_direction")] > 0.0))
    if not bool(hit.any()):
        return obs
    out = dict(obs)
    out["other_feat"] = of.masked_fill(hit.unsqueeze(-1), 0.0)
    out["exists_mask"] = obs["exists_mask"].masked_fill(hit, 0)
    for k in ("other_physics_full",):
        if out.get(k) is not None and out[k].dim() >= 2:
            out[k] = out[k].masked_fill(hit.reshape(hit.shape + (1,) * (out[k].dim() - hit.dim())), 0.0)
    return out


def _teacher_obs(obs: dict, hide_keeper: bool) -> dict:
    """What a teacher network is shown: ``obs`` without the physics_full
    features, the attacking keeper hidden when ``hide_keeper``."""
    out = {k: v for k, v in obs.items() if not k.endswith("physics_full")}
    return hide_attacking_keeper(out) if hide_keeper else out


def holdout_episode_mask(track_ids, dones, fraction: float, generator: torch.Generator) -> torch.Tensor:
    """(N,) bool over the rollout's rows: ``fraction`` of its COMPLETE episodes
    (per track, trainer_common.complete_episode_rows -- the same segmentation
    as PPO's held-out validation episodes), every row of a chosen episode.
    Rows of no complete episode stay in the fit. 0 episodes held out when the
    fraction rounds to 0 or there are fewer than 2 complete episodes."""
    from footballcoach.ai.ppo.trainer_common import complete_episode_rows
    episodes = complete_episode_rows(track_ids, dones)
    mask = torch.zeros(len(dones), dtype=torch.bool)
    n_hold = round(fraction * len(episodes)) if len(episodes) >= 2 else 0
    if n_hold <= 0:
        return mask
    for k in torch.randperm(len(episodes), generator=generator)[:n_hold].tolist():
        mask[episodes[k]] = True
    return mask

# The anchor fields of the kick sub-heads (gate, power, direction, spin).
KICK_KEYS = ("kick_logit", "kick_power", "kick_direction", "kick_spin")


def kick_only_counterfactuals(trainer, data: dict, anchor: dict, teachers: dict, kick_only_phases, batch_size: int,
                              hide_keeper: bool = False) -> dict:
    """For counterfactual rows whose target phase is in ``kick_only_phases``:
    keep the target teacher's KICK heads (``KICK_KEYS``) but take every other
    head from the row's REAL phase's teacher. E.g. 1v1 states labelled task id
    2: shoot like the phase-2 teacher, move like the phase-1 one -- the task id
    then only has to switch the kicking, and both copies of a state agree on
    the movement (measured overnight: the phase-2 counterfactual's KL was
    mostly move direction, 0.98 of 1.33)."""
    phases = set(int(p) for p in kick_only_phases)
    if not phases:
        return anchor
    rows = data["is_cf"] & torch.isin(data["target_phase"], torch.tensor(sorted(phases)))
    idx = torch.nonzero(rows).squeeze(-1)
    if len(idx) == 0:
        return anchor
    pa, pb = sorted(teachers)
    real_phase = torch.where(data["target_phase"][idx] == pa, torch.full_like(idx, pb), torch.full_like(idx, pa))
    out = {k: v.clone() for k, v in anchor.items()}
    teacher_obs = _teacher_obs(data["obs"], hide_keeper)
    for pid in sorted(set(real_phase.tolist())):
        sub = idx[real_phase == pid]
        alt = trainer._ppg_snapshot_anchor({k: v[sub] for k, v in teacher_obs.items()}, batch_size, nets=teachers[pid])
        for k, v in alt.items():
            if k not in KICK_KEYS and k in out:
                out[k][sub] = v.cpu()
    return out


_DATA_TENSORS = ("returns", "target_phase", "value_w", "kl_w", "is_cf", "bc_w", "bc_labels", "bc_pass", "bc_run",
                 "bc_kick", "sel_choice")
_DATA_DICTS = ("obs", "anchor", "actions", "sel_kicks")     # sel_*: kick-modes selector rows only


def concat_data(parts: list) -> dict:
    """One fit dataset from several cycles' (build_copies + anchor + actions)
    dicts, row-wise."""
    if len(parts) == 1:
        return parts[0]
    out = {k: torch.cat([p[k] for p in parts]) for k in _DATA_TENSORS if k in parts[0]}   # a minibatch carries fewer
    for d in _DATA_DICTS:
        if d in parts[0]:
            out[d] = {k: torch.cat([p[d][k] for p in parts]) for k in parts[0][d]}
    return out


def as_history(data: dict) -> dict:
    """A cycle's data kept for later cycles (DAgger aggregation): its teacher
    targets stay valid (the teachers are frozen) but its Monte Carlo returns
    came from an earlier student, so it no longer trains the value head."""
    out = dict(data)
    out["value_w"] = torch.zeros_like(data["value_w"])
    return out


def warmup_lr(base_lr: float, step: int, warmup_steps: int) -> float:
    """Linear warmup from ~0 to ``base_lr`` over the first ``warmup_steps``
    optimiser steps of the whole run (once, not per cycle: Adam's state
    carries over between cycles, only its start is cold)."""
    if warmup_steps <= 0:
        return base_lr
    return base_lr * min(1.0, (step + 1) / warmup_steps)


def cycle_lr_factor(i: int, n: int, final_fraction: float) -> float:
    """Step ``i`` of a cycle's ``n``: linear from 1 down to ``final_fraction``
    (1 = constant). The sharp heads' KL bounces at a constant lr, so each
    cycle ends on small steps."""
    return 1.0 + (float(final_fraction) - 1.0) * (i / max(1, n - 1))


def load_config() -> dict:
    from footballcoach.ai.config import load_ai_config
    cfg = dict(load_ai_config().get("distill_pretrain") or {})
    teachers = {int(k): v for k, v in (cfg.get("teachers") or {}).items() if not str(k).startswith("_")}
    if len(teachers) != 2:
        raise ValueError(f"distill_pretrain.teachers needs exactly two phases (got {sorted(teachers)})")
    cfg["teachers"] = teachers
    return {**DEFAULTS, **{k: v for k, v in cfg.items() if not k.startswith("_")}}


def swap_task_ids(global_feat: torch.Tensor, phase_a: int, phase_b: int) -> torch.Tensor:
    """A copy of ``global_feat`` with the two phases' task-id columns exchanged."""
    from footballcoach.ai.ppo.distill import task_id_column
    ca, cb = task_id_column(phase_a), task_id_column(phase_b)
    out = global_feat.clone()
    out[:, ca], out[:, cb] = global_feat[:, cb], global_feat[:, ca]
    return out


def _bc_label_dim() -> int:
    from footballcoach.ai.ppo.bc import BC_LABEL_DIM
    return BC_LABEL_DIM


def goalkeeper_rows(obs: dict) -> torch.Tensor:
    """(N,) bool: rows whose OWN player is a goalkeeper (PlayerFeatures.is_goalkeeper)."""
    import dataclasses
    from footballcoach.ai.obs.schema import PlayerFeatures
    col = [f.name for f in dataclasses.fields(PlayerFeatures)].index("is_goalkeeper")
    return obs["self_feat"][:, col] > 0.5


def build_copies(obs: dict, returns: torch.Tensor, phases: tuple[int, int], counterfactual: bool,
                 counterfactual_weight: float, counterfactual_rows: Optional[torch.Tensor] = None) -> dict:
    """The rows to fit: the real copy (own phase, value target) and, if on,
    the task-id-swapped copy. Returns {"obs", "returns", "target_phase",
    "value_w", "kl_w", "is_cf"}; every row must carry one of ``phases``' task ids.

    ``counterfactual_rows``: optional (N,) bool, which rows get a counterfactual
    copy (None = all). Real copies come first, then the counterfactual ones,
    so the first ``(~is_cf).sum()`` rows are always the real rollout rows in
    order. Counterfactual copies never carry a value target (value_w = 0)."""
    from footballcoach.ai.ppo.distill import phase_row_mask
    pa, pb = phases
    in_a, in_b = phase_row_mask(obs["global_feat"], pa), phase_row_mask(obs["global_feat"], pb)
    if not bool((in_a ^ in_b).all()):
        raise ValueError("distill_pretrain: every row must carry exactly one of the two teachers' task ids")
    real_phase = torch.where(in_a, torch.full_like(in_a, pa, dtype=torch.long), torch.full_like(in_a, pb, dtype=torch.long))
    n = len(returns)
    parts = [(obs, real_phase, torch.ones(n), torch.ones(n), torch.zeros(n, dtype=torch.bool))]
    cf_idx = None
    if counterfactual:
        cf_idx = (torch.arange(n) if counterfactual_rows is None
                  else torch.nonzero(counterfactual_rows.bool()).squeeze(-1))
        m = len(cf_idx)
        cf_obs = {k: v[cf_idx] for k, v in obs.items()}
        cf_obs["global_feat"] = swap_task_ids(cf_obs["global_feat"], pa, pb)
        own = real_phase[cf_idx]
        other = torch.where(own == pa, torch.full_like(own, pb), torch.full_like(own, pa))
        parts.append((cf_obs, other, torch.zeros(m), torch.full((m,), float(counterfactual_weight)),
                      torch.ones(m, dtype=torch.bool)))
    total = sum(len(p[1]) for p in parts)
    return {
        "obs": {k: torch.cat([p[0][k] for p in parts]) for k in obs},
        "returns": torch.cat([returns] + ([returns[cf_idx]] if cf_idx is not None else [])),
        "target_phase": torch.cat([p[1] for p in parts]),
        "value_w": torch.cat([p[2] for p in parts]),
        "kl_w": torch.cat([p[3] for p in parts]),
        "is_cf": torch.cat([p[4] for p in parts]),
        # Role BC (attach_role_bc): none by default.
        "bc_w": torch.zeros(total),
        "bc_labels": torch.zeros(total, _bc_label_dim()),
        # 1 = a pass-teacher row (attach_pass_targets).
        "bc_pass": torch.zeros(total),
        # 1 = an off-ball run taught through the KL (attach_run_targets).
        "bc_run": torch.zeros(total),
        # 1 = a selector-teacher kick row (specialists/refit.attach_selector_targets).
        "bc_kick": torch.zeros(total),
    }


def teacher_anchor(trainer, obs: dict, target_phase: torch.Tensor, teachers: dict, batch_size: int,
                   hide_keeper: bool = False) -> dict:
    """Per-row anchor (the ``_ppg_snapshot_anchor`` layout) from each row's
    target teacher (shown ``_teacher_obs``)."""
    anchor: dict[str, torch.Tensor] = {}
    teacher_obs = _teacher_obs(obs, hide_keeper)
    for pid, nets in teachers.items():
        idx = torch.nonzero(target_phase == pid).squeeze(-1)
        if len(idx) == 0:
            continue
        sub = trainer._ppg_snapshot_anchor({k: v[idx] for k, v in teacher_obs.items()}, batch_size, nets=nets)
        for k, v in sub.items():
            if k not in anchor:
                anchor[k] = torch.zeros((len(target_phase),) + tuple(v.shape[1:]), dtype=v.dtype)
            anchor[k][idx] = v.cpu()
    return anchor


# The anchor's Bernoulli logits (decision + execution binary heads).
BERNOULLI_KEYS = ("shoot_logit", "pass_logit", "move_logit", "tackle_logit", "get_possession_raw", "mark_logit",
                  "hold_position_logit", "exec_move_logit", "sprint_logit", "kick_logit", "tackle_attempt_logit")


def smooth_bernoulli_targets(anchor: dict, eps: float) -> dict:
    """The teachers' Bernoulli targets mixed with a fair coin,
    p' = (1 - eps) p + eps / 2, back as logits: a cap of
    |logit| <= log((1 - eps/2) / (eps/2)) (~11.5 at eps = 1e-5) on what the
    student is pulled towards, so saturated teacher heads (logits of -20) do
    not drive the student's logits to where the sigmoid is flat and PPO can
    no longer move them. Continuous heads (means only) and the frozen target
    categoricals are left as they are."""
    if eps <= 0.0:
        return anchor
    out = dict(anchor)
    for k in BERNOULLI_KEYS:
        if k in out:
            p = torch.sigmoid(out[k].double())
            p = (1.0 - eps) * p + eps / 2.0
            out[k] = torch.log(p / (1.0 - p)).to(anchor[k].dtype)
    return out


def gate_target_bound(trainer, setting) -> float:
    """distill_pretrain.gate_target_bound_p as a number: "edge_p" = PPO's own
    gate edge band (ppo.gate_logit_edge_p, the same band the refit's and PPO's
    edge penalty use), so the refit's gate targets and the penalty can never
    disagree (a tighter target band than the penalty's had the refit pulling the
    gates out while its own penalty pulled them back, and PPO started inside its
    penalty zone). null / 0 = off."""
    if isinstance(setting, str):
        if setting != "edge_p":
            raise ValueError(f"distill_pretrain.gate_target_bound_p: a number, null or \"edge_p\" (got {setting!r})")
        return float(trainer.gate_logit_edge_p)
    return float(setting or 0.0)


def cap_gate_targets(anchor: dict, p_min: float) -> dict:
    """The teachers' four execution-GATE targets (exec_move, sprint, kick,
    tackle_attempt) clamped to |logit| <= logit(1 - p_min), i.e. P in
    [p_min, 1 - p_min] (distill_pretrain.gate_target_bound_p; the refit that
    pulls saturated gates into the band before PPO's gate edge penalty, see
    bc.gate_logit_edge_penalty). Only the gates: the decision heads (the pass
    head among them) keep their targets. ``p_min <= 0`` = unchanged."""
    if p_min <= 0.0:
        return anchor
    from footballcoach.ai.ppo.bc import GATE_LOGIT_KEYS, gate_logit_bound
    b = gate_logit_bound(p_min)
    out = dict(anchor)
    for k in GATE_LOGIT_KEYS:
        if k in out:
            out[k] = out[k].clamp(-b, b)
    return out


def soft_actions(anchor: dict, n: int) -> dict:
    """The teacher's move / kick probabilities as the KL's sub-head weights."""
    z = torch.zeros(n, 1)
    return {"exec_move": torch.sigmoid(anchor["exec_move_logit"]).reshape(n, 1),
            "kick": torch.sigmoid(anchor["kick_logit"]).reshape(n, 1),
            "pass_": z, "tackle": z, "mark": z}


def _student_forward(trainer, mb_obs: dict, nets: Optional[tuple] = None):
    """The student's heads on ``mb_obs``; ``nets`` = (decision_net, execution_net)
    to run instead (e.g. a frozen reference copy, see holdout_reference)."""
    from footballcoach.ai.ppo.trainer_common import _ai_types
    d_net, e_net = nets if nets is not None else (trainer.decision_net, trainer.execution_net)
    sat, oat = _ai_types(mb_obs)
    d = d_net(
        mb_obs["self_feat"], mb_obs["other_feat"], mb_obs["exists_mask"], mb_obs["ball_feat"], mb_obs["global_feat"],
        sat, oat, ball_physics_full=mb_obs.get("ball_physics_full"),
        self_physics_full=mb_obs.get("self_physics_full"), other_physics_full=mb_obs.get("other_physics_full"),
    )
    e = e_net(
        mb_obs["self_feat"], mb_obs["other_feat"], mb_obs["exists_mask"], mb_obs["ball_feat"], mb_obs["global_feat"],
        d, sat, oat,
    )
    return d, e


def role_bc_loss(trainer, d, e, mb: dict, label_smoothing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """BC to the role's rules AI (role_bc) on the rows with bc_w > 0: the
    per-row loss (sum over bc.GROUP_ROW_COLUMNS) weighted by bc_w, averaged
    over those rows; Bernoulli targets smoothed y -> y (1 - s) + s / 2.

    Returns (loss to train on, value to LOG). The logged value leaves out the
    decision heads frozen in this phase (trainer._ppo_lp_masked_heads): with
    bc.bc_trains_frozen_heads their terms still train the shared trunk (kept,
    so they train normally once unfrozen), but they cannot act, so they are
    not part of how well the role is matched."""
    from footballcoach.ai.ppo.bc import bc_loss_from_tensor
    w = mb["bc_w"]
    if not bool((w > 0).any()):
        z = torch.zeros((), device=w.device)
        return z, z
    kw = {**trainer._bc_loss_kwargs(), "dec_label_smoothing": label_smoothing, "exec_label_smoothing": label_smoothing,
          **(getattr(trainer, "_role_bc_loss_overrides", None) or {})}
    frozen = tuple(getattr(trainer, "_ppo_lp_masked_heads", ()) or ())
    _, _, split = bc_loss_from_tensor(mb["bc_labels"], trainer._bc_heads_for_loss(d), e, **kw,
                                      return_breakdown=True, split_kick=True, split_tackle=True, return_group_rows=True,
                                      log_exclude_decision_heads=frozen)
    m = (w > 0) & split["valid"].bool()
    denom = m.sum().clamp(min=1)
    # role_bc_train_frozen_heads false: the frozen decision heads' terms are
    # left out of the TRAINED loss too (they cannot act; training them only
    # drags the shared trunk). Default True = as before.
    rows = split["rows"] if getattr(trainer, "_role_bc_train_frozen_heads", True) else split["rows_without_excluded"]
    # role_bc_groups (e.g. ["other"]): train only these GROUP_ROW_COLUMNS --
    # an off-ball supporting player has no kick / tackle opportunity, so those
    # heads cannot act on his rows (PPO never trains them there) and their
    # "don't kick / don't tackle" labels would only drag the trunk.
    groups = getattr(trainer, "_role_bc_groups", None)
    logged_rows = split["rows_logged"]
    if groups:
        from footballcoach.ai.ppo.bc import GROUP_ROW_COLUMNS
        cols = [i for i, g in enumerate(GROUP_ROW_COLUMNS) if g in groups]
        rows, logged_rows = rows[:, cols], logged_rows[:, cols]  # the log reports what is trained
    train = (rows.sum(dim=1) * w * m).sum() / denom
    logged = (logged_rows.sum(dim=1) * w * m).sum() / denom
    return train, logged


def taught_rows(mb: dict) -> torch.Tensor:
    """(N,) bool: rows whose anchor carries a taught label (run, pass or
    selector kick) rather than only the network teacher. ``bc_kick`` may be
    absent (data built before the selector teacher)."""
    t = (mb["bc_run"] > 0) | (mb["bc_pass"] > 0)
    return t | (mb["bc_kick"] > 0) if "bc_kick" in mb else t


_KICK_MODE_KL_HEADS = ("kick_dir", "kick_power", "kick_spin")


def kick_mode_terms(trainer, d, e, mb: dict, kl_fn) -> tuple:
    """Kick modes on the selector's rows (specialists/refit.py "Kick modes";
    a student built with ppo.kick_modes, data with ``sel_choice``). Returns
    (heads, extra loss, stats): the heads routed by the selector's choice on
    its rows (the main KL then trains the chosen mode on its own label),
    plus mode_ce_weight x CE(mode head, choice) (weighted like a KL head) and other_modes_weight x the
    kick-only KL of every NOT-chosen mode to its own specialist's kick,
    normalised like the main KL (the same kl_w row weights). ``kl_fn(e, anchor,
    w, head_row_weights)`` -> the KL. Off (heads unchanged, loss 0) without modes or rows."""
    import torch.nn.functional as F
    from footballcoach.ai.models.execution_network import route_kick_modes
    zero = torch.zeros((), device=mb["kl_w"].device)
    if getattr(e, "kick_mode_logit", None) is None or "sel_choice" not in mb:
        return e, zero, {}
    c = mb["sel_choice"]
    rows = c >= 0
    if not bool(rows.any()):
        return e, zero, {}
    from footballcoach.ai.ppo.rollout_buffer import HEAD_LP_KEYS
    routed = route_kick_modes(e, torch.where(rows, c, e.kick_mode_logit.argmax(dim=-1)))
    # CE weighted like a KL head (kl_w per row, over the minibatch's kl_w sum), so
    # mode_ce_weight 1 = one more head of the KL, not a separate loss on a few rows.
    w = mb["kl_w"].float()
    ce_rows = F.cross_entropy(e.kick_mode_logit[rows].float(), c[rows], reduction="none")
    ce = (ce_rows * w[rows]).sum() / w.sum().clamp(min=1e-12)
    sel = getattr(trainer, "_selector_mode_weights", None) or {}
    loss = float(sel.get("mode_ce_weight", 1.0)) * ce
    other_w = float(sel.get("other_modes_weight", 1.0))
    if other_w > 0.0:
        keys = ("kick_direction", "kick_power", "kick_spin")
        for m in range(e.kick_mode_logit.shape[-1]):
            other = (rows & (c != m)).float()
            if not bool(other.any()):
                continue
            em = route_kick_modes(e, torch.full_like(c, m))
            anchor = dict(mb["anchor"])
            for k in keys:
                if k in anchor and k in mb["sel_kicks"]:
                    anchor[k] = torch.where(other.bool().reshape((-1,) + (1,) * (anchor[k].dim() - 1)),
                                            mb["sel_kicks"][k][:, m], anchor[k])
            hw = {h: (other if h in _KICK_MODE_KL_HEADS else torch.zeros_like(other))
                  for h in HEAD_LP_KEYS}
            loss = loss + other_w * kl_fn(em, anchor, mb["kl_w"], hw)
    acc = float((e.kick_mode_logit[rows].argmax(dim=-1) == c[rows]).float().mean())
    return routed, loss, {"mode_ce": float(ce_rows.detach().mean()), "mode_acc": acc}


def minibatch_loss(trainer, mb: dict, ret_std: float, kl_coef: float, value_coef: float,
                   bc_label_smoothing: float = 0.0, taught_row_kl_cap: Optional[float] = None,
                   taught_kl_cap_per_head: bool = False) -> tuple:
    """(loss, value_mse_norm, kl, bc) on one minibatch dict of device tensors.
    ``kl`` covers the rows with kl_w > 0 (the frozen teachers), ``bc`` the rows
    with bc_w > 0 (a role taught by its rules AI, see role_bc).

    ``taught_row_kl_cap`` (None = off): the taught rows' KL (runs and passes,
    bc_run / bc_pass) is pulled through a log, cap * log(1 + kl / cap): at the
    student's narrow spreads a label he cannot predict (a run turned by 90 deg)
    costs kappa = ~136 nats, and a minority of such rows drowned all others,
    the plain teacher rows included. Done as a per-row weight 1 / (1 + kl / cap),
    which has the same gradient; the returned ``kl`` stays the plain one.
    ``taught_kl_cap_per_head``: the cap is applied to each head's KL on its own
    (weight 1 / (1 + kl_head / cap)) instead of to the row's sum: a pass row's
    ~100-nat aim miss no longer shrinks its kick gate's ~3-nat lesson with it
    (agent_plans/passing_2v2.md part 9)."""
    d, e = _student_forward(trainer, mb["obs"])
    globals_ = kl_globals(trainer)
    # Kick modes: route the selector's rows by its choice; mode CE + other modes' KL (0 when off).
    e, mode_loss, _ = kick_mode_terms(
        trainer, d, e, mb,
        lambda em, anchor, w, hw: trainer._ppg_kl_penalty(
            d, em, anchor, globals_, mb["actions"], mb["obs"]["exists_mask"], row_weights=w,
            detach_spread=True, soft_action_weights=True, forward_kl=True, head_row_weights=hw)[0])
    def _kl(w, **kw):
        return trainer._ppg_kl_penalty(
            d, e, mb["anchor"], globals_, mb["actions"], mb["obs"]["exists_mask"],
            row_weights=w, detach_spread=True, soft_action_weights=True, forward_kl=True, **kw)
    if taught_row_kl_cap and taught_kl_cap_per_head:
        kl, _, _, per_head = _kl(mb["kl_w"], return_per_row=True)
        taught = taught_rows(mb)
        hw = {k: torch.where(taught, 1.0 / (1.0 + v / float(taught_row_kl_cap)), torch.ones_like(v))
              for k, v in per_head.items()}
        kl_train = _kl(mb["kl_w"], head_row_weights=hw)[0]
    elif taught_row_kl_cap:
        kl, _, per_row, _ = _kl(mb["kl_w"], return_per_row=True)
        taught = taught_rows(mb)
        w = torch.where(taught, mb["kl_w"] / (1.0 + per_row / float(taught_row_kl_cap)), mb["kl_w"])
        # Normalised by the ORIGINAL weights: a down-weighted row frees nothing for the others.
        kl_train = _kl(w)[0] * w.sum() / mb["kl_w"].sum().clamp(min=1e-12)
    else:
        kl, _ = _kl(mb["kl_w"])
        kl_train = kl
    vw = mb["value_w"]
    sq = (e.value.squeeze(-1) - mb["returns"]) ** 2
    vloss = (sq * vw).sum() / vw.sum().clamp(min=1.0) / (ret_std ** 2)
    bc, bc_logged = role_bc_loss(trainer, d, e, mb, bc_label_smoothing)
    # The (||raw|| - 1)^2 direction-magnitude regularizer every other training
    # path applies (bc.direction_magnitude_reg, bc.direction_mag_reg_coef; 0 =
    # off): without it the raw move/kick direction drifts long (median ~28
    # measured 2026-11-20) and every angle loss's gradient shrinks ~1/||raw||.
    from footballcoach.ai.ppo.bc import bounded_head_edge_penalty, direction_magnitude_reg
    mag = direction_magnitude_reg(e, float(getattr(trainer, "_bc_dir_mag_reg_coef", 0.0)))
    # Bounded-head edge penalty (ppo.bounded_head_edge_penalty_*; 0 = off): the
    # kick heads' raw means outside the band, weighted by the teacher's kick
    # probability on the rows this minibatch trains (KL or role-BC rows).
    trained = ((mb["kl_w"] > 0) | (mb["bc_w"] > 0)).float()
    edge = bounded_head_edge_penalty(
        e, float(getattr(trainer, "bounded_head_edge_penalty_coef", 0.0)),
        float(getattr(trainer, "bounded_head_edge_low", 0.01)), float(getattr(trainer, "bounded_head_edge_high", 0.99)),
        row_weights=mb["actions"]["kick"].reshape(-1).float() * trained,
    )
    # Gate edge penalty (ppo.gate_logit_edge_penalty_*; 0 = off), every row.
    from footballcoach.ai.ppo.bc import gate_logit_edge_penalty
    gate = gate_logit_edge_penalty(e, float(getattr(trainer, "gate_logit_edge_penalty_coef", 0.0)),
                                   float(getattr(trainer, "gate_logit_edge_p", 1e-4)))
    spin = pass_spin_loss(trainer, e, mb) if "bc_pass" in mb else 0.0
    return (kl_coef * (kl_train + spin + mode_loss) + value_coef * vloss + bc + mag + edge + gate,
            vloss, kl, bc_logged)


def _slice(data: dict, idx: torch.Tensor, device) -> dict:
    return {
        "obs": {k: v[idx].to(device) for k, v in data["obs"].items()},
        "anchor": {k: v[idx].to(device) for k, v in data["anchor"].items()},
        "actions": {k: v[idx].to(device) for k, v in data["actions"].items()},
        "returns": data["returns"][idx].to(device),
        "value_w": data["value_w"][idx].to(device),
        "kl_w": data["kl_w"][idx].to(device),
        "bc_w": data["bc_w"][idx].to(device),
        "bc_labels": data["bc_labels"][idx].to(device),
        "bc_pass": data["bc_pass"][idx].to(device),
        "bc_run": data["bc_run"][idx].to(device),
        # Absent in data built before the selector teacher (older dumps): no kick rows.
        "bc_kick": (data["bc_kick"][idx] if "bc_kick" in data else torch.zeros(len(idx))).to(device),
        **({"sel_choice": data["sel_choice"][idx].to(device),
            "sel_kicks": {k: v[idx].to(device) for k, v in data["sel_kicks"].items()}}
           if "sel_choice" in data else {}),
    }


def slice_parts(parts: list, idx: torch.Tensor, device) -> dict:
    """One minibatch from several cycles' datasets, ``idx`` counting through
    them in order: the rows of ``_slice(concat_data(parts), idx)``, grouped by
    part. No concatenated copy of the history (4 cycles of 830k rows took the
    refit to 63 GB and the machine out of memory, run90)."""
    out, start = [], 0
    for p in parts:
        n = len(p["returns"])
        local = idx[(idx >= start) & (idx < start + n)] - start
        if len(local):
            out.append(_slice(p, local, device))
        start += n
    return concat_data(out)


def report_rows(rows: torch.Tensor, max_rows: int, seed: int = 0) -> torch.Tensor:
    """At most ``max_rows`` of ``rows`` for a report: all of them when they
    fit, else a seeded random sample (kept in rollout order). Replaces taking
    the FIRST max_rows in rollout order (2026-12-08), which scored a biased
    subset (early episodes / the first workers' tracks: fit rows read 0.98 vs
    held-out 1.14 on the same network). The fixed seed picks the same rows
    for the same data, so before / after / reference reports stay paired."""
    if len(rows) <= max_rows:
        return rows
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(rows), generator=g)[:max_rows]
    return rows[pick.sort().values]


def group_report(trainer, data: dict, batch_size: int, max_rows: int = 40000, nets: Optional[tuple] = None) -> dict:
    """{(phase of the row, "real"/"cf"): {"kl", "agree": {...}}} on up to
    ``max_rows`` rows per group (a seeded random sample, see report_rows), no grad. ``nets``: score that (decision,
    execution) pair instead of the live student, at the live student's spreads."""
    from footballcoach.ai.ppo.distill import phase_row_mask
    from footballcoach.ai.ppo.ppo_update import _DISTILL_AGREE_KEYS, _distill_agreement
    out = {}
    gf = data["obs"]["global_feat"]
    for pid in sorted(set(data["target_phase"].tolist())):
        for cf in (False, True):
            rows = torch.nonzero((data["target_phase"] == pid) & (data["is_cf"] == cf) & (data["kl_w"] > 0)
                                 & (data["bc_pass"] == 0) & (data["bc_run"] == 0)
                                 & (data.get("bc_kick", torch.zeros_like(data["bc_run"])) == 0)).squeeze(-1)
            if len(rows) == 0:
                continue
            rows = report_rows(rows, max_rows)
            kls, agrees, n = [], [], 0
            heads: dict[str, float] = {}
            with torch.no_grad():
                for s in range(0, len(rows), batch_size):
                    idx = rows[s:s + batch_size]
                    mb = _slice(data, idx, trainer.device)
                    d, e = _student_forward(trainer, mb["obs"], nets)
                    globals_ = kl_globals(trainer)
                    kl, per_head = trainer._ppg_kl_penalty(d, e, mb["anchor"], globals_, mb["actions"], mb["obs"]["exists_mask"],
                                                           detach_spread=True, soft_action_weights=True, forward_kl=True)
                    kls.append(float(kl) * len(idx))
                    for h, v in per_head.items():
                        heads[h] = heads.get(h, 0.0) + float(v) * len(idx)
                    agrees.append(_distill_agreement(e, mb["anchor"], torch.ones(len(idx), dtype=torch.bool,
                                                                                device=trainer.device), mb["actions"]))
                    n += len(idx)
            # The task-id phase of these rows (what the student should behave as).
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # e.g. no teacher-kick rows -> NaN power diff
                agree = dict(zip(_DISTILL_AGREE_KEYS, np.nanmean(np.asarray(agrees), axis=0).tolist()))
            out[(pid, "cf" if cf else "real")] = {"kl": sum(kls) / max(n, 1), "agree": agree, "n": n,
                                                  "by_head": {h: v / max(n, 1) for h, v in heads.items()}}
    return out


def _player_field(name: str) -> int:
    import dataclasses
    from footballcoach.ai.obs.schema import PlayerFeatures
    return [f.name for f in dataclasses.fields(PlayerFeatures)].index(name)


def _ball_field(name: str) -> int:
    import dataclasses
    from footballcoach.ai.obs.schema import BallFeatures
    return [f.name for f in dataclasses.fields(BallFeatures)].index(name)


def role_bc_rows(obs: dict, batch: dict, role_bc: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(mask, coeff) over the REAL rollout rows: which rows the role's rules AI
    teaches (bc_w = coeff, no teacher KL). ``role_bc`` = {role: (coeff,
    off_ball_with_teammate_only)}: the latter restricts the role to rows
    where the player does not have the ball and has an outfield teammate --
    a supporting attacker in a 2v2 trial (agent_plans/phase2_2v2_plan.md:
    the network teaches the ball carrier, the rules AI the off-ball runs)."""
    from footballcoach.ai.curriculum.phases import ALL_PHASES
    from footballcoach.ai.ppo.bc_sources import source_id
    n = len(obs["self_feat"])
    mask = torch.zeros(n, dtype=torch.bool)
    coeff = torch.zeros(n)
    if not role_bc:
        return mask, coeff
    role_bc = {r: (v if isinstance(v, tuple) else (float(v), False)) for r, v in role_bc.items()}
    src = batch.get("bc_sources")
    if src is None or len(src) != n:
        raise ValueError("distill_pretrain role_bc: the rollout carries no per-row BC sources")
    off_ball = None
    for role, (c, off_only) in role_bc.items():
        sids = [source_id(ph.phase_id, role) for ph in ALL_PHASES if ph.is_role_based and role in ph.roles.values()]
        sids = [x for x in sids if x]
        if not sids:
            raise ValueError(f"distill_pretrain role_bc: role {role!r} has no BC configured in any phase "
                             "(curriculum.<phase>.bc must list it so its rules AI labels its rows)")
        m = torch.isin(src, torch.tensor(sids))
        if off_only:
            if off_ball is None:
                sf, of = obs["self_feat"], obs["other_feat"]
                no_ball = sf[:, _player_field("has_possession")] < 0.5
                mate_slot = ((of[:, :, _player_field("exists")] > 0.5) & (of[:, :, _player_field("is_own_team")] > 0.5)
                             & (of[:, :, _player_field("is_goalkeeper")] < 0.5))
                mate = mate_slot.any(dim=1)
                # Supporting play only: a teammate has the ball, or it is loose
                # after an own-team touch (a pass on its way) -- not pressing
                # when the opponents have it.
                mate_has_ball = (mate_slot & (of[:, :, _player_field("has_possession")] > 0.5)).any(dim=1)
                bf = obs.get("ball_feat")
                own_loose = torch.zeros_like(no_ball)
                if bf is not None:
                    loose = bf[:, _ball_field("is_loose")] > 0.5
                    own_last = (bf[:, _ball_field("last_touch_team_direction")]
                                * sf[:, _player_field("attacking_direction")]) > 0.0
                    own_loose = loose & own_last
                off_ball = no_ball & mate & (mate_has_ball | own_loose)
            m = m & off_ball
        mask |= m
        coeff[m] = float(c)
    return mask, coeff


def attach_role_bc(data: dict, batch: dict, role_bc: dict) -> None:
    """In place: give ``data`` (build_copies' rows: the real ones first, then
    any counterfactual copies) the rollout's BC labels and per-row BC weights.
    A real row selected by role_bc_rows is taught by its role's rules AI
    (ai/bc/role_experts.RulesExpert) instead of a teacher network: bc_w =
    coeff, kl_w = 0. Counterfactual copies are never BC-taught (the caller
    leaves the BC rows out of them: such a copy would have no teacher).

    The labels are recorded in the world frame (ai/ppo/bc.py); the student's
    heads come out in the canonical frame (observer attacks +x), so they are
    canonicalized here (obs/canonical.canonicalize_bc_labels) -- without it a
    right-team player's (the keeper's) direction / region / kick targets have
    their x mirrored."""
    from footballcoach.ai.obs.canonical import canonicalize_bc_labels, x_sign_of
    from footballcoach.ai.ppo.bc import BC_LABEL_DIM
    total = len(data["returns"])
    is_cf = data.get("is_cf")
    n = total if is_cf is None else int((~is_cf).sum())     # the real rows come first (build_copies)
    labels = batch.get("bc_labels")
    data["bc_labels"] = torch.zeros(total, BC_LABEL_DIM)
    if labels is not None and len(labels) == n:
        data["bc_labels"][:n] = canonicalize_bc_labels(labels.float(), x_sign_of(data["obs"]["self_feat"][:n]))
    data["bc_w"] = torch.zeros(total)
    if not role_bc:
        return
    mask, coeff = role_bc_rows({k: v[:n] for k, v in data["obs"].items()}, batch, role_bc)
    data["bc_w"][:n] = torch.where(mask, coeff, torch.zeros(n))
    data["kl_w"][:n][mask] = 0.0


def pass_teacher_rows(obs: dict, batch: dict) -> torch.Tensor:
    """(N,) bool over the REAL rollout rows: the ball carrier's decisions where
    the pass teacher (role_experts.PassModelExpert) wants a pass."""
    from footballcoach.ai.ppo.bc import _I_PASS, _I_VALID
    labels = batch.get("bc_labels")
    if labels is None or len(labels) != len(obs["self_feat"]):
        raise ValueError("distill_pretrain pass_teacher_weight: the rollout carries no per-row BC labels")
    return ((labels[:, _I_VALID] > 0.5) & (labels[:, _I_PASS] > 0.5)
            & (obs["self_feat"][:, _player_field("has_possession")] > 0.5))


PASS_KICK_PROB = 0.98     # the kick gate's target on a pass-teacher row


def attach_pass_targets(trainer, data: dict, batch: dict, coeff: float, on_ball_weight: float = 1.0) -> None:
    """In place, after attach_role_bc AND the teacher anchor: on the pass
    teacher's rows the anchor's KICK heads (gate, direction, power) become its
    kick, every other head keeps the network teacher, and the rows count
    ``coeff`` times in the KL (``kl_w``). The KL at the student's own (narrow)
    kick spread is what makes aim precise: a 14 deg miss costs ~20 nats at
    kappa ~700, against ~0.1 in the cosine BC loss that run88 used (it learned
    "kick roughly towards the mate, everywhere", agent_plans/passing_2v2.md).

    ``on_ball_weight``: KL weight of the ball carrier's OTHER real rows in
    trials with a teammate, i.e. when NOT to pass.
    ``coeff`` 0: the pass rows are left out of the fit (kl_w 0), the other
    on-ball rows still get ``on_ball_weight`` (B taught to receive, A kept at
    his teacher: agent_plans/passing_2v2.md part 9).
    Soft labels (pass_teacher.soft_temperature): see below; bc_pass = SOFT_PASS_ROW
    marks those rows (agent_plans/passing_2v2.md part 11)."""
    n = int((~data["is_cf"]).sum())
    obs = {k: v[:n] for k, v in data["obs"].items()}
    mask = pass_teacher_rows(obs, batch)
    if on_ball_weight != 1.0:
        of = obs["other_feat"]
        mate = ((of[:, :, _player_field("exists")] > 0.5) & (of[:, :, _player_field("is_own_team")] > 0.5)
                & (of[:, :, _player_field("is_goalkeeper")] < 0.5)).any(dim=1)
        own = mate & (obs["self_feat"][:, _player_field("has_possession")] > 0.5) & ~mask
        data["kl_w"][:n][own] *= float(on_ball_weight)
    if coeff <= 0.0:
        data["kl_w"][:n][mask] = 0.0
        return
    idx = torch.nonzero(mask).squeeze(-1)
    data["bc_pass"][idx] = 1.0
    data["bc_w"][idx] = 0.0
    data["kl_w"][idx] = float(coeff)
    _set_pass_kick(trainer, data, idx)
    # Soft labels (pass_teacher.soft_temperature): the carrier's onside rows below the
    # margin carry the best kick with pass_ = its soft probability (< 0.5). Where that
    # beats the network teacher's own kick chance (its shots stay its own), the gate
    # target becomes it and the kick heads the pass; the row keeps its on-ball weight.
    from footballcoach.ai.ppo.bc import _I_PASS, _I_VALID
    labels = batch["bc_labels"]
    p = labels[:, _I_PASS]
    soft = ((labels[:, _I_VALID] > 0.5) & (p > 0.0) & ~mask
            & (obs["self_feat"][:, _player_field("has_possession")] > 0.5))
    if bool(soft.any()):
        teacher_p = torch.sigmoid(data["anchor"]["kick_logit"][:n].reshape(-1).float())
        sidx = torch.nonzero(soft & (p > teacher_p)).squeeze(-1)
        data["bc_pass"][sidx] = SOFT_PASS_ROW
        data["bc_w"][sidx] = 0.0
        _set_pass_kick(trainer, data, sidx)


SOFT_PASS_ROW = 0.5       # bc_pass marker of a soft-label row (taught, but not a pass row in reports)


def _set_pass_kick(trainer, data: dict, idx: torch.Tensor) -> None:
    """The anchor's kick heads on rows ``idx`` become the label's kick; the gate
    target is the label's pass_ (1 for a hard label), at most PASS_KICK_PROB."""
    from footballcoach.ai.ppo.bc import _I_KICK_DIR_X, _I_KICK_DIR_Y, _I_KICK_DIR_Z, _I_KICK_POWER, _I_PASS
    if len(idx) == 0:
        return
    lab = data["bc_labels"][idx]                      # canonical frame (attach_role_bc)
    anchor = data["anchor"]
    # KickDirectionHead's own parameters: azimuth from (x, y), elevation z = tan(pitch).
    xy = lab[:, [_I_KICK_DIR_X, _I_KICK_DIR_Y]]
    hor = xy.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    anchor["kick_direction"][idx] = torch.cat([xy / hor, lab[:, [_I_KICK_DIR_Z]] / hor], dim=-1).to(anchor["kick_direction"].dtype)
    floor = float(trainer.kick_power_floor)
    frac = ((lab[:, _I_KICK_POWER] - floor) / (1.0 - floor)).clamp(0.01, 0.99)
    anchor["kick_power"][idx] = torch.logit(frac).reshape(-1, 1).to(anchor["kick_power"].dtype)
    gate = lab[:, _I_PASS].float().clamp(0.01, PASS_KICK_PROB)
    anchor["kick_logit"][idx] = torch.logit(gate).reshape(-1, 1).to(anchor["kick_logit"].dtype)


RUN_TARGET_PROB = 0.98    # the move / sprint gates' target on an off-ball run row


def attach_run_targets(data: dict, weight: float, pass_flight_weight: Optional[float] = None) -> None:
    """In place, after attach_role_bc and the teacher anchor: teach the role-BC
    rows (the rules attacker's off-ball run) through the KL instead of the
    cosine BC loss, as attach_pass_targets does for passes: the anchor's
    exec_move / sprint / move_direction / kick gate become the label's, every
    other head keeps the network teacher, kl_w = ``weight``, bc_w = 0. The kick
    gate matters off the ball too: a kick decided while running ARMS a first-time
    kick, and the network B knocked a third of the passes he reached straight on
    (he touched 95% first, kept 64%; 92% without the armed kick). Rows without a
    valid label go back to the plain network teacher (kl_w 1).
    ``pass_flight_weight`` (default = weight): for the rows with the ball loose,
    i.e. a team-mate's kick on its way: the few decisions that settle whether he
    receives it (run90 cycle 2: 21% with the network, 88% when the rules AI took
    over at the kick)."""
    from footballcoach.ai.ppo.bc import _I_DIR_X, _I_DIR_Y, _I_EXEC_MOVE, _I_KICK_THIS_TICK, _I_SPRINT, _I_VALID
    if weight <= 0.0:
        return
    rows = data["bc_w"] > 0
    lab = data["bc_labels"]
    d = lab[:, [_I_DIR_X, _I_DIR_Y]]
    moving = lab[:, _I_EXEC_MOVE] > 0.5
    ok = rows & (lab[:, _I_VALID] > 0.5) & (~moving | (d.norm(dim=-1) > 1e-3))
    data["bc_w"][rows] = 0.0
    data["kl_w"][rows] = 1.0
    data["kl_w"][ok] = float(weight)
    if pass_flight_weight is not None:
        data["kl_w"][ok & (data["obs"]["ball_feat"][:, _ball_field("is_loose")] > 0.5)] = float(pass_flight_weight)
    data["bc_run"][ok] = 1.0
    anchor, hi = data["anchor"], math.log(RUN_TARGET_PROB / (1.0 - RUN_TARGET_PROB))
    for key, col in (("exec_move_logit", _I_EXEC_MOVE), ("sprint_logit", _I_SPRINT), ("kick_logit", _I_KICK_THIS_TICK)):
        t = torch.where(lab[ok, col] > 0.5, hi, -hi)
        anchor[key][ok] = t.reshape(anchor[key][ok].shape).to(anchor[key].dtype)
    turn = ok & (d.norm(dim=-1) > 1e-3)
    anchor["move_direction"][turn] = (d[turn] / d[turn].norm(dim=-1, keepdim=True)).to(anchor["move_direction"].dtype)


def run_report_line(trainer, data: dict, batch_size: int, max_rows: int = 40000) -> str:
    """The student against the rules run on the bc_run rows; "pass on its way"
    = the ball is loose (the rows that decide whether he receives)."""
    from footballcoach.ai.ppo.bc import _I_DIR_X, _I_DIR_Y, _I_EXEC_MOVE, _I_SPRINT
    out = []
    loose_all = data["obs"]["ball_feat"][:, _ball_field("is_loose")] > 0.5
    for name, sel in (("mate on ball", ~loose_all), ("pass on its way", loose_all)):
        rows = report_rows(torch.nonzero((data["bc_run"] > 0) & sel).squeeze(-1), max_rows)
        if len(rows) == 0:
            out.append(f"{name}: no rows")
            continue
        mv, sp, ang, pk = [], [], [], []
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                mb = _slice(data, rows[start:start + batch_size], trainer.device)
                _, e = _student_forward(trainer, mb["obs"])
                lab, k = mb["bc_labels"], e.move_direction
                go = lab[:, _I_EXEC_MOVE] > 0.5
                pk.append(torch.sigmoid(e.kick_logit).reshape(-1))
                mv.append(((e.exec_move_logit.reshape(-1) > 0) == go).float())
                sp.append(((e.sprint_logit.reshape(-1) > 0) == (lab[:, _I_SPRINT] > 0.5))[go].float())
                a = torch.atan2(k[:, 1], k[:, 0]) - torch.atan2(lab[:, _I_DIR_Y], lab[:, _I_DIR_X])
                ang.append(torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)).abs())[go])
        a = torch.cat(ang)
        far = f"direction error median {float(a.median()):.1f} deg, over 30 deg {100 * float((a > 30).float().mean()):.0f}%" if len(a) else "no moving rows"
        out.append(f"{name}: n={len(rows)} move right {100 * float(torch.cat(mv).mean()):.0f}% sprint right "
                   f"{100 * float(torch.cat(sp).mean()) if len(a) else 0:.0f}% {far}, P(armed kick) {float(torch.cat(pk).mean()):.3f}")
    return "; ".join(out)


def pass_spin_loss(trainer, e, mb: dict) -> torch.Tensor:
    """The pass model's passes carry no spin, and the distillation KL leaves a
    live spin head alone: pull its raw output to 0 on the pass-teacher rows,
    in the KL's own units (raw^2 / (2 sigma^2)) and weighting."""
    w = mb["kl_w"] * mb["bc_pass"]
    if getattr(trainer, "_kick_spin_frozen", True) or not bool((w > 0).any()):
        return torch.zeros((), device=w.device)
    sigma = trainer.execution_net.kick_spin_log_std.detach().clamp(-5.0, 2.0).exp().to(w.device)
    per_row = (e.kick_spin ** 2 / (2.0 * sigma ** 2)).sum(dim=-1)
    return (per_row * w).sum() / mb["kl_w"].sum().clamp(min=1e-12)


def pass_report_line(trainer, data: dict, batch_size: int, max_rows: int = 40000) -> str:
    """How the student plays the pass teacher's rows: P(kick), the median 3D
    angle between the kick directions (deg) and the mean power error, no grad."""
    from footballcoach.ai.ppo.bc import _I_KICK_DIR_X, _I_KICK_DIR_Y, _I_KICK_DIR_Z, _I_KICK_POWER
    rows = report_rows(torch.nonzero(data["bc_pass"] >= 1.0).squeeze(-1), max_rows)
    if len(rows) == 0:
        return "no pass-teacher rows"
    pk, dyaw, dpitch, dp, spin = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            mb = _slice(data, rows[start:start + batch_size], trainer.device)
            _, e = _student_forward(trainer, mb["obs"])
            lab, k = mb["bc_labels"], e.kick_direction
            yaw = torch.atan2(k[:, 1], k[:, 0]) - torch.atan2(lab[:, _I_KICK_DIR_Y], lab[:, _I_KICK_DIR_X])
            dyaw.append(torch.rad2deg(torch.atan2(torch.sin(yaw), torch.cos(yaw)).abs()))
            hor = lab[:, [_I_KICK_DIR_X, _I_KICK_DIR_Y]].norm(dim=-1)
            dpitch.append(torch.rad2deg((torch.atan(k[:, 2]) - torch.atan2(lab[:, _I_KICK_DIR_Z], hor)).abs()))
            pk.append(torch.sigmoid(e.kick_logit).reshape(-1))
            head = trainer._kick_power_head(e.kick_power, trainer.execution_net.kick_power_log_std)
            dp.append((head.to_physical(head.dist.mean).reshape(-1) - lab[:, _I_KICK_POWER]).abs())
            spin.append(e.kick_spin.abs().mean(dim=-1))
    med = lambda z: float(torch.cat(z).median())
    good = (torch.cat(dyaw) < 4.0) & (torch.cat(dpitch) < 5.0)
    return (f"n={int((data['bc_pass'] >= 1.0).sum())}  P(kick)={float(torch.cat(pk).mean()):.3f}  error median: yaw {med(dyaw):.1f} deg  "
            f"pitch {med(dpitch):.1f} deg  power {med(dp):.3f}  |raw spin| {med(spin):.2f}  aim within 4/5 deg {100 * float(good.float().mean()):.0f}%")


def selector_report_line(trainer, data: dict, batch_size: int, max_rows: int = 40000) -> str:
    """The student against the selector's kick labels (bc_kick rows), no grad:
    medians of the mean-kick angle (deg) and raw power / spin errors, and the
    same weighted by the teacher's kick probability (where kicks happen)."""
    from footballcoach.ai.specialists.refit import kick_label_errors
    rows = report_rows(torch.nonzero(data["bc_kick"] > 0).squeeze(-1), max_rows)
    if len(rows) == 0:
        return "no rows"
    errs: dict[str, list] = {}
    pk = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            mb = _slice(data, rows[start:start + batch_size], trainer.device)
            _, e = _student_forward(trainer, mb["obs"])
            for k, v in kick_label_errors(e, mb["anchor"]).items():
                errs.setdefault(k, []).append(v.cpu())
            if getattr(e, "kick_mode_logit", None) is not None and "sel_choice" in mb:
                errs.setdefault("mode_wrong", []).append((e.kick_mode_logit.argmax(dim=-1) != mb["sel_choice"]).float().cpu())
            pk.append(mb["actions"]["kick"].reshape(-1).float().cpu())
    w = torch.cat(pk)
    out = [f"n={len(rows)} mean P(kick) {float(w.mean()):.3f}"]
    for k, v in errs.items():
        v = torch.cat(v)
        out.append(f"{k} median {float(v.median()):.3f} kick-weighted mean {float((v * w).sum() / w.sum().clamp(min=1e-12)):.3f}")
    return "; ".join(out)


def on_ball_kick_line(trainer, data: dict, batch_size: int, max_rows: int = 40000) -> str:
    """Leakage: P(kick) of the student vs its network teacher on the ball
    carrier's real rows (a teammate present) where the pass teacher wants NO pass."""
    n = int((~data["is_cf"]).sum())
    of, sf = data["obs"]["other_feat"][:n], data["obs"]["self_feat"][:n]
    mate = ((of[:, :, _player_field("exists")] > 0.5) & (of[:, :, _player_field("is_own_team")] > 0.5)
            & (of[:, :, _player_field("is_goalkeeper")] < 0.5)).any(dim=1)
    rows = report_rows(torch.nonzero(mate & (sf[:, _player_field("has_possession")] > 0.5)
                                     & (data["bc_pass"][:n] == 0)).squeeze(-1), max_rows)
    if len(rows) == 0:
        return "no rows"
    s_, t_ = [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            mb = _slice(data, rows[start:start + batch_size], trainer.device)
            _, e = _student_forward(trainer, mb["obs"])
            s_.append(torch.sigmoid(e.kick_logit).reshape(-1))
            t_.append(torch.sigmoid(mb["anchor"]["kick_logit"]).reshape(-1))
    return f"n={len(rows)}  P(kick) student {float(torch.cat(s_).mean()):.3f} / network teacher {float(torch.cat(t_).mean()):.3f}"


def bc_report(trainer, data: dict, batch_size: int, smoothing: float, max_rows: int = 40000,
              unweighted: bool = False) -> float:
    """Mean LOGGED role-BC loss (frozen decision heads left out, see
    role_bc_loss) over (up to max_rows of) the BC-taught rows, no grad.
    Weighted by each row's role_bc coefficient (the value trained on), or
    with ``unweighted`` the plain per-row loss (every taught row weight 1)."""
    rows = report_rows(torch.nonzero(data["bc_w"] > 0).squeeze(-1), max_rows)
    if len(rows) == 0:
        return float("nan")
    tot, n = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            idx = rows[start:start + batch_size]
            mb = _slice(data, idx, trainer.device)
            if unweighted:
                mb = {**mb, "bc_w": (mb["bc_w"] > 0).to(mb["bc_w"].dtype)}
            d, e = _student_forward(trainer, mb["obs"])
            tot += float(role_bc_loss(trainer, d, e, mb, smoothing)[1]) * len(idx)
            n += len(idx)
    return tot / max(n, 1)


def bc_report_line(trainer, data: dict, batch_size: int, smoothing: float) -> str:
    """'<weighted> (unweighted <plain>)' for the pretrain log."""
    return (f"{bc_report(trainer, data, batch_size, smoothing):.4f} "
            f"(unweighted {bc_report(trainer, data, batch_size, smoothing, unweighted=True):.3f})")


def log_report(tag: str, report: dict) -> None:
    for (pid, copy), r in sorted(report.items()):
        a = r["agree"]
        log.info(f"  [distill pretrain {tag}] task-id phase {pid} ({copy}, n={r['n']}): kl={r['kl']:.4f}  "
                 f"move_dir err={a['move_dir_err_deg']:.1f}deg  P(kick) s/t={a['p_kick_student']:.3f}/{a['p_kick_teacher']:.3f}  "
                 f"|power diff|={a['power_diff']:.3f}  exec_move agree={100 * a['exec_move_agree']:.1f}%  "
                 f"sprint agree={100 * a['sprint_agree']:.1f}%")
        top = sorted(r.get("by_head", {}).items(), key=lambda kv: -kv[1])[:5]
        if top:
            log.info(f"  [distill pretrain {tag}]   task-id phase {pid} ({copy}) KL by head: "
                     + "  ".join(f"{h}={v:.4f}" for h, v in top))


def holdout_line(report: dict) -> str:
    """One compact line of a group_report: KL per (phase, real/cf) with move / kick direction split."""
    def one(r):
        h = r.get("by_head", {})
        return (f"{r['kl']:.4f} (move_dir {h.get('move_dir', 0.0):.3f} kick_dir {h.get('kick_dir', 0.0):.3f}, "
                f"n={r['n']})")
    return "  ".join(f"p{pid} {copy} {one(r)}" for (pid, copy), r in sorted(report.items()))


def reference_delta_line(report: dict, ref: dict) -> str:
    """Current minus reference KL per (phase, real/cf), with move / kick direction split
    (negative = the current student is closer to the teachers than the reference)."""
    def d(r, q):
        h, hq = r.get("by_head", {}), q.get("by_head", {})
        return (f"{r['kl'] - q['kl']:+.4f} (move_dir {h.get('move_dir', 0.0) - hq.get('move_dir', 0.0):+.3f} "
                f"kick_dir {h.get('kick_dir', 0.0) - hq.get('kick_dir', 0.0):+.3f})")
    return "  ".join(f"p{pid} {copy} {d(r, ref[(pid, copy)])}" for (pid, copy), r in sorted(report.items()) if (pid, copy) in ref)


def composition(obs: dict, track_ids, phases: tuple[int, int], stats: dict) -> str:
    """One line: rows per phase split by track (trainee / secondary, i.e. the
    phase-1 opponent's or a phase-2 secondary neural player's rows) and the
    episodes per phase-1 opponent type, so the mix is visibly the training mix."""
    from collections import Counter

    from footballcoach.ai.ppo.distill import phase_row_mask
    parts = []
    for pid in phases:
        rows = phase_row_mask(obs["global_feat"], pid)
        tracks = Counter(("trainee" if str(t) == "trainee" else "secondary")
                         for t, r in zip(track_ids, rows.tolist()) if r) if track_ids is not None else {}
        parts.append(f"phase {pid}: {int(rows.sum())} rows ("
                     + ", ".join(f"{k} {v}" for k, v in sorted(tracks.items())) + ")")
    opp = {k: len(stats.get(f"outcomes_vs_{k}", []) or []) for k in ("rules", "immobile", "neural")}
    return "  ".join(parts) + "  |  phase-1 episodes vs " + "  ".join(f"{k} {v}" for k, v in opp.items())


def on_ball_rows(data: dict) -> torch.Tensor:
    """(N,) bool: real rows (not counterfactual copies) of a player ON the ball
    with an outfield teammate -- the pass teacher's rows and the "no pass here"
    rows around them."""
    sf, of = data["obs"]["self_feat"], data["obs"]["other_feat"]
    mate = ((of[:, :, _player_field("exists")] > 0.5) & (of[:, :, _player_field("is_own_team")] > 0.5)
            & (of[:, :, _player_field("is_goalkeeper")] < 0.5)).any(dim=1)
    real = ~data["is_cf"] if "is_cf" in data else torch.ones(len(sf), dtype=torch.bool)
    return real & mate & (sf[:, _player_field("has_possession")] > 0.5)


def epoch_rows(parts: list, on_ball_repeat: int) -> torch.Tensor:
    """Row indices (counting through ``parts`` in order) one epoch visits:
    every row once, plus ``on_ball_repeat - 1`` extra visits of each on-ball
    row (on_ball_rows). Repeating, not up-weighting: a minibatch of 4000 held
    ~17 pass rows, and Adam scales its step to the whole gradient, so a weight
    x20 barely moved them while x20 visits did (agent_plans/passing_2v2.md
    part 10)."""
    n = sum(len(p["returns"]) for p in parts)
    idx = torch.arange(n)
    if on_ball_repeat > 1:
        off, extra = 0, []
        for p in parts:
            extra.append(torch.nonzero(on_ball_rows(p)).squeeze(-1) + off)
            off += len(p["returns"])
        idx = torch.cat([idx, torch.cat(extra).repeat(on_ball_repeat - 1)])
    return idx


def fit_cycle(trainer, opt, params: list, parts: list, ret_std: float, cfg: dict, smoothing: float, step: int,
              after_epoch) -> int:
    """One cycle's optimisation over ``parts`` (datasets, newest last); returns
    the run's optimiser step count. ``after_epoch(epoch, kl, bc, value)`` gets
    the epoch's mean losses. ``on_ball_repeat`` (cfg, default 1): see epoch_rows."""
    bs = int(cfg["batch_size"])
    rows = epoch_rows(parts, int(cfg.get("on_ball_repeat") or 1))
    n = len(rows)
    cap = cfg.get("taught_row_kl_cap")
    cycle_i, cycle_n = 0, int(cfg["epochs"]) * math.ceil(n / bs)
    for epoch in range(int(cfg["epochs"])):
        perm = rows[torch.randperm(n)]
        vals, kls, bcs = [], [], []
        for s in range(0, n, bs):
            mb = slice_parts(parts, perm[s:s + bs], trainer.device)
            loss, vloss, kl, bcl = minibatch_loss(trainer, mb, ret_std, float(cfg["kl_coef"]), float(cfg["value_coef"]),
                                                  smoothing, taught_row_kl_cap=cap,
                                                  taught_kl_cap_per_head=bool(cfg.get("taught_kl_cap_per_head", False)))
            for g in opt.param_groups:
                g["lr"] = (warmup_lr(float(cfg["lr"]), step, int(cfg["lr_warmup_steps"]))
                           * cycle_lr_factor(cycle_i, cycle_n, float(cfg.get("lr_cycle_final_fraction", 1.0))))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, trainer.max_grad_norm)
            opt.step()
            step += 1
            cycle_i += 1
            vals.append(float(vloss.detach()))
            kls.append(float(kl.detach()))
            bcs.append(float(bcl.detach()))
        after_epoch(epoch, float(np.mean(kls)), float(np.mean(bcs)), float(np.mean(vals)))
    return step


def distill_pretrain(trainer, phase_id: int, cfg: Optional[dict] = None, checkpoint_path=None) -> dict:
    """Run ``num_rollouts`` collect -> fit cycles (see module docstring).
    Returns the last cycle's group report. Saves ``checkpoint_path`` after
    every cycle when given."""
    from footballcoach.ai.ppo.distill import teacher_nets
    cfg = {**DEFAULTS, **(cfg or load_config())}
    # role_bc: {role: coeff} or {role: {"coeff": c, "off_ball_with_teammate_only": bool}}.
    role_bc = {}
    for r, c in (cfg.get("role_bc") or {}).items():
        if str(r).startswith("_"):
            continue
        if isinstance(c, dict):
            role_bc[r] = (float(c["coeff"]), bool(c.get("off_ball_with_teammate_only", False)))
        else:
            role_bc[r] = (float(c), False)
    smoothing = float(cfg.get("bc_label_smoothing", 0.0))
    # pass_teacher_weight (null = off): KL weight of the pass teacher's kicks
    # (needs curriculum.<phase>.pass_teacher), pass_on_ball_weight that of the
    # ball carrier's other rows with a teammate present (attach_pass_targets).
    # An explicit 0 leaves the pass rows out but keeps pass_on_ball_weight.
    pass_on = cfg.get("pass_teacher_weight") is not None
    pass_coeff = float(cfg.get("pass_teacher_weight") or 0.0)
    pass_on_ball_weight = float(cfg.get("pass_on_ball_weight", 1.0))
    # role_bc_kl_weight (0 = off): teach the role-BC rows through the KL with
    # this weight instead of the BC loss (attach_run_targets).
    run_weight = float(cfg.get("role_bc_kl_weight") or 0.0)
    flight_weight = cfg.get("role_bc_pass_flight_kl_weight")
    # selector_teacher (null = off, specialists/refit.py): the selector's
    # specialist kick as the kick heads' label on the ball carrier's rows.
    selector, sel_cfg = None, cfg.get("selector_teacher")
    if sel_cfg:
        from footballcoach.ai.specialists.refit import SelectorTeacher, attach_selector_targets, validate
        sel_cfg = validate(sel_cfg)
        selector = SelectorTeacher(sel_cfg["specialists"], sel_cfg["main_checkpoint"], trainer.device)
        trainer._distill_fit_kick_spin = bool(sel_cfg.get("fit_kick_spin", False))
        log.info(f"Distill pretrain: selector teacher {sel_cfg['specialists']} (iteration {selector.iteration}), "
                 f"main {sel_cfg['main_checkpoint']}, weight {sel_cfg['weight']}, "
                 f"min_attackers {sel_cfg.get('min_attackers', 2)}, fit_kick_spin {trainer._distill_fit_kick_spin}")
        sel_modes = int(getattr(trainer.execution_net, "kick_modes", 0) or 0)
        if sel_modes:
            from footballcoach.ai.specialists import SPECIALISTS
            if sel_modes != len(SPECIALISTS):
                raise ValueError(f"selector_teacher: ppo.kick_modes={sel_modes} must equal the number of specialists "
                                 f"({len(SPECIALISTS)}: mode i = {list(SPECIALISTS)}[i])")
            trainer._selector_mode_weights = {"mode_ce_weight": float(sel_cfg.get("mode_ce_weight", 1.0)),
                                              "other_modes_weight": float(sel_cfg.get("other_modes_weight", 1.0))}
            log.info(f"Distill pretrain: kick modes on ({sel_modes}, mode i = {list(SPECIALISTS)}[i]); "
                     f"{trainer._selector_mode_weights}")
    # Role-BC-only loss options (role_bc_loss): fit the move direction only on
    # rows whose label moves, and/or its own direction weight (default: bc's).
    overrides = {}
    if cfg.get("role_bc_direction_moving_only"):
        overrides["direction_moving_only"] = True
    if cfg.get("role_bc_direction_loss_weight") is not None:
        overrides["direction_loss_weight"] = float(cfg["role_bc_direction_loss_weight"])
    trainer._role_bc_loss_overrides = overrides
    trainer._role_bc_train_frozen_heads = bool(cfg.get("role_bc_train_frozen_heads", True))
    trainer._role_bc_groups = list(cfg.get("role_bc_groups") or []) or None
    # role_bc with counterfactuals: the BC-taught rows get no counterfactual
    # copy (it would have no teacher; prepare() leaves them out). With held-out
    # episodes: the batch's BC labels / sources are split with the rows.
    hold_frac = float(cfg.get("holdout_episode_fraction") or 0.0)
    hold_gen = torch.Generator().manual_seed(int(cfg.get("holdout_seed", 0)))
    # holdout_reference: a FROZEN model scored on the same held-out episodes
    # every cycle ("start" = the student as it was before cycle 1, or a
    # checkpoint path), so current-minus-reference on identical rows washes
    # out the rollout-to-rollout noise of the absolute numbers.
    ref_nets, ref_name = None, cfg.get("holdout_reference")
    if ref_name:
        if ref_name == "start":
            import copy
            ref_nets = copy.deepcopy((trainer.decision_net, trainer.execution_net))   # one call keeps shared modules shared
            for m in ref_nets:
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
        else:
            ref_nets = teacher_nets(ref_name, trainer.separate_value_net, trainer.device)
    teachers = {pid: teacher_nets(path, trainer.separate_value_net, trainer.device) for pid, path in cfg["teachers"].items()}
    phases = tuple(sorted(teachers))
    bs = int(cfg["batch_size"])
    params = list(trainer.decision_net.parameters()) + list(trainer.execution_net.parameters())
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(cfg["lr"]), eps=1e-5)
    log.info(f"Distill pretrain: teachers {cfg['teachers']}, role_bc={role_bc} (bc_label_smoothing={smoothing}, "
             f"role-BC loss overrides {overrides}), "
             f"label_smoothing={cfg['label_smoothing']}, "
             f"counterfactual_kick_only_phases={list(cfg['counterfactual_kick_only_phases'])}, "
             f"counterfactual_skip_goalkeeper={bool(cfg.get('counterfactual_skip_goalkeeper'))}, "
             f"aggregate_cycles={cfg['aggregate_cycles']}, holdout_episode_fraction={hold_frac} "
             f"(reference {ref_name if ref_nets is not None else None}), "
             f"counterfactual={cfg['counterfactual']} "
             f"(weight {cfg['counterfactual_weight']}), kl_coef={cfg['kl_coef']}, value_coef={cfg['value_coef']}, "
             f"{cfg['num_rollouts']} cycle(s) x {cfg['rollout_steps']} steps x {cfg['epochs']} epoch(s), lr={cfg['lr']} "
             f"(linear warmup over {cfg['lr_warmup_steps']} steps)")
    pool = trainer._spawn_value_pretrain_workers(phase_id)
    report: dict = {}
    step = 0
    keep = max(1, int(cfg["aggregate_cycles"]))
    history: list = []          # previous cycles' data (as_history), newest last
    try:
        for cycle in range(int(cfg["num_rollouts"])):
            log.info(f"=== Distill pretrain: cycle {cycle + 1}/{cfg['num_rollouts']} ===")
            batch, _stats = trainer._collect_value_pretrain_rollout(
                None, int(cfg["rollout_steps"]), phase_id, use_gae=False, pool=pool)
            obs = {k[len("obs/"):]: v for k, v in batch.items() if k.startswith("obs/")}
            log.info("  [distill pretrain] rollout: " + composition(obs, batch.get("track_ids"), phases, _stats))
            returns = batch["returns"].float()
            ret_std = float(returns.std().clamp(min=1.0))

            hide_keeper = bool(cfg.get("teacher_hide_attacking_keeper"))

            def prepare(o: dict, r: torch.Tensor, b: dict) -> dict:
                """Rows to fit / report on: copies, teacher anchors, soft actions, physics features."""
                cf_rows = ~goalkeeper_rows(o) if cfg.get("counterfactual_skip_goalkeeper") else None
                if role_bc and cfg["counterfactual"]:
                    bc_rows, _ = role_bc_rows(o, b, role_bc)
                    cf_rows = (~bc_rows) if cf_rows is None else (cf_rows & ~bc_rows)
                if pass_on and cfg["counterfactual"]:
                    p_rows = pass_teacher_rows(o, b)
                    cf_rows = (~p_rows) if cf_rows is None else (cf_rows & ~p_rows)
                d = build_copies(o, r, phases, bool(cfg["counterfactual"]), float(cfg["counterfactual_weight"]),
                                 counterfactual_rows=cf_rows)
                attach_role_bc(d, b, role_bc)
                d["anchor"] = cap_gate_targets(smooth_bernoulli_targets(
                    kick_only_counterfactuals(trainer, d, teacher_anchor(trainer, d["obs"], d["target_phase"], teachers, bs,
                                                                         hide_keeper=hide_keeper),
                                              teachers, cfg["counterfactual_kick_only_phases"], bs,
                                              hide_keeper=hide_keeper),
                    float(cfg["label_smoothing"])), gate_target_bound(trainer, cfg.get("gate_target_bound_p")))
                attach_run_targets(d, run_weight, flight_weight)
                if pass_on:
                    attach_pass_targets(trainer, d, b, pass_coeff, pass_on_ball_weight)
                if selector is not None:
                    st = attach_selector_targets(d, selector, float(sel_cfg["weight"]), int(sel_cfg.get("min_attackers", 2)),
                                                 int(sel_cfg.get("batch_size", 4096)), per_mode=bool(sel_modes))
                    log.info(f"  [distill pretrain] selector teacher: {st['rows']} rows, mix "
                             + " ".join(f"{k} {100 * v:.0f}%" for k, v in st["mix"].items()))
                d["actions"] = soft_actions(d["anchor"], len(d["returns"]))
                phys = trainer._precompute_physics_full({f"obs/{k}": v for k, v in d["obs"].items()}, bs)
                d["obs"].update({k[len("obs/"):]: v for k, v in phys.items()})
                return d

            # Held-out episodes (holdout_episode_fraction > 0): whole episodes of
            # this rollout kept out of the fit (and of later cycles' aggregation),
            # reported after every epoch, so the fit's overfitting is visible
            # separately from the next rollout's distribution shift.
            hold = None
            hold_rows = (holdout_episode_mask(batch.get("track_ids") or None, batch["dones"], hold_frac, hold_gen)
                         if hold_frac > 0 else None)
            if hold_rows is not None and bool(hold_rows.any()):
                fit_rows = ~hold_rows
                def _bc_part(rows):
                    return {k: batch[k][rows] for k in ("bc_labels", "bc_sources")
                            if batch.get(k) is not None and len(batch[k]) == len(rows)}
                hold = prepare({k: v[hold_rows] for k, v in obs.items()}, returns[hold_rows], _bc_part(hold_rows))
                data = prepare({k: v[fit_rows] for k, v in obs.items()}, returns[fit_rows], _bc_part(fit_rows))
                log.info(f"  [distill pretrain] held out {int(hold_rows.sum())} of {len(hold_rows)} rollout rows "
                         f"(whole episodes, fraction {hold_frac}): not fitted, reported per epoch")
            else:
                data = prepare(obs, returns, batch)
            del batch, obs
            n_new = len(data["returns"])
            log.info(f"  [distill pretrain] {n_new} rows ({int((~data['is_cf']).sum())} real, {int(data['is_cf'].sum())} counterfactual)"
                     f"  returns std={ret_std:.2f}")
            log_report(f"cycle {cycle + 1} before", group_report(trainer, data, bs))
            if ref_nets is not None:
                # The whole fresh rollout (every row, not the first 40k per group),
                # scored for the live student and the frozen reference on the same rows.
                cur_all = group_report(trainer, data, bs, max_rows=1 << 62)
                ref_all = group_report(trainer, data, bs, max_rows=1 << 62, nets=ref_nets)
                log.info(f"  [distill pretrain reference] cycle {cycle + 1} before fit, whole rollout, current: "
                         + holdout_line(cur_all))
                log.info(f"  [distill pretrain reference] cycle {cycle + 1} before fit, whole rollout, reference ({ref_name}): "
                         + holdout_line(ref_all))
                log.info(f"  [distill pretrain reference] cycle {cycle + 1} before fit, whole rollout, current - reference: "
                         + reference_delta_line(cur_all, ref_all))
            ref_report = hold_report = None
            if hold is not None:
                log.info(f"  [distill pretrain holdout] cycle {cycle + 1} before fit: "
                         + holdout_line(group_report(trainer, hold, bs)))
                if ref_nets is not None:
                    ref_report = group_report(trainer, hold, bs, nets=ref_nets)
                    log.info(f"  [distill pretrain holdout] cycle {cycle + 1} reference ({ref_name}): "
                             + holdout_line(ref_report))
            if run_weight > 0.0:
                log.info(f"  [distill pretrain] off-ball run before: {run_report_line(trainer, data, bs)}")
            elif role_bc:
                log.info(f"  [distill pretrain] role BC rows: {int((data['bc_w'] > 0).sum())}  "
                         f"bc loss before={bc_report_line(trainer, data, bs, smoothing)}")
            if pass_coeff > 0.0:
                log.info(f"  [distill pretrain] pass teacher before: {pass_report_line(trainer, data, bs)}")
            if selector is not None:
                log.info(f"  [distill pretrain] selector kicks before: {selector_report_line(trainer, data, bs)}")
            if cfg.get("dump_cycle_data_path"):     # offline fit comparisons (probes_2v2_passing/fit_sweep.py)
                torch.save({"data": data, "hold": hold, "ret_std": ret_std}, cfg["dump_cycle_data_path"])
                log.info(f"  [distill pretrain] cycle data saved to {cfg['dump_cycle_data_path']}")
            # DAgger aggregation (aggregate_cycles > 1): fit on this cycle's rows
            # plus the last (aggregate_cycles - 1) cycles' rows.
            fit = history + [data]
            n = sum(len(p["returns"]) for p in fit)
            if history:
                log.info(f"  [distill pretrain] fitting {n} rows: this cycle {n_new} + {len(history)} earlier cycle(s) "
                         f"{n - n_new} (KL only: their returns are another student's)")
            def _after_epoch(epoch: int, kl: float, bc: float, v: float) -> None:
                nonlocal hold_report
                log.info(f"  [distill pretrain] epoch {epoch + 1}/{cfg['epochs']}: kl={kl:.4f}  bc(weighted)={bc:.4f}  "
                         f"value_mse/var={v:.4f} (rmse {ret_std * math.sqrt(max(v, 0.0)):.2f})")
                if hold is not None:
                    hold_report = group_report(trainer, hold, bs)
                    log.info(f"  [distill pretrain holdout] cycle {cycle + 1} epoch {epoch + 1}/{cfg['epochs']}: "
                             + holdout_line(hold_report))

            step = fit_cycle(trainer, opt, params, fit, ret_std, cfg, smoothing, step, _after_epoch)
            if ref_report is not None and hold_report is not None:
                log.info(f"  [distill pretrain holdout] cycle {cycle + 1} vs reference ({ref_name}), same held-out rows: "
                         + reference_delta_line(hold_report, ref_report))
            report = group_report(trainer, data, bs)
            log_report(f"cycle {cycle + 1} after", report)
            if run_weight > 0.0:
                log.info(f"  [distill pretrain] off-ball run held-out: {run_report_line(trainer, hold if hold is not None else data, bs)}")
            elif role_bc:
                log.info(f"  [distill pretrain] bc loss after={bc_report_line(trainer, data, bs, smoothing)}")
            if run_weight > 0.0:
                log.info(f"  [distill pretrain] off-ball run after (fitted rows): {run_report_line(trainer, data, bs)}")
            if selector is not None:
                log.info(f"  [distill pretrain] selector kicks after (fitted rows): {selector_report_line(trainer, data, bs)}")
                if hold is not None:
                    log.info(f"  [distill pretrain] selector kicks held-out: {selector_report_line(trainer, hold, bs)}")
            if pass_coeff > 0.0:
                log.info(f"  [distill pretrain] pass teacher after: {pass_report_line(trainer, data, bs)}")
                log.info(f"  [distill pretrain] no-pass on-ball rows after: {on_ball_kick_line(trainer, data, bs)}")
                if hold is not None:
                    log.info(f"  [distill pretrain] pass teacher held-out: {pass_report_line(trainer, hold, bs)}")
                    log.info(f"  [distill pretrain] no-pass on-ball held-out: {on_ball_kick_line(trainer, hold, bs)}")
            del fit
            if keep > 1:
                history = (history + [as_history(data)])[-(keep - 1):]
            del data
            if checkpoint_path is not None:
                trainer._save_checkpoint_to(checkpoint_path)
                log.info(f"  [distill pretrain] checkpoint saved: {checkpoint_path}")
    finally:
        trainer._close_value_pretrain_workers(pool)
    return report
