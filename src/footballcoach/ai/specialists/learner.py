"""PPO for the specialists on one-decision episodes, plus the per-iteration
scoreboard and the paired eval summary (agent_plans/kick_specialists_plan.md).

The update: for each specialist, its own records only. advantage = reward -
value(at collection), normalised; clipped surrogate on the joint log-prob of
the kick (+ run); value regresses the specialist's reward, outcome_value the
trial's actual attacker reward; small entropy bonus. Two Adam param groups:
the network (lr) and the global spread parameters (spread_lr, so the loose
starting spreads can sharpen quickly)."""
from __future__ import annotations

import collections
import math
from typing import Optional

import numpy as np
import torch

from footballcoach.ai.specialists import RUN_ARMS


def stack_obs(obs_list: list) -> dict:
    keys = obs_list[0].keys()
    return {k: torch.as_tensor(np.stack([o[k] for o in obs_list])) for k in keys}


def make_optimizer(policy, cfg: dict) -> torch.optim.Optimizer:
    """Three groups: the policy network (lr), the value heads on the detached
    trunk (value_lr; they start from zero), the global spreads (spread_lr)."""
    net, spread = policy.trainable_parameters()
    value = list(policy.extras.value.parameters()) + list(policy.extras.outcome_value.parameters())
    value_ids = {id(p) for p in value} | {id(p) for p in run_kick_parameters(policy)}
    net = [p for p in net if id(p) not in value_ids]
    return torch.optim.Adam([
        {"params": net, "lr": float(cfg["lr"])},
        {"params": value, "lr": float(cfg.get("value_lr", 1e-3))},
        {"params": spread, "lr": float(cfg["spread_lr"])},
    ], eps=float(cfg.get("adam_eps", 1e-5)))


def run_kick_parameters(policy) -> list:
    rk = policy.extras.run_kick
    return [] if rk is None else list(rk.parameters())


def ensure_run_kick_group(optimizer, policy, cfg: dict) -> None:
    """Add the kick-conditioned run head as a 4th Adam group (run_kick_lr; it
    starts at zero) if the policy has one and the optimizer does not yet.
    Separate from make_optimizer so a run resumed from a checkpoint saved
    without the head can load its 3-group optimizer state first."""
    params = run_kick_parameters(policy)
    if not params:
        return
    have = {id(p) for g in optimizer.param_groups for p in g["params"]}
    if any(id(p) in have for p in params):
        return
    optimizer.add_param_group({"params": params, "lr": float(cfg.get("run_kick_lr", 3e-4))})


def ppo_update(policy, optimizer, records: list, cfg: dict) -> dict:
    """One PPO update of ``policy`` on its own ``records`` (all with "action")."""
    dev = policy.device
    n = len(records)
    if n == 0:
        return {}
    acts = [r["action"] for r in records]
    batch = {
        "kicker_obs": stack_obs([r["kicker_obs"] for r in records]),
        "kick_dir_raw": torch.as_tensor(np.stack([a["kick_dir_raw"] for a in acts])),
        "kick_power_raw": torch.as_tensor(np.stack([a["kick_power_raw"] for a in acts])).reshape(n, -1),
        "kick_spin_raw": torch.as_tensor(np.stack([a["kick_spin_raw"] for a in acts])),
    }
    if policy.has_run:
        batch["runner_obs"] = stack_obs([r["runner_obs"] for r in records])
        batch["run_dir_raw"] = torch.as_tensor(np.stack([a["run_dir_raw"] for a in acts]))
        batch["run_duration_raw"] = torch.as_tensor(np.stack([a["run_duration_raw"] for a in acts])).reshape(n, -1)
        if policy.extras.run_kick is not None:
            batch["run_kick_feat"] = torch.as_tensor(np.stack([a["run_kick_feat"] for a in acts]))
    reward = torch.tensor([float(r["reward"]) for r in records], device=dev)
    true_r = torch.tensor([float(r["true_reward"]) for r in records], device=dev)
    old_lp = torch.tensor([float(a["log_prob"]) for a in acts], device=dev)
    old_v = torch.tensor([float(a["value"]) for a in acts], device=dev)
    adv = reward - old_v
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

    mb = int(cfg["minibatch"])
    clip = float(cfg["clip"])
    stats = collections.defaultdict(list)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    stopped_early = False
    epochs_done = 0
    for _epoch in range(int(cfg["epochs"])):
        perm = torch.randperm(n)
        kls = []
        for i in range(0, n, mb):
            idx = perm[i:i + mb]
            sub = _index(batch, idx)
            ev = policy.evaluate(sub)
            lp = ev["log_prob"]
            ratio = torch.exp(lp - old_lp[idx.to(dev)])
            a = adv_n[idx.to(dev)]
            pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            vloss = (ev["value"] - reward[idx.to(dev)]).pow(2).mean()
            ovloss = (ev["outcome_value"] - true_r[idx.to(dev)]).pow(2).mean()
            ent = ev["entropy"].mean()
            loss = pg + float(cfg["vf_coef"]) * vloss + float(cfg["outcome_value_coef"]) * ovloss \
                - float(cfg["ent_coef"]) * ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg["max_grad_norm"]))
            optimizer.step()
            with torch.no_grad():
                kl = (old_lp[idx.to(dev)] - lp).mean().item()
                kls.append(kl)
                stats["policy_loss"].append(pg.item())
                stats["value_loss"].append(vloss.item())
                stats["outcome_value_loss"].append(ovloss.item())
                stats["entropy"].append(ent.item())
                stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
                stats["grad_norm"].append(float(gn))
        epochs_done += 1
        if float(np.mean(kls)) > 1.5 * float(cfg["target_kl"]):
            stopped_early = True
            stats["approx_kl"].append(float(np.mean(kls)))
            break
        stats["approx_kl"].append(float(np.mean(kls)))
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["approx_kl_last"] = stats["approx_kl"][-1]
    out["epochs"] = epochs_done
    out["early_stop"] = stopped_early
    with torch.no_grad():
        var_r = reward.var().item()
        out["explained_var"] = 1.0 - (reward - old_v).var().item() / var_r if var_r > 0 else float("nan")
    return out


def _index(batch: dict, idx) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = {kk: vv[idx] for kk, vv in v.items()} if isinstance(v, dict) else v[idx]
    return out


def arm_summary(records: list) -> dict:
    """Per arm: n, goal %, mean actual attacker reward, mean own reward, the
    shooter-rule event mix, teammate-touched %, kicked %."""
    by = collections.defaultdict(list)
    for r in records:
        by[r["arm"]].append(r)
    out = {}
    for arm, rs in by.items():
        n = len(rs)
        ev = collections.Counter(r["event"] for r in rs)
        out[arm] = {
            "n": n,
            "goal_pct": 100.0 * sum(r["goal"] for r in rs) / n,
            "true_reward": float(np.mean([r["true_reward"] for r in rs])),
            "reward": float(np.mean([r["reward"] for r in rs])),
            "shooter_reward": float(np.mean([r["shooter_reward"] for r in rs])),
            "teammate_touched_pct": 100.0 * sum(bool(r["teammate_touched"]) for r in rs) / n,
            "kicked_pct": 100.0 * sum(r["kicked"] for r in rs) / n,
            "events": {k: round(100.0 * v / n, 1) for k, v in ev.most_common()},
            "passer_reward": float(np.mean([r.get("passer_reward", 0.0) for r in rs])),
            "pass_results": {k: round(100.0 * v / n, 1) for k, v in
                             collections.Counter(r.get("pass_result", "?") for r in rs).most_common()},
        }
        misses = [r["miss_m"] for r in rs if r.get("miss_m") is not None]
        if misses:
            out[arm]["end_line_miss_m_median"] = float(np.median(misses))
            out[arm]["end_line_within_1m_pct"] = 100.0 * sum(m <= 1.0 for m in misses) / n
        runs = [r["action"]["run_duration_s"] for r in rs if "run_duration_s" in r.get("action", {})]
        if runs:
            out[arm]["run_duration_s_mean"] = float(np.mean(runs))
            out[arm]["run_duration_s_p90"] = float(np.percentile(runs, 90))
        prog = [r["pass_progress_m"] for r in rs if r.get("pass_progress_m") is not None]
        if prog:
            out[arm]["pass_progress_m_mean"] = float(np.mean(prog))
            out[arm]["pass_forward_pct"] = 100.0 * sum(x > 0 for x in prog) / len(prog)
        gains = [r["pass_raw_value_gain"] for r in rs if r.get("pass_raw_value_gain") is not None]
        if gains:
            out[arm]["pass_raw_value_gain"] = float(np.mean(gains))
    return out


def eval_summary(rows: list, arms: list) -> dict:
    """Paired eval: only seeds where every arm reached the SAME takeover state
    (equal obs hash); two-attacker seeds separately for the run arms."""
    by_seed = collections.defaultdict(dict)
    for r in rows:
        by_seed[r["seed"]][r["arm"]] = r
    single = [a for a in arms if a not in RUN_ARMS]
    out = {}
    for label, need in (("all_arms_2att", arms), ("kick_only_arms", single)):
        common = [s for s, d in by_seed.items()
                  if all(a in d for a in need) and len({d[a]["obs_hash"] for a in need}) == 1]
        mismatched = sum(1 for s, d in by_seed.items()
                         if all(a in d for a in need) and len({d[a]["obs_hash"] for a in need}) > 1)
        res = {"seeds": len(common), "pairing_mismatches": mismatched}
        for a in need:
            rs = [by_seed[s][a] for s in common]
            if not rs:
                continue
            n = len(rs)
            res[a] = {
                "goal_pct": 100.0 * sum(r["goal"] for r in rs) / n,
                "true_reward": float(np.mean([r["true_reward"] for r in rs])),
                "events": {k: round(100.0 * v / n, 1)
                           for k, v in collections.Counter(r["event"] for r in rs).most_common()},
                "teammate_touched_pct": 100.0 * sum(bool(r["teammate_touched"]) for r in rs) / n,
            }
        out[label] = res
    return out
