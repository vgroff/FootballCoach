"""Train the kick specialists (agent_plans/kick_specialists_plan.md).

    python -m footballcoach.ai.scripts.train_specialists \
        --checkpoint checkpoints/phase2_run111/checkpointN.pt \
        --out-dir checkpoints/specialists_run1 --iterations 200

Run from the repo root (the physics-encoder checkpoints are found relative to
it). Settings: ai_config.json "specialists". The main checkpoint is read only;
one CPU worker process per --workers collects episodes, the learner updates
on --device. Writes out-dir/train_log.txt, metrics.jsonl, iterN.pt, latest.pt.
--workers 0 collects in-process (smoke tests).
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch

log = logging.getLogger("train_specialists")


def _split(total: int, parts: int) -> list[int]:
    base, extra = divmod(int(total), parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


class Pool:
    def __init__(self, n: int, checkpoint: str, cfg: dict, seed: int):
        from footballcoach.ai.specialists.worker import Collector, worker_main
        self.n = n
        self.local = None
        self.procs, self.conns = [], []
        if n == 0:
            self.local = Collector(checkpoint, cfg, seed)
            return
        ctx = mp.get_context("spawn")
        for i in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker_main, args=(child, checkpoint, cfg, seed * 1000 + i), daemon=True)
            p.start()
            self.procs.append(p)
            self.conns.append(parent)
        for c in self.conns:
            tag, payload = c.recv()
            if tag != "ready":
                raise RuntimeError(f"worker failed to start:\n{payload}")

    def _gather(self, tag: str):
        out = []
        for c in self.conns:
            t, payload = c.recv()
            if t == "error":
                raise RuntimeError(f"worker error:\n{payload}")
            assert t == tag, t
            out.append(payload)
        return out

    def collect(self, states: dict, quotas: dict) -> tuple[list, dict]:
        if self.local is not None:
            self.local.load(states)
            return self.local.collect(quotas)
        per = {arm: _split(n, self.n) for arm, n in quotas.items()}
        for i, c in enumerate(self.conns):
            c.send(("collect", states, {arm: per[arm][i] for arm in quotas}))
        recs, stats = [], {"episodes": 0, "discarded": 0, "seconds": 0.0}
        for r, s in self._gather("records"):
            recs.extend(r)
            stats["episodes"] += s["episodes"]
            stats["discarded"] += s["discarded"]
            stats["seconds"] = max(stats["seconds"], s["seconds"])
        return recs, stats

    def evaluate(self, states: dict, seeds: list, arms: list) -> list:
        if self.local is not None:
            self.local.load(states)
            return self.local.evaluate(seeds, arms)
        chunks = [seeds[i::self.n] for i in range(self.n)]
        for c, ch in zip(self.conns, chunks):
            c.send(("eval", states, ch, arms))
        rows = []
        for r in self._gather("eval"):
            rows.extend(r)
        return rows

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("stop",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)


def _fmt_arms(summary: dict) -> list[str]:
    lines = []
    for arm in ("shooter", "passer", "wildcard", "main_kick", "main"):
        s = summary.get(arm)
        if not s:
            continue
        ev = " ".join(f"{k} {v:.0f}" for k, v in s["events"].items())
        lines.append(f"  {arm:<9} n={s['n']:<5} goal {s['goal_pct']:5.1f}%  true {s['true_reward']:+.3f}  "
                     f"own {s['reward']:+.3f}  mate {s['teammate_touched_pct']:4.1f}%  kicked {s['kicked_pct']:5.1f}%  "
                     f"[{ev}]")
    return lines


def save_records(path, recs: list) -> None:
    """One iteration's training episodes, compressed (config log_records; a
    learned selector trains on them offline): per episode the arm, the
    kicker's and (zeros + has_runner = 0 without one) the runner's canonical
    observations at the takeover, the action's raw samples, and the outcomes."""
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    if not recs:
        return
    out = {"arm": np.array([r["arm"] for r in recs]), "outcome": np.array([r["outcome"] for r in recs]),
           "event": np.array([r["event"] for r in recs]),
           "true_reward": np.array([r["true_reward"] for r in recs], np.float32),
           "reward": np.array([r["reward"] for r in recs], np.float32),
           "goal": np.array([r["goal"] for r in recs], bool),
           "n_attackers": np.array([r["n_attackers"] for r in recs], np.int8),
           "takeover_s": np.array([r["takeover_s"] for r in recs], np.float32),
           "has_runner": np.array([r["runner_obs"] is not None for r in recs], bool)}
    for k in recs[0]["kicker_obs"]:
        out["kicker_" + k] = np.stack([np.asarray(r["kicker_obs"][k]) for r in recs])
        ref = out["kicker_" + k][0]
        out["runner_" + k] = np.stack([np.asarray(r["runner_obs"][k]) if r["runner_obs"] is not None
                                       else np.zeros_like(ref) for r in recs])
    for k in ("kick_dir_raw", "kick_power_raw", "kick_spin_raw", "run_dir_raw", "run_duration_raw", "value",
              "outcome_value", "log_prob"):
        vals = [np.asarray(r["action"][k], np.float32) if "action" in r and k in r["action"] else None for r in recs]
        ref = next((v for v in vals if v is not None), None)
        if ref is not None:
            out["action_" + k] = np.stack([v if v is not None else np.full_like(ref, np.nan) for v in vals])
    np.savez_compressed(path, **out)


def main(argv=None) -> None:
    from footballcoach.ai.config import load_ai_config
    from footballcoach.ai.specialists import ARMS, SPECIALISTS
    from footballcoach.ai.specialists.learner import arm_summary, eval_summary, ensure_run_kick_group, make_optimizer, ppo_update
    from footballcoach.ai.specialists.policy import build_specialists

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="frozen main network checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None, help="default: specialists.workers")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None, help="a specialists iterN.pt / latest.pt to continue from")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply episodes_per_arm (smoke tests)")
    ap.add_argument("--eval-seeds", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    cfg = dict(load_ai_config()["specialists"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume is None and (out / "latest.pt").exists():
        raise SystemExit(f"{out} already has latest.pt: pass --resume or use a fresh --out-dir")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train_log.txt")])
    (out / "specialists_config.json").write_text(json.dumps(cfg, indent=2))
    # Expected at every trial end (the episode is played to its terminal tick).
    logging.getLogger("footballcoach.ai.env.scenario_env").setLevel(logging.ERROR)

    torch.manual_seed(args.seed)
    _, pols = build_specialists(args.checkpoint, cfg, SPECIALISTS, device=args.device)
    start_it = 0
    opts = {n: make_optimizer(pols[n], cfg) for n in SPECIALISTS}
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device, weights_only=False)
        for n in SPECIALISTS:
            pols[n].load_state(ck["policies"][n])
            opts[n] = make_optimizer(pols[n], cfg)
            # A checkpoint saved with the kick-conditioned run head has its
            # 4th group; one saved before has 3 (the head then starts at zero).
            if len(ck["optimizers"][n]["param_groups"]) > len(opts[n].param_groups):
                ensure_run_kick_group(opts[n], pols[n], cfg)
            opts[n].load_state_dict(ck["optimizers"][n])
            ensure_run_kick_group(opts[n], pols[n], cfg)
        start_it = int(ck["iteration"]) + 1
        log.info(f"resumed from {args.resume} at iteration {start_it}")
    else:
        for n in SPECIALISTS:
            pols[n].set_initial_spreads()
            ensure_run_kick_group(opts[n], pols[n], cfg)
    n_workers = int(cfg["workers"] if args.workers is None else args.workers)
    quotas = {arm: max(1, int(round(int(cfg["episodes_per_arm"][arm]) * args.scale))) for arm in ARMS}
    log.info(f"main checkpoint {args.checkpoint}; device {args.device}; workers {n_workers}; quotas {quotas}")
    for n in SPECIALISTS:
        log.info(f"  {n} spreads " + " ".join(f"{k} {v:.3g}" for k, v in pols[n].spread_summary().items()))
    pool = Pool(n_workers, args.checkpoint, cfg, args.seed)
    eval_seeds = [int(cfg["eval_seed_base"]) + i for i in range(int(args.eval_seeds or cfg["eval_seeds"]))]
    metrics = open(out / "metrics.jsonl", "a")
    try:
        for it in range(start_it, args.iterations):
            t0 = time.time()
            states = {n: pols[n].state() for n in SPECIALISTS}
            recs, cstats = pool.collect(states, quotas)
            t_collect = time.time() - t0
            if cfg.get("log_records", False):
                save_records(out / "records" / f"iter{it}.npz", recs)
            summ = arm_summary(recs)
            upd = {}
            for n in SPECIALISTS:
                pols[n].ex.train()
                upd[n] = ppo_update(pols[n], opts[n], [r for r in recs if r["arm"] == n], cfg)
                pols[n].ex.eval()
            spreads = {n: pols[n].spread_summary() for n in SPECIALISTS}
            log.info(f"iteration {it}: {cstats['episodes']} episodes ({cstats['discarded']} without takeover) "
                     f"in {t_collect:.0f}s, update {time.time() - t0 - t_collect:.0f}s")
            for line in _fmt_arms(summ):
                log.info(line)
            for n in SPECIALISTS:
                u, s = upd[n], spreads[n]
                log.info(f"  [{n}] kl {u.get('approx_kl_last', float('nan')):.4f} clip {u.get('clip_frac', 0):.3f} "
                         f"ent {u.get('entropy', 0):+.3f} v_loss {u.get('value_loss', 0):.3f} "
                         f"ov_loss {u.get('outcome_value_loss', 0):.3f} ev {u.get('explained_var', 0):+.3f} "
                         f"gn {u.get('grad_norm', 0):.2f} epochs {u.get('epochs', 0)}{' EARLY' if u.get('early_stop') else ''} | "
                         f"sideways {s['kick_sideways_deg']:.2f} deg elev {s['kick_elevation_deg']:.2f} deg "
                         f"power {s['kick_power_std']:.3f} spin {s['kick_spin_std']:.3f}"
                         + (f" run {s['run_dir_deg']:.1f} deg dur_std {s['run_duration_std']:.2f}" if n != "shooter" else ""))
            row = {"iteration": it, "time": time.time(), "collect": cstats, "arms": summ, "update": upd,
                   "spreads": spreads}
            if (it + 1) % int(cfg["eval_every"]) == 0 or it == start_it:
                te = time.time()
                ev_rows = pool.evaluate({n: pols[n].state() for n in SPECIALISTS}, eval_seeds, list(ARMS))
                es = eval_summary(ev_rows, list(ARMS))
                row["eval"] = es
                log.info(f"  EVAL (paired, mean actions, {time.time() - te:.0f}s):")
                for label, res in es.items():
                    log.info(f"    {label}: {res['seeds']} seeds, {res['pairing_mismatches']} pairing mismatches")
                    for arm in ARMS:
                        if arm in res:
                            r = res[arm]
                            ev = " ".join(f"{k} {v:.0f}" for k, v in r["events"].items())
                            log.info(f"      {arm:<9} goal {r['goal_pct']:5.1f}%  true {r['true_reward']:+.3f}  "
                                     f"mate {r['teammate_touched_pct']:4.1f}%  [{ev}]")
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            ck = {"iteration": it, "main_checkpoint": args.checkpoint, "config": cfg,
                  "policies": {n: pols[n].state() for n in SPECIALISTS},
                  "optimizers": {n: opts[n].state_dict() for n in SPECIALISTS}}
            torch.save(ck, out / f"iter{it}.pt")
            torch.save(ck, out / "latest.pt")
    finally:
        metrics.close()
        pool.close()


if __name__ == "__main__":
    main()
