"""Paired evaluation of the specialist selector (agent_plans/kick_specialists_plan.md).

Single process (safe next to a live training run). For each seed: the
"selector" arm first (skipped when the trial reaches no takeover), then every
specialist and main_kick from the same takeover state (seeded trials, mean
actions). Reports goal % and mean actual attacker reward per arm, paired
differences vs main_kick, how often each specialist is selected, and how well
each outcome-value head ranks its own realised outcome.

Always also "main_mean": the main network's own MEAN kick forced at the
takeover (like the specialists; main_kick plays its sampled kick).
``--student CKPT`` (e.g. a selector refit): adds "student_kick", that
network's mean kick from the same takeover state (the prefix and the rest of
the trial are still the frozen main network's), and reports it against the
selector per case (by the specialist the selector picked): the refit's
end-to-end check that the main network kicks as well as the best specialist.

    python -m footballcoach.ai.scripts.eval_selector --specialists checkpoints/specialists_run9/iter70.pt \
        --checkpoint checkpoints/phase2_run111/checkpoint16.pt --seeds 1000 --out results.json
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

ARMS_EVAL = ("selector", "shooter", "passer", "wildcard", "main_kick")


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")


def main(argv=None) -> None:
    import torch
    from footballcoach.ai.config import load_ai_config
    from footballcoach.ai.specialists import RUN_ARMS, SPECIALISTS
    from footballcoach.ai.specialists.worker import Collector

    ap = argparse.ArgumentParser()
    ap.add_argument("--specialists", required=True, help="a specialists iterN.pt")
    ap.add_argument("--checkpoint", required=True, help="the frozen main checkpoint")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--seed-base", type=int, default=910000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default=None, help="a main-network checkpoint whose mean kick is the student_kick arm")
    args = ap.parse_args(argv)

    ck = torch.load(args.specialists, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("config") or load_ai_config()["specialists"])
    c = Collector(args.checkpoint, cfg, seed=0)
    c.load(ck["policies"])
    from footballcoach.ai.specialists.policy import build_specialists
    # Kick-only (no run) policies on an untouched network (own trainer): its own mean kick.
    c.policies["main_mean"] = build_specialists(args.checkpoint, cfg, ["main_mean"])[1]["main_mean"]
    arms_eval = ARMS_EVAL + ("main_mean",)
    if args.student:
        # keep_kick_modes: a kick-modes student plays its routed mode's kick, not its stale single head.
        c.policies["student_kick"] = build_specialists(args.student, cfg, ["student_kick"],
                                                       keep_kick_modes=True)[1]["student_kick"]
        arms_eval += ("student_kick",)
    print(f"specialists {args.specialists} (iteration {ck['iteration']}), {args.seeds} seeds", flush=True)

    rows = []
    t0 = time.time()
    for i in range(args.seeds):
        seed = args.seed_base + i
        row = {"seed": seed}
        for arm in arms_eval:
            if arm in RUN_ARMS and row.get("n_attackers", 2) < 2:
                continue
            r = c._play(arm, seed=seed, rng=random.Random(seed * 7919 + 1), deterministic=True)
            if r is None:
                break
            row["n_attackers"] = r["n_attackers"]
            row[arm] = {"goal": bool(r["goal"]), "true_reward": float(r["true_reward"]), "event": r["event"],
                        "obs": float(np.asarray(r["kicker_obs"]["self_feat"]).sum())}
            if arm == "selector":
                row["selected"] = r["selected"]
                row["scores"] = r["selector_scores"]
        if "selector" in row:
            hashes = {row[a]["obs"] for a in arms_eval if a in row}
            row["paired"] = len(hashes) == 1
            rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{args.seeds} seeds, {len(rows)} with a takeover, {time.time() - t0:.0f}s", flush=True)

    out = {"student": args.student, "specialists": args.specialists, "iteration": int(ck["iteration"]), "seeds": args.seeds, "rows": rows}
    json.dump(out, open(args.out, "w"))

    rows = [r for r in rows if r["paired"]]
    print(f"\n{len(rows)} paired takeover states")
    for label, sub in (("two attackers", [r for r in rows if r["n_attackers"] == 2]),
                       ("one attacker", [r for r in rows if r["n_attackers"] == 1])):
        if not sub:
            continue
        arms = [a for a in arms_eval if all(a in r for r in sub)]
        print(f"\n== {label}: {len(sub)} states ==")
        base_g = np.array([r["main_kick"]["goal"] for r in sub], dtype=float)
        base_r = np.array([r["main_kick"]["true_reward"] for r in sub])
        for a in arms:
            g = np.array([r[a]["goal"] for r in sub], dtype=float)
            tr = np.array([r[a]["true_reward"] for r in sub])
            dg, eg = _paired(g, base_g)
            dr, er = _paired(tr, base_r)
            print(f"  {a:10s} goal {100 * g.mean():5.1f}%  reward {tr.mean():+.3f}   vs main_kick: goal {100 * dg:+5.1f} "
                  f"+- {100 * eg:4.1f} pts, reward {dr:+.3f} +- {er:.3f}")
        specs = [a for a in SPECIALISTS if a in arms]
        best = np.array([max(r[a]["true_reward"] for a in specs) for r in sub])
        print(f"  hindsight best of {specs} (optimistic upper bound): reward {best.mean():+.3f}, "
              f"goal {100 * np.mean([any(r[a]['goal'] for a in specs) for r in sub]):.1f}%")
        sel = collections_counter(r["selected"] for r in sub)
        print("  selected:", {k: f"{100 * v / len(sub):.0f}%" for k, v in sel.most_common()})
        for a in specs:
            pred = np.array([r["scores"][a] for r in sub])
            real = np.array([r[a]["true_reward"] for r in sub])
            corr = float(np.corrcoef(pred, real)[0, 1]) if pred.std() > 0 and real.std() > 0 else float("nan")
            print(f"  {a:10s} outcome head: corr(predicted, realised) {corr:+.2f}, mean predicted {pred.mean():+.2f} "
                  f"vs realised {real.mean():+.2f}")
        for cand in ("student_kick", "main_mean"):
            if cand not in arms:
                continue
            print(f"  {cand} vs selector, per case (the specialist the selector picked):")
            for case in ["all"] + sorted(set(r["selected"] for r in sub)):
                cs = sub if case == "all" else [r for r in sub if r["selected"] == case]
                g = np.array([r[cand]["goal"] for r in cs], dtype=float)
                gs = np.array([r["selector"]["goal"] for r in cs], dtype=float)
                tr = np.array([r[cand]["true_reward"] for r in cs])
                ts = np.array([r["selector"]["true_reward"] for r in cs])
                dg, eg = _paired(g, gs)
                dr, er = _paired(tr, ts)
                print(f"    {case:9s} n={len(cs):4d}  {cand} goal {100 * g.mean():5.1f}% vs selector {100 * gs.mean():5.1f}%: "
                      f"{100 * dg:+5.1f} +- {100 * eg:4.1f} pts, reward {dr:+.3f} +- {er:.3f}")


def collections_counter(it):
    import collections
    return collections.Counter(it)


if __name__ == "__main__":
    main()
