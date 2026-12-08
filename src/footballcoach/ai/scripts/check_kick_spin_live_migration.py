"""Check that loading a checkpoint with ``ppo.kick_spin_live`` on changes
nothing but the (zero-initialised) spin head (agent_plans/pre_2v2_plan.md
section 5).

Runs itself twice in subprocesses -- once with the live ai_config.json
(``kick_spin_live`` false: the frozen legacy head) and once with a copy where
it is true (``FOOTBALLCOACH_AI_CONFIG_PATH``) -- on the same real phase-1 and
phase-2 observations, then compares every head's deterministic output, the
value and the deterministic actions. The spin head's raw mean must be exactly
zero and the applied deterministic spin a zero vector.

usage: python -m footballcoach.ai.scripts.check_kick_spin_live_migration CKPT [--episodes N]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _collect_and_score(ckpt: str, episodes: int, out_path: str) -> None:
    import random

    import torch

    from footballcoach.ai.curriculum.envs import build_env, build_role_env
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.distill_pretrain import _student_forward
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    torch.set_num_threads(2)
    tr = PPOTrainer.load_for_inference(ckpt)
    live = not tr._kick_spin_frozen

    def rows_from(env_builder, n, seed0):
        out = []
        for k in range(n):
            env = env_builder()
            env.sample_action_fn = lambda o, **kw: tr._sample_action(o, deterministic=True)
            env.rng = random.Random(k)
            env.reset(seed=seed0 + k)
            done = False
            while not done:
                _, _, done, _ = env.step()
                for t in [env.last_trainee_transition] + list(getattr(env, "last_secondary_results", [])):
                    if t is not None and t.get("obs") is not None:
                        out.append(t["obs"])
        return out

    ctrl = {"attacker": "neural", "defender": "neural", "goalkeeper": "neural"}

    def p2():
        e = build_role_env(PHASES_BY_ID[2], controller_weights={r: {c: 1} for r, c in ctrl.items()})
        e.controller_overrides = ctrl
        e.scenario_kwargs = {**e.scenario_kwargs, "no_keeper_prob": 0.0}
        return e

    rows = rows_from(p2, episodes, 7000) + rows_from(lambda: build_env(PHASES_BY_ID[1]), episodes, 8000)
    obs = {k: torch.as_tensor(np.stack([np.asarray(r[k]) for r in rows])) for k in rows[0]}
    res: dict = {"live": live, "n_rows": len(rows)}
    with torch.no_grad():
        d, e = _student_forward(tr, obs)
        for name, src in (("d", d), ("e", e)):
            for field in getattr(src, "__dataclass_fields__", {}):
                v = getattr(src, field)
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    res[f"{name}.{field}"] = v.float().numpy()
    acts = []
    for k in range(min(400, len(rows))):
        o = {kk: v[k] for kk, v in obs.items()}
        a = tr._sample_action(o, deterministic=True)
        acts.append(a[4])
    res["act_keys"] = sorted(acts[0].keys())
    for key in res["act_keys"]:
        try:
            res[f"act.{key}"] = np.stack([np.asarray(x[key], dtype=np.float64) for x in acts])
        except (TypeError, ValueError):
            pass
    np.savez(out_path, **{k: (np.asarray(v) if not isinstance(v, (bool, int, list)) else np.asarray(v, dtype=object))
                          for k, v in res.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--_score", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._score:
        _collect_and_score(args.ckpt, args.episodes, args._score)
        return

    from footballcoach.ai.config import config_path

    tmp = Path(tempfile.mkdtemp(prefix="spin_live_check_"))
    cfg = json.loads(config_path().read_text(encoding="utf-8"))
    cfg["ppo"]["kick_spin_live"] = True
    live_cfg = tmp / "ai_config_live.json"
    live_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    outs = {}
    for tag, env_extra in (("frozen", {}), ("live", {"FOOTBALLCOACH_AI_CONFIG_PATH": str(live_cfg)})):
        out = tmp / f"{tag}.npz"
        env = {**os.environ, **env_extra}
        subprocess.run([sys.executable, "-m", "footballcoach.ai.scripts.check_kick_spin_live_migration",
                        args.ckpt, "--episodes", str(args.episodes), "--_score", str(out)], check=True, env=env)
        outs[tag] = np.load(out, allow_pickle=True)
    f, l = outs["frozen"], outs["live"]
    print(f"rows: {int(f['n_rows'])}; frozen run live={bool(f['live'])}, live run live={bool(l['live'])}")
    worst = 0.0
    for k in sorted(set(f.files) & set(l.files)):
        if k in ("live", "n_rows", "act_keys") or "kick_spin" in k:
            continue
        a, b = f[k], l[k]
        if a.dtype == object or a.shape != b.shape:
            print(f"  {k}: shape {a.shape} vs {b.shape} (skipped)")
            continue
        diff = float(np.abs(a - b).max()) if a.size else 0.0
        worst = max(worst, diff)
        if diff > 0:
            print(f"  {k}: max |diff| {diff:.3g}")
    spin = [k for k in l.files if "kick_spin" in k]
    for k in spin:
        print(f"  live {k}: shape {l[k].shape}, max |value| {float(np.abs(l[k]).max()) if l[k].size else 0.0:.3g}")
    print(f"WORST non-spin difference: {worst:.3g}")


if __name__ == "__main__":
    main()
