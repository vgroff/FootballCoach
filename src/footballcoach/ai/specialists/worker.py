"""Collection / evaluation for the specialists, in-process or in a worker
process (scripts/train_specialists.py). Each worker builds its own CPU copies
from the main checkpoint (the frozen main network + one execution network per
specialist) and receives the specialists' current weights every iteration."""
from __future__ import annotations

import hashlib
import random
import time
from typing import Optional

from footballcoach.ai.specialists import RUN_ARMS, SPECIALISTS


class Collector:
    def __init__(self, checkpoint: str, cfg: dict, seed: Optional[int] = None):
        import torch
        torch.set_num_threads(1)
        import logging
        logging.getLogger("footballcoach.ai.env.scenario_env").setLevel(logging.ERROR)
        from footballcoach.ai.curriculum.envs import build_role_env
        from footballcoach.ai.curriculum.phases import PHASE_2_1V2
        from footballcoach.ai.specialists.policy import build_specialists

        self.cfg = cfg
        self.trainer, self.policies = build_specialists(checkpoint, cfg, SPECIALISTS, device="cpu")
        self.env = build_role_env(PHASE_2_1V2)
        self.rng = random.Random(seed)
        if seed is not None:
            self.env.rng.seed(seed)
            torch.manual_seed(seed)

    def load(self, states: dict) -> None:
        for name, st in states.items():
            self.policies[name].load_state(st)

    def _play(self, arm: str, *, seed: Optional[int] = None, rng: Optional[random.Random] = None,
              deterministic: bool = False):
        from footballcoach.ai.specialists.episode import run_episode

        def choose(n_attackers: int):
            return None if (arm in RUN_ARMS and n_attackers < 2) else arm

        return run_episode(self.env, self.trainer._sample_action, self.policies, choose, self.cfg,
                           rng=rng or self.rng, seed=seed, deterministic=deterministic)

    def collect(self, quotas: dict) -> tuple[list, dict]:
        """Play until every arm has its quota of records (sampled actions)."""
        t0 = time.time()
        todo = [arm for arm, n in quotas.items() for _ in range(int(n))]
        self.rng.shuffle(todo)
        out, discarded, episodes = [], 0, 0
        for arm in todo:
            while True:
                episodes += 1
                rec = self._play(arm)
                if rec is not None:
                    out.append(rec)
                    break
                discarded += 1
        return out, {"episodes": episodes, "discarded": discarded, "seconds": time.time() - t0}

    def evaluate(self, seeds: list, arms: list) -> list:
        """Paired eval: for each seed, every arm from the same takeover state
        (seeded trial, torch and env rngs, takeover draws), specialists at
        their mean action. Obs are reduced to a hash (pairing check)."""
        rows = []
        for seed in seeds:
            for arm in arms:
                rec = self._play(arm, seed=seed, rng=random.Random(seed * 7919 + 1), deterministic=True)
                if rec is None:
                    if arm not in RUN_ARMS:
                        # Identical up to the takeover for every arm: a
                        # non-run arm without a takeover means none of them
                        # gets one (run arms are None with one attacker).
                        break
                    continue
                h = hashlib.sha1(rec["kicker_obs"]["self_feat"].tobytes()).hexdigest()[:16]
                rows.append({"seed": seed, "arm": arm, "obs_hash": h,
                             **{k: rec[k] for k in ("goal", "true_reward", "event", "teammate_touched", "kicked",
                                                    "n_attackers", "outcome", "shooter_reward", "passer_reward",
                                                    "pass_result")}})
        return rows


def worker_main(conn, checkpoint: str, cfg: dict, seed: int) -> None:
    """Process entry: build a Collector, then serve commands until "stop"."""
    try:
        col = Collector(checkpoint, cfg, seed)
        conn.send(("ready", None))
    except Exception as e:  # report and exit; the learner raises
        import traceback
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        cmd = msg[0]
        try:
            if cmd == "stop":
                return
            if cmd == "collect":
                _, states, quotas = msg
                col.load(states)
                conn.send(("records", col.collect(quotas)))
            elif cmd == "eval":
                _, states, seeds, arms = msg
                col.load(states)
                conn.send(("eval", col.evaluate(seeds, arms)))
            else:
                conn.send(("error", f"unknown command {cmd!r}"))
        except Exception:
            import traceback
            conn.send(("error", traceback.format_exc()))
