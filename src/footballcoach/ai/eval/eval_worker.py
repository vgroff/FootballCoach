"""Persistent subprocess worker pool for parallel seeded evaluation during
PPO training (see ai/ppo/ppo_trainer.py's ``_train_parallel()``).

``run_seeded_evaluation_parallel()`` in seeded_eval.py spawns a fresh
``multiprocessing.Pool`` -- and therefore pays a full torch/footballcoach
re-import in every worker, ~4-8s each on this project's dev machine -- on
EVERY call. That's fine for a one-off caller (evaluate.py CLI, a single ad
hoc eval), but periodic eval during training calls it every rollout cycle
(every ~1-2 minutes over a multi-hour run), so the same import tax gets
paid hundreds of times over one run for no reason. These workers are
spawned ONCE at the start of ``_train_parallel()`` and stay alive for the
whole run instead, mirroring ``ai/ppo/rollout_worker.py``'s persistent
``Process`` + ``Pipe`` pattern exactly (that module already proves this
pattern out for rollout collection) -- only the current policy weights get
pushed to already-running workers each cycle, via ``set_weights``.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("footballcoach.ai.eval.eval_worker")


def _eval_worker_main(conn, separate_value_net: bool, worker_torch_threads: int = 1) -> None:
    """Entry point run inside each persistent eval worker process. Must
    stay picklable/top-level (mirrors rollout_worker.py's _worker_main)."""
    # Must happen BEFORE numpy/torch are first imported in this fresh
    # spawned process -- see rollout_worker.py's _worker_main for the full
    # explanation (OpenBLAS oversubscription otherwise).
    import os
    _t = str(max(1, worker_torch_threads))
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = _t

    import torch

    from footballcoach.ai.eval.seeded_eval import run_seeded_evaluation, run_seeded_evaluation_batched
    from footballcoach.ai.ppo.trainer_eval import _build_eval_env_factory, rebuild_inference_trainer

    torch.set_num_threads(max(1, worker_torch_threads))

    trainer = None  # rebuilt on the first set_weights message
    ref_trainer = None  # cross-checkpoint evals' reference network (set_ref_weights)
    while True:
        msg = conn.recv()
        cmd = msg["cmd"]
        if cmd == "close":
            return
        elif cmd == "set_weights":
            trainer = rebuild_inference_trainer(
                msg["decision_net"], msg["execution_net"], separate_value_net, msg["value_net"],
            )
            conn.send({"ok": True})
        elif cmd == "set_ref_weights":
            ref_trainer = rebuild_inference_trainer(
                msg["decision_net"], msg["execution_net"], separate_value_net, msg["value_net"],
            )
            conn.send({"ok": True})
        elif cmd == "eval":
            assert trainer is not None, "eval requested before any set_weights"
            env_factory = _build_eval_env_factory(msg["use_rules_ai"], msg["max_episode_s"])
            if msg.get("batched", False):
                # Rules/immobile opponents only here -- no neural decision to
                # batch on the opponent side (see
                # _secondary_neural_candidates' duck-typed skip), so
                # secondary_trainer stays unset.
                result = run_seeded_evaluation_batched(
                    env_factory, trainer, msg["seeds"], msg["repeats_per_seed"],
                    msg.get("win_outcome", "box_possession"),
                    swap_sides=msg.get("swap_sides", False),
                    envs_per_process=msg.get("envs_per_process", 8),
                )
            else:
                result = run_seeded_evaluation(
                    env_factory, trainer._sample_action, msg["seeds"], msg["repeats_per_seed"],
                    msg.get("win_outcome", "box_possession"),
                    swap_sides=msg.get("swap_sides", False),
                )
            conn.send(result)
        elif cmd == "role_eval":
            # Generic over role-based phases (ai/eval/role_phase_eval.py); a
            # rules-only spec needs no weights.
            from footballcoach.ai.curriculum.phases import PHASES_BY_ID
            from footballcoach.ai.eval.role_phase_eval import run_role_phase_eval
            ref_roles = msg.get("ref_roles") or []
            assert not ref_roles or ref_trainer is not None, "ref_roles eval before any set_ref_weights"
            conn.send(run_role_phase_eval(
                PHASES_BY_ID[msg["phase_id"]], msg["spec"],
                trainer._sample_action if trainer is not None else None,
                seeds=msg["seeds"], repeats_per_seed=msg["repeats_per_seed"],
                sample_action_fn_by_role={r: ref_trainer._sample_action for r in ref_roles},
            ))
        else:
            raise ValueError(f"unknown eval worker command: {cmd!r}")


@dataclass
class EvalWorkerHandle:
    process: mp.Process
    conn: object
    worker_idx: int

    def set_weights(self, decision_state: dict, execution_state: dict, value_state: Optional[dict]) -> None:
        self.conn.send({
            "cmd": "set_weights",
            "decision_net": decision_state,
            "execution_net": execution_state,
            "value_net": value_state,
        })
        self.conn.recv()  # block until applied, keeps weight sync deterministic

    def eval(self, seed_chunk: list[int], repeats_per_seed: int, use_rules_ai: bool,
             max_episode_s: float, win_outcome: str = "box_possession",
             swap_sides: bool = False, batched: bool = False, envs_per_process: int = 8) -> None:
        """Fire-and-forget: dispatch the eval, collect the result separately
        via recv_result() once ALL workers have been dispatched (lets
        workers run in parallel instead of one at a time). ``batched``/
        ``envs_per_process``: see ai_config.json eval.batched_eval --
        routes this worker's episodes through
        seeded_eval.run_seeded_evaluation_batched instead of
        run_seeded_evaluation."""
        self.conn.send({
            "cmd": "eval",
            "seeds": seed_chunk,
            "repeats_per_seed": repeats_per_seed,
            "use_rules_ai": use_rules_ai,
            "max_episode_s": max_episode_s,
            "win_outcome": win_outcome,
            "swap_sides": swap_sides,
            "batched": batched,
            "envs_per_process": envs_per_process,
        })

    def role_eval(self, phase_id: int, spec: dict, seed_chunk: list[int], repeats_per_seed: int,
                  ref_roles=None) -> None:
        """Fire-and-forget, like eval(): one role-based phase eval spec over
        this worker's seeds (ai/eval/role_phase_eval.py). ``ref_roles`` play
        with the reference network from ``set_ref_weights``."""
        self.conn.send({"cmd": "role_eval", "phase_id": phase_id, "spec": spec,
                        "seeds": seed_chunk, "repeats_per_seed": repeats_per_seed,
                        "ref_roles": list(ref_roles or [])})

    def set_ref_weights(self, decision_state: dict, execution_state: dict, value_state: Optional[dict]) -> None:
        """The reference network for cross-checkpoint role evals (blocks
        until the worker has rebuilt it)."""
        self.conn.send({"cmd": "set_ref_weights", "decision_net": decision_state,
                        "execution_net": execution_state, "value_net": value_state})
        self.conn.recv()

    def recv_result(self):
        return self.conn.recv()

    def close(self) -> None:
        try:
            self.conn.send({"cmd": "close"})
        except (BrokenPipeError, OSError):
            pass
        self.process.join(timeout=5.0)
        if self.process.is_alive():
            self.process.terminate()


def spawn_eval_workers(
    n_workers: int, separate_value_net: bool = False, worker_torch_threads: int = 1,
) -> list[EvalWorkerHandle]:
    """Spawn ``n_workers`` persistent eval worker processes. Call once per
    training run (see ``_train_parallel()``); reuse the returned handles for
    every periodic eval via ``set_weights`` + ``eval`` instead of spawning a
    fresh Pool each time."""
    ctx = mp.get_context("spawn")
    handles: list[EvalWorkerHandle] = []
    for i in range(n_workers):
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_eval_worker_main,
            args=(child_conn, separate_value_net, worker_torch_threads),
            daemon=True,
        )
        proc.start()
        handles.append(EvalWorkerHandle(process=proc, conn=parent_conn, worker_idx=i))
    return handles


def close_eval_workers(handles: list[EvalWorkerHandle]) -> None:
    for h in handles:
        h.close()
