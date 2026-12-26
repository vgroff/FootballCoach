"""CLI entry point for PPO training.

Usage:
    uv run python -m footballcoach.ai.scripts.train --phase 1
    uv run python -m footballcoach.ai.scripts.train --phase 2 --total-steps 500000
    uv run python -m footballcoach.ai.scripts.train --phase 1 --checkpoint path/to/ckpt.pt

See ai_design_doc.md section 5 for the two MVP experiments.
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("footballcoach.ai.train")


def _rules_1v1_build(*args, **kwargs):
    """Module-level (picklable) scenario builder for pre-PPO rules-based eval --
    parallel eval workers pickle this via ScenarioDefinition.build, so it can't
    be a closure defined inside main()."""
    from footballcoach.rules_ai import Phase1RulesAI
    from footballcoach.ui.scenarios import build_1v1_scenario

    match = build_1v1_scenario(*args, **kwargs)
    opp = match.player_by_id("opponent")
    opp.ai = Phase1RulesAI()
    match._opponent_use_rules_ai = True
    match._opponent_is_immobile = False
    return match


def _rules_vs_rules_1v1_build(*args, **kwargs):
    """Module-level (picklable) scenario builder for the pre-training reward
    diagnostic -- rules AI on BOTH sides (see main())."""
    from footballcoach.rules_ai import Phase1RulesAI
    from footballcoach.ui.scenarios import build_1v1_scenario

    match = build_1v1_scenario(*args, **kwargs)
    for p in match.players:
        p.ai = Phase1RulesAI()
    match._opponent_use_rules_ai = True
    match._opponent_is_immobile = False
    return match


def _immobile_1v1_build(*args, **kwargs):
    """Module-level (picklable) scenario builder for pre-PPO immobile-opponent eval."""
    from footballcoach.orders import JogOrder
    from footballcoach.ui.scenarios import build_1v1_scenario

    match = build_1v1_scenario(*args, **kwargs)
    opp = match.player_by_id("opponent")
    # ai stays None (Phase1RulesAI.decide() and others key off `opponent.ai
    # is None` as their "can this opponent ever move/contest" signal) --
    # but current_order is set directly so the opponent still moves like a
    # real player instead of Match._apply_movement's "no order this tick"
    # branch, which now RAISES rather than silently coasting.
    opp.ai = None
    opp.current_order = JogOrder(direction=opp.velocity)
    match._opponent_use_rules_ai = False
    match._opponent_is_immobile = True
    return match


def _neural_1v1_build(*args, **kwargs):
    """Module-level (picklable) scenario builder for pre-PPO self-play eval."""
    from footballcoach.ui.scenarios import build_1v1_scenario

    match = build_1v1_scenario(*args, **kwargs)
    opp = match.player_by_id("opponent")
    opp.ai = None
    match._opponent_use_rules_ai = False
    match._opponent_is_immobile = False
    return match


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the football AI with PPO")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3, 4],
                        help="Curriculum phase to train (default: 1)")
    parser.add_argument("--phase-mix", type=str, default=None,
                        help="Train several phases in one run, e.g. '1:3,2:1' (weights are shares of "
                             "rollout env slots; see ai/curriculum/mix.py). Must include --phase, which "
                             "still drives pre-training, the PPG value refit and the periodic evals. "
                             "Default: ai_config.json curriculum.training_phase_mix if set, else --phase "
                             "alone. Needs ppo.batched_rollout.")
    parser.add_argument("--copy-task-id", default=None, metavar="SRC:DST",
                        help="Once, when starting a new phase from a checkpoint trained with task ids: copy phase "
                             "SRC's task-id input column into phase DST's on every network (e.g. 2:3), so phase DST "
                             "starts out playing as phase SRC does (ai/ppo/new_phase_inputs.copy_task_id_column). "
                             "Not when resuming.")
    parser.add_argument("--init-new-phase-inputs", action="store_true",
                        help="Once, when starting from a checkpoint trained without task ids in its rows (every "
                             "checkpoint before 2026-11-16) or before adding a phase: zero the task-id input "
                             "columns of every phase this run trains (--phase, or the whole phase mix), and the "
                             "is_goalkeeper column if a phase has a goalkeeper role, so the checkpoint plays exactly "
                             "as before while those inputs can still learn (see ai/ppo/new_phase_inputs.py); "
                             "training refuses such a checkpoint otherwise. Not when resuming.")
    parser.add_argument("--remap-time-input", action="store_true",
                        help="Once, when starting from a checkpoint trained on the old time-remaining input "
                             "(every checkpoint before 2026-11-16): fold ai_config observation.legacy_time_remap "
                             "into its weights so it plays as closely as possible to before on the true input "
                             "(ai/ppo/time_input_remap.py); training refuses such a checkpoint otherwise. "
                             "scripts/migrate_checkpoint_inputs.py does this (and the task-id init) into a new "
                             "file instead. Not when resuming.")
    parser.add_argument("--total-steps", type=int, default=500_000,
                        help="PPO decision-steps to train for, excluding pre-training (default: 500000)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a checkpoint .pt file to resume from")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory to save training checkpoints (default: auto-generated as checkpoints/phase{N}_run{next}/)")
    parser.add_argument("--device", type=str, default=None,
                        help="PyTorch device. Default: auto-detect -- 'cuda' if a GPU is "
                             "available, else 'cpu'. Pass explicitly (e.g. --device cpu) to "
                             "override the auto-detection.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--bc-pretrain-steps", type=int, default=None,
                        help=(
                            "Supervised BC pre-training steps before PPO starts. "
                            "Overrides bc.pretrain_steps in ai_config.json when set. "
                            "Set to 0 to disable pre-training entirely."
                        ))
    parser.add_argument("--no-bc-aux", action="store_true",
                        help="Disable BC auxiliary loss during PPO (ignores ai_config.json bc.aux_coeff).")
    parser.add_argument("--experiment-separate-value-net", action="store_true",
                        help=(
                            "EXPERIMENTAL: alongside the normal shared-trunk value_head training in "
                            "pretrain_value() (the --bc-dataset=None fallback path only), also train a "
                            "second, fully independent ExecutionNetwork (fresh init, fully unfrozen) on "
                            "the exact same rollout data/returns, and log a side-by-side val_rmse "
                            "comparison each epoch. Purely diagnostic -- the second network is discarded "
                            "and has no effect on the real value_head or subsequent PPO training."
                        ))
    parser.add_argument("--separate-value-net", action="store_true",
                        help=(
                            "Use a permanent, fully independent ExecutionNetwork as the sole critic "
                            "for the ENTIRE training run (BC pre-training, value warm-up, and PPO), "
                            "instead of the default shared-trunk value_head. Unlike "
                            "--experiment-separate-value-net (a throwaway diagnostic comparison), this "
                            "is a real architecture switch: the dedicated critic never receives BC "
                            "gradients (execution_net's own value_head/value_ai_type_channel are frozen "
                            "and unused), so it is free to learn its own features purely for value "
                            "prediction rather than reading through a BC-primed policy trunk. Persisted "
                            "in checkpoints under 'value_net'/'value_net_optimizer'; "
                            "PPOTrainer.load_for_inference() auto-detects this from the checkpoint, so "
                            "no flag is needed when evaluating/running a checkpoint trained with this on."
                        ))
    parser.add_argument("--share-value-grad-with-decision", action="store_true",
                        help=(
                            "Only meaningful with --separate-value-net. By default, self.value_net's "
                            "critic gradient never reaches decision_net (d_heads is detached before "
                            "feeding value_net) -- this opts back into a controlled, decision_value_coef"
                            "-scaled version of that gradient during the main PPO update loop (does NOT "
                            "affect pretrain_value(), Phase 1's online-BC value fallback, or the "
                            "value-only continuation, which keep the fully-detached behaviour either "
                            "because decision_net's forward there is already under torch.no_grad(), or "
                            "because their optimizer/backward timing isn't safe to merge -- see "
                            "ai_trainer_knowledge.md 'Separate value network'). execution_net's own trunk "
                            "is never affected either way -- value_net has zero weight sharing with it "
                            "regardless of this flag."
                        ))
    parser.add_argument("--decision-value-coef", type=float, default=None,
                        help=(
                            "Scales the slice of --share-value-grad-with-decision's leaked gradient that "
                            "reaches decision_net specifically (default: ppo.decision_value_coef in "
                            "ai_config.json). Deliberately separate from vf_coef, which keeps scaling "
                            "value_loss's contribution to value_net's own trunk unchanged -- this knob "
                            "only tunes how much of that additionally reaches decision_net. No effect "
                            "without --share-value-grad-with-decision."
                        ))
    parser.add_argument("--bc-dataset", type=str, default=None,
                        help=(
                            "Path to a directory of .npz demonstration files for offline BC "
                            "pre-training. When provided, pre-training uses the dataset instead "
                            "of online env collection. Use record_demonstrations.py to create one."
                        ))
    parser.add_argument("--bc-pretrain-epochs", type=int, default=None,
                        help="Epochs over dataset for offline BC pre-training (default: bc.bc_pretrain_epochs in ai_config.json).")
    parser.add_argument("--bc-pretrain-batch-size", type=int, default=None,
                        help="Minibatch size for offline BC pre-training (default: bc.bc_pretrain_batch_size in ai_config.json).")
    parser.add_argument("--dagger-iterations", type=int, default=None,
                        help="Enable production DAgger after Phase 1 BC pretrain: alternate "
                             "full-dataset BC training with closed-loop policy rollouts, "
                             "aggregating visited states labelled by phase1_labels(). "
                             "Overrides bc.dagger_iterations in ai_config.json. Default: 0 "
                             "(disabled) unless set in config.")
    parser.add_argument("--dagger-bc-epochs-per-iter", type=int, default=None,
                        help="Full-dataset BC epochs per DAgger iteration (default: "
                             "bc.dagger_bc_epochs_per_iter in ai_config.json).")
    parser.add_argument("--dagger-buffer-max-size", type=int, default=None,
                        help="Cap on the aggregated on-policy DAgger buffer, uniform-random "
                             "eviction past this size (default: bc.dagger_buffer_max_size).")
    parser.add_argument("--dagger-max-replay-steps", type=int, default=None,
                        help="Safety cap on env ticks per DAgger closed-loop rollout "
                             "(default: bc.dagger_max_replay_steps).")
    parser.add_argument("--dagger-episodes-per-iteration", type=int, default=None,
                        help="Number of independent random-episode rollouts collected per DAgger "
                             "iteration, before the next BC-training step (default: "
                             "bc.dagger_episodes_per_iteration, normally 1).")
    parser.add_argument("--dagger-n-workers", type=int, default=None,
                        help="Collect each DAgger iteration's rollouts across this many "
                             "subprocesses in parallel (default: bc.dagger_n_workers, normally "
                             "1 = sequential). Rollout collection (real env physics ticks) is "
                             "the slowest part of each DAgger iteration, so this is usually "
                             "where parallelism matters most.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug-level logs (per-minibatch details, per-head diagnostics).")
    parser.add_argument("--from-pretrained", type=str, default=None, metavar="PATH",
                        help=(
                            "Load a pre-trained checkpoint and skip all BC/value pre-training. "
                            "If PATH is a directory, checkpoint_pretrained.pt inside it is used "
                            "automatically. Useful for iterating on PPO hyperparameters without "
                            "re-running the expensive BC pre-training stage."
                        ))
    parser.add_argument("--pretrain-from-checkpoint", type=str, default=None, metavar="PATH",
                        help=(
                            "Load weights from a checkpoint then still run the full BC/value "
                            "pre-training loop. Unlike --checkpoint (which skips pre-training), "
                            "this lets you re-pretrain an existing policy with new config or demos."
                        ))
    parser.add_argument("--ppg-refit-only", action="store_true",
                        help=(
                            "After all normal checkpoint loading/pre-training above, run "
                            "PPOTrainer.ppg_value_refit() once (see ai_config.json's bc.ppg_* "
                            "comments) and save checkpoint_pretrained.pt, then exit WITHOUT "
                            "running the full PPO training loop. Use this to re-fit the value "
                            "function against an existing 'decent' checkpoint (e.g. --checkpoint/"
                            "--from-pretrained/--latest) with full trunk gradient flow, protected "
                            "by a KL-anchor penalty, without risking policy damage. A no-op (with "
                            "a warning) if --separate-value-net is set."
                        ))
    parser.add_argument("--distill-pretrain-only", action="store_true",
                        help=(
                            "After checkpoint loading, run the multi-teacher distillation pretraining "
                            "(ai/ppo/distill_pretrain.py, ai_config.json distill_pretrain: one frozen "
                            "teacher per phase, KL on student-driven rollouts over the phase mix, "
                            "task-id-swapped counterfactual copies, Monte Carlo value fit), save "
                            "checkpoint_pretrained.pt after every cycle, then exit without PPO."
                        ))
    parser.add_argument("--ppg-num-rollouts", type=int, default=None,
                        help="--ppg-refit-only: override bc.ppg_num_rollouts (collect+fit cycles in the call).")
    parser.add_argument("--consistency-refit-only", action="store_true",
                        help=(
                            "After checkpoint loading (and any --reset-bernoullis/--bernoulli-scale-* "
                            "reset, applied to the STUDENT), run PPOTrainer.consistency_refit() once "
                            "and save checkpoint_consistency.pt, then exit WITHOUT running PPO. Requires "
                            "--checkpoint, which is also loaded, un-reset, as the frozen TEACHER. The "
                            "student is trained with a per-head KL so that a state and its y-mirror "
                            "(observer at y >= 0 is the primary orientation) give the same answer; see "
                            "ai_config.json's bc.consistency_* comments."
                        ))
    parser.add_argument("--consistency-teacher", type=str, default=None, metavar="CKPT",
                        help="--consistency-refit-only: checkpoint to use as the frozen teacher "
                             "(default: --checkpoint). Lets a run continue refining an already-refit "
                             "student (--checkpoint) against the original teacher.")
    parser.add_argument("--consistency-lr", type=float, default=None, help="Override bc.consistency_lr.")
    parser.add_argument("--consistency-batch-size", type=int, default=None,
                        help="Override the consistency refit minibatch size (default: bc.value_pretrain_batch_size).")
    parser.add_argument("--consistency-epochs", type=int, default=None, help="Override bc.consistency_epochs.")
    parser.add_argument("--consistency-num-rollouts", type=int, default=None, help="Override bc.consistency_num_rollouts.")
    parser.add_argument("--pre-ppo-eval-trials", type=int, default=None,
                        help="Number of distinct eval seeds for ALL pre-PPO evals run after "
                             "pre-training, before PPO starts -- vs rules-based AI, vs immobile, "
                             "self-play, and the rules-vs-rules baseline (default: ai_config.json "
                             "eval.eval_n_seeds; each seed is repeated eval.eval_repeats_per_seed "
                             "times). Set to 0 to skip all four entirely.")
    parser.add_argument("--no-head-freeze", action="store_true",
                        help="Skip frozen_heads from the curriculum phase definition — all "
                             "decision-network heads are trained during PPO. Default: the "
                             "phase's frozen_heads list is applied before PPO starts.")
    parser.add_argument("--latest", action="store_true",
                        help="Resume from the most recent checkpoint across all phase{N}_run* "
                             "dirs. Equivalent to --checkpoint <latest.pt>: skips pretraining "
                             "and continues the step counter. Errors if no checkpoints exist.")
    parser.add_argument("--latest-pretrain", action="store_true",
                        help="Load the most recent checkpoint then still run the full BC/value "
                             "pre-training loop (equivalent to combining --latest resolution "
                             "with --pretrain-from-checkpoint). Resets the step counter. "
                             "Requires --bc-dataset for combined pre-training.")
    parser.add_argument("--reset-dir-log-std", action="store_true",
                        help="Reset move_dir_log_kappa/kick_dir_log_kappa/kick_dir_z_log_std to "
                             "ppo.dir_log_kappa_init/kick_dir_log_kappa_init/kick_dir_z_log_std_init "
                             "from ai_config.json after loading any checkpoint (--checkpoint, "
                             "--pretrain-from-checkpoint, --from-pretrained, --latest[-pretrain]). "
                             "Useful when a loaded policy's log_kappa has drifted/collapsed and is "
                             "causing move_dir KL to dominate early-stop.")
    parser.add_argument("--reset-kick-power-log-std", action="store_true",
                        help="Reset kick_power_log_std to ppo.kick_power_log_std_init from "
                             "ai_config.json after loading any checkpoint (same checkpoint-loading "
                             "call sites/timing as --reset-dir-log-std, but this is a SEPARATE flag "
                             "-- kick_power_log_std is never touched by --reset-dir-log-std). Useful "
                             "for the same reason: BC/DAgger pretraining never trains this parameter "
                             "at all (it has no gradient path through the BC loss, which only ever "
                             "supervises the mean), so it sits at whatever it was initialised/left "
                             "at, producing real per-kick power sampling noise BC's own loss/metrics "
                             "can't see.")
    parser.add_argument("--reset-kick-power-adam", action="store_true",
                        help="Drop kick_power_log_std's entry from the main optimizer's Adam state "
                             "(exp_avg/exp_avg_sq/step) after loading any checkpoint, so its next "
                             "update starts with fresh per-parameter moment estimates instead of "
                             "carrying forward history accumulated under the old regime. Same "
                             "checkpoint-loading call sites/timing as --reset-dir-log-std. History "
                             "(ent_kick_power_only_weight's own ai_config.json comment): every prior "
                             "attempt to slow kick_power_log_std's shrink via the entropy weight ALONE "
                             "(8/24/30 across runs 307-311) gave at best a temporary slowdown before "
                             "fading back to roughly the unweighted drift rate within a handful of "
                             "checkpoints -- pairing a weight raise with a fresh Adam state for just "
                             "this one parameter is the only combination that showed even that much. "
                             "Usually combined with --reset-kick-power-log-std; independent of it "
                             "(can be passed alone to only reset Adam state, not the parameter itself).")
    parser.add_argument("--reset-bernoullis", action="store_true",
                        help="Scale the weight AND bias of each of ExecutionNetwork's 4 Bernoulli "
                             "action heads (exec_move_logit, sprint_logit, kick_logit, "
                             "tackle_attempt_logit) after loading any checkpoint (same "
                             "checkpoint-loading call sites/timing as --reset-dir-log-std). Analogous "
                             "to --reset-dir-log-std/--reset-kick-power-log-std for the Gaussian/"
                             "von-Mises heads, but those reset a dedicated log_std/log_kappa scalar "
                             "-- a Bernoulli head has no such parameter (the logit magnitude itself is "
                             "the confidence), so this instead scales the Linear layer's own "
                             "weight+bias, which scales every logit it outputs by the same factor "
                             "(input-dependent structure is kept either way) -- a 'temperature'-like "
                             "reset. scale<1 flattens toward p=0.5/max-entropy; scale>1 sharpens "
                             "(pushes existing confidence further from 0.5); scale=1.0 is a no-op. "
                             "Per-head scale via --bernoulli-scale-{exec-move,sprint,kick,tackle} "
                             "(each falls back to ppo.bernoulli_reset_scale_<head> in ai_config.json, "
                             "default 0.3). Useful when a head (e.g. tackle_attempt) is stuck "
                             "saturated near p=0.5 and dominating per-head KL.")
    parser.add_argument("--bernoulli-scale-exec-move", type=float, default=None, metavar="SCALE",
                        help="Override ppo.bernoulli_reset_scale_exec_move for --reset-bernoullis.")
    parser.add_argument("--bernoulli-scale-sprint", type=float, default=None, metavar="SCALE",
                        help="Override ppo.bernoulli_reset_scale_sprint for --reset-bernoullis.")
    parser.add_argument("--bernoulli-scale-kick", type=float, default=None, metavar="SCALE",
                        help="Override ppo.bernoulli_reset_scale_kick for --reset-bernoullis.")
    parser.add_argument("--bernoulli-scale-tackle", type=float, default=None, metavar="SCALE",
                        help="Override ppo.bernoulli_reset_scale_tackle for --reset-bernoullis.")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="Skip restoring Adam's optimizer state (per-param running "
                             "m/v moment estimates + step count) when loading any checkpoint "
                             "(--checkpoint, --pretrain-from-checkpoint, --from-pretrained, "
                             "--latest[-pretrain]) -- network weights still load normally. "
                             "Adam's state otherwise carries forward unchanged across a resume. "
                             "Useful after changing hyperparameters (grad-norm clips, learning "
                             "rates, entropy weights) enough that Adam's old running averages, "
                             "tuned for the previous regime, would fight the new one.")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("footballcoach.ai").setLevel(logging.DEBUG)

    import torch

    from footballcoach.ai.config import load_ai_config

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(int(load_ai_config().get("ppo", {}).get("main_process_torch_threads", 4)))

    _cuda_available = torch.cuda.is_available()
    if args.device is not None:
        device = torch.device(args.device)
        log.info(f"Device: {device} (explicitly requested via --device)")
        if device.type == "cpu" and _cuda_available:
            _gpu_name = torch.cuda.get_device_name(0)
            log.warning(
                "\n"
                + "!" * 78 + "\n"
                + f"! GPU AVAILABLE BUT NOT USED ({_gpu_name}) -- running on CPU because\n"
                + "! --device cpu was passed explicitly. Drop --device (or pass\n"
                + "! --device cuda) to use it.\n"
                + "!" * 78
            )
    else:
        device = torch.device("cuda" if _cuda_available else "cpu")
        log.info(
            f"Device: {device} (auto-detected"
            + (f" -- {torch.cuda.get_device_name(0)}" if _cuda_available else ", no GPU found")
            + ")"
        )

    # Auto-generate checkpoint dir if not specified: checkpoints/phase{N}_run{next}
    if args.checkpoint_dir is None:
        _ckpt_base = Path("checkpoints")
        _prefix = f"phase{args.phase}_run"
        _existing = sorted(
            int(p.name[len(_prefix):]) for p in _ckpt_base.glob(f"{_prefix}*")
            if p.is_dir() and p.name[len(_prefix):].isdigit()
        ) if _ckpt_base.exists() else []
        _next = (_existing[-1] + 1) if _existing else 1
        checkpoint_dir = _ckpt_base / f"{_prefix}{_next}"
    else:
        checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Checkpoint dir: {checkpoint_dir}")

    # Snapshot the exact ai_config.json this run started with -- config gets
    # hand-edited between runs (as this session's own back-and-forth on
    # direction_max_grad_norm/ent_decision_weight/etc. shows), so without
    # this a checkpoint dir alone can't tell you what hyperparameters
    # actually produced it later.
    #
    # Pin this run (main process AND every worker it ever spawns, including
    # every later PPG-interleave-triggered pool respawn -- see
    # ppo_trainer.py's _maybe_run_ppg_interleave) to the snapshot just taken,
    # not the live source-tree ai_config.json. Workers use multiprocessing's
    # "spawn" context (the only one on Windows), which inherits the parent's
    # environment at Process()-creation time -- set BEFORE any worker spawns
    # (and before the curriculum.phases import below, whose module-level code
    # reads config at import time) so nothing in this process ever reads the
    # live file again. See _resolve_config_path()'s docstring for why this
    # exists: a live mid-run edit was confirmed to leak into an
    # already-running process this way on 2026-10-18.
    from footballcoach.ai.config import pin_ai_config_to_run_dir
    pin_ai_config_to_run_dir(checkpoint_dir)

    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID

    phase = PHASES_BY_ID.get(args.phase)
    if phase is None:
        log.error(f"Unknown phase: {args.phase}")
        return

    log.info(f"Starting training: phase={phase.name}, total_steps={args.total_steps:,}")
    log.info(f"Phase description: {phase.description}")

    # Build environment
    from footballcoach.ai.curriculum.envs import build_env, bc_label_fn_for_phase
    env = build_env(phase)

    # BC label function (None = no BC)
    label_fn = bc_label_fn_for_phase(args.phase)

    # BC pre-training steps: CLI flag overrides config
    cfg = load_ai_config()
    bc_cfg = cfg.get("bc", {})

    # When re-pretraining from an existing checkpoint (--pretrain-from-checkpoint or
    # --latest-pretrain), swap in the _from_ckpt variants for pretrain epochs and
    # aux coefficients — typically fewer epochs and a lower BC aux start since the
    # policy is already close to the demonstrations.
    _is_pretrain_from_ckpt = bool(args.pretrain_from_checkpoint) or bool(args.latest_pretrain)
    if _is_pretrain_from_ckpt:
        _from_ckpt_keys = (
            "bc_pretrain_epochs",
            "demo_value_pretrain_epochs",
            "value_pretrain_epochs",
            "aux_coeff_start",
            "aux_coeff_end",
            "aux_coeff_anneal_fraction",
        )
        for _k in _from_ckpt_keys:
            _ckpt_k = f"{_k}_from_ckpt"
            if _ckpt_k in bc_cfg:
                log.info(f"_from_ckpt: overriding {_k}={bc_cfg[_k]} → {bc_cfg[_ckpt_k]}")
                bc_cfg[_k] = bc_cfg[_ckpt_k]

    pretrain_steps = (
        args.bc_pretrain_steps
        if args.bc_pretrain_steps is not None
        else int(bc_cfg.get("bc_online_steps", bc_cfg.get("pretrain_steps", 0)))
    )

    # --decision-value-coef falls back to ppo.decision_value_coef in ai_config.json.
    _decision_value_coef = (
        args.decision_value_coef if args.decision_value_coef is not None
        else float(cfg.get("ppo", {}).get("decision_value_coef", 0.5))
    )

    # Build trainer (--no-bc-aux zeros out the aux coeff in config)
    if args.no_bc_aux:
        import copy
        cfg = copy.deepcopy(cfg)
        cfg.setdefault("bc", {})["aux_coeff_start"] = 0.0
        cfg["bc"]["aux_coeff_end"] = 0.0
        trainer = PPOTrainer(
            decision_net=__import__("footballcoach.ai.models.decision_network",
                                    fromlist=["DecisionNetwork"]).DecisionNetwork.from_config(),
            execution_net=__import__("footballcoach.ai.models.execution_network",
                                     fromlist=["ExecutionNetwork"]).ExecutionNetwork.from_config(),
            cfg=cfg,
            device=device,
            checkpoint_dir=checkpoint_dir,
            separate_value_net=args.separate_value_net,
            share_value_grad_with_decision=args.share_value_grad_with_decision,
            decision_value_coef=_decision_value_coef,
        )
    else:
        trainer = PPOTrainer.from_config(
            device=device, checkpoint_dir=checkpoint_dir,
            separate_value_net=args.separate_value_net,
            share_value_grad_with_decision=args.share_value_grad_with_decision,
            decision_value_coef=_decision_value_coef,
        )

    # --dagger-*: override bc.dagger_* (read into trainer._dagger_* at
    # PPOTrainer.__init__) for this run only, without touching shared
    # config. Applied before any checkpoint load below, same ordering
    # debug_policy_net.py uses for its own CLI overrides.
    if args.dagger_iterations is not None:
        trainer._dagger_iterations = args.dagger_iterations
    if args.dagger_bc_epochs_per_iter is not None:
        trainer._dagger_bc_epochs_per_iter = args.dagger_bc_epochs_per_iter
    if args.dagger_buffer_max_size is not None:
        trainer._dagger_buffer_max_size = args.dagger_buffer_max_size
    if args.dagger_max_replay_steps is not None:
        trainer._dagger_max_replay_steps = args.dagger_max_replay_steps
    if args.dagger_episodes_per_iteration is not None:
        trainer._dagger_episodes_per_iteration = args.dagger_episodes_per_iteration
    if args.dagger_n_workers is not None:
        trainer._dagger_n_workers = args.dagger_n_workers

    # --latest / --latest-pretrain: auto-discover the most recent checkpoint.
    if args.latest or args.latest_pretrain:
        import glob as _glob, re as _re, os as _os
        _ckpt_base = Path("checkpoints")
        _prefix = f"phase{args.phase}_run"
        # Prefer latest.pt symlinks first (always the newest in their run dir),
        # then fall back to the numerically-sorted regular checkpoints.
        _run_dirs = sorted(
            _glob.glob(str(_ckpt_base / f"{_prefix}*/")),
            key=lambda d: int(m.group(1)) if (m := _re.search(rf"{_prefix}(\d+)", d)) else -1,
        )
        _latest_path: Path | None = None
        for _rd in reversed(_run_dirs):
            _symlink = Path(_rd) / "latest.pt"
            if _symlink.exists():
                _latest_path = _symlink
                break
            # No latest.pt — find highest-numbered checkpoint in this dir
            _pts = [
                Path(p) for p in _glob.glob(str(Path(_rd) / "checkpoint*.pt"))
                if not _os.path.basename(p).startswith("checkpoint_pretrained")
            ]
            if _pts:
                _latest_path = max(
                    _pts,
                    key=lambda p: int(m.group(1)) if (m := _re.search(r"(\d+)", p.name)) else -1,
                )
                break
            # No numbered checkpoint either — this run dir got no further than
            # pre-training, but it's still the most recent run: use its
            # checkpoint_pretrained.pt rather than silently falling through to
            # an OLDER run dir that happens to have a numbered checkpoint.
            _pretrained_only = Path(_rd) / "checkpoint_pretrained.pt"
            if _pretrained_only.exists():
                _latest_path = _pretrained_only
                break
        if _latest_path is None:
            log.error(f"--latest: no checkpoints found under {_ckpt_base}/{_prefix}*/")
            return
        log.info(f"--latest{'(-pretrain)' if args.latest_pretrain else ''}: resolved to {_latest_path}")
        if args.latest_pretrain:
            # Route through pretrain-from-checkpoint logic instead of resume
            args.pretrain_from_checkpoint = str(_latest_path)
        else:
            if args.checkpoint:
                log.warning("--latest overrides --checkpoint")
            args.checkpoint = str(_latest_path)

    def _reset_dir_log_std() -> None:
        ppo_cfg_r = cfg.get("ppo", {})
        move_init = float(ppo_cfg_r.get("dir_log_kappa_init", 2.7))
        kick_init = float(ppo_cfg_r.get("kick_dir_log_kappa_init", move_init))
        kick_z_init = float(ppo_cfg_r.get("kick_dir_z_log_std_init", -1.15))
        with torch.no_grad():
            trainer.execution_net.move_dir_log_kappa.fill_(move_init)
            trainer.execution_net.kick_dir_log_kappa.fill_(kick_init)
            trainer.execution_net.kick_dir_z_log_std.fill_(kick_z_init)
        log.info(
            f"--reset-dir-log-std: move_dir_log_kappa={move_init}  "
            f"kick_dir_log_kappa={kick_init}  kick_dir_z_log_std={kick_z_init}"
        )

    def _reset_kick_power_log_std() -> None:
        ppo_cfg_r = cfg.get("ppo", {})
        kp_init = float(ppo_cfg_r.get("kick_power_log_std_init", 0.0))
        with torch.no_grad():
            trainer.execution_net.kick_power_log_std.fill_(kp_init)
        log.info(f"--reset-kick-power-log-std: kick_power_log_std={kp_init}")

    def _reset_kick_power_adam() -> None:
        # Drops kick_power_log_std's own entry from the main optimizer's Adam
        # state (keyed by the live nn.Parameter object) -- exp_avg/exp_avg_sq/
        # step all gone, so its next touched update starts fresh, same as if
        # this were a brand-new parameter. Every other parameter's state is
        # untouched. No-op (just a log line) if it has no state yet (e.g. a
        # fresh pretrained checkpoint that's never taken an Adam step).
        param = trainer.execution_net.kick_power_log_std
        had_state = trainer.optimizer is not None and param in trainer.optimizer.state
        if had_state:
            del trainer.optimizer.state[param]
        log.info(f"--reset-kick-power-adam: kick_power_log_std Adam state {'dropped' if had_state else 'was already absent'}")

    def _reset_bernoullis() -> None:
        ppo_cfg_r = cfg.get("ppo", {})
        _heads = {
            "exec_move": (trainer.execution_net.exec_move_logit, args.bernoulli_scale_exec_move),
            "sprint": (trainer.execution_net.sprint_logit, args.bernoulli_scale_sprint),
            "kick": (trainer.execution_net.kick_logit, args.bernoulli_scale_kick),
            "tackle": (trainer.execution_net.tackle_attempt_logit, args.bernoulli_scale_tackle),
        }
        _applied = {}
        with torch.no_grad():
            for _name, (_layer, _cli_scale) in _heads.items():
                _scale = (
                    _cli_scale if _cli_scale is not None
                    else float(ppo_cfg_r.get(f"bernoulli_reset_scale_{_name}", 0.3))
                )
                _layer.weight.mul_(_scale)
                _layer.bias.mul_(_scale)
                _applied[_name] = _scale
        log.info(f"--reset-bernoullis: scales={_applied}")

    # Optionally resume from checkpoint
    if args.checkpoint:
        trainer.load_checkpoint(Path(args.checkpoint), reset_optimizer=args.reset_optimizer)
        if args.reset_dir_log_std:
            _reset_dir_log_std()
        if args.reset_kick_power_log_std:
            _reset_kick_power_log_std()
        if args.reset_kick_power_adam:
            _reset_kick_power_adam()
        if args.reset_bernoullis:
            _reset_bernoullis()

    # --pretrain-from-checkpoint: load weights but still run pretraining
    if args.pretrain_from_checkpoint:
        ptrain_path = Path(args.pretrain_from_checkpoint)
        if not ptrain_path.exists():
            log.error(f"--pretrain-from-checkpoint: file not found: {ptrain_path}")
            return
        trainer.load_checkpoint(ptrain_path, reset_optimizer=args.reset_optimizer)
        trainer._total_steps = 0  # reset step counter so pretraining + full PPO run from scratch
        log.info(f"Loaded checkpoint for re-pretraining: {ptrain_path} — will still run BC/value pre-training")
        if args.reset_dir_log_std:
            _reset_dir_log_std()
        if args.reset_kick_power_log_std:
            _reset_kick_power_log_std()
        if args.reset_kick_power_adam:
            _reset_kick_power_adam()
        if args.reset_bernoullis:
            _reset_bernoullis()
        if not args.bc_dataset:
            log.warning(
                "--pretrain-from-checkpoint used without --bc-dataset: "
                "will fall back to noisy online BC pre-training. "
                "Pass --bc-dataset demonstrations/phase1/ for full combined pre-training."
            )

    # --from-pretrained: load a pre-trained checkpoint and skip all pre-training
    if args.from_pretrained:
        pretrained_path = Path(args.from_pretrained)
        if pretrained_path.is_dir():
            # Auto-discover: use checkpoint_pretrained.pt in that directory
            candidate = pretrained_path / "checkpoint_pretrained.pt"
            if not candidate.exists():
                log.error(f"--from-pretrained: no checkpoint_pretrained.pt found in {pretrained_path}")
                return
            pretrained_path = candidate
        if not pretrained_path.exists():
            log.error(f"--from-pretrained: file not found: {pretrained_path}")
            return
        trainer.load_checkpoint(pretrained_path, reset_optimizer=args.reset_optimizer)
        if args.reset_dir_log_std:
            _reset_dir_log_std()
        if args.reset_kick_power_log_std:
            _reset_kick_power_log_std()
        if args.reset_kick_power_adam:
            _reset_kick_power_adam()
        if args.reset_bernoullis:
            _reset_bernoullis()
        log.info(f"Loaded pre-trained checkpoint: {pretrained_path} — skipping BC/value pre-training")

    # Phase mix (ai/curriculum/mix.py): several curriculum phases in one run.
    # Set before pre-training, whose value warm-up is single-phase only and
    # refuses a mix (PPOTrainer._require_single_phase).
    _mix_spec = args.phase_mix
    if _mix_spec is None:
        _mix_spec = load_ai_config().get("curriculum", {}).get("training_phase_mix")
    if _mix_spec is not None:
        from footballcoach.ai.curriculum.mix import parse_phase_mix, validate_training_mix
        _mix = parse_phase_mix(_mix_spec)
        if args.phase not in _mix:
            log.error(f"--phase {args.phase} must be part of the phase mix {_mix}")
            return
        _mix_phases = validate_training_mix(_mix)
        trainer.phase_mix = _mix
        log.info(f"Phase mix (shares of rollout env slots): {_mix}")

    # Pre-training phase: BC + value jointly when a dataset is available,
    # otherwise fall back to online BC then separate value pre-training.
    value_pretrain_steps = int(bc_cfg.get("value_pretrain_steps", 0))
    combined_pretrain_rollout_steps = int(bc_cfg.get("combined_pretrain_rollout_steps", 0))
    value_pretrain_epochs = int(bc_cfg.get("value_pretrain_epochs", 20))
    value_pretrain_lr = float(bc_cfg.get("value_pretrain_lr", 1e-3))

    if not args.checkpoint and not args.from_pretrained:
        from footballcoach.ai.bc.dataset import DemonstrationDataset

        # Computed before deciding whether to load the dataset file (below)
        # so the decision reflects any bc_pretrain_epochs_from_ckpt /
        # demo_value_pretrain_epochs_from_ckpt swap already applied to
        # bc_cfg in-place above (--pretrain-from-checkpoint / --latest-pretrain).
        bc_pretrain_epochs = (
            args.bc_pretrain_epochs
            if args.bc_pretrain_epochs is not None
            else int(bc_cfg.get("bc_pretrain_epochs", 30))
        )
        _demo_epochs_eff = int(bc_cfg.get("demo_value_pretrain_epochs", 0))

        # Loading .npz demonstration files (DemonstrationDataset.from_directory)
        # can take ~1 minute on a large dataset directory. If both BC-epoch
        # counts that would actually consume it are 0 (after any _from_ckpt
        # override) AND DAgger is disabled, the dataset would never be
        # touched -- skip loading it entirely and run value-only
        # pre-training instead (identical to what pretrain_combined()'s
        # Phase 2/3 would do -- see below). DAgger (ai/ppo/dagger.py, run
        # from inside pretrain_combined() right after Phase 1) needs the
        # full dataset itself -- both for its own full-dataset BC-training
        # step and for picking random episodes to roll out from -- even
        # when bc_pretrain_epochs/demo_value_pretrain_epochs are both 0, so
        # it must be excluded from this skip condition; trainer._dagger_iterations
        # is already resolved (config + --dagger-iterations override) by
        # this point, well before this check.
        dataset = None
        _skip_dataset_load = (
            bool(args.bc_dataset) and bc_pretrain_epochs == 0 and _demo_epochs_eff == 0
            and trainer._dagger_iterations <= 0
        )
        if args.bc_dataset and not _skip_dataset_load:
            dataset = DemonstrationDataset.from_directory(args.bc_dataset)
            log.info(f"Offline BC dataset: {len(dataset):,} steps from {args.bc_dataset}")
        elif _skip_dataset_load:
            log.info(
                f"Skipping BC dataset load ({args.bc_dataset}): bc_pretrain_epochs=0, "
                f"demo_value_pretrain_epochs=0 (after any _from_ckpt override), and DAgger "
                f"disabled, so the dataset would never be used -- running value-only "
                f"pre-training instead."
            )

        bc_pretrain_batch_size = (
            args.bc_pretrain_batch_size
            if args.bc_pretrain_batch_size is not None
            else int(bc_cfg.get("bc_pretrain_batch_size", 256))
        )

        if _skip_dataset_load:
            # Value-only pre-training: exactly what pretrain_combined()'s
            # Phase 2/3 would do (it's a thin wrapper over this same
            # pretrain_value() call, see ppo_trainer.py) -- reusing
            # combined_pretrain_rollout_steps for n_steps so the rollout size
            # matches what Phase 2/3 would have used, without needing the BC
            # dataset loaded (Phase 0/1 are skipped entirely since their
            # epoch counts are 0, per _skip_dataset_load's condition above).
            trainer.pretrain_value(
                env,
                n_steps=combined_pretrain_rollout_steps,
                n_epochs=max(1, value_pretrain_epochs),
                lr=value_pretrain_lr,
                batch_size=bc_pretrain_batch_size,
                experiment_separate_value_net=args.experiment_separate_value_net,
                phase_id=args.phase,
            )
        elif dataset is not None and label_fn is not None:
            # Diagnostic: run 40 rules-vs-rules episodes before any training to show
            # the baseline reward component breakdown. Helps calibrate reward shaping.
            _diag_n = 40
            log.info(f"Reward diagnostic: running {_diag_n} rules-vs-rules episodes...")
            try:
                from footballcoach.ui.scenarios import ScenarioDefinition
                from footballcoach.ai.env.scenario_env import ScenarioEnv
                _diag_defn = ScenarioDefinition(key="diag_rr", label="diag", description="rules vs rules diagnostic", build=_rules_vs_rules_1v1_build)
                _diag_env = ScenarioEnv(_diag_defn, trainee_player_id="trainee", phase=1, max_episode_s=env.max_episode_s)
                _comp_acc: dict[str, float] = {}
                _ep_rewards: list[float] = []
                for _ in range(_diag_n):
                    _diag_env.reset()
                    _ep_r = 0.0
                    _done = False
                    while not _done:
                        _, _r, _done, _ = _diag_env.step()
                        _ep_r += _r
                        for _k, _v in _diag_env.last_reward_components.items():
                            _comp_acc[_k] = _comp_acc.get(_k, 0.0) + _v
                    _ep_rewards.append(_ep_r)
                from footballcoach.ai.ppo.ppo_trainer import REWARD_COMP_LABELS as _CL
                _key_order = {k: i for i, (k, _) in enumerate(_CL)}
                _comp_sorted = sorted(
                    _comp_acc.items(),
                    key=lambda x: _key_order.get(x[0], 999),
                )
                _cl_map = dict(_CL)
                _comp_str = "  ".join(
                    f"{_cl_map.get(k, k)}={v / _diag_n:+.2f}"
                    for k, v in _comp_sorted
                    if abs(v / _diag_n) > 0.005
                )
                log.info(
                    f"Reward diagnostic ({_diag_n} ep, rules vs rules): "
                    f"mean_ep_rew={sum(_ep_rewards) / _diag_n:.2f}  "
                    f"per_episode: {_comp_str}"
                )
            except Exception as _diag_exc:
                log.warning(f"Reward diagnostic failed (non-fatal): {_diag_exc}")

            # Combined joint pre-training (BC + value in one pass)
            trainer.pretrain_combined(
                env=env,
                dataset=dataset,
                n_epochs=bc_pretrain_epochs,
                batch_size=bc_pretrain_batch_size,
                bc_lr=float(bc_cfg.get("bc_learning_rate", bc_cfg.get("pretrain_lr", 3e-4))),
                value_lr=value_pretrain_lr,
                repair_lr=float(bc_cfg.get("bc_repair_lr", bc_cfg.get("bc_learning_rate", bc_cfg.get("pretrain_lr", 3e-4)))),
                rollout_steps=combined_pretrain_rollout_steps,
                value_epochs=value_pretrain_epochs,
                experiment_separate_value_net=args.experiment_separate_value_net,
                phase_id=args.phase,
                checkpoint_dir=checkpoint_dir,
            )
        else:
            # Online BC pre-training (noisy but works without a dataset)
            if pretrain_steps > 0 and label_fn is not None:
                from footballcoach.ai.ppo.bc import BCPretrainer
                pretrainer = BCPretrainer(
                    trainer.decision_net, trainer.execution_net, cfg, device
                )
                pretrainer.pretrain(env, n_steps=pretrain_steps, label_fn=label_fn)

            # Separate value pre-training
            if value_pretrain_steps > 0:
                trainer.pretrain_value(
                    env,
                    n_steps=value_pretrain_steps,
                    n_epochs=value_pretrain_epochs,
                    lr=value_pretrain_lr,
                    experiment_separate_value_net=args.experiment_separate_value_net,
                    phase_id=args.phase,
                )

        # PPG-style KL-anchored value refit (bc.ppg_enabled, default False --
        # see ai_config.json's bc.ppg_* comments and ppg_value_refit()'s own
        # docstring). Runs once, right after whatever pretraining path above
        # just ran, using the SAME env/phase -- before checkpoint_pretrained.pt
        # is saved below, so the refit is baked into that checkpoint.
        if bool(bc_cfg.get("ppg_enabled", False)):
            trainer.ppg_value_refit(
                env,
                n_steps=int(bc_cfg.get("ppg_rollout_steps", 110000)),
                phase_id=args.phase,
            )

    # Save pre-trained checkpoint NOW so parallel pre-PPO eval workers can reload it from disk.
    # (parallel eval requires a file path — live nn.Modules aren't picklable across subprocesses)
    _eval_ckpt_path: str | None = None
    if not args.checkpoint and not args.from_pretrained:
        _pretrained_path = checkpoint_dir / "checkpoint_pretrained.pt"
        trainer._save_checkpoint_to(_pretrained_path)
        log.info(f"Pre-trained checkpoint saved: {_pretrained_path}")
        _eval_ckpt_path = str(_pretrained_path)
    elif args.checkpoint:
        _eval_ckpt_path = args.checkpoint
    elif args.from_pretrained:
        _fp = Path(args.from_pretrained)
        _eval_ckpt_path = str(_fp / "checkpoint_pretrained.pt" if _fp.is_dir() else _fp)

    # --pre-ppo-eval-trials, when explicitly passed, always wins (0 = skip,
    # N>0 = run with N seeds, regardless of the config default below).
    # Left at its default (None), fall back to ai_config.json's
    # eval.pre_ppo_eval_enabled so this can be turned off persistently
    # without having to remember the CLI flag every run.
    _run_pre_ppo_eval = (
        args.pre_ppo_eval_trials != 0 if args.pre_ppo_eval_trials is not None
        else bool(cfg.get("eval", {}).get("pre_ppo_eval_enabled", True))
    )
    if _run_pre_ppo_eval:
        _pre_ppo_n_seeds = args.pre_ppo_eval_trials  # None = fall back to ai_config.json eval.eval_n_seeds
        from footballcoach.ai.scripts.evaluate import _run_evaluation
        from footballcoach.ui.scenarios import ScenarioDefinition
        from footballcoach.ai.env.scenario_env import ScenarioEnv

        # Evaluate against rules-based opponent only
        rules_defn = ScenarioDefinition(key="1v1_rules", label="1v1 rules", description="1v1 vs rules-based opponent", build=_rules_1v1_build)
        rules_env = ScenarioEnv(
            rules_defn, trainee_player_id="trainee", phase=1,
            max_episode_s=env.max_episode_s,
        )
        rules_stats = _run_evaluation(trainer, rules_env, _pre_ppo_n_seeds, checkpoint_path=_eval_ckpt_path)
        from footballcoach.ai.ppo.ppo_trainer import REWARD_COMP_LABELS as _CL
        from footballcoach.ai.ppo.trainer_eval import format_outcomes_with_pct
        _cl_map = dict(_CL)
        _comp_str = "  ".join(
            f"{_cl_map.get(k, k)}={v:+.2f}" for k, v in sorted(
                rules_stats.get("reward_components", {}).items(), key=lambda x: -abs(x[1])
            ) if abs(v) > 0.005
        )
        log.info(
            f"Pre-PPO eval (rules opp): win={rules_stats['win_rate_pct']:.1f}%  "
            f"mean_rew={rules_stats['mean_reward']:.3f}  "
            f"V={rules_stats['mean_step_v']:.3f}  R={rules_stats['mean_step_r']:.3f}  "
            f"gap={rules_stats['mean_step_v'] - rules_stats['mean_step_r']:+.3f}  "
            f"outcomes={format_outcomes_with_pct(rules_stats['outcomes'])}"
        )
        if _comp_str:
            log.info(f"  rew breakdown (rules, per ep): {_comp_str}")

        # Evaluate against immobile opponent only
        immobile_defn = ScenarioDefinition(key="1v1_immobile", label="1v1 immobile", description="1v1 vs immobile opponent", build=_immobile_1v1_build)
        immobile_env = ScenarioEnv(
            immobile_defn, trainee_player_id="trainee", phase=1,
            max_episode_s=env.max_episode_s,
        )
        immobile_stats = _run_evaluation(trainer, immobile_env, _pre_ppo_n_seeds, checkpoint_path=_eval_ckpt_path)
        _imm_comp_str = "  ".join(
            f"{_cl_map.get(k, k)}={v:+.2f}" for k, v in sorted(
                immobile_stats.get("reward_components", {}).items(), key=lambda x: -abs(x[1])
            ) if abs(v) > 0.005
        )
        log.info(
            f"Pre-PPO eval (immobile opp): win={immobile_stats['win_rate_pct']:.1f}%  "
            f"mean_rew={immobile_stats['mean_reward']:.3f}  "
            f"V={immobile_stats['mean_step_v']:.3f}  R={immobile_stats['mean_step_r']:.3f}  "
            f"gap={immobile_stats['mean_step_v'] - immobile_stats['mean_step_r']:+.3f}  "
            f"outcomes={format_outcomes_with_pct(immobile_stats['outcomes'])}"
        )
        if _imm_comp_str:
            log.info(f"  rew breakdown (immobile, per ep): {_imm_comp_str}")

        # Evaluate neural vs neural (self-play): the BC-pretrained policy plays itself.
        # Uses secondary_player_ids so the opponent also runs NeuralPlayerAI with the
        # same sample_action_fn — true self-play, no rules involvement.
        neural_defn = ScenarioDefinition(
            key="1v1_neural", label="1v1 self-play",
            description="1v1 neural vs neural (self-play)",
            build=_neural_1v1_build,
        )
        neural_env = ScenarioEnv(
            neural_defn, trainee_player_id="trainee", phase=1,
            max_episode_s=env.max_episode_s,
            secondary_player_ids=["opponent"],
        )
        neural_stats = _run_evaluation(trainer, neural_env, _pre_ppo_n_seeds, checkpoint_path=_eval_ckpt_path)
        _nn_comp_str = "  ".join(
            f"{_cl_map.get(k, k)}={v:+.2f}" for k, v in sorted(
                neural_stats.get("reward_components", {}).items(), key=lambda x: -abs(x[1])
            ) if abs(v) > 0.005
        )
        log.info(
            f"Pre-PPO eval (self-play):   win={neural_stats['win_rate_pct']:.1f}%  "
            f"mean_rew={neural_stats['mean_reward']:.3f}  "
            f"V={neural_stats['mean_step_v']:.3f}  R={neural_stats['mean_step_r']:.3f}  "
            f"gap={neural_stats['mean_step_v'] - neural_stats['mean_step_r']:+.3f}  "
            f"outcomes={format_outcomes_with_pct(neural_stats['outcomes'])}"
        )
        if _nn_comp_str:
            log.info(f"  rew breakdown (self-play, per ep): {_nn_comp_str}")

        # Rules vs rules baseline (12 trials) -- doesn't touch the trainee
        # policy at all (rules AI on both sides), purely an informational
        # reference point logged alongside the three evals above. Gated by
        # the SAME --pre-ppo-eval-trials flag as those (rather than always
        # running unconditionally) since it's just as much a "before
        # anything even starts" eval as they are, and has zero effect on
        # anything downstream: unlike PPOTrainer._compute_rules_vs_rules_baseline
        # (a separate, lazily-cached computation used later during training
        # for the "[eval baseline rules-vs-rules]"/gap= numbers), this calls
        # the free-standing _run_baseline_evaluation() purely for this one
        # log line -- skipping it changes nothing else.
        try:
            from footballcoach.ai.scripts.evaluate import _run_baseline_evaluation
            from footballcoach.ai.ppo.trainer_eval import format_outcomes_with_pct as _fmt_oc
            baseline_stats = _run_baseline_evaluation(env, n_trials=12)
            log.info(
                f"Baseline (rules vs rules, 12 trials): trainee_win={baseline_stats['win_rate_pct']:.1f}%  "
                f"outcomes={_fmt_oc(baseline_stats['outcomes'])}"
            )
        except Exception as _e:
            log.warning(f"Baseline eval failed: {_e}")

    # Apply curriculum head freezing (after pre-training, before PPO)
    if not args.no_head_freeze and phase.frozen_heads:
        trainer.set_frozen_heads(phase.frozen_heads)

    if args.remap_time_input:
        from footballcoach.ai.ppo.time_input_remap import remap_time_remaining_input
        _remap = load_ai_config()["observation"]["legacy_time_remap"]
        for _row in remap_time_remaining_input(trainer, a=float(_remap["a"]), b=float(_remap["b"])):
            log.info(f"  [time input remap] {_row['network']}.{_row['layer']} ({_row['input']}): "
                     f"f_old = {_remap['a']} + {_remap['b']} * f_new")
    if args.init_new_phase_inputs:
        from footballcoach.ai.curriculum.phases import PHASES_BY_ID
        from footballcoach.ai.ppo.new_phase_inputs import init_new_phase_inputs
        _init_phases = sorted(trainer.phase_mix) if trainer.phase_mix is not None else [args.phase]
        _zero = ["is_goalkeeper"] if any("goalkeeper" in PHASES_BY_ID[p].roles.values() for p in _init_phases) else []
        for _row in init_new_phase_inputs(trainer, task_phases=_init_phases, zero_player_features=_zero):
            log.info(f"  [new phase inputs] {_row['network']}.{_row['layer']} {_row['column']}: "
                     f"{_row['action']} (norm {_row['norm_before']:.3f} -> {_row['norm_after']:.3f})")

    if args.copy_task_id:
        from footballcoach.ai.ppo.new_phase_inputs import copy_task_id_column
        _src, _dst = (int(x) for x in args.copy_task_id.split(":"))
        for _row in copy_task_id_column(trainer, src_phase=_src, dst_phase=_dst):
            log.info(f"  [new phase inputs] {_row['network']}.{_row['layer']} {_row['column']}: "
                     f"{_row['action']} (norm {_row['norm_before']:.3f} -> {_row['norm_after']:.3f})")

    if args.distill_pretrain_only:
        from footballcoach.ai.ppo.distill_pretrain import distill_pretrain
        _dp_ckpt = checkpoint_dir / "checkpoint_pretrained.pt"
        distill_pretrain(trainer, phase_id=args.phase, checkpoint_path=_dp_ckpt)
        log.info(f"--distill-pretrain-only: done, checkpoint saved to {_dp_ckpt}, exiting.")
        return
    # Episodes that PLAY the pass teacher's kicks record the network's own action: refit data only.
    from footballcoach.ai.bc.role_experts import check_no_played_pass_teacher
    check_no_played_pass_teacher()

    if args.ppg_refit_only:
        # Ad-hoc "starting from a decent checkpoint" use case -- reuses every
        # bit of setup above (env, checkpoint loading, curriculum freezing)
        # and just replaces the full PPO training loop with one refit call.
        trainer.ppg_value_refit(
            env,
            n_steps=int(bc_cfg.get("ppg_rollout_steps", 110000)),
            phase_id=args.phase,
            num_rollouts=args.ppg_num_rollouts,
        )
        _refit_ckpt_path = checkpoint_dir / "checkpoint_pretrained.pt"
        trainer._save_checkpoint_to(_refit_ckpt_path)
        log.info(f"--ppg-refit-only: refit complete, checkpoint saved to {_refit_ckpt_path}, exiting.")
        return

    if args.consistency_refit_only:
        if not args.checkpoint:
            log.error("--consistency-refit-only requires --checkpoint (it is also the frozen teacher).")
            return
        trainer.consistency_refit(
            env,
            n_steps=int(bc_cfg.get("consistency_rollout_steps", 300000)),
            phase_id=args.phase,
            teacher_checkpoint=Path(args.consistency_teacher or args.checkpoint),
            epochs=args.consistency_epochs,
            lr=args.consistency_lr,
            batch_size=args.consistency_batch_size,
            num_rollouts=args.consistency_num_rollouts,
        )
        _cons_ckpt_path = checkpoint_dir / "checkpoint_consistency.pt"
        trainer._save_checkpoint_to(_cons_ckpt_path)
        log.info(f"--consistency-refit-only: done, checkpoint saved to {_cons_ckpt_path}, exiting.")
        return

    # PPO training (with optional BC aux loss if label_fn and aux_coeff > 0).
    # NOTE: PPOTrainer.train()'s bc_label_fn needs the (player, match) ->
    # BCLabel convention (bc_label_fn_for_phase_player), NOT label_fn above
    # (bc_label_fn_for_phase, the (env) -> BCLabel convention used for
    # pretrainer.pretrain()/record_demonstrations.py-style callers that
    # compute a label synchronously against a live env they already hold) --
    # see PPOTrainer.train()'s own bc_label_fn docstring for why these are
    # different, non-interchangeable calling conventions.
    if args.no_bc_aux or label_fn is None:
        aux_label_fn = None
    else:
        from footballcoach.ai.curriculum.envs import bc_label_fn_for_phase_player
        aux_label_fn = bc_label_fn_for_phase_player(args.phase)
    trainer.train(env, total_steps=args.total_steps, bc_label_fn=aux_label_fn, phase_id=args.phase)


# env building and label functions live in curriculum.envs — no duplication here.


if __name__ == "__main__":
    main()
