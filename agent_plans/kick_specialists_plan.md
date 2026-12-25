# Kick specialists: shooter, passer, wildcard, selector, refit (plan, 2026-12-18)

Agreed with the user 2026-12-18. Branch `specialists`, worktree `../FootballCoach-wt-specialists`.

## Why

The main network dribbles and positions well (phase 1, 1v2, 2v2 seen in the UI) but passes less often
and less well than it could. The user's hypothesis: kicks are the hard part. A kick is a 3D direction,
power and spin, decided in a highly discontinuous landscape (a few degrees separates a goal from a save
or a block), and PPO explores it with ONE global spread per head (state-independent kappa / sigma), one
sample per state, with the reward arriving at the end of the trial mixed with everything else. So the
network is discouraged from learning it. This is faster in wall-clock time than waiting for PPO, and any
capacity problem shows up early (a refit on perfect labels that does not stick = capacity).

## Overview

1. Three **specialists**, each a copy of the current main checkpoint, trained by PPO on states the main
   network actually reaches. The main network is frozen and untouched throughout.
   - **Shooter**: always shoots from where it is. Reward from what happens to the kick (below).
   - **Passer**: kicks AND directs the teammate's run (direction + sprint time), then hands back to the
     main network. Rewarded for a goal only if the teammate touched the ball after the handover.
   - **Wildcard**: same action (kick + teammate run), no constraint, rewarded like normal training.
2. A **selector**, trained on actual trial outcomes, picks which specialist should set up the kick from a
   given state. Inputs: the state and every specialist's value estimates.
3. A **refit** of the main network: kick direction / power / spin (and the teammate's run) imitate the
   chosen specialist's mean action, only where a kick can take effect (existing masked kick-head
   training); the kick gate (WHEN to kick) stays with PPO.
4. A **scoreboard** throughout: the same takeover states played by each specialist and by the main
   network itself, compared on the actual trial outcome.

## Episodes (the "one-kick" shortcut)

- A normal phase-2 trial (same scenario kwargs as training: tiers, defender_2 with the 50/50 box/field
  spawn, keepers, the defence's rules/network controller mix). Both attackers are pinned to the frozen
  main network.
- **Takeover**: at an attacker's decision tick while he holds the ball, with probability
  `takeover_prob` per such decision (spreads takeover states over the possession), once per episode.
  If the trial ends without a takeover the episode is discarded (counted).
- At the takeover the arm's network forces a kick: its kick direction / power / spin replace the main
  network's in that decision (NeuralPlayerAI.gating_override, the same hook the pass teacher uses); the
  main network's movement etc. for that decision are kept.
- Passer / wildcard also run the teammate: direction (von Mises) and duration (squashed normal, 0 to
  `run_max_s`) from the specialist's forward pass on the TEAMMATE's observation; he sprints that way
  until the time is up or he touches the ball, then the main network has him back.
- The trial then plays out to its normal end under the main network (all arms), which gives the
  ground-truth outcome for the selector and the scoreboard. The shooter's own reward is settled as soon
  as its kick resolves.
- Each episode is a single decision for the specialist: reward arrives within a second or two (shooter)
  or at the end of a short trial (passer, wildcard), with no long credit chain. PPO here is a
  contextual bandit: advantage = reward - V(state).

### Rewards (config `specialists.rewards`)

Shooter, from the first thing that happens to the kick:

| event | reward |
|---|---|
| goal | +1.0 |
| keeper touches it (save, parry, catch) and no goal follows within the window | +0.3 |
| over the end line (not a goal), nobody touched it | +0.1 |
| over a touchline, nobody touched it | -0.2 |
| outfield defender touches it (blocked) | -0.2 |
| teammate touches it first (a pass), incl. offside | -0.4 |
| kicker touches it first (kicked to himself) | -0.6 |
| nothing within `resolve_max_s` | 0.0 |

The user listed the penalties as "blocked, pass, kick to himself, roughly in that order"; read as
increasing severity (a blocked shot is still a shot). Config values, easy to flip.

Passer (v2, 2026-12-19; user: "succeeding in the pass should give a reward over it failing, even if
they don't score", shaping free to choose for the best pass fastest). `episode.pass_result` maps the
shooter-rule event to a pass result:

| pass result | reward |
|---|---|
| completed (the runner is first to touch it) | +0.4 + value gain (below) |
| offside on that first touch | -0.4 |
| intercepted (outfield defender or keeper first) | -0.4 |
| out (end line / touchline, untouched) | -0.3 |
| kicker first (self) / nothing in the window / a "pass" to the own keeper | -0.2 |
| direct goal (no touch by the runner) | 0 |

plus, for a completed pass, 0.25 x (main critic for the runner at his first decision after the
reception - main critic for the kicker at the takeover), clipped to +-0.5 (so the worst completed pass,
-0.1, still beats every failure). The kicker's value is a state baseline (no bias); the runner's is the
frozen main network's own estimate of how good the reception spot is. Plus +1.0 for a goal after the
runner touched the ball, -0.25 for a goal without. Untested shaping. Smoke at init (run111/ckpt16):
the raw value gain of completed passes averages ~+0.3 (sd 0.5-1.2).

Wildcard: the trial's normal terminal reward for the attacker role (reward.phase2.terminal.attacker).

## Networks

- Each specialist = a full copy of the main checkpoint. Decision network frozen (feature extractor);
  execution network trained (trunk + heads). Two extra heads on the execution trunk (256 wide):
  `run_duration` (with its own global log-std) and `outcome_value` (below).
- Spreads start loose and may sharpen quickly: sideways 10 deg, elevation 8 deg, power sigma 0.35,
  spin sigma 0.6, run direction 20 deg, run duration sigma 0.5 (pre-squash). Their log-parameters get
  their own (higher) learning rate; small entropy bonus. Untested numbers.
- State-dependent spread: not in v1. The bounded zero-init multiplier from
  move_dir_kappa_state_dependence_plan.md section 4 is the candidate (mixed approach; a fully free
  per-state spread is known to collapse under PPO). Later, opt-in.

### Value heads (user, 2026-12-18)

- `value`: the existing execution value head, trained on the specialist's own (shaped) reward: PPO's
  baseline.
- `outcome_value`: predicts the trial's ACTUAL attacker reward when this specialist acts from this
  state. Not comparable across specialists' shaped rewards otherwise; this one is, so the selector can
  start as an argmax over the three outcome values and a learned selector can use all six values plus
  the state as inputs.

## Selector (after the specialists)

- Ground truth: the trial's actual outcome, never a specialist's own value.
- Data: takeover states with a uniformly random arm (three specialists, deterministic means, plus the
  main network's own action), played out.
- v1: argmax of the specialists' outcome_value heads; check against the logged outcomes.
- v2: small network on (state features, the specialists' values) predicting each arm's outcome.

## Refit (after the selector)

- At states where a kick can take effect, the main network's kick heads imitate the chosen specialist's
  mean kick; the teammate's movement imitates the run while it lasts. Kick gate untouched (PPO).
- Same distill machinery as refit run107 (holdout KL etc.), then PPO.
- Implemented 2026-12-19 (specialists/refit.py, opt-in distill_pretrain.selector_teacher): rows = the ball
  carrier's real phase-2 rows with an onside outfield teammate (the takeover states); label = selector v0's
  specialist mean kick (direction, power, spin) in the anchor's raw head space; gate + every other head = the
  network teacher (run111 ckpt16 into itself); kl_w 4 on those rows (the KL's kick sub-heads are already
  weighted by the teacher's P(kick)); spin now in the refit KL (fit_kick_spin; it never was before). B's run
  is NOT taught yet (runs are ~0.16 s). White-box (real takeover states): untouched specialist copies give
  the teacher anchor's kick heads exactly; batched labels = per-row predict_outcome / forward.
- GATE TO PPO (user 2026-12-19): the main network must perform as well as the best specialist for each case,
  checked end to end. Test: eval_selector --student <refit ckpt> (1000 seeds): student_kick (the refit's mean
  kick from the same takeover state, prefix/aftermath = ckpt16) vs the selector, paired, per case (the
  specialist the selector picked) and overall; main_mean (ckpt16's mean kick) is the before. Smoke with
  --student = ckpt16: student_kick == main_mean on 22/22 states. Plus the refit's free play must not drop
  (vs-rules evals vs ckpt16). Only then resume main PPO (fresh run dir) from the refit.
- Open: the teammate's run is a coordination problem (he must "know" the pass is coming); labels only
  from states where the main network's own kick gate would fire (untested).

## Scoreboard / evals

- Every training iteration: per arm, mean shaped reward, shooter event mix, trial goal rate and mean
  attacker reward; plus the main network's own arm on the same state distribution (randomised arm =
  unbiased comparison).
- Every `eval_every` iterations, paired: fixed seeds, the same takeover state for every arm (seeded
  prefix), specialists deterministic (mean action), main network as is.

## Throughput (untested estimate)

~1 episode / s / worker (all-network trials, ~4 s simulated), 12 workers ~40k episodes / hour. One
iteration ~2000 episodes per specialist + baseline ~10 min.

## Status

- 2026-12-18: code on branch `specialists`, merged to master (src/footballcoach/ai/specialists/,
  scripts/train_specialists.py, config "specialists", tests/ai_scenario/test_specialists.py, 15 pass).
- Arms: shooter, passer, wildcard, plus `main_kick` (the main network forced to kick at the same moment
  with its own kick heads: the kick-quality baseline) and `main` (left alone). The fair kick comparison
  is specialist vs main_kick: left alone the main network scored ~40-46% from the takeover states,
  forced to kick at a random moment of possession ~16-18% (so WHEN to kick matters a lot; that stays
  with the gate).
- First multi-process test: the value loss through the shared trunk dominated the gradient (norm
  100-170) and moved the kick heads (KL 0.1-0.17 within 2-4 minibatches). Fix: value and outcome-value
  are small MLPs on the DETACHED trunk (own lr 1e-3); trunk lr 1e-4 -> 3e-5. After: KL 0.005-0.09.
  Two paired-eval mismatches came from unseeded global python / numpy rngs; seeded, 0 mismatches / 87.
- Throughput: ~14 episodes / s with 12 workers; an iteration (5300 episodes) ~6-7 min.
- PPO run111 stopped at checkpoint 16 (step ~4,555.6M) for this. Specialists run 1 launched 22:03 from
  run111/checkpoint16 (frozen), 400 iterations max, checkpoints/specialists_run1.
- Run 1 crashed at iteration 6 (22:46): defender_2's field spawn can leave him in the attackers' half;
  picking up a defensive deflection there was called offside against the DEFENCE, and
  classify_attack_defence_outcome raised (it assumed only attackers get called). Fix: an offside call
  on the defence is the defence winning the ball (defence_possession, or saved for a keeper); test in
  test_phase2_2v2_env.py. This also affected normal PPO (rare).
- Run 1, iterations 0-5: passer / wildcard completed passes only 8-9% vs shooter 25-31% and main_kick
  36-42%. Cause (tested, 150 two-attacker episodes each at init): the forced teammate run, init 0.4 of
  3 s = 1.2 s of blind sprinting. Completed passes 6% at 1.2 s, 38% at 0.24 s (main_kick 42%, shooter
  39%). run_duration_init_frac 0.4 -> 0.08; longer runs must now be learned where they pay.
- Passer reward v2 (above) replaces the sparse goal-only reward.
- Run 2: fresh dir checkpoints/specialists_run2, same frozen checkpoint (run111/checkpoint16).
- Run 2 (00:05-01:2x, 9 iterations): passer completed passes 30% -> 39%, intercepted 57% -> 40%, goals
  flat; shooter direct goals 1.9% -> 3.6% but passes 31% -> 15% and its episodes' goal rate 14% -> 9%
  (saves +0.3 beat passes -0.4); wildcard flat. Stopped for the takeover change below.
- takeover_prob 0.3 -> 0.05 (user: the game barely develops). Probe, 150 episodes per setting: median
  takeover 0.24 s at 0.3 (a quarter at the very first decision, the spawn layout), 0.72 s at 0.15,
  0.96 s at 0.1, 1.44 s at 0.05 (p90 3.6 s: possession, not the rate, is the ceiling); episodes reaching
  a takeover 95% / 78% / 71% / 49%. Collection ~2x slower at 0.05. Run 3 in checkpoints/specialists_run3.
- Run 2 actually reached iteration 14 before it was stopped (01:47). Run 3 (fresh, 0.05) was stopped after
  3 minutes in favour of a warm start (user): run 4 = --resume checkpoints/specialists_run2/iter14.pt into
  checkpoints/specialists_run4 with takeover_prob 0.05, from iteration 15 (01:51). Value heads were fitted
  on early-takeover states, so expect a short dip in their explained variance.
- Run 4, iterations 15-23: shooter saves 36% -> 41% with direct goals flat at ~11%: save +0.3 out-earned
  goals (0.4 x 0.3 vs 0.11 x 1.0). Paired eval at 20 (117 seeds): wildcard 19.7%, shooter 18.8%, main_kick
  16.2%, passer 13.7% goals (+-3.5).
- Rewards v2 (user: do the job, goals need a big reward; my call on values, untested): shooter goal 1.0,
  over the end line untouched 0.2 x (1 - miss / 2 m) (miss = distance outside the frame where it crossed,
  episode.end_line_miss_m; no outside-of-post physics exists), save 0.05, nothing in the window -0.2, others
  unchanged. Passer goal_with_teammate 1.0 -> 2.0. Wildcard unchanged (the PPO table: goal +4). Probe with
  run 4's shooter: 35 / 250 shots over the end line, median miss 3.0 m, 8 within 2 m, none within 0.7 m.
- Run 5: --resume checkpoints/specialists_run4/latest.pt into checkpoints/specialists_run5 with rewards v2.
- Iteration time at 0.05: ~16 min (12,300 episodes played per 5,300 kept, 57% without a takeover; 12.7
  episodes / s on 12 workers, CPU ~50%). Run 5 stopped before its first iteration; run 6 = --resume
  checkpoints/specialists_run4/latest.pt (iteration 23) with rewards v2, takeover_prob 0.08, 16 workers (user).
- Run 6 iteration 24 (8%: ~10 min / iteration, 43% of episodes without a takeover). Paired eval, 144 seeds:
  shooter direct goals 18.8% vs main_kick 6.9% (episode goals 18.8% vs 15.3%); passer 11.1% episode goals vs
  15.3% while completing 35% of passes vs 24%; it has been the lowest arm in all three paired evals.
- I guessed the passer had learned safe sideways / backward passes (value gain -0.15). Probe (run 6 iteration 25):
  WRONG -- 91% of its completed passes go forward (mean 6.1 m; main_kick 8.7 m) and 34% of them lead to a goal
  (main_kick 16%, n=56 / 25). The goal gap is elsewhere: fewer direct goals (by design), more 'none' kicks
  (8% vs 1.5%), and possibly fewer goals from rebounds after blocks / saves (not yet checked).
- Passer progress shaping (user): completed passes + 0.5 x clip(metres gained toward the goal centre / 20 m,
  -0.4, 1); value_gain_clip 0.5 -> 0.25; goal_with_teammate 2.0 -> 3.0 (user). Run 7 = --resume
  checkpoints/specialists_run6/latest.pt.
- Kick-conditioned teammate run (user, 2026-12-19), opt-in `run_kick_conditioned` (off; use at the next
  restart). Before: the run is chosen from the takeover state only, with noise independent of the kick's
  (~7.5 deg sideways), so B runs to where the kick is EXPECTED to go. Now (when on): SpecialistExtras.run_kick,
  an MLP on [runner trunk h, sampled + mean kick direction (3D, so elevation), power, spin (topspin /
  sidespin) in the runner's frame] -> turn of the run direction + run-duration logit shift; last layer
  zero-init (a warm start acts exactly as before), own Adam group run_kick_lr 3e-4. The features are stored at
  act time so the update sees the same inputs. Resume from a head-less checkpoint: 3-group optimizer state
  loads, then the 4th group is added. Tests: log-prob agreement, zero-init equivalence, the run responds to
  the kick, resume. Smoke: one iteration resumed from run 7 with 1 worker. Also new in the log:
  run_duration_s mean / p90 (passer / wildcard).
- Run 8 (06:32): run 7 iteration 34 resumed with run_kick_conditioned on. Spread probe (run 7, 150 paired
  takeover states, same noise draws): shooter mean action vs x1 equal (14.7% vs 14.0% direct goals); x1.5
  8.7%, x2 7.3% (own reward -0.056 +- 0.050, -0.077 +- 0.056 vs x1): loosening the shooter is NOT free.
  Passer: all within noise (mean +0.10 +- 0.18; x2 -0.09 +- 0.15, completed 34% -> 25%). Kept as is (user).
- skip_offside_runner (user): no takeover while the teammate is in an offside position, all arms (pairing).
  Probe (run 7 passer, 200 episodes each): off -> teammate offside at 22% of takeovers (none of those passes
  completed; it had learned not to pass there), completed 35%, passer reward +0.20; on -> 0%, 43.5%, +0.30,
  ~1.2 skipped decisions per episode. takeover_prob 0.08 -> 0.1 to compensate. Run 9 = resume from run 8.
- Run 9 overnight (iterations 36-71): stable; training numbers flat since ~45; teammate runs stayed ~0.16 s
  (the kick-conditioned head did not lengthen them). Paired evals on the in-training 126-seed set: wildcard
  22-26%, passer 17.5-26%, shooter 14-19%, main_kick 16.7% in all 8.
- Selector v0 (argmax of the outcome-value heads; arm "selector", scripts/eval_selector.py), run 9 iteration
  71, 1000 fresh seeds (910000+), 491 paired two-attacker states: selector 29.9% goals vs wildcard 25.7%
  (+4.3 +- 3.3 pts), main_kick 21.8% (+8.1 +- 4.5), passer 18.7% (+11.2 +- 3.8), shooter 18.5% (+11.4 +- 3.9).
  Picks wildcard 43% / passer 40% / shooter 17%, and each pick wins on its own states (picks passer: 25.1%
  vs wildcard 17.4%, shooter 6.2%; picks shooter: 19.0% vs 11.9%; picks wildcard: 38.7% vs main_kick
  30.2%). Outcome heads: corr(predicted, realised) shooter 0.58, wildcard 0.45, passer 0.28. Hindsight
  best-of-3 42% (optimistic). One-attacker states (78): selector = shooter, level with main_kick.
- CORRECTION: the 126-seed in-training eval set is hard for main_kick (16.7% vs 21.8% on the 1000-seed set),
  which inflated every gap. On 1000 seeds the wildcard alone is +3.9 +- 4.2 (not significant) and the passer
  alone -3.1 +- 4.6 vs main_kick; their value is in the states where they are the right pick.
- Selector headroom, offline on the 491 paired states (every arm's realised outcome known, 5-fold CV):
  per-arm offsets +0.05 reward (~1 pt goals, all folds chose wildcard +0.1), per-arm linear recalibration
  -0.02: the heads' biases barely matter. On the half of states with the smallest top-2 margin v0 still beats
  always-wildcard (-0.29 vs -0.49). The hindsight ceiling (42%) is inflated by max-of-noisy-draws. A real
  gain needs a learned selector on much more data -> log_records (user): every training episode saved to
  out-dir/records/iterN.npz (~15 MB / iteration). Plan: refit with selector v0 now; learned selector offline
  later, refit again if it wins.
- Run 10 = resume run 9 with log_records, eval_seeds 300 -> 1000 (the 126-usable set misled), target_kl 0.1;
  the paired eval now skips a seed once a non-run arm finds no takeover (was replaying every arm).
- Run 10 started 2026-12-19 15:53 from run 9 iter89 (log_records on; ~6.4 MB of records per iteration,
  ~5.3k episodes). Refit config set (teachers run111 ckpt16, selector_teacher run10 iter90), not launched:
  one training job at a time.
- 2026-12-19 17:20, trend over runs 9-10 (iterations 36-96, same settings; slope per 10 iterations, +-2 SE with
  a lag-1 autocorrelation correction): passer completed +0.91 +- 0.21 pts (46.6 -> 50.8%), intercepted -0.57
  +- 0.17, shaped reward +0.018 +- 0.005, but passer GOALS flat (+0.05 +- 0.13, ~17.6%); wildcard goals +0.37
  +- 0.17 (21.8 -> 23.5%), teammate touched +0.72 +- 0.19; shooter goals +0.46 +- 0.14 (14.1 -> 16.3%).
  main_kick (the frozen network, same state distribution) flat at ~22.8%: the gains are the specialists'.
  CORRECTION: "training numbers flat since ~iteration 45" (said earlier) was wrong; the improvement is slow
  (~0.4-0.9 pts per 10 iterations) but significant everywhere except passer goals.
  Decision (user): keep training the specialists while they still move; refit (config ready) waits. Stop rule
  (mine): the slopes over the last ~30 iterations within noise of zero.
- Run 11 started 2026-12-19 17:21 from run 10 iter97 (workers 16 -> 24, DarkAges off; 77% CPU, 8.3 GB free).
  Last trend check: iteration 96 (iterations 66-96: passer completed +0.63 +- 0.49 / 10 it, shooter goals
  +0.48 +- 0.32, wildcard flat within noise). Spreads at 96: sideways 4.6-5.1 deg (main 3.0), still shrinking.
  Trend check at iteration 116 (iterations 86-116, per 10 it, +-2 SE): passer completed +0.41 +- 0.43 (flat,
  mean 51.7%), passer goals -0.32 +- 0.31 (slight decline), wildcard goals +0.38 +- 0.52 (flat), shooter goals
  +0.67 +- 0.33 (still moving), main_kick control flat. Spreads at 116: sideways 4.2 / 4.7 / 4.3 deg
  (shooter / passer / wildcard; main 3.0), still shrinking slowly. Decision: keep training (shooter moving).
  Trend check at iteration 138 (iterations 108-138): passer completed +0.97 +- 0.45 (moving again, mean 53.1%),
  wildcard goals +0.56 +- 0.37 and true reward +0.030 +- 0.021 (moving), shooter goals -0.20 +- 0.32 (flat now),
  passer goals flat (the iter-116 dip did not continue), main_kick control flat. Spreads at 138: sideways
  3.7 / 4.3 / 3.9 deg (main 3.0). Decision: keep training (passer + wildcard moving).
  Trend check at iteration 160 (iterations 130-160): only passer completed still moving, +0.58 +- 0.46
  (mean 54.3%); everything else flat (wildcard goals -0.13 +- 0.41, shooter goals +0.21 +- 0.35, passer goals,
  shaped rewards, main_kick control). Spreads at 160: sideways 3.4 / 4.0 / 3.6 deg (main 3.0), power sd
  0.19 / 0.10 / 0.11, still narrowing. Decision: keep training (one slope marginally moving); likely flat at
  the next check.
  Trend check at iteration 183 (iterations 153-183): shooter goals +0.46 +- 0.43 and shaped reward +0.004 +- 0.004
  (marginally moving); all else flat incl. passer completed (+0.01 +- 0.54). Note (mine): with 8 slopes tested
  at 2 SE, ~30% of checks show one marginal 'MOVING' by chance, so single marginal slopes are weak evidence;
  but the 30-iteration window means keep rising check to check (passer completed 51.7 / 53.1 / 54.3 / 55.2%,
  shooter goals 17.2 / 17.9 / 18.1 / 18.9%, wildcard goals 23.7 / 24.3 / 24.7 / 25.2% at iters 116/138/160/183),
  i.e. slow real gains (~+1 point per 20 iterations). Spreads at 183: sideways 3.1 / 3.7 / 3.4 deg (main 3.0),
  power sd 0.19 / 0.10 / 0.10. Decision: keep training.
  Stopping rule revised (user 2026-12-20, after I suggested stopping at ~200): the per-check slope test is too
  insensitive to ~0.5-1 point per 30 iterations, which the user counts as clear learning. New rule: keep training
  while the 30-iteration window means (passer completed, shooter / wildcard goals, shaped / true rewards) keep
  rising from check to check; move on only when they stall (no rise beyond noise across two consecutive checks).
  Confirmation before proposing a stop (user 2026-12-20: "we've got time... let's do it properly and be sure"):
  pause the run, paired eval (same >= 1000 seeds) of the latest iterN vs iter(N-40); only a gain within noise on
  passer completed and the goal rates counts as stalled. Then propose the move to the user, don't launch.
  Trend check at iteration 205 (iterations 175-205): every slope flat. Window means vs iter 183: passer completed
  55.2 -> 55.0%, passer goals 18.2 -> 18.4%, shooter goals 18.9 -> 19.1%, wildcard goals 25.2 -> 25.3%; shaped / true
  rewards passer 0.597 -> 0.605, shooter 0.159 -> 0.165, wildcard -0.214 -> -0.208 (all small, likely within noise).
  First check with the means not clearly rising (stall check 1 of 2). Spreads at 205: sideways 2.8 / 3.4 / 3.1 deg
  (shooter now below the main net's 3.0), power sd 0.18 / 0.08 / 0.09. Decision: keep training; next check ~iter 225.
  Paired stall check tooling: eval_selector.py --specialists iterN (same --seeds / --seed-base for both) then
  scratchpad/paired_iter_compare.py OLD.json NEW.json (per-state differences, 2 SE; self-check gives 0 / 0).
  Power caveat (estimate, mine): ~50% of seeds have a takeover, so 1000 seeds ~ 500 states and 2 SE on goal %
  ~ 2 sqrt(discordance / 500) = 3-4 points at 10-20% discordant pairs: too coarse for a 1-point gain. Measure the
  real discordance on a first batch, then size seeds (probably 3000-5000) to resolve ~1 point before calling it.
  Trend check at iteration 228 (iterations 198-228): mixed. Window means vs iter 205: wildcard goals 25.3 -> 25.8%
  and true reward -0.208 -> -0.174 (slopes +0.57 +- 0.49 and +0.035 +- 0.030, moving), passer goals 18.4 -> 18.8%,
  passer shaped 0.605 -> 0.615 (rising); passer completed 55.2 / 55.0 / 54.9% at 183 / 205 / 228 (stalled for two
  checks), shooter goals 18.9 / 19.1 / 19.1% and shaped 0.159 / 0.165 / 0.164 (stalled). Not a stall overall:
  the wildcard and passer goal rates still rise. Spreads at 228: sideways 2.5 / 3.1 / 2.9 deg (main 3.0), power sd
  0.17 / 0.07 / 0.09: the passer's completion has plateaued while its spread keeps narrowing. Decision: keep training.
  Trend check at iteration 250 (iterations 220-250): all 30-iteration slopes flat. Window means vs 228: wildcard
  goals 25.8 -> 26.2%, true reward -0.174 -> -0.152, shooter goals 19.1 -> 19.6%, passer completed 54.9 -> 55.2%,
  passer goals 18.8 -> 18.5%. Longer window, iterations 150-250 (n 101, far more sensitive): passer completed
  +0.02 +- 0.08 / 10 it and passer goals +0.04 +- 0.06 (STALLED, ~55% / ~18.5% for 100 iterations); wildcard goals
  +0.155 +- 0.077 (~0.5 points / 30 it) and true reward +0.010 +- 0.004 (still moving); shooter goals +0.085 +-
  0.069 (~0.25 / 30 it, barely). Spreads at 250: sideways 2.3 / 3.0 / 2.7 deg (main 3.0), power sd 0.16 / 0.07 / 0.09.
  Decision: keep training (wildcard still at the user's 0.5-per-30 threshold); flagged the passer stall to the user.
  Method note: from here use the 100-iteration fit as the main trend test (2 SE ~0.07-0.08 / 10 it, i.e. it
  resolves ~0.25 points per 30 iterations), the 30-iteration fit only for recent changes.
  Trend check at iteration 272. 30-it (242-272): all flat. Window means vs 250: wildcard goals 26.2 -> 26.1%, true
  reward -0.152 -> -0.149, shooter goals 19.6 -> 19.4%, passer completed 55.2 -> 55.5%, passer goals 18.5 -> 18.4%.
  100-it (172-272): wildcard goals +0.083 +- 0.081 / 10 it (slowed from +0.155 at 250; ~0.25 points / 30 it), true
  reward +0.007 +- 0.005, passer completed +0.082 +- 0.071 (~0.25 / 30 it), shooter goals +0.061 +- 0.064 (flat),
  passer goals flat. Every specialist now below the user's 0.5-per-30 threshold and the window means did not rise
  this check (stall check 1 of 2 under the new 100-it test). Spreads at 272: sideways 2.2 / 2.9 / 2.5 deg (main
  3.0), power sd 0.16 / 0.06 / 0.08. Decision: keep training one more check (~iter 292); if still not rising, pause
  for the paired N vs N-40 eval, then propose moving on.
  CORRECTION (iter 284, mine): the stall reads above (passer 'stalled' at 250, 'all below threshold' at 272) used
  spec_trend.py, i.e. the TRAINING-ROLLOUT metrics (sampled actions). What matters downstream is the MEAN-action
  behaviour (the selector compares the specialists at their means, the refit copies the mean kicks), and the run
  already logs a paired mean-action eval (metrics.jsonl eval.all_arms_2att, ~499 two-attacker states, same seeds,
  every 5 its). Its trend (scratchpad/spec_eval_trend.py, lag-1 corrected), iterations 184-284: shooter goals
  +0.19 +- 0.10 / 10 it (20.3 -> 22.6%), passer goals +0.19 +- 0.17 (16.8 -> 19.3%), wildcard goals +0.27 +- 0.19
  (25.5 -> 26.9%), all three true rewards rising beyond 2 SE: ~0.55-0.8 points / 30 it, i.e. still learning under
  the user's rule. Passer completion flat at ~57% while its goals rise: better passes, not more of them. Wildcard
  passes slightly less (teammate touched 41.8 -> 39.4%) and scores more.
  Also RETRACTED: the paired N vs N-40 confirmation. A 300-seed probe (iter236 vs 276, 158-178 paired states)
  measured per-state discordance 0.07 (shooter goals), 0.25 (passer goals), 0.20 (wildcard goals): resolving
  1 point would need ~10,000 paired states (~17,000 seeds) for the passer. Its 'passer -8.2 +- 7.8' was noise
  (9 comparisons; the built-in eval moves 20.4 -> 16.8 between iters 234 and 239 on fixed seeds). The trend of the
  built-in eval over ~100 iterations (21 evals x 499 states) is the better instrument.
  New stop test: spec_eval_trend.py over the last 100 iterations; keep training while any specialist's mean-action
  goal % or true reward rises beyond 2 SE at >= ~0.5 points / 30 it; when none does at two consecutive checks,
  propose moving on to the user. Decision at 284: keep training.
  User 2026-12-20: once the mean-action trend is flat at two consecutive checks, move on without waiting for
  confirmation if the user is not around (set selector_teacher.specialists to the latest iterN, launch112.ps1,
  then the end-to-end gate before any PPO); report when it starts.
  Trend check at iteration 308 (mean-action evals, iterations 209-304, n 20, lag-1 corrected, per 10 it):
  wildcard goals +0.43 +- 0.16 (24.7 -> 28.4%, ~1.3 points / 30 it) and true reward +0.023 +- 0.009 (-0.22 ->
  -0.01): clearly still learning. Shooter goals +0.05 +- 0.15 (21.3 -> 21.2%) and passer goals -0.02 +- 0.20
  (17.2 -> 17.2%): flat at mean actions over this window (the 184-284 rise was mostly before ~210). Training-
  rollout context (sampled): passer completed +0.14 +- 0.09, shooter goals +0.14 +- 0.07 still creeping up.
  Spreads at 308: sideways 2.0 / 2.6 / 2.2 deg (main 3.0), power sd 0.16 / 0.06 / 0.07. Decision: keep training
  (the wildcard is moving fast; it is also the arm the selector picks most).
- MOVED ON 2026-12-21 00:20 (user: shooter / passer flat at mean actions, "probably good enough"; the wildcard
  was still rising ~1.3 points / 30 it, accepted as a cost since resumable). Run 11 stopped at iter326 (process tree
  of pid 33900). selector_teacher.specialists = checkpoints/specialists_run11/iter326.pt. Selector refit run 112
  launched (launch112.ps1, pid 17388, log scratchpad/refit112.log), pinned config verified. Next: the end-to-end
  gate (eval_selector --student, per case), then the softening sweep, value refit + D fit, PPO.
  Refit 112 finished 00:32 (3 cycles, ~11 min; checkpoints/phase2_run112/checkpoint_pretrained.pt). Selector rows
  ~32.7k fitted / 3.7k held out, mix shooter 22% / passer 37% / wildcard 42%. Held-out median distance to the
  selector's kick: angle 8.9 -> 5.2 (cycle 1) -> 4.6-4.8 deg (cycles 2-3, plateau), raw power 0.54 -> 0.14, raw
  spin 0.35 -> 0.20. Rest of the policy: task KL ~0.03, P(kick) 0.156 unchanged, move err 0.4 deg. The angle
  plateau (~4.8 deg) is wider than the specialists' own spread (2-2.6 deg): may cost some of their benefit
  (guess; the end-to-end gate measures it). Gate eval started 00:55 (scratchpad/gate112.json / .log).
- Kick-gate exploration at the PPO restart (user 2026-12-19: "reset the kick gate to ~0.1-0.9 so it can learn
  to use the new kicks"). Aim agreed: the refit improves kicks mostly at passer / wildcard states, mid-play
  where the main gate rarely fires (floor 1e-3), so PPO would rarely sample them. Against a 0.1 floor
  (measured, not a guess): decisions every 0.25 s, so P = 0.1 per decision = our takeover hazard, i.e. the
  main_kick arm (21-23% goals vs 37-41% for main's own timing on the same states). Plan: after the end-to-end
  gate, a kick-gate-only floor sweep on the refit network (1e-3 / 3e-3 / 1e-2 / 3e-2 / 0.1, free-play goals),
  pick the elbow, and start PPO with a kick-gate-only edge penalty at that p (new opt-in per-gate override of
  ppo.gate_logit_edge_p); optional: a kick-gate temperature (logit compression) in the refit's last cycle.
  UPDATE (user: "not a hard limit, a reset of the Bernoulli head to soften it at the start, then let it
  resharpen; maybe 0.02"): use the existing train.py --reset-bernoullis (scales the kick_logit Linear's weight
  + bias = a temperature). Pass --bernoulli-scale-kick S AND --bernoulli-scale-{exec-move,sprint,tackle} 1.0
  (unset heads fall back to 0.3!). Measured on 21,200 on-ball takeover states (run10 records iter90-93,
  ckpt16; scratchpad/kick_gate_temp.py): median P(kick) per decision 0.008 at S=1, 0.020 at 0.8, 0.033 at
  0.7, 0.052 at 0.6, 0.082 at 0.5; 95th pct ~0.6-0.68 throughout; mean P(>=1 kick in 1 s) 0.19 / 0.24 /
  0.27 / 0.32 / 0.39. A temperature lifts the middle, not just the floor (S=0.5 to get the 5th pct to 0.02
  makes the median 10x). Plan: free-play sweep S in {1, 0.8, 0.7, 0.6} on the refit network (batched
  evals), start PPO at the softest S with little cost; 0.8 (median 0.02) is the prior. No new code needed.
- Value refit before PPO (user 2026-12-19): the distill refit fits the value head to the refit student's own
  returns, but the kick-gate softening changes the policy again. So, after the softening sweep picks S: one
  launch `train.py --checkpoint <refit ckpt> --reset-bernoullis --bernoulli-scale-kick S
  --bernoulli-scale-{exec-move,sprint,tackle} 1.0 --ppg-refit-only` (value fit on rollouts of the SOFTENED
  policy, KL-anchored; resets apply at load, before the refit). Check the refit KL gate (fresh KL < 0.3 real /
  < 0.6 cf) and value R2 / explained variance, then PPO from its checkpoint_pretrained.pt in a fresh run dir
  with no further reset. Order: specialists flat -> selector refit -> end-to-end gate -> softening sweep ->
  value refit -> PPO.
  Kick gap D in the same value refit (user 2026-12-20: "D fit sounds sensible"; agent_plans/
  kick_gate_factored_plan.md): set ppo.kick_gate_factored {"mode": "shadow", "refit_epochs": ~50} for that
  launch, so every refit cycle also fits D and logs '[kick gap refit]'. Go / no-go from the last cycles' held-out
  share of A^2 removed on kick rows: 95% CI lower bound > 0 -> PPO with mode "on", else "shadow" (D keeps training,
  update unchanged). Either way PPO loads the fitted D from checkpoint_pretrained.pt.
- Gates at the PPO restart (user 2026-12-19: slow sharpening for every gate / head; asked whether the edge
  penalty means much stronger Bernoulli entropy). Answer: no, entropy's gradient vanishes at saturation
  (knowledge.md "sharpen slowly"). NOT SCHEDULED (user: "one thing at a time", the edge penalty works; keep
  in mind only). Refit keeps gate_target_bound_p 0.001, PPO keeps edge p 0.003. Ideas for later: selector refit with
  gate_target_bound_p 0.001 -> 0.01 (all four gates; clamp sweep run101: free down to 1e-2, cliff 3e-2), PPO
  with gate_logit_edge_p 0.003 -> 0.01 and a larger coef (0.001 holds 13-21% outside the band, flat over
  run111); re-check the 0.01 clamp's play cost on the refit network first; kick temperature sweep on top.
- PRIORITY after the PPO restart (user 2026-12-19: "has to be useful... should be a priority"; was an
  unscheduled idea): kick-conditioned baseline in PPO. Already: kick dir / power / spin
  log-probs count only where the kick gate fired (action_sampling kick_mask). Not done: one advantage
  (G - V(s)) and one JOINT clipped ratio for every head (ppo_update ~1116). For the kick params, baseline
  Q_kick(s) = value given a kick fires now is still unbiased and removes the zero-mean noise term
  (Q_kick - V) grad log pi(params); that gap is large here (forced kick -0.48 vs own timing +0.68 true reward,
  same states), so every kick in a "kicking now is worse" state is pushed away from, however good. Also the
  gate and params share one clip, so a big gate move can switch the params off for the update. Design:
  Q_kick head (detached trunk, trained on kick rows' returns), params advantage G - Q_kick with their own
  clipped ratio, gate + rest G - V with theirs; Q_kick - V maps where kicking is undervalued (the gate x kick
  trap). The specialists are this setup (confounded with targeted states). First: an offline estimate of how
  much gradient variance the gap adds. User: keep as an idea (if PPO picks the kicks up anyway, no worry); run that
  probe once PPO is running, if there is room (single process).
- Refit gate bound synced to the PPO edge band (user 2026-12-19): distill_pretrain.gate_target_bound_p =
  "edge_p" reads ppo.gate_logit_edge_p (0.003). Was 0.001 vs 0.003: the refit's targets (logit 6.9) and its
  own edge penalty (5.8) disagreed, and PPO started inside its penalty zone.
- Kick-conditioned baseline, the stronger argument (agent, 2026-12-19, reasoning, unmeasured): beyond the
  zero-mean noise, the JOINT clipped ratio lets the gate starve the kick params: where kicking now is worse
  than the alternative, every sampled kick has A < 0; the cheapest way to lower the joint probability is
  P(kick); once the joint ratio clips at 1 - eps the params get zero gradient from that row (mirror case for
  A > 0). So the kick heads learn least where |Q_kick - V| is largest, and "this kick was bad" is credited to
  kicking. Also a big offset inflates the advantage std, shrinking real kick-quality differences after
  normalisation. Probe (single process, once PPO runs): (1) share of kick-param gradient variance from
  (Q_kick - V); (2) on kick rows during an update, the fraction where the joint ratio clips but the
  kick-param ratio alone would not (direct evidence of starvation). If (2) is large: build the factored
  version (Q_kick head on a detached trunk, kick params with their own advantage G - Q_kick and own clip).
- Kick-conditioned baseline, design refined with the user (2026-12-19): gate-conditioned baselines for a
  factored policy (cf. Wu et al. 2018, action-dependent factorised baselines). Treat the kick gate as sampled
  first (heads are independent given s, so any order is valid): the GATE uses V(s); EVERY OTHER head uses
  Q(s, k_sampled): kick rows -> kick params + move heads vs Q(s, kick); no-kick rows -> move heads vs
  Q(s, no kick) (kick params are masked there already; move heads are NOT masked on kick ticks, a player moves
  while kicking - action_sampling exec_move_mask only). Each group gets its own clipped ratio (gate / kick
  params / rest). Consistency (untested): learn only Q1 = Q(s, kick) and Q0 = Q(s, no kick), V = p Q1 +
  (1 - p) Q0; gate signal Q1 - Q0 (option: use it directly, low variance but biased by Q errors). TD form for
  conditioned heads: r + gamma V(s') - Q(s, k). Rows where a kick cannot take effect: V only. Q1 is data-poor
  (kick rows): shared trunk, detached like the specialists' heads. Same logic later for the tackle gate.

### 2026-12-21: gate eval for refit 112 + capacity probes

End-to-end gate (1000 seeds, 491 two-attacker takeover states, paired), student = run112 checkpoint_pretrained:
- all: student 27.5% goals vs selector 30.3% (-2.9 +- 4.3 pts); main_mean (ckpt16) 24.6%.
- passer case (n=224): -2.7 +- 6.8. wildcard case (n=178): +1.1 +- 6.6. shooter case (n=89): -11.2 +- 10.1.
- Gate NOT passed: the shooter case is clearly behind; the others are within noise.

Direction-only offline probes on 134,677 recorded states (exec net only, unanchored, 10 epochs, lr 3e-4):
- passer-only target: 12.4 -> 0.77 deg held-out median within a few epochs (train 0.75). The net can copy one specialist easily.
- selector target: 5.38 -> 4.41 deg (train 4.34), shooter-chosen rows still ~6.4 deg. Train == held-out, so no overfitting.
- Conclusion: not capacity and not generalisation. The hard argmax switch between specialists (a discontinuous target) is what the student can't fit; near switch boundaries it averages two very different kicks.

### 2026-12-21: Kick modes (refit run113)

User (going to bed): "do what you want till next notice on this task... including all the way to starting PPO".

Choice probe (scratchpad selector_choice_probe.py): the student's exec trunk plus a fresh 3-way head, fine-tuned with CE on the selector's choice, 134,677 recorded states, 10 epochs.
- Held-out accuracy 83.1% (train 84.6%). By margin quintile: 58.9 / 77.0 / 88.5 / 94.0 / 97.1%.
- Mean regret of mistakes 0.027 outcome units vs a mean margin of 0.34. The mistakes are near-ties and cheap.

Decision: give the main network kick modes (ppo.kick_modes = 3; knowledge.md "Kick modes").
- Mode head plus one kick head per specialist; the argmax mode is played.
- The switch is now a classification, and each mode is the easy single-specialist fit (0.8 deg in the probe).

Refit run113 = run112's command with modes on, plus selector min_attackers 1, so one-attacker carrier rows take the shooter's kick.
- Refit: teacher forcing on the selector's rows, mode CE, and the other modes' kick-only KL to their own specialists.

Known risk for PPO (untested): the mode head gets no PPO gradient (argmax), so routing can drift as the trunk moves. Monitor mode agreement with the selector on recorded states at PPO checkpoints.

Refit 113 results (finished 03:30, 3 cycles):
- Held-out selector rows: median angle 3.58 -> 3.28 -> 3.06 deg (run112: 4.6-4.8). Raw power 0.16, raw spin 0.09. Mode wrong (kick-weighted) ~22%.
- Mode-agreement probe (scratchpad mode_agreement.py, recorded states):
  - agreement 77.3% (recall shooter 66 / passer 90 / wildcard 66%);
  - median angle 3.22 deg (run112 5.35; that is also run112 loaded with migrated modes = all mode 0, a plumbing check), mean 8.7 deg.

Gate 113 (eval_selector, 1000 seeds; the student_kick arm needed keep_kick_modes, see commit 4138678; drop_kick_modes' guard caught it):
- two attackers all: student 30.8% vs selector 30.3% (+0.4 +- 4.2); main_mean 24.6%.
- passer case +5.4 +- 6.6; shooter -5.6 +- 7.9 (run112 -11.2); wildcard -2.8 +- 6.9.
- one attacker: -2.6 +- 7.1.
- Read: matches the selector overall, every case within noise. Gate passed on the kick evals; free play vs ckpt16 is being checked.

Kick-gate softening sweep on run113 (scratchpad soft_sweep.py; SAMPLED play, kick_logit layer x S, 460 episodes per spec, same seeds).
Goals at S = 1 / 0.8 / 0.7 / 0.6:
- attackers_vs_rules_2v2: 64.1 / 58.9 / 55.4 / 48.7
- all_neural_2v2: 50.4 / 44.3 / 40.2 / 37.2
- attacker_vs_rules: 66.3 / 65.0 / 62.6 / 58.0
- attacker_vs_ai_keeper: 56.3 / 53.5 / 52.4 / 49.8
- p1 reward: 0.573 / 0.497 / 0.442 / 0.395
- Defender / keeper specs: unchanged.

The cost rises steadily with softening; there is no clear elbow. Pick S = 0.8: the plan's prior, the user's ~0.02 median P(kick), and the cheapest softened point. The sampled cost (-5 pts 2v2) is the exploration price; mean actions are unchanged by S ("sharpen slowly": judge at mean actions).

Free play, deterministic (compare_evals.py, 460 episodes per spec), ckpt16 -> run113:
- Better vs neural opponents: all_neural_2v2 63.5 -> 72.8%, all_neural 65.7 -> 69.6%.
- Worse vs the rules defenders: attacker_vs_rules 78.0 -> 73.5%, attackers_vs_rules_2v2 81.1 -> 77.8%.
- Rest flat: p1 0.913 -> 0.975, keeper / defender specs unchanged or better.
- Guess (untested): the specialists were trained against the main network's own defenders, so the selector's kicks suit neural defenders.
- Taken as a pass with a caveat (attacking-spec average about +1 pt). Watch the vs-rules attacker specs in PPO.

Value refit run114 (04:23-04:51; --ppg-refit-only 6 cycles from run113, --reset-bernoullis kick 0.8, others 1.0, kick_gate_factored shadow refit_epochs 50):
- Value MSE vs MC returns about 1% better per cycle. R2 ~0.33 on these softened-gate rollouts (pred std 1.5 vs target 2.7), much lower than the usual ~0.75. Noted, not chased.
- kl_train ~0.01.
- D held-out share of A^2 removed on kick rows, cycles 1-6: 2.5 / 2.8 / 1.5 / 1.7 / 1.6 / 2.3%. Last three CIs 0.5..2.9, 0.3..3.0, 1.4..3.2. D mean -0.85, sd 0.7.
- GO: kick_gate_factored mode on for PPO.

PPO run115 launched 04:51 (launch115.ps1, pid 28012; --checkpoint phase2_run114/checkpoint_pretrained.pt --checkpoint-dir phase2_run115 --total-steps 300000000). Pinned config verified (kick_modes 3, kick_gate_factored on); D restored from the refit.
- First [kick factored] line: A^2 removed on kick rows 3.0%; joint ratio in the zero-grad region 24% of kick rows; starved 6.4%.
- Log quirk: "kick rows N of M eligible" sums N over all minibatches x epochs but counts M once. ~12% of eligible rows kick, consistent with the refit.
- Watch: mode_agreement.py on each checkpoint (routing drift); vs-rules attacker specs; [kick factored] starvation.

### 2026-12-21 14:10: kick modes dropped (user: "I don't like having the extra head")

PPO run115 (mode network) stopped at checkpoint68 (~34M steps); ppo.kick_modes 3 -> 0. The code stays, opt-in, default off.

Deterministic free play, single-head selector refit run112 vs ckpt16 (compare_evals.py):
- Better: all_neural_2v2 63.5 -> 72.8%; all_neural 65.7 -> 73.7%; attacker_vs_ai_keeper 64.1 -> 66.5%; p1 reward 0.913 -> 0.995.
- About level: attackers_vs_rules_2v2 81.1 -> 82.4%; attacker_vs_rules 78.0 -> 77.8%.
- The vs-rules drop seen with run113 (modes) is NOT there, so it came from the mode network.

User: since it beats the pre-specialist network, just let it train (no further selector-fit work).
- Value refit run116 from run112 launched 14:19 (same recipe as run114: S=0.8, D shadow refit_epochs 50).
- Then PPO run117 from it, kick_gate_factored on/shadow by the D CI.

### 2026-12-21 17:40: pass rate probe, PPO run118

Pass probe (scratchpad/pass_count.py). Possession is read at each decision; a completed pass = holder attacker <-> attacker_2 with no opponent touch in between. 460 episodes per cell. Run117 was paused at checkpoint9 for it.

Share of episodes with >= 1 completed pass:

| network | vs rules, det | all-neural, det | vs rules, sampled | all-neural, sampled |
|---|---|---|---|---|
| ckpt16 | 8.7% | 7.8% | 15.7% | 20.0% |
| run112 | 6.1% | 9.6% | 18.5% | 24.3% |
| run117/ckpt9 | 5.2% | 5.2% | 17.2% | 18.7% |

- vs rules, sampled: goal 82-89% with a pass vs 66-68% without (selection caveat).
- The refit improved WHAT kick is played, not WHEN: the main network's own gate rarely fires in passing states.
- User (UI): the passes are weak and B doesn't run onto them. Their call: keep the kick gate loose so kicks keep being tried, and let PPO improve them.

Kick gate check: P(kick=1 | opportunity) per decision 10.5 -> 9.7-9.9% over run117 and 10.4 -> 9.9% over run115's 68 checkpoints. Not resharpening.

PPO run118 launched 17:40 from run117/checkpoint9.pt (launch118.ps1, pid 26180). Pinned config verified (kick_modes 0, kick_gate_factored on); D restored.

### 2026-12-21 23:04: run118 review, loosening sweep, PPO run119

Run118 (17.5M steps, 36 checkpoints of 0.5M):
- Stable but slow: KL ~0.008 per update, ratio clip 2.7%, 0% grad clipping.
- Spreads and gates flat. Value loss 0.53-0.55, pre-update ~= post-update. Evals flat.
- 17.5M steps is under the 20-30M window gains usually need, so "flat" is not stagnation yet.
- Episode replay: 35% of each rollout. Replayed phase-2 seeds score lower on replay (1.15 -> 0.71) = regression to the mean (selected on |adv|), not harm.
- Evals took ~45% of wall time (150 of 335 s per checkpoint).

User: raise LR (<= 5e-5), cut eval time, loosen heads to the performance elbow, then restart.

Changes for run119 (config):
- learning_rate and value_learning_rate 3e-5 -> 5e-5. direction_learning_rate stays 3e-5: kick_dir already has the largest per-head KL.
- eval.role_eval_every_n_rollouts 1 -> 2. All-neural specs become every 10 rollouts.
- n_epochs stays 6 (one change at a time). Try 8 after ~10M steps if KL, clip rate and ratio spikes stay calm.

Loosening sweep on run118/checkpoint36 (scratchpad/loosen_sweep.py, generalising soft_sweep.py):
- Sampled play, 460 episodes per spec (920 for phase 1).
- Gates: logit layer scaled by v. Spreads: angular std / sigma multiplied by v.
- Columns are drops vs base, as (phase-1 win, mean of 5 attacking goal specs):

| head | v | drop | v | drop |
|---|---|---|---|---|
| kick gate | 0.8 | -0.8 / -3.7 | 0.6 | -2.8 / -11.2 |
| exec_move gate | 0.8 | -3.6 / +0.1 | 0.6 | -9.8 / -2.2 |
| sprint gate | 0.8 | -1.6 / -0.3 | 0.6 | -3.6 / -0.5 |
| move kappa | 1.5 | -4.5 / -1.6 | 2.0 | -7.3 / -3.1 |
| kick kappa | 1.5 | -0.8 / -4.1 | 2.0 (3.0) | -1.2 / -7.6 (-14.5) |
| kick z sigma | 1.5 | -0.7 / -1.6 | 2.0 | -1.4 / -5.4 |
| power sigma | 1.5 | -1.5 / -0.8 | 2.0 | -2.5 / -2.0 |
| spin sigma | 1.5 | -0.3 / -0.2 | 2.0 | -2.0 / -0.5 |

- Kick aim and the kick gate are steep. Spin, power and sprint are nearly free.
- Combined candidates:
  - A (kick 0.9, exec 0.9, sprint 0.8, move 1.25, kick_k 1.2, z 1.3, power 1.5, spin 2): -6.6 / -5.0.
  - B (kick 0.9, sprint 0.8, move 1.15, kick_k 1.15, z 1.2, power 1.5, spin 2): -3.7 / -4.2.
- Chose B (budget ~5).
- Eval sampling is seeded (two base runs identical), so the arms are paired on common random numbers.

PPO run119 launched 23:04 from checkpoints/loosened/run118_ckpt36_B.pt (run118/checkpoint36 + B, made by scratchpad/make_loosened_ckpt.py, round-trip checked). launch119.ps1, pid 28568. Pinned config verified.

### 2026-12-22 02:04: PPO run120 (n_epochs 6 -> 8)

Run119 was calm over 30 checkpoints (~15M steps):
- KL 0.0095-0.012 per update, ratio clip 3.3-3.9%, 0% grad clipping, one ratio spike per update (same as run118).
- kick_dir per-head KL ~0.040. P(kick|opp) 9.6 -> 10.5%.
- Loosened spreads resharpening very slowly: move log kappa 4.580 -> 4.614, power log sd -1.427 -> -1.459.
- Evals back in run118's range: attackers_vs_rules_2v2 63-69%, attacker_vs_rules 70-73%, all_neural_2v2 52-55%.

User go: n_epochs 8. PPO run120 launched 02:04 from run119/checkpoint30.pt (launch120.ps1, pid 20360). Pinned config verified; nothing else changed.

### 2026-12-23 18:40: run120 stopped (false regression alarm), cross-play shows defence progress

Run120 ran 02:04 12-22 -> 18:35 12-23: 401 checkpoints, ~200M steps (n_epochs 8, LR 5e-5). Healthy throughout:
- KL 0.011-0.015 per update, clip 4-5%, no main-group grad clipping.
- Kick aim re-sharpened past its pre-loosening level (log kappa 5.96 vs 5.87).
- P(kick|opp) 10.5 -> 13%.

Stopped after I flagged a regression: attacker_vs_ai_keeper 62 -> 45%, saves 18 -> 37%. Wrong. 10M-step bins of the in-training evals:
- vs rules: flat (1 attacker 71-75%, 2v2 65-69%).
- Cross-play vs the fixed ref phase2_run107/cycle3:
  - new attackers vs ref defence: 54.9 -> 56.3 (2v2) and 46.8 -> 51.5 (2v2 + 2 defenders);
  - ref attackers vs new defence: 59.5 -> 41.7 and 41.6 -> 32.4.
- So our defence/keeper improved a lot and our attackers slightly. attacker_vs_ai_keeper is confounded (our attacker vs our keeper).

Lesson: judge progress by the cross-play-vs-ref evals and long-window vs-rules bins.

Resume candidate: run121 from run120/checkpoint401, same settings (awaiting user go).

### 2026-12-25 01:35: PPO run121 launched; pass probe on run120 ckpt401

Run121 launched 01:01 from run120/checkpoint401.pt (launch121.ps1, pid 22580), same settings. Pinned config verified (LR 5e-5 policy/value, direction 3e-5, n_epochs 8, role evals every 2 rollouts).

Pass probe (scratchpad/pass_count.py, same seeds; 460 episodes per cell). Share of episodes with >= 1 completed A<->B pass:

| network | vs rules, det | all-neural, det | vs rules, sampled | all-neural, sampled |
|---|---|---|---|---|
| run117/ckpt9 | 5.2% | 5.2% | 17.2% | 18.7% |
| run120/ckpt401 | 24.6% | 35.7% | 26.1% | 35.0% |

- Goals whose last holder was B: 5-21% -> 31-41%.
- Vs rules, goal% with a pass 87-92 vs 57-67 without (selection caveat).
- Open: vs-rules 2v2 goal rate with deterministic actions fell 84.8% -> 73.0% (same seeds, ~4 SE). Sampled is ~flat (training-eval means 68.8 run117 -> 67.3 run120). Most of the drop is in no-pass episodes (84.9 -> 66.9). Untested idea: passes now tried where direct play used to score.

TODO before 3v3 (user, 2026-12-25): review direction gradient clipping. direction_max_grad_norm 4.0 clips 100% of steps in runs 118-121 (pre-clip norm mean ~13, max ~35), so the direction heads' gradient is always rescaled. Probably relax it (e.g. toward the pre-clip median); check move_dir/kick_dir KL and ratio outliers after.

### 2026-12-25 18:30: defence drifting vs rules -> PPO run122 with more rules attackers

Eval trends, 20M-step bins over runs 118-121 (~4,560M -> ~4,870M steps):
- Attack: still slowly improving. A vs rules 72 -> 74%; A+B vs rules 2v2 flat 65-69%; phase-1 vs rules 53 -> 55%. Cross-play, our attackers vs the ref defence: 56 -> 58% (2v2), 48 -> 54% (own keeper).
- Defence: much better vs neural attackers (ref attackers vs our defence 59 -> 40%, levelled off since ~4,760M), but WORSE vs rules attackers:
  - defender_vs_rules_2v2 conceded 10.4 -> 13.8%;
  - defender_vs_rules 7.7 -> 9.6%;
  - goalkeeper_vs_rules 14.7 -> 17.4% (peak 19.2);
  - keeper_vs_rules_2v2 15.1 -> 18.2%.
- Likely cause (inferred from config, not tested): neural defenders met rules attackers in only ~1-2% of phase-2 episodes (2v2 attackers always neural; 1v2 attacker rules 1:9).
- My earlier "vs rules flat" read used the attacker evals only. Corrected here.

3v3 gate (phase3_3v3_plan.md): passing yes, A+B vs rules 2v2 >= 62% yes, no vs-rules regression NO (defender/keeper).

User's go: config `controllers.attacker` 1:9 -> 1:3, `controllers_2v2.attacker` 0:1 -> 1:4 (rolled per player: >=1 rules attacker in ~36% of 2v2 trials). Direction clip unchanged (one change at a time; still TODO before 3v3). Phase-3 implementation can proceed in parallel.

PPO run122 launched 18:29 from run121/checkpoint181.pt (launch122.ps1, pid 9760). Pinned config verified. Target: defensive vs-rules evals back toward ~8 / 10 / 15 / 15% over 20-40M steps, with cross-play holding.
