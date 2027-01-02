# Phase 3: 3v3 play-out (plan, 2026-12-17; not implemented)

Agreed with the user (2026-12-17) after PPO run100 held 2v2 passing (agent_plans/passing_2v2.md part 13).

## Goal
Two keepers plus two outfield players a side, played out for up to ~60 s. Either team attacks and defends; outfield turnovers do NOT end the trial. Same network, weights carried over from phase 2.

## Steps
1. **2v2 + own keeper (phase 2).** Add the attacking team's keeper to the 2v2 trial.
   - First probe: does an own keeper ~50 m away change A/B behaviour at all? Measure the action KL and the pass watch, with the keeper shown vs its slot marked not existing.
   - If it does, refit so the attackers behave as now. Untested idea: the teacher is run100 with the own keeper's slot hidden (exists = 0); the student sees the full scene. Needs a teacher-observation hook in distill_pretrain.
   - Do NOT use the hiding trick for a second defender: it would teach ignoring a real defender.
2. **Second defender (phase 2).** Still a trial (ends on turnover), 3 a side. Phase 2 gains optional players.
3. **Phase 3, 3v3 play-out.** Replace the PHASE_3_PASSING stub.
   - No restarts (the engine has none, engine/knowledge.md). The trial ends on: goal; either keeper holding the ball; ball out; offside; timeout (~60 s). Outfield turnovers play on.
   - Rewards zero-sum by TEAM, not by role:
     - goal ±4;
     - keeper holding small (a save is real defending; a back-pass to one's own keeper roughly neutral);
     - ball out small and negative for the team that put it out (smaller for a shot over the goal line than for a ball into touch);
     - offside small.
   - Weak shaping (user agreed: very weak):
     - per-step possession for the team that last touched the ball (`Ball.last_touched_by_player_id`, written only by real possession). Keep the 60-s total well below a goal, e.g. 0.02/s -> 1.2 vs 4.
     - ball-progress potential on ball position only, zero-sum between teams, NOT gated on possession (phase 1: possession-gated progress stops telescoping and can be farmed; see env/reward.py header). Use the gamma-correct form gamma*Phi(s') - Phi(s).
     - optional keeper-outside-box per-step penalty, mild and distance-scaled. Off at first.
   - Task id 3: its one-hot input weights are untrained; initialise them from task 2's column.
   - Keep phases 1-2 in the phase mix against forgetting.
   - Per-role BC sources (bc_sources.py) are keyed by role; revisit for team-symmetric play.

## Open questions (untested)
- **GAE lambda.** gamma 0.99 at 0.24 s/decision looks ~24 s ahead. lambda 0.96 (gamma*lambda 0.95) sums only ~5 s of real rewards before trusting the value net (R2 ~0.75, noise-limited). Measure before changing: the advantage of passes that lead to goals, on a stored rollout at lambda 0.96 / 0.98 / 0.995 (as scratchpad adv97.py).
- **Timeout.** Check whether a timeout is treated as truncation (bootstrap from value) or as a true terminal before going to 60 s episodes.
- **Cost.** Rollouts with 6 neural players and 60 s episodes are much slower per episode.

## Step 1 results (2026-12-17)

Builder: `attacking_keeper_prob` (build_1v2_scenario; `keeper_att`, Team.LEFT, rules StagedGoalkeeperAI in his own goal, own seeded stream; default 0) and the 2v2 viewer's "Own keeper" toggle. The role env leaves him out of `episode_roles`: no reward, no labels, always rules.

**The network reacts to an own keeper** (scratchpad `ownkeeper.py`, run100 checkpoint 45, all network, the same 100 seeds per tier, keeper present vs absent):

| tier | goals: absent / with own keeper | after A's first kick, B first: absent / with |
|---|---|---|
| training | 70% / 58% | 22 / 1 |
| hard | 51% / 32% | 53 / 13 |

Per decision, keeper visible vs hidden on the same state:
- Hard tier on the ball: |dP(kick)| mean 0.18 (p99 0.98), kick direction 24°.
- Value |dV| ~0.43-0.68.
- Off the ball: move direction p99 ~100°.

The noise floor (same state, slots reshuffled) is exactly 0: the network is permutation invariant, so all of this is the keeper. A passes far less and scores far less when his own keeper is on the pitch.

**Teacher hook:** masking the keeper's slot (`distill_pretrain.hide_attacking_keeper`) gives heads identical to removing him from the match (maskeq.py on run100; also a test on a random network). The opt-in `distill_pretrain.teacher_hide_attacking_keeper` shows the teacher every row with the attacking keeper hidden, at both places the teacher runs (teacher_anchor, kick_only_counterfactuals).

**Next:** refit with `attacking_keeper_prob` ~0.5 in phase-2 trials. Teacher and student both start from a run100 checkpoint, teacher_hide_attacking_keeper on; then the probe again, then PPO. The refit is a multi-process collection, so it cannot run next to run100.

### Refit run101 (2026-12-17, from run100 checkpoint 53; run100 stopped there with the user's go-ahead)

Six cycles; phase-2 real KL to the keeper-blind teacher after each: 0.0196 / 0.0126 / 0.0083 / 0.0119 / 0.0097 / 0.0066 (before cycle 1: 2.43). Snapshots cycle1-4 and cycle6 (cycle 5 was overwritten before it was copied).

Own-keeper probe, 100 matches per tier, same seeds (goals / B first after A's first kick):

| | hard | training |
|---|---|---|
| run100 ckpt 53, no own keeper | 47% / 57 | 70% / 21 |
| run100 ckpt 45, with own keeper | 32% / 13 | 58% / 1 |
| run101 cycle 6, no own keeper | 46% / 59 | 70% / 23 |
| run101 cycle 6, with own keeper | 46% / 61 | 70% / 22 |

Per decision, keeper visible vs hidden:

| | before (run100 ckpt 53, hard) | after (cycle 6) |
|---|---|---|
| A/B on the ball: \|dP(kick)\| | 0.20 | 0.002 |
| A/B on the ball: kick direction | 22° | 0.2° |
| A/B on the ball: \|dV\| | 0.61 | 0.02 |
| defender: \|dV\| | 0.83 | 0.04 |
| keeper: \|dV\| | 0.44 | 0.03 |

The refit worked: play is the same with or without the own keeper, and the same as run100 without him. Cycle 1 alone had done most of it; its 39% vs 45% hard-tier gap was seed noise (48% on the first 50 seeds).

## Step 2: the second defender (2026-12-17)

Code: `build_1v2_scenario(second_defender_prob, second_defender_passive, second_defender_only_with_second_attacker=True)`
adds `defender_2` (Team.RIGHT) at a uniform spot in the defended box (16.5 m x +-20.16 m), own seeded stream,
appended last (seed-invariant, tested). Phase 2: `defender_2` -> role "defender", optional player; trials with
him get no pass-teacher labels (the pass model knows one defender: `len(outfield) != 1` -> no label). Evals
`all_neural_two_defenders_2v2`, `all_neural_train_tiers_two_defenders_2v2`; every older spec pins him off.
UI: 2v2 viewer "Second defender" picker; new "Phase 2: as trained" viewer (the run's pinned curriculum.phase2,
every trained role on the checkpoint, trial-shape picker).

Probe (run101 cycle6, all network, 200 paired seeds, goals / B first after A's first kick):

| tier | off | passive (visible, standing) | ghost (body there, hidden from obs) | live (network) |
|---|---|---|---|---|
| training | 65% / 48 | 60% / 36 | 66% / 52 | 48% / 35 |
| hard | 46% / 125 | 39% / 108 | 49% / 139 | 28% / 109 |

The passive drop is entirely the networks reacting to SEEING him (ghost = baseline), so no hide-him refit:
PPO. Live, he wins the ball in 15-25% of trials; passing survives.

PPO run102 (from run101 cycle6, defender_2 in half the 2v2 trials) was stopped at checkpoint 4 for:

## Gate saturation and the gate edge penalty (2026-12-17)

Run101 cycle6's execution gates sit far past any useful probability: e.g. A/B on ball move/sprint logits
median +13 (70-75% of rows past +-9.2), defender/keeper kick near a loose ball median -13, tails to -40..-50.
Such a gate is never sampled the other way (P ~1e-9..1e-20), so PPO cannot explore it; the entropy bonus's
gradient ~p(1-p) cannot pull it back. Clamping the gates at sampling time (gateprobe.py), same 200 seeds:

| P bound (logit) | 2v2 hard | 2v2 training | 3v3 hard |
|---|---|---|---|
| none | 46% / 124 | 64% / 47 | 28% / 110 |
| 1e-4 (9.21) | 46 / 124 | 65 / 47 | 28 / 109 |
| 1e-3 (6.91) | 44 / 124 | 66 / 47 | 26 / 114 |
| 3e-3 (5.81) | 44 / 123 | 64 / 48 | 28 / 111 |
| 1e-2 (4.60) | 44 / 122 | 60 / 49 | 28 / 111 |
| 3e-2 (3.48) | 32 / 119 | 48 / 53 | 20 / 110 |
| 0.1 (2.20) | 19 / 110 | 20 / 67 | 8 / 111 |

Elbow between 1e-2 and 3e-2; chosen P = 1e-3. Implemented (opt-in): `bc.gate_logit_edge_penalty`
(soft, zero inside +-logit(1-p), every row, PPO + distill; `ppo.gate_logit_edge_penalty_coef` 1e-3,
`gate_logit_edge_p` 1e-3; `[gates]` log line) and `distill_pretrain.gate_target_bound_p` (caps only the four
gate targets; decision heads incl. pass untouched). Whether it makes learning faster / more interesting is
untested: that is what run104 is for.

Refit run103: run101 cycle6 into itself, gates capped at 1e-3, 4 cycles (KL to the capped targets before
training: 0.011). Then PPO run104 from run103 cycle4 with the penalty on and a heavier 3v3 mix (user):
phase mix 1:0.25 2:0.75; B 0.9, defender_2 0.9, defending keeper 0.9, own rules keeper 0.75 -> defender_2 in
~61% of episodes, A+B vs two defenders + keeper ~55%, all six players ~41%.

## 2026-12-18: refit run107 -> PPO run104 -> run108 (live), eval changes

- Refit run103 ran out of RAM (aggregate_cycles 2 stacked 1.9M rows; another project's runaway node
  process took 72 GB at the same time). Re-done as run107 from run103/cycle1: no row aggregation,
  400k rows, batch 8000, 10 epochs, gate penalty 0.01 for the refit only; ~3.5 min per cycle.
  run107/cycle3: play unchanged (2v2 hard 46% / training 60% / 3v3 hard 28%), gate logits past
  +-12 down from ~30% of rows to <1% (pooled 2v2 hard); 30-40% still sit just past +-7.
- PPO run104 from run107/cycle3 (gate penalty back to 1e-3; mix B 0.9, defender_2 0.9, defending
  keeper 0.9, own rules keeper 0.75; phase mix 1:0.25 2:0.75). Stopped at checkpoint 7 to change evals.
- Evals were ~79% of wall time (10.7 of 13.5 min per checkpoint). New opt-in eval keys:
  eval.role_eval_every_n_rollouts, eval.role_eval_every_n_by_spec (all-neural self-play specs every
  5th rollout), eval.cross_checkpoint_eval (current attack vs a reference checkpoint's defence and
  the reverse; reference phase2_run107/cycle3.pt), phase-1 snapshot evals every 10th.
  Checkpoints now ~5.5 min (light) / ~16 min (full evals every 5th).
- PPO run108 from run104/checkpoint7 (launched 2026-12-18 12:22, log in the session scratchpad
  ppo108.log). User: let it do ~100M steps (to step ~4,620.5M, ~25 h) and then evaluate.
  At checkpoint 11: fixed evals flat (attackers_vs_rules_2v2 69-71%), gates still falling,
  B-first 84%. Cross-checkpoint on all_neural_own_keeper_2v2: plain 41.1%, current attack vs old
  defence 45.9%, old attack vs current defence 47.0% -- possible self-play co-adaptation (each side
  tuned to the current opponent), ~1.5-1.8 SE, first reading; watch it. Missing piece: an
  old-vs-old baseline on the same seeds (compute once, cache) at the next restart.

## Before phase 3 (added 2026-12-18)

### Gate to step 3 ("the phase-2 PPO went well")
- Passing not wiped out (user 2026-12-18: some decline is fine; the gate edge penalty should help and the refit code is the fallback). For reference: B-first on the 2v2-hard pass watch ~80-89% (n ~55 passes per 100 matches);
  attackers_vs_rules_2v2 (460 ep) not below ~62% (run108: 66-73%).
- No regression on the vs-rules role evals (attacker ~74%, defender concedes ~8%, keeper ~13%,
  phase 1 ~55% win).
- Ideally real improvement: the 3v3-style trials (rollout full-3v3 goals ~31-33%) or the
  cross-checkpoint evals moving. As of run108 checkpoint 26 (~13M steps) nothing has moved.
- Open flag: clamp-sweep baseline on run108/checkpoint26 (unclamped, 200 paired): 2v2 hard
  36% goals / B-first 103, vs 46% / 130 at the PPO start (run107/cycle3). ~2 SE, matches the slow
  pass-watch drift; the 460-ep vs-rules evals do not show it. Check before calling PPO good.

### Gaps for step 3 not in the list above
- **Both keepers neural.** keeper_att is a rules AI in phase 2; the network's goalkeeper role has only
  ever defended. Keeping goal for the team in possession (receiving a back-pass, distributing) is new
  for it. Untested; consider a phase-2 stage with keeper_att neural (goalkeeper role, own reward row)
  before phase 3, or watch it closely there.
- **No pass labels with a second defender.** PassModelExpert._pass returns None unless exactly 1 mate,
  1 outfield opponent and 1 keeper, so 3v3 has no pass teacher; passing there rests on PPO alone.
- **Eval cost.** 6 neural players x ~60 s episodes: use the new eval cadence keys
  (eval.role_eval_every_n_rollouts / role_eval_every_n_by_spec) from the start; consider overlapping
  the next rollout's collection with the evals (untested, real loop change).
- **Cross-checkpoint baseline.** Add an old-vs-old line (reference vs itself on the same seeds,
  computed once and cached) so the cross numbers have their own baseline.

### Gate edge 1e-3 -> 3e-3, kick-spread floors -> PPO run109 (done 2026-12-18)
- User: likely fine to loosen the edge to 3e-3 (logit +-5.8) for more exploration, coef stays 1e-3.
  Yesterday's clamp sweep (run101/cycle6) cost nothing down to 1e-2, elbow at 1e-2..3e-2.
- Re-checking the clamp on run108/checkpoint26 (none / 1e-3 / 3e-3; 2v2 hard, 2v2 training, 3v3 hard;
  200 paired). If 3e-3 is still free: restart PPO as run109 from run108's latest checkpoint with
  ppo.gate_logit_edge_p 0.003; the [gates] percentages jump at the switch (not comparable).
- Clamp check on run108/checkpoint26 (goals % / B first, 200 paired): 2v2 hard 36/103, 36/104, 36/102;
  training 56/40, 57/41, 57/41; 3v3 hard 16/105, 20/107, 18/104 (none / 1e-3 / 3e-3). 3e-3 is free.
- Kick-spread sweep (same checkpoint, global kick spread overridden at inference; goals % / misses):

  | | 2v2 hard | training | 3v3 hard |
  |---|---|---|---|
  | sideways as trained 2.3 deg | 36/7 | 56/17 | 16/4 |
  | 3 deg | 33/15 | 58/15 | 22/5 |
  | 4 deg | 36/17 | 56/25 | 16/11 |
  | 6 deg | 28/20 | 54/22 | 16/13 |
  | 9 deg | 26/27 | 44/33 | 14/21 |
  | 13 deg | 19/33 | 34/47 | 12/16 |
  | elevation as trained 4 deg | 36/7 | 56/17 | 16/4 |
  | 6 deg | 36/10 | 60/17 | 20/4 |
  | 8 deg | 38/13 | 55/18 | 18/5 |
  | 12 deg | 32/29 | 52/32 | 18/10 |
  | 16 deg | 30/33 | 45/41 | 18/19 |

  B first unaffected throughout. Elbow ~4 deg sideways, ~8 deg elevation. Floors set at 3 deg
  (kick_dir_log_kappa_max 5.899229) and 6 deg (kick_dir_z_log_std_min -2.258296).
- ent_move_dir_weight 4 -> 3 (move spread ~5 deg and widening; user: slightly less pressure).
- PPO run109 launched 16:17 from run108/checkpoint29 (step 4,535,022,410) with all of the above
  (commit e31b07f). Plan: run to ~100M steps past run108's start (~4,620M), then a full evaluation.
- CORRECTION (17:48): the run109 "floors" were hard clamps in forward() with the raw parameters
  still at 2.26 deg / 3.98 deg, so their gradient was zero and the spread was frozen at 3 / 6 deg
  (kick_dir analytic KL split 0.0000). The user wanted a reset, not a clamp. Stopped run109 at
  checkpoint 11 and started PPO run110 from it with --reset-dir-log-std: kick inits 3 / 6 deg,
  move_dir init pinned to its current value (no-op), bounds back to 8.006 / -5.0 (commit b4aa98e).
  run110 checkpoints 1 -> 8: sideways 2.999 -> 3.007 deg, elevation 5.96 -> 5.92 deg (moving, slowly).

### defender_2 field spawn -> PPO run111 (2026-12-18)
- Box-only defender_2 cost ~14 points (run110: all_neural_2v2 54% vs two_defenders 40%; training
  tiers 39% vs 26%). User: spawn him anywhere within 65 m of his goal, more useful for 3v3.
- New scenario kwarg second_defender_field_prob (own seeded stream; box trials unchanged; test added).
  Set to 0.5 for training AND evals (user's call: same mix), so two_defenders eval numbers from
  run111 on are not comparable with earlier runs. Attackers start 18-40 m out, so many field spawns
  are behind the ball (recovering runs).
- PPO run111 from run110/checkpoint14 (step 4,547,540,638), 19:38, no spread reset (commit f21eee7).
- Finding (run111/checkpoint4, 200 paired 3v3-hard matches, all-network): with defender_2 outside the
  box A hardly passes. B first to the ball in ~15% of matches (between A and goal 18%, 0-15 m behind A
  13%, >15 m behind A 15%) vs ~50% with him in the box. Goals 21% box-only vs 26% field-only (A
  dribbles and shoots instead). Untested guess: unfamiliar inputs (he was only ever in the box); may
  recover with training. The watchdog re-runs the probe (scratchpad d2field.py, FP=1) every ~10th
  run111 checkpoint.
- **Fallback if it doesn't recover: a passing refit with defender_2 present** (user 2026-12-18; the
  gate edge penalty and entropy may already help passing come back without one). Two routes, both
  untested:
  1. Distill refit as run107, with defender_2 trials in the rollouts and the teacher shown the obs
     with defender_2 removed (as d2probe.py's GHOST mode), so it gives its 2v2 pass decisions. Risk:
     the teacher is blind to him and may pass into him; maybe only where he is far from the ball and
     the pass line.
     User's refinement (2026-12-18): play the games through and only refit on the ones where the
     teacher does better than the student. Sketch (untested): same seed, two arms -- attackers run by
     the ghosted teacher vs by the student (defenders/keeper the same in both) -- and keep the
     teacher's rows only from trials where its arm scores and the student's doesn't. The sim is
     stochastic (kick error, tackles), so a single paired outcome is noisy: play each seed K times
     per arm and keep seeds where the teacher's goal rate beats the student's by a margin (or weight
     rows by the difference). Cheaper variant: compare per-decision with the student's value net
     (keep teacher actions whose resulting state value beats the student's), but value R2 is only
     ~0.75, so outcome filtering first.
  2. Extend PassModelExpert._pass beyond exactly 1 mate / 1 outfield opponent / 1 keeper (see "No
     pass labels with a second defender" above) and refit on expert labels. Also covers phase 3.

## Step 3 implemented (2026-12-26, branch phase3-playout)

User's go 2026-12-26 (phase 2 passed the gate after run122's rules-attacker mix fixed the defensive drift).

Code:
- `ai/curriculum/phases.py` PHASE_3_PLAYOUT replaces the PHASE_3_PASSING stub.
  - Roles keep their phase-2 names, plus the attacking keeper as the new trained role `goalkeeper_att`.
  - New phase field `attack_roles` (the side on the ball at the start; default {"attacker"}, so phase 2 is unchanged).
  - Evals: all_neural_3v3, attack_vs_rules_3v3, defence_vs_rules_3v3.
- Scenario `3v3_playout` (ui/scenarios.py): the phase-2 builder with every optional player present.
  - New ScenarioDefinition flag `playout`, forwarded to detect_trial_outcome.
- `ai/env/outcome.py`:
  - detect_trial_outcome(playout=True): outfield turnovers play on; after the ball is released, either keeper holding it ends the trial ("keeper_hold").
  - classify_playout_outcome / PLAYOUT_OUTCOME_KEYS, from the attacking team's view: goal / conceded; saved / def_keeper_back / att_keeper_save / att_keeper_back (save = the last possessor before the keeper was an opponent); shot_off_target / attacker_out / def_shot_off_target / defender_out (charged to the last possessor's team); offside / def_offside; timeout.
- `ai/env/role_env.py`:
  - tracks the previous possessor (passed to every classifier);
  - opt-in team shaping, zero-sum: possession_per_s to the team that last possessed, and a ball-progress potential gamma*Phi(s') - Phi(s) with Phi = 0 at the end.
- `ai/curriculum/envs.py`:
  - outcome kind "playout";
  - `reward.<phase>.team_terminal`: one table from the attacking side's view, negated for the other roles (team_reward_table);
  - shaping gamma from ppo.gamma.
- Cross-checkpoint evals split teams by phase.attack_roles (phase 2 unchanged).
- `--copy-task-id 2:3` (new_phase_inputs.copy_task_id_column): phase 3's task-id input column starts as a copy of phase 2's on every network, so phase 3 starts out playing as phase 2. Zeroing (init_new_phase_inputs) would make it play as "no task id", which these weights never saw.

Config (first guesses, all in ai_config.json):
- `curriculum.phase3`: 60 s, all six players present, phase-2 tiers, every role neural, eval_seed_offset 2,000,000.
- `reward.phase3.team_terminal`: goal +-4; save +-0.5, back-pass 0; shot off target 0.5, other out 1.0, offside 1.0 (charged to the team at fault); timeout 0.
  - Timeout stays a true terminal, as in phase 2. The value net sees episode_elapsed_frac, so 0 at timeout is learnable.
- Shaping: possession 0.02/s, progress_coef 0.2.

Checks:
- Rules playthrough, 40 seeds: goal 15, saved 14, shot off target 4, timeout 3, def_offside 2, att_keeper_save 2; mean ~21 s.
- run122/checkpoint171, all six neural, 60 seeds:
  - saved 29, goal 13, att_keeper_save 12, conceded 4, median 4 s;
  - rewards exactly zero-sum: attacking roles +0.36, defending -0.36 per episode;
  - per-step |possession| ~0.005, |progress| ~0.011 (max 0.2 = -Phi at the end).
- Tests: tests/ai_scenario/test_phase3_playout.py (36) and test_phase3_training_smoke.py.
  - Single-process phase-3 PPO cycle passes.
  - The 2-process phase-2/3 mix cycle is NOT run yet (multi-process; not next to a live run).
- Existing tests: only test_phase_mix's "phase 3 is unimplemented" check changed (now phase 4). The other failures in the files run (test_new_phase_inputs fixtures, test_phase2_role_env neural wiring, test_role_phase_eval dispatch, test_offside_match defence-call) fail identically on master.

Open before / at the first phase-3 PPO:
- Run the batched mixed smoke test (2 processes) when no training is live.
- Cross-checkpoint ref: the phase-2 ref (run107/cycle3) never saw task id 3. For phase 3, use the starting checkpoint WITH the copied column as the ref.
- Phase mix: keep phases 1-2 against forgetting (plan). Untested proposal: 1:0.1, 2:0.3, 3:0.6.
- keeper_att has never been trained as neural. Watch his distribution and his saves on counters.
- Eval cost grows with episode length (now ~4-7 s with phase-2 policies; up to 60 s).
- Open questions above (GAE lambda over longer play-outs) still stand.

## 2026-12-26: run123, first phase-3 PPO run

- run122 stopped at checkpoint271 (defence vs rules recovered, attack plateaued).
- `phase3-playout` merged to master (ebcdaf0). Mixed phase-2/phase-3 smoke test now uses 3 s episode caps so both phases end episodes inside its 600-step rollout (at the real caps a random-init policy often ended no phase-3 episode).
- Cross-play ref: `checkpoints/phase3_ref/run122_ckpt271_task3.pt` = run122 ckpt271 with the phase-2 task-id column copied into phase 3's (same weights run123 starts from). Specs: all_neural_2v2, all_neural_own_keeper_2v2, all_neural_3v3. Phase-2 cross numbers restart from this baseline.
- Launch: `--phase 3 --phase-mix 1:0.1,2:0.3,3:0.6 --copy-task-id 2:3 --checkpoint checkpoints/phase2_run122/checkpoint271.pt --checkpoint-dir checkpoints/phase3_run123` (env slots 39/115/230 of 384). PPO settings unchanged from run122.
- Watch: KL/clip, phase-3 outcome mix and episode length, eval cost (60 s cap), cross-play and vs-rules bins for every role, keeper_att behaviour.
- Known quirk (untested whether it matters): `_eval_cross_checkpoint` increments its cadence counter once per role phase, so with phases 2 and 3 the two phases' cross evals land on staggered rounds (each still every 5 rounds).
- Still TODO: relax direction_max_grad_norm (100% clip rate).

## 2026-12-27: run123 -> run124 (eval cadence only)

- run123 (ckpts 1-121, ~17 h): 3v3 attack vs rules 46% -> 62-65%; cross-play vs the start: our attack 26% -> 36-40%, old attack vs our defence 26% -> 19-22%. Defence vs rules attackers drifted 12% -> 18-21% (~06:00) and recovered by itself to 10-12% by ~11:00; phase-2 keepers did the same (~15 -> 18 -> 15-16%). One KL spike at ckpt47 (single move_dir row, ratio 555), not repeated.
- New behaviour: counter-attack goals (our defence scoring after winning the ball), 22% -> 38% in defence_vs_rules_3v3.
- run124 from run123 checkpoint121, same flags (no --copy-task-id). Only change: the three 3v3 specs on eval.role_eval_every_n_by_spec = 5 (run123 eval rounds were 10-18 min vs ~4 min rollout + update).
- direction_max_grad_norm left at 4.0, see the analysis below.

### direction_max_grad_norm (analysis, no change)

Direction params have their own Adam group (LR 3e-5, eps 1e-5); the clip runs right before optimizer.step. run123: per-step pre-clip norm mean 13.2 (within-update std 5.4), per-update max median 37 / p90 46 / max 283; move_direction ~11 of it, kick_direction ~2.6.
- Adam is invariant to a constant gradient rescale, so a clip that fires on every step does not throttle the step size; it rescales every minibatch to norm 4, i.e. weights minibatches equally instead of by raw norm. (Analytic + code-verified, not measured.)
- What it does do: outlier minibatches (283 = 20x the mean) count no more than a normal one. Unclipped, one such step would inflate Adam's second moment for ~1/(1-beta2) steps and shrink later direction steps.
- Raising the clip (e.g. to ~40, so it only catches outliers) would barely change steady-state learning speed, but give a transient ~3x larger direction step for a few updates, since Adam's v is calibrated to norm-4 gradients. The lever for faster direction learning is direction LR, not the clip.
- Side effect: move_dir and kick_dir share one clip group, so kick_dir's per-step weight depends on move_dir's norm (move_dir dominates). Untested whether that matters; separate groups would be the fix.

## 2026-12-29: is run124 still improving? (cross-play vs its own recent checkpoints)

I had called run124 "plateaued" from flat cross-play vs the fixed phase-3-start ref and flat vs-rules. Retracted: that ref saturates. Probe (single process, all_neural_3v3 seeds, 460 episodes each), new = run124 ckpt428:

| old ckpt | old vs old (goal / conceded) | new attack vs old defence | old attack vs new defence |
|---|---|---|---|
| ckpt215 (~10 h back) | 39.3 / 11.7 | 42.4 / 11.1 | 33.7 / 13.9 |
| ckpt1 (~20 h back) | 37.0 / 16.1 | 43.3 / 9.3 | 34.1 / 16.3 |

Goal-difference margin of the new side vs the old-vs-old baseline: vs ckpt215 attack +3.7, defence +7.8 (sum +11.5, ~1.9 sigma); vs ckpt1 attack +13.1, defence +3.1 (sum +16.2, ~2.6 sigma). Still improving, slowly; larger gap to the older checkpoint, as it should be. Next ref for cross-play should be a recent checkpoint, not the phase-3 start.

## 2026-12-29: off-ball standing still -> per-player positional shaping (built, OFF)

run124 stopped at checkpoint466 (user wanted to watch the 3v3 viewer). User saw players standing still a lot. Not a movement cost: phases 2/3 pay no sprint penalty (reward.phase1.sprint_penalty_per_s only); stamina drain is ~0.008/s sprinting, max -25% top speed, players average 0.76-0.82 stamina.

Probes (all single process, run124 ckpt466, phase-3 all-network, training dt 0.04 / 6-tick decisions unless noted):
- Time still (< 0.3 m/s) when a TEAMMATE holds the ball: network outfield 82-99% (stochastic and deterministic alike); rules AIs 1-6%. Elsewhere the network moves about as much as the rules (opponent ball 23-34% still, loose 23-45%).
- Movement is only exec_move (Bernoulli) + sprint + direction (apply_nn_action); decision heads incl. hold_position only feed the exec net. P(exec_move) with a teammate on the ball: mean 0.02 (98% of decisions < 0.2) for attackers, 0.07 for defenders after winning the ball; flat in position (0.01-0.06 from 15 m ahead of the ball to 60 m behind; 12.5% of those decisions in an offside position).
- Inherited: at phase-3 start (run123 ckpt1) attackers already 0.01; the defence's counter-attack support went 0.43 -> 0.07 during phase 3.
- Counterfactual (400 paired seeds): forcing the off-ball player to sprint to a scripted onside spot ahead of the ball while a teammate holds it changed goal difference by -0.025 +- 0.044 (n.s.) and cut completed passes 0.33 -> 0.23 / episode.
- Why the passes drop (250 episodes with kick directions): the passer aims at the receiver's CURRENT position (moving >= 3 m/s: median 3.7 deg to current vs 13.7 deg to the lead point). Passes to moving receivers still complete more (81% vs 65% to still ones, probably receivers coming short and adjusting after the kick), so "standing still is what makes passes arrive" is NOT supported; runs AWAY from the ball are unpaid because nobody leads them. Passes are rare: ~0.4 / episode vs ~0.8 shots.

Built (opt-in, off): `ai/env/positional_shaping.py`, wired in RoleScenarioEnv (`player_shaping`), config `reward.phase3.shaping.player` with `scale: 0.0`. Potential-based (gamma = ppo.gamma, Phi = 0 at the end; timeouts are true terminals, rollout cuts bootstrap, so it telescopes). Team in possession = holder, else last toucher (roles follow possession: the defence's counter gets the attacking terms). Terms in the config comment / module docstring. Marking is a TEAM cost (cheapest one-to-one assignment) shared equally: a per-defender "distance to my assigned man" jumped by up to 0.08 when the assignment flipped (seen in the field GIFs, reproduced in a test).
- Calibration (250 all-network episodes, scale 1): per-decision shaping std 0.025-0.03 per player (existing team shaping 0.031); episode sum |F| 0.2-0.28; mean terminal |r| 1.9. Largest single steps (p99 ~ +0.1-0.14) are possession switches (attack terms <-> marking).
- Expectation (untested): with P(exec_move) ~0.02 the policy gradient on that head is ~p(1-p) x the advantage gap, so a gentle shaping may move it slowly. Primary metric to watch: P(exec_move) / still-fraction with a teammate on the ball (the P1 probe), plus completed passes / episode and cross-play GD. Early on the attack may dip (runs nobody leads) until passers adapt.
- Off-switch: lower `scale` at a restart (fresh run dir), e.g. 1 -> 0.5 -> 0. Removing it shifts value targets by Phi(s) (|Phi| mostly < 0.3), small vs terminal +-4.

## 2026-12-29: run125 (positional shaping on)

- User go. run125 from run124 checkpoint466, same flags as run124 (`--phase 3 --phase-mix 1:0.1,2:0.3,3:0.6`), `--checkpoint-dir checkpoints/phase3_run125`. Only changes: reward.phase3.shaping.player scale 0 -> 1.0, and the cross-play ref moved to `checkpoints/phase3_ref/run124_ckpt466.pt` (plain copy of the start checkpoint).
- Watch: still-fraction / P(exec_move) with a teammate on the ball (P1 probe every few hours), completed passes per episode, cross-play GD vs the new ref, vs-rules bins, KL/clip. Expect a possible early attack dip (runs nobody leads yet). Off-switch: scale 0.5 then 0 at restarts, with the user's go.

## 2026-12-29: gate softening sweep -> run126

run125 stopped at checkpoint41 (~4.5 h; off-ball P(exec_move) with a teammate on the ball 0.02 -> 0.04 at ckpt31; cross-play vs run124 ckpt466 level to +10 GD points). User: sweep Bernoulli-head resets (train.py --reset-bernoullis: gate Linear weight+bias x scale = logit temperature) and the gate edge band, find the elbow, restart with it.

Method: run125 ckpt41 modified vs itself unmodified, all_neural_3v3 spec seeds, 460 episodes per direction, STOCHASTIC play (a logit scale keeps the sign, so deterministic play is unchanged). Metric: change in goal difference, modified-attack direction + modified-defence direction, vs the unmodified baseline (goal 39.1%, conceded 12.6%); se ~0.05. Edge band tested as a play-time clamp of gate P to [p, 1-p] (the limit the soft penalty pulls toward).

| single head | 0.8 | 0.65 | 0.6 | 0.55 | 0.5 | 0.35 |
|---|---|---|---|---|---|---|
| exec_move | -0.03 | -0.02 | -0.10 | -0.15 | -0.19 | -0.43 |
| sprint | -0.01 | -0.02 | | | -0.11 | -0.20 |
| kick | -0.02 | -0.08 | | | -0.12 | -0.27 |
| tackle | | +0.00 | | | | -0.00 |

Clamp all four gates: p 0.01 -0.08, 0.02 -0.15, 0.03 -0.22, 0.05 -0.35, 0.1 -0.54 (kick alone at 0.01: -0.04). Clamp exec_move only: 0.03 -0.10, 0.05 -0.17, 0.1 -0.29. Combos (exec/sprint/kick/tackle): 0.7/0.8/1/0.5 -0.04; 0.65/0.8/1/0.5 -0.06; 0.7/0.7/0.8/0.5 -0.08; 0.65/0.65/1/0.5 -0.09; 0.65/0.65/0.8/0.5 -0.10; 0.6/0.6/0.8/0.5 -0.19; +exec clamp 0.03 / 0.05 on top of 0.65/0.65/0.8/0.5: -0.15 / -0.21. Softenings compound (combos cost more than the sum of singles).

Edge penalty: the current band (0.003) only touches 10-14% of off-ball "teammate on the ball" decisions (median P 0.011); it would need ~0.03 to reach most of them, and every widening costs more than the chosen reset. Band left at 0.003.

Chosen (elbow): exec_move 0.65, sprint 0.8, kick 1.0, tackle 0.5 (-0.06, ~1 se). Off-ball median P(exec_move) 0.011 -> ~0.05.
run126: `--checkpoint checkpoints/phase3_run125/checkpoint41.pt --reset-bernoullis --bernoulli-scale-exec-move 0.65 --bernoulli-scale-sprint 0.8 --bernoulli-scale-kick 1.0 --bernoulli-scale-tackle 0.5 --checkpoint-dir checkpoints/phase3_run126`, otherwise as run125 (mix 1:0.1,2:0.3,3:0.6, positional shaping scale 1, cross-play ref run124 ckpt466). Expect early evals ~0.03 GD per direction lower from the softening; watch whether PPO re-sharpens exec_move quickly (gate entropy, P1 probe).

## 2026-12-30: run126 re-sharpened -> entropy rebalance, in-log off-ball stats, run127

run126 (stopped at checkpoint39, ~5 h): the reset faded. exec_move entropy 0.278 -> 0.239 -> 0.219 -> 0.205 -> ~0.20 (pre-reset 0.17); off-ball P(exec_move) with a teammate on the ball, attackers, median 0.02 at ckpt21 -> 0.01 at ckpt38 (fully back). Results were fine meanwhile (rollout 3v3 goal 38.5 -> 39.5%, conceded ~10%; cross-play +27.6 vs ref against +22.0; vs rules attack 69% / defence 10%; KL 0.014-0.02, clip 4.6%).

Why it faded (analytic, UNTESTED): for a Bernoulli logit z the expected policy gradient is p(1-p)*dA and the entropy gradient is -c*z*p(1-p), so the gate settles near z* ~ dA/c wherever it starts. A reset moves z, not z*. Raising c moves z*: x1.5 c gives ~0.67x equilibrium logits, about the sweep elbow.

Changes (commit 3d9cb32):
- ent_coef 0.005 -> 0.0075, with ent_kick_weight 2.5 -> 1.6667, ent_move_dir_weight 3 -> 2, ent_kick_power_only_weight 4 -> 3, ent_kick_dir_azimuth_only_weight 12 -> 8.3333 and ent_kick_spin_weight 4 -> 2.6667 (z_only stays 1). Every kick head, move_dir and spin keep exactly their previous effective coefficient (checked against action_sampling._compute_entropy's composition). Net: exec_move, sprint and tackle_attempt entropy pressure x1.5. The kick gate is left alone because the sweep put it on its own steep curve (0.65 already -0.08).
- ppo.offball_stats_log: an `offball  <phase>` line per rollout summary. For the network's outfield players whose teammate holds the ball it shows mean P(exec_move), the % that moved, the % with P<0.2, the offside and deep (>8 m behind the ball) shares with their own mean P, and same-team possession transfers per episode. This replaces the hand-run P1 probe. rew/ep now also lists the pos_/team_/gk_ comps.

run127: `--checkpoint checkpoints/phase3_run126/checkpoint39.pt --reset-bernoullis --bernoulli-scale-exec-move 0.67 --bernoulli-scale-sprint 0.67 --bernoulli-scale-kick 1.0 --bernoulli-scale-tackle 0.67 --checkpoint-dir checkpoints/phase3_run127`; otherwise as run126 (mix, shaping scale 1, ref run124 ckpt466). Pinned config verified.

Prediction (falsifiable):
- exec_move entropy HOLDS near its post-reset level instead of decaying back to ~0.20.
- Off-ball mean P(move) stays ~0.05+ rather than drifting to 0.01-0.02.

If it still decays, the equilibrium argument is wrong or incomplete (e.g. dA itself grows as the value learns standing still is safe), and the next lever is a targeted off-ball term (untested idea).
- run127, 04:45 (ckpt8): exec_move entropy 0.302 -> 0.294 -> 0.281 -> 0.278 -> 0.273 -> 0.269 -> 0.266 -> 0.260 (sprint 0.215 -> 0.202). Off-ball (3v3, teammate on ball) P(move) 0.081 -> 0.062, P<0.2 91% -> 94%; team transfers/ep flat ~0.49. So far it is decaying at about the same early rate as run126 (0.278 -> 0.205 over ~38 ckpts), so the "holds" prediction is NOT supported yet. The test is where it levels off: the equilibrium argument predicts above run126's ~0.20 (off-ball median P ~0.05 vs 0.01), not zero decay from an off-equilibrium start. Health: KL ~0.015, no errors. Evals at ckpt1: 3v3 vs rules attack 65.4% (run126 end 68.9), defence 12.4% conceded (10.4), the softening cost as expected; cross-play vs run124 ckpt466: new attack 38.3% / ref attack 34.1% (run126 end 39.3 / 36.1).
- run127, 06:45 (ckpt18): exec_move entropy appears to be levelling off: 0.260 (ckpt8) -> 0.245 -> 0.240 -> 0.238 -> 0.237 -> 0.238. That is above run126's ~0.20 plateau, consistent with the equilibrium argument (a shifted level, not zero decay from an off-equilibrium start). Not yet conclusive: run126 also slowed before its last slide. Off-ball 3v3 P(move) flat 0.06-0.07 (run126 drifted to ~0.02 mean), P<0.2 92-95%, team transfers/ep 0.44-0.49. Evals: 3v3 vs rules attack 66.1% / defence concedes 10.0% (ckpt11); cross-play vs run124 ckpt466 new attack 38.7% / ref attack 33.9% (ckpt16; run126 end 39.3 / 36.1). KL ~0.015.
- run127, 08:45 (ckpt27): correction to the ckpt18 note. exec_move entropy did not stop; it is sliding slowly: 0.238 (ckpt18) -> 0.2275 -> 0.229 -> 0.227 -> 0.2256 -> 0.2242, now ~0.001/update. The off-ball 3v3 P(move) it was meant to protect is NOT falling: flat 0.067-0.074 since ckpt18 (run126 reached ~0.02). So the remaining decay is in other rows. Untested idea: exec_move on/near the ball, where moving matters more. P<0.2 91-92%, team transfers/ep 0.44-0.49. Evals: 3v3 vs rules attack 68.3% / defence concedes 10.4% (ckpt21, back to run126's level); all-network goal 40.0%; cross-play vs run124 ckpt466 new attack 38.3% / ref attack 35.0% (ckpt26). KL ~0.013.
- run127, 10:45 (ckpt37): exec_move entropy now flat at ~0.220 (0.2207, 0.2196, 0.2204, 0.2197, 0.2224, 0.2193 over the last 6 updates), above run126's ~0.20. Off-ball 3v3 P(move) drifting down slowly: 0.067-0.074 (ckpt18-27) -> 0.058-0.063. Still ~3x run126's ~0.02, but watch it. Team transfers/ep 0.47-0.51. Cross-play vs run124 ckpt466 (new attack / ref attack): ckpt6 38.3/34.1, ckpt16 38.7/33.9, ckpt26 38.3/35.0, ckpt36 37.6/38.3. The ckpt36 point is the first below parity. run126 had a similar one-off (35.2/36.5) and recovered, and the per-cell se is ~2.3 points, so it's not called a regression yet. vs rules (ckpt31): attack 64.3% (68.3 at ckpt21), defence concedes 11.1%. KL ~0.017.
- run127, 12:45 (ckpt46): the ckpt36 cross-play dip was noise. ckpt46 is 37.4 / 33.7 (new attack / ref attack). exec_move entropy holding 0.218-0.225 since ckpt30; off-ball 3v3 P(move) steady 0.057-0.066 (drift stopped); team transfers/ep up slightly to 0.51-0.55. vs rules (ckpt41): attack 66.1%, defence concedes 8.9% (best so far). KL ~0.017. Verdict so far: the equilibrium shift held off-ball movement at ~3x run126 without a cost in results.
- run127, 14:45 (ckpt60): exec_move entropy has started edging down again: 0.218-0.225 (ckpt30-46) -> 0.208-0.214. Off-ball 3v3 P(move) is unaffected, actually a touch up at 0.066-0.070 (P<0.2 91%). So the decay is again in other rows (untested which). Team transfers/ep 0.51-0.57, the highest yet. Cross-play vs run124 ckpt466: ckpt56 39.3 / 35.4 (new attack / ref attack). vs rules (ckpt46): attack 68.7%, defence concedes 10.0%. KL ~0.02.
- run127, 16:45 (ckpt74): first real slide in off-ball movement. 3v3 P(move) with a teammate on the ball 0.061-0.067 (ckpt60-67) -> 0.056, 0.051, 0.052, 0.049, 0.044, 0.049; P<0.2 94-95%. exec_move entropy 0.214 -> 0.204, now at run126's plateau level. Results are not suffering: vs rules attack 70.9% (best yet), defence concedes 11.3%; team transfers/ep 0.50-0.59 (highest); cross-play ckpt66 37.2 / 33.0. KL ~0.014. Watching whether it settles near 0.05 or keeps going toward run126's 0.02; no change made yet.
- run127, 18:45 (ckpt88): off-ball 3v3 P(move) 0.047 (ckpt75) -> 0.039 (ckpt81) -> 0.033-0.038 over the last 7 updates, i.e. flattening. P<0.2 96-97%. exec_move entropy flat ~0.205. The off-ball "~0.05+" prediction is now missed, though it is still ~1.7x run126's ~0.02 and may be settling. Results keep improving: vs rules attack 71.7% (best), defence concedes 11.7%; cross-play ckpt76 35.0 / 34.1 -> ckpt86 39.6 / 33.0 (+6.6, best margin); team transfers/ep ~0.51. KL ~0.013.
- run127, 20:45 (ckpt101): off-ball 3v3 P(move) has stabilised at 0.029-0.036 over the last ~13 updates (P<0.2 97%). exec_move entropy ~0.196-0.201. So it settled about 1.5x run126's level rather than the predicted ~0.05+. The equilibrium shift is real but smaller than the logit argument implied, consistent with dA itself growing (untested). Results are the best yet: cross-play ckpt96 45.7 / 35.4 (new attack / ref attack, +10.3); vs rules attack 71.5%, defence concedes 10.4%; team transfers/ep ~0.48. Per-update KL 0.013-0.016.
- run127, 22:45: HUNG at 22:25:40, right after checkpoint113 and its evals. A Windows "low on virtual memory" popup came at 22:25:45 while a large desktop app (~4.6 GB) was running alongside, and all trainer and worker processes sat at 0 CPU afterwards. Killed at 22:46; checkpoint113 is the last good one. Last stats: off-ball 3v3 P(move) 0.027-0.034 (stable since ckpt90), exec_move entropy ~0.20, cross-play ckpt106 42.6 / 36.7, vs rules (ckpt111) attack 67.8% / defence concedes 12.0%. Plan: continue as run128 from run127 ckpt113 (no gate reset, same config) once memory is free.
- 2026-12-31 05:49: run128 = straight continuation of run127 from checkpoint113 (`--checkpoint checkpoints/phase3_run127/checkpoint113.pt --checkpoint-dir checkpoints/phase3_run128`, same mix, no gate reset). Launched once the big desktop app had closed (free RAM 19 GB). Pinned config verified (ent_coef 0.0075, ent_kick_weight 1.6667, offball_stats_log, shaping scale 1, ref run124 ckpt466); first update KL/grad normal.
- run128, 08:53 (ckpt29): off-ball 3v3 P(move) is rising again, without any intervention: 0.036-0.040 (ckpt1-10) -> 0.040-0.048 (ckpt19) -> 0.057-0.068; P<0.2 89-92%. exec_move entropy 0.205 -> 0.225. At the same time team transfers/ep fell 0.49 -> 0.39-0.45. Untested reading: the movement / passing trade-off is still being explored rather than converged; more movement with fewer completed passes may be a transitional phase. Results steady: cross-play ckpt16 42.4 / 32.6, ckpt26 40.2 / 34.1; vs rules attack 67.4% / defence concedes 12.0%; KL 0.014-0.017. Memory stable (trainer private 13.4-14.0 GB, commit ~83 GB, no growth).
- run128, 10:53 (ckpt47): off-ball 3v3 P(move) still rising, 0.057-0.068 (ckpt29) -> 0.080-0.092, P<0.2 83-86%; exec_move entropy 0.229 -> 0.237. Team transfers/ep recovered to 0.42-0.46. Cross-play vs run124 ckpt466 ckpt36 41.7 / 35.2, ckpt46 43.5 / 35.0 (+8.5). vs rules 3v3: attack 64.8% then 64.6% (two in a row at the bottom of run127's 64-72% band), defence concedes 11.1% then 12.6%. A mild vs-rules softening while cross-play holds: watch it, not yet a regression. KL ~0.015. Memory flat (trainer private 13.4-14.4 GB, commit 83-84 GB).
- run128, 12:53 (ckpt66): off-ball 3v3 P(move) 0.084-0.093 (P<0.2 83-86%), about 3x run127's plateau; it dipped briefly to 0.064 at ckpt55 and recovered. exec_move entropy ~0.235-0.24. Team transfers/ep 0.41-0.44. Results are the best of the phase: cross-play ckpt56 46.1 / 36.1 (+10.0), ckpt66 44.1 / 33.0 (+11.1); vs rules attack 68.3% then 68.7%, defence concedes 11.1% then 9.3%. So the ckpt41-46 vs-rules dip was noise. KL ~0.015; memory flat (commit ~83 GB).
- run128, 14:53 (ckpt85): off-ball 3v3 P(move) plateauing around 0.10-0.11 (P<0.2 77-80%), up from run127's ~0.03 with no intervention since the restart. exec_move entropy peaked ~0.26 and is now 0.243. Team transfers/ep 0.41-0.43. Cross-play: ckpt76 40.0 / 35.0 (+5.0), ckpt86 38.5 / 31.5 (+7.0). vs rules attack 70.2%, defence concedes 10.2%. KL 0.015-0.022. Memory: trainer private ~14.1-14.4 GB, commit 83-84 GB; a very slow upward creep is possible but within noise.
- run128, 15:53 (ckpt92): PAUSED by me. A large desktop app started again (~4.4 GB) and system commit reached 102.5 / 107.2 GB, the squeeze that hung run127. checkpoint92 was fully saved and verified loadable. Training alone commits ~83 GB, so there is only ~20 GB of headroom for anything else. Final state: off-ball 3v3 P(move) ~0.09-0.10 (P<0.2 81-83%), exec_move entropy ~0.246, team transfers/ep ~0.40, cross-play ckpt86 38.5 / 31.5, vs rules attack 67.4% / defence concedes 9.3%. Resume as run129 from run128 ckpt92 once memory is free.
- run129, 2027-01-02 01:44: RESUMED from run128 ckpt92 (no gate reset, same config) once the desktop app had closed and free RAM was 18.4 GB. Pinned config checked: ent_coef 0.0075, offball_stats_log true, shaping player scale 1.0, cross-play ref run124_ckpt466. First update logged.
