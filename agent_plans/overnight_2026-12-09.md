# Overnight 2026-12-09: 2v2 refit (run84) and PPO run85

User (2026-12-08 ~00:05): "if I don't say anything just start doing some PPO
if the refit looks good".

## Refit run83 (stopped after cycle 1)

Off-ball role BC (rules attacker teaching the supporting attacker in 2v2
trials) at coeff 1.0 swamped the teacher: held-out drift vs the start +0.40
(phase-1 real) / +0.57 (phase-2 real) after one cycle. Breakdown of the label
loss (~68): execution gates 23.5 (move 7.9, tackle 7.9, sprint 5.0, kick 2.6),
frozen decision heads 14.1, direction 1.7, region 1.2. Off-ball rows carry 0%
kick / tackle labels: those heads cannot act there (PPO never trains them on
such rows), their outputs are arbitrary, the labels only dragged the trunk.
Fixes: role_bc_train_frozen_heads false, role_bc_groups ["other"] (move / hold,
sprint, direction, region), support rows = a teammate on the ball or a loose
ball after an own-team touch, coeff 0.05.

## Refit run84 (12 cycles, ~45 min)

- Off-ball label loss 2.86 -> 0.33 weighted (57.2 -> 6.5 unweighted).
- Held-out drift vs the start, flat from cycle 3: phase-1 real ~+0.04,
  phase-2 real +0.045..+0.085 (creeping up in the last cycles, mostly
  kick_dir), phase-2 counterfactual ~+0.08..+0.11.
- Only the latest checkpoint was being kept (overwritten per cycle): cycles
  3-12 saved as checkpoint_pretrained_cycleN.pt (1-2 lost).

Deterministic seeded evals, same seeds (phase 1: 920 eps, phase 2: 460 per spec):

| eval | run82 ckpt301 | run84 cycle 9 | run84 cycle 12 |
|---|---|---|---|
| phase 1 vs rules (mean reward) | 1.112 +- 0.088 | **1.171** | 1.088 |
| attacker vs rules (goal %) | 83.3 +- 1.7 | 83.7 | 80.9 |
| defender vs rules (conceded) | 7.8 | 8.7 | 8.7 |
| keeper vs rules (conceded) | 13.0 | 13.0 | 13.0 |
| network attacker vs network keeper | 78.3 +- 1.9 | 73.3 | 70.9 |
| all-network 1v2 | 64.8 | 61.3 | 67.2 |
| 2v2 both attackers network: goal / offside | 60.4 / 14.8 | 60.2 / 9.6 | 57.6 / 15.0 |
| 2v2 rules A + network B: offside | 4.3 | 0.9 | 0.9 |
| 2v2 all network: goal / offside | 25.9 / 17.4 | **30.0 / 2.8** | 24.3 / 4.1 |

Cross-play (attacker_vs_ai_keeper): cycle 9 attacker vs ckpt301 keeper 74.3 %,
ckpt301 attacker vs cycle 9 keeper 77.4 % -> the keeper is unchanged, the
attacker ~4 pts weaker vs the network keeper (~1.4 SE of the difference);
unchanged vs the rules keeper.

Decision: cycle 9 passes (phase 1 better, 1v2 within noise apart from that
mild drop, 2v2 offside 17% -> 3% and goals up). PPO from it.

## PPO run85

From checkpoints/phase2_run84/checkpoint_pretrained_cycle9.pt, phase mix
35/65, +300M steps. Settings (agreed 2026-12-08): ent_coef 0.0039 -> 0.005,
ent_kick_dir_azimuth_only_weight 5 -> 12, kick_spin_live on (spin entropy
weight 4), bounded-head edge penalty 1e-3, controllers defender 1:8 / keeper
1:6 / attacker 1:9, defender always the network in 2v2 trials, second
attacker in 50% of phase-2 trials, 2v2 trials back to the regular tiers.
Pinned config verified. Watch: kick kappa no faster than ~x1.25 per 50M
steps; spin sigmas; the attacker vs the network keeper.

## 01:59, checkpoints 1-13 (~6.5M steps): stable, one note

- KL 0.010-0.012 per update after a 0.063 first update (the edge penalty
  pulling saturated raw kick powers back: kick rows outside [0.01, 0.99]
  15.7% -> 3.4%; penalty term 0.0375 -> 6e-5; the raw-space power KL looks big
  but the actual power is pinned at the 0.03 floor either way).
- Spreads: kick kappa 733 -> 723 (falling slowly: the stronger azimuth
  entropy holds it, no run82-style race), move kappa 265 -> 258, power sigma
  0.189, spin sigma 0.30 -> 0.305 / 0.304.
- Phase 2 flat: attacker vs rules 79-85%, defender 8-10% conceded, keeper
  ~12% conceded / ~41% saves, network attacker vs network keeper 69-73%,
  all-neural 58-64%, all-neural 2v2 56-61% with offside 0.4-2.0%.
- Note: phase 1 vs rules (stochastic) averages ~1.07 (1.006-1.128) vs run82's
  end 1.15-1.20, tripping the run82 rule (5-ckpt mean < 1.10 / a reading
  < 1.05). Checked: NOT a slide during PPO -- checkpoint 1 was already 1.071
  and it is flat since. Fewer box possessions (554-577 vs 578-592 of 920) and
  a few more timeouts / misses (misses 6-17 vs 7-9). The offset predates PPO
  (the refit start), although the deterministic eval had cycle 9 ABOVE ckpt301
  (1.171 vs 1.112) -- so it is in the stochastic play (spreads / noise), not
  the means. No action; watching for an actual downward trend.

## 03:00, checkpoints 14-24 (~12M steps): stable

- Phase 1 vs rules recovered into run82's band: 1.06-1.16 (mean ~1.12 over
  checkpoints 14-24, vs ~1.07 over 1-13) -- the earlier note resolves itself.
- Phase 2 flat: attacker vs rules 82-84%, defender ~8.5%, keeper ~12% / 41%
  saves, network attacker vs network keeper 70-74%, all-neural 58-64%,
  all-neural 2v2 54-60% with offside 0.2-1.3%.
- KL 0.009-0.015; per-head kick_dir 0.06 the largest; ratio spikes 21-130
  (bounded by the clips); direction group still 100% clipped.
- Spreads: kick kappa flat ~722 (no run82-style race), spin sigma 0.307 /
  0.306 (slowly up), power sigma 0.189, move kappa 265 -> 253 (slowly DOWN
  under the higher base entropy -- watch: a further fall would loosen
  movement; no action yet). Edge penalty: 2.6% of kick rows outside the band.

## 04:01, checkpoints 25-35 (~17.5M steps): stable

- Phase 1 1.05-1.16 (mean ~1.10); phase 2 unchanged (attacker vs rules
  79-85%, keeper 11-13%, attacker vs network keeper 69-72%, all-neural 62-65%,
  2v2 56-63% offside <= 0.9%). KL ~0.010; ratio spikes up to 377 (bounded).
- Spreads: kick kappa 722 -> 718 (flat / slightly down), spin sigma 0.309,
  power sigma 0.188. Move kappa keeps sliding: 265 -> 248 (~-6% in 17.5M steps,
  ~-17% per 50M at this rate) -- the base entropy raise. Not hurting evals;
  if it continues past ~220 it may be worth trimming ent_move_dir_weight
  (4 -> ~3) at a restart. Flag for the user, no action.

## 05:00, checkpoints 36-46 (~23M steps): stable

- Phase 1 dipped to 0.975-1.017 at checkpoints 37-41, then back to
  1.08-1.15 at 42-46 (mean ~1.07): noise around the run85 level, no slide.
- Keeper vs rules improving slowly: 11.3-12.4% conceded -> 10.7-11.7%.
  Everything else flat (attacker vs rules 81-85%, attacker vs network keeper
  70-72%, all-neural 59-67%, 2v2 57-60% offside <= 0.9%). KL ~0.010.
- Spreads: kick kappa ~721 (flat), spin sigma 0.313 / 0.312, power 0.188,
  move kappa 248 -> 244 (still sliding ~2% per hour).

## 06:00, checkpoints 47-57 (~28.5M steps): stable

- Phase 1 1.03-1.18 (mean ~1.08), phase 2 flat (attacker vs rules 80-84%,
  keeper 10.4-12.0%, attacker vs network keeper 69-72%, all-neural 61-64%,
  2v2 57-62% offside <= 0.4%). KL ~0.0095. No errors.
- Spreads: kick kappa 721 (flat), spin sigma 0.314 / 0.316, power 0.187,
  move kappa 244 -> 240.5 (slide continues, ~-9% since the start).

## 07:00, checkpoints 58-68 (~34M steps): stable, two slow drifts to watch

- Phase 1 per-hour means: ~1.07 (ckpt 1-13), 1.12 (14-24), 1.10 (25-35),
  1.07 (36-46), 1.08 (47-57), 1.06 (58-68; range 1.005-1.128). Each hourly
  mean has sem ~0.027, so 1.12 -> 1.06 is ~2 SE: a possible slow phase-1
  decline, not clear yet. No action (user prefers patience); re-check next hours.
- Phase 2 mixed small moves: keeper vs rules 11-12% -> 11.7-13.3% conceded,
  attacker vs rules ~82 -> 79-83%, attacker vs network keeper 66-74%,
  all-neural 60-64%, 2v2 goals UP 57-60 -> 60-64% (offside <= 0.7%). KL ~0.0097.
- Spreads: kick kappa 721 (flat), spin sigma 0.318 / 0.320 (slowly up),
  power 0.186, move kappa 240.5 -> 235.6 (~-11% since the start; ~3 h from
  the ~220 level flagged earlier).

## 07:00 -> 12:35: run85 killed with the Claude Code session; restarted as run86

- run85's process tree died at 07:00:40 (mid-eval, no traceback / OOM /
  WinError): it had been launched as a background job of the Claude Code
  session, and the session ended (app restart), taking the child processes
  with it. Last checkpoint: checkpoints/phase2_run85/checkpoint68.pt (06:59).
- 12:35: restarted (user: "yes, restart, same settings") as run86 from
  run85/checkpoint68 into checkpoints/phase2_run86, +300M steps, pinned config
  identical to run85's. Launched DETACHED through WMI (Win32_Process.Create,
  parent WmiPrvSE) so a session restart can no longer kill it. Lesson for
  future long runs: always launch detached.
- Early-checkpoint noise expected (episode-replay history restarts).

## 13:47, run86 checkpoints 1-13 (~6.5M steps after the restart; ~40M since run85 start)

- Phase 1 steady 1.056-1.115 (mean ~1.085): the suspected decline did not
  continue (run85's hourly means 1.12 -> 1.06, now ~1.085). Keep watching.
- Attackers getting stronger: attacker vs network keeper 69-75% (run85 ~70),
  all-neural 1v2 61-68% (run85 ~62), all-neural 2v2 60-66% (run85 57-62),
  offside <= 0.9%. Attacker vs rules flat ~81%.
- NEW slow drift: keeper vs rules conceded creeping up, run85 ~10.7-12 ->
  12.4-13.5% now (each reading +-1.5). Same direction as the run82 keeper
  drift (14.3 -> 16.5, which later reversed by itself). The keeper sees the
  rules attacker only ~10% of the time (attacker 1:9). Watching; no action.
- KL 0.009-0.012, ratio spikes up to 445 (bounded). Spreads: kick kappa 723
  (flat), spin 0.320 / 0.323, power 0.185, move kappa 234.5 -> 230.7 (slide
  continues, ~-13% since the run85 start).

## 14:47, run86 checkpoints 14-25 (~12.5M steps after the restart)

- Phase 1 1.013-1.123 (mean ~1.07): flat around run85/86's level, no slide.
- Keeper vs rules stopped creeping: 12.8-13.3% (last hour 12.4-13.5).
- 2v2 goals still rising: 61-68% (offside <= 0.7%); attacker vs network keeper
  70-75%, all-neural 61-66%, attacker vs rules 78-83%, defender 8.3-9.8%.
- KL ~0.0094. Spreads: kick kappa 724 (flat), spin 0.322 / 0.325, power
  0.184. Move kappa 230.7 -> 226.6: reaches the ~220 level flagged earlier in
  ~1.5 h -> raise with the user (trim ent_move_dir_weight 4 -> ~3 at a
  restart); no action without them.

## 15:47, run86 checkpoints 26-36 (~18M steps after the restart): phase-1 decline now looks real

- Phase 1 hourly means: 1.085 -> 1.07 -> 1.03 (0.968-1.069 this hour), from
  run85's 1.12 peak: ~3 SE below the earlier hours.
- Defender vs rules conceded creeping up: 8.3 -> 9.1-10.2%. Keeper 12.4-13.5%.
- Attacking still improving: 2v2 63-68%, all-neural 63-68%, attacker vs
  network keeper 71-74%; attacker vs rules 79-83%. KL ~0.0098 (one 0.017).
- Move kappa 226.6 -> 222.0 (-16% since run85's start), crossing the ~220
  level now; kick kappa 727 (flat), spin 0.325 / 0.327, power 0.183.
- Reading (untested): the base entropy raise loosens movement precision, which
  hurts the precise 1v1 contest (phase 1) and the defender most, while the
  attack keeps improving. Proposed gentle tweak: restart from the latest
  checkpoint with ent_move_dir_weight 4 -> ~3. Needs the user's go (no PPO
  relaunch without check-in); notified the user, no action taken.

## 16:47, run86 checkpoints 37-47 (~23.5M steps after the restart)

- Phase 1 hourly mean ~1.05 (0.979-1.096): 1.085 -> 1.07 -> 1.03 -> 1.05,
  levelling off ~1.04-1.05 rather than falling further.
- Defender ~8.7-9.8% conceded, keeper back to 12.2-12.8%, attacker vs rules
  79-81%, attacker vs network keeper 70-76%, all-neural 63-67%, 2v2 61-66%
  (offside <= 0.9%). KL ~0.0098.
- Move kappa 222 -> 217.6 (still sliding), kick kappa 728, spin 0.327 / 0.333,
  power 0.181. Still awaiting the user's decision on ent_move_dir_weight 4 -> 3.

## 17:47, run86 checkpoints 48-58 (~29M steps after the restart): plateau

- Phase 1 hourly mean ~1.047 (1.018-1.091): plateau at ~1.05 for 2 hours.
- Phase 2 flat: attacker vs rules 79-82%, defender 8.5-9.6%, keeper
  12.6-13.3%, attacker vs network keeper 71-76%, all-neural 62-67%, 2v2
  60-67% (offside <= 0.7%). KL ~0.0098.
- Move kappa 217.6 -> 215.0: the slide is slowing (~-2.6/h vs ~-4.6/h).
  Kick kappa 726, spin 0.331 / 0.336, power 0.181. Still awaiting the user
  on ent_move_dir_weight.

## 18:47, run86 checkpoints 59-69 (~34.5M steps after the restart)

- Phase 1 hourly mean back up to ~1.08 (1.013-1.118): 1.03 -> 1.05 -> 1.08.
- Attacker vs network keeper rising: 72-78.5% (was ~70-72 for most of run85):
  the attacker drop seen after the refit (cross-play -4 pts) is being trained
  back. Keeper vs rules 12.0-13.0%, defender 8.5-9.6%, all-neural 61-67%,
  2v2 61-69% (offside <= 0.7%), attacker vs rules 80-83%.
- KL 0.010-0.013. Move kappa 215 -> 212.4 (slide ~-2.6/h), kick kappa 719,
  spin 0.335 / 0.340, power 0.181.

## 19:47, run86 checkpoints 70-80: KEEPER REGRESSION

- Keeper vs rules conceded jumped: 13.0 (ckpt 70) -> 14.6 -> 18.7 -> 18-21.5%
  (ckpts 72-80), ~4-5 SE. Everything else steady (phase 1 ~1.06, attacker vs
  network keeper 72-77%, 2v2 62-67%).
- Two abnormal updates: KL 0.0447 (18:54, ~ckpt 71) and 0.0653 (19:44), both
  driven by move_dir (per-head KL 0.043 / 0.063 vs the usual ~0.008) with
  direction-group pre-clip grad maxima 316 / 442 (usual 60-80). The keeper
  collapse starts right after the first. Move kappa 208 (low, still sliding).
- Rollback point: checkpoints/phase2_run86/checkpoint70.pt (keeper 13.0%).
- Checking whether the keeper's MEAN policy degraded or only its sampling:
  deterministic + stochastic goalkeeper_vs_rules on ckpt 70 vs 80 (single
  process, beside the live run). Run left going (nothing is lost: every
  checkpoint is kept); user notified, decision is theirs.
- Confirmed (same 460 seeds): keeper vs rules, ckpt 70 -> ckpt 80:
  deterministic 23.5% conceded at ckpt 80 (saves 27.0%), stochastic 13.0 ->
  21.5% (saves 40.2 -> 30.9%). The keeper's mean policy got worse, not just
  its sampling noise: a real regression. Recommendation to the user: restart
  from ckpt 70 in a fresh dir with ent_move_dir_weight 4 -> ~3. Awaiting go.

## 20:47, run86 checkpoints 81-91: keeper recovering by itself

- Keeper vs rules (stochastic): 20.7-21.3% at ckpts 81-85, then 17.4, 16.7,
  16.1, 15.7, 15.2, 15.9% at 86-91 -- recovering toward the ~12-13% before
  the spike, not there yet (like run82's keeper drift, which reversed).
- One more KL bump 0.0297 (smaller); others 0.009-0.014.
- Phase 1 ~1.06 (1.03-1.10), attacker vs rules 79-83%, defender 8.3-9.3%,
  attacker vs network keeper 67-74%, all-neural 65-69%, 2v2 59-66%.
- Move kappa 208 -> 204.4 (still sliding), kick kappa 718, spin 0.339 / 0.346.
- Restart from ckpt 70 with ent_move_dir_weight 4 -> ~3 still the user's
  call; with the keeper recovering, waiting is also reasonable.

## 21:50, run86 checkpoints 92-101: keeper back to pre-spike level

- User chose to let run86 run on rather than roll back to ckpt 70.
- Keeper vs rules conceded: 15.4, 15.9, 16.5, 17.2, 15.7, 14.8, then 13.3,
  13.3, 13.3, 13.0% -- back at the ckpt-70 level (13.0%). Recovered without
  intervention, as run82's keeper did.
- Policy KL max 0.0147 this hour (no spikes); move_dir per-head KL ~0.007-0.008.
  Ratio-spike lines at the usual ~10/hour.
- Phase 1 vs rules 0.97-1.09 (mean ~1.06, flat vs last hour), attacker 81-84%,
  defender 8.7-9.6%, all-neural 2v2 61-66%.
- Spreads ckpt 101: move kappa 201.7 (slide slowing: 204.4 -> 201.7 in 10
  ckpts), kick kappa 722, z sigma 0.063, power 0.179, spin 0.343/0.348.
- No errors; process alive (started 12:35).

## 22:50, run86 checkpoints 102-113: another move_dir spike, keeper dips again

- Keeper vs rules conceded kept improving to 11.5-12.6% (ckpts 102-111, better
  than ckpt 70), then 17.0% (ckpt 112) and 15.4% (ckpt 113).
- Cause candidate, same pattern as 18:54/19:44: an update at 22:40 with policy
  kl 0.0908 (epoch 6), per-head move_dir KL 0.0209, direction-group pre-clip
  norm max 214.7 (usual 50-60; 115/122 earlier this hour). Also 21:52 kl
  0.0512 (move_dir 0.018) with no visible keeper effect.
- Main grad clip 0%; ratio spikes 11/hour (normal).
- Phase 1 vs rules 1.01-1.12 (mean ~1.06, flat); attacker 82-85%; defender
  ~9%; attacker vs network keeper 72-75%; all-neural 2v2 62-66%.
- Spreads ckpt 112: move kappa 198.5 (still sliding ~0.3/ckpt), kick kappa
  726, z sigma 0.063, power 0.179, spin 0.345/0.350.
- No action: user chose to let run86 recover by itself last time, and it did
  (21% -> 13% in ~2.5 h). Will watch; if spikes keep recurring the restart
  with ent_move_dir_weight 4 -> ~3 is the option to raise again.

## 23:50, run86 checkpoints 114-122: keeper recovered again, no spikes

- Keeper vs rules conceded: 14.8, 15.0, 14.6, 13.5, 13.5, 12.6, 13.0, 12.4,
  12.2, 12.2% -- back to pre-spike level within ~1 h (faster than last time).
- Policy KL max 0.0213, move_dir per-head max 0.0094; direction pre-clip max
  107 (usual 50-75). Ratio spikes 10/hour. No errors.
- Phase 1 vs rules 0.98-1.15 (mean ~1.07, flat); attacker 80-83%; defender
  8.3-9.1%; attacker vs network keeper 67-74%; all-neural 2v2 61-68%.
- Spreads ckpt 122: move kappa 194.9 (sliding ~0.4/ckpt), kick kappa 729,
  z sigma 0.063, power 0.178, spin 0.348/0.353.

## 00:50 (12-10), run86 checkpoints 123-134: quiet hour

- Keeper vs rules conceded 11.7-12.8% (stable at the good level).
- Policy KL max 0.0173, move_dir per-head max 0.0086, direction pre-clip max
  72 (normal). Ratio spikes 12/hour. No errors.
- Phase 1 vs rules 0.98-1.10 (mean ~1.06, flat for 3 h); attacker 79-83%;
  defender 8.0-9.3%; attacker vs network keeper 69-74%; all-neural 2v2 62-68%.
- Spreads ckpt 134: move kappa 190.8 (~0.35/ckpt slide continues), kick
  kappa 731, z sigma 0.0635, power 0.178, spin 0.351/0.356 (spin slowly
  widening).

## 01:50 (12-10), run86 checkpoints 135-145: one kick_dir KL spike, no visible effect

- New: update at 00:52 with policy kl 0.0542 driven by kick_dir per-head KL
  0.377 (usual 0.04-0.06; first kick_dir value above 0.12 in all 213 updates of
  run85+run86). kick_power 0.040 (usual ~0.017), move_dir 0.0098 (normal),
  direction pre-clip max 55 (normal). Single update; next ones normal.
- No visible effect: attacker vs rules 79.8-83.0% (flat), phase 1 0.97-1.15
  (mean ~1.07), keeper 11.7-13.0%, defender 7.6-8.9%, attacker vs network
  keeper 70-76%, all-neural 2v2 61-67%.
- Spreads ckpt 145: move kappa 187.2 (slide continues), kick kappa 729 (flat),
  z sigma 0.064, power 0.178, spin 0.356/0.359. Ratio spikes 11/hour. No errors.
- Not investigated further yet (would need the rollout rows, which aren't
  saved); worth a look if kick_dir spikes recur.

## 02:50 (12-10), run86 checkpoints 146-157: quiet

- All evals flat: phase 1 0.99-1.15 (mean ~1.07), keeper 12.6-13.3%, attacker
  79-83%, defender 8.0-8.9%, attacker vs network keeper 70-78%, all-neural 2v2
  63-68%.
- Policy KL max 0.0277; per-head max move_dir 0.0128, kick_dir 0.081,
  kick_power 0.024. One direction pre-clip norm max 233 without a KL spike
  (clip at 4 absorbed it). Ratio spikes 12/hour. No errors.
- Spreads ckpt 157: move kappa 184.6 (slide continues ~0.25/ckpt), kick kappa
  728, z sigma 0.064, power 0.177, spin 0.358/0.363.

## 03:50 (12-10), run86 checkpoints 158-168: phase 1 up

- Phase 1 vs rules 1.02-1.22, mean ~1.12 (up from ~1.06-1.07 for the last
  5 h; back to run85's early level). Attacker 81-85% (slightly up), keeper
  12.0-13.3%, defender 8.0-8.7%, attacker vs network keeper 70-78%,
  all-neural 2v2 63-67%.
- Policy KL max 0.0405 (per-head max move_dir 0.0156, kick_dir 0.080,
  kick_power 0.023 -- none spiking); direction pre-clip max 114. Ratio spikes
  11/hour. No errors.
- Spreads ckpt 168: move kappa 181.5 (~0.3/ckpt), kick kappa 728, z sigma
  0.0646, power 0.177, spin 0.361/0.365.

## 04:50 (12-10), run86 checkpoints 169-179: quiet, phase 1 holding

- Phase 1 vs rules 1.08-1.18, mean ~1.14 (holding the gain). Attacker 79-84%
  (drifting down slightly within noise), keeper 11.7-13.3%, defender 7.8-9.1%,
  attacker vs network keeper 68-75%, all-neural 2v2 58.5-65% (a little lower).
- Policy KL max 0.0184; per-head max move_dir 0.0084, kick_dir 0.071,
  kick_power 0.020. Direction pre-clip max 99. Ratio spikes 11/hour. No errors.
- Spreads ckpt 179: move kappa 179.0 (~0.25/ckpt), kick kappa 729, z sigma
  0.065, power 0.175, spin 0.362/0.368.

## 05:50 (12-10), run86 checkpoints 180-191: quiet

- Phase 1 vs rules 1.05-1.17, mean ~1.14 (holding). Attacker 76.7-83.5%
  (dipped to 77-79% mid-hour, back to 81-83%), keeper 12.6-13.9%, defender
  8.3-9.8%, attacker vs network keeper 66-72% (mean ~70, slightly lower than
  the ~73 of 2-3 h ago), all-neural 2v2 61-67%.
- Policy KL max 0.0123; per-head max move_dir 0.0074, kick_dir 0.071,
  kick_power 0.022. Direction pre-clip max 159. Ratio spikes 12/hour. No errors.
- Spreads ckpt 191: move kappa 175.3, kick kappa 729, z sigma 0.065, power
  0.1745, spin 0.365/0.370. Move kappa has slid 236 -> 175 over run86 (~0.5
  per ckpt early, ~0.3 now); no eval sign of harm so far.

## 10:50 (12-10), run86 killed by a Windows Update reboot at 06:46

- System event 1074: TrustedInstaller initiated a restart, "Operating System:
  Upgrade (Planned)" at 06:46:18. The trainer's worker pipes broke (EOFError
  tracebacks in all SpawnProcess workers); last checkpoint
  checkpoints/phase2_run86/checkpoint202.pt (06:44, ~4.37B steps). The
  session's hourly watchdog did not fire 06:47-10:41 (machine restarting /
  session idle), so this was only noticed at 10:47.
- Final hour (ckpts 192-202), before the reboot:
  - Second kick_dir KL spike at 05:55: kick_dir 0.3645, kick_power 0.035,
    policy kl 0.056 (first one 00:52, 0.377). Both single updates.
  - This time a visible dip followed: attacker vs rules 83.9/80.9 -> 77.0,
    78.0, 77.4, 80.2, 78.5, 77.6 -> 81.7, 81.3 (recovering); all-neural 2v2
    65 -> 56.7/56.3 -> 63-65. Keeper 11.5-12.6% (unaffected), defender
    8.5-9.8%, phase 1 1.02-1.19 (mean ~1.09).
  - Spreads ckpt 202: move kappa 172.1, kick kappa 736.4 (was ~729; +1% after
    the spike), z sigma 0.065, power 0.175, spin 0.367/0.373.
- Not relaunched: waiting for the user (no PPO without check-in).
  Restart option: from checkpoint202 into a fresh dir phase2_run87, same
  settings, launched detached via WMI.

## 10:53 (12-10), run87 launched (user's go)

- From checkpoints/phase2_run86/checkpoint202.pt into checkpoints/phase2_run87,
  same command line as run86 (phase 2, mix 1:0.35,2:0.65, total 300M),
  detached via WMI (parent WmiPrvSE.exe). Log: scratchpad ppo_run87.log.
- Pinned ai_config.json identical to run86's. First step 4,385,310,844 at
  ~10.2k steps/s; immobile eval 100%. No errors.

## 11:55 (12-10), run87 checkpoints 1-12: normal start

- Phase 1 vs rules 1.02-1.13, mean ~1.06 (a bit below run86's last 3 h,
  ~1.09-1.14; early checkpoints after a restart are noisy). Attacker 80-84%,
  keeper 12.6-13.7%, defender 8.0-9.8%, attacker vs network keeper 67-72%,
  all-neural 2v2 63-68%.
- Policy KL max 0.0266; per-head max move_dir 0.0104, kick_dir 0.072,
  kick_power 0.020 (no spikes). Direction pre-clip max 74. Ratio spikes 12.
  No errors.
- Spreads ckpt 12: move kappa 169.7, kick kappa 741, z sigma 0.065, power
  0.173, spin 0.369/0.373.

## 12:55 (12-10), run87 checkpoints 13-23: quiet

- Phase 1 vs rules 1.07-1.19, mean ~1.12 (back in run86's recent range).
  Attacker 80.7-82.8%, keeper 11.7-13.7%, defender 8.7-9.8%, attacker vs
  network keeper 66-72% (mean ~68, a touch lower than run86's ~70-73),
  all-neural 2v2 65-70%.
- Policy KL max 0.0130; per-head max move_dir 0.0071, kick_dir 0.060,
  kick_power 0.021. Direction pre-clip max 66. Ratio spikes 11. No errors.
- Spreads ckpt 23: move kappa 167.3, kick kappa 742, z sigma 0.065, power
  0.172, spin 0.371/0.376.

## 13:55 (12-10), run87 checkpoints 24-34: quiet

- Phase 1 vs rules 1.00-1.14, mean ~1.08. Attacker 80.7-83.5%, keeper
  12.2-13.3%, defender 9.1-9.8% (a touch above run86's ~8.5-9), attacker vs
  network keeper 69-72%, all-neural 2v2 64-71%.
- Policy KL max 0.0123; per-head max move_dir 0.0071, kick_dir 0.062,
  kick_power 0.022. Direction pre-clip max 81. Ratio spikes 11. No errors.
- Spreads ckpt 34: move kappa 164.8, kick kappa 743, z sigma 0.066, power
  0.169 (slowly tightening), spin 0.374/0.379 (slowly widening).

## 14:55 (12-10), run87 checkpoints 35-44: quiet

- Phase 1 vs rules 1.04-1.18, mean ~1.11. Attacker 80.7-83.0%, keeper
  12.4-13.5%, defender 8.9-9.8%, attacker vs network keeper 69-72%,
  all-neural 2v2 66.5-71.7% (slowly rising since run87 start).
- Policy KL max 0.0526 (one epoch-level reading; per-head max move_dir 0.0135,
  kick_dir 0.074, kick_power 0.027 -- no head spiked). Direction pre-clip max
  55. Ratio spikes 10. No errors.
- Spreads ckpt 44: move kappa 162.4, kick kappa 742, z sigma 0.066, power
  0.168, spin 0.376/0.382.

## 15:55 (12-10), run87 checkpoints 45-55: quiet

- Phase 1 vs rules 0.97-1.12, mean ~1.06. run87 hourly means so far 1.06,
  1.12, 1.08, 1.11, 1.06 -- oscillating within noise (per-eval sem 0.088,
  so ~0.027 for an 11-eval hourly mean); no trend.
- Attacker 80.4-85.7%, keeper 12.4-13.7%, defender 8.7-9.8%, attacker vs
  network keeper 67-71%, all-neural 2v2 66-71%.
- Policy KL max 0.0126; per-head max move_dir 0.0078, kick_dir 0.059,
  kick_power 0.023. Direction pre-clip max 100. Ratio spikes 11. No errors.
- Spreads ckpt 55: move kappa 160.1, kick kappa 741, z sigma 0.066, power
  0.168, spin 0.380/0.384.

## 16:55 (12-10), run87 checkpoints 56-66: phase 1 soft hour

- Phase 1 vs rules 0.99-1.06, mean ~1.02 -- lowest hourly mean since run86's
  evening (run87 hourly means: 1.06, 1.12, 1.08, 1.11, 1.06, 1.02). About 1.5
  sem of an hourly mean below the run87 average; watching, not acting. If the
  next hour is also ~1.02 or lower, it's a real drift and goes to the user.
- Keeper 12.8-13.9% (a touch higher), attacker 80.9-83.3%, defender
  8.3-9.3%, attacker vs network keeper 66.5-71%, all-neural 2v2 62.6-67.4%.
- Policy KL max 0.0123; per-head max move_dir 0.0072, kick_dir 0.067,
  kick_power 0.025. Direction pre-clip max 79. Ratio spikes 11. No errors.
- Spreads ckpt 66: move kappa 158.7, kick kappa 744, z sigma 0.066, power
  0.167, spin 0.382/0.386.

## 17:55 (12-10), run87 checkpoints 67-77: phase 1 back up, quiet

- Phase 1 vs rules 0.98-1.12, mean ~1.06 (back from 1.02 -- last hour was
  noise). Attacker 81-84%, keeper 12.4-13.9% (easing back), defender
  8.0-8.9%, attacker vs network keeper 65-74%, all-neural 2v2 63-73%.
- Policy KL max 0.0119; per-head max move_dir 0.0068, kick_dir 0.072,
  kick_power 0.023. Direction pre-clip max 62. Ratio spikes 11. No errors.
- Spreads ckpt 77: move kappa 156.6, kick kappa 737 (easing), z sigma 0.066,
  power 0.166, spin 0.383/0.389.

## 18:55 (12-10), run87 checkpoints 78-88: quiet

- Phase 1 vs rules 1.02-1.11, mean ~1.07. Attacker 81-86%, keeper
  11.3-13.0% (improving), defender 7.4-8.5% (best so far), attacker vs network
  keeper 69-74%, all-neural 2v2 64.6-68.7%.
- Policy KL max 0.0131; per-head max move_dir 0.0071, kick_dir 0.072,
  kick_power 0.022. Direction pre-clip max 58. Ratio spikes 11. No errors.
- Spreads ckpt 88: move kappa 154.8, kick kappa 737, z sigma 0.066, power
  0.166, spin 0.385/0.391.

## 19:55 (12-10), run87 checkpoints 89-99: quiet

- Phase 1 vs rules 1.01-1.15, mean ~1.07. Attacker 82.4-84.3%, keeper
  11.7-13.0%, defender 7.8-8.9%, attacker vs network keeper 65-74%,
  all-neural 2v2 63.5-69%.
- Policy KL max 0.0162; per-head max move_dir 0.0073, kick_dir 0.079,
  kick_power 0.023. Direction pre-clip max 67. Ratio spikes 11. No errors.
- Spreads ckpt 99: move kappa 152.2, kick kappa 736, z sigma 0.066, power
  0.165, spin 0.387/0.394.

## 20:55 (12-10), run87 checkpoints 100-110: phase 1 low hour (1.00)

- Phase 1 vs rules 0.97-1.07, mean ~1.00 -- the lowest hourly mean of
  run85/86/87 (win 60.3%, opponent box possession 309/920 vs ~298 usual).
- Context, hourly means since run85 start (2026-12-09 01:00): 1.04-1.14, mostly
  1.05-1.08; one 1.03 hour at 16:00 today was followed by 1.06-1.07. So a
  single ~2-sem low hour, not yet a trend. Bigger picture: phase 1 has been
  flat at ~1.06 for ~44 h -- PPO isn't improving it, just holding it.
- Phase 2 fine: attacker 81-86%, keeper 11.7-12.8%, defender 8.3-9.3%,
  attacker vs network keeper 69-73%, all-neural 2v2 63.5-70%.
- Policy KL max 0.0202; per-head max move_dir 0.0104, kick_dir 0.074,
  kick_power 0.026. Direction pre-clip max 116. Ratio spikes 11. No errors.
- Spreads ckpt 110: move kappa 149.2 (172 at run87 start, 265 at run85
  start), kick kappa 739, z sigma 0.066, power 0.166, spin 0.391/0.398.

## 21:55 (12-10), run87 checkpoints 111-121: second low phase-1 hour

- Phase 1 vs rules 0.96-1.07, mean 1.013 -- second hour in a row near 1.00
  (20:00 1.00, 21:00 1.01). Last 22 evals mean ~1.006 vs the ~1.06 the run
  held for ~44 h: ~0.05 lower, ~2.5-3 sem. Treating as a real (small) decline.
  Outcome mix: opponent reaches its box in ~308/920 episodes vs ~299 before.
- Phase 2 meanwhile at its best: attacker vs rules 82.6-85.4%, attacker vs
  network keeper 70.9-75.4% (up from ~69-71), all-neural 2v2 65.7-71.7%;
  keeper 12.4-13.5%, defender 8.5-9.3%. Looks like phase 2 gaining at phase 1's
  expense (mix is 1:0.35, 2:0.65) -- untested idea.
- Policy KL max 0.0708; one update at 21:48 with kick_dir 0.102 / kick_power
  0.039 / move_dir 0.018 (above usual, far below the 0.37 spikes). Direction
  pre-clip max 167. Ratio spikes 11. No errors.
- Spreads ckpt 121: move kappa 147.4, kick kappa 740, z sigma 0.067, power
  0.166, spin 0.395/0.399.
- No action taken; raised with the user (options: keep watching / deterministic
  comparison vs a run86 ckpt from the 1.14 hours / raise the phase-1 share in
  a fresh run dir).

## 22:55 (12-10), run87 checkpoints 122-132: phase 1 partly back

- Phase 1 vs rules 0.97-1.09, mean 1.040 (after 1.00 and 1.01). Last 3 h
  mean ~1.02 -- still a little below the ~1.06 baseline; user's call on the
  options raised at 21:55 still pending.
- Attacker 79.8-83.3% (back from 83-85), attacker vs network keeper
  70.2-73.9%, all-neural 2v2 65.9-74.8%, keeper 12.2-13.7%, defender 8.0-9.3%.
- Policy KL max 0.0185; per-head max move_dir 0.0083, kick_dir 0.088,
  kick_power 0.030. Direction pre-clip max 54. Ratio spikes 11. No errors.
- Spreads ckpt 132: move kappa 146.5, kick kappa 732 (easing), z sigma 0.067,
  power 0.166, spin 0.397/0.402.

## 23:55 (12-10), run87 checkpoints 133-143: phase 1 back, keeper soft

- Phase 1 vs rules 1.00-1.10, mean 1.054 -- back at the ~1.06 baseline; the
  20:00-21:00 dip (1.00, 1.01) looks transient after all (hourly means since:
  1.04, 1.05). Retracting "real decline"; the 21:55 question is moot unless it
  recurs.
- Keeper vs rules 13.0-15.0% (mid-hour 14.1-15.0%, ending 13.3%): a bit above
  its 12-13% norm, no KL spike behind it (policy KL max 0.0172; per-head max
  move_dir 0.0074, kick_dir 0.093, kick_power 0.028). Watching.
- Attacker 81.3-84.3%, attacker vs network keeper 68.5-74.6%, all-neural 2v2
  64.8-70.2%, defender 8.0-9.6%. Direction pre-clip max 68. Ratio spikes 11.
  No errors.
- Spreads ckpt 143: move kappa 144.7, kick kappa 726 (easing from 740), z
  sigma 0.067, power 0.166, spin 0.400/0.406.

## 00:55 (12-11), run87 checkpoints 144-154: quiet

- Phase 1 vs rules 1.00-1.10, mean 1.057 (baseline). Keeper vs rules
  12.8-14.6%, mean ~13.6 (hourly means 12.8 -> 14.0 -> 13.6; a little above its
  12-13% norm, no KL spike behind it -- watching). Attacker 79.3-83.0%,
  attacker vs network keeper 69.8-73.9%, all-neural 2v2 64.1-70.7%, defender
  8.0-9.6%.
- Policy KL max 0.0131; per-head max move_dir 0.0072, kick_dir 0.083,
  kick_power 0.028. Direction pre-clip max 62. Ratio spikes 11. No errors.
- Spreads ckpt 154: move kappa 143.4, kick kappa 726, z sigma 0.067, power
  0.165, spin 0.404/0.409.

## 01:55 (12-11), run87 checkpoints 155-164: slow drift in phase 1 and keeper

- Phase 1 vs rules 1.00-1.04, mean 1.020. run87 hourly means: 1.06, 1.12,
  1.08, 1.11, 1.06, 1.03, 1.06, 1.07, 1.06, 1.00, 1.01, 1.04, 1.05, 1.06, 1.02.
  First 6 h mean ~1.08, last 6 h ~1.03: a slow ~0.05 slide over ~15 h, with
  noise on top (so 23:55's "transient" call was too quick; it's a slow drift,
  not a step).
- Keeper vs rules 13.3-14.6%, mean ~13.9 (hourly ~12.5 earlier in run87 ->
  14.0, 13.6, 13.9 the last 3 h): slow drift up too, no KL spike behind it.
- Attacker vs rules 82.8-85.0% (up), attacker vs network keeper 69-72%,
  all-neural 2v2 64-69%, defender 8.0-9.3%. Defending roles (phase-1 defence,
  keeper) slipping while the attacker gains -- consistent with the earlier
  untested idea of phase 2 attack gaining at the others' expense.
- Policy KL max 0.0123; per-head max move_dir 0.0066, kick_dir 0.077,
  kick_power 0.023. Direction pre-clip max 56. Ratio spikes 10. No errors.
- Spreads ckpt 164: move kappa 141.6, kick kappa 727, z sigma 0.067, power
  0.165, spin 0.407/0.412.
- No action (no PPO changes without the user). For the user in the morning:
  same options as 21:55 (seeded det comparison vs run86 ckpt ~165 / larger
  phase-1 share / keep going).

## 02:55 (12-11), run87 checkpoints 165-176: quiet, keeper back

- Phase 1 vs rules 0.98-1.09, mean 1.029 (still in the ~1.02-1.04 band of the
  last 7 h, vs ~1.08 early in run87). Keeper back to 12.8-13.5%, mean 13.05.
  Attacker 83.0-85.4%, attacker vs network keeper 69-73.5%, all-neural 2v2
  64.6-71.1%, defender 8.3-9.1%.
- Policy KL max 0.0132; per-head max move_dir 0.0067, kick_dir 0.083,
  kick_power 0.025. Direction pre-clip max 112. Ratio spikes 12. No errors.
- Spreads ckpt 176: move kappa 139.5, kick kappa 729, z sigma 0.067, power
  0.164, spin 0.410/0.415.

## 03:55 (12-11), run87 checkpoints 177-186: phase 1 decline now clear

- Phase 1 vs rules 0.87-1.04, mean 0.978 (two evals at 0.874 / 0.906, the
  lowest single values of run85-87). run87 hourly means: ~1.08 over the first
  6 h -> 1.00-1.05 -> 0.98 now. Outcome mix: opponent reaches its box in
  304-328/920 episodes (baseline ~298), own box 533-565 (baseline ~565).
  Phase-1 vs immobile now mostly 19/20 (one recurring timeout), was 20/20.
- Phase 2 unaffected or better: attacker 82.4-85.9%, keeper 11.7-13.0%
  (mean 12.3), defender 8.0-8.9%, attacker vs network keeper 68.7-74.3%,
  all-neural 2v2 66.7-70.9%.
- Policy KL max 0.0156; per-head max move_dir 0.0082, kick_dir 0.084,
  kick_power 0.027. Direction pre-clip max 76. Ratio spikes 10. No errors.
- Spreads ckpt 186: move kappa 137.9, kick kappa 731, z sigma 0.068, power
  0.163, spin 0.414/0.416.
- Tried to launch the deterministic phase-1 comparison (scratchpad
  compare_p1.py, 4 workers: run86 ckpt170 vs run87 ckpt60 vs run87 ckpt186);
  the permission system blocked it while the user is away, so not run. No
  training changes. Decision for the user.

## 04:55 (12-11), run87 checkpoints 187-197: phase 1 partly back again

- Phase 1 vs rules 0.99-1.07, mean 1.032 (after 0.978); opponent box mean
  305/920. Still below run87's first-6-h ~1.08 -- the slow slide stands, the
  0.87/0.91 evals last hour were the noisy low end of it.
- Phase 2 strong: attacker 83.7-87.0%, attacker vs network keeper 69.6-76.3%
  (best so far), all-neural 2v2 67-70%, keeper 11.5-12.8% (mean 12.4),
  defender 8.5-9.1%.
- Policy KL max 0.0204; per-head max move_dir 0.0099, kick_dir 0.072,
  kick_power 0.025. Direction pre-clip max 71. Ratio spikes 11. No errors.
- Spreads ckpt 197: move kappa 136.3, kick kappa 733, z sigma 0.068, power
  0.163, spin 0.415/0.420.

## 05:55 (12-11), run87 checkpoints 198-208: quiet

- Phase 1 vs rules 0.96-1.09, mean 1.041 (opp box 304/920); last 4 h means
  0.98, 1.03, 1.04 -- holding a bit under run87's early ~1.08.
- Attacker 84.1-85.7%, attacker vs network keeper 70.4-75.4%, all-neural 2v2
  67-72%, keeper 12.4-13.5% (mean 12.7), defender 7.4-8.7%.
- Policy KL max 0.0124; per-head max move_dir 0.0060, kick_dir 0.092,
  kick_power 0.027. Direction pre-clip max 57. Ratio spikes 11. No errors.
- Spreads ckpt 208: move kappa 135.7 (slide slowing, ~0.1/ckpt), kick kappa
  734, z sigma 0.068, power 0.162, spin 0.416/0.423.

## 18:55 (12-11), run87 killed by another Windows Update reboot at 06:12

- System event 1074 at 06:12:05: MoUsoCoreWorker.exe (Windows Update
  orchestrator) initiated a restart on behalf of SYSTEM. Same failure as run86
  (worker pipes broke, EOFError tracebacks). Last checkpoint
  checkpoints/phase2_run87/checkpoint211.pt (06:08).
- The session's hourly watchdog did not fire between 05:55 and 18:55, so this
  was only noticed now (~12.7 h lost).
- State at death (ckpts 198-211): phase 1 ~1.04 (slightly below run87's early
  ~1.08), phase 2 strong (attacker 84-86%, keeper ~12.7%, defender ~8%), no KL
  spikes, move kappa 135.7.
- Not relaunched: needs the user's go. Windows Update needs pausing or active
  hours set, or it will keep killing overnight runs.
