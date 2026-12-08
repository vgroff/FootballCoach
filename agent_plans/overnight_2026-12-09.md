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
