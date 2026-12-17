# 2v2 passing: why the network does not pass, and how to teach it (2026-12-14)

**Status: part 1 (coarse search) is superseded.** Its reading "at the training tiers there is almost nothing to gain" was WRONG: a stronger
search (part 2) finds clear gains there too. Scripts: `agent_plans/probes_2v2_passing/`.

# Part 1: coarse search, 10 passes per moment (superseded)

Scripts: `agent_plans/probes_2v2_passing/` (`PYTHONPATH=src python pass_search.py MATCHES PROCS OUT.json`, then the two analysers).
Checkpoint: phase2_run87/checkpoint211, all four players on the network, sampled actions, training tick (0.04 s, decision every 6 ticks).

## Method
About every 0.72 s while A has the ball (max 6 per match) and B is onside, the match is copied. 10 different passes
(to feet, planned through balls, random points/pace around B) are played to the end, 6 times each; A's own play gets 10 replays as the
luck control. The best pass and own play are then compared on 24 FRESH seeds each, plus 12 with rules-driven B until he receives.
150 matches per setting. Training tiers = boosted A/B vs patsy defender; viewer tiers = championship A, premier B vs premier defender.

## Results
| | training tiers | viewer tiers |
|---|---|---|
| moments with B onside | 372 | 589 |
| own play scores from there (fresh seeds) | 74.1% | 46.6% |
| best of 10 passes scores (fresh seeds) | 48.8% | 39.4% |
| same pass, B rules-driven until he receives | 56.4% | 49.5% |
| pass at first moment the search clearly prefers it (lead > 0.4): change in goals per match | +1.4 [-0.1, 3.0] pts | **+11.5 [8.7, 14.2] pts** |
| matches where that happens | 5% | 43% |
| states clearly better on search AND >= 25 pts better on fresh seeds | 4 / 372 | 50 / 589 |
| B receives the chosen pass: network B / rules B | 27% / 58% | 49% / 72% |
| goal rate once the network B has received | 62% | 55% |

- "At least 1 of 10 one-off passes scores" in lost matches: 60% / 73%, but replaying A's OWN play 10 times: 96% / 98%. That criterion selects luck; examples must be confirmed on fresh seeds.
- All tried passes (unselected) are received only 14% / 23% of the time and are worth about -0.5 / -0.7 to A, so random exploration is punished.
- Critic: NOT generally pessimistic about passes (predicted -0.28 / -0.84, actual -0.51 / -0.73). It separates good from bad passes weakly (median within-state correlation 0.30 / 0.26, partly limited by 6 playouts per pass). An early impression from 8 matches that it hates passes was selection.

# Part 2: strong search (`passval4.py`, 66 kicks per moment, every decision, 120 matches)
Gain in points per match (goal = 100 points) when real passes to B confirmed on fresh seeds are played:

| tiers, B driven by | gain |
|---|---|
| training, network B | +6 |
| training, rules B | **+19** (goal rate in those moments 53% -> 88%) |
| viewer, network B | +17 |

B's running is the biggest limit. `handover.py` (passes found for a rules B, training tiers), B receives:
network B 27%; rules for 0.72 s 40%; for 1.2 s 64%; until he receives 99%. So the whole run has to be taught, half a run is not enough.
The move kappa is NOT the cause: kappa x30 or a deterministic B leave it at 22%, and in full matches deterministic / high-kappa attackers
score more (68 -> 75%, 38 -> 49%) but B still has the ball in ~1% of matches.

# Part 3: a small model of a good pass (`passmodel.py` trains it, `expert.py` plays it and makes data)
Ensembles predict P(goal) and P(B receives) for a kick, and P(goal) of A's own play. The first version chose its own errors (said 79-85%,
got 38%); rounds of playing its choices and retraining, plus a pessimism penalty, fixed that. 500 unseen matches, rules-run B, margin 0.1:
training tiers **+7.5 [6.0, 9.2]** points per match, mixed tiers **+11.2 [9.3, 13.1]**; B receives 96-97%; predictions calibrated.
In the code: `ai/bc/pass_model.py`, `PassModelExpert` in `ai/bc/role_experts.py` (`curriculum.phase2.pass_teacher`, off by default).

# Part 4: teaching the network (refit)
Baseline, run87 checkpoint211, whole all-network matches (`netcheck.py`, 800 each): goals training 69.1%, hard 43.9%, viewer 40.8%;
B had the ball in 0.1 / 1.5 / 2.0% of matches.

**run88 failed.** Pass labels through the BC loss (cosine aim). Held-out numbers looked fine (P(kick) on wanted passes 4 -> 44%, drift <= 0.12)
but after cycle 3 whole matches gave 37% (training) and 6% (viewer). `diag.py`: A kicked in 49% of the decisions where a pass was wanted,
but also in 42% where it was not and 27% with B offside, ~14 deg off sideways and 15 deg in height. The labels themselves are sharp (two
draws differ by 0.7 deg). Lesson: held-out fit numbers do not replace whole matches, and leakage into "don't pass" states must be measured.

**run89: better aim, still not usable; stopped after cycle 3, no PPO from it.** Pass targets go through the same sharp KL as the network
teacher (`attach_pass_targets`), the carrier's other decisions weigh 4x, spin is pulled to zero on pass rows, and more steps are taken
(3 epochs, lr 1.5e-4, 4 cycles kept, 85% 2v2). Held-out episodes ("before" = the fresh rollout before any fit):

| | before | cycle 1 | cycle 2 | cycle 3 |
|---|---|---|---|---|
| P(kick), pass wanted | 0.05 | 0.23 | 0.30 | 0.36 |
| P(kick), no pass wanted (network teacher 0.05-0.08) | - | 0.16 | 0.12 | 0.15 |
| yaw error, median | 27 | 11 | 7 | 5 deg |
| pitch error, median | 9 | 13 | 12 | 12 deg |
| drift vs run87, phase 2 real / cf (KL; gate 0.3 / 0.6) | 0 | 1.00 / 0.66 | 0.84 / 0.97 | 0.56 / 0.87 |

Cycle 2 in 100 "hard" matches (`diag.py`): 5 goals (baseline 43.9%, from 800 matches); kicks in 35% of the wanted, 20% of the not-wanted
and 22% of the B-offside decisions; 38 of the 45 kicks on wanted passes went to the defender or keeper, 3 to B. Cycle 3 was not played out.

# Part 5: why run89 failed: B, not A's aim
`learn.py` (1500 stored states): flat-only passes (<= 4 deg) keep ~95% of the teacher's value (mean lead 0.053 vs 0.056) and the label becomes
repeatable (redraw 90%: 2.7 deg vs 14). But a 12 deg height miss costs almost nothing by the model (0.71 -> 0.70), so height does NOT explain
the lost passes. The KL does punish height (sigma_z 0.0675: 12 deg = ~5 nats, 5 deg of yaw = ~3), so a weak height loss is ruled out too.

`cross.py`, "hard", 200 matches per row: who makes the pass (learned / teacher's exact kick) x who makes B's run:

| network | A's pass | B's run | goals | B first on the ball, of passes |
|---|---|---|---|---|
| run89 cycle 3 | learned | network | 2% | 7% |
| run89 cycle 3 | teacher | network | 2% | 9% |
| run89 cycle 3 | learned | rules | 20% | 77% |
| run89 cycle 3 | teacher | rules | 24% | 89% |
| run87 | own play | network | 37% | 0% |
| run87 | teacher | rules | **60%** | 90% |
| run87 | teacher, flat only | rules | **56%** | 92% |

Training tiers, run87: own play 68%, flat teacher + rules B 74%. So A had mostly learned to pass; B did not run onto the ball, and A gave up
his own shots for those passes (first kick not at goal in 185 of 200 matches, run87 118: `solo.py`). Causes found in the code: B hardly ever
sees a real pass in the student's own rollouts; his run was taught with the soft cosine loss; and the pass teacher also labelled B on the
ball, where the pass model was never trained (a likely, untested reason for the worse finishing after a received pass: 34% vs 62%).

**run90**: half the 2v2 episodes PLAY the teacher's passes (`pass_teacher.play_prob`, refit only, PPO refuses it), the run goes through the KL
(`role_bc_kl_weight`), flat passes only, pass labels for A only, lr 7e-5, carrier's no-pass rows weigh 8x. **Stopped in cycle 3: out of memory** (63 GB; now fixed, `slice_parts`) and under-trained (the fit KL still fell
8.6 -> 7.4 -> 6.8 over cycle 2's three epochs). Cycle 2, "hard", teacher's flat passes, 120-150 matches per row (`cross_parts.py`):

| B | B first on the ball |
|---|---|
| network | 21% (run89: 9%) |
| rules until the kick, then network | 26% |
| network until the kick, then rules | **88%** |

So his position is fine; his reaction to the ball in flight is what is missing. Goals, all network: 17% (run87 37%). Drift vs run87 0.64 / 1.15
(phase 2 real / cf), phase 1 0.72. run87's B mostly stood still (the rules run moves in ~87% of those decisions).

**run91**: 10 epochs, batch 4000, 2 cycles kept, rows with the ball in flight weigh 6x. Fits much better (cycle 1 held-out: direction 6.3 deg
and move/stand 84% right with a pass on its way; run90 cycle 2: 11.5 deg, 65%), drift no better (0.68 / 1.16). Stopped in cycle 2 because of
part 6: the lessons themselves were wrong.

# Part 6: B's lessons were wrong, twice (`ceiling.py`, `flight.py`)
`flight.py`: after the kick the network B (run90 cycle 2) is only 9-17 deg off and sprinting, and as far off on passes he receives as on
those he loses, so direction is not the story. So: what does a PERFECT copy of the labels get? "hard", teacher's flat passes, the same 90
matches per row:

| B | B first on the ball | goals after the pass |
|---|---|---|
| rules AI itself (other seeds, 200 matches) | 92% | 58% (run87 network elsewhere) |
| labels copied exactly, held 6 ticks | 55% | 28% |
| ... with 5 deg noise / turned 12 deg | 55% / 36% | 38% / 22% |
| labels asked and applied every tick | 69% | 34% |
| **held labels** (`ai/bc/held_label.py`) | 64% | 34-36% |
| every tick, no kick armed off the ball | 92% | 48% |
| **held labels, no kick armed off the ball** | **92%** | **50%** |
| network B / the same without an armed kick | 26% / 40% | 11% / 13% |

1. The label was the rules order's output at ONE tick, the network holds its action for six: a one-tick brake became 0.24 s of standing.
2. The network's kick gate was never taught off the ball. A kick decided while running arms a first-time kick, so B touched 95% of those
passes first but knocked a third straight on.

Later tested: the one-tick label without the armed kick gets 86% (goals after 46%), so the held label adds ~6 points, inside the +-10
points of 90 matches. Correction: the fix is mostly the kick gate, the held label is a small extra.

**run92**: held labels (`curriculum.phase2.expert_hold_labels`), the kick gate taught off on the run rows, taught rows weigh less against the
plain teacher rows, counterfactual weight 0.5, lr falls to a tenth within each cycle (drift). Result: cycle 1 taught the gate off
(P(armed kick) off the ball 0.47 -> 0.04) but drift was 0.74 real / 1.50 counterfactual and hard matches were teacher/net B first 29%,
net/net 8% goals. The fit rows' KL equals the held-out KL, so this is not over-fitting: the taught rows pull the whole policy. Stopped.

# Part 7: capping the taught rows (`fit_sweep.py`, one stored batch, from run87, 10 epochs)
The batch run92 cycle 1 collected (820,578 rows, 3,436 pass rows, 133,924 run rows) refit with variants. `taught_row_kl_cap` c weighs a
taught row by 1/(1+KL/c): a row that disagrees by far less than c gets its full weight, a hopeless one stops dominating.

| variant | drift real / cf | B direction, pass on its way | A P(kick) when a pass is wanted |
|---|---|---|---|
| no cap (run92's setting) | 0.95 / 1.67 | 13 deg | 0.16 |
| cap 5 | 0.23 / 0.32 | 11 deg | 0.075 |
| cap 2 | 0.18 / 0.24 | 14 deg | 0.031 |
| cap 5, own rows x3 | 0.13 / 0.16 | 10.4 deg | 0.07 |
| cap 5, lr 2e-4 | 0.24 / 0.38 | 8.1 deg | 0.087 |

Hard matches (150): cap5_lr2 teacher/net B first 67%, goals after 35%; but net/net only 17% goals (run87 41-44%).
Split, "viewer" scenario, 200 each: new attackers vs run87 defence 12% goals; run87 attackers vs new defence 38%; run87 vs run87 38%.
So the defence is unchanged and the drift numbers inside the gates hid a broken attack: A's first kick "elsewhere" 148 of 200 with 9 goals
(run87: 118 with 46).

## PPO after the refit (user, 2026-12-14): ~70% of matches fully neural 2v2
Phase 2 plays ~82% of the matches at phase mix 0.35 / 0.65 (run87: 7292 of 8895 episodes); `second_attacker_prob` 0.85 gives 70% 2v2, and
`controllers_2v2` must make attacker, defender and goalkeeper all neural. Also set `pass_teacher` to null.

# Part 8: A, not B, broke; the run rows covered A's own dribble (`solo_mix2.py`, `akicks.py`)
Role swaps, "viewer" scenario, run87 defence, 200 matches each:

| attackers | goals |
|---|---|
| run87 A + run87 B | 38% |
| run87 A + new B (cap5_lr2) | 36% |
| new A + run87 B | 14% |
| new A + new B | 12% |
| 1v2, new A / run87 A | 54% / 64% |

Every kick by A (200 matches): run87's A gets back 65 dribble touches and loses 27; the new A gets back 6 and loses 55, and shoots 42
times against 132. Cause: `role_bc_rows` (off_ball_with_teammate_only) takes "ball loose, last touched by my team" as "a pass on its way",
which also covers the carrier right after his own dribble touch. Those rows got the rules AI's off-ball run (57% stand, kick never) at
weight 4. In the stored batch 41,673 of the 83,494 loose-ball run rows have the labelled player nearer the ball than his mate.
Fix: `curriculum.<phase>.expert_skip_own_loose_ball` makes `RulesExpert` return no label while the ball is loose from the labelled
player's own touch (those rows go back to the network teacher). The observation cannot tell whose touch it was; the expert can.
Offline check on the stored batch (cap 5, lr 2e-4, the near-ball loose run rows dropped as a stand-in): goals 12% -> 23.5%, touches got
back 6 -> 34, drift 0.16 / 0.24.

# Part 9: A's pass rows cost goals (same stored batch, near-ball loose run rows dropped, lr 2e-4, cap 5)
`akicks2.py`, "viewer" scenario, run87 defence, 200 matches. "Aimed at B" = hard kicks that are not shots, within 15 deg of B.

| refit | goals | hard non-shots | aimed at B | P(kick) where a pass is wanted |
|---|---|---|---|---|
| run87 itself | 36% | 51 | 51% | ~0.06 |
| no pass rows | 34% | 57 | 16% | 0.02 |
| row cap, pass weight 1 / 4 | 26.5% / 23.5% | 73 / 102 | 22% / 56% | 0.03 / 0.09 |
| per-head cap (`taught_kl_cap_per_head`), pass weight 1 / 4 | 27% / 18.5% | 79 / 146 | 32% / 64% | 0.06 / 0.20 |

With the row cap a pass row's ~100-nat aim miss shrank the whole row, so A learned WHERE (towards B) and hardly WHEN: his ordinary
kicks bent towards B. The per-head cap teaches the gate (0.20), but from one batch his aim is not good enough (19% within 4-5 deg) and
the extra passes are lost. run93: per-head cap, pass weight 1, own-touch fix, several cycles (pass rows pile up); each cycle checked in
whole matches, and pass weight 0 if goals stay under ~30% (B learns to receive, PPO learns A's passes).

**run93** (pass weight 1): cycle 1 drift 0.19 real / 0.21 cf, B's run direction 2.4 deg (mate on ball) / 6.6 deg (pass on its way); 200
matches against run87's defence: 25% goals, as the stored-batch test predicted. Stopped. **run94**: the same with pass weight 0 (pass rows
out of the fit, A's other on-ball rows still at weight 4). A's passes are left to PPO, with a B who now runs and receives.

run94 cycle 1 (drift 0.13 real / 0.16 cf; B's run direction 2.7 / 7.0 deg):

| check | run87 | run94 cycle 1 |
|---|---|---|
| "viewer", 200, against run87's defence: goals | 36% | 36% (dribble touches got back 48, run87 65) |
| hard, 150, teacher plays A's passes, network B: B first / goals | 19% / 18% | **50% / 31%** |
| hard, 150, all network: goals | 37% (200) | 41% |

A keeps his play, B now runs onto and receives passes. A does not pass on his own yet (in the teacher's pass moments he shoots):
that is for PPO.

run94 cycle 2 (drift 0.14 real / 0.26 cf): against run87's defence 32.5% (cycle 1 36%, run87 36%; +-3.4 points at 200);
hard, teacher passes: **B first 68%, goals 45%** (run87 19% / 18%); hard, all network: 43% (run87 37%). Refit stopped in cycle 3.

## PPO run95 (started 2026-12-15)
From `phase2_run94/cycle2.pt`, phase mix 1:0.35,2:0.65, 300M steps (as run87). `controllers_2v2`: attacker, defender, goalkeeper
always neural with a second attacker (~70% of matches fully neural 2v2); `pass_teacher` null; expert hold / own-touch labels off (BC
coefficients are 0 in PPO, the labels would only cost time). Watch: share of A's kicks that go to B and reach him, goals in 2v2
vs 1v2, phase-1 regression.

# Part 10: PPO run95 did not learn to pass; why the refit cannot copy the passes (2026-12-15)
**run95** (from run94 cycle 2, ~71% fully neural 2v2, 63 checkpoints / ~7 h): evals flat; A much better alone (53.5% goals against run87's
defence, from 32.5%) but 3 of ~300 kicks by A reached B. Stopped (user: refit properly if no passing after 7 h).

**Forced pass** (`cross_net.py`, hard, B = rules AI, 150): in the pass model's moments A must kick.
| A's kick | B first | goals after |
|---|---|---|
| the pass model's exact kick | 92% | 51-65% |
| network after pass rows (aim 6.5 deg) | 63% | 27% |
| network without (run87 / run95, ~24 deg) | 26% | 14-18% |
So aim precision decides; ~4.5 deg gives ~80%.

**Labels are deterministic** (`labelnoise.py`, 10 seeds per moment): 100% agree, kicks 0.5 deg apart. Share of A's decisions (B onside)
wanting a pass: hard 52%, training tiers 11-14%; at training tiers 38-40% of matches have at least one.

**Stored-batch fits** (`fit_sweep_rep.py`; P(kick) wanted / not wanted, run87 0.06; goals against run87's defence, run87 36%):
| variant | aim (forced pass) | P(kick) | goals |
|---|---|---|---|
| pass rows x20, weight 4 | 4.6 deg, B first 82% | 0.79 / 0.30 | 8.5% |
| all on-ball rows x20, weight 4, 10 epochs | 4.5 deg, 76% | 0.28 / 0.10 | 19% |
| same, 40 epochs | 4.7 deg, 79% | 0.40 / 0.09 (trained-on rows 0.49) | 20% |
Weight alone (x20, no cap) barely helps: Adam scales the step to the whole gradient and a minibatch holds ~17 pass rows; repeating
rows does. Over 40 epochs aim on trained-on rows reaches 1.7 deg but stays 5.7 deg held-out (too few distinct examples); the kick gate
on pass rows plateaus near 0.5 even on trained-on rows, spread out, lower where the ball moves faster (4.1 vs 1.9 m/s; the pass model
sees no ball state -- untested lead). In matches A now passes in wanted moments (72 hard kicks, 30 reach a one-batch network B) but also
loses 56 kicks where no pass is wanted and dribbles less (11 touches got back, run87 65).

Proposed next (awaiting the user): refit run96 = run94 + pass weight 4 + all on-ball rows x20 + 20+ epochs + hard-skewed 2v2 tiers,
scored in matches every cycle.

## run96 (refit, user's go-ahead 2026-12-15): run94 + pass rows weight 4 + on_ball_repeat 20 + 20 epochs + hard-skewed 2v2 tiers
Checks per cycle (`akicks2.py` against run87's defence, 200; `cross_net.py` forced pass, rules B, hard 150; `cross_flat.py` all network, hard 150):

| check | run87 | cycle 1 | cycle 2 | cycle 3 |
|---|---|---|---|---|
| A against run87's defence: goals | 36% | 23.5% | 30.5% | 32% |
| ... A's kicks in pass moments that reach B | - | 41 / 105 | 74 / 108 | 84 / 105 |
| ... hard kicks lost where no pass is wanted | 14 | 50 | 47 | 37 |
| hard, all network: goals | 37% | 25% | 43% | 43% |
| ... passes / B first / goals after | ~1 | 79 / 38% / 27% | 88 / 68% / 47% | 87 / 71% / 46% |
| forced pass: aim / B first | ~24 deg / 26% | 4.3 deg / 78% | 4.2 / 80% | 4.8 / 78% |
| drift p2 real / cf; p1 real | - | 0.36 / 0.69; 0.45 | 0.44 / 0.82; 0.45 | 0.33 / 0.59; 0.40 |

First refit whose network passes in whole matches.

| check | cycle 4 | cycle 5 |
|---|---|---|
| A against run87's defence: goals | 31.5% | **38.5%** |
| ... in pass moments to B / hard kicks lost, no pass wanted | 70 of 110 / 41 | 67 of 90 / 34 |
| hard, all network: goals / passes / B first | 39% / 85 / 62% | **44% / 84 / 73%** |
| drift p2 real / cf; p1 real | 0.37 / 0.56; 0.39 | 0.32 / 0.69; 0.41 |
Refit stopped in cycle 6.

## PPO run97 (user's go-ahead 2026-12-15, "monitor it closely; if it forgets passing, redo the refit better")
From `phase2_run96/cycle5.pt`, as run95 (phase mix 0.35/0.65, 300M steps, ~70% fully neural 2v2, pass teacher and expert labels off),
2v2 tiers kept hard-skewed. Watched every few checkpoints with `cross_flat.py` net/net at hard AND training tiers (passes, B first, goals).

run97 pass watch (`passwatch.sh`, all network, 100 matches per tier; "passes" = A's first kick in a pass moment):
| ckpt | hard: goals / passes / B first | training: goals / passes / B first |
|---|---|---|
| start (run96 c5, 150) | 44% / 84 / 73% | 69% / 22 / 55% |
| run87 (150) | 37% / ~1 / - | 73% / 4 / 0% |
| 1 | 36% / 59 / 68% | 67% / 17 / 47% |
| 5 | 38% / 53 / 64% | 67% / 16 / 62% |
| 10 | 39% / 53 / 64% | 66% / 8 / 62% |
| 15 | 52% / 47 / 62% | 73% / 9 / 56% |
| 20 | 43% / 42 / 52% | 63% / 6 / 67% |

Stopped run97 at checkpoint 20 (2026-12-15 17:47): passing fell steadily at both tiers (hard 59 -> 42 passes and B first 68% -> 52%; training 17 -> 6), i.e. PPO is unlearning the refit's passing as run95 did. Next: a better refit, not more PPO from this start.

### Why run97 unlearned passing (probes, 2026-12-15, no training)

Advantage probe (`adv97.py`, the trainer's own GAE rollout path, 400k phase-2 steps per checkpoint, pass teacher labelling only with play_prob 0; advantage in units of its std):

| ckpt | pass-wanted rows | A passes (kick within 15 deg of label) | adv: pass / other kick / no kick | P(kick) in pass moments |
|---|---|---|---|---|
| run96 c5 | 3,320 | 48% | -0.02 / -0.06 / +0.01 | 0.54 |
| run97 1 | 3,476 | 46% | +0.12 / -0.05 / +0.01 | 0.52 |
| run97 10 | 6,414 | 17% | +0.12 / -0.03 / -0.01 | 0.23 |
| run97 20 | 7,965 | 11% | +0.13 / -0.03 / -0.03 | 0.17 |

The reward does not tell PPO that passing is bad: from checkpoint 1 on, a pass gets about +0.12 std more advantage than not kicking (se ~0.03). The kick gate in pass moments still fell from 0.52 to 0.17. A holds the ball longer, so there are more pass moments.

Gradient attribution (`gradprobe.py`). For each slice of PPO's own batch, the kick gate's policy gradient (normalised advantage x grad log Bernoulli, on kick-opportunity rows, weighted like the 0.35/0.65 phase mix) is projected on J = mean kick logit in pass moments, both as plain SGD and divided by the checkpoint's Adam sqrt(v):

| slice | ckpt 1: rows / adv kick vs no kick / effect on J (Adam) | ckpt 10: same |
|---|---|---|
| phase 2, pass moments | 3,540 / +0.09 vs +0.10 / -172 | 6,155 / +0.14 vs +0.03 / +462 |
| phase 2, A on ball with B, no pass wanted | 62,327 / -0.06 vs +0.03 / **-1,256** | 65,874 / -0.03 vs +0.02 / -214 |
| phase 2, no mate | 15,289 / - / +14 | 15,997 / - / -13 |
| phase 1 | 50,258 / - / +26 | 54,487 / - / +61 |
| entropy (all slices) | ~ +90 | ~ +80 |

- At checkpoint 1, the push down comes mostly from A's other on-ball moments with B present. A kick there is bad (-0.06), and the gate does not separate those moments from pass moments, so lowering it there lowers it in pass moments too, about 7x the pass rows' own (here neutral) push. Phase 1 and the games without B barely matter.
- At checkpoint 10, the gate's own gradient pushes up in pass moments, yet the gate kept falling to checkpoint 20. That part is unexplained. Candidates (untested): the trunk moved by other heads or the value loss, or Adam momentum. These are one-step linear estimates on one batch.
- Implication: the refit left the gate at ~0.5 in pass moments and barely separated it from the nearby moments where kicking is wrong (part 10's plateau). From there PPO's generalisation from the other on-ball moments pulls it down. The next refit has to separate the two sets of moments; the plateau's cause (ball-state features or label timing, part 10) is the lead.

## Part 11: why the refit's kick gate stalls at ~0.5, and soft labels (2026-12-17)

All probes are on fresh phase-2 rollouts of run96 cycle 5 through the trainer's own path, with the pass teacher labelling only (play_prob 0), unless stated.

- **Not opportunity or label timing.** All pass-moment rows have kick opportunity with the ball within 0.5 m. The gate is lower when the ball moves fast (0.71 under 1 m/s, 0.33-0.37 above 3 m/s), but a kick sets the ball's velocity fresh, so those labels are valid. When A does not kick in a pass moment, the next decision is a pass moment again 64-76% of the time (the 30% "runs" were a selection effect of A's own kicks).
- **Tug of war in the refit's own loss** (`refitgrad.py`, the gate's KL gradient per slice of the stored batch, projected on the mean gate logit of the pass rows). Pass rows +330; A's other on-ball rows with B present -351; off-ball rows -158; everything else ~0. The student kicks too often in both of those (0.09 vs the teacher's 0.06, 0.11 vs 0.07): raising the gate in pass moments raises it next to them.
- **Learnable, but not as taught** (`softlearn*.py`, `netauc.py`, `gateonly.py`, 30k onside A decisions, episode-blocked held-out 20%):

| model on A's onside on-ball decisions | held-out AUC (pass vs not) | corr with pass score |
|---|---|---|
| MLP, other players flattened as stored (B in any of 21 slots) | 0.85-0.87 | 0.59-0.65 |
| MLP, players in role order, hard target | 0.953 | 0.74 |
| MLP, players in role order, soft target T 0.06 | 0.966 | 0.83 |
| run96 c5 kick gate | 0.87 | 0.49 |
| run87 kick gate | 0.30 (kicks = shots where passing is wrong) | -0.09 |
| run97 checkpoint 20 kick gate | 0.79 | 0.18 |
| run96 c5 fine-tuned on the soft gate target only, 2 / 4 / 20 epochs | 0.940 / 0.945 / 0.952 | 0.78 / 0.80 / 0.82 |

The policy network has the capacity: trained on the gate alone, it reaches the dedicated classifier within 2-4 epochs. The refit taught it from ~3.4k hard pass rows, and left every other A decision to run87's anchor, which kicks (shoots) exactly where passing is wrong. Only 17% of A's onside decisions are above the margin; 68% have score < 0. A pass/no-pass learning curve (600 -> 1,251 -> 2,427 hard pass rows, flattened MLP) rises only 0.87 -> 0.89 -> 0.90.

**Change (opt-in `pass_teacher.soft_temperature`, `role_experts.PassModelExpert`, `distill_pretrain.attach_pass_targets`):** every onside on-ball decision of A carries the pass model's best kick with p = sigmoid((score - margin) / T). Above the margin, as before (gate target min(p, 0.98), weight `pass_teacher_weight`). Below it, where p beats the network teacher's own kick chance, the gate target becomes p and the kick heads the pass (bc_pass 0.5, on-ball weight). Where the teacher kicks more (its shots), its label stays. Only kicks above the margin are played (play_prob).

**Refit run98:** from run96 cycle 5, run96's settings plus soft_temperature 0.06, phase-2 expert flags on.

## Part 12: the level, not the ranking; kick BC during PPO (2026-12-17)

**Refit run98 (soft labels), cycle 1:** gate separation unchanged (AUC 0.857 vs run96 c5 0.869). Gate-only training with the refit's own target rule (run87's gate kept where it beats the soft p, 10.5% of A's onside rows) reaches only 0.89, against 0.945 with soft targets everywhere. Run98 died out of memory building cycle 2's batch, while my 18-worker probe rollout ran next to it (my mistake: one collection at a time). Not relaunched.

**Separation was never the main problem.** Restricted to the 91% of A's onside decisions where run87 does not want to kick (P < 0.1, i.e. no shot):

| checkpoint | AUC pass vs not | P(kick) pass / not |
|---|---|---|
| run96 c5 | 0.927 | 0.53 / 0.054 |
| run98 c1 | 0.914 | 0.51 / 0.097 |
| run97 ckpt 20 | 0.860 | 0.18 / 0.008 |

PPO moved the gate logit down almost uniformly (-1.6 on pass moments, -1.9 on the others). From a pass-moment level of ~0.5 that ends at 0.18, whatever the ranking. Soft labels are retracted as the main fix (`soft_temperature` stays, opt-in).

**PPO run99:** from run96 c5, run97's settings, plus the pass teacher kept on during PPO (hard labels, play_prob 0, own-touch skip on) and `curriculum.phase2.bc.attacker.kick` 0.1. The attacker source then teaches the pass kick (gate + aim) in A's pass moments and "no kick" off the ball. A's other on-ball rows carry no label, so PPO alone decides there. Defender and keeper are untouched. Calibration (`bcprobe.py`, run96 c5, 300k phase-2 steps, projected on the mean pass-moment gate logit): PPO's gate policy gradient -8.8. BC at coefficient 1: pass rows +91, other attacker rows +147. At 0.1 that is ~2.7x PPO's push at the start, fading as the gate approaches its labels.

## Part 13: run99 kept passing but lost goals; the kick BC was also teaching the 1v2 rows (2026-12-17)

run99 pass watch (same `cross_flat.py` net/net, 100 matches per tier):
| ckpt | hard: goals / passes / B first | training: goals / passes / B first |
|---|---|---|
| 1 | 33% / 57 / 72% | 46% / 18 / 61% |
| 5 | 28% / 56 / 82% | 42% / 15 / 60% |

Passing held (run97 had fallen to 53 / 16 by checkpoint 5), but goals were far below run97 (38% / 67% at checkpoint 5) and the start (run96 c5: 44% / 69%). Stopped at checkpoint 5.

**The eval is not the cause.** Re-evaluated today with the same config, training tier: run96 c5 70%, run97 ckpt 1 65%, run99 ckpt 1 48%, with 16-18 passes each. So the drop is real and happened in run99's first checkpoint, at an unchanged pass count.

**The 1v2 trials lost goals too.** The trainer's own evals after the first update: run99 `all_neural` (1v2) goal 54.8%, off target 7.0%, defender wins 16.5%. Same point in run97: 65.0% / 4.1% / 9.8%. 1v2 rows have no pass labels.

**Correction to the run99 paragraph above:** "A's other on-ball rows carry no label" holds only in 2v2. role_env gives PassModelExpert only to an attacker with a teammate. In 1v2 trials the attacker gets the plain RulesExpert, and those rows share the phase-2 attacker BC source. So the kick BC (gate, aim and power) also taught the rules AI's shots and dribbles there. Breakdown of the attacker source's valid rows (`kicklabels.py`, 300k phase-2 steps, run96 c5 rollout):

| attacker rows labelled | n | net P(kick) run96 c5 | net P(kick) run99 c5 |
|---|---|---|---|
| kick now: pass label (2v2) | 2,475 | 0.55 | 0.74 |
| kick now: rules-AI shot on the ball (1v2) | 4,511 (65% of kick-now) | 0.08 | 0.11 |
| no kick, on the ball (1v2 dribbles) | 6,122 | 0.06 | 0.08 |
| no kick, off the ball | 70,888 | 0.02 | 0.01 |

The gate on the shot rows barely moved, so shot timing is probably not what cost goals. Aim and power on those rows are untested: off-target shots rose, which fits being pulled toward the rules AI's shot targets. Whichever head it was, the rules AI's 1v2 kick labels were never meant to be taught in run99.

**Fix:** `pass_rows_only` (opt-in schedule key, `bc_sources.py`) zeroes a column's coefficient on every row of the source whose label is not a pass (pass_ <= 0). The test of the fix is run100's first evals: 1v2 `all_neural` goals should stay near run97's ~65% while passing holds.

**PPO run100:** run99's config plus `"pass_rows_only": true` on `bc.attacker.kick` (0.1), from run96 c5, launched 2026-12-17 06:02 (pid 35356; pinned config checked). Pass watch: `passwatch100.sh`.

run100 pass watch (same `cross_flat.py` net/net, 100 matches per tier):
| ckpt | hard: goals / passes / B first | training: goals / passes / B first |
|---|---|---|
| 1 | 37% / 53 / 66% | 66% / 13 / 62% |
| 5 | 50% / 60 / 87% | 61% / 21 / 67% |
| 10 | 45% / 62 / 76% | 72% / 21 / 71% |
| 15 | 47% / 60 / 77% | 69% / 20 / 65% |
| 20 | 54% / 60 / 82% | 68% / 21 / 62% |
| 25 | 40% / 60 / 77% | 62% / 17 / 71% |
| 30 | 51% / 56 / 84% | 66% / 23 / 48% |
| 35 | 45% / 60 / 78% | 62% / 21 / 57% |
| 40 | 46% / 59 / 78% | 59% / 22 / 50% |
| 45 | 49% / 55 / 78% | 71% / 21 / 67% |
| 50 | 45% / 55 / 85% | 71% / 21 / 62% |

Stopped run100 at checkpoint 53 (2026-12-17 15:55, user's go-ahead) to free the machine for the own-keeper refit run101 (agent_plans/phase3_3v3_plan.md step 1). Passing never faded: hard ~55-62 passes and training ~20-23 per 100 matches from checkpoint 5 to 50, goals at or above run97's.

At checkpoint 20, where run97 was stopped for fading (42 / 6 passes), run100 still passes as at checkpoint 5 (60 / 21), with goals at or above run97's.

The fix holds so far (checkpoint 10: run97 had 53 / 8 passes there, run100 62 / 21). The trainer's 1v2 `all_neural` eval after updates 1-5: 65.7 / 65.4 / 68.3 / 68.3 / 67.8% goals (run97 65.0 / 67.2; run99 54.8 / 51.1). At checkpoint 5 passing is above run97 at both tiers (hard 60 vs 53, training 21 vs 16), and hard-tier goals are the best yet (50% vs run97 38%). That is one checkpoint at 100 matches per tier; the real test is whether passes hold at checkpoints 10-20, where run97 faded.
