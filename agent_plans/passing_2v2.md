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

Untested guesses: (a) the teacher switches between flat passes and chips (label pitch quartiles 4 / 18 / 36 deg), so an unsure network aims
in between, which is easy to cut out -> a flat-only teacher, or passes scored under the student's own aim error; (b) lr 1.5e-4 causes the
drift. Next check for (a): on the stored states, value and learnability of those teacher variants.
