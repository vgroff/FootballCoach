# 2v2 passing: why the network does not pass, and whether search finds better passes (2026-12-14)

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

## Reading
1. At the training tiers there is almost nothing to gain from passing. PPO had no reason to keep it.
2. At the viewer tiers there is a real gain, concentrated in a minority of moments.
3. B's receiving (network vs rules) is a second, separate weakness.

## Untested plan (needs the user's go)
2v2-only harder tiers (`attribute_tiers_2v2`), a set of confirmed pass examples, a refit on them (anchored to current behaviour elsewhere, critic
fitted on the pass playouts too), then PPO at those tiers. First check that the good moments are predictable from the observation on held-out matches.
