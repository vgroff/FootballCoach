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
