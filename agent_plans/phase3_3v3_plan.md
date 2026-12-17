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
