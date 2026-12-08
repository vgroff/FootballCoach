# Phase 2 "2v2": attackers A + B vs defender + keeper -- implementation plan

Status: **plan** (2026-12-08), agreed in discussion with the user; nothing
implemented. Follows `pre_2v2_plan.md` (offside, spin, bounded heads: done and
merged 2026-12-08). Supersedes the "Rough order" of
`phase2_second_attacker_passing_plan.md` (its scenario spec and offside
history stay valid).

Next step after this (user): full 3v3 -- a keeper added to the attacking side
and a second defender. **Write everything below for N players per side**, not
for exactly two attackers.

## 0. Decisions (user, 2026-12-08)

- Scenario: phase 2 plus attacker B; one defender + keeper. B in **50%** of
  phase-2 episodes (config).
- A and B are **indistinguishable** for rewards: same role ("attacker"), same
  task id, same reward table, same terminal outcome for both.
- Several players per role is fine (copies); per-player controller rolls.
- Passing labels: rules-AI role BC for the attackers in B episodes; the current
  network stays the teacher elsewhere.
- Defender: probe first (section 6, P1); if the rules defender is worse than
  the neural one in 2v2, drop the rules defender from 2v2 episodes entirely.
- Probe how a neural B does with a rules A that just makes the pass (P2).
- Through balls look "flaccid" since the rolling/friction model: build a
  dedicated through-ball rules AI, sweep its pass power / lead, show the user
  example cases to pick from (section 4).
- Pass balance (the 40 / 60 m xfails): not a blocker.
- Offside rewards set (attacker -2, defender +1.5, keeper +1).

## 1. What exists (verified 2026-12-08)

- `ui/scenarios.py`: `build_1v2_scenario` (the phase-2 builder: seeded,
  attribute tiers, stamina, no-keeper prob, random initial velocity) and a
  separate UI `build_2v2_scenario` (A passes to B at once via a PassOrder with
  `pass_power_multiplier` 1.5, A then stops, B = `BallReceiverThenShootAI`,
  defender = `Phase1RulesAI`, keeper = `StagedGoalkeeperAI`; not seeded, not
  used by training).
- `ai/curriculum/phases.py` `PHASE_2_1V2`: `roles` maps **player id -> role**
  (`{"attacker": "attacker", "defender": "defender", "keeper": "goalkeeper"}`),
  `optional_roles={"goalkeeper"}`, eval specs pin controllers **per role**.
- `ai/env/role_env.py` `RoleScenarioEnv`: controllers are rolled **per player
  id** from the role's weights (so two attackers already roll independently);
  `controller_overrides` are keyed by **role**; missing players are allowed
  only if their ROLE is optional (so an optional B with role "attacker" would
  also make A optional -- needs a per-player notion, see 2.2); rewards from
  `terminal_outcome_reward(table, role, outcome)` per player (shared table
  per role -- exactly what we want).
- `ai/env/outcome.py`: outcomes are classified by TEAM
  (`attacking_team`), and a teammate's reception does not end the trial
  (fixed 2026-11-16), so two attackers mostly work; to verify with tests.
- Rules AIs (`rules_ai.py`): `BallCarrierAttackerAI`, `PassReceiverAI`,
  `BallReceiverThenShootAI`, `Phase1RulesAI` (defender), `StagedGoalkeeperAI`.
  All are scripted per player; none decides "carry / pass / shoot" or makes
  an off-ball support run.
- Observation: 21 player slots, team-relative; offside features per player
  (new).

## 2. Scenario and env (generalised)

### 2.1 One role-scenario builder for N v M

Replace "1v2 plus an optional B" with a builder parameterised by a team
spec, e.g. `build_role_scenario(attackers=2, defenders=1, attacking_keeper=False,
defending_keeper=True, ...)`, reusing `build_1v2_scenario`'s seeded streams
(positions, attributes, stamina, velocity, keeper draw) so **a given seed with
B absent reproduces today's 1v2 exactly** (regression test against the
current builder output for a set of seeds). Player ids: `attacker`,
`attacker_2`, ... / `defender`, `defender_2` / `keeper`, `keeper_att`.

B placement (user's spec, `phase2_second_attacker_passing_plan.md`): roughly
level with the defender along the pitch, offset in width; 80% start onside,
20% slightly offside (config). Config keys under `curriculum.phase2`:
`second_attacker_prob` 0.5, `second_attacker_onside_prob` 0.8, offsets.

### 2.2 Env changes

- Optional players by **player id** (`optional_players`) as well as by role;
  `attacker_2` optional, `attacker` required.
- `controller_overrides` by player id as well as by role (needed for P2:
  rules A + neural B). Role-keyed overrides keep working.
- Eval spec controllers may name player ids.
- Episode tag lists every player (`attacker=neural,attacker_2=rules,...`);
  update the tag parser / any regex that assumes one player per role
  (incl. the scratchpad eval monitors).
- Check every place that maps role -> single player (grep `roles[`,
  `episode_roles`, `player_by_role`, keeper shaping, BC source ids,
  `secondary_weight`, GAE per track, the per-role eval summaries).

### 2.3 Outcomes with two attackers

Both attackers get the team's outcome. Verify (tests) that `attacker_out`,
`shot_off_target`, `defence_possession`, `saved`, `offside`, `timeout` are
classified by team, not by the original carrier's id: e.g. B shoots wide,
B runs it out, a pass to B intercepted, B called offside -> same outcome for A
and B. Fix anything keyed on `initial_carrier_id` where it should be the team.

## 3. Rules attacker (generalised, for labels and opponents)

One `RulesAttackerAI` used for EVERY attacker, on or off the ball, so roles
can swap after a pass and it scales to 3v3:

- On the ball: carry toward goal; shoot when the shot is good (existing
  `BallCarrierAttackerAI` logic); pass to a teammate when the teammate's
  expected chance is clearly better AND the pass is safe -- timed "just before
  the receiver would go offside" (uses `offside.py`, single source); pass
  type: through ball into space ahead of the runner (section 4) or to feet.
- Off the ball: support run -- stay onside (hold on the line, curve the run),
  make the run in behind when the carrier is ready to pass, otherwise find
  space away from the defender; on a loose ball heading to him, receive
  (`PassReceiverAI` logic), then he is the carrier.
- Every threshold in config (`rules_ai` section), defaults from the sweep.

Check rules-vs-rules (both attackers rules) before any training: pass rate,
offside rate, goal rate, who scores, interception rate -- and compare with
the current 1v2 rules baseline (A alone).

## 4. Through-ball AI (user: current through balls are "flaccid")

Since the friction / rolling model (spin-up cost on the ground) passes arrive
slow; the UI 2v2 already inflates them with `pass_power_multiplier` 1.5.

- A dedicated through-ball planner: choose the target point by leading the
  runner (lead time from his velocity and the ball's actual rolling decay,
  simulated with the engine's ball physics -- single source, a short
  look-ahead, no hand-fitted formula), and the launch speed so the ball
  ARRIVES at the meeting point with a target speed (e.g. 3-6 m/s), not a
  fixed overshoot factor. Lofted option later.
- Sweep (single process): arrival speed x lead fraction x distance x runner
  speed; metrics: reception rate, interception rate, time to receive,
  offside rate, and how much the runner has to break stride.
- Show the user example cases to choose from (a small gallery of
  trajectories per setting: ball path, runner path, defender, where it is
  received). Format to agree (HTML artifact with the trajectories, or UI
  presets). The chosen setting becomes the config default.

## 5. Training path

1. Rules AIs + sweep + user's pick (sections 3-4); rules-vs-rules check.
2. Probes P1-P2 (section 6) on the current network (run82 ckpt301, migrated).
3. Controllers for 2v2 episodes: attackers per player (start rules:neural
   1:9 as now); defender per P1; keeper 1:6 (agreed).
4. Distill refit: attackers in B episodes taught by the rules attacker
   (role BC, as the keeper was); everything else by the current network
   (teacher = migrated ckpt301); keep phase 1 in the mix with its teacher.
   Gate: B-episode attacker label agreement + seeded evals unchanged on
   phase 1 and 1v2.
5. PPO with the agreed next-run settings (`pre_2v2_plan.md` section 7) plus
   2v2 evals.

## 6. Probes (single process, the machine must be free)

- **P1 defender:** in 2v2 (rules attackers A + B, rules keeper), neural vs
  rules defender: goals conceded, offside caused, interceptions. Also with
  neural attackers. If rules < neural: rules weight 0 for the defender in
  B episodes.
- **P2 B with a rules A:** rules A (just makes the pass) + neural B, rules
  defender + keeper: reception rate, goals, offside, vs the all-rules
  baseline. Zero-shot (the network has never played off the ball) and again
  after the refit.

- **P3 is passing worth it?** (user, 2026-12-08: "in theory the through
  ball should be better, otherwise it's not gonna learn it"). Same seeds,
  2v2 (rules defender + rules keeper, B = rules receiver/runner), A varied:
  (a) rules A plays the through ball (the new rules attacker / the tuned
  planner, lead 1.05, arrival 8); (b) rules A ignores B and shoots straight
  away (ShootOrder); (c) rules A carries and shoots as the 1v2 rules
  attacker does today (B a decoy); (d) neural A (current network,
  zero-shot), B rules. Report goal / saved / defence / offside rates with
  standard errors, per start position (onside / offside start, distance to
  goal) -- the passing advantage may only exist in some starts. If (a) is
  not clearly above (b) and (c), tune the scenario / pass (or rewards)
  before any refit: the reward would never teach passing.
- All probe results go to the user before any refit or PPO (user,
  2026-12-08).

### Probe results 2026-12-08 (P1-P3, 400 seeds/arm, run82 ckpt301 deterministic, rules keeper)

| arm | goal % | offside % | B receives |
|---|---|---|---|
| 1v2 all rules | 8.0 +- 1.4 | - | - |
| 1v2 neural A | 86.2 +- 1.7 | - | - |
| P3a rules A passes | 12.0 +- 1.6 | 0 | 75 |
| P3b A shoots at once | 4.5 +- 1.0 | 0 | 4 |
| P3c A carries + shoots | 7.8 +- 1.3 | 0 | 2 |
| P3d neural A, rules B | 85.0 +- 1.8 | 0 | 0 (never passes) |
| P2 rules A, neural B | 15.2 +- 1.8 | 1.0 | 60 |
| both attackers neural | 77.8 +- 2.1 | 7.5 | 30 |
| P1 neural def vs rules att | 13.2 +- 1.7 | 0 | 103 |
| P1 neural def vs neural att | 69.8 +- 2.3 | 7.2 | 31 |

Readings: passing pays for the rules attacker (12.0 vs 7.8 / 4.5, mostly
inside 28 m); against rules defence the neural attacker scores 85% solo and
never passes (no incentive -- it must come from neural defence); a zero-shot
neural B hurts (offside 7.5%); the neural defender beats the rules one
against neural attackers (69.8 vs 77.8 conceded), about even against rules
attackers.

Decisions (user, 2026-12-08):
- **Drop the rules defender from 2v2 episodes** (P1, per the user's rule).
- **Distill labels:** the current network stays the teacher for every
  ON-BALL row (the rules attacker scores 12% where the network scores 85%:
  its on-ball labels would be a regression); rules labels only for the
  OFF-BALL attacker (support runs, staying onside), where zero-shot B fails.
  Passing itself is left to PPO against neural defence.
- Next probe P4 (running): against neural defender + keeper, setup variants
  (weaker A / stronger B tiers, strong defender, defender starting closer
  to A, all three) -- does a passing pair beat the solo neural attacker
  anywhere? `attribute_tiers["attacker_2"]` added (falls back to
  "attacker").

## 7. Evals (new specs, the existing ones unchanged)

For B episodes (`second_attacker_prob` 1.0 in the spec):
`rules_baseline_2v2`, `attackers_vs_rules_2v2` (both neural),
`b_neural_a_rules_2v2` (P2), `defender_vs_rules_2v2`, `keeper_vs_rules_2v2`,
`all_neural_2v2`. Report goal / saved / defence / offside rates plus pass
rate and who scored.

## 8. Tests

Builder regression (B absent = today's 1v2 for fixed seeds), B placement
onside / offside split, per-player optional / overrides, controller rolls per
player, outcome by team for each terminal, reward identical for A and B,
episode tags, rules attacker on/off-ball switch after a pass, the
through-ball planner (arrival speed within tolerance in the engine), offside
in a 2v2 rules game.

## 9. Open (to decide while building)

- Example-gallery format for the through-ball sweep.
- Whether the rules defender gets any 2v2 logic at all (depends on P1).
- Exact B placement ranges.
