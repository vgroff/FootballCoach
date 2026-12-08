# Pre-2v2 work: offside, spin, bounded heads, entropy -- consolidated plan

Status: **plan only** (agreed with the user 2026-11-26 .. 2026-12-08). No code
written. Do not run training, tests or evals until the user says the machine
is free.

Goal: clear the gameplay/tech debt that 2v2 (phase 2 + attacker B + passing,
`phase2_second_attacker_passing_plan.md`) depends on, in one network change
with one migration, then a PPO run to settle it. The 2v2 scenario itself
comes AFTER this plan.

Starting checkpoint: `checkpoints/phase2_run82/checkpoint301.pt` (last PPO).
Fallback teacher: `checkpoints/archive/phase12_refit_run81_cycle12.pt`.

Order of work (each step its own commit; tests written with each step):

1. Offside in the engine (section 1).
2. Offside observation features (section 2).
3. Spin: engine cost + signed two-coefficient head (section 3).
4. Bounded-head edge penalty (section 4, from `bounded_action_heads_plan.md`).
5. Small fixes (section 6).
6. Network migration script: obs columns + spin head, function-preserving
   (section 5).
7. Checks, then PPO with the new entropy and opponent settings (sections 7-8).

---

## 1. Offside in the engine

Today: `engine/offside.py` has `last_defender_x`, `is_offside_position` and
`check_offside_on_pass`, `Match.offside_enabled = True`, but nothing in the
match loop calls them. The line is the deepest defender including the keeper
(a simplification).

Rules (user's calls 2026-11-20 and 2026-11-26):

- Judged at **every touch by a teammate** (the real law), not only "passes":
  the engine sees touches, not intent. A player's own touch never makes HIM
  offside (dribbling / knock-ons are fine). A shot parried to an offside
  teammate is offside.
- Line = the **second-last defender** (the keeper counts as a defender), or
  the ball if it is further forward (`max` in the attacking direction).
- Level = onside. Never offside in his own half.
- At the moment of the teammate's touch, every attacker in an offside
  position becomes **restricted**.
- Restriction clears when:
  - a later teammate touch happens while he is onside (re-judged then), or
  - an opponent **deliberately plays** the ball (wins possession, tackles it
    away, kicks it). A keeper's save and a deflection do NOT clear it (the
    real law: deliberate save / deflection do not reset).
- Called (v1) when a restricted player touches the ball / gains possession.
  "Interfering with an opponent" without touching is NOT in v1 (note it).
- In a phase-2 trial the call ends the trial with a new terminal outcome
  `offside`, with its own reward rows: defender a bit MORE than a timeout,
  attacker negative (like losing the ball), keeper small positive. Exact
  numbers to agree with the user before step 7.
- On for every scenario and phase (Match-level). Phase 1 (no teammate)
  never triggers it. Restarts that exempt offside (goal kick, throw-in,
  corner) do not exist yet; note them as exemptions when they do.

Implementation notes (verify against code first):

- **A single touch hook is needed.** `ball.last_touched_by_player_id` is only
  written in `Match._set_possession` (`engine/match.py:437`) and at scenario
  build. Check whether first-time kicks on a loose ball, deflections /
  interceptions (`engine/interception.py`), tackles that knock the ball
  loose and keeper saves (`engine/goalkeeping.py`) go through it. If not,
  add one `Match._on_ball_touched(player, kind)` with `kind` in
  {possession, kick, tackle, deflection, save} and route every touch through
  it. Offside (and last-toucher bookkeeping) reads only this hook.
  "Deliberate" = possession, kick, tackle; not deliberate = deflection,
  save.
- Replace the simplified line with the second-last-defender line in
  `offside.py` (keep one function, update the docstring; no flag needed
  since nothing calls the old one).
- Restricted state lives on the Match (set of player ids + the touch that
  set it), not on players, so copies / snapshots carry it. Check
  `Match` copy / snapshot paths (distill counterfactual copies, BC label
  counterfactual matches) include it.
- Outcome: `ai/env/outcome.py` (`detect_trial_outcome`,
  `classify_attack_defence_outcome`) plus the phase-2 reward table rows.
- UI: show the call (and ideally the line when a restricted player exists).

Tests (engine, `tests/engine/`): line with keeper + one defender = the
defender; level = onside; own half never; ball beyond defenders = ball line;
own touch never offside; teammate touch restricts; restriction cleared by a
deliberate opponent play, not by a save or deflection; re-judged on the next
teammate touch; the call fires on the restricted player's touch; Match copy
preserves the state; phase-1 never triggers. Plus an outcome / reward test.

## 2. Offside observation features

Offside is stateful (judged at the touch), so the network cannot see it from
current positions. Add to `PlayerFeatures` (`ai/obs/schema.py`), for every
player slot including self:

- `offside_restricted` (0/1): from the Match's restricted set.
- `offside_line_dist`: signed distance of the player beyond the current
  offside line for HIS attacking direction, normalised by pitch half-length;
  0 inside his own half (cannot be offside). Computed by `offside.py`
  (single source), read by the encoder.

Notes:

- Both are relative to the player's own attacking direction, so they do not
  change sign under the canonical-frame x flip or flip_y augmentation.
  Register them as invariant in `obs/augment.py` and check
  `obs/canonical.py` explicitly; add a test.
- Check the frozen player physics encoder's input (24 fields, its own
  layout): the new fields must NOT be fed into it.
- New input columns -> the first layer of the player / entity MLPs grows;
  initialise the new weight columns to zero in the migration (section 5),
  so the network is exactly unchanged at start.

## 3. Spin

Supersedes `spin_implementation_plan.md` section 2.1's axis + magnitude
design (the rest of that plan -- section 0.4 checklist, augmentation trap,
BC notes -- still applies).

### 3.1 Engine cost (`engine/kicking.py`, `config/physics.json`)

Spin currently costs nothing, so maximum curl on every shot could become a
free dominant strategy. Add (single source, applies to every kick including
human UI kicks):

    s     = |spin| / max_spin_rad_s(precision)       # 0..1
    sigma = kick_sigma_rad(...) * (1 + spin_error_mult    * s**spin_cost_exponent)
    speed = launch speed       * (1 - spin_speed_penalty * s**spin_cost_exponent)

physics.json, on by default (user, 2026-12-08: "not too aggressive overall,
some non-linearity"), with a dated `_comment`:

- `spin_error_mult` 0.5 (1.5x the aim error at max spin);
- `spin_speed_penalty` 0.2 (-20% pace at max spin);
- `spin_cost_exponent` 1.5 (at half spin: x1.18 error, -7% pace).

Also: reconcile the `KickingParams` dataclass defaults with physics.json
(spin plan section 7.2 smell). Re-run the balance tests when allowed
(auto-passes are spin-free, so pass balance should not move).

Accepted gap (user): the rules keeper's goal-line prediction ignores Magnus,
so curled shots exploit it. Not fixed; vs-rules-keeper evals become less
meaningful once spin is live, so weight the neural evals more.

### 3.2 Head design

Two signed coefficients in the kick-direction basis: topspin/backspin `t`
and sidespin `s`, each in [-1, 1]. Spin about the flight direction (no
Magnus effect) is dropped.

- Why not axis + magnitude: every teacher and rules label has zero spin, and
  at magnitude 0 the axis is undefined and gets no gradient -- training
  would start exactly on that singularity. Signed coefficients start at 0,
  the middle of their range, and explore naturally.
- Each coefficient: the same bounded scalar head as kick power (squashed
  Gaussian now, Beta later), mapped to [-1, 1], with its own global log_std
  (`kick_spin_top_log_std`, `kick_spin_side_log_std`), the edge penalty from
  section 4, and an entropy weight (`ent_kick_spin_weight`, exists).
- Square to disc, no clamp: (u, v) in [-1, 1]^2 -> 
  `x = u * sqrt(1 - v^2/2)`, `y = v * sqrt(1 - u^2/2)` (smooth bijection onto
  the unit disc), then `spin = max_spin_rad_s(precision) * (x * topspin_axis
  + y * sidespin_axis)`. Basis construction as in the spin plan's section
  2.1.1 (handles elevation).
- Augmentation: topspin invariant, sidespin negates under flip_y (= the
  existing `_DIR_ACTION_KEYS` rule for a 2-vector). Regression test.
- Remove the freeze / masking per spin plan section 0.4 (and its two
  tests: zero while frozen, non-zero once live).
- Initial spread: sd about 0.15 of the range (explore some curl from the
  start). Untested guess; watch it.
- Distill / BC: no teacher has a spin head and the rules AI never spins.
  Exclude spin from the distill KL and from BC (a zero label would teach
  "never spin"), so spin stays at its zero-mean start until PPO finds a use
  for it. Rules AI spin is a later option.
- Ball spin is already in the observation; the ball physics encoder was
  pretrained on spin up to 55 rad/s = the engine's max (20 + 35 x precision).

## 4. Bounded-head edge penalty

See `bounded_action_heads_plan.md` section 3: a one-sided penalty on the raw
mean outside [0.01, 0.99], zero inside, opt-in config, applied to kick power
and both spin coefficients, in PPO, distill and BC via one helper. The Beta
head itself is deferred (same file, sections 4-8).

## 5. Network migration (one script, function-preserving)

`ai/scripts/migrate_pre_2v2.py` (name TBD), from run82 ckpt301:

- Player / entity input layers: append zero weight columns for the two
  offside features.
- Execution net: replace the frozen 3-vector `kick_spin` output with the
  2-coefficient spin head, raw-mean weights and bias zeroed (mean spin 0 =
  today's behaviour), new log_stds at the initial spread.
- Optimizer state dropped (as with the direction-head rescale).
- Check after migration (when allowed): deterministic outputs identical to
  ckpt301 on a recorded batch for every head (spin = 0); seeded
  deterministic evals identical. Stochastic behaviour differs only by spin
  sampling noise.

No distill refit needed if the check passes (nothing changed in function).

## 6. Small fixes included (user: "obvious little fixes")

- Save the PPG-interleave / snapshot cadence counters in the checkpoint
  (`ppo/ppo_trainer.py`, readiness doc item 2b).
- BC-only continuation gate: gate on `"bc_labels" in batch` and its own
  coefficient instead of `has_bc` (ai_code_analysis open item; currently
  off, so no effect on runs).
- Distill "before" report: score a random sample of rows per group instead
  of the first 40k in rollout order (biased).
- Flaky `TestValEpisodeLossesTrimmed::test_returned_and_finite_and_logged`
  under xdist: find the order / seed dependence.
- `kick_recording_bug.md`: mark resolved (fixed in 5e10be8).

## 7. PPO settings for the next run (agreed 2026-12-08)

Entropy (user: base up a little, specific heads more, no schedule):

| key | now | next |
|---|---|---|
| `ppo.ent_coef` | 0.0039 | 0.005 |
| `ppo.ent_kick_dir_azimuth_only_weight` | 5 | 12 |
| `ppo.ent_kick_power_only_weight` | 4 | 4 |
| `ppo.ent_move_dir_weight` | 4 | 4 |
| `ppo.ent_kick_spin_weight` | - | set with the spin head (start = power's) |

Why: in run82 only kick kappa ran away (300 -> 734 in 151M steps, a
constant ~0.3 in log-kappa per 50M steps, i.e. doubling every ~115M);
move kappa, kick z sigma flat, power sigma -6%; gate entropies -15..-26%.
Monitoring rule: if kick kappa still rises faster than about x1.25 per 50M
steps after 30 checkpoints, step the azimuth weight up again (gentle-tweak
rule). Flag any spread moving > x2 per 200M steps.

Phase-2 controllers (rules:neural), user-agreed 2026-12-08:

| slot | now | next |
|---|---|---|
| attacker | 1:9 | 1:9 (kept: the neural keeper's only rules shots) |
| defender | 1:4 | 1:8 |
| goalkeeper | 1:3 | 1:6 |

Unchanged: lr 3e-5, n_epochs 6, clip 0.3, dual-clip 10, episode replay
0.35, kick kappa cap ln 3000. Keep the direction-norm reg check
(`project_direction_norm_reg_ppo_check` memory). Edge penalty and spin
weight: set after a look at their size relative to the policy loss.

## 8. Probes that need ML (all deferred until the machine is free)

1. Migration identity check (section 5).
2. Saturation of run82 ckpt301's raw power (bounded plan 8.1).
3. Engine: rules-vs-rules games with offside on (phase 1 / phase 2 should
   be unchanged: no teammate) and the balance suite with spin cost.
4. Optional: the policy-gradient vs entropy push on kick log-kappa at
   ckpt301, to place the azimuth weight better than a guess.

## 9. Deferred (user to check)

Not in this plan; kept in their own docs:

- **2v2 itself**: attacker B scenario, rules-AI passing, role / task id,
  labels, refit, PPO (`phase2_second_attacker_passing_plan.md`) -- next.
- Beta head and probe (`bounded_action_heads_plan.md`).
- Generalising `record_demonstrations.py` beyond 2 players
  (`demo_recording_generalisation_plan.md`; not needed for 2v2).
- Decision-network target heads (pass / tackle / mark) per-slot, not
  permutation-invariant -- frozen in phases 1-2, revisit when the decision
  net is unfrozen.
- Rules keeper ignoring Magnus.
- Large-module splits (`scenario_env.py`, `bc.py`, the PPO trainer).
- Review of `ai/physics_pretrain/`; cross-check of `ai_trainer_knowledge.md`.
- Docs drift (repeated numbers in docstrings / physics.json / balance
  targets; duplicated tick-order comment).
- Balance: bands at the edge, saturation audit, the four strict xfails --
  NOTE: two are pass balance at 40 m / 60 m, likely relevant once passing
  matters in 2v2; revisit before generating pass labels.
- `PlayerAttributes.average()` naming; UI tests.
- Engine-luck control variate; rolling slip condition
  (`physics_update.md` section 9).
- Direction grad group 100% clipped (limit 4) -- watch during the next PPO.
- move_dir KL tail (~5% of states); distractor augmentation; network
  widening; state-dependent move kappa; seed pool; physics-encoder caching.
- `OpponentPool` dead scaffolding: audit before any reuse.
- Shrink the slowest tests (user, 2026-12-08): the PPG value-refit
  integration tests (194 / 149 / 131 / 114 s), the pretrain_combined smoke
  tests (178 / 156 / 153 / 127 s) and the neural-opponent GAE end-to-end
  test (168 s) set the suite's ~6 min wall time regardless of worker count
  (10 vs 16 workers: 5:51 vs 5:55). Smaller rollouts / fewer epochs there
  could roughly halve it.
