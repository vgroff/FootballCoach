# Bounded scalar action heads (kick power, spin) -- edge penalty now, Beta later

Status: **plan only** (2026-12-08). Nothing implemented. The Beta probe is
deferred (user, 2026-12-08: "skip the beta probe for now, just make a
planning file for that whole thing"). The edge penalty (section 3) is part of
the pre-2v2 work; the Beta work (sections 4-7) is for later.

Related: `phase2_second_attacker_passing_plan.md` (step 0),
`spin_implementation_plan.md`, `pre_2v2_plan.md` (once written).

## 1. Problem

Kick power is a `SquashedNormalHead`: a Gaussian on a raw value, then a
sigmoid, then `kick_power_floor` (0.03) to 1. The spread is one global
`kick_power_log_std`.

- "Full power" sits at raw = +infinity, so whenever the best kick is full
  power, the gradient keeps pushing the raw mean outward forever. The run66
  ckpt241 teacher's raw power reaches about -11 / beyond +-5 in phase 2
  (measured during the 2026-11-22 refit): deep in the flat tail.
- In the distill refit, the KL (raw space, exact by bijection invariance)
  spent about 0.31 per kick row on power differences that changed the
  actual power by about 0.009. Effort goes into a number that has no effect.
- A global sigma in raw space means very different real spreads: sigma 0.2
  is about +-0.05 power near 0.5 and almost nothing near 0.99.
- Spin (once enabled, see `spin_implementation_plan.md` and `pre_2v2_plan.md`)
  adds two more bounded scalars, the topspin and sidespin coefficients in
  [-1, 1]. They start at 0, the middle of the range, so they do not
  saturate at first, but they have the same structure.

Untested: whether run82 ckpt301 still has a saturated raw power tail
(needs a forward pass over a rollout; see 8.1).

## 2. Decisions so far (user)

- No penalty pulling the mean toward the middle (it would bias real choices).
- Penalise only outside [0.01, 0.99] (user's suggestion, 2026-11-26).
- Overconfidence (spreads collapsing) is handled by entropy: base `ent_coef`
  up a little, the specific heads' weights up more. No entropy schedule /
  auto-tuned target entropy (user, 2026-12-08).
- Beta is the preferred "correct model" if it holds up; probe it later.

## 3. Step A (pre-2v2): edge hinge penalty on the raw mean

A one-sided penalty on the head's raw MEAN (not the sample), zero inside the
band:

    lo = logit(edge_low), hi = logit(edge_high)      # 0.01 / 0.99 -> -4.6 / +4.6
    pen = relu(raw - hi)^2 + relu(lo - raw)^2
    loss += coef * mean over rows where the head is live (kick rows)

- Zero gradient inside the band, so behaviour there is untouched. Outside it
  the pull is gentle and grows with the distance.
- Live rows only: use the same masks as the head's log-prob (kick rows /
  kick opportunities), so non-kick rows do not drag the head.
- Apply in PPO, the distill refit and BC (one helper in
  `ai/action/distributions.py` or next to the head, called from all three;
  single source).
- Applies to kick power now, and to the spin coefficients when they land
  (band on the [-1, 1] mapping, same 0.01 / 0.99 fractions).
- Config (opt-in, default off, dated comments):
  - `ppo.bounded_head_edge_penalty_coef` (0 = off; start around 1e-3, to
    tune against the policy loss size);
  - `ppo.bounded_head_edge_low` 0.01, `ppo.bounded_head_edge_high` 0.99;
  - the distill refit and BC read the same keys (one place).
- Note: with `kick_power_floor` 0.03 the low edge maps to power ~0.04, so
  only the high edge matters in practice for power.
- Log per checkpoint: fraction of live rows outside the band, mean raw on
  them, and the penalty term next to the policy loss.
- Tests: zero inside the band (value and grad), the right sign outside,
  masked rows do not contribute, config off = byte-identical loss.

Existing checkpoints with saturated means: the penalty pulls them back to the
band edge over time. If that disturbs PPO noticeably, run a short distill
refit with the penalty on instead (teacher = the same checkpoint).

## 4. Step B (later): Beta head -- design

Recommended parametrisation: mean + concentration, with a GLOBAL
concentration, so it behaves like the other heads (one learned spread knob,
entropy weight works the same way, easy to monitor):

    mu    = sigmoid(raw)                 # state-dependent mean, network output
    k     = k_min + exp(log_conc)        # global, learned (like log_std today)
    alpha = mu * k,  beta = (1 - mu) * k
    x ~ Beta(alpha, beta);  power = floor + (1 - floor) * x

- The mean can sit near 1 without the raw value running off: a near-1 mean
  needs mu near 1, but the density is a proper Beta on [0, 1] with no tail
  mass beyond the edge, and the gradient wrt raw vanishes smoothly. The edge
  hinge from step A still applies to raw and still caps the drift.
- k_min (e.g. 2) keeps alpha, beta from both being < 1 (U-shaped densities)
  for mid-range means; near the edges one of them can drop below 1, which is
  correct ("almost always full power").
- Alternative: alpha = 1 + softplus(a), beta = 1 + softplus(b), both
  state-dependent. More expressive (state-dependent spread) but loses the
  global knob, makes the entropy bonus act per state, and is harder to
  monitor. Not recommended as the first version.
- Spin coefficients: the same head on [-1, 1] (x -> 2x - 1). Mean 0 means
  alpha = beta = k/2: symmetric, fine.

Known costs:
- The sample is not reparameterisable in the same simple way (PyTorch's Beta
  has rsample via implicit gradients; PPO only needs log_prob, so fine).
- No exact migration from the squashed Gaussian: the distributions differ in
  shape. Migration needs a short refit (section 6).
- Beta log_prob is numerically touchy at x = 0 or 1 exactly: clamp samples
  to [eps, 1 - eps] at sampling time and store the clamped value (so the
  ratio is computed on the same number).

## 5. Step B -- code touch list (verify each against current code first)

- `ai/action/distributions.py`: new `BetaHead` (log_prob, entropy, mean,
  mode, sample, KL vs another BetaHead -- closed form exists).
- `ai/ppo/action_sampling.py`: `_kick_power_head` (and the spin heads),
  `_compute_log_prob` / `_recompute_log_prob` / `_per_head_new_log_probs`,
  `_compute_entropy` (entropy terms + `ent_kick_power_only_weight` path),
  per-head KL logging.
- `ai/ppo/ppg.py` `_ppg_kl_penalty`: Beta-Beta KL.
- `ai/ppo/distill_pretrain.py`: means-only KL with spreads detached ->
  for Beta, KL(teacher || student) with the student's concentration detached;
  against a squashed-Gaussian teacher there is no closed form -> Monte Carlo
  cross-entropy with teacher samples (K samples per row, e.g. 16).
- `ai/ppo/bc.py`: the power BC loss (BCE on the mean) can stay on mu.
- `ai/action/apply_nn_action.py` / `to_physical`: x -> power with the floor.
- `ai/obs/augment.py`: power and topspin are flip-invariant scalars, the
  sidespin coefficient negates under flip_y (see the spin plan).
- Checkpoints: `kick_power_log_std` -> `kick_power_log_conc`; migration
  script in `ai/scripts/` (initial k chosen to match the current real
  spread at mid power).
- Config: `ppo.kick_power_head` = "squashed_normal" (default) | "beta";
  opt-in.
- Tests: log_prob/entropy against scipy; KL closed form vs Monte Carlo;
  sampling clamps; flip equivariance; config off = unchanged; a migration
  round trip.

## 6. Step B -- probe protocol (when we do it)

1. Start from the then-current checkpoint (today: run82 ckpt301).
2. Migrate power to Beta; refit ONLY the power head (everything else
   frozen) with the distill refit, cross-entropy against the old head's
   samples, until the held-out power KL plateaus.
3. Seeded evals, deterministic (mean) and stochastic, against the source
   checkpoint: phase 1 vs rules + misses, h2h; phase-2 role evals and
   cross-play. Pass = within about 1 SE everywhere.
4. Then a short PPO run with the Beta head, watching the concentration, the
   edge-band fraction and the evals.

Rough cost: 1-2 days of code (most of it plumbing), 1-2 h of compute for the
probe.

## 7. Open questions (for later)

- Global vs state-dependent concentration (section 4) -- start global.
- k_min value.
- Whether pass power (if a separate pass-power head ever exists) shares the
  head type -- yes by default.

## 8. Probes needing ML (not run; for later)

1. Saturation check on run82 ckpt301: the fraction of kick rows whose raw
   power mean is outside +-4.6, by phase and role.
2. After step A: the edge-band fraction per checkpoint and whether the evals
   move when it starts.
