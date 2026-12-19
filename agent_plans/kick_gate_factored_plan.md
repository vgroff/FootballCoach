# Kick-gate-factored PPO: a kick-conditioned baseline and a split clip (plan, 2026-12-19)

Status: implemented (branch `kick_q`, merged to master), opt-in, default OFF. Not yet run in a real PPO run.
Code: `ai/ppo/kick_gate_factored.py` (maths, head, probes, wiring), `ai/ppo/ppo_update.py` (`_kick_factored_*`).
Tests: `tests/ai_unit/test_kick_gate_factored.py` (maths), `tests/ai_scenario/test_kick_gate_factored_ppo.py`
(real rollout: shadow update bit-identical to off, mutation-checked; on mode; checkpoints; hook = critic input).
Origin: user + agent discussion 2026-12-19 (agent_plans/kick_specialists_plan.md, "PRIORITY after the PPO
restart"), principle in src/footballcoach/ai/knowledge.md "Design principle: sharpen slowly".

## Problem

PPO uses one advantage A = GAE(V) and one JOINT clipped ratio over every head's log-prob. Factor the
policy as pi(kick | s) * pi(rest | s, kick) (the heads are independent given s, so the kick gate can be
treated as sampled first). Two issues:

1. Noise. For every head other than the gate, any baseline that may depend on the gate's sample is
   unbiased, e.g. Q(s, k). With V(s) the kick params (and move heads) carry a zero-mean term
   (Q(s, k) - V(s)) * grad log pi(rest). Large here: forced kick -0.48 vs own timing +0.68 true reward on
   the same states (specialists' paired eval), so in a "kicking now is worse" state every sampled kick is
   pushed away from however good it was.
2. Clip starvation. Lowering the joint probability of such a row is cheapest through P(kick); once the
   joint ratio leaves [1 - eps, 1 + eps] on the side the advantage pushes, the row's gradient is zero for
   ALL heads, the kick params included. The kick heads learn least where |Q(s, kick) - V(s)| is largest.

## Design

D(s) ~= Q(s, kick) - Q(s, no kick) ("kick gap"), a small MLP on the critic's input features
(execution_net.value_head's input, captured by a forward hook, DETACHED: D never trains the trunk).
Zero-initialised last layer: D = 0 at the start, i.e. today's baseline.

- Consistency: with V = p Q1 + (1 - p) Q0 (p = P(kick) under the behaviour policy),
  Q(s, k) = V(s) + (k - p) D(s). So no Q1 / Q0 heads are needed, only D, and V stays the existing critic.
- Training D: least squares of (k - p) D(s) on the raw GAE advantage A over kick-eligible rows. Per state
  the minimiser is E[(k - p) A] / E[(k - p)^2] = p(1-p)(Q1 - Q0) / p(1-p) = Q1 - Q0 exactly (given
  E[A | s, k] = Q(s, k) - V(s)). Rows with p ~ 0 or 1 carry little weight automatically. Own Adam
  optimizer and lr; the loss is divided by var(A) on those rows (scale-free).
- Conditioned advantage: A_cond = A - (k - p) D_old(s) on kick-eligible rows (= G - Q(s, k) in GAE form:
  only the time-t baseline changes; bootstrapping still uses V). D_old is computed once at the start of the
  update (no grad), like the advantages themselves. A and A_cond are normalised with the SAME mean / std
  (that of A), so the gate's signal is exactly today's.
- Split surrogate: ratio_gate = exp(lp_kick_new - lp_kick_old) with A; ratio_rest = exp(rest_new - rest_old)
  (the opportunity-masked total minus the gate's term) with A_cond; each clipped (and dual-clipped) on its
  own; loss = sum. ratio_gate * ratio_rest = the joint ratio exactly. At ratio = 1 (first minibatch) and D = 0
  the gradient equals today's joint surrogate's (tested).
- p and k: k = action/kick; p from head_log_probs[:, kick] of the stored behaviour log-prob
  (p = exp(lp) if k else 1 - exp(lp)).
- Kick-eligible rows: the action-opportunity mask's kick column (ppo.mask_untriggered_actions), else every
  row. Elsewhere A_cond = A and the gate's ratio is 1.
- Unchanged: the value loss / returns, GAE bootstrapping, the joint KL (early stop, logs), entropy, BC,
  distill, the rollout workers (the head lives on the trainer only), ExecutionNetwork's state dict.

## Modes (`ppo.kick_gate_factored.mode`)

- "off" (default): nothing runs, nothing is built.
- "shadow": D is built and trained, the probes are logged, the policy update is EXACTLY today's.
  Safe to run in a live PPO run to get the evidence first.
- "on": A_cond and the split surrogate are used.

Probes logged every update in shadow and on (`[kick factored]` line):
- starvation: on rows that kicked (k = 1, eligible), the share whose JOINT ratio sits in PPO's
  zero-gradient region (A > 0 and r > 1 + eps, or A < 0 and r < 1 - eps) while the rest-only ratio does not;
  plus the plain joint clip share on those rows for scale.
- variance: on eligible kick rows, 1 - var(A_cond) / var(A) (the share of the kick params' advantage variance
  the conditioned baseline removes; on k = 1 rows A_cond = A - (1 - p) D, so this is effectively the D fit's
  R^2 there. k = 0 rows barely change, A_cond = A + p D with p ~ 0.01-0.05).
- D summary: mean / std of D on eligible rows, mean p, the gap loss.

## Checkpoints

The head and its optimizer are saved under `kick_gate_factored` in the trainer checkpoint and restored when
present (absent = fresh zero-init head: an old checkpoint resumes exactly as today in "on" mode too).

## Risks / caveats

- A noisy D adds its own (zero-mean) variance; shadow mode shows whether D actually explains A first.
- Two clips allow a larger per-row move of the joint probability ((1 + eps)^2); the joint-KL early stop
  still bounds the update.
- separate_value_net is not supported (raises).
- Later: the same construction for the tackle gate; optionally the gate's own signal from D directly.

## Rollout plan

1. Shadow mode from the first PPO run after the selector refit (costs one extra no-grad forward pass per
   update and a tiny head).
2. Read the probes after a few updates. If starvation and/or the variance share are material, switch to "on"
   at a later restart (fresh run dir); compare learning curves (kick-quality evals, main_kick arm).
