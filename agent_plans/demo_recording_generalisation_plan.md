# Generalise demonstration recording beyond 2 players

Status: **plan only, deferred** (2026-12-08). Not needed for 2v2: the
distill refit's role-BC labels come live from the rules AI during rollouts
(`ai/ppo/distill_pretrain.attach_role_bc`, `ai/bc/role_experts.RulesExpert`),
which already handles any number of players.

## What it is

`ai/scripts/record_demonstrations.py` steps a scenario with the rules AI and
writes offline .npz datasets (observations + rules-AI BC labels + rewards /
dones) for `ai/bc/dataset.py`. Used by BC pretraining (`train.py
--bc-dataset`, `pretrain_combined`), `replay_episode.py`,
`outcome_baseline.py` and the UI (`ui/scenarios.py`).

## Problem

It hardcodes exactly two recorded players, trainee and `"opponent"`:

- `_record_terminal_now()` loops over `(env.trainee_player_id, "opponent")`
  and documents "always exactly 2" rows (around line 413-440).
- The per-role callbacks (`_make_on_kick`, `_make_on_tackle`,
  `_make_on_tackle_result`, ...) are built per role name; check
  `_record_now` and `record_episodes` for the same assumption.

## Proposed direction (to refine when picked up)

- Record every DRIVEN player (`env.driven_player_ids` or equivalent, the
  same list the rollout workers use), with a role / task id column, so
  phase-2 (attacker, defender, keeper) and 2v2 datasets come out right.
- One row per driven player per sampled tick; dones per player (per track,
  as in `trainer_common.complete_episode_rows`).
- Reuse the rollout path's label and outcome code (single source); the
  recorder should not keep its own copy.
- Dataset schema: add the player id / role columns; bump a format version
  and make the loader refuse old files clearly rather than misread them.
- Tests: a 1v2 + keeper recording has one track per driven player, correct
  dones, labels equal to the live role-BC labels on the same seeds.
