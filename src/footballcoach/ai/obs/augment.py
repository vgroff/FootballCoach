"""Geometric and slot-permutation augmentation for PPO training batches.

APPLIES TO ALL AI TRAINING IN THIS REPOSITORY (phases 1, 2, and all future
phases).  Any training loop that uses RolloutBuffer + PPOTrainer gets this
for free because augmentation is applied inside _ppo_update().

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY THIS WORKS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A separate wrapper, ``ai/obs/canonical.py``, applies a CANONICAL AI FRAME
transform immediately around every network forward call: every observation
is mirrored so the observing player's own team always attacks +x,
regardless of which engine-frame team (LEFT/RIGHT) they actually are (the
raw encoder in obs/encoder.py and recorded BC data stay in plain
world/engine-frame coordinates — only the network's input/output boundary
sees the canonical frame). This removes flip_x as a remaining
training-time symmetry to augment over here — it's now a fixed, permanent
transform rather than a random augmentation choice.

The one exact symmetry left to augment over is:

  flip_y  — reflect the pitch about the y-axis (negate all y-direction
             quantities: positions, velocities, spin components, action
             direction vectors). Still valid post-canonicalization since
             "attack +x" says nothing about which side of the y-axis a
             player is on.

The observation encoding (relative positions, normalised velocities, etc.)
and reward function (possession bonus, ball-progress shaping, box-terminal)
are all invariant under this reflection.  Augmenting with flipped copies
teaches the network this invariance without changing environment dynamics.

Additionally, the other-player slots are randomly ordered (permutation
invariance via attention).  Producing n_slot_shuffles different orderings
per step gives the attention mechanism more diverse training signal.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BATCH EXPANSION FACTOR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  total multiplier = 2 (flip_y variants) × n_slot_shuffles

Default n_slot_shuffles = 3  →  6× augmentation per rollout step (halved
from 12× now that flip_x is a fixed canonical-frame transform, see
ai/obs/canonical.py, instead of a random augmentation).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORRECTNESS OF REUSING old_log_probs
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PPO requires π_old(a|s) to compute the importance-sampling ratio. THIS
function always tiles log_probs (and head_log_probs) from the original
(s, a) pair onto every augmented copy, unchanged -- cheap, and exactly
correct for one of the two augmentation types:

  • Slot permutations:  exact — permutation invariance means
    log π(perm(a)|perm(s)) = log π(a|s) for any permutation.

  • Geometric flips:  the tiled value is only an APPROXIMATION of the true
    π_old(flip(a)|flip(s)) -- exact only once the network has already
    learned exact flip-equivariance, otherwise off by a real, uncontrolled
    ratio-scaling factor that depends on how non-equivariant the network
    currently is (NOT a deliberate "push toward equivariance" signal --
    the gradient DIRECTION an augmented row contributes doesn't depend on
    which old_log_prob constant is subtracted, only its magnitude does;
    see ai/knowledge.md "Augmentation log_prob approximation" for the full
    analysis). PPOTrainer._ppo_update() corrects this immediately after
    calling this function -- it recomputes log_probs (and head_log_probs)
    PROPERLY for the whole returned batch via
    _recompute_old_log_probs_for_augmented_batch(), since the network is
    still exactly θ_old at that point in the call (no gradient step yet).
    This function's own tiled value is only ever the FINAL word for a
    caller that does NOT do that correction (e.g. BC pretraining's
    augment_obs_bc()/augment_bc_batch() below, which has no PPO
    ratio/old_log_prob concept at all and is unaffected).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIELD INDICES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Indices are computed at import time from the dataclass field order so they
automatically stay correct if new fields are added to the schema.

Angular velocity (spin) transforms as a pseudovector under reflection:
    flip_y (R=diag(1,-1,1), det=-1):  ω → det·R·ω  = (-ω_x, ω_y, -ω_z)

Heading angle θ under flip_y → -θ:   sin negated,   cos unchanged.

NOTE: PLAYER_FLIP_X_IDX / BALL_FLIP_X_IDX / the `_BC_*_X_COL` constants and
every `if flip_x:` branch below are KEPT even though `_FLIP_VARIANTS` no
longer includes any flip_x=True entry here — they are correct, inert dead
code in THIS module (the `if flip_x:` branches simply never execute), but
are NOT dead in general: ``ai/obs/canonical.py`` imports and reuses these
same index lists to implement its permanent x-mirror, so removing them
would break that module too.
"""
from __future__ import annotations

import random
from dataclasses import fields

import torch

from footballcoach.ai.action.schema import kick_spin_flip_y_cols, kick_spin_is_live
from footballcoach.ai.obs.schema import BallFeatures, PlayerFeatures
from footballcoach.ai.ppo.bc import (
    _I_DIR_X as _BC_DIR_X_COL,
    _I_DIR_Y as _BC_DIR_Y_COL,
    _I_KICK_DIR_X as _BC_KICK_DIR_X_COL,
    _I_KICK_DIR_Y as _BC_KICK_DIR_Y_COL,
    _I_KICK_SPIN_X as _BC_KICK_SPIN_X_COL,
    _I_KICK_SPIN_Y as _BC_KICK_SPIN_Y_COL,
    _I_KICK_SPIN_Z as _BC_KICK_SPIN_Z_COL,
    _I_REGION_X as _BC_REGION_X_COL,
    _I_REGION_Y as _BC_REGION_Y_COL,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _field_index(dataclass_type, name: str) -> int:
    for i, f in enumerate(fields(dataclass_type)):
        if f.name == name:
            return i
    raise KeyError(f"{name!r} not found in {dataclass_type.__name__}")


# ---------------------------------------------------------------------------
# Precomputed flip indices (derived from schema — never hardcode raw numbers)
# ---------------------------------------------------------------------------

#: PlayerFeatures indices negated by flip_x
PLAYER_FLIP_X_IDX: list[int] = [
    _field_index(PlayerFeatures, "rel_dx"),
    _field_index(PlayerFeatures, "ball_rel_dx"),
    _field_index(PlayerFeatures, "ball_vel_rel_x"),
    _field_index(PlayerFeatures, "velocity_x"),
    _field_index(PlayerFeatures, "attacking_direction"),  # +x → -x
    _field_index(PlayerFeatures, "pos_x"),             # absolute x negated under flip_x
    _field_index(PlayerFeatures, "heading_cos"),       # heading angle θ under flip_x: cos negated, sin unchanged
    _field_index(PlayerFeatures, "desired_dir_x"),     # plain vector x-component, same rule as velocity_x
]
# ball_closing_speed is flip-invariant: both rel-velocity and direction components
# negate under a flip, so their dot product (= closing speed) is unchanged.

#: PlayerFeatures indices negated by flip_y
PLAYER_FLIP_Y_IDX: list[int] = [
    _field_index(PlayerFeatures, "rel_dy"),
    _field_index(PlayerFeatures, "ball_rel_dy"),
    _field_index(PlayerFeatures, "ball_vel_rel_y"),
    _field_index(PlayerFeatures, "velocity_y"),
    _field_index(PlayerFeatures, "pos_y"),             # absolute y negated under flip_y
    _field_index(PlayerFeatures, "heading_sin"),       # heading angle θ under flip_y: sin negated, cos unchanged
    _field_index(PlayerFeatures, "desired_dir_y"),     # plain vector y-component, same rule as velocity_y
]

#: BallFeatures indices negated by flip_x (includes pseudovector spin)
BALL_FLIP_X_IDX: list[int] = [
    _field_index(BallFeatures, "pos_x"),   # absolute x negated under flip_x
    _field_index(BallFeatures, "velocity_x"),
    _field_index(BallFeatures, "spin_y"),  # pseudovector flip_x: -ω_y
    _field_index(BallFeatures, "spin_z"),  # pseudovector flip_x: -ω_z
    _field_index(BallFeatures, "last_touch_team_direction"),  # team-direction sign, same rule as attacking_direction
]

#: BallFeatures indices negated by flip_y (includes pseudovector spin)
BALL_FLIP_Y_IDX: list[int] = [
    _field_index(BallFeatures, "pos_y"),   # absolute y negated under flip_y
    _field_index(BallFeatures, "velocity_y"),
    _field_index(BallFeatures, "spin_x"),  # pseudovector flip_y: -ω_x
    _field_index(BallFeatures, "spin_z"),  # pseudovector flip_y: -ω_z
]

# BC label columns come from bc.py's _I_* constants (imported above). kick_spin
# is a pseudovector, same transform rules as BALL_FLIP_X_IDX/BALL_FLIP_Y_IDX
# above: flip_x negates spin_y/spin_z, flip_y negates spin_x/spin_z. kick_power
# and kick_direction's z are invariant under both flips.

# Action dict keys that are 2D direction/position vectors and need flipping.
# All other action keys are Bernoulli (0/1) or scalar — they are invariant.
_DIR_ACTION_KEYS: frozenset[str] = frozenset({
    "move_dir_raw",
    "kick_dir_raw",
    "move_region_center_raw",
})

# Geometric flip variants: (flip_x, flip_y).
# flip_x is DELIBERATELY EXCLUDED here: the canonical AI frame (see
# obs/encoder.py "Canonical AI frame") already mirrors every observation so
# the observing player's team always attacks +x, so flip_x is no longer a
# training-time augmentation choice — it is baked into the encoding itself.
# Only flip_y (still an exact, independent pitch symmetry once the attacking
# axis is fixed) remains as a real augmentation.
_FLIP_VARIANTS: list[tuple[bool, bool]] = [
    (False, False),  # identity
    (False, True),   # flip_y
]

#: Number of geometric flip variants produced per call — callers that need to
#: repeat/tile a parallel array (e.g. returns) to match augment_batch()'s/
#: augment_obs_bc()'s output batch size must multiply by this, NOT a
#: hardcoded 4 (stale from when flip_x was still a random augmentation here).
N_FLIP_VARIANTS: int = len(_FLIP_VARIANTS)


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def augment_batch(
    batch: dict,
    n_slot_shuffles: int,
    rng: random.Random,
) -> dict:
    """Expand a PPO batch with geometric flips and opponent-slot permutations.

    Produces N_FLIP_VARIANTS × n_slot_shuffles augmented copies of every
    sample (N_FLIP_VARIANTS=2: identity, flip_y — see module docstring),
    including the original (identity flip, identity slot order) as one.

    All non-geometric fields (rewards, advantages, returns, dones, log_probs,
    values) are tiled unchanged.  Geometric obs/action fields are sign-flipped.
    Slot fields (other_feat, exists_mask) are permuted together consistently.

    BC labels (if present) have their direction components flipped to match.

    Args:
        batch:          CPU tensor dict from ``RolloutBuffer.as_tensors()``.
        n_slot_shuffles: Number of slot permutations per geometric variant.
                        Use ≥1 (1 = identity slot order only, giving N_FLIP_VARIANTS× total).
        rng:            Random instance for reproducible slot permutations.

    Returns:
        New dict with batch dimension multiplied by (N_FLIP_VARIANTS × n_slot_shuffles).
    """
    n_slot_shuffles = max(1, n_slot_shuffles)
    n_slots: int = batch["obs/other_feat"].shape[1]
    has_bc: bool = "bc_labels" in batch
    has_ai_type: bool = "obs/self_ai_type" in batch and "obs/other_ai_type" in batch
    # Value-only side features (schema.VALUE_SIDE_DIM): not geometric, no slot
    # content -- passed through unchanged, like self_ai_type.
    has_value_side: bool = "obs/value_side_feat" in batch
    has_head_log_probs: bool = "head_log_probs" in batch
    has_reward_comps: bool = "reward_comps_raw" in batch
    has_step_outcomes: bool = "step_outcomes" in batch
    has_track_ids: bool = "track_ids" in batch
    has_bc_sources: bool = "bc_sources" in batch

    # Pre-build index tensors once (avoids repeated Python list → tensor conv)
    _px = torch.tensor(PLAYER_FLIP_X_IDX, dtype=torch.long)
    _py = torch.tensor(PLAYER_FLIP_Y_IDX, dtype=torch.long)
    _bx = torch.tensor(BALL_FLIP_X_IDX,   dtype=torch.long)
    _by = torch.tensor(BALL_FLIP_Y_IDX,   dtype=torch.long)

    parts: list[dict] = []

    for flip_x, flip_y in _FLIP_VARIANTS:
        # ---- Flip observations ----
        sf = batch["obs/self_feat"].clone()
        of = batch["obs/other_feat"].clone()
        bf = batch["obs/ball_feat"].clone()
        # global_feat has no geometric content (pitch dims, score, time) — shared
        gf = batch["obs/global_feat"]
        # self_ai_type/other_ai_type are NOT geometric (not positional/directional)
        # — pass through unchanged under flip_x/flip_y, see ai/knowledge.md
        # "Opponent-AI-type (value-only)". other_ai_type still needs the SAME
        # slot permutation as other_feat (applied below, per shuffle variant).
        sat = batch["obs/self_ai_type"] if has_ai_type else None
        oat_base = batch["obs/other_ai_type"] if has_ai_type else None

        if flip_x:
            sf[:, _px]    *= -1.0
            of[:, :, _px] *= -1.0
            bf[:, _bx]    *= -1.0
        if flip_y:
            sf[:, _py]    *= -1.0
            of[:, :, _py] *= -1.0
            bf[:, _by]    *= -1.0

        # ---- Flip actions ----
        flipped_actions: dict = {}
        for k, v in batch.items():
            if not k.startswith("action/"):
                continue
            key = k[len("action/"):]
            if key in _DIR_ACTION_KEYS and v.ndim == 2 and v.shape[1] >= 2:
                v2 = v.clone()
                if flip_x:
                    v2[:, 0] *= -1.0
                if flip_y:
                    v2[:, 1] *= -1.0
                flipped_actions[k] = v2
            elif key == "kick_spin_raw" and v.ndim == 2 and kick_spin_is_live(v):
                # Live spin coefficients (topspin, sidespin): EVERY horizontal
                # reflection keeps topspin and negates sidespin (engine/kicking.py
                # spin_basis), so flip_x and flip_y each negate index 1 -- NOT the
                # _DIR_ACTION_KEYS rule (which would negate index 0 under flip_x).
                # The frozen legacy 3-vector still passes through unchanged below
                # (harmless only because it is masked out of every loss, see
                # agent_plans/spin_implementation_plan.md section 0.4 step 5).
                v2 = v.clone()
                cols = kick_spin_flip_y_cols(v.shape[1])
                if flip_x:
                    v2[:, cols] *= -1.0
                if flip_y:
                    v2[:, cols] *= -1.0
                flipped_actions[k] = v2
            else:
                flipped_actions[k] = v  # unchanged (Bernoulli, scalar, etc.)

        # ---- Flip BC labels ----
        bc_labels_flipped: torch.Tensor | None = None
        if has_bc:
            bc_labels_flipped = batch["bc_labels"].clone()
            if flip_x:
                bc_labels_flipped[:, _BC_DIR_X_COL]      *= -1.0
                bc_labels_flipped[:, _BC_REGION_X_COL]   *= -1.0
                bc_labels_flipped[:, _BC_KICK_DIR_X_COL] *= -1.0
                bc_labels_flipped[:, _BC_KICK_SPIN_Y_COL] *= -1.0
                bc_labels_flipped[:, _BC_KICK_SPIN_Z_COL] *= -1.0
            if flip_y:
                bc_labels_flipped[:, _BC_DIR_Y_COL]      *= -1.0
                bc_labels_flipped[:, _BC_REGION_Y_COL]   *= -1.0
                bc_labels_flipped[:, _BC_KICK_DIR_Y_COL] *= -1.0
                bc_labels_flipped[:, _BC_KICK_SPIN_X_COL] *= -1.0
                bc_labels_flipped[:, _BC_KICK_SPIN_Z_COL] *= -1.0

        # ---- Slot permutation variants ----
        em_base = batch["obs/exists_mask"]

        for shuffle_i in range(n_slot_shuffles):
            if shuffle_i == 0:
                perm = torch.arange(n_slots, dtype=torch.long)
            else:
                perm = torch.tensor(
                    rng.sample(range(n_slots), k=n_slots),
                    dtype=torch.long,
                )

            # Build inverse permutation: old slot i → new position inv_perm[i]
            inv_perm = torch.argsort(perm)

            # Remap categorical target slot indices through the inverse permutation.
            # pass_target/tackle_target/mark_target store the slot index of the
            # target player; after permuting other_feat, that player now lives at
            # inv_perm[old_slot].
            _TARGET_KEYS = {"action/pass_target", "action/tackle_target", "action/mark_target"}
            remapped_actions: dict = {}
            for k, v in flipped_actions.items():
                if k in _TARGET_KEYS:
                    # v is (N, 1) long-ish float; map each index through inv_perm
                    remapped_actions[k] = inv_perm[v.long()].float()
                else:
                    remapped_actions[k] = v

            part: dict = {
                "obs/self_feat":   sf,
                "obs/other_feat":  of[:, perm, :],
                "obs/exists_mask": em_base[:, perm].clone(),
                "obs/ball_feat":   bf,
                "obs/global_feat": gf,
                # Scalar trajectory fields — copied unchanged
                "log_probs":      batch["log_probs"],
                "values":         batch["values"],
                "rewards":        batch["rewards"],
                "advantages":     batch["advantages"],
                "returns":        batch["returns"],
                "dones":          batch["dones"],
                "sample_weights": batch["sample_weights"],
            }
            if "mc_returns" in batch:
                # Optional pure-MC return targets (ppg_value_refit's
                # compare-to-original diagnostic): a per-row scalar, not
                # geometric -- pass through like returns.
                part["mc_returns"] = batch["mc_returns"]
            if has_head_log_probs:
                # Per-head log_probs are not geometric (they're scalars per
                # head, not positional/directional) — pass through unchanged,
                # same as log_probs/values/rewards above. Without this,
                # augment_batch() silently dropped the key and any downstream
                # per-head KL diagnostic keyed on batch["head_log_probs"]
                # would KeyError once augmentation is enabled.
                part["head_log_probs"] = batch["head_log_probs"]
            if has_ai_type:
                # self_ai_type: pass-through (no geometric or slot content).
                # other_ai_type: SAME slot permutation as other_feat, so a
                # given real player's ai-type one-hot never desyncs from its
                # feature vector (see ai/knowledge.md).
                part["obs/self_ai_type"] = sat
                part["obs/other_ai_type"] = oat_base[:, perm, :]
            if has_value_side:
                part["obs/value_side_feat"] = batch["obs/value_side_feat"]
            part.update(remapped_actions)
            if bc_labels_flipped is not None:
                part["bc_labels"] = bc_labels_flipped
            if has_reward_comps:
                part["reward_comps_raw"] = batch["reward_comps_raw"]
            if has_step_outcomes:
                part["step_outcomes"] = batch["step_outcomes"]
            if has_track_ids:
                # Diagnostic-only (see RolloutBuffer.as_tensors()'s own
                # comment) -- not geometric, not consumed by any loss math,
                # tiled per augmented copy exactly like reward_comps_raw/
                # step_outcomes above so it doesn't silently go missing (and
                # therefore desync row-count with everything else) the
                # moment augmentation is enabled.
                part["track_ids"] = batch["track_ids"]
            if has_bc_sources:
                # Per-row BC schedule id (ai/ppo/bc_sources.py): not geometric.
                part["bc_sources"] = batch["bc_sources"]

            parts.append(part)

    # Concatenate all variants along the batch dimension
    # List fields (reward_comps_raw, step_outcomes, track_ids) are extended, not torch.cat'd.
    _list_keys = {"reward_comps_raw", "step_outcomes", "track_ids"}
    result: dict = {}
    for key in parts[0]:
        if key in _list_keys:
            combined: list = []
            for p in parts:
                combined.extend(p[key])
            result[key] = combined
        else:
            result[key] = torch.cat([p[key] for p in parts], dim=0)
    return result


def augment_obs_bc(
    obs_dict: dict,
    bc_labels: torch.Tensor,
    n_slot_shuffles: int,
    rng: random.Random,
) -> tuple[dict, torch.Tensor]:
    """Augment a single BC pretraining minibatch (obs + labels).

    ALWAYS APPLY THIS during BC pretraining — geometric augmentation during
    pretraining teaches the exact same pitch symmetries as during PPO and
    is strictly beneficial with no downsides.

    Args:
        obs_dict:        {self_feat, other_feat, exists_mask, ball_feat, global_feat}
                         as produced by DemonstrationDataset.iterate_minibatches().
        bc_labels:       (N, label_dim) float tensor.
        n_slot_shuffles: Number of slot-order permutations per flip variant.
        rng:             Random for slot permutations.

    Returns:
        (augmented_obs_dict, augmented_bc_labels) with batch dimension × (N_FLIP_VARIANTS * n_slot_shuffles).
    """
    n_slot_shuffles = max(1, n_slot_shuffles)
    n_slots: int = obs_dict["other_feat"].shape[1]
    has_ai_type: bool = "self_ai_type" in obs_dict and "other_ai_type" in obs_dict
    has_value_side: bool = "value_side_feat" in obs_dict

    _px = torch.tensor(PLAYER_FLIP_X_IDX, dtype=torch.long)
    _py = torch.tensor(PLAYER_FLIP_Y_IDX, dtype=torch.long)
    _bx = torch.tensor(BALL_FLIP_X_IDX,   dtype=torch.long)
    _by = torch.tensor(BALL_FLIP_Y_IDX,   dtype=torch.long)

    sf_parts, of_parts, em_parts, bf_parts, gf_parts, bc_parts = [], [], [], [], [], []
    sat_parts, oat_parts, side_parts = [], [], []

    for flip_x, flip_y in _FLIP_VARIANTS:
        sf = obs_dict["self_feat"].clone()
        of = obs_dict["other_feat"].clone()
        bf = obs_dict["ball_feat"].clone()
        gf = obs_dict["global_feat"]  # invariant — no clone needed
        bc = bc_labels.clone()

        if flip_x:
            sf[:, _px]    *= -1.0
            of[:, :, _px] *= -1.0
            bf[:, _bx]    *= -1.0
            bc[:, _BC_DIR_X_COL]      *= -1.0
            bc[:, _BC_REGION_X_COL]   *= -1.0
            bc[:, _BC_KICK_DIR_X_COL] *= -1.0
            bc[:, _BC_KICK_SPIN_Y_COL] *= -1.0
            bc[:, _BC_KICK_SPIN_Z_COL] *= -1.0
        if flip_y:
            sf[:, _py]    *= -1.0
            of[:, :, _py] *= -1.0
            bf[:, _by]    *= -1.0
            bc[:, _BC_DIR_Y_COL]      *= -1.0
            bc[:, _BC_REGION_Y_COL]   *= -1.0
            bc[:, _BC_KICK_DIR_Y_COL] *= -1.0
            bc[:, _BC_KICK_SPIN_X_COL] *= -1.0
            bc[:, _BC_KICK_SPIN_Z_COL] *= -1.0

        em_base = obs_dict["exists_mask"]
        sat = obs_dict["self_ai_type"] if has_ai_type else None
        oat_base = obs_dict["other_ai_type"] if has_ai_type else None
        for shuffle_i in range(n_slot_shuffles):
            if shuffle_i == 0:
                perm = torch.arange(n_slots, dtype=torch.long)
            else:
                perm = torch.tensor(rng.sample(range(n_slots), k=n_slots), dtype=torch.long)
            sf_parts.append(sf)
            of_parts.append(of[:, perm, :])
            em_parts.append(em_base[:, perm].clone())
            bf_parts.append(bf)
            gf_parts.append(gf)
            bc_parts.append(bc)
            if has_ai_type:
                # self_ai_type: pass-through (not geometric). other_ai_type:
                # SAME slot permutation as other_feat (see ai/knowledge.md).
                sat_parts.append(sat)
                oat_parts.append(oat_base[:, perm, :])
            if has_value_side:
                side_parts.append(obs_dict["value_side_feat"])

    aug_obs = {
        "self_feat":   torch.cat(sf_parts, dim=0),
        "other_feat":  torch.cat(of_parts, dim=0),
        "exists_mask": torch.cat(em_parts, dim=0),
        "ball_feat":   torch.cat(bf_parts, dim=0),
        "global_feat": torch.cat(gf_parts, dim=0),
    }
    if has_ai_type:
        aug_obs["self_ai_type"] = torch.cat(sat_parts, dim=0)
        aug_obs["other_ai_type"] = torch.cat(oat_parts, dim=0)
    if has_value_side:
        aug_obs["value_side_feat"] = torch.cat(side_parts, dim=0)
    aug_bc = torch.cat(bc_parts, dim=0)
    return aug_obs, aug_bc
