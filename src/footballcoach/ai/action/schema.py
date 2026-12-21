"""Action schemas: raw network output heads and sampled actions.

These dataclasses are the canonical representation of what the decision
network and execution network output, and what is stored in the rollout
buffer.  See ai_design_doc.md sections 2.4, 2.5, 8.2, 8.6.

Two-level structure:
  DecisionHeadsRaw  - raw logits/raw continuous values from the decision
                      network forward pass (pre-sigmoid, pre-softmax etc.).
  DecisionAction    - sampled values from the decision heads; these are what
                      PPO log_prob is computed against (NOT the derived
                      gated/winner-take-all values used by the engine).
  ExecutionHeadsRaw - raw output from the execution network forward pass.
  ExecutionAction   - sampled values from the execution heads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Decision network
# ---------------------------------------------------------------------------

@dataclass
class DecisionHeadsRaw:
    """Raw (pre-sampling) output tensors from DecisionNetwork.forward().

    All tensors are PyTorch tensors shaped (batch, size) as returned by the
    network.  The *_logit fields are raw logits (use sigmoid for prob, or
    pass directly to IndependentBernoulli).  The *_target_logits are
    pre-mask raw logits for the masked categorical distributions.
    """
    shoot_logit: "torch.Tensor"          # (batch, 1)
    pass_logit: "torch.Tensor"           # (batch, 1)
    move_logit: "torch.Tensor"           # (batch, 1)
    tackle_logit: "torch.Tensor"         # (batch, 1)
    get_possession_raw: "torch.Tensor"   # (batch, 1)  - headroom above tackle_prob; NOT the final prob
    mark_logit: "torch.Tensor"           # (batch, 1)
    hold_position_logit: "torch.Tensor"  # (batch, 1)

    pass_target_logits: "torch.Tensor"   # (batch, MAX_OTHER_PLAYERS)
    tackle_target_logits: "torch.Tensor" # (batch, MAX_OTHER_PLAYERS)
    mark_target_logits: "torch.Tensor"   # (batch, MAX_OTHER_PLAYERS)

    move_region_center: "torch.Tensor"   # (batch, 2) raw; tanh-squashed where consumed (bc.py/ppo_trainer.py)
                                          # for BC loss / reward shaping ONLY -- strategic context, never a
                                          # motor control input (apply_nn_action.py never reads this field)
    move_region_size: "torch.Tensor"     # (batch, 1) raw, sigmoid+scale to 1-4m -- same strategic-context-only caveat
    move_arrival_speed: "torch.Tensor"   # (batch, 1) raw, sigmoid+scale to 0-top_speed
    region_of_play_center: "torch.Tensor"  # (batch, 2)
    region_of_play_size: "torch.Tensor"    # (batch, 1) raw, sigmoid+scale to 15-40m
    attack_defence_raw: "torch.Tensor"     # (batch, 1) raw, sigmoid -> 0-1 (instantaneous target for EMA)
    latent_vector: "torch.Tensor"          # (batch, latent_dim) - free vector passed to execution net

    value: "torch.Tensor"                  # (batch, 1) - critic value estimate (shared trunk)

    # --- Frozen physics-encoder passthrough (NOT real heads) ---
    # Computed once by DecisionNetwork.forward() (the only place that owns/
    # loads the frozen ball_physics_encoder/player_physics_encoder) and
    # ferried to ExecutionNetwork.forward() via this dataclass, exactly like
    # latent_vector above -- ExecutionNetwork reads these instead of calling
    # either frozen encoder itself, so it never runs twice per observation.
    # None when physics-encoder integration is disabled (default config).
    # See ai/knowledge.md's "Frozen physics-dynamics encoders" section.
    ball_physics_full: "torch.Tensor | None" = None    # (batch, ball_physics_encoder.output_dim)
    self_physics_full: "torch.Tensor | None" = None    # (batch, player_physics_encoder.output_dim)
    other_physics_full: "torch.Tensor | None" = None   # (batch, MAX_OTHER_PLAYERS, player_physics_encoder.output_dim)


@dataclass
class DecisionAction:
    """One sampled action from the decision heads (stored in rollout buffer).

    All fields are scalars or small numpy arrays (unbatched, one decision step).
    These are the values PPO log_prob is computed against - they are the raw
    Bernoulli samples (0/1) and raw categorical indices, NOT the gated/derived
    values used to actually drive the engine this tick.

    ``get_possession_extra`` is the raw Bernoulli sample from
    ``get_possession_raw`` (the "headroom above tackle" term), NOT the
    derived effective get_possession_prob (which is a function of both
    tackle_intent and this value; see ai_design_doc.md 8.2.1).
    """
    # Bernoulli samples (0 or 1)
    shoot: float = 0.0
    pass_: float = 0.0
    move: float = 0.0
    tackle: float = 0.0
    get_possession_extra: float = 0.0
    mark: float = 0.0
    hold_position: float = 0.0

    # Categorical targets (integer slot index; only valid when the corresponding
    # intent is 1 - guard at call site before computing log_prob for these)
    pass_target: int = 0
    tackle_target: int = 0
    mark_target: int = 0

    # Continuous raw (pre-squash) samples - used for PPO log_prob
    move_region_center_raw: np.ndarray = None   # shape (2,), pre-tanh
    move_region_size_raw: float = 0.0
    move_arrival_speed_raw: float = 0.0
    region_of_play_center_raw: np.ndarray = None  # shape (2,)
    region_of_play_size_raw: float = 0.0
    attack_defence_raw: float = 0.0

    def __post_init__(self):
        if self.move_region_center_raw is None:
            self.move_region_center_raw = np.zeros(2, dtype=np.float32)
        if self.region_of_play_center_raw is None:
            self.region_of_play_center_raw = np.zeros(2, dtype=np.float32)


# ---------------------------------------------------------------------------
# Execution network
# ---------------------------------------------------------------------------

@dataclass
class ExecutionHeadsRaw:
    """Raw output tensors from ExecutionNetwork.forward().

    See ai_design_doc.md section 8.6 for the full output surface.
    """
    move_direction: "torch.Tensor"         # (batch, 2) unit vector (L2-normalized in forward())
    move_direction_unnormalized: "torch.Tensor"  # (batch, 2) the SAME head's raw pre-normalize
                                            # output -- move_direction above is this divided by
                                            # its own (near-)norm; kept separately so a loss can
                                            # penalize the raw vector's magnitude directly (see
                                            # debug_policy_net.py's --bc-dir-mag-reg-coef) without
                                            # needing to re-run the Linear layer. Not consumed by
                                            # DirectionHead/PPO exploration (that already re-derives
                                            # its own normalized mean from `move_direction`
                                            # defensively) -- this field exists purely so a loss
                                            # term can see the un-normalized magnitude.
    exec_move_logit: "torch.Tensor"        # (batch, 1) Bernoulli: move vs standstill
    sprint_logit: "torch.Tensor"           # (batch, 1) Bernoulli: sprint vs jog (only when moving)
    kick_logit: "torch.Tensor"             # (batch, 1) Bernoulli: kick this tick?
    kick_direction: "torch.Tensor"         # (batch, 3) 3D unit vector (L2-normalized in forward())
    kick_direction_unnormalized: "torch.Tensor"  # (batch, 3) same head's raw pre-normalize
                                            # output -- see move_direction_unnormalized's comment,
                                            # identical rationale (magnitude regularizer support).
    kick_power: "torch.Tensor"             # (batch, 1) raw; sigmoid -> 0-1 power_fraction
    kick_spin: "torch.Tensor"              # (batch, 3) frozen legacy raw spin vector, or
                                            # (batch, 2) live raw coefficients (topspin, sidespin)
                                            # when ppo.kick_spin_live -- see KICK_SPIN_LIVE_DIM
    tackle_attempt_logit: "torch.Tensor"   # (batch, 1) Bernoulli

    value: "torch.Tensor"                  # (batch, 1) critic value estimate

    # Kick modes (ppo.kick_modes > 0, agent_plans/kick_specialists_plan.md
    # "Kick modes"); None when off. The kick fields above are then the ROUTED
    # mode's (argmax of kick_mode_logit); these carry every mode's raw output
    # so a loss can train each mode (execution_network.route_kick_modes).
    kick_mode_logit: Optional["torch.Tensor"] = None              # (batch, M)
    kick_direction_modes: Optional["torch.Tensor"] = None         # (batch, M, 3) raw (unnormalized)
    kick_power_modes: Optional["torch.Tensor"] = None             # (batch, M, 1) raw
    kick_spin_modes: Optional["torch.Tensor"] = None              # (batch, M, spin dim) raw


# ---------------------------------------------------------------------------
# kick_spin layouts (agent_plans/pre_2v2_plan.md section 3.2)
# ---------------------------------------------------------------------------
# Frozen legacy head (ppo.kick_spin_live false, the default): a raw 3-vector,
# masked out of every loss and never applied (spin = 0 in apply_nn_action).
# Live head: two raw coefficients (index 0 topspin/backspin, index 1
# sidespin), each squashed to [-1, 1] by 2*sigmoid(raw) - 1, then mapped onto
# the unit disc and scaled by the kicker's max spin in the kick direction's
# spin basis (engine/kicking.py spin_from_coefficients). The two layouts are
# told apart by their last dimension, so every consumer handles a tensor the
# same way whichever network produced it.
KICK_SPIN_LEGACY_DIM: int = 3
KICK_SPIN_LIVE_DIM: int = 2


def kick_spin_is_live(spin) -> bool:
    """True when ``spin`` (tensor / array, last dim = layout) is the live
    two-coefficient layout rather than the frozen legacy 3-vector."""
    return int(spin.shape[-1]) == KICK_SPIN_LIVE_DIM


def kick_spin_flip_y_cols(dim: int) -> list[int]:
    """Columns of a kick_spin value (raw head output, raw sample or anchor)
    that negate under the flip_y mirror. Live coefficients: the sidespin one
    (index 1) -- a mirrored kick keeps its topspin and curls the other way
    (engine/kicking.py spin_basis). The same holds for ANY horizontal
    reflection, so flip_x (the canonical frame's mirror) also negates only
    index 1. Legacy 3-vector: the pseudovector rule (-wx, wy, -wz)."""
    return [1] if dim == KICK_SPIN_LIVE_DIM else [0, 2]


def kick_spin_coeffs_from_raw(raw):
    """Live raw coefficients -> physical coefficients in [-1, 1]
    (``2 * sigmoid(raw) - 1``, odd in raw, so negating the raw value negates
    the coefficient). Torch tensors only; same mapping as
    ``SquashedNormalHead(low=-1, high=1, squash="sigmoid").to_physical``."""
    import torch
    return 2.0 * torch.sigmoid(raw) - 1.0


@dataclass
class ExecutionAction:
    """Sampled action from the execution heads (stored in rollout buffer)."""
    move_direction_raw: np.ndarray = None  # shape (2,) pre-normalization raw 2-vector
    exec_move: float = 0.0                 # 0 = standstill, 1 = move
    sprint: float = 0.0                    # 0 = jog, 1 = sprint (only relevant when moving)
    kick: float = 0.0                      # 0 = no kick, 1 = kick this tick
    kick_direction_raw: np.ndarray = None  # shape (3,) pre-normalization 3D vector
    kick_power_raw: float = 0.0            # pre-sigmoid raw
    kick_spin_raw: np.ndarray = None       # shape (3,) legacy raw spin vector, or (2,) live raw coefficients
    tackle_attempt: float = 0.0            # 0 = no, 1 = yes

    def __post_init__(self):
        if self.move_direction_raw is None:
            self.move_direction_raw = np.array([1.0, 0.0], dtype=np.float32)
        if self.kick_direction_raw is None:
            self.kick_direction_raw = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if self.kick_spin_raw is None:
            self.kick_spin_raw = np.zeros(3, dtype=np.float32)


# ---------------------------------------------------------------------------
# Combined action (decision + execution, one step)
# ---------------------------------------------------------------------------

@dataclass
class PlayerAction:
    """The combined decision+execution action for one player for one decision
    interval.  Stored in the rollout buffer; log_prob is computed from both
    networks' raw outputs."""
    decision: DecisionAction = None
    execution: ExecutionAction = None

    def __post_init__(self):
        if self.decision is None:
            self.decision = DecisionAction()
        if self.execution is None:
            self.execution = ExecutionAction()
