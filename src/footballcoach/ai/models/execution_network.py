"""Execution network: observation + decision output -> low-level motor actions.

See ai_design_doc.md section 8.6 for full specification.

Structurally similar to the decision network (entity encoder + trunk), but:
  - Also takes the full DecisionHeadsRaw output as input (concatenated via
    a decision_mlp branch) - including heads not "selected" this tick.
  - Outputs the per-tick motor actions that drive the engine directly.

Outputs:
  move_direction   - unit vector (L2-normalized inside forward(); mean is always on unit circle)
  exec_move_logit  - Bernoulli: move vs standstill
  sprint_logit     - Bernoulli: sprint vs jog (only meaningful when exec_move=1)
  kick_logit       - Bernoulli: kick this tick?
  kick_direction   - unit vector (L2-normalized inside forward(); mean is always on unit circle)
  kick_power       - raw scalar; sigmoid -> [0, 1] power_fraction
  kick_spin        - frozen legacy raw 3D vector (default; never applied, spin is
                     Vector3.zero()), or with ppo.kick_spin_live the live head:
                     2 raw coefficients (topspin, sidespin), each squashed to
                     [-1, 1] -- see ai/action/schema.py KICK_SPIN_LIVE_DIM and
                     agent_plans/pre_2v2_plan.md section 3.2
  tackle_attempt_logit - Bernoulli
  value            - critic value estimate (shared trunk Option A)
"""
from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

from footballcoach.ai.action.schema import (
    KICK_SPIN_LEGACY_DIM,
    KICK_SPIN_LIVE_DIM,
    DecisionHeadsRaw,
    ExecutionHeadsRaw,
)
from footballcoach.ai.models.entity_encoder import EntityEncoder
from footballcoach.ai.models.value_side_channel import ValueAiTypeSideChannel, split_value_side
from footballcoach.ai.obs.schema import (
    AI_TYPE_ONE_HOT_DIM,
    BALL_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    MAX_OTHER_PLAYERS,
    PLAYER_FEATURE_DIM,
    VALUE_SIDE_DIM,
)


def _decision_output_dim(latent_dim: int) -> int:
    """Compute the flat dimension of DecisionHeadsRaw (for the decision_mlp).

    The decision output concatenated for the execution network includes:
      - 7 scalar Bernoulli logits
      - 3 categorical target logit vectors (MAX_OTHER_PLAYERS each)
      - move_region_center (2), move_region_size (1), move_arrival_speed (1)
      - region_of_play_center (2), region_of_play_size (1)
      - attack_defence_raw (1)
      - latent_vector (latent_dim)
    Value head is excluded (not useful as input to execution network).
    """
    from footballcoach.ai.obs.schema import MAX_OTHER_PLAYERS
    return (
        7 +                     # Bernoulli scalar logits
        3 * MAX_OTHER_PLAYERS + # pass/tackle/mark target logits
        2 + 1 + 1 +             # move_region_center, size, arrival_speed
        2 + 1 +                 # region_of_play_center, size
        1 +                     # attack_defence_raw
        latent_dim
    )


def route_kick_modes(heads: ExecutionHeadsRaw, mode: torch.Tensor, eps: float = 1e-6) -> ExecutionHeadsRaw:
    """``heads`` with its kick direction / power / spin taken from mode
    ``mode`` ((batch,) long) of the per-mode outputs (ppo.kick_modes). The
    forward pass routes by argmax(kick_mode_logit); a loss can route by a
    label instead (teacher forcing: the selector's choice trains its own mode)."""
    import dataclasses
    idx = mode.long().reshape(-1, 1, 1)

    def pick(t):
        return t.gather(1, idx.expand(-1, 1, t.shape[-1])).squeeze(1)
    raw = pick(heads.kick_direction_modes)
    return dataclasses.replace(
        heads,
        kick_direction=raw / (raw.norm(dim=-1, keepdim=True) + eps),
        kick_direction_unnormalized=raw,
        kick_power=pick(heads.kick_power_modes),
        kick_spin=pick(heads.kick_spin_modes),
    )


def flatten_decision_heads(heads: DecisionHeadsRaw) -> torch.Tensor:
    """Flatten all decision head tensors into a single vector per batch row.

    The value head is excluded (not input to execution network).
    """
    parts = [
        heads.shoot_logit,
        heads.pass_logit,
        heads.move_logit,
        heads.tackle_logit,
        heads.get_possession_raw,
        heads.mark_logit,
        heads.hold_position_logit,
        heads.pass_target_logits,
        heads.tackle_target_logits,
        heads.mark_target_logits,
        heads.move_region_center,
        heads.move_region_size,
        heads.move_arrival_speed,
        heads.region_of_play_center,
        heads.region_of_play_size,
        heads.attack_defence_raw,
        heads.latent_vector,
    ]
    return torch.cat(parts, dim=-1)


class ExecutionNetwork(nn.Module):
    """Execution network: produces per-tick motor actions.

    Args:
        self_dim: Dimension of the player feature vector.
        ball_dim: Dimension of the ball feature vector.
        global_dim: Dimension of the global feature vector.
        latent_dim: Latent vector dimension (must match DecisionNetwork).
        entity_embed_dim: Entity encoder embedding dimension.
        num_attention_heads: Number of attention heads.
        self_mlp_hidden: Hidden dim for self MLP branch.
        ball_mlp_hidden: Hidden dim for ball MLP branch.
        global_mlp_hidden: Hidden dim for global MLP branch.
        decision_mlp_hidden: Hidden dim for the decision-output MLP branch.
        trunk_hidden: Shared trunk hidden dimension.
    """

    def __init__(
        self,
        self_dim: int = PLAYER_FEATURE_DIM,
        ball_dim: int = BALL_FEATURE_DIM,
        global_dim: int = GLOBAL_FEATURE_DIM,
        latent_dim: int = 32,
        entity_embed_dim: int = 64,
        num_attention_heads: int = 4,
        self_mlp_hidden: int = 64,
        ball_mlp_hidden: int = 32,
        global_mlp_hidden: int = 32,
        decision_mlp_hidden: int = 64,
        trunk_hidden: int = 256,
        dir_log_kappa_init: float = 2.7,
        kick_dir_log_kappa_init: Optional[float] = None,
        kick_dir_z_log_std_init: float = -1.15,
        kick_power_log_std_init: float = 0.0,
        kick_spin_log_std_init: float = 0.0,
        kick_spin_live: bool = False,
        kick_modes: int = 0,
        value_extra_hidden: int = 16,
        value_hidden_dim: int = 0,
        value_dropout: float = 0.0,
        inter_player_num_heads: int = 0,
        shared_entity_encoder: Optional[nn.Module] = None,
        shared_ball_mlp: Optional[nn.Module] = None,
        shared_global_mlp: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        dec_dim = _decision_output_dim(latent_dim)

        # Use shared modules from DecisionNetwork when provided; own copies otherwise.
        if shared_entity_encoder is not None:
            self.entity_encoder = shared_entity_encoder
        else:
            self.entity_encoder = EntityEncoder(
                entity_feature_dim=self_dim,
                embed_dim=entity_embed_dim,
                num_heads=num_attention_heads,
                ball_feat_dim=ball_dim,
                global_feat_dim=global_dim,
                inter_player_num_heads=inter_player_num_heads,
            )
        self.self_mlp = nn.Sequential(
            nn.Linear(self_dim, self_mlp_hidden), nn.ReLU()
        )
        self.ball_mlp = shared_ball_mlp if shared_ball_mlp is not None else nn.Sequential(
            nn.Linear(ball_dim, ball_mlp_hidden), nn.ReLU()
        )
        self.global_mlp = shared_global_mlp if shared_global_mlp is not None else nn.Sequential(
            nn.Linear(global_dim, global_mlp_hidden), nn.ReLU()
        )
        self.decision_mlp = nn.Sequential(
            nn.Linear(dec_dim, decision_mlp_hidden), nn.ReLU()
        )
        # Decision heads projected into the attention query — own weights even when sharing.
        self.decision_query_proj = nn.Linear(dec_dim, entity_embed_dim)

        trunk_input_dim = (
            entity_embed_dim + self_mlp_hidden +
            ball_mlp_hidden + global_mlp_hidden +
            decision_mlp_hidden
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_input_dim, trunk_hidden), nn.ReLU(),
            nn.Linear(trunk_hidden, trunk_hidden), nn.ReLU(),
        )

        # Motor output heads
        self.move_direction = nn.Linear(trunk_hidden, 2)    # L2-normalized to unit vector in forward()
        self.exec_move_logit = nn.Linear(trunk_hidden, 1)   # Bernoulli: move vs standstill
        self.sprint_logit = nn.Linear(trunk_hidden, 1)       # Bernoulli: sprint vs jog
        self.kick_logit = nn.Linear(trunk_hidden, 1)          # Bernoulli
        self.kick_direction = nn.Linear(trunk_hidden, 3)       # L2-normalized to 3D unit vector in forward()
        self.kick_power = nn.Linear(trunk_hidden, 1)            # raw; sigmoid -> [0,1]
        # kick_spin: frozen legacy raw 3-vector, or (kick_spin_live) the live
        # head's 2 raw coefficients (schema.KICK_SPIN_LIVE_DIM). The live head
        # starts at exactly zero output (weights and bias zeroed): mean spin 0 =
        # the spin-free behaviour every teacher and rules-AI label has, so a
        # fresh live head (or a legacy checkpoint loaded into one, see
        # checkpoint_io.migrate_kick_spin_head) changes nothing but adds
        # exploration noise around zero.
        self.kick_spin_live = bool(kick_spin_live)
        self.kick_spin = nn.Linear(trunk_hidden, KICK_SPIN_LIVE_DIM if self.kick_spin_live else KICK_SPIN_LEGACY_DIM)
        if self.kick_spin_live:
            nn.init.zeros_(self.kick_spin.weight)
            nn.init.zeros_(self.kick_spin.bias)
        self.tackle_attempt_logit = nn.Linear(trunk_hidden, 1)  # Bernoulli

        # Kick modes (ppo.kick_modes, 0 = off; agent_plans/kick_specialists_plan.md
        # "Kick modes"): M copies of the kick direction / power / spin heads and
        # an M-way mode head; the kick played is the argmax mode's. A smooth
        # head cannot fit the selector's hard switch between specialists (a shot
        # and a pass 30+ deg apart get averaged into neither); a mode head turns
        # the switch into a classification and leaves each mode a smooth target.
        # Every mode starts as a copy of the single kick head and the mode head
        # at zero (argmax ties -> mode 0), so a new / migrated network plays
        # exactly the single head's kick. The single heads stay (unused while
        # modes are on) so a checkpoint can migrate in and out.
        self.kick_modes = int(kick_modes)
        if self.kick_modes > 0:
            self._build_kick_modes(trunk_hidden)

        # --- Value-only opponent-AI-type side channel (mirrors DecisionNetwork's -
        # see ai/knowledge.md "Opponent-AI-type (value-only)"). Bypasses `h`/trunk
        # entirely for every head except value_head. Dedicated shared-per-slot-MLP
        # + attention pool (own weights, zero sharing with self.entity_encoder) --
        # exactly permutation-invariant, unlike the old flatten+Linear (see
        # value_side_channel.py docstring). Enriched with a DETACHED copy of the
        # main entity encoder's per-slot embeddings; detaching keeps this value-only. ---
        self.value_ai_type_channel = ValueAiTypeSideChannel(
            ai_type_dim=AI_TYPE_ONE_HOT_DIM,
            entity_embed_dim=entity_embed_dim,
            hidden_dim=value_extra_hidden,
        )

        # Critic value head (shared trunk, Option A) + value-only ai-type side channel.
        # value_hidden_dim=0 keeps the old single-linear-layer behaviour;
        # >0 inserts one ReLU hidden layer before the final scalar output.
        # value_dropout (network.value_dropout in ai_config.json, default 0.0
        # = disabled): applied ONLY inside value_head, never touching the
        # shared trunk `h` that also feeds the policy/motor heads -- see
        # ai_trainer_knowledge.md "value_head overfitting" discussion. Placed
        # right before each Linear (dropout on the incoming activations),
        # standard practice, and works whether or not value_hidden_dim>0.
        # nn.Dropout auto-disables under .eval() and is active whenever this
        # module is in .train() mode, including during PPO rollout action
        # sampling if the caller hasn't switched to eval() -- this only adds
        # noise to the *value* estimate (used for GAE bootstrapping), never to
        # the action distributions, so it is harmless there.
        # Value-only elapsed-time scalar: derived from global_feat's
        # time_remaining_norm column (index 1, see obs/schema.py
        # GlobalFeatures) as elapsed_norm = 1 - time_remaining_norm, fed
        # straight into value_head only (never into `h`/the shared trunk).
        # time_remaining_norm is already present in global_feat and already
        # reaches the value estimate indirectly via the trunk, so this adds
        # no new information -- it's a privileged, undiluted copy of a
        # signal we already know is important for MC-return regression
        # (episode progress), mirroring value_ai_type_channel's pattern of
        # giving the critic a dedicated, trunk-bypassing view of something
        # that matters disproportionately to it.
        # [h, value_extra, value side features (schema.VALUE_SIDE_DIM), elapsed_norm]:
        # elapsed_norm stays LAST (ai/ppo/time_input_remap.py relies on it) and
        # the side features sit just before it (checkpoint_io pads a zero
        # column there for checkpoints saved before they existed).
        value_in_dim = trunk_hidden + value_extra_hidden + VALUE_SIDE_DIM + 1
        if value_hidden_dim > 0:
            self.value_head = nn.Sequential(
                nn.Dropout(value_dropout),
                nn.Linear(value_in_dim, value_hidden_dim), nn.ReLU(),
                nn.Dropout(value_dropout),
                nn.Linear(value_hidden_dim, 1),
            )
        else:
            self.value_head = nn.Sequential(
                nn.Dropout(value_dropout),
                nn.Linear(value_in_dim, 1),
            )

        # Learnable log-concentration (log_kappa) for the direction heads'
        # von Mises azimuthal component (move_dir, kick_dir xy), plus a
        # separate plain log_std for kick_dir's elevation (z) component --
        # see ai_trainer_knowledge.md "Direction heads: von Mises". A single
        # scalar kappa/log_std (not one-per-axis): there's no principled
        # reason for independently-tunable spreads across the azimuthal
        # circle, and elevation is a single scalar to begin with.
        # log_kappa is the INVERSE of the old log_std's relationship to
        # spread: larger log_kappa = narrower/more concentrated (unlike
        # log_std, where larger = wider). Clamped during forward() to
        # [dir_log_kappa_min, dir_log_kappa_max] / [kick_dir_z_log_std_min,
        # kick_dir_z_log_std_max].
        self.move_dir_log_kappa = nn.Parameter(torch.full((1,), dir_log_kappa_init))
        _kick_lk_init = kick_dir_log_kappa_init if kick_dir_log_kappa_init is not None else dir_log_kappa_init
        self.kick_dir_log_kappa = nn.Parameter(torch.full((1,), _kick_lk_init))
        self.kick_dir_z_log_std = nn.Parameter(torch.full((1,), kick_dir_z_log_std_init))
        # kick_power/kick_spin log_std: previously fixed at torch.zeros(...) and
        # never actually read anywhere -- both heads were applied fully
        # deterministically (sigmoid(mean) / raw mean, no sampling, no PPO
        # log_prob/ratio, no entropy). See agent_plans/spin_implementation_plan.md
        # section 6 -- kick_power is a SquashedNormalHead like kick_spin_magnitude
        # would be; kick_spin stays an unsquashed 3D Normal for now (still
        # physically disabled at apply_nn_action.py, this is a scoped fix for
        # the missing-exploration bug only, not the fuller axis/magnitude
        # redesign discussed in the plan doc).
        self.kick_power_log_std = nn.Parameter(torch.full((1,), kick_power_log_std_init))
        # Live: one global log_std per coefficient (index 0 topspin, 1 sidespin).
        self.kick_spin_log_std = nn.Parameter(torch.full(
            (KICK_SPIN_LIVE_DIM if self.kick_spin_live else KICK_SPIN_LEGACY_DIM,), kick_spin_log_std_init))

    def forward(
        self,
        self_feat: torch.Tensor,        # (batch, self_dim)
        other_feat: torch.Tensor,       # (batch, MAX_OTHER_PLAYERS, self_dim)
        exists_mask: torch.Tensor,      # (batch, MAX_OTHER_PLAYERS)
        ball_feat: torch.Tensor,        # (batch, ball_dim)
        global_feat: torch.Tensor,      # (batch, global_dim)
        decision_heads: DecisionHeadsRaw,  # from DecisionNetwork.forward()
        self_ai_type: Optional[torch.Tensor] = None,   # (batch, AI_TYPE_ONE_HOT_DIM)
        other_ai_type: Optional[torch.Tensor] = None,  # (batch, MAX_OTHER_PLAYERS, AI_TYPE_ONE_HOT_DIM)
        value_only: bool = False,
    ) -> Union[ExecutionHeadsRaw, torch.Tensor]:
        """value_only=True (used when this instance is acting as a pure
        critic -- either PPOTrainer.value_net under separate_value_net, or
        this same execution_net called ONLY for its value head): skips
        projecting the 8 actor heads (move/kick direction, exec_move/
        sprint/kick/tackle_attempt logits, kick_power, kick_spin) --
        profiled at ~19% of this network's own forward cost, pure waste
        when nothing reads them -- and returns the value tensor (batch, 1)
        DIRECTLY instead of wrapping it in ExecutionHeadsRaw. This is a
        deliberately different return type (not ExecutionHeadsRaw with
        the other fields None/zeroed): a caller that wrongly expects the
        full dataclass fails immediately and loudly (AttributeError) on
        the very first call instead of silently reading a placeholder
        value for e.g. .kick_direction. Safe for ANY caller that only
        reads `.value` from a normal (value_only=False) call: value_input
        (below) is fully built before any of the 8 skipped heads are
        touched, so they have zero effect on the value output -- skipping
        them is a pure no-op on `.value`'s numerics, not an approximation.
        """
        dec_flat = flatten_decision_heads(decision_heads)

        # --- Reuse DecisionNetwork's already-computed physics features
        # (see decision_network.py's forward()) -- never call either frozen
        # physics encoder here, that would run it a second time per
        # observation. None when the feature is disabled (default). ---
        ball_feat_aug = ball_feat
        self_feat_aug = self_feat
        other_feat_aug = other_feat
        if decision_heads.ball_physics_full is not None:
            ball_feat_aug = torch.cat([ball_feat, decision_heads.ball_physics_full], dim=-1)
        if decision_heads.self_physics_full is not None:
            self_feat_aug = torch.cat([self_feat, decision_heads.self_physics_full], dim=-1)
            other_feat_aug = torch.cat([other_feat, decision_heads.other_physics_full], dim=-1)

        entity_ctx, self_embed_raw, other_embed_raw = self.entity_encoder(
            self_feat_aug, other_feat_aug, exists_mask, return_embeds=True,
            ball_feat=ball_feat_aug, global_feat=global_feat,
            extra_query_bias=self.decision_query_proj(dec_flat),
        )
        h = torch.cat([
            entity_ctx,
            self.self_mlp(self_feat_aug),
            self.ball_mlp(ball_feat_aug),
            self.global_mlp(global_feat),
            self.decision_mlp(dec_flat),
        ], dim=-1)
        h = self.trunk(h)

        batch_size = h.shape[0]
        self_ai_type, value_side = split_value_side(self_ai_type, batch_size, h)
        if self_ai_type is None:
            self_ai_type = torch.zeros(batch_size, AI_TYPE_ONE_HOT_DIM, device=h.device, dtype=h.dtype)
        if other_ai_type is None:
            other_ai_type = torch.zeros(
                batch_size, MAX_OTHER_PLAYERS, AI_TYPE_ONE_HOT_DIM, device=h.device, dtype=h.dtype
            )
        value_extra = self.value_ai_type_channel(
            self_ai_type, other_ai_type, exists_mask,
            self_embed=self_embed_raw.detach(), other_embed=other_embed_raw.detach(),
        )
        # NOT elapsed time: a flipped copy of the log-compressed time remaining
        # (it reads ~0.62 at the start of an episode). The true elapsed
        # fraction is value_side[:, 0] (critic-only, see schema.VALUE_SIDE_DIM).
        elapsed_norm = 1.0 - global_feat[:, 1:2]
        value_input = torch.cat([h, value_extra, value_side.to(h.dtype), elapsed_norm], dim=-1)

        if value_only:
            return self.value_head(value_input)

        eps = 1e-6
        raw_move = self.move_direction(h)
        raw_kick = self.kick_direction(h)
        if self.kick_modes > 0:
            m = self.kick_modes
            heads = ExecutionHeadsRaw(
                move_direction=raw_move / (raw_move.norm(dim=-1, keepdim=True) + eps),
                move_direction_unnormalized=raw_move,
                exec_move_logit=self.exec_move_logit(h),
                sprint_logit=self.sprint_logit(h),
                kick_logit=self.kick_logit(h),
                kick_direction=raw_kick, kick_direction_unnormalized=raw_kick,   # replaced by the routing
                kick_power=raw_kick[:, :1], kick_spin=raw_kick,
                tackle_attempt_logit=self.tackle_attempt_logit(h),
                value=self.value_head(value_input),
                kick_mode_logit=self.kick_mode_logit(h),
                kick_direction_modes=self.kick_direction_modes(h).view(batch_size, m, -1),
                kick_power_modes=self.kick_power_modes(h).view(batch_size, m, -1),
                kick_spin_modes=self.kick_spin_modes(h).view(batch_size, m, -1),
            )
            return route_kick_modes(heads, heads.kick_mode_logit.argmax(dim=-1), eps)

        return ExecutionHeadsRaw(
            move_direction=raw_move / (raw_move.norm(dim=-1, keepdim=True) + eps),
            move_direction_unnormalized=raw_move,
            exec_move_logit=self.exec_move_logit(h),
            sprint_logit=self.sprint_logit(h),
            kick_logit=self.kick_logit(h),
            kick_direction=raw_kick / (raw_kick.norm(dim=-1, keepdim=True) + eps),
            kick_direction_unnormalized=raw_kick,
            kick_power=self.kick_power(h),
            kick_spin=self.kick_spin(h),
            tackle_attempt_logit=self.tackle_attempt_logit(h),
            value=self.value_head(value_input),
        )

    def _build_kick_modes(self, trunk_hidden: int) -> None:
        m = self.kick_modes
        self.kick_mode_logit = nn.Linear(trunk_hidden, m)
        self.kick_direction_modes = nn.Linear(trunk_hidden, 3 * m)
        self.kick_power_modes = nn.Linear(trunk_hidden, m)
        self.kick_spin_modes = nn.Linear(trunk_hidden, self.kick_spin.out_features * m)
        nn.init.zeros_(self.kick_mode_logit.weight)
        nn.init.zeros_(self.kick_mode_logit.bias)
        self.copy_single_kick_into_modes()

    @torch.no_grad()
    def copy_single_kick_into_modes(self) -> None:
        """Every mode := the single kick head (direction, power, spin)."""
        m = self.kick_modes
        for single, modes in ((self.kick_direction, self.kick_direction_modes),
                              (self.kick_power, self.kick_power_modes),
                              (self.kick_spin, self.kick_spin_modes)):
            modes.weight.copy_(single.weight.repeat(m, 1))
            modes.bias.copy_(single.bias.repeat(m))

    @torch.no_grad()
    def kick_modes_are_copies(self) -> bool:
        """True when every mode still equals the single kick head (never trained)."""
        m = self.kick_modes
        return all(torch.equal(modes.weight, single.weight.repeat(m, 1)) and torch.equal(modes.bias, single.bias.repeat(m))
                   for single, modes in ((self.kick_direction, self.kick_direction_modes),
                                         (self.kick_power, self.kick_power_modes),
                                         (self.kick_spin, self.kick_spin_modes)))

    def drop_kick_modes(self) -> None:
        """Back to the single kick head (the specialists: each is a copy of
        the main network's single head and saves its state without modes).
        Refuses when the modes were trained: the single head would then not be
        the kick this network plays."""
        if self.kick_modes <= 0:
            return
        if not self.kick_modes_are_copies():
            raise RuntimeError("drop_kick_modes: the kick modes were trained; the single kick head is not this "
                               "network's kick (build specialists from a network without trained kick modes)")
        for name in ("kick_mode_logit", "kick_direction_modes", "kick_power_modes", "kick_spin_modes"):
            delattr(self, name)
        self.kick_modes = 0

    @classmethod
    def from_config(
        cls,
        trunk_hidden_override: Optional[int] = None,
        value_hidden_dim_override: Optional[int] = None,
        entity_embed_dim_override: Optional[int] = None,
        shared_entity_encoder: Optional[nn.Module] = None,
        shared_ball_mlp: Optional[nn.Module] = None,
        shared_global_mlp: Optional[nn.Module] = None,
    ) -> "ExecutionNetwork":
        """Build from ai_config.json.

        trunk_hidden_override: overrides trunk_hidden (used for value_net sizing).
        value_hidden_dim_override: overrides value_hidden_dim (the value_head's
            own hidden layer width, 0 = single linear layer -- see
            debug_value_network.py's --value-hidden-dim, added for capacity
            sweeps investigating whether the critic is underfit).
        entity_embed_dim_override: overrides entity_embed_dim for THIS
            network's own entity encoder only. Only meaningful when
            shared_entity_encoder is None (a shared encoder brings its own
            fixed embed dim) -- e.g. debug_value_network.py's value_net,
            which never shares an encoder with decision_net, so this is a
            free capacity knob there. ai/knowledge.md
            "Debugging" note for `debug_value_network.py`.
        shared_*: pass DecisionNetwork modules to share weights (see PPOTrainer.from_config).
        """
        from footballcoach.ai.config import load_ai_config
        full_cfg = load_ai_config()
        cfg = full_cfg["network"]
        ppo_cfg = full_cfg["ppo"]
        # exec_trunk_hidden: independent trunk capacity for execution network.
        # Falls back to trunk_hidden when absent or null.
        exec_trunk = cfg.get("exec_trunk_hidden") or cfg["trunk_hidden"]
        trunk = trunk_hidden_override if trunk_hidden_override is not None else exec_trunk
        value_hidden = (
            value_hidden_dim_override if value_hidden_dim_override is not None
            else cfg.get("value_hidden_dim", 0)
        )
        entity_embed = (
            entity_embed_dim_override if entity_embed_dim_override is not None
            else cfg["entity_embed_dim"]
        )
        # --- Sizing-only mirror of DecisionNetwork's physics-encoder widening
        # (ai/knowledge.md "Frozen physics-dynamics encoders"): this network
        # never loads either frozen encoder itself (see forward(), which reads
        # decision_heads.*_physics_full instead), but self_mlp/ball_mlp (when
        # not shared) and entity_encoder (when not shared) still need the same
        # widened input dims DecisionNetwork built, so peek each configured
        # checkpoint's output_dim without constructing a full feature block. ---
        from footballcoach.ai.physics_pretrain.live_encoder_features import (
            peek_ball_physics_output_dim, peek_player_physics_output_dim,
        )
        ball_ckpt = cfg.get("ball_physics_encoder_checkpoint")
        player_ckpt = cfg.get("player_physics_encoder_checkpoint")
        self_dim = PLAYER_FEATURE_DIM + (peek_player_physics_output_dim(player_ckpt) if player_ckpt else 0)
        ball_dim = BALL_FEATURE_DIM + (peek_ball_physics_output_dim(ball_ckpt) if ball_ckpt else 0)
        return cls(
            self_dim=self_dim,
            ball_dim=ball_dim,
            latent_dim=cfg["latent_dim"],
            entity_embed_dim=entity_embed,
            num_attention_heads=cfg["num_attention_heads"],
            self_mlp_hidden=cfg["self_mlp_hidden"],
            ball_mlp_hidden=cfg["ball_mlp_hidden"],
            global_mlp_hidden=cfg["global_mlp_hidden"],
            decision_mlp_hidden=cfg["decision_mlp_hidden"],
            trunk_hidden=trunk,
            dir_log_kappa_init=ppo_cfg.get("dir_log_kappa_init", 2.7),
            kick_dir_log_kappa_init=ppo_cfg.get("kick_dir_log_kappa_init", None),
            kick_dir_z_log_std_init=ppo_cfg.get("kick_dir_z_log_std_init", -1.15),
            kick_power_log_std_init=ppo_cfg.get("kick_power_log_std_init", 0.0),
            kick_spin_log_std_init=(
                ppo_cfg.get("kick_spin_live_log_std_init", -1.2) if ppo_cfg.get("kick_spin_live", False)
                else ppo_cfg.get("kick_spin_log_std_init", 0.0)
            ),
            kick_spin_live=bool(ppo_cfg.get("kick_spin_live", False)),
            kick_modes=int(ppo_cfg.get("kick_modes", 0) or 0),
            value_extra_hidden=cfg.get("value_extra_hidden", 16),
            value_hidden_dim=value_hidden,
            value_dropout=cfg.get("value_dropout", 0.0),
            inter_player_num_heads=cfg.get("inter_player_attn_heads", 0),
            shared_entity_encoder=shared_entity_encoder,
            shared_ball_mlp=shared_ball_mlp,
            shared_global_mlp=shared_global_mlp,
        )
