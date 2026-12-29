"""Factory functions for building training environments and BC label functions.

Single source of truth for all phase → ScenarioEnv mappings. Used by both
the training script (train.py) and the demonstration recorder
(record_demonstrations.py), so there is no duplication between them.

A role-based phase (CurriculumPhase.roles non-empty: phase 2 onward) needs no
code here: build_role_env reads its scenario, controllers, reward table and
outcome vocabulary from the phase definition and ai_config.json. A new
outcome vocabulary is one OUTCOME_KINDS entry.
"""
from __future__ import annotations

from typing import Callable, Optional

from footballcoach.ai.curriculum.phases import CurriculumPhase


def is_buildable(phase: CurriculumPhase) -> bool:
    """Whether build_env can build *phase* (the others are stubs)."""
    return phase.is_role_based or phase.phase_id == 1


def build_env(phase: CurriculumPhase):
    """Build the training env for *phase*: phase 1's ScenarioEnv, or a
    RoleScenarioEnv for any role-based phase."""
    if phase.is_role_based:
        return build_role_env(phase)
    if phase.phase_id == 1:
        return _build_phase1_env(phase)
    raise NotImplementedError(f"Phase {phase.phase_id} not yet implemented")


def ui_task_phase(scenario_key: Optional[str]) -> Optional[int]:
    """The task phase a neural player in the UI's *scenario_key* scenario
    encodes: that of the first buildable curriculum phase played in that
    scenario, as in training. None for scenarios no trained phase uses (their
    task-id weights never trained)."""
    from footballcoach.ai.curriculum.phases import ALL_PHASES
    phase = next((p for p in ALL_PHASES if p.scenario_key == scenario_key and is_buildable(p)), None)
    return phase.phase_id if phase is not None else None


def _attack_defence_outcomes():
    from footballcoach.ai.env.outcome import (
        ATTACK_DEFENCE_OUTCOME_KEYS,
        ATTACK_DEFENCE_TERMINAL_RAW_OUTCOMES,
        classify_attack_defence_outcome,
    )
    return ATTACK_DEFENCE_OUTCOME_KEYS, classify_attack_defence_outcome, ATTACK_DEFENCE_TERMINAL_RAW_OUTCOMES


def _playout_outcomes():
    from footballcoach.ai.env.outcome import (
        PLAYOUT_OUTCOME_KEYS,
        PLAYOUT_TERMINAL_RAW_OUTCOMES,
        classify_playout_outcome,
    )
    return PLAYOUT_OUTCOME_KEYS, classify_playout_outcome, PLAYOUT_TERMINAL_RAW_OUTCOMES


# outcome_kind -> () -> (outcome keys incl. "timeout", classifier, raw outcomes that end a trial)
OUTCOME_KINDS: dict[str, Callable] = {
    "attack_defence": _attack_defence_outcomes,
    "playout": _playout_outcomes,
}


def team_reward_table(phase: CurriculumPhase, team_terminal: dict) -> dict:
    """role -> outcome -> reward for a zero-sum team phase: ``team_terminal``
    (outcome -> the ATTACKING team's reward) for every role in
    ``phase.attack_roles``, its negative for every other role."""
    roles = set(phase.roles.values())
    missing = phase.attack_roles - roles
    if missing:
        raise ValueError(f"{phase.name}: attack_roles {sorted(missing)} are not roles of the phase")
    return {role: {k: (float(v) if role in phase.attack_roles else -float(v)) for k, v in team_terminal.items()}
            for role in roles}


def phase_reward_table(phase: CurriculumPhase, reward_cfg: dict) -> dict:
    """The phase's role -> outcome -> reward table from its ``reward`` config
    section: ``terminal`` (per role, as written) or ``team_terminal`` (one
    zero-sum team table, team_reward_table). Exactly one of the two."""
    has_role, has_team = "terminal" in reward_cfg, "team_terminal" in reward_cfg
    if has_role == has_team:
        raise ValueError(f"{phase.name}: reward.{phase.config_key} needs exactly one of 'terminal' / 'team_terminal'")
    return team_reward_table(phase, reward_cfg["team_terminal"]) if has_team else reward_cfg["terminal"]


def team_shaping_config(reward_cfg: dict, ppo_cfg: dict) -> Optional[dict]:
    """reward.<phase>.shaping.team (RoleScenarioEnv team_shaping), with the
    potential's gamma taken from ppo.gamma unless given. None when absent."""
    team = ((reward_cfg.get("shaping") or {}).get("team") or None)
    if not team:
        return None
    return {"gamma": float(ppo_cfg.get("gamma", 0.99)), **team}


def outcome_keys_for_tag(episode_tag: str) -> tuple[str, ...]:
    """The outcome vocabulary of the role-based phase an episode tag names
    (tags look like "phase2_1v2[attacker=neural,...]"); () if unknown."""
    from footballcoach.ai.curriculum.phases import ALL_PHASES
    name = episode_tag.split("[", 1)[0]
    for phase in ALL_PHASES:
        if phase.name == name and phase.outcome_kind in OUTCOME_KINDS:
            return tuple(OUTCOME_KINDS[phase.outcome_kind]()[0])
    return ()


def build_role_env(phase: CurriculumPhase, *, controller_weights: Optional[dict] = None):
    """RoleScenarioEnv for a role-based *phase*: scenario from
    ``phase.scenario_key`` (ui/scenarios.py SCENARIOS), env settings from
    ``ai_config.json curriculum[phase.config_key]``, the terminal reward table
    from ``reward[phase.config_key].terminal``. ``controller_weights``
    replaces the configured per-role weights (e.g. for a playthrough)."""
    from footballcoach.ai.config import load_ai_config
    from footballcoach.ai.env.positional_shaping import player_shaping_config
    from footballcoach.ai.env.role_env import RoleScenarioEnv
    from footballcoach.ui.scenarios import SCENARIOS

    if not phase.is_role_based:
        raise ValueError(f"{phase.name} is not a role-based phase")
    if phase.outcome_kind not in OUTCOME_KINDS:
        raise ValueError(f"{phase.name}: unknown outcome_kind {phase.outcome_kind!r}; known: {sorted(OUTCOME_KINDS)}")
    by_key = {d.key: d for d in SCENARIOS}
    if phase.scenario_key not in by_key:
        raise ValueError(f"{phase.name}: no scenario {phase.scenario_key!r} in ui/scenarios.py SCENARIOS")
    cfg = load_ai_config()
    env_cfg = cfg["curriculum"][phase.config_key]
    outcome_keys, classify, terminal_raw = OUTCOME_KINDS[phase.outcome_kind]()
    return RoleScenarioEnv(
        definition=by_key[phase.scenario_key],
        roles=phase.roles,
        controller_weights=controller_weights if controller_weights is not None else env_cfg["controllers"],
        reward_table=phase_reward_table(phase, cfg["reward"][phase.config_key]),
        attack_roles=phase.attack_roles,
        team_shaping=team_shaping_config(cfg["reward"][phase.config_key], cfg.get("ppo", {})),
        player_shaping=player_shaping_config(cfg["reward"][phase.config_key], cfg.get("ppo", {})),
        outcome_keys=outcome_keys,
        classify_outcome=classify,
        terminal_raw_outcomes=terminal_raw,
        phase=phase.phase_id,
        phase_name=phase.name,
        optional_roles=phase.optional_roles,
        optional_players=phase.optional_players,
        controller_weights_2v2=(None if controller_weights is not None else env_cfg.get("controllers_2v2")),
        # Scenario build kwargs from the phase's config (e.g. phase 2's
        # attribute_tiers / stamina_range: per-episode player variety).
        # (ScenarioEnv collects these as **scenario_kwargs and forwards them to the build.)
        **dict(env_cfg.get("scenario_kwargs") or {}),
        **phase.env_kwargs,
    )


def bc_label_fn_for_phase(phase_id: int) -> Optional[Callable]:
    """Return the ``(env, player_id=None) -> BCLabel`` rules-based BC label
    function for *phase_id*, or None.

    For callers that already have an ``env`` and want a label for its
    CURRENT state, synchronously, at the point they call this (e.g.
    record_demonstrations.py's recording loop, always called either before
    that decision interval's own env.step() or from inside an on_kick/
    on_tackle callback -- both points where "current state" and "the state
    the observation was captured from" are the same instant; also
    BCPretrainer._pretrain_online(), which similarly labels BEFORE stepping
    the env). See bc_label_fn_for_phase_player() for the OTHER calling
    convention, needed by any caller that can't guarantee that -- notably
    on-policy PPO/DAgger rollout collection, where the label must be
    computed synchronously inside NeuralPlayerAI.act() instead (see that
    function's own bc_label_fn parameter).
    """
    if phase_id == 1:
        from footballcoach.ai.ppo.bc import phase1_labels
        return phase1_labels
    return None


def bc_label_fn_for_phase_player(phase_id: int) -> Optional[Callable]:
    """Return the ``(player, match) -> BCLabel`` rules-based BC label
    function for *phase_id*, or None.

    This is the convention ``NeuralPlayerAI``/``ScenarioEnv.bc_label_fn``
    need (see ``NeuralPlayerAI.bc_label_fn``'s own docstring): the label
    must be computed SYNCHRONOUSLY inside ``NeuralPlayerAI.act()``, at the
    exact same instant the observation is encoded -- before
    ``Match._apply_movement()`` advances the player for that tick -- or it
    describes a state one physics tick later than the observation it's
    paired with (see ``phase1_labels_for_player()``'s "CRITICAL --
    CALLER-SIDE TIMING" docstring section for the full story). Used by
    on-policy PPO training (``PPOTrainer.train()``/``rollout_worker.py``)
    and DAgger (``ai/ppo/dagger.py``) -- never call this AFTER an
    ``env.step()`` has already returned and expect it to describe the
    observation THAT step produced; it won't.
    """
    if phase_id == 1:
        from footballcoach.ai.ppo.bc import phase1_labels_for_player
        return phase1_labels_for_player
    return None


# ---------------------------------------------------------------------------
# Per-phase builders (private)
# ---------------------------------------------------------------------------

def opponent_type_probs(
    rules_ratio: float, immobile_ratio: float, neural_ratio: float,
) -> tuple[float, float]:
    """Convert the three curriculum ratios (``ai_config.json``'s
    ``phase1_opponent_{rules,immobile,neural}_ratio``) into the
    ``(opponent_rules_prob, opponent_immobile_prob)`` pair
    ``build_1v1_scenario`` actually takes -- the neural probability is
    whatever's left over (``1 - rules_prob - immobile_prob``), matching
    ``build_1v1_scenario``'s own roll (see its docstring: "the remainder
    becomes neural").

    Extracted from ``_build_phase1_env`` as its own pure function
    specifically so this arithmetic -- the thing that turns e.g. a
    ``1 : 0 : 3`` config ratio into "75% of phase-1 training is self-play"
    -- can be unit-tested directly. Every existing self-play test
    deliberately bypasses ``_build_phase1_env``/``load_ai_config()``
    entirely (pytest-xdist workers share the config file, so mutating it
    mid-run is unsafe), which meant this exact conversion had never been
    exercised by anything. This file has already shipped one silent
    "config value has zero effect on real training" bug before (see the
    ``ball_max_speed_mps`` comment below) -- not a hypothetical risk.

    Falls back to ``(0.0, 1.0)`` (always immobile) when all three ratios
    sum to <= 0, matching ``phase1_opponent_immobile_ratio``'s own config
    default of ``1.0``.
    """
    total = rules_ratio + immobile_ratio + neural_ratio
    if total <= 0:
        return 0.0, 1.0
    return rules_ratio / total, immobile_ratio / total


def _build_phase1_env(phase: CurriculumPhase):
    import functools
    from footballcoach.ai.env.scenario_env import ScenarioEnv
    from footballcoach.ui.scenarios import (
        build_1v1_scenario,
        phase1_training_on_tick,
        ScenarioDefinition,
    )

    from footballcoach.ai.config import load_ai_config
    _curriculum_cfg = load_ai_config().get("curriculum", {})
    _rules_ratio = float(_curriculum_cfg.get("phase1_opponent_rules_ratio", 0.0))
    _immobile_ratio = float(_curriculum_cfg.get("phase1_opponent_immobile_ratio", 1.0))
    _neural_ratio = float(_curriculum_cfg.get("phase1_opponent_neural_ratio", 0.0))
    _rules_prob, _immobile_prob = opponent_type_probs(_rules_ratio, _immobile_ratio, _neural_ratio)
    defn = ScenarioDefinition(
        key="phase1_1v1",
        label="Phase 1: 1v1 Get Possession",
        description="1v1 scenario for curriculum phase 1",
        build=functools.partial(
            build_1v1_scenario,
            # ball_max_speed_mps deliberately NOT passed here (was hardcoded
            # to 10.0 until 2026-09-03) -- omitting it lets build_1v1_scenario
            # fall back to its own config-driven default
            # (ai_config.json["phase1_scenario"]["ball_max_speed_mps"]),
            # matching every other scenario param in this call. The hardcoded
            # literal meant this config value had zero effect on real
            # training regardless of what it was set to; found while
            # debugging why debug_rulesai_score.py's outcomes looked
            # suspiciously clean.
            opponent_rules_prob=_rules_prob,
            opponent_immobile_prob=_immobile_prob,
        ),
        on_tick=phase1_training_on_tick,
    )
    return ScenarioEnv(
        definition=defn,
        trainee_player_id="trainee",
        phase=1,
        secondary_player_ids=["opponent"],
        **phase.env_kwargs,
    )
