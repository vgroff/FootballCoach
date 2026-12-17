"""Per-phase, per-role BC: which rows get BC from which schedule.

A role-based phase switches BC on for a role in ai_config
``curriculum.<phase config_key>.bc``::

    "bc": {
      "attacker":   {"kick": {"coeff_start": 0.5, "coeff_end": 0.0, "anneal_fraction": 0.3}},
      "goalkeeper": {"other": {...}, "kick": {...}, "tackle": {...}}
    }

Groups are bc_loss_from_tensor's split: "kick" (kick_this_tick / direction /
power / spin), "tackle" (tackle_attempt) and "other" (everything else:
decision heads, movement, region). The kick group's parts can also be set on
their own, overriding "kick" for that part: "kick_gate" (kick_this_tick),
"kick_power" and "kick_aim" (direction + spin) -- e.g. teach how to kick
before when (the gate moves behaviour long before power does). A group left
out has coefficient 0 for that role. Each schedule anneals linearly from coeff_start to coeff_end over
the first anneal_fraction of training, exactly like the global bc.aux_coeff_*
schedules; an optional hold_fraction (default 0) keeps it at coeff_start until
then, the anneal running from hold_fraction to anneal_fraction instead
(fractions of the run's total steps). An optional "pass_rows_only": true
(default false) applies that schedule only to rows whose label is a pass
(pass_ > 0, the pass teacher's rows, ai/bc/role_experts.PassModelExpert); on
every other row of the source that column's coefficient is 0. The phase-2
attacker source also holds the 1v2 trials' rows, labelled by the plain rules
AI (its shots and dribbles); a kick BC meant to keep passes alive pulled the
network toward the rules AI's shot timing there too and cost goals
(agent_plans/passing_2v2.md part 13). Default: no "bc" entry = no labels, no BC.

Every training row carries a BC SOURCE id: 0 for every row the global
schedules govern (phase 1, and any role without BC), i for the i-th
configured (phase, role). The PPO update gathers each row's three group
coefficients by its source (coeff_table), so a phase-2 attacker's kick BC
never touches a phase-1 row, nor the reverse. Labels for a configured role are
made by that role's own rules AI (ai/bc/role_experts.RulesExpert), for every
neural player in it, trainee or secondary.

The ids are a pure function of the config (sorted), so rollout workers and
the trainer agree on them without passing anything.
"""
from __future__ import annotations

from typing import Optional

GROUPS: tuple[str, ...] = ("other", "kick", "tackle", "kick_gate", "kick_power", "kick_aim")
_KICK_PARTS = ("kick_gate", "kick_power", "kick_aim")
_SCHEDULE_KEYS = {"coeff_start", "coeff_end", "anneal_fraction"}
_OPTIONAL_SCHEDULE_KEYS = {"hold_fraction", "pass_rows_only"}


def _phase_bc_config(phase) -> dict:
    from footballcoach.ai.config import load_ai_config
    if not phase.is_role_based:
        return {}
    cfg = load_ai_config().get("curriculum", {}).get(phase.config_key, {}).get("bc") or {}
    roles = set(phase.roles.values())
    for role, groups in cfg.items():
        if role.startswith("_"):
            continue
        if role not in roles:
            raise ValueError(f"{phase.name}: BC configured for unknown role {role!r} (roles: {sorted(roles)})")
        for group, sched in groups.items():
            if group.startswith("_"):
                continue
            if group not in GROUPS:
                raise ValueError(f"{phase.name}/{role}: unknown BC group {group!r} (groups: {GROUPS})")
            missing = _SCHEDULE_KEYS - set(sched)
            if missing:
                raise ValueError(f"{phase.name}/{role}/{group}: schedule needs {sorted(missing)}")
            unknown = set(sched) - _SCHEDULE_KEYS - _OPTIONAL_SCHEDULE_KEYS
            if unknown:
                raise ValueError(f"{phase.name}/{role}/{group}: unknown schedule key(s) {sorted(unknown)}")
            if not 0.0 <= float(sched.get("hold_fraction", 0.0)) <= float(sched["anneal_fraction"]):
                raise ValueError(f"{phase.name}/{role}/{group}: hold_fraction must be in [0, anneal_fraction]")
    return {r: {g: s for g, s in gs.items() if not g.startswith("_")}
            for r, gs in cfg.items() if not r.startswith("_") and gs}


def bc_roles(phase) -> dict[str, dict]:
    """role -> {group: schedule} for a role-based phase's BC-enabled roles."""
    return _phase_bc_config(phase)


def sources() -> list[tuple[int, str]]:
    """[(phase_id, role), ...] in id order (id = index + 1)."""
    from footballcoach.ai.curriculum.phases import ALL_PHASES
    out = []
    for phase in ALL_PHASES:
        if phase.is_role_based:
            out += [(phase.phase_id, role) for role in sorted(_phase_bc_config(phase))]
    return out


def source_id(phase_id: int, role: str) -> int:
    """The BC source id of (phase, role), 0 if it has no BC configured."""
    try:
        return sources().index((phase_id, role)) + 1
    except ValueError:
        return 0


def _anneal(sched: dict, progress: float) -> float:
    start, end, frac = float(sched["coeff_start"]), float(sched["coeff_end"]), float(sched["anneal_fraction"])
    hold = float(sched.get("hold_fraction", 0.0))
    if progress < hold:
        return start
    if frac <= hold:
        return end
    t = min((progress - hold) / (frac - hold), 1.0)
    return start + (end - start) * t


def _column_schedule(groups: dict, column: str) -> Optional[dict]:
    if column in groups:
        return groups[column]
    if column in _KICK_PARTS and "kick" in groups:
        return groups["kick"]
    return None


def _column_coeff(groups: dict, column: str, progress: float) -> float:
    sched = _column_schedule(groups, column)
    return 0.0 if sched is None else _anneal(sched, progress)


def coeff_table(progress: float, global_coeffs: tuple[float, float, float]):
    """(n_sources + 1, len(GROUP_ROW_COLUMNS)) tensor of per-column
    coefficients (other, kick_gate, kick_power, kick_aim, tackle) at this
    training progress: row 0 = the global (other, kick, tackle) schedules as
    given (kick on all three kick parts), row i = the i-th configured
    (phase, role)."""
    import torch

    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.bc import GROUP_ROW_COLUMNS
    other, kick, tackle = global_coeffs
    rows = [[other, kick, kick, kick, tackle]]
    for phase_id, role in sources():
        groups = _phase_bc_config(PHASES_BY_ID[phase_id])[role]
        rows.append([_column_coeff(groups, c, progress) for c in GROUP_ROW_COLUMNS])
    return torch.tensor(rows, dtype=torch.float32)


def pass_rows_only_table():
    """(n_sources + 1, len(GROUP_ROW_COLUMNS)) bool tensor, coeff_table's
    layout: True where that column's schedule has "pass_rows_only" (row 0,
    the global schedules, never)."""
    import torch

    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.bc import GROUP_ROW_COLUMNS
    rows = [[False] * len(GROUP_ROW_COLUMNS)]
    for phase_id, role in sources():
        groups = _phase_bc_config(PHASES_BY_ID[phase_id])[role]
        rows.append([bool((_column_schedule(groups, c) or {}).get("pass_rows_only", False))
                     for c in GROUP_ROW_COLUMNS])
    return torch.tensor(rows, dtype=torch.bool)


def row_coeffs(table, pass_only, src, labels):
    """Each row's per-column BC coefficients: table[src], zeroed where its
    source's column is pass_rows_only and the row's label is not a pass
    (labels[:, bc._I_PASS] <= 0). pass_only None = no such column."""
    import torch

    from footballcoach.ai.ppo.bc import _I_PASS
    coeffs = table[src]
    if pass_only is None or not bool(pass_only.any()):
        return coeffs
    off = pass_only[src] & (labels[:, _I_PASS] <= 0.0).unsqueeze(1)
    return torch.where(off, torch.zeros_like(coeffs), coeffs)


def describe(source: int) -> Optional[str]:
    """'phase2_1v2/attacker' for a source id (None for 0)."""
    if source == 0:
        return None
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    phase_id, role = sources()[source - 1]
    return f"{PHASES_BY_ID[phase_id].name}/{role}"
