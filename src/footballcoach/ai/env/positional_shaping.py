"""Per-player positional shaping potentials (opt-in; reward.<phase>.shaping.player).

Scaffolding, not an objective (user, 2026-12-29): gentle terms that point
off-ball players at useful positions while the network learns to win the
terminal rewards, meant to be annealed to zero once the behaviour shows up.
Paid by RoleScenarioEnv as potential-based shaping, F = gamma * Phi(s') - Phi(s)
per decision with Phi = 0 at the end of the episode, so the sum over an
episode telescopes to -Phi(s0) and the optimal policy is unchanged (Ng et
al. 1999; for several learners, Devlin & Kudenko 2011: Nash equilibria are
preserved). What the terms change is only which way the gradient points while
learning.

Who is "in possession": the team of the player holding the ball, else the
team that last touched it (a pass in flight still belongs to the passer's
team), else nobody (all potentials 0). Goalkeepers get no potential.

In-possession team, every outfield player WITHOUT the ball:
  offside  -offside_per_m * huber(d_off, offside_huber_m), d_off = metres
           beyond the offside line (engine/offside.py, the single source),
           0 when onside.
  behind   -behind_per_m * huber(max(0, depth - behind_free_m), behind_huber_m),
           depth = metres behind the ball along the attacking direction. A
           free band: a short support position behind the ball is fine.
  crowd    -crowd_coef * ((crowd_radius_m - d) / crowd_radius_m)^2 for d < radius,
           d = distance to the nearest OUTFIELD opponent (the keeper is
           ignored, or every run at goal would be penalised).
Other team, every outfield player: a TEAM marking potential, shared equally.
  Per (defender, attacker) pair the cost is
      mark_per_m * huber(max(0, d - mark_free_m), mark_huber_m)
    + goalside_per_m * max(0, metres the attacker is nearer the defender's own
                              goal line than the defender is),
  d their distance (the ball carrier is an attacker like any other). The team
  potential is minus the cheapest one-to-one assignment of outfield defenders
  to outfield attackers (so two defenders never both "mark" the same man
  while the other is free), and each defender gets that total / n_defenders,
  split by term. A min over assignments is continuous in the positions, so
  the potential has no jumps when the best assignment flips (a per-defender
  "distance to MY assigned man" does jump there, seen in the field GIFs);
  the price is that a defender's reward also moves with his partner.

huber(x, delta) = x^2 / (2 delta) for x <= delta, else x - delta/2: quadratic
near zero (small slips cost little), then a constant slope of 1 per metre,
so *_per_m is the potential's slope far from the good zone.

Everything is multiplied by ``scale`` (the knob to anneal).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, fields
from typing import Optional

from footballcoach.engine.offside import attacking_direction_sign, offside_line_distance

TERMS = ("offside", "behind", "crowd", "mark", "goalside")


@dataclass(frozen=True)
class PositionalShapingConfig:
    scale: float = 1.0
    gamma: float = 0.99
    offside_per_m: float = 0.0
    offside_huber_m: float = 2.0
    behind_per_m: float = 0.0
    behind_free_m: float = 8.0
    behind_huber_m: float = 5.0
    crowd_coef: float = 0.0
    crowd_radius_m: float = 4.0
    mark_per_m: float = 0.0
    mark_free_m: float = 2.0
    mark_huber_m: float = 5.0
    goalside_per_m: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "PositionalShapingConfig":
        known = {f.name for f in fields(cls)}
        unknown = {k for k in d if not k.startswith("_")} - known
        if unknown:
            raise ValueError(f"shaping.player: unknown key(s) {sorted(unknown)}; known: {sorted(known)}")
        cfg = cls(**{k: float(v) for k, v in d.items() if k in known})
        for name in ("offside_huber_m", "behind_huber_m", "mark_huber_m", "crowd_radius_m"):
            if getattr(cfg, name) <= 0:
                raise ValueError(f"shaping.player.{name} must be > 0")
        return cfg

    @property
    def enabled(self) -> bool:
        return self.scale != 0.0 and any(
            getattr(self, k) != 0.0
            for k in ("offside_per_m", "behind_per_m", "crowd_coef", "mark_per_m", "goalside_per_m"))


def huber(x: float, delta: float) -> float:
    """x^2/(2 delta) for 0 <= x <= delta, x - delta/2 beyond (x >= 0)."""
    x = max(0.0, x)
    return x * x / (2.0 * delta) if x <= delta else x - 0.5 * delta


def possession_team(match):
    """The team in possession for shaping: the holder's, else the last toucher's, else None."""
    holder = match.player_by_id_or_none(match.ball.possessed_by)
    if holder is None:
        holder = match.player_by_id_or_none(match.ball.last_touched_by_player_id)
    return None if holder is None else holder.team


def _pair_cost(d, a, cfg: PositionalShapingConfig) -> tuple[float, float]:
    """(mark, goalside) cost of defender ``d`` marking attacker ``a`` (>= 0, unscaled)."""
    mark = goalside = 0.0
    if cfg.mark_per_m:
        dist = d.position.xy().distance_to(a.position.xy())
        mark = cfg.mark_per_m * huber(dist - cfg.mark_free_m, cfg.mark_huber_m)
    if cfg.goalside_per_m:
        # The defender's own goal is behind him: his attacking direction points away from it.
        sgn = attacking_direction_sign(d.team)
        goalside = cfg.goalside_per_m * max(0.0, sgn * (d.position.x - a.position.x))
    return mark, goalside


def team_marking_cost(defenders: list, attackers: list, cfg: PositionalShapingConfig) -> tuple[float, float]:
    """(mark, goalside) of the cheapest assignment of defenders to attackers,
    one-to-one (brute force; teams here have <= 3 outfield players). More
    defenders than attackers: the extras are matched too (any attacker, with
    repeats). Continuous in every position (a min of continuous functions)."""
    if not defenders or not attackers:
        return 0.0, 0.0
    cost = {(d.player_id, a.player_id): _pair_cost(d, a, cfg) for d in defenders for a in attackers}
    if len(defenders) <= len(attackers):
        choices = (zip(defenders, ats) for ats in itertools.permutations(attackers, len(defenders)))
    else:
        choices = (zip(defenders, ats) for ats in itertools.product(attackers, repeat=len(defenders)))
    best = min((tuple(cost[(d.player_id, a.player_id)] for d, a in pairs) for pairs in choices),
               key=lambda cs: sum(m + g for m, g in cs))
    return sum(m for m, _ in best), sum(g for _, g in best)


def player_potentials(match, cfg: PositionalShapingConfig) -> dict[str, dict[str, float]]:
    """player_id -> {term: potential (scaled, <= 0)} for every outfield player
    (goalkeepers and an unowned ball: no entries / zeros). The total of a
    player's potential is the sum of his dict's values."""
    out: dict[str, dict[str, float]] = {}
    team = possession_team(match)
    outfield = [p for p in match.players if not p.is_goalkeeper]
    for p in outfield:
        out[p.player_id] = {t: 0.0 for t in TERMS}
    if team is None:
        return out
    s = cfg.scale
    att = [p for p in outfield if p.team == team]
    dfn = [p for p in outfield if p.team != team]
    ball = match.ball
    for p in att:
        if p.player_id == ball.possessed_by:
            continue
        terms = out[p.player_id]
        if cfg.offside_per_m:
            d_off = offside_line_distance(p, match.players, ball.position.x, match.pitch.half_length)
            terms["offside"] = -s * cfg.offside_per_m * huber(d_off, cfg.offside_huber_m)
        if cfg.behind_per_m:
            sgn = attacking_direction_sign(p.team)
            depth = sgn * (ball.position.x - p.position.x)
            terms["behind"] = -s * cfg.behind_per_m * huber(depth - cfg.behind_free_m, cfg.behind_huber_m)
        if cfg.crowd_coef and dfn:
            d = min(p.position.xy().distance_to(q.position.xy()) for q in dfn)
            if d < cfg.crowd_radius_m:
                terms["crowd"] = -s * cfg.crowd_coef * ((cfg.crowd_radius_m - d) / cfg.crowd_radius_m) ** 2
    if (cfg.mark_per_m or cfg.goalside_per_m) and dfn and att:
        mark, goalside = team_marking_cost(dfn, att, cfg)
        for p in dfn:
            out[p.player_id]["mark"] = -s * mark / len(dfn)
            out[p.player_id]["goalside"] = -s * goalside / len(dfn)
    return out


def player_shaping_config(reward_cfg: dict, ppo_cfg: dict) -> Optional[PositionalShapingConfig]:
    """reward.<phase>.shaping.player as a config (gamma from ppo.gamma unless
    given), or None when absent or every coefficient is 0."""
    d = (reward_cfg.get("shaping") or {}).get("player")
    if not d:
        return None
    cfg = PositionalShapingConfig.from_dict({"gamma": float(ppo_cfg.get("gamma", 0.99)), **d})
    return cfg if cfg.enabled else None
