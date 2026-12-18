"""One specialist episode: a normal phase-2 trial played by the frozen main
network until an attacker on the ball reaches a decision and is taken over;
the arm's network then forces a kick (and, for passer / wildcard, directs the
teammate's run); the trial plays out to its normal end.

See agent_plans/kick_specialists_plan.md. Rewards are settled here from a
touch log (every Match._on_ball_touched call after the takeover) and the
trial's terminal outcome.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from footballcoach.ai.specialists import RUN_ARMS


@dataclass
class Touch:
    tick: int
    player_id: str
    kind: str


@dataclass
class Takeover:
    tick: int
    kicker_id: str
    runner_id: Optional[str]
    kick_count_before: int
    kicker_obs: dict                      # numpy obs dict (unbatched)
    runner_obs: Optional[dict]
    action: Optional[dict]                # the specialist's act() output (None for the main arm)
    run_until_tick: int = -1
    kick_tick: Optional[int] = None       # first tick with kicker.kick_count > kick_count_before


@dataclass
class EpisodeState:
    arm: str
    touches: list = field(default_factory=list)
    takeover: Optional[Takeover] = None
    eligible_decisions: int = 0


def _install_touch_log(match, state: EpisodeState) -> None:
    """Record every touch into ``state.touches`` (instance-level wrap of the
    match's single touch hook; the class method still runs)."""
    orig = match._on_ball_touched

    def hooked(player, kind):
        state.touches.append(Touch(match.tick_index, player.player_id, kind))
        return orig(player, kind)

    match._on_ball_touched = hooked


def shooter_event(state: EpisodeState, final_outcome: str, end_tick: int, attacking_team, match_players: dict,
                  dt_s: float, cfg: dict) -> str:
    """Classify what happened to the shooter's kick (agent_plans/kick_specialists_plan.md):
    goal / save / end_line / touchline / blocked / pass / self / none / no_kick."""
    tk = state.takeover
    if tk is None or tk.kick_tick is None:
        return "no_kick"
    resolve_ticks = int(round(float(cfg.get("resolve_max_s", 4.0)) / dt_s))
    goal_after_ticks = int(round(float(cfg.get("goal_after_deflection_s", 1.0)) / dt_s))
    window_end = tk.kick_tick + resolve_ticks
    after = [t for t in state.touches
             if t.tick >= tk.kick_tick and not (t.player_id == tk.kicker_id and t.kind == "kick" and t.tick == tk.kick_tick)]
    first = after[0] if after else None
    if first is not None and first.tick <= window_end:
        p = match_players[first.player_id]
        if p.team == attacking_team:
            return "self" if p.player_id == tk.kicker_id else "pass"
        later_touch = any(t.tick > first.tick for t in after[1:])
        if final_outcome == "goal" and not later_touch and end_tick - first.tick <= goal_after_ticks:
            return "goal"
        return "save" if p.is_goalkeeper else "blocked"
    if end_tick <= window_end:
        if final_outcome == "goal":
            return "goal"
        if final_outcome == "shot_off_target":
            return "end_line"
        if final_outcome == "attacker_out":
            return "touchline"
    return "none"


def shooter_reward(event: str, cfg: dict) -> float:
    return float(cfg["shooter"].get(event, 0.0))


def passer_reward(state: EpisodeState, final_outcome: str, cfg: dict) -> tuple[float, bool]:
    """(reward, teammate touched after the takeover)."""
    tk = state.takeover
    touched = tk is not None and tk.runner_id is not None and any(
        t.player_id == tk.runner_id and t.tick >= tk.tick for t in state.touches)
    if final_outcome != "goal":
        return 0.0, touched
    return (float(cfg["passer"]["goal_with_teammate"]) if touched else float(cfg["passer"]["goal_without_teammate"])), touched


def _obs_np(obs_dict) -> dict:
    return {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in obs_dict.items()}


def run_episode(env, main_sample_fn: Callable, policies: dict, choose_arm: Callable, cfg: dict, *,
                rng: random.Random, seed: Optional[int] = None, deterministic: bool = False) -> Optional[dict]:
    """Play one trial with a takeover. Returns a record, or None when the trial
    ended before any takeover (or the chosen arm needs a teammate and there is
    none -- choose_arm decides with the attacker count).

    ``choose_arm(n_attackers) -> arm``; ``policies``: arm -> SpecialistPolicy
    (no entry for "main"). ``rng`` draws the takeover decisions (seed it for
    paired evals); with ``seed`` the trial is built from it and the torch /
    env rngs are reseeded so every arm reaches the same takeover state."""
    import torch
    from footballcoach.ai.env.reward import terminal_outcome_reward
    from footballcoach.ai.obs.encoder import encode_observation

    env.controller_overrides = {"attacker": "neural"}
    env.sample_action_fn = main_sample_fn
    if seed is not None:
        torch.manual_seed(seed)
        # Rules AIs and the engine may draw from the global python / numpy
        # rngs: seed them too, or arms diverge before the takeover.
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        env.rng.seed(seed)
    env.reset(seed=seed)
    match = env._loop.match
    attackers = [pid for pid, role in env.episode_roles.items() if role == "attacker"]
    arm = choose_arm(len(attackers))
    if arm is None:
        return None
    state = EpisodeState(arm=arm)
    _install_touch_log(match, state)
    takeover_prob = float(cfg.get("takeover_prob", 0.3))
    attacking_team = env._attacking_team
    dt = match.dt_s

    def make_hook(pid: str):
        player = match.player_by_id(pid)

        def hook(gating) -> None:
            tk = state.takeover
            if tk is not None:
                if (pid == tk.runner_id and tk.action is not None and "run_direction" in tk.action
                        and match.tick_index < tk.run_until_tick and match.ball.possessed_by != pid):
                    d = tk.action["run_direction"]
                    gating.exec_move = True
                    gating.move_direction = np.asarray(d, dtype=np.float32)
                    gating.sprint = True
                    gating.kick_this_tick = False
                    gating.tackle_attempt = False
                return
            if match.ball.possessed_by != pid:
                return
            state.eligible_decisions += 1
            if rng.random() >= takeover_prob:
                return
            others = [a for a in attackers if a != pid]
            runner_id = others[0] if others else None
            kicker_obs_t = player.ai._pending_obs_dict
            runner_obs_t = None
            if runner_id is not None:
                runner = match.player_by_id(runner_id)
                runner_obs_t = encode_observation(
                    match=match, player_id=runner_id,
                    time_remaining_s=runner.ai._time_remaining_s(match),
                    attack_defence_smoothed=runner.ai.ema_smoothed,
                    rng=random.Random(rng.random()), phase=env.phase,
                    episode_length_s=env.max_episode_s,
                ).to_torch_dict()
            action = None
            if arm == "main_kick":
                # The main network's own kick heads (already sampled into
                # this gating), forced to fire now.
                gating.kick_this_tick = True
                gating.tackle_attempt = False
            elif arm != "main":
                pol = policies[arm]
                action = pol.act(kicker_obs_t, runner_obs_t if arm in RUN_ARMS else None,
                                 deterministic=deterministic)
                gating.kick_this_tick = True
                gating.kick_direction = action["kick_direction"]
                gating.kick_power_fraction = action["kick_power_fraction"]
                gating.kick_spin_coeffs = action["kick_spin_coeffs"]
                gating.tackle_attempt = False
            tk = Takeover(
                tick=match.tick_index, kicker_id=pid, runner_id=runner_id,
                kick_count_before=player.kick_count,
                kicker_obs=_obs_np(kicker_obs_t),
                runner_obs=_obs_np(runner_obs_t) if runner_obs_t is not None else None,
                action=action,
            )
            if action is not None and "run_direction" in action:
                tk.run_until_tick = match.tick_index + int(round(action["run_duration_s"] / dt))
                runner = match.player_by_id(runner_id)
                # Let his next tick be a decision so the run starts at once.
                runner.ai._ticks_since_decision = runner.ai.decision_interval_ticks
            state.takeover = tk

        return hook

    for pid in attackers:
        match.player_by_id(pid).ai.gating_override = make_hook(pid)

    done, info = False, None
    kicker = None
    while not done:
        _, _, done, info = env.step()
        tk = state.takeover
        if tk is not None and tk.kick_tick is None:
            kicker = kicker or match.player_by_id(tk.kicker_id)
            if kicker.kick_count > tk.kick_count_before:
                kick_ticks = [t.tick for t in state.touches if t.player_id == tk.kicker_id and t.kind == "kick"
                              and t.tick >= tk.tick]
                tk.kick_tick = kick_ticks[0] if kick_ticks else match.tick_index
    if state.takeover is None:
        return None
    final_match = env.last_terminal_match or match
    outcome = info.trial_outcome
    end_tick = final_match.tick_index
    true_reward = terminal_outcome_reward(env.reward_table, "attacker", outcome)[0]
    rec = {
        "arm": arm,
        "outcome": outcome,
        "goal": outcome == "goal",
        "true_reward": float(true_reward),
        "kicker_obs": state.takeover.kicker_obs,
        "runner_obs": state.takeover.runner_obs,
        "kicked": state.takeover.kick_tick is not None,
        "n_attackers": len(attackers),
        "takeover_s": state.takeover.tick * dt,
        "episode_tag": env.episode_tag,
    }
    players = {p.player_id: p for p in final_match.players}
    # Every arm is scored by every specialist's rule (comparable kick mixes);
    # "reward" is the arm's own training reward.
    ev = shooter_event(state, outcome, end_tick, attacking_team, players, dt, cfg)
    p_reward, touched = passer_reward(state, outcome, cfg["rewards"])
    rec["event"] = ev
    rec["shooter_reward"] = shooter_reward(ev, cfg["rewards"])
    rec["passer_reward"] = p_reward
    rec["teammate_touched"] = touched
    rec["reward"] = {"shooter": rec["shooter_reward"], "passer": p_reward}.get(arm, float(true_reward))
    if state.takeover.action is not None:
        a = state.takeover.action
        rec["action"] = {k: a[k] for k in ("kick_dir_raw", "kick_power_raw", "kick_spin_raw", "log_prob", "value",
                                           "outcome_value", "run_dir_raw", "run_duration_raw", "run_duration_s")
                         if k in a}
    return rec
