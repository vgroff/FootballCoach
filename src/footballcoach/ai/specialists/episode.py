"""One specialist episode: a normal phase-2 trial played by the frozen main
network until an attacker on the ball reaches a decision and is taken over;
the arm's network then forces a kick (and, for passer / wildcard, directs the
teammate's run); the trial plays out to its normal end.

See agent_plans/kick_specialists_plan.md. Rewards are settled here from a
touch log (every Match._on_ball_touched call after the takeover) and the
trial's terminal outcome.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from footballcoach.ai.specialists import RUN_ARMS, SPECIALISTS


@dataclass
class Touch:
    tick: int
    player_id: str
    kind: str
    ball_xy: Optional[tuple] = None       # ball (x, y) at the touch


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
    # The frozen main critic's value for the kicker at the takeover decision,
    # and for the runner at his first decision after touching the ball (pass
    # shaping: the value gain of the pass).
    kicker_value: Optional[float] = None
    recv_decision_tick: Optional[int] = None
    recv_value: Optional[float] = None
    # Ball (x, y) at the takeover and the centre of the goal being attacked
    # (pass shaping: progress toward goal).
    kick_xy: Optional[tuple] = None
    goal_xy: Optional[tuple] = None
    runner_offside_m: Optional[float] = None   # teammate's distance beyond the offside line at the takeover (> 0 offside)


@dataclass
class EpisodeState:
    arm: str
    touches: list = field(default_factory=list)
    takeover: Optional[Takeover] = None
    eligible_decisions: int = 0
    offside_skips: int = 0                # decisions skipped: teammate in an offside position
    selected: Optional[str] = None        # arm "selector": the specialist it picked
    selector_scores: Optional[dict] = None


def _install_touch_log(match, state: EpisodeState) -> None:
    """Record every touch into ``state.touches`` (instance-level wrap of the
    match's single touch hook; the class method still runs)."""
    orig = match._on_ball_touched

    def hooked(player, kind):
        b = match.ball.position
        state.touches.append(Touch(match.tick_index, player.player_id, kind, (float(b.x), float(b.y))))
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


def end_line_miss_m(ball_position, pitch) -> float:
    """How far a ball that went over the end line missed the goal frame: the
    distance from the frame (outside a post and / or over the bar) where it
    crossed. Read from the ball at the trial's last tick, which ends on the
    tick the whole ball is over the line (so within one tick of the crossing)."""
    dy = max(0.0, abs(float(ball_position.y)) - pitch.goal_width_m / 2.0)
    dz = max(0.0, float(ball_position.z) - pitch.goal_height_m)
    return math.hypot(dy, dz)


def shooter_reward(event: str, cfg: dict, miss_m: Optional[float] = None) -> float:
    """The event's reward, plus for an end-line miss a near-miss bonus that
    falls linearly from near_miss_max at the frame to 0 at near_miss_m
    (user 2026-12-19: just missing should pay well above a save)."""
    s = cfg["shooter"]
    r = float(s.get(event, 0.0))
    if event == "end_line" and miss_m is not None:
        scale = float(s.get("near_miss_m", 2.0))
        r += float(s.get("near_miss_max", 0.0)) * max(0.0, 1.0 - miss_m / scale)
    return r


# Shooter-rule event -> the passer's pass result.
_PASS_RESULT = {"pass": "completed", "blocked": "intercepted", "save": "intercepted", "end_line": "out",
                "touchline": "out", "self": "self", "none": "none", "no_kick": "none", "goal": "direct_goal"}


def pass_result(state: EpisodeState, event: str, final_outcome: str, end_tick: int) -> str:
    """completed / offside / intercepted / out / self / none / direct_goal: what
    happened to the kick as a pass. A first touch by the teammate that is
    called offside (the trial ends on that touch) is "offside"; a "pass" to
    anyone but the runner (the own keeper) is "none"."""
    res = _PASS_RESULT.get(event, "none")
    tk = state.takeover
    if res == "completed":
        first = next((t for t in state.touches if t.tick >= tk.kick_tick and t.player_id != tk.kicker_id), None)
        if first is None or first.player_id != tk.runner_id:
            return "none"
        if final_outcome == "offside" and end_tick - first.tick <= 2:
            return "offside"
    return res


def passer_reward(state: EpisodeState, event: str, final_outcome: str, end_tick: int, cfg: dict) -> tuple[float, dict]:
    """The passer's shaped reward and its parts (config specialists.rewards.passer;
    user 2026-12-18: a completed pass must beat a failed one even without a goal,
    and the best pass should be found fast).

    - pass result: completed > (none / self) > out > intercepted / offside;
    - completed: plus value_gain_coef * (main critic for the teammate at his
      first decision after the reception - main critic for the kicker at the
      takeover), clipped to +-value_gain_clip: a pass into a better position
      (by the frozen main network's own estimate of the attack's outcome) pays
      more. Untested shaping; the critic's R2 is ~0.75;
    - completed: plus progress_coef * clip(metres the ball gained toward the
      goal centre between the takeover and the teammate's first touch /
      progress_scale_m, progress_min, 1) (user 2026-12-19: passes that move
      the ball toward goal / reach the teammate closer to goal). Equivalent
      to rewarding the reception's closeness to goal up to a state-only
      term, which the value baseline absorbs;
    - a goal after the teammate touched the ball pays goal_with_teammate on
      top; a goal without his touch goal_without_teammate.
    """
    p = cfg["passer"]
    tk = state.takeover
    touched = tk is not None and tk.runner_id is not None and any(
        t.player_id == tk.runner_id and t.tick >= tk.tick for t in state.touches)
    res = pass_result(state, event, final_outcome, end_tick) if tk is not None else "none"
    parts = {"result": res, "touched": touched, "pass": float(p.get(res, 0.0)), "value_gain": 0.0, "goal": 0.0,
             "progress": 0.0}
    if res == "completed" and tk.kick_xy is not None and tk.goal_xy is not None:
        recv = next(t for t in state.touches if t.tick >= tk.kick_tick and t.player_id != tk.kicker_id)
        if recv.ball_xy is not None:
            gained = math.dist(tk.kick_xy, tk.goal_xy) - math.dist(recv.ball_xy, tk.goal_xy)
            frac = gained / float(p.get("progress_scale_m", 20.0))
            parts["progress"] = float(p.get("progress_coef", 0.0)) * max(float(p.get("progress_min", -1.0)), min(1.0, frac))
            parts["progress_m"] = gained
    if res == "completed" and tk.kicker_value is not None and tk.recv_value is not None:
        gain = float(p.get("value_gain_coef", 0.0)) * (tk.recv_value - tk.kicker_value)
        clip = float(p.get("value_gain_clip", 1.0))
        parts["value_gain"] = max(-clip, min(clip, gain))
        parts["raw_value_gain"] = tk.recv_value - tk.kicker_value
    if final_outcome == "goal":
        parts["goal"] = float(p["goal_with_teammate"] if touched else p["goal_without_teammate"])
    return parts["pass"] + parts["value_gain"] + parts["progress"] + parts["goal"], parts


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
    skip_offside_runner = bool(cfg.get("skip_offside_runner", False))
    from footballcoach.engine.offside import is_offside_position, offside_line_distance
    attacking_team = env._attacking_team
    from footballcoach.actions import opponent_goal_centre
    goal_c = opponent_goal_centre(match.pitch, attacking_team)
    dt = match.dt_s

    # The frozen main critic's value at each attacker's latest decision: wrap
    # the instance's apply() (it receives the sampled (action, log_prob,
    # value, ...) and calls gating_override inside it).
    last_value: dict = {}

    def wrap_apply(ai, pid: str) -> None:
        orig = ai.apply

        def apply(player, match_, result):
            last_value[pid] = float(result[2])
            return orig(player, match_, result)

        ai.apply = apply

    def make_hook(pid: str):
        player = match.player_by_id(pid)

        def hook(gating) -> None:
            tk = state.takeover
            if tk is not None:
                if (pid == tk.runner_id and tk.recv_decision_tick is None
                        and any(t.player_id == pid and t.tick >= tk.tick for t in state.touches)):
                    # The teammate's first decision after he touched the ball.
                    tk.recv_value = last_value.get(pid)
                    tk.recv_decision_tick = match.tick_index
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
            others = [a for a in attackers if a != pid]
            runner_id = others[0] if others else None
            if skip_offside_runner and runner_id is not None:
                # No takeover while the teammate is in an offside position
                # (user 2026-12-19: teaching a pass to an offside teammate is
                # pointless). Every arm, so paired evals stay paired; the
                # trial carries on and a later decision can qualify.
                runner_p = match.player_by_id(runner_id)
                if is_offside_position(runner_p, match.players, match.ball.position.x, match.pitch.half_length):
                    state.offside_skips += 1
                    return
            state.eligible_decisions += 1
            if rng.random() >= takeover_prob:
                return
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
                acting = arm
                if arm == "selector":
                    # Selector v0: the specialist whose outcome-value head
                    # predicts the best actual attacker reward from this
                    # state (run arms only with a teammate).
                    cands = [n for n in SPECIALISTS if n in policies and (n not in RUN_ARMS or runner_obs_t is not None)]
                    scores = {n: policies[n].predict_outcome(kicker_obs_t) for n in cands}
                    acting = max(cands, key=lambda n: scores[n])
                    state.selected, state.selector_scores = acting, scores
                pol = policies[acting]
                action = pol.act(kicker_obs_t, runner_obs_t if acting in RUN_ARMS else None,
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
                kicker_value=last_value.get(pid),
                kick_xy=(float(match.ball.position.x), float(match.ball.position.y)),
                goal_xy=(float(goal_c.x), float(goal_c.y)),
                runner_offside_m=(None if runner_id is None else float(offside_line_distance(
                    match.player_by_id(runner_id), match.players, match.ball.position.x, match.pitch.half_length))),
            )
            if action is not None and "run_direction" in action:
                tk.run_until_tick = match.tick_index + int(round(action["run_duration_s"] / dt))
                runner = match.player_by_id(runner_id)
                # Let his next tick be a decision so the run starts at once.
                runner.ai._ticks_since_decision = runner.ai.decision_interval_ticks
            state.takeover = tk

        return hook

    for pid in attackers:
        ai = match.player_by_id(pid).ai
        wrap_apply(ai, pid)
        ai.gating_override = make_hook(pid)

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
    p_reward, p_parts = passer_reward(state, ev, outcome, end_tick, cfg["rewards"])
    rec["event"] = ev
    miss_m = end_line_miss_m(final_match.ball.position, final_match.pitch) if ev == "end_line" else None
    rec["miss_m"] = miss_m
    rec["shooter_reward"] = shooter_reward(ev, cfg["rewards"], miss_m)
    rec["passer_reward"] = p_reward
    rec["pass_result"] = p_parts["result"]
    rec["pass_value_gain"] = p_parts["value_gain"]
    rec["pass_raw_value_gain"] = p_parts.get("raw_value_gain")
    rec["pass_progress_m"] = p_parts.get("progress_m")
    rec["teammate_touched"] = p_parts["touched"]
    rec["selected"] = state.selected
    rec["selector_scores"] = state.selector_scores
    rec["runner_offside_m"] = state.takeover.runner_offside_m
    rec["offside_skips"] = state.offside_skips
    rec["kicker_value"] = state.takeover.kicker_value
    rec["recv_value"] = state.takeover.recv_value
    rec["reward"] = {"shooter": rec["shooter_reward"], "passer": p_reward}.get(arm, float(true_reward))
    if state.takeover.action is not None:
        a = state.takeover.action
        rec["action"] = {k: a[k] for k in ("kick_dir_raw", "kick_power_raw", "kick_spin_raw", "log_prob", "value",
                                           "outcome_value", "run_dir_raw", "run_duration_raw", "run_duration_s",
                                           "run_kick_feat")
                         if k in a}
    return rec
