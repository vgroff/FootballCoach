"""Off-ball rollout diagnostics (ppo.offball_stats_log): RoleScenarioEnv's per-step
sums and rollout_logging's formatter. Logging only -- these never touch rewards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from footballcoach.ai.curriculum.envs import build_role_env
from footballcoach.ai.curriculum.phases import PHASES_BY_ID
from footballcoach.ai.ppo.rollout_buffer import HEAD_LP_KEYS
from footballcoach.ai.ppo.rollout_logging import format_offball_diag
from footballcoach.engine.offside import offside_line_distance
from footballcoach.mathutils import Vector3

PHASE3 = PHASES_BY_ID[3]
I_EXEC = HEAD_LP_KEYS.index("exec_move")


def _env():
    env = build_role_env(PHASE3, controller_weights={r: {"rules": 1} for r in set(PHASE3.roles.values())})
    env.reset(seed=0)
    return env


def _place(m, place, holder):
    for pid, (x, y) in place.items():
        m.player_by_id(pid).position = Vector3(x, y, 0.0)
    h = m.player_by_id(holder)
    m.ball.possessed_by = holder
    m.ball.last_touched_by_player_id = holder
    m.ball.position = Vector3(h.position.x, h.position.y, m.ball.radius_m)


def _tr(moved: bool, p_move: float) -> dict:
    lp = np.zeros(len(HEAD_LP_KEYS))
    lp[I_EXEC] = math.log(p_move if moved else 1.0 - p_move)
    return {"head_log_probs": lp, "raw_exec": {"exec_move": np.array([1.0 if moved else 0.0])}}


def test_snapshot_lists_only_neural_outfield_teammates_of_the_holder():
    env = _env()
    m = env.match
    att = m.player_by_id("attacker")
    sign = 1 if att.position.x < m.player_by_id("keeper").position.x else -1   # direction LEFT/RIGHT attacks
    place = {"attacker": (0.0, 0.0), "attacker_2": (-10.0 * sign, 15.0), "defender": (10.0 * sign, 0.0),
             "defender_2": (12.0 * sign, 15.0)}
    _place(m, place, "attacker")
    env.episode_controllers = {pid: "neural" for pid in env.episode_controllers}
    snap = env._offball_snapshot(m)
    assert set(snap) == {"attacker_2"}           # not the holder, not keepers, not the defence
    offs, depth = snap["attacker_2"]
    p2 = m.player_by_id("attacker_2")
    assert offs == pytest.approx(offside_line_distance(p2, m.players, m.ball.position.x, m.pitch.half_length))
    assert depth == pytest.approx(10.0)          # 10 m behind the ball in his attacking direction
    env.episode_controllers = {pid: "rules" for pid in env.episode_controllers}
    assert env._offball_snapshot(m) == {}        # rules players are not the network's decisions
    m.ball.possessed_by = None
    env.episode_controllers = {pid: "neural" for pid in env.episode_controllers}
    assert env._offball_snapshot(m) == {}        # loose ball: nobody counted


def test_diag_recovers_p_move_from_the_sampled_log_prob_and_slices():
    env = _env()
    pre = {"a": (-3.0, 2.0), "b": (1.5, 12.0), "c": (-1.0, 9.0)}
    fresh = {"a": _tr(False, 0.1), "b": _tr(True, 0.7), "c": _tr(False, 0.25), "x": _tr(True, 0.9)}
    d = env._offball_diag(pre, fresh, transfers=2, done=True)
    k = env.phase_name + "/"
    assert d[k + "n"] == 3
    assert d[k + "p"] == pytest.approx(0.1 + 0.7 + 0.25)
    assert d[k + "moved"] == 1
    assert d[k + "p_lt_0p2"] == 1
    assert d[k + "n_offside"] == 1 and d[k + "p_offside"] == pytest.approx(0.7)
    assert d[k + "n_deep"] == 2 and d[k + "p_deep"] == pytest.approx(0.7 + 0.25)
    assert d[k + "transfers"] == 2 and d[k + "episodes"] == 1
    # A player with no fresh transition this step (no decision taken) is skipped.
    d2 = env._offball_diag(pre, {"a": _tr(True, 0.4)}, transfers=0, done=False)
    assert d2[k + "n"] == 1 and d2[k + "episodes"] == 0


def test_team_transfer_counts_same_team_changes_only():
    env = _env()
    m = env.match
    env._possessors.current = "attacker"
    m.ball.possessed_by = "attacker_2"
    assert env._is_team_transfer(m) == 1
    m.ball.possessed_by = "defender"
    assert env._is_team_transfer(m) == 0
    m.ball.possessed_by = "attacker"
    assert env._is_team_transfer(m) == 0
    m.ball.possessed_by = None
    assert env._is_team_transfer(m) == 0


def test_off_by_default_and_env_steps_emit_keys_when_on():
    env = _env()
    if not env._offball_stats:
        env.step()
        assert env.last_step_diag == {}
    env._offball_stats = True
    env.reset(seed=1)
    eps = 0.0
    for _ in range(400):
        _, _, done, _ = env.step()
        assert all(key.startswith(env.phase_name + "/") for key in env.last_step_diag)
        eps += env.last_step_diag.get(env.phase_name + "/episodes", 0.0)
        if done:
            break
    assert done and eps == 1.0


def test_formatter_means_and_empty():
    assert format_offball_diag({}) == []
    d = {"p3/n": 4, "p3/p": 0.4, "p3/moved": 1, "p3/p_lt_0p2": 3, "p3/n_offside": 0, "p3/n_deep": 2,
         "p3/p_deep": 0.1, "p3/transfers": 3, "p3/episodes": 2}
    (line,) = format_offball_diag(d)
    assert "p3" in line and "n=4" in line and "P(move)=0.100" in line and "moved=25.0%" in line
    assert "P<0.2=75%" in line and "offside 0%" in line and "deep>8m 50.0% (P=0.050)" in line
    assert "team transfers/ep=1.50" in line
