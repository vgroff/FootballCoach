"""Kick specialists (agent_plans/kick_specialists_plan.md): reward
classification, log-prob consistency between acting and the PPO update, the
takeover in a real trial, paired evals, and one update step."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from footballcoach.ai.config import load_ai_config
from footballcoach.ai.curriculum.envs import build_role_env
from footballcoach.ai.curriculum.phases import PHASE_2_1V2
from footballcoach.ai.specialists import ARMS, RUN_ARMS, SPECIALISTS
from footballcoach.ai.specialists.episode import (EpisodeState, Takeover, Touch, end_line_miss_m, passer_reward,
                                                  run_episode, shooter_event, shooter_reward)
from footballcoach.ai.specialists.learner import arm_summary, eval_summary, make_optimizer, ppo_update
from footballcoach.ai.specialists.policy import specialists_from_trainer
from footballcoach.entities.player import Team

DT = 0.04


def _cfg(**over):
    cfg = dict(load_ai_config()["specialists"])
    cfg.update(over)
    return cfg


def _players():
    P = lambda pid, team, gk=False: SimpleNamespace(player_id=pid, team=team, is_goalkeeper=gk)
    return {"attacker": P("attacker", Team.LEFT), "attacker_2": P("attacker_2", Team.LEFT),
            "defender": P("defender", Team.RIGHT), "keeper": P("keeper", Team.RIGHT, True)}


def _state(touches, kick_tick=100):
    st = EpisodeState(arm="shooter")
    st.takeover = Takeover(tick=kick_tick, kicker_id="attacker", runner_id="attacker_2", kick_count_before=0,
                           kicker_obs={}, runner_obs=None, action=None, kick_tick=kick_tick)
    st.touches = [Touch(kick_tick, "attacker", "kick")] + [Touch(t, p, k) for t, p, k in touches]
    return st


@pytest.mark.parametrize("touches,outcome,end,expected", [
    ([], "goal", 120, "goal"),
    ([], "shot_off_target", 130, "end_line"),
    ([], "attacker_out", 130, "touchline"),
    ([(110, "keeper", "possession")], "saved", 110, "save"),
    ([(110, "keeper", "deflection")], "goal", 115, "goal"),            # parried in
    ([(110, "defender", "possession")], "defence_possession", 110, "blocked"),
    ([(110, "attacker_2", "possession")], "timeout", 400, "pass"),
    ([(110, "attacker", "possession")], "timeout", 400, "self"),
    ([(300, "attacker_2", "possession")], "timeout", 400, "none"),      # after the 4 s window
])
def test_shooter_event(touches, outcome, end, expected):
    cfg = _cfg()
    assert shooter_event(_state(touches), outcome, end, Team.LEFT, _players(), DT, cfg) == expected


def test_shooter_event_without_a_kick_is_no_kick():
    st = _state([])
    st.takeover.kick_tick = None
    assert shooter_event(st, "goal", 120, Team.LEFT, _players(), DT, _cfg()) == "no_kick"


def test_end_line_miss_distance_is_from_the_frame():
    from footballcoach.mathutils import Vector3
    pitch = SimpleNamespace(goal_width_m=7.32, goal_height_m=2.44)
    assert end_line_miss_m(Vector3(52.6, 3.66 + 0.5, 0.2), pitch) == pytest.approx(0.5)     # wide of a post
    assert end_line_miss_m(Vector3(52.6, -1.0, 2.44 + 0.3), pitch) == pytest.approx(0.3)    # over the bar
    assert end_line_miss_m(Vector3(52.6, 3.66 + 0.3, 2.44 + 0.4), pitch) == pytest.approx(0.5)  # over the corner


def test_shooter_rewards_put_a_goal_far_above_a_near_miss_and_a_save():
    r = _cfg()["rewards"]
    s = r["shooter"]
    near = shooter_reward("end_line", r, 0.0)
    assert near == pytest.approx(s["end_line"] + s["near_miss_max"])
    assert shooter_reward("end_line", r, s["near_miss_m"]) == pytest.approx(s["end_line"])
    assert shooter_reward("end_line", r, 10.0) == pytest.approx(s["end_line"])
    assert s["end_line"] < shooter_reward("end_line", r, 1.0) < near
    goal, save = shooter_reward("goal", r), shooter_reward("save", r)
    assert goal >= 4 * near and near > save > shooter_reward("blocked", r) > shooter_reward("pass", r) > shooter_reward("self", r)


def _passer(st, outcome, end):
    cfg = _cfg()
    ev = shooter_event(st, outcome, end, Team.LEFT, _players(), DT, cfg)
    return passer_reward(st, ev, outcome, end, cfg["rewards"])


def test_passer_reward_goal_needs_the_teammate():
    p = _cfg()["rewards"]["passer"]
    with_mate = _state([(110, "attacker_2", "possession"), (130, "attacker_2", "kick")])
    r, parts = _passer(with_mate, "goal", 150)
    assert parts["result"] == "completed" and parts["touched"]
    assert r == pytest.approx(p["completed"] + p["goal_with_teammate"])        # no values captured: no gain term
    r, parts = _passer(_state([]), "goal", 120)
    assert parts["result"] == "direct_goal" and not parts["touched"]
    assert r == pytest.approx(p["direct_goal"] + p["goal_without_teammate"])


def test_a_completed_pass_beats_every_failure_without_a_goal():
    p = _cfg()["rewards"]["passer"]
    worst = _state([(110, "attacker_2", "possession")])
    worst.takeover.kicker_value, worst.takeover.recv_value = 3.0, -3.0         # gain clipped to -value_gain_clip
    worst.takeover.kick_xy, worst.takeover.goal_xy = (30.0, 0.0), (52.5, 0.0)
    worst.touches[1].ball_xy = (-20.0, 0.0)                                     # 50 m backwards: progress clipped
    r_worst, parts = _passer(worst, "timeout", 400)
    assert parts["value_gain"] == pytest.approx(-p["value_gain_clip"])
    assert parts["progress"] == pytest.approx(p["progress_coef"] * p["progress_min"])
    failures = [
        _passer(_state([(110, "defender", "possession")]), "defence_possession", 110),
        _passer(_state([(110, "keeper", "possession")]), "saved", 110),
        _passer(_state([]), "shot_off_target", 130),
        _passer(_state([]), "attacker_out", 130),
        _passer(_state([(110, "attacker", "possession")]), "timeout", 400),
        _passer(_state([(300, "attacker_2", "possession")]), "timeout", 400),
        _passer(_state([(110, "attacker_2", "possession")]), "offside", 110),
    ]
    assert [f[1]["result"] for f in failures] == ["intercepted", "intercepted", "out", "out", "self", "none", "offside"]
    assert r_worst > max(f[0] for f in failures)


def test_pass_progress_rewards_moving_the_ball_toward_goal():
    p = _cfg()["rewards"]["passer"]

    def completed(recv_xy):
        st = _state([(110, "attacker_2", "possession")])
        st.takeover.kick_xy, st.takeover.goal_xy = (10.0, 5.0), (52.5, 0.0)
        st.touches[1].ball_xy = recv_xy
        return _passer(st, "timeout", 400)

    r_fwd, parts = completed((30.0, 0.0))
    gained = math.dist((10.0, 5.0), (52.5, 0.0)) - 22.5
    assert parts["progress_m"] == pytest.approx(gained)
    assert parts["progress"] == pytest.approx(p["progress_coef"] * min(1.0, gained / p["progress_scale_m"]))
    r_side, _ = completed((10.0, -5.0))
    r_back, _ = completed((0.0, 5.0))
    assert r_fwd > r_side > r_back


def test_pass_value_gain_rewards_a_better_reception():
    p = _cfg()["rewards"]["passer"]
    st = _state([(110, "attacker_2", "possession")])
    st.takeover.kicker_value, st.takeover.recv_value = 0.5, 1.5
    r, parts = _passer(st, "timeout", 400)
    assert parts["raw_value_gain"] == pytest.approx(1.0)
    assert r == pytest.approx(p["completed"] + p["value_gain_coef"] * 1.0)


@pytest.fixture
def setup():
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer
    torch.manual_seed(0)
    trainer = PPOTrainer.from_config(device=torch.device("cpu"), inference_only=True)
    cfg = _cfg(takeover_prob=1.0, run_kick_conditioned=False)   # the head-less path; run_kick tests below
    pols = specialists_from_trainer(trainer, cfg, SPECIALISTS)
    for p in pols.values():
        p.set_initial_spreads()
    return trainer, pols, cfg


def _play(trainer, pols, cfg, arm, seed, deterministic=False):
    env = build_role_env(PHASE_2_1V2)
    env.scenario_kwargs = {**env.scenario_kwargs, "second_attacker_prob": 1.0}
    return run_episode(env, trainer._sample_action, pols, lambda n: arm, cfg,
                       rng=random.Random(seed), seed=seed, deterministic=deterministic)


def test_specialist_kick_is_forced_and_log_probs_agree(setup):
    trainer, pols, cfg = setup
    for arm in SPECIALISTS:
        rec = _play(trainer, pols, cfg, arm, seed=11)
        assert rec is not None and rec["arm"] == arm and rec["kicked"]
        a = rec["action"]
        batch = {"kicker_obs": {k: torch.as_tensor(v[None]) for k, v in rec["kicker_obs"].items()},
                 "kick_dir_raw": torch.as_tensor(a["kick_dir_raw"][None]),
                 "kick_power_raw": torch.as_tensor(a["kick_power_raw"]).reshape(1, -1),
                 "kick_spin_raw": torch.as_tensor(a["kick_spin_raw"][None])}
        if arm in RUN_ARMS:
            assert rec["runner_obs"] is not None and "run_dir_raw" in a
            batch["runner_obs"] = {k: torch.as_tensor(v[None]) for k, v in rec["runner_obs"].items()}
            batch["run_dir_raw"] = torch.as_tensor(a["run_dir_raw"][None])
            batch["run_duration_raw"] = torch.as_tensor(a["run_duration_raw"]).reshape(1, -1)
        with torch.no_grad():
            ev = pols[arm].evaluate(batch)
        assert float(ev["log_prob"][0]) == pytest.approx(a["log_prob"], abs=1e-4)
        assert float(ev["value"][0]) == pytest.approx(a["value"], abs=1e-5)
        assert float(ev["outcome_value"][0]) == pytest.approx(a["outcome_value"], abs=1e-5)


def test_the_kicker_value_is_the_main_critic_at_the_takeover_obs(setup):
    """The pass shaping's baseline is the frozen main critic's value for the
    exact observation the takeover acted on (white-box: recompute it)."""
    trainer, pols, cfg = setup
    for seed in (11, 12):
        rec = _play(trainer, pols, cfg, "passer", seed=seed)
        assert rec is not None and rec["kicker_value"] is not None
        obs = {k: torch.as_tensor(v) for k, v in rec["kicker_obs"].items()}
        with torch.no_grad():
            value = float(trainer._sample_action(obs)[2])
        assert rec["kicker_value"] == pytest.approx(value, abs=1e-5)
        if rec["pass_result"] == "completed" and rec["recv_value"] is not None:
            assert rec["pass_raw_value_gain"] == pytest.approx(rec["recv_value"] - rec["kicker_value"])


def test_main_net_is_untouched_by_a_specialist_update(setup):
    trainer, pols, cfg = setup
    before = {k: v.clone() for k, v in trainer.execution_net.state_dict().items()}
    recs = [_play(trainer, pols, cfg, "shooter", seed=s) for s in range(20, 26)]
    recs = [r for r in recs if r is not None]
    opt = make_optimizer(pols["shooter"], dict(cfg, minibatch=4, epochs=2))
    stats = ppo_update(pols["shooter"], opt, recs, dict(cfg, minibatch=4, epochs=2))
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
    after = trainer.execution_net.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    changed = any(not torch.equal(before[k], v) for k, v in pols["shooter"].ex.state_dict().items())
    assert changed


def test_paired_eval_reaches_the_same_takeover_state_for_every_arm(setup):
    trainer, pols, cfg = setup
    cfg = dict(cfg, takeover_prob=0.5)
    rows = []
    import hashlib
    for seed in (3, 4):
        for arm in ARMS:
            rec = _play(trainer, pols, cfg, arm, seed=seed, deterministic=True)
            if rec is None:
                continue
            rows.append({"seed": seed, "arm": arm,
                         "obs_hash": hashlib.sha1(rec["kicker_obs"]["self_feat"].tobytes()).hexdigest(),
                         **{k: rec[k] for k in ("goal", "true_reward", "event", "teammate_touched")}})
    es = eval_summary(rows, list(ARMS))
    assert es["all_arms_2att"]["pairing_mismatches"] == 0
    assert es["all_arms_2att"]["seeds"] >= 1
    summ = arm_summary([dict(r, reward=0.0, shooter_reward=0.0, kicked=True) for r in rows])
    assert set(summ) <= set(ARMS)


def test_value_heads_do_not_train_the_trunk(setup):
    """The value / outcome-value losses reach only their own heads (they read
    the trunk detached), so the kick distribution is moved by the policy
    loss alone."""
    trainer, pols, cfg = setup
    rec = _play(trainer, pols, cfg, "shooter", seed=31)
    pol = pols["shooter"]
    batch = {"kicker_obs": {k: torch.as_tensor(v[None]) for k, v in rec["kicker_obs"].items()},
             "kick_dir_raw": torch.as_tensor(rec["action"]["kick_dir_raw"][None]),
             "kick_power_raw": torch.as_tensor(rec["action"]["kick_power_raw"]).reshape(1, -1),
             "kick_spin_raw": torch.as_tensor(rec["action"]["kick_spin_raw"][None])}
    ev = pol.evaluate(batch)
    pol.ex.zero_grad(set_to_none=True)
    (ev["value"].sum() + ev["outcome_value"].sum()).backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in pol.ex.parameters())
    assert any(p.grad is not None for p in pol.extras.value.parameters())


def _run_kick_setup(trainer):
    cfg = _cfg(takeover_prob=1.0, run_kick_conditioned=True)
    pols = specialists_from_trainer(trainer, cfg, ("passer",))
    pols["passer"].set_initial_spreads()
    return cfg, pols


def _run_batch(rec):
    a = rec["action"]
    b = {"kicker_obs": {k: torch.as_tensor(v[None]) for k, v in rec["kicker_obs"].items()},
         "kick_dir_raw": torch.as_tensor(a["kick_dir_raw"][None]),
         "kick_power_raw": torch.as_tensor(a["kick_power_raw"]).reshape(1, -1),
         "kick_spin_raw": torch.as_tensor(a["kick_spin_raw"][None]),
         "runner_obs": {k: torch.as_tensor(v[None]) for k, v in rec["runner_obs"].items()},
         "run_dir_raw": torch.as_tensor(a["run_dir_raw"][None]),
         "run_duration_raw": torch.as_tensor(a["run_duration_raw"]).reshape(1, -1)}
    if "run_kick_feat" in a:
        b["run_kick_feat"] = torch.as_tensor(a["run_kick_feat"][None])
    return b


def test_kick_conditioned_run_log_probs_agree_and_start_as_the_old_run(setup):
    """run_kick_conditioned: act and evaluate agree; at its zero init the head
    leaves the run distribution exactly as without it."""
    trainer, old_pols, _ = setup
    cfg, pols = _run_kick_setup(trainer)
    pol = pols["passer"]
    pol.load_state(old_pols["passer"].state())                      # an old (head-less) state loads
    rec = _play(trainer, pols, cfg, "passer", seed=11)
    assert rec is not None and rec["action"]["run_kick_feat"].shape == (12,)
    b = _run_batch(rec)
    with torch.no_grad():
        ev = pol.evaluate(b)
        old = dict(b); old.pop("run_kick_feat")
        ev_old = old_pols["passer"].evaluate(old)
    assert float(ev["log_prob"][0]) == pytest.approx(rec["action"]["log_prob"], abs=1e-4)
    assert float(ev["log_prob"][0]) == pytest.approx(float(ev_old["log_prob"][0]), abs=1e-5)


def test_kick_conditioned_run_responds_to_the_actual_kick(setup):
    trainer, _, _ = setup
    cfg, pols = _run_kick_setup(trainer)
    pol = pols["passer"]
    with torch.no_grad():
        torch.nn.init.normal_(pol.extras.run_kick[2].weight, std=0.5)
    rec = _play(trainer, pols, cfg, "passer", seed=12)
    b = _run_batch(rec)
    other = dict(b)
    f = b["run_kick_feat"].clone()
    f[0, 0:3] = -f[0, 0:3]                                          # the ball went the other way
    other["run_kick_feat"] = f
    with torch.no_grad():
        lp1, lp2 = pol.evaluate(b)["log_prob"], pol.evaluate(other)["log_prob"]
    assert not torch.allclose(lp1, lp2)


def test_resume_into_a_kick_conditioned_run_adds_its_optimizer_group(setup):
    from footballcoach.ai.specialists.learner import ensure_run_kick_group
    trainer, old_pols, cfg_old = setup
    old_opt = make_optimizer(old_pols["passer"], cfg_old)
    cfg, pols = _run_kick_setup(trainer)
    pol = pols["passer"]
    pol.load_state(old_pols["passer"].state())
    opt = make_optimizer(pol, cfg)
    opt.load_state_dict(old_opt.state_dict())
    ensure_run_kick_group(opt, pol, cfg)
    assert len(opt.param_groups) == 4
    recs = [r for r in (_play(trainer, pols, cfg, "passer", seed=s) for s in range(30, 36)) if r is not None]
    # An untrained net's episodes tend to share one reward (zero normalised
    # advantage, no policy gradient): give them different ones.
    recs = [dict(r, reward=float(i % 2) * 2.0 - 1.0) for i, r in enumerate(recs)]
    before = pol.extras.run_kick[2].weight.detach().clone()
    stats = ppo_update(pol, opt, recs, dict(cfg, minibatch=4, epochs=2))
    assert np.isfinite(stats["policy_loss"])
    assert not torch.equal(before, pol.extras.run_kick[2].weight)
    saved = opt.state_dict()
    opt2 = make_optimizer(pol, cfg)
    ensure_run_kick_group(opt2, pol, cfg)
    opt2.load_state_dict(saved)                                     # a 4-group checkpoint reloads


def test_selector_plays_exactly_the_specialist_with_the_best_predicted_outcome(setup):
    trainer, pols, cfg = setup
    with torch.no_grad():                      # make the outcome-value heads disagree
        for i, n in enumerate(SPECIALISTS):
            pols[n].extras.outcome_value[2].bias.fill_(0.1 * i)
            torch.nn.init.normal_(pols[n].extras.outcome_value[2].weight, std=0.05)
    seen = set()
    for seed in (3, 4, 5, 6):
        rec = _play(trainer, pols, cfg, "selector", seed=seed, deterministic=True)
        if rec is None:
            continue
        scores = rec["selector_scores"]
        assert rec["selected"] == max(scores, key=scores.get)
        seen.add(rec["selected"])
        mate = _play(trainer, pols, cfg, rec["selected"], seed=seed, deterministic=True)
        for k in ("outcome", "event", "kicked", "takeover_s", "true_reward"):
            assert rec[k] == mate[k], k
        np.testing.assert_array_equal(rec["kicker_obs"]["self_feat"], mate["kicker_obs"]["self_feat"])
        np.testing.assert_allclose(rec["action"]["kick_dir_raw"], mate["action"]["kick_dir_raw"])
    assert seen
