"""Offside network inputs (PlayerFeatures.offside_restricted / offside_line_dist):
read from Match.offside_state and engine/offside.py (single source), invariant
under every flip / the canonical mirror, appended last so older checkpoints
load with zero columns, and not fed to the frozen player physics encoder."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from footballcoach.ai.obs.augment import PLAYER_FLIP_X_IDX, PLAYER_FLIP_Y_IDX
from footballcoach.ai.obs.encoder import encode_observation
from footballcoach.ai.obs.schema import PlayerFeatures
from footballcoach.ai.ppo.checkpoint_io import APPENDED_PLAYER_FEATURES
from footballcoach.engine.offside import offside_line_distance
from footballcoach.entities.player import PlayerState
from footballcoach.mathutils import Vector3
from footballcoach.rules_ai import StopWhenIdleAI
from footballcoach.ui.scenarios import build_2v2_scenario

NAMES = [f.name for f in dataclasses.fields(PlayerFeatures)]
I_RESTR, I_DIST = NAMES.index("offside_restricted"), NAMES.index("offside_line_dist")
REF_HALF_LEN = 52.5


def _match():
    m = build_2v2_scenario()
    for p in m.players:
        p.ai, p.current_order = StopWhenIdleAI(), None
        p.velocity = Vector3.zero()
        p.state, p.state_timer_s = PlayerState.ACTIVE, 0.0
    a, b = m.player_by_id("atk_a"), m.player_by_id("atk_b")
    m.player_by_id("defender").position = Vector3(30.0, -5.0, 0.0)
    m.player_by_id("keeper").position = Vector3(m.pitch.half_length - 1.0, 0.0, 0.0)
    a.position, a.heading_rad = Vector3(20.0, 0.0, 0.0), 0.0
    b.position = Vector3(40.0, 10.0, 0.0)
    m.ball.position = Vector3(20.3, 0.0, m.ball.radius_m)
    m._set_possession("atk_a")
    m._sync_possessed_ball()
    return m, a, b


def _np(x):
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def _other_row(obs, match, pid):
    """The other_feat row of ``pid``, found by its exact absolute pos_x/pos_y."""
    from footballcoach.ai.obs.encoder import _REF_HALF_DIAG_M
    p = match.player_by_id(pid)
    ix, iy, ie = NAMES.index("pos_x"), NAMES.index("pos_y"), NAMES.index("exists")
    for row in _np(obs.other_feat):
        if row[ie] and np.isclose(row[ix], p.position.x / _REF_HALF_DIAG_M)                 and np.isclose(row[iy], p.position.y / _REF_HALF_DIAG_M):
            return row
    raise AssertionError(f"{pid} not found in other_feat")


def test_the_offside_inputs_are_the_last_appended_features():
    assert NAMES[-2:] == ["offside_restricted", "offside_line_dist"]
    assert list(APPENDED_PLAYER_FEATURES[-2:]) == ["offside_restricted", "offside_line_dist"]


def test_line_distance_matches_the_engine():
    m, a, b = _match()
    sf = _np(encode_observation(m, "atk_b", time_remaining_s=10.0).self_feat)
    expected = offside_line_distance(b, m.players, m.ball.position.x, m.pitch.half_length)
    assert expected == pytest.approx(10.0)         # 40 vs the defender's line at 30
    assert sf[I_DIST] == pytest.approx(expected / REF_HALF_LEN)
    assert sf[I_RESTR] == 0.0                       # nobody has played the ball yet


def test_restricted_flag_follows_the_match_state_for_self_and_others():
    m, a, b = _match()
    a.kick_with_direction(m, Vector3(1.0, 0.3, 0.0).normalized(), 0.5, Vector3.zero())
    assert m.offside_state.is_restricted("atk_b")
    assert _np(encode_observation(m, "atk_b", 10.0).self_feat)[I_RESTR] == 1.0
    assert _np(encode_observation(m, "atk_a", 10.0).self_feat)[I_RESTR] == 0.0
    assert _other_row(encode_observation(m, "defender", 10.0), m, "atk_b")[I_RESTR] == 1.0


def test_offside_inputs_are_flip_invariant():
    for idx in (I_RESTR, I_DIST):
        assert idx not in PLAYER_FLIP_X_IDX and idx not in PLAYER_FLIP_Y_IDX


def test_offside_inputs_invariant_under_the_canonical_mirror():
    from footballcoach.ai.obs.canonical import canonicalize_obs
    m, a, b = _match()
    a.kick_with_direction(m, Vector3(1.0, 0.3, 0.0).normalized(), 0.5, Vector3.zero())
    # The defender is Team.RIGHT: his observation is mirrored by canonicalization.
    obs = encode_observation(m, "defender", 10.0).to_torch_dict()
    self_c, other_c, _, x_sign = canonicalize_obs(obs["self_feat"], obs["other_feat"], obs["ball_feat"])
    assert float(x_sign) == -1.0
    for before, after in ((obs["self_feat"], self_c), (obs["other_feat"], other_c)):
        assert torch.equal(before[..., I_RESTR], after[..., I_RESTR])
        assert torch.equal(before[..., I_DIST], after[..., I_DIST])
    assert _other_row(encode_observation(m, "defender", 10.0), m, "atk_b")[I_RESTR] == 1.0


def test_not_physics_encoder_inputs():
    from footballcoach.ai.physics_pretrain import live_encoder_features as lef
    used = {v for k, v in vars(lef).items() if k.startswith("PF_") and isinstance(v, int)}
    assert I_RESTR not in used and I_DIST not in used
