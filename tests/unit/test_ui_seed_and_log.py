"""UI (user, 2026-12-08): every scenario trial logs the seed it was built from
(and that seed reproduces it), and the game log can be expanded to the full
screen height."""
import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from footballcoach.ui.scenarios import SCENARIOS, ScenarioLoop  # noqa: E402

_NEEDS_CHECKPOINT = {"phase1_neural_ai", "phase2_neural_attacker"}  # pick a trainer when one exists
_ALL_RULES = {"phase2_2v2_viewer": {"attacker_a": "rules", "attacker_b": "rules",
                                    "defender_ctrl": "rules", "keeper_ctrl": "rules"}}


def _snapshot(m):
    players = [(p.player_id, p.position.x, p.position.y, p.velocity.x, p.velocity.y, p.attributes) for p in m.players]
    return players, (m.ball.position.x, m.ball.position.y, m.ball.velocity.x), m.rng.random()


@pytest.mark.parametrize("key", [d.key for d in SCENARIOS if d.key not in _NEEDS_CHECKPOINT])
def test_ui_trial_seed_is_recorded_and_reproduces_the_trial(key):
    d = {x.key: x for x in SCENARIOS}[key]
    kw = dict(_ALL_RULES.get(key, {}))
    loop = ScenarioLoop(definition=d, kwargs=kw, draw_seeds=True)
    assert loop.last_seed is not None, f"{key}: builder not seedable"
    again = ScenarioLoop(definition=d, kwargs={**kw, "seed": loop.last_seed})
    assert _snapshot(again.match) == _snapshot(loop.match)


def test_draw_seeds_is_off_by_default_so_training_loops_build_as_before():
    d = {x.key: x for x in SCENARIOS}["pass"]
    loop = ScenarioLoop(definition=d, kwargs={})
    assert loop.last_seed is None  # no seed drawn: the builder's own unseeded rng, as before


def test_app_logs_the_trial_seed():
    from footballcoach.ui.app import App
    from footballcoach.ui.gamelog import GameLog

    class _Stub:
        game_log = GameLog(max_entries=10)

    d = {x.key: x for x in SCENARIOS}["pass"]
    loop = ScenarioLoop(definition=d, kwargs={}, draw_seeds=True)
    App._log_trial_seed(_Stub(), loop)
    assert _Stub.game_log.all_entries[-1].message == f"Scenario seed: {loop.last_seed}"


def test_game_log_box_expanded_spans_the_screen_height():
    from footballcoach.ui.renderer import game_log_box, game_log_expanded_lines
    sw, sh, line_h = 1600, 900, 18
    x, y, w, h = game_log_box((sw, sh), 8, line_h, 0, expanded=False)
    assert h == 8 * line_h + 6 and y + h < sh
    xe, ye, we, he = game_log_box((sw, sh), 8, line_h, 0, expanded=True)
    assert (xe, we) == (x, w)
    assert ye < 40 and ye + he == y + h  # from near the top down to the same bottom edge
    assert game_log_expanded_lines(sh, line_h) > 30


def test_draw_game_log_places_the_toggle_and_expands():
    import pygame
    from footballcoach.ui.camera import Camera
    from footballcoach.ui.gamelog import GameLog, LogLevel
    from footballcoach.ui.renderer import Renderer
    pygame.init()
    surface = pygame.Surface((1600, 900))
    from footballcoach.entities import Pitch
    renderer = Renderer(Camera(pitch=Pitch.standard(), pixels_per_metre=12.0, margin_px=20))
    log = GameLog(max_entries=200)
    for i in range(100):
        log.add(LogLevel.INFO, f"line {i}", float(i))
    renderer.draw_game_log(surface, log, LogLevel.INFO, expanded=False)
    small = renderer.log_toggle_rect
    assert small is not None
    renderer.draw_game_log(surface, log, LogLevel.INFO, expanded=True)
    big = renderer.log_toggle_rect
    assert big is not None and big.top < small.top  # the box (and its button) now reaches the top
