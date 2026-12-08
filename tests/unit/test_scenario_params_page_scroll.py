"""The scenario parameter screen scrolls when its rows do not fit (2v2 probe
viewer: ~40 settings)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402


def _renderer():
    from footballcoach.entities import Pitch
    from footballcoach.ui.camera import Camera
    from footballcoach.ui.renderer import Renderer
    pygame.init()
    surf = pygame.display.set_mode((1280, 800))
    return Renderer(Camera.fit_to_pitch(Pitch.standard())), surf


def _params():
    from footballcoach.ui.scenarios import SCENARIOS, UNIVERSAL_PARAMS
    d = {x.key: x for x in SCENARIOS}["phase2_2v2_viewer"]
    params = list(d.params) + UNIVERSAL_PARAMS
    return params, {p.name: p.default for p in params}


def test_overflowing_rows_are_windowed_and_scroll():
    r, surf = _renderer()
    params, vals = _params()
    rects0, _, _ = r.draw_scenario_params(surf, params, vals, page_scroll=0)
    shown0 = [p.name for p in params if p.name in rects0]
    assert params[0].name in shown0 and params[-1].name not in shown0  # overflowing: a window
    rects1, _, _ = r.draw_scenario_params(surf, params, vals, page_scroll=10_000)  # clamped to the end
    assert params[-1].name in rects1 and params[0].name not in rects1
    assert r.params_page_scroll == len(params) - len(shown0)
    # Start / Back stay on screen
    assert rects1["__start__"][0].bottom <= surf.get_height()


def test_short_lists_do_not_scroll():
    r, surf = _renderer()
    params, vals = _params()
    few = params[:5]
    rects, _, _ = r.draw_scenario_params(surf, few, vals, page_scroll=3)
    assert r.params_page_scroll == 0
    assert all(p.name in rects for p in few)
