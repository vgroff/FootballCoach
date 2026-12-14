"""Top-level pygame application: a simple menu to choose between Training
mode and the Balance Scenario picker, plus the shared match-viewing/control
screen used by both.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import pygame


def _make_process_dpi_aware() -> None:
    """Windows only: tells the OS this process renders at its own native
    pixel resolution, so it must not bitmap-scale our window to match a
    non-100% display scaling factor.

    Without this, on any display running e.g. 125%/150% scaling (the
    Windows default on most laptops and many external monitors), the
    desktop compositor resamples our whole window after the fact. That
    resampling is what looked like players "having a chunk eaten out of
    them" — a soft, direction-biased blur on one side of small circles
    (confirmed by inspecting a user-supplied screenshot pixel-by-pixel: a
    multi-pixel *gradual* red-to-green blend, not the crisp 1px edge
    `pygame.gfxdraw.aacircle` actually draws — that gradual blend is a
    resampling-filter signature, not anything this renderer draws). Must be
    called before `pygame.display.set_mode()` creates the window — ideally
    before `pygame.init()` — since DPI awareness is fixed for the process
    once a window exists. No-op (silently) on non-Windows platforms or if
    the API isn't available.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()  # fallback: system DPI aware (Vista+)
    except Exception:
        pass  # best-effort — a blurry window beats a crashed one

from footballcoach.config import load_graphics_config, load_gameplay_config
from footballcoach.engine.match import Match
from footballcoach.ui import scenarios, style
from footballcoach.ui.camera import Camera
from footballcoach.ui.gamelog import GameLog, LogLevel
from footballcoach.ui.input import MatchInputController, OrderMode
from footballcoach.ui.renderer import DropdownScrollbar, Renderer
from footballcoach.ui.scenarios import ScenarioBoolParam, ScenarioChoiceParam, ScenarioGroupedChoiceParam, ScenarioParam
from footballcoach.ui.sim_clock import SimTimeDelta


class Screen(Enum):
    MENU = auto()
    MATCH = auto()
    SCENARIO_PARAMS = auto()


@dataclass
class ActionIconState:
    """Tracks per-player action icons (kick/tackle/save/etc.) so they can
    linger on screen for a moment after the triggering event, independent of
    how often the engine actually fires the underlying callback.
    """
    linger_s: float
    _icons: dict[str, tuple[str, float]] = field(default_factory=dict)

    def clear(self) -> None:
        self._icons.clear()

    def record(self, player_id: str, icon: str, now_s: float) -> None:
        self._icons[player_id] = (icon, now_s + self.linger_s)

    def active_icon(self, player_id: str, now_s: float) -> str | None:
        """Returns the still-lingering icon for *player_id*, if any, expiring
        (and forgetting) it if its linger window has passed."""
        entry = self._icons.get(player_id)
        if entry is None:
            return None
        icon, expiry = entry
        if now_s < expiry:
            return icon
        del self._icons[player_id]
        return None


@dataclass
class ScenarioParamsUIState:
    """State for the Screen.SCENARIO_PARAMS configuration screen (picking
    scenario parameters before starting a balance-scenario trial run)."""
    definition: scenarios.ScenarioDefinition | None = None
    values: dict[str, float] = field(default_factory=dict)
    button_rects: dict[str, tuple[pygame.Rect, pygame.Rect]] = field(default_factory=dict)
    open_choice_param: str | None = None  # which ScenarioChoiceParam/ScenarioGroupedChoiceParam dropdown is open
    open_choice_folder: str | None = None  # for a ScenarioGroupedChoiceParam: which group is expanded (None = folder list)
    dropdown_scroll: int = 0  # scroll offset (in items) of whichever list is currently showing
    wheel_scroll_accum: float = 0.0  # fractional leftover from high-precision/trackpad wheel deltas (see _handle_events)
    scrollbar_geom: "DropdownScrollbar | None" = None  # geometry of the open list's drag thumb, refreshed every draw
    scrollbar_dragging: bool = False
    type_ahead_buffer: str = ""  # in-progress "type to search" text for whichever list is open
    page_scroll: int = 0  # first parameter row shown when the rows overflow the screen (wheel with no list open)
    page_wheel_accum: float = 0.0
    type_ahead_last_ms: int = 0  # pygame.time.get_ticks() of the last keystroke, for the reset-after-a-pause timeout

    def reset_for(self, definition: scenarios.ScenarioDefinition) -> None:
        self.definition = definition
        all_params = list(definition.params) + scenarios.UNIVERSAL_PARAMS
        self.values = {p.name: p.default for p in all_params}
        self.open_choice_param = None
        self.open_choice_folder = None
        self.dropdown_scroll = 0
        self.wheel_scroll_accum = 0.0
        self.scrollbar_geom = None
        self.scrollbar_dragging = False
        self.type_ahead_buffer = ""
        self.page_scroll = 0
        self.page_wheel_accum = 0.0

    def close_dropdown_list(self) -> None:
        """Reset per-list transient state (scroll, drag, search) whenever the
        currently-displayed list changes -- a new dropdown opens, a group is
        entered/left, or the dropdown closes. Called from every spot in
        ``App`` that used to just reset ``dropdown_scroll`` on its own."""
        self.dropdown_scroll = 0
        self.wheel_scroll_accum = 0.0
        self.scrollbar_dragging = False
        self.type_ahead_buffer = ""

    def clear(self) -> None:
        self.definition = None
        self.values = {}


# Content of the in-match help overlay (`App._draw_help_overlay`): sections of
# (key/label, description) rows. Descriptions are word-wrapped to the column, so
# keep them short. Keep in sync with ui/input.py and `App._handle_keydown`.
_HELP_SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Mouse", [
        ("Left-click player", "select them (either team; an opponent is inspect-only). "
                              "Side panel shows AI, current order, attributes"),
        ("Left-click selected", "if they have the ball: start kick aiming (below)"),
        ("Left-click ground", "move the selected player there (sprinting)"),
        ("Right-click opponent", "get possession: selected player chases the ball / "
                                 "carrier and tackles on contact"),
    ]),
    ("Kick aiming (match pauses; 3 clicks)", [
        ("1. Direction", "mouse sets aim + power (further = harder). Click"),
        ("2. Loft", "mouse near the player = high lob, far = flat. Click"),
        ("3. Spin", "mouse angle = axis, distance = amount. Click to fire"),
        ("Mouse wheel", "fine-tune the current phase"),
        ("Right-click", "back one phase (cancels from phase 1)"),
        ("Esc", "cancel aiming and resume"),
    ]),
    ("Keys (act on the selected player)", [
        ("K", "kick aiming if they have the ball; otherwise shoot mode: "
              "next click aims a full-power shot"),
        ("P", "pass mode: next click (player or ground) passes there"),
        ("S", "save (goalkeeper only)"),
        ("X", "stop: decelerate to a standstill"),
        ("N", "training mode only: cycle trainee human / neural checkpoints"),
    ]),
    ("Match controls", [
        ("Space", "pause / resume. Any new order resumes play; a completed "
                  "order pauses it"),
        ("] / [", "sim speed up / down (0.25x-8x); [-]/[+] control top right"),
        ("Z / Shift+Z", "step ball-follow zoom in / out (1x-5x); [-]/[+] control top right"),
        ("L", "game log level: INFO / DEBUG. Repeated messages merge as (Nx)"),
        ("H", "toggle this help"),
        ("Esc", "close help, cancel mode, then back to menu"),
    ]),
    ("Indicators", [
        ("Yellow ring", "selected"),
        ("Cyan ring", "first-touch control delay"),
        ("Red ring", "inactive (just tackled); also drawn translucent"),
        ("Pulsing red ring", "low stamina"),
        ("Orange", "goalkeeper"),
        ("Bars under player", "stamina (top), speed (bottom)"),
        ("Icon above player", "recent kick / tackle / goalkeeper action"),
        ("Ball ring", "blue airborne, green rolling, amber just bounced"),
    ]),
]


def _wrap_help_text(font: pygame.font.Font, text: str, max_w: int) -> list[str]:
    """Greedy word-wrap of *text* to *max_w* pixels for the help overlay. A
    single word wider than *max_w* is left on its own line, not split."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = word if not current else current + " " + word
        if current and font.size(candidate)[0] > max_w:
            lines.append(current)
            current = word
        else:
            current = candidate
    lines.append(current)
    return lines


class App:
    # Below this, HUD chrome (hotkey bar, game log, help button, ...) has
    # nowhere left to lay out -- see _handle_resize.
    _MIN_WINDOW_W = 640
    _MIN_WINDOW_H = 480

    def __init__(self) -> None:
        _make_process_dpi_aware()
        pygame.init()
        pygame.display.set_caption("Football Coach")

        _gcfg = load_graphics_config()
        _cam_cfg = _gcfg.get("camera", {})
        self.camera = Camera.fit_to_pitch(
            self._temp_pitch(),
            pixels_per_metre=_cam_cfg.get("pixels_per_metre", 9.0),
            margin_px=int(_cam_cfg.get("margin_px", 40)),
        )
        _zoom_max = float(_cam_cfg.get("max_zoom", 5.0))
        _zoom_step = float(_cam_cfg.get("zoom_step", 0.5))
        _n_steps = max(1, round((_zoom_max - 1.0) / _zoom_step))
        self._ZOOM_LEVELS: tuple[float, ...] = tuple(1.0 + i * _zoom_step for i in range(_n_steps + 1))
        self._target_fps: int = int(_gcfg.get("target_fps", 60))
        _gpcfg = load_gameplay_config().get("ui", {})
        self._physics_tick_hz: float = float(_gpcfg.get("physics_tick_hz", 30))
        self._physics_acc_s: float = 0.0
        self._fps_smooth: float = float(self._target_fps)

        # RESIZABLE: window size is user-controlled (drag-resize, OS
        # maximise/restore) -- see Camera.resize/App._handle_resize, which
        # derive zoom from whatever the actual window size is, rather than
        # window size being a fixed function of a configured zoom level.
        # config's camera.pixels_per_metre only picks the STARTING size here.
        self.surface = pygame.display.set_mode(
            (self.camera.screen_width, self.camera.screen_height), pygame.RESIZABLE,
        )
        self.camera.resize(self.camera.screen_width, self.camera.screen_height)
        try:
            desktop_sizes = pygame.display.get_desktop_sizes()
            window_size = pygame.display.get_window_size()
            print(f"[UI] Desktop monitors: {desktop_sizes}  window size: {window_size}  logical surface: {self.camera.screen_width}x{self.camera.screen_height}  pixels_per_metre: {self.camera.pixels_per_metre:.2f}  physics_hz: {self._physics_tick_hz}  target_fps: {self._target_fps}")
        except Exception as _e:
            print(f"[UI] Display info unavailable: {_e}")
        self.clock = pygame.time.Clock()
        self.renderer = Renderer(self.camera)

        self.screen = Screen.MENU
        self.match: Match | None = None
        self.input_controller: MatchInputController | None = None
        self.mode_label = ""
        self.running = True
        self.is_training_mode = False
        self._last_goal_tally = (0, 0)
        self._scenario_loop: scenarios.ScenarioLoop | None = None
        self.show_help = False
        self.help_button_rect = pygame.Rect(0, 0, 90, 32)
        self._speed_minus_rect = pygame.Rect(0, 0, 0, 0)
        self._speed_plus_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_minus_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_plus_rect = pygame.Rect(0, 0, 0, 0)

        # Game log
        self.game_log = GameLog(max_entries=200)  # enough history for the expanded (full-height) log
        self.log_expanded = False  # the log panel's Expand / Collapse button
        self.log_min_level = LogLevel.INFO

        # Auto-pause notification: set when a human-issued order completes.
        # Cleared the next time the player resumes (Space).
        self._pause_notification: str | None = None
        # True iff the current pause was triggered automatically (order complete /
        # kick issued). False = user pressed Space manually.
        self._auto_paused: bool = False

        # Action icon state: player.action_icon is polled each frame after
        # stepping and recorded here with a wall-clock expiry so icons
        # linger briefly on screen (see ActionIconState).
        gcfg = load_graphics_config()
        self._action_icons = ActionIconState(linger_s=gcfg["action_icons"]["linger_s"])

        # Pending scenario params (Screen.SCENARIO_PARAMS state)
        self._scenario_params_ui = ScenarioParamsUIState()

        # Simulation speed in match-seconds per real-second (1.0 = real-time, 2.0 = 2x speed).
        # Cycle with ] (faster) and [ (slower), or the on-screen [-]/[+] control
        # next to the Help button. Steps/frame = round(physics_tick_hz * speed / target_fps).
        _default_sim_speed = float(load_gameplay_config().get("ui", {}).get("default_sim_speed", 2.0))
        self._sim_speed: float = _default_sim_speed
        # Sim time between rendered frames, for the cosmetic animations (see sim_clock.py).
        self._animation_clock = SimTimeDelta()
        # Linear 0.25 steps (0.25x-8x) rather than the old doubling sequence
        # (0.2/0.5/1/2/4/8) -- finer control around normal speed, at the
        # cost of more clicks/keypresses to reach the extremes.
        self._SIM_SPEED_OPTIONS: tuple[float, ...] = tuple(round(i * 0.25, 2) for i in range(1, 33))

        # Training mode: neural control toggle for the trainee (see `N` hotkey
        # in _handle_keydown / _toggle_training_ai_mode). None = human control
        # (default); a loaded PPOTrainer = HybridPlayerAI-driven neural control
        # with the human click/kick UI still able to issue one-shot order
        # overrides. Cached by checkpoint path so repeated toggles don't
        # reload the network.
        self._training_trainer_cache: dict[str, object] = {}
        self._training_checkpoints: list[str] = []
        self._training_checkpoint_idx: int = -1  # -1 = human control

    @staticmethod
    def _temp_pitch():
        from footballcoach.entities import Pitch

        return Pitch.standard()

    def run(self) -> None:
        while self.running:
            dt_ms = self.clock.tick(self._target_fps)
            if dt_ms > 0:
                # EMA smoothing (alpha≈0.05 gives ~20-frame lag, stable readout).
                self._fps_smooth = 0.95 * self._fps_smooth + 0.05 * (1000.0 / dt_ms)
            self._handle_events()
            if self.screen == Screen.MATCH and self.match is not None:
                self._step_match(dt_ms / 1000.0)
            self._draw()
            pygame.display.flip()
        pygame.quit()

    def _log(self, level: LogLevel, msg: str) -> None:
        """Add a message to the game log (from UI layer, not engine)."""
        self.game_log.add(level, msg)

    # -- event handling -----------------------------------------------------

    def _handle_resize(self, w: int, h: int) -> None:
        """Window resized (drag, or OS-level maximise/restore -- pygame
        delivers those as ordinary VIDEORESIZE events too since the window
        is created with pygame.RESIZABLE). Clamp to a sane minimum (below
        this, HUD chrome has nowhere left to lay out) and re-derive zoom
        from the new size -- see Camera.resize's own docstring for why
        this is the inverse of the old "window size is a function of
        zoom" relationship."""
        w = max(w, self._MIN_WINDOW_W)
        h = max(h, self._MIN_WINDOW_H)
        self.surface = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        self.camera.resize(w, h)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self._handle_resize(event.w, event.h)
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event.key, event.unicode)
            elif self.screen == Screen.MENU and event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_menu_click(event.pos)
            elif self.screen == Screen.SCENARIO_PARAMS and event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_params_click(event.pos)
            elif self.screen == Screen.SCENARIO_PARAMS and event.type == pygame.MOUSEMOTION and self._scenario_params_ui.scrollbar_dragging:
                self._scrollbar_drag_to(event.pos[1])
            elif self.screen == Screen.SCENARIO_PARAMS and event.type == pygame.MOUSEBUTTONUP:
                self._scenario_params_ui.scrollbar_dragging = False
            elif self.screen == Screen.SCENARIO_PARAMS and event.type == pygame.MOUSEWHEEL:
                self._scroll_open_dropdown(event)
            elif (self.screen == Screen.MATCH and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                    and self.renderer.log_toggle_rect is not None and self.renderer.log_toggle_rect.collidepoint(event.pos)):
                self.log_expanded = not self.log_expanded
            elif self.screen == Screen.MATCH and event.type == pygame.MOUSEBUTTONDOWN and self.help_button_rect.collidepoint(event.pos):
                self.show_help = not self.show_help
            elif self.screen == Screen.MATCH and not self.show_help and event.type == pygame.MOUSEBUTTONDOWN and self._speed_minus_rect.collidepoint(event.pos):
                self._cycle_sim_speed(-1)
            elif self.screen == Screen.MATCH and not self.show_help and event.type == pygame.MOUSEBUTTONDOWN and self._speed_plus_rect.collidepoint(event.pos):
                self._cycle_sim_speed(1)
            elif self.screen == Screen.MATCH and not self.show_help and event.type == pygame.MOUSEBUTTONDOWN and self._zoom_minus_rect.collidepoint(event.pos):
                self._cycle_zoom(-1)
            elif self.screen == Screen.MATCH and not self.show_help and event.type == pygame.MOUSEBUTTONDOWN and self._zoom_plus_rect.collidepoint(event.pos):
                self._cycle_zoom(1)
            elif self.screen == Screen.MATCH and not self.show_help:
                self._handle_match_mouse_event(event)

    def _scroll_open_dropdown(self, event: pygame.event.Event) -> None:
        """Mouse-wheel scrolling for whichever SCENARIO_PARAMS dropdown list
        is open. Uses SDL's high-precision ``precise_y`` when available,
        falling back to the integer ``y``, and accumulates the fractional
        remainder across events instead of truncating it per-event.

        This matters because many mice/trackpads with "smooth"/hi-res
        scrolling report sub-1.0 deltas per wheel event (confirmed:
        pygame-ce's ``MOUSEWHEEL`` carries a ``precise_y`` field precisely
        for this). The plain integer ``event.y`` those devices produce can
        stay at 0 for a long run of real physical scrolling, which is what
        made the wheel look completely unresponsive -- not a platform/focus
        issue, an SDL-side rounding-to-zero one.
        """
        ui = self._scenario_params_ui
        if ui.open_choice_param is None:
            # No list open: the wheel scrolls the parameter rows themselves
            # (the renderer clamps the offset and reports it back).
            precise = getattr(event, "precise_y", None)
            delta = float(precise) if precise else float(event.y)
            ui.page_wheel_accum -= delta
            step = int(ui.page_wheel_accum)
            if step != 0:
                ui.page_scroll = max(0, ui.page_scroll + step)
                ui.page_wheel_accum -= step
            return
        precise = getattr(event, "precise_y", None)
        delta = float(precise) if precise else float(event.y)
        ui.wheel_scroll_accum -= delta
        step = int(ui.wheel_scroll_accum)  # truncate toward zero -- only commit whole items
        if step != 0:
            ui.dropdown_scroll = max(0, ui.dropdown_scroll + step)
            ui.wheel_scroll_accum -= step

    def _scrollbar_drag_to(self, mouse_y: int) -> None:
        """Maps a scrollbar drag/click's mouse Y to an absolute scroll
        offset, using the drag-track geometry captured from the most recent
        draw (``Renderer.draw_scenario_params``'s ``DropdownScrollbar``
        return) -- so this never re-derives the layout math independently
        of what was actually drawn."""
        ui = self._scenario_params_ui
        geom = ui.scrollbar_geom
        if geom is None:
            return
        usable = max(1, geom.track_rect.height - geom.thumb_h)
        frac = (mouse_y - geom.track_rect.y - geom.thumb_h / 2) / usable
        frac = min(1.0, max(0.0, frac))
        scroll_range = max(1, geom.total - geom.visible)
        ui.dropdown_scroll = round(frac * scroll_range)

    def _type_ahead_jump(self) -> None:
        """Scrolls the currently-open dropdown list so the first item whose
        label starts with ``ui.type_ahead_buffer`` is visible. Falls back to
        a "contains" match if no item starts with the buffer (e.g. searching
        a checkpoint run by a number that isn't at the start of its label).
        Uses ``scenarios.dropdown_items_for`` -- the same source Renderer
        draws from -- so this can never disagree with what's on screen."""
        ui = self._scenario_params_ui
        if ui.definition is None or ui.open_choice_param is None or not ui.type_ahead_buffer:
            return
        all_params = list(ui.definition.params) + scenarios.UNIVERSAL_PARAMS
        param = next((p for p in all_params if p.name == ui.open_choice_param), None)
        if param is None:
            return
        items = scenarios.dropdown_items_for(param, ui.open_choice_folder)
        buf = ui.type_ahead_buffer
        match_idx = next((i for i, (_k, label) in enumerate(items) if label.lower().startswith(buf)), None)
        if match_idx is None:
            match_idx = next((i for i, (_k, label) in enumerate(items) if buf in label.lower()), None)
        if match_idx is not None:
            ui.dropdown_scroll = match_idx

    def _type_ahead_confirm(self) -> None:
        """Enter, with a type-ahead match: mirrors clicking that row --
        drills into a matched group folder, or selects a matched leaf/flat
        value and closes the dropdown. No-ops if nothing matches."""
        ui = self._scenario_params_ui
        if ui.definition is None or ui.open_choice_param is None or not ui.type_ahead_buffer:
            return
        all_params = list(ui.definition.params) + scenarios.UNIVERSAL_PARAMS
        param = next((p for p in all_params if p.name == ui.open_choice_param), None)
        if param is None:
            return
        items = scenarios.dropdown_items_for(param, ui.open_choice_folder)
        buf = ui.type_ahead_buffer
        match_key = next((k for k, label in items if label.lower().startswith(buf)), None)
        if match_key is None:
            match_key = next((k for k, label in items if buf in label.lower()), None)
        if match_key is None:
            return
        if isinstance(param, ScenarioGroupedChoiceParam) and ui.open_choice_folder is None:
            ui.open_choice_folder = match_key
            ui.close_dropdown_list()
        else:
            ui.values[param.name] = match_key
            ui.open_choice_param = None
            ui.open_choice_folder = None
            ui.close_dropdown_list()

    def _handle_keydown(self, key: int, unicode: str = "") -> None:
        if key == pygame.K_ESCAPE:
            if self.show_help:
                self.show_help = False
            elif self.input_controller is not None and self.input_controller.kick_ui_state() is not None:
                self.input_controller.cancel_kick_ui()
            elif self.screen == Screen.SCENARIO_PARAMS and self._scenario_params_ui.type_ahead_buffer:
                # First Escape while typing a search just clears the search,
                # a second one (buffer already empty) leaves the screen.
                self._scenario_params_ui.type_ahead_buffer = ""
            elif self.screen == Screen.SCENARIO_PARAMS:
                self.screen = Screen.MENU
            elif self.input_controller is not None and self.input_controller.order_mode != OrderMode.MOVE:
                self.input_controller.cancel_order_mode()
            elif self.screen == Screen.MATCH:
                self.screen = Screen.MENU
                self.match = None
                self.input_controller = None
            else:
                self.running = False
            return
        if key == pygame.K_h:
            self.show_help = not self.show_help
            return
        if key == pygame.K_l and self.screen == Screen.MATCH:
            # Cycle log min_level: INFO -> DEBUG -> INFO
            if self.log_min_level == LogLevel.INFO:
                self.log_min_level = LogLevel.DEBUG
            else:
                self.log_min_level = LogLevel.INFO
            return
        if self.screen == Screen.SCENARIO_PARAMS and self._scenario_params_ui.open_choice_param is not None:
            # Keyboard scroll for the open dropdown — a reliable fallback
            # alongside the mouse wheel and the click-to-page chevrons, since
            # wheel-event delivery is flaky on some platforms/window managers.
            ui = self._scenario_params_ui
            if key == pygame.K_UP:
                ui.dropdown_scroll = max(0, ui.dropdown_scroll - 1)
                return
            if key == pygame.K_DOWN:
                ui.dropdown_scroll = ui.dropdown_scroll + 1
                return
            if key == pygame.K_PAGEUP:
                ui.dropdown_scroll = max(0, ui.dropdown_scroll - 5)
                return
            if key == pygame.K_PAGEDOWN:
                ui.dropdown_scroll = ui.dropdown_scroll + 5
                return
            # Type-ahead search: typing filters/jumps the currently-shown
            # list (the folder list at the top level of a grouped dropdown,
            # or a flat/leaf list otherwise) to the first matching label.
            # Buffer resets after a short pause so a later, unrelated search
            # doesn't inherit stale characters.
            now_ms = pygame.time.get_ticks()
            if now_ms - ui.type_ahead_last_ms > 1200:
                ui.type_ahead_buffer = ""
            if key == pygame.K_BACKSPACE:
                ui.type_ahead_buffer = ui.type_ahead_buffer[:-1]
                ui.type_ahead_last_ms = now_ms
                self._type_ahead_jump()
                return
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER) and ui.type_ahead_buffer:
                self._type_ahead_confirm()
                return
            if unicode and unicode.isprintable() and len(unicode) == 1:
                ui.type_ahead_buffer += unicode.lower()
                ui.type_ahead_last_ms = now_ms
                self._type_ahead_jump()
                return
        if self.show_help or self.match is None or self.input_controller is None:
            return
        if key == pygame.K_SPACE:
            self.match.paused = not self.match.paused
            if not self.match.paused:
                self._pause_notification = None
                self._auto_paused = False
        elif key == pygame.K_p:
            self.input_controller.enter_pass_mode()
        elif key == pygame.K_k:
            if not self.input_controller.try_enter_kick_ui():
                self.input_controller.enter_shoot_mode()
        elif key == pygame.K_s:
            self.input_controller.issue_save_order()
        elif key == pygame.K_x:
            self.input_controller.issue_stop_order()
        elif key == pygame.K_n and self.is_training_mode:
            self._toggle_training_ai_mode()
        elif key == pygame.K_RIGHTBRACKET:
            self._cycle_sim_speed(1)
        elif key == pygame.K_LEFTBRACKET:
            self._cycle_sim_speed(-1)
        elif key == pygame.K_z:
            shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
            self._cycle_zoom(-1 if shift_held else 1)

    def _cycle_sim_speed(self, direction: int) -> None:
        """Steps `self._sim_speed` to the next (`direction=1`) or previous
        (`direction=-1`) entry in `_SIM_SPEED_OPTIONS`, snapping to the
        nearest option first (so this is well-defined even if `_sim_speed`
        was set to a value not in the list, e.g. via `_start_scenario`).
        Shared by the `]`/`[` hotkeys and the on-screen [-]/[+] control."""
        opts = self._SIM_SPEED_OPTIONS
        idx = min(range(len(opts)), key=lambda i: abs(opts[i] - self._sim_speed))
        self._sim_speed = opts[(idx + direction) % len(opts)]

    def _cycle_zoom(self, direction: int) -> None:
        """Steps the camera's zoom level to the next (`direction=1`) or
        previous (`direction=-1`) entry in `_ZOOM_LEVELS` (1.0 = no zoom,
        up to `graphics.json["camera"]["max_zoom"]`), snapping to the
        nearest level first (so this is well-defined even if the zoom level
        was set to a value not in the list). Wraps around at either end,
        same as `_cycle_sim_speed`. Shared by the `Z` hotkey (always steps
        forward) and the on-screen [-]/[+] control."""
        opts = self._ZOOM_LEVELS
        idx = min(range(len(opts)), key=lambda i: abs(opts[i] - self.camera.zoom_factor))
        idx = (idx + direction) % len(opts)
        self.camera.set_zoom_level(opts[idx])

    def _handle_match_mouse_event(self, event: pygame.event.Event) -> None:
        if self.input_controller is None:
            return
        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.input_controller.handle_mouse_down(event.pos)
        elif event.type == pygame.MOUSEMOTION:
            self.input_controller.handle_mouse_motion(event.pos, shift_held)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.input_controller.handle_mouse_up(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            if self.input_controller.kick_ui_state() is not None:
                self.input_controller.regress_kick_ui()
            else:
                self.input_controller.handle_right_click(event.pos)
        elif event.type == pygame.MOUSEWHEEL:
            self.input_controller.handle_mouse_wheel(event.y)

    def _handle_menu_click(self, pos: tuple[int, int]) -> None:
        item = self._menu_item_at(pos)
        if item is None:
            return
        kind, key = item
        if kind == "header":
            return
        if kind == "training":
            self._start_match(scenarios.make_training_match(), "Training mode", is_training_mode=True)
        elif kind == "scenario":
            definition = next(s for s in scenarios.SCENARIOS if s.key == key)
            self._enter_params_screen(definition)

    def _enter_params_screen(self, definition: scenarios.ScenarioDefinition) -> None:
        self._scenario_params_ui.reset_for(definition)
        self.screen = Screen.SCENARIO_PARAMS

    def _handle_params_click(self, pos: tuple[int, int]) -> None:
        ui = self._scenario_params_ui
        if ui.definition is None:
            return

        # Scrollbar: clicking anywhere in the track (not just the thumb
        # itself) jumps there and starts a drag, same as clicking a browser
        # scrollbar track. Checked ahead of the dropdown-row loop below
        # since the track can overlap it visually.
        if ui.scrollbar_geom is not None and ui.scrollbar_geom.track_rect.collidepoint(pos):
            ui.scrollbar_dragging = True
            self._scrollbar_drag_to(pos[1])
            return

        # Check dropdown option rects first (they overlay other content when open).
        for key, (r, _) in ui.button_rects.items():
            if "__option__" in key and r.collidepoint(pos):
                param_name, _, idx_str = key.partition("__option__")
                ui.values[param_name] = idx_str  # stored as string key
                ui.open_choice_param = None
                ui.open_choice_folder = None
                ui.close_dropdown_list()
                return
            if "__folder__" in key and r.collidepoint(pos):
                _param_name, _, folder = key.partition("__folder__")
                ui.open_choice_folder = folder
                ui.close_dropdown_list()
                return
            if key.endswith("__grpback__") and r.collidepoint(pos):
                ui.open_choice_folder = None
                ui.close_dropdown_list()
                return
            if key.endswith("__scrollup__") and r.collidepoint(pos):
                ui.dropdown_scroll = max(0, ui.dropdown_scroll - 1)
                return
            if key.endswith("__scrolldown__") and r.collidepoint(pos):
                ui.dropdown_scroll = ui.dropdown_scroll + 1
                return

        for name, (minus_rect, plus_rect) in ui.button_rects.items():
            if (
                "__option__" in name or "__folder__" in name or name.endswith("__grpback__")
                or name.endswith("__scrollup__") or name.endswith("__scrolldown__")
            ):
                continue
            if name == "__start__":
                if minus_rect.collidepoint(pos):
                    ui.open_choice_param = None
                    self._start_scenario_with_params()
                continue
            if name == "__back__":
                if minus_rect.collidepoint(pos):
                    ui.open_choice_param = None
                    self.screen = Screen.MENU
                continue
            all_params = list(ui.definition.params) + scenarios.UNIVERSAL_PARAMS
            param = next((p for p in all_params if p.name == name), None)
            if param is None:
                continue

            if isinstance(param, ScenarioBoolParam):
                if minus_rect.collidepoint(pos):
                    ui.values[name] = not bool(ui.values.get(name, param.default))
                    break
            elif isinstance(param, ScenarioChoiceParam):
                # Clicking the value area (minus_rect == value_rect here) toggles the dropdown.
                # Clicking [>] cycles. Only act if this row was actually hit.
                if minus_rect.collidepoint(pos):
                    ui.open_choice_param = name if ui.open_choice_param != name else None
                    ui.open_choice_folder = None
                    ui.close_dropdown_list()
                    break
                elif plus_rect.collidepoint(pos):
                    current = ui.values.get(name, param.default)
                    idx = list(param.choices).index(current) if current in param.choices else 0
                    ui.values[name] = param.choices[(idx + 1) % len(param.choices)]
                    ui.open_choice_param = None
                    ui.open_choice_folder = None
                    break
            elif isinstance(param, ScenarioGroupedChoiceParam):
                # Clicking the value area opens the folder list (or closes if
                # already open). Clicking [>] cycles through the flat option
                # space without opening the dropdown.
                if minus_rect.collidepoint(pos):
                    if ui.open_choice_param == name:
                        ui.open_choice_param = None
                        ui.open_choice_folder = None
                    else:
                        ui.open_choice_param = name
                        ui.open_choice_folder = None
                        ui.close_dropdown_list()
                    break
                elif plus_rect.collidepoint(pos):
                    flat = param.flat_choices()
                    current = ui.values.get(name, param.default)
                    idx = flat.index(current) if current in flat else 0
                    ui.values[name] = flat[(idx + 1) % len(flat)]
                    ui.open_choice_param = None
                    ui.open_choice_folder = None
                    break
            else:
                current = ui.values.get(name, param.default)
                if minus_rect.collidepoint(pos):
                    ui.values[name] = max(param.min_value, current - param.step)
                    break
                elif plus_rect.collidepoint(pos):
                    ui.values[name] = min(param.max_value, current + param.step)
                    break

    def _start_scenario_with_params(self) -> None:
        ui = self._scenario_params_ui
        if ui.definition is None:
            return
        kwargs = dict(ui.values)
        timeout_s = float(kwargs.pop("timeout_s", 30.0))
        timeout_ticks = max(1, round(timeout_s * self._physics_tick_hz))
        sim_speed = float(kwargs.pop("sim_speed", 1.0))
        self._start_scenario(
            ui.definition,
            kwargs=kwargs,
            timeout_ticks=timeout_ticks,
            sim_speed=sim_speed,
        )
        ui.clear()

    def _on_human_order_complete(self, player_id: str, order_name: str) -> None:
        """Callback fired by input.py when a human-issued order finishes."""
        if self.match is not None:
            self.match.paused = True
            self._auto_paused = True
        self._pause_notification = f"{player_id}: {order_name} complete — Space to resume"

    def _on_human_order_issued(self, player_id: str, order_name: str, is_debug: bool) -> None:
        """Callback fired by input.py when the human issues any order."""
        level = LogLevel.DEBUG if is_debug else LogLevel.INFO
        t = self.match.time_s if self.match is not None else 0.0
        self.game_log.add(level, f"[You] {player_id}: {order_name}", t)

    def _on_new_order(self) -> None:
        """Callback fired by input.py whenever any new order is issued.

        Always resumes play regardless of whether the pause was automatic or
        manual — issuing an order is an intent to act, so the game should run
        to execute it without needing a separate Space press.
        """
        self._pause_notification = None
        self._auto_paused = False
        if self.match is not None:
            self.match.paused = False

    def _on_kick_ui_entered(self) -> None:
        """Callback fired when kick UI phase 1 is entered.

        Pauses the game immediately so the player freezes while the user aims.
        """
        if self.match is not None:
            self.match.paused = True
            self._auto_paused = True
        self._pause_notification = "Aiming kick — click to advance phases  ·  Esc/RClick cancel"

    def _on_kick_issued(self) -> None:
        """Callback fired immediately after the kick fires (phase 3 click)."""
        self._pause_notification = "Kick fired — Space to resume"

    def _start_match(self, match: Match, label: str, is_training_mode: bool = False) -> None:
        self._physics_acc_s = 0.0
        self.match = match
        self._wire_fresh_match(match)
        self.mode_label = label
        self.screen = Screen.MATCH
        self.is_training_mode = is_training_mode
        self._scenario_loop = None
        self._last_goal_tally = (match.scoreboard.left_goals, match.scoreboard.right_goals)
        self._pause_notification = None
        self._auto_paused = False
        if is_training_mode and match.players:
            self.input_controller.selected_player_id = match.players[0].player_id
            self._training_checkpoint_idx = -1  # always start in human control

    def _start_scenario(
        self, definition: scenarios.ScenarioDefinition, kwargs: dict | None = None,
        timeout_ticks: int = 800, sim_speed: float = 1.0,
    ) -> None:
        """Builds a ScenarioLoop and begins the first trial."""
        self._sim_speed = sim_speed
        loop = scenarios.ScenarioLoop(definition=definition, kwargs=kwargs or {}, timeout_ticks=timeout_ticks,
                                      draw_seeds=True)
        self._scenario_loop = loop
        self._physics_acc_s = 0.0
        self.match = loop.match
        self._wire_fresh_match(loop.match)
        self._log_trial_seed(loop)
        self.mode_label = f"Balance scenario: {definition.label}"
        self.screen = Screen.MATCH
        self.is_training_mode = False
        self._last_goal_tally = (0, 0)
        self._pause_notification = None
        self._auto_paused = False

    def _log_trial_seed(self, loop: "scenarios.ScenarioLoop") -> None:
        """First match-log line of every scenario trial: the seed it was built
        from (user, 2026-12-08), so a trial can be found and replayed."""
        seed = loop.last_seed
        text = f"Scenario seed: {seed}" if seed is not None else "Scenario seed: n/a (builder not seedable)"
        self.game_log.add(LogLevel.INFO, text, loop.match.time_s)

    def _wire_match_log(self, match: Match) -> None:
        """Attach the game log callback to a newly created Match."""
        game_log = self.game_log
        match.log_callback = lambda level, msg, detail=None: game_log.add(level, msg, match.time_s, detail)

    def _wire_player_icon_callbacks(self, match: Match) -> None:
        """Wire on_kick / on_tackle / on_possession_gained callbacks on every
        player in *match* so the engine can signal the UI action-icon system.

        Icons are set on the player's `action_icon` field; `_poll_action_icons`
        picks them up each frame and records them with a wall-clock expiry.
        """
        def _kick_cb(player):  # noqa: ANN001
            player.action_icon = "⚽"
            # The proper field, not a workaround: player.last_kick_direction is only set by
            # KickOrder (kick_direct, via _finish_kick) -- PassOrder/ShootOrder currently skip
            # that bookkeeping entirely (a real engine bug, see agent_plans/kick_recording_bug.md),
            # so this stays None for most AI passes/shots today. Rather than reading something
            # else (e.g. the ball's velocity) to paper over that, fall back to "straight ahead"
            # when it's missing -- on_kick only ever fires after a real kick, so we know one
            # happened, just not which way; once the engine bug is fixed this branch stops firing
            # and every kick gets its real direction with no further change needed here.
            if player.last_kick_direction is not None:
                direction = (player.last_kick_direction.x, player.last_kick_direction.y)
            else:
                direction = (math.cos(player.heading_rad), math.sin(player.heading_rad))
            self.renderer.trigger_kick_swing(player, direction)

        def _tackle_cb(player):  # noqa: ANN001
            player.action_icon = "🧤" if player.is_goalkeeper else "🦵"
            if player.last_tackle_direction is not None:
                self.renderer.trigger_tackle_swing(player, (player.last_tackle_direction.x, player.last_tackle_direction.y))

        def _possession_cb(player):  # noqa: ANN001
            # Only show icon for goalkeepers (catch/save); outfield first-touch
            # control is already signalled via _update_loose_ball_pickup → "✋".
            if player.is_goalkeeper:
                player.action_icon = "🧤"

        for player in match.players:
            player.on_kick = _kick_cb
            player.on_tackle = _tackle_cb
            player.on_possession_gained = _possession_cb

    def _wire_fresh_match(self, match: Match) -> None:
        """Everything a newly-(re)built balance-scenario Match needs before
        it's steppable: log/icon callbacks, a fresh input controller, and —
        if the scenario's own opponent-type roll picked "neural" — a real
        neural AI on the opponent (see ``maybe_assign_neural_opponent``).

        Shared by ``_start_scenario`` (first trial) and ``_step_match``'s
        "a new trial just started" branch (every trial after), which used to
        duplicate this wiring inline in both places.

        Before this, a "neural" opponent-type roll left the opponent's
        ``ai`` at its build-time ``None`` with nothing here ever assigning
        it a real AI — silently inert (indistinguishable from a stuck/
        crashed opponent), since the UI's ``ScenarioLoop`` builds a ``Match``
        directly and was never routed through ``ScenarioEnv``, the only
        place that assignment used to happen (for RL training/eval
        self-play). Same root cause the eval self-play path never hit,
        because it already goes through the real ``ScenarioEnv``.
        """
        match.dt_s = 1.0 / self._physics_tick_hz
        from footballcoach.rules_ai import retime_rules_ais
        retime_rules_ais(match)
        self._wire_match_log(match)
        self._wire_player_icon_callbacks(match)
        self._action_icons.clear()
        self.input_controller = MatchInputController(match=match, camera=self.camera)
        self.input_controller.on_order_complete = self._on_human_order_complete
        self.input_controller.on_new_order = self._on_new_order
        self.input_controller.on_kick_ui_entered = self._on_kick_ui_entered
        self.input_controller.on_kick_issued = self._on_kick_issued
        self.input_controller.on_order_issued = self._on_human_order_issued

        from footballcoach.rules_ai import maybe_assign_neural_opponent
        trainer = self._opponent_trainer_for_scenario()
        if trainer is not None:
            maybe_assign_neural_opponent(match, "opponent", trainer._sample_action, max_episode_s=1e9,
                                         task_phase=self._ui_task_phase())

    def _poll_action_icons(self, match: Match) -> None:
        """After each physics step, harvest `player.action_icon` signals set by
        the engine and record them in `self._action_icons` with a wall-clock
        expiry.  The field is cleared immediately so each event is only counted
        once even if multiple ticks fire between rendered frames.
        """
        now_s = pygame.time.get_ticks() / 1000.0
        for player in match.players:
            if player.action_icon is not None:
                self._action_icons.record(player.player_id, player.action_icon, now_s)
                player.action_icon = None

    def _ticks_this_frame(self, dt_s: float) -> int:
        """How many physics ticks to run this frame so the match advances
        `self._sim_speed` match-seconds per real second, at whatever
        `self._physics_tick_hz` resolution ticks come in.

        Fixed-timestep-with-accumulator (real elapsed time, scaled by
        `sim_speed`, accumulates in `self._physics_acc_s`; whole ticks are
        drained off it here) -- NOT the old `round(physics_tick_hz *
        sim_speed / target_fps)` computed fresh each frame, which only
        tracked `sim_speed` correctly when that product happened to be (near)
        an integer. With `physics_tick_hz == target_fps` (both 60 by
        default, gameplay.json/graphics.json), that collapsed to exactly
        `round(sim_speed)`: EVERY non-integer `sim_speed` silently snapped to
        the nearest whole multiple of real-time, and the `max(1, ...)` floor
        meant nothing below 1.0x (real-time) was ever reachable at all --
        even though the menu's slider and the in-game HUD control both offer
        0.1/0.25/0.5-sized steps specifically to support slow motion.
        Verified numerically (not guessed): every `sim_speed` from 0.1
        through 2.9 produced an identical actual rate of exactly 2.0
        sim-seconds/real-second, and none of them matched what the HUD
        displayed. User-reported: "the simulation speed shown in game
        doesn't reflect that set in the menu" -- this was the bug.

        `dt_s` is clamped before scaling so a stalled frame (window drag, OS
        hiccup) can't queue up a huge catch-up burst of ticks on the next
        one (the standard "fix your timestep" mitigation).
        """
        dt_s = min(dt_s, 0.25)
        tick_dt_s = 1.0 / self._physics_tick_hz
        self._physics_acc_s += dt_s * self._sim_speed
        steps = int(self._physics_acc_s / tick_dt_s)
        self._physics_acc_s -= steps * tick_dt_s
        return steps

    def _step_match(self, dt_s: float) -> None:
        assert self.match is not None
        if self.match.paused:
            return

        steps = self._ticks_this_frame(dt_s)

        if self._scenario_loop is not None:
            loop = self._scenario_loop
            for _ in range(steps):
                trial_ended = loop.step()
                self.match = loop.match
                if loop.complete:
                    self.screen = Screen.MENU
                    self.match = None
                    self.input_controller = None
                    self._scenario_loop = None
                    return
                self.renderer.record_trail(self.match.ball)
                if trial_ended:
                    # New trial started — re-wire everything for the fresh match.
                    self._wire_fresh_match(loop.match)
                    self._log_trial_seed(loop)
                    break  # render one frame of the new trial before stepping further
                else:
                    if self.input_controller is not None:
                        self.input_controller.match = loop.match
            self._poll_action_icons(self.match)
            return

        for _ in range(steps):
            self.match.step()
            self.renderer.record_trail(self.match.ball)
        self._poll_action_icons(self.match)
        if self.is_training_mode:
            current_tally = (self.match.scoreboard.left_goals, self.match.scoreboard.right_goals)
            # Wait until the engine's goal linger is done (linger_remaining == 0)
            # before repositioning the player — otherwise we'd reset mid-linger.
            if current_tally != self._last_goal_tally and self.match._goal_linger_remaining_s <= 0.0:
                self._reset_training_positions()
                self._last_goal_tally = current_tally

    def _toggle_training_ai_mode(self) -> None:
        """`N` hotkey in training mode: cycle the trainee through
        Human -> Neural (checkpoint 1) -> Neural (checkpoint 2) -> ... -> Human.

        Neural control is implemented by assigning ``HybridPlayerAI`` to
        ``player.ai`` — ``Match.step()`` then drives it automatically every
        tick like any other ``PlayerAI``, no extra per-frame wiring needed.
        The human click/kick-UI input path keeps working unchanged in either
        mode: ``MatchInputController._issue_order`` already detects
        ``HybridPlayerAI`` and routes clicks through its order-override
        channel instead of writing ``player.current_order`` directly, so a
        click on a neural-controlled trainee "takes over" for one order
        before control reverts to the network automatically.
        """
        if self.match is None or not self.match.players:
            return
        if not self._training_checkpoints:
            self._training_checkpoints = scenarios.discover_all_phase1_checkpoints()
        player = self.match.players[0]

        if not self._training_checkpoints:
            self._log(LogLevel.INFO, "Training mode: no checkpoints found — staying in human control")
            return

        self._training_checkpoint_idx += 1
        if self._training_checkpoint_idx >= len(self._training_checkpoints):
            self._training_checkpoint_idx = -1

        if self._training_checkpoint_idx == -1:
            # StopWhenIdleAI, not None -- fills in a StopOrder whenever
            # current_order goes back to None between human click/key-issued
            # orders, so Match._apply_movement (which now RAISES if a player
            # has no movement intent) is satisfied. input.py only special-
            # cases isinstance(player.ai, HybridPlayerAI), so this is a safe
            # drop-in that doesn't change how human order-issuing is routed.
            from footballcoach.rules_ai import StopWhenIdleAI
            player.ai = StopWhenIdleAI()
            self._log(LogLevel.INFO, "Training mode: trainee -> human control")
            return

        ckpt_path = self._training_checkpoints[self._training_checkpoint_idx]
        trainer = self._training_trainer_cache.get(ckpt_path)
        if trainer is None:
            trainer, err = scenarios.load_trainer_for_ui(ckpt_path)
            if err:
                self._log(LogLevel.INFO, f"Training mode: failed to load {ckpt_path} ({err}) — staying human")
                self._training_checkpoint_idx = -1
                from footballcoach.rules_ai import StopWhenIdleAI
                player.ai = StopWhenIdleAI()
                return
            self._training_trainer_cache[ckpt_path] = trainer

        from footballcoach.rules_ai import HybridPlayerAI
        player.ai = HybridPlayerAI(trainer._sample_action, max_episode_s=1e9, task_phase=self._ui_task_phase())
        self._log(LogLevel.INFO, f"Training mode: trainee -> neural ({Path(ckpt_path).name})")

    def _ui_task_phase(self):
        """Task phase for the running scenario's neural players (see
        curriculum.envs.ui_task_phase); None outside a scenario."""
        from footballcoach.ai.curriculum.envs import ui_task_phase
        loop = getattr(self, "_scenario_loop", None)
        return ui_task_phase(loop.definition.key if loop is not None else None)

    def _opponent_trainer_for_scenario(self):
        """Trainer to drive a "neural" opponent roll in a balance scenario
        (see ``_wire_fresh_match``), or ``None`` if no checkpoint is
        available. Reuses the exact same checkpoint discovery/cache as the
        trainee's own `N`-hotkey neural toggle (``_training_checkpoints``/
        ``_training_trainer_cache``) -- always the LATEST discovered
        checkpoint (``[-1]``, see ``discover_all_phase1_checkpoints``'s own
        ordering guarantee), since there's no per-opponent checkpoint picker
        in the UI yet and "latest" is the most useful default.
        """
        if not self._training_checkpoints:
            self._training_checkpoints = scenarios.discover_all_phase1_checkpoints()
        if not self._training_checkpoints:
            return None
        ckpt_path = self._training_checkpoints[-1]
        trainer = self._training_trainer_cache.get(ckpt_path)
        if trainer is None:
            trainer, err = scenarios.load_trainer_for_ui(ckpt_path)
            if err:
                self._log(LogLevel.INFO, f"Neural opponent: failed to load {ckpt_path} ({err})")
                return None
            self._training_trainer_cache[ckpt_path] = trainer
        return trainer

    def _reset_training_positions(self) -> None:
        """Training mode: reposition the player to start after a goal."""
        from footballcoach.mathutils import Vector3

        assert self.match is not None
        player = self.match.players[0]
        player.position = Vector3(0, 0, 0)
        player.velocity = Vector3.zero()
        player.current_order = None
        self.match.ball.position = Vector3(3, 0, 0)
        self.match.ball.velocity = Vector3.zero()
        self.match.ball.possessed_by = None

    # -- menu layout ---------------------------------------------------------

    def _menu_items(self) -> list[tuple[str, str, str, pygame.Rect]]:
        """Returns (kind, key, label, screen_rect) for every clickable menu item.

        kind: 'training' | 'scenario' | 'header' (headers are non-clickable labels)

        Layout: two columns.  Left column = AI scenarios + Freeplay.
        Right column = Balance scenarios.
        """
        items: list[tuple[str, str, str, pygame.Rect]] = []
        col_w = 480
        row_h = 42
        header_h = 28
        margin = 60
        gap = 32  # gap between columns
        col1_x = margin
        col2_x = margin + col_w + gap

        # ── Left column ──────────────────────────────────────────────────────
        y1 = 110
        items.append(("header", "", "── AI Scenarios ──", pygame.Rect(col1_x, y1, col_w, header_h)))
        y1 += header_h + 4
        ai_keys = {"phase1_neural_ai", "phase2_neural_attacker", "1v1_phase1"}
        for definition in scenarios.SCENARIOS:
            if definition.key in ai_keys:
                items.append(("scenario", definition.key, definition.label,
                               pygame.Rect(col1_x + 16, y1, col_w - 16, row_h - 6)))
                y1 += row_h

        y1 += 8
        items.append(("header", "", "── Freeplay ──", pygame.Rect(col1_x, y1, col_w, header_h)))
        y1 += header_h + 4
        items.append(("training", "", "Training mode (1 player + ball, free play)",
                       pygame.Rect(col1_x + 16, y1, col_w - 16, row_h - 6)))

        # ── Right column ─────────────────────────────────────────────────────
        y2 = 110
        items.append(("header", "", "── Balance Scenarios ──", pygame.Rect(col2_x, y2, col_w, header_h)))
        y2 += header_h + 4
        balance_keys = ai_keys  # skip AI entries already in left column
        for definition in scenarios.SCENARIOS:
            if definition.key not in balance_keys:
                items.append(("scenario", definition.key, definition.label,
                               pygame.Rect(col2_x + 16, y2, col_w - 16, row_h - 6)))
                y2 += row_h

        return items

    def _menu_item_at(self, pos: tuple[int, int]) -> tuple[str, str] | None:
        for kind, key, _label, rect in self._menu_items():
            if kind != "header" and rect.collidepoint(pos):
                return kind, key
        return None

    # -- drawing --------------------------------------------------------------

    def _draw(self) -> None:
        if self.screen == Screen.MENU:
            self._draw_menu()
        elif self.screen == Screen.SCENARIO_PARAMS:
            self._draw_params_screen()
        else:
            self._draw_match()

    def _draw_menu(self) -> None:
        self.surface.fill(style.HUD_BG)
        title = self.renderer.title_font.render("Football Coach", True, style.HUD_ACCENT)
        self.surface.blit(title, (60, 50))

        mouse_pos = pygame.mouse.get_pos()
        for kind, _key, label, rect in self._menu_items():
            if kind == "header":
                text = self.renderer.hud_font.render(label, True, (120, 130, 160))
                self.surface.blit(text, (rect.x, rect.y + (rect.height - text.get_height()) // 2))
            else:
                hovered = rect.collidepoint(mouse_pos)
                colour = style.HUD_ACCENT if hovered else style.HUD_TEXT
                pygame.draw.rect(self.surface, (50, 50, 65) if hovered else (38, 38, 52), rect, border_radius=6)
                text = self.renderer.hud_font.render(label, True, colour)
                self.surface.blit(text, (rect.x + 12, rect.y + (rect.height - text.get_height()) // 2))

        hint = self.renderer.hud_font.render("Esc to quit", True, style.HUD_TEXT)
        self.surface.blit(hint, (60, self.camera.screen_height - 40))

    def _value_prediction_line(self) -> str | None:
        """One HUD line with every NeuralPlayerAI-controlled player's latest
        value-head prediction -- e.g. "Value: trainee +0.42  opponent -0.10".

        ``last_transition["value"]`` is already computed every real decision
        by NeuralPlayerAI.apply() (rules_ai.py) for both live-play display
        and PPO rollout collection alike -- this just reads it, no extra
        forward pass. None (no line added) when no player has a neural
        controller yet, or no decision has happened yet this trial.
        """
        from footballcoach.rules_ai import NeuralPlayerAI
        parts = []
        for player in self.match.players:
            ai = getattr(player, "ai", None)
            if isinstance(ai, NeuralPlayerAI) and ai.last_transition is not None:
                parts.append(f"{player.player_id} {ai.last_transition['value']:+.2f}")
        return "Value: " + "  ".join(parts) if parts else None

    def _draw_match(self) -> None:
        assert self.match is not None and self.input_controller is not None
        if self.camera.zoomed:
            self.camera.follow(self.match.ball.position.x, self.match.ball.position.y)

        selected_id = self.input_controller.selected_player_id
        carrier_id = self.match.ball.possessed_by
        if not self.match.paused:
            # Stride and ball spin advance by the SIM time since the last frame, not 1/fps: the sim
            # runs `_sim_speed` match-seconds per real second, so a fixed per-frame step made them
            # play at 1/sim_speed of their true rate (see ui/sim_clock.py).
            sim_dt = self._animation_clock.delta(self.match, self.match.time_s)
            self.renderer.update_player_animations(self.match.players, sim_dt)
            self.renderer.update_ball_effects(self.match.ball, sim_dt)
            self.renderer.update_flag_flutter(sim_dt)
        # Pitch, then ball, with the goal's crossbar/net drawn over a ball that
        # is inside the goal and under one that is above it. Ball drawn before
        # players (not after) so a player standing over it -- e.g. the carrier
        # dribbling -- renders on top rather than the ball covering up the
        # (now much bigger/more detailed) player sprite.
        self.renderer.draw_pitch_and_ball(
            self.surface, self.match.pitch, self.match.ball, players=self.match.players, selected_id=selected_id,
        )

        # Draw the ball carrier last among players so they render on top of
        # every other player, per the design spec.
        ordered_players = sorted(self.match.players, key=lambda p: p.player_id == carrier_id)
        now_s = pygame.time.get_ticks() / 1000.0
        for player in ordered_players:
            pid = player.player_id
            action_icon = self._action_icons.active_icon(pid, now_s)
            self.renderer.draw_player(
                self.surface, player, action_icon=action_icon, legs=False,
            )

        kick_state = self.input_controller.kick_ui_state()
        if kick_state is not None:
            selected = self.input_controller.selected_player()
            if selected is not None:
                self.renderer.draw_kick_ui(
                    self.surface,
                    kick_state,
                    selected,
                    self.match.pitch.goal_height_m,
                    bottom_reserve_px=70 if self._pause_notification else 0,
                )

        hud_lines = [f"{self.mode_label}  [{self._fps_smooth:.0f} fps]"]
        speed_str = f"  ⚡{self._sim_speed:g}x" if self._sim_speed != 1.0 else ""
        paused_str = "PAUSED" if self.match.paused else f"Playing{speed_str}"
        if self._scenario_loop is not None:
            loop = self._scenario_loop
            if loop.max_trials > 0:
                hud_lines.append(f"Trial {loop.trial_count + 1}/{loop.max_trials}  |  {paused_str}")
            else:
                hud_lines.append(f"Trial {loop.trial_count + 1}  |  {paused_str}")
            o = loop.outcomes
            total = sum(o.values())
            if total > 0:
                win_key = loop.definition.win_outcome
                if win_key is not None:
                    # Same order as ppo_trainer._PHASE1_OUTCOME_KEYS / outcome_breakdown()
                    from footballcoach.ai.ppo.trainer_common import _PHASE1_OUTCOME_KEYS
                    known = {k for k, _ in _PHASE1_OUTCOME_KEYS}
                    parts = [f"{lbl}: {o.get(k, 0)}" for k, lbl in _PHASE1_OUTCOME_KEYS]
                    other = sum(v for k, v in o.items() if k not in known)
                    if other:
                        parts.append(f"Other: {other}")
                    pct = 100 * o.get(win_key, 0) // total
                    tally = "  ".join(parts) + f"  ({pct}% win)"
                else:
                    # Iterate whatever outcome keys are actually present
                    # instead of hardcoding a fixed set -- keeps this in sync
                    # with detect_trial_outcome()'s vocabulary automatically.
                    # Known keys use their short display label (canonical
                    # order); anything unrecognised still shows up, titled
                    # from its key, so a new/renamed outcome can never be
                    # silently dropped from the HUD.
                    from footballcoach.ai.env.outcome import RAW_OUTCOME_KEYS, RAW_OUTCOME_LABELS
                    ordered_keys = list(RAW_OUTCOME_KEYS) + [
                        k for k in o if k not in RAW_OUTCOME_KEYS
                    ]
                    parts = []
                    for key in ordered_keys:
                        count = o.get(key, 0)
                        if key in ("goal", "saved", "miss") or count:
                            label = RAW_OUTCOME_LABELS.get(key, key.replace("_", " ").title())
                            parts.append(f"{label}: {count}")
                    tally = "  ".join(parts)
                hud_lines.append(tally)
        else:
            left, right = self.match.scoreboard.left_goals, self.match.scoreboard.right_goals
            hud_lines.append(f"Score: LEFT {left} - {right} RIGHT  |  {paused_str}")
        if selected_id is not None:
            kick_st = self.input_controller.kick_ui_state()
            mode = self.input_controller.order_mode
            if kick_st is not None:
                hud_lines.append(f"Selected: {selected_id}  [KICK phase {kick_st.phase.name} - Esc cancels]")
            elif mode != OrderMode.MOVE:
                hud_lines.append(f"Selected: {selected_id}  [{mode.name} mode - Esc cancels]")
            else:
                hud_lines.append(f"Selected: {selected_id}")
        value_line = self._value_prediction_line()
        if value_line is not None:
            hud_lines.append(value_line)
        self.renderer.draw_hud_text(self.surface, hud_lines)
        self._draw_help_button()
        self._speed_minus_rect, self._speed_plus_rect = self.renderer.draw_speed_control(
            self.surface, self._sim_speed, self.help_button_rect.x - 12,
        )
        self._zoom_minus_rect, self._zoom_plus_rect = self.renderer.draw_zoom_control(
            self.surface, self.camera.zoom_factor, self._speed_minus_rect.x - 12,
        )
        self.renderer.draw_hotkey_bar(self.surface, self._hotkey_entries())
        panel_player = self.input_controller.panel_player()
        if panel_player is not None:
            self.renderer.draw_player_inspector(self.surface, panel_player)
        # Expose linger progress to the game-log renderer (0.0 = not lingering).
        if self._scenario_loop is not None and self._scenario_loop._pending_outcome is not None:
            loop = self._scenario_loop
            # "miss" is the only outcome that lingers for half the duration (see
            # detect_trial_outcome); everything else uses the full linger_s.
            total = loop.linger_s * 0.5 if loop._pending_outcome == "miss" else loop.linger_s
            self.game_log.linger_frac = loop._linger_remaining_s / max(total, 0.001)
            self.game_log.linger_outcome = loop._pending_outcome
            self.game_log.linger_rewards = loop._pending_terminal_rewards
        else:
            self.game_log.linger_frac = 0.0
            self.game_log.linger_outcome = None
            self.game_log.linger_rewards = None
        self.renderer.draw_game_log(self.surface, self.game_log, self.log_min_level, mouse_pos=pygame.mouse.get_pos(),
                                    expanded=self.log_expanded)
        if self._pause_notification:
            self.renderer.draw_pause_notification(self.surface, self._pause_notification)

        if self.show_help:
            self._draw_help_overlay()

    def _draw_params_screen(self) -> None:
        ui = self._scenario_params_ui
        if ui.definition is None:
            self.screen = Screen.MENU
            return
        defn = ui.definition
        all_params = list(defn.params) + scenarios.UNIVERSAL_PARAMS
        ui.button_rects, ui.dropdown_scroll, ui.scrollbar_geom = self.renderer.draw_scenario_params(
            self.surface,
            all_params,
            ui.values,
            title=f"Configure: {defn.label}",
            open_choice_param=ui.open_choice_param,
            open_choice_folder=ui.open_choice_folder,
            dropdown_scroll=ui.dropdown_scroll,
            type_ahead_query=ui.type_ahead_buffer,
            page_scroll=ui.page_scroll,
        )
        ui.page_scroll = getattr(self.renderer, "params_page_scroll", ui.page_scroll)

    def _draw_help_button(self) -> None:
        self.help_button_rect = pygame.Rect(self.camera.screen_width - 100, 8, 90, 32)
        mouse_pos = pygame.mouse.get_pos()
        hovered = self.help_button_rect.collidepoint(mouse_pos)
        pygame.draw.rect(self.surface, (50, 50, 65) if not hovered else (70, 70, 90), self.help_button_rect, border_radius=6)
        label = self.renderer.hud_font.render("Help (H)", True, style.HUD_ACCENT)
        self.surface.blit(
            label,
            (
                self.help_button_rect.centerx - label.get_width() // 2,
                self.help_button_rect.centery - label.get_height() // 2,
            ),
        )

    def _draw_help_overlay(self) -> None:
        overlay = pygame.Surface((self.camera.screen_width, self.camera.screen_height), pygame.SRCALPHA)
        overlay.fill((10, 10, 15, 220))
        self.surface.blit(overlay, (0, 0))

        title = self.renderer.title_font.render("Controls", True, style.HUD_ACCENT)
        self.surface.blit(title, (60, 40))

        font = self.renderer.hud_font
        line_h = font.get_linesize() + 3
        top, bottom_margin, side, col_gap, block_gap = 100, 40, 60, 30, 10
        min_col_w = 440
        sw = self.camera.screen_width
        # As many columns as fit at min_col_w; sections flow down a column and
        # move to the next when one won't fit, so nothing runs off the bottom
        # at the default window size the way the old single list did.
        n_cols = max(1, (sw - 2 * side + col_gap) // (min_col_w + col_gap))
        col_w = (sw - 2 * side - col_gap * (n_cols - 1)) // n_cols
        key_w = min(max(font.size(k)[0] for _, rows in _HELP_SECTIONS for k, _ in rows) + 14, col_w // 2)
        desc_w = col_w - key_w

        blocks: list[list[tuple[str, str, str]]] = []
        for heading, rows in _HELP_SECTIONS:
            block = [("heading", heading, "")]
            for key, desc in rows:
                wrapped = _wrap_help_text(font, desc, desc_w)
                block.append(("row", key, wrapped[0]))
                block.extend(("cont", "", w) for w in wrapped[1:])
            blocks.append(block)

        max_y = self.camera.screen_height - bottom_margin
        col, y = 0, top
        for block in blocks:
            block_h = len(block) * line_h + block_gap
            if y > top and y + block_h > max_y and col < n_cols - 1:
                col, y = col + 1, top
            x = side + col * (col_w + col_gap)
            for kind, key, text in block:
                if kind == "heading":
                    self.surface.blit(font.render(key, True, style.HUD_ACCENT), (x, y))
                    rule_y = y + font.get_linesize() + 1
                    pygame.draw.line(self.surface, style.HOTKEY_DISABLED, (x, rule_y), (x + col_w - 10, rule_y))
                else:
                    if key:
                        self.surface.blit(font.render(key, True, style.HUD_ACCENT), (x, y))
                    self.surface.blit(font.render(text, True, style.HUD_TEXT), (x + key_w, y))
                y += line_h
            y += block_gap


    def _hotkey_entries(self) -> list[tuple[str, str, bool, bool]]:
        """Returns (key_label, action_label, enabled, active) for every hotkey.

        *enabled* controls brightness: True = player can use this right now,
        False = action not currently valid (no selection, no ball, etc.) and
        rendered dim.  *active* highlights the key in accent colour when it
        is the current transient mode (PASS / SHOOT).
        """
        ic = self.input_controller
        match = self.match
        if ic is None or match is None:
            return []
        selected = ic.selected_player()
        has_ball = selected is not None and match.ball.possessed_by == selected.player_id
        is_gk = selected is not None and selected.is_goalkeeper
        is_selected = selected is not None
        mode = ic.order_mode
        entries = [
            ("[Spc]", "Pause" if not match.paused else "Resume", True, False),
            ("[P]",   "Pass",   has_ball,    mode == OrderMode.PASS),
            ("[K]",   "Shoot",  has_ball,    mode == OrderMode.SHOOT),
            ("[S]",   "Save",   is_gk,       False),
            ("[X]",   "Stop",   is_selected, False),
            ("[RClk]", "Get Possession", is_selected, False),
            ("[Z]",   "Zoom",   True,        self.camera.zoomed),
            ("[H]",   "Help",   True,        self.show_help),
            ("[Esc]", "Menu",   True,        False),
        ]
        if self.is_training_mode:
            is_neural = self._training_checkpoint_idx != -1
            entries.insert(7, ("[N]", "Neural AI" if not is_neural else "Human", True, is_neural))
        return entries


def run_app() -> None:
    App().run()
