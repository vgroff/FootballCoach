"""Offside (Law 11), the single source of truth for the engine and the AI.

Rules implemented (user's calls 2026-11-20 / 2026-11-26, see
agent_plans/pre_2v2_plan.md section 1):

- A player is in an OFFSIDE POSITION when he is strictly beyond the offside
  line in his attacking direction. The line is the furthest forward of:
  the second-last opponent (the goalkeeper counts as an opponent like any
  other), the ball, and the halfway line. So: level = onside; never offside
  in his own half; a player behind the ball is onside.
- Fewer than two opponents: each missing opponent counts as standing on the
  goal line being attacked, so with one opponent that opponent sets the line
  and with none nobody can be offside. (Real football always has the
  keeper; this only matters for small drills.)
- Judged at the moment the ball is played or touched by a TEAMMATE (any
  touch, not only "passes": the engine sees touches, not intent). A
  player's own touch never makes HIM offside.
- At that moment every teammate in an offside position becomes RESTRICTED
  (and a teammate now onside stops being restricted: re-judged each touch).
- A restriction is cleared when an opponent DELIBERATELY plays the ball
  (gains possession -- including a tackle win or a keeper's catch -- or
  kicks it). A deflection off an opponent, or a deliberate save (a parry;
  the engine has none yet), does not clear it.
- A restricted player who touches the ball is called offside.
  "Interfering with an opponent" without touching the ball is not modelled.

Restarts that exempt offside in the real law (goal kick, throw-in, corner)
do not exist in the engine yet; when they do, a restart touch must not
restrict anyone.

The Match owns the state (``OffsideState``) and routes every ball touch
through ``Match._on_ball_touched`` -> ``OffsideState.on_touch``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Optional

from footballcoach.entities.player import Player, Team

if TYPE_CHECKING:
    from footballcoach.mathutils import Vector3

# Touch kinds routed through Match._on_ball_touched.
TOUCH_POSSESSION = "possession"   # gained possession: pickup, tackle win, keeper catch (deliberate)
TOUCH_KICK = "kick"               # kicked the ball (deliberate)
TOUCH_DEFLECTION = "deflection"   # the ball bounced off him (not deliberate)
TOUCH_SAVE = "save"               # a parry / deliberate save (not deliberate for offside; no call site yet)
TOUCH_KINDS = frozenset({TOUCH_POSSESSION, TOUCH_KICK, TOUCH_DEFLECTION, TOUCH_SAVE})
# Touches that count as an opponent DELIBERATELY playing the ball (clear restrictions).
DELIBERATE_TOUCHES = frozenset({TOUCH_POSSESSION, TOUCH_KICK})
# Touches that release the ball from a teammate, i.e. the moment offside is
# judged. While a player carries the ball the decisive touch is the one that
# sends it away (a kick, or a deflection off him); gaining possession is not
# a judging moment since nobody else can play a held ball.
JUDGING_TOUCHES = frozenset({TOUCH_KICK, TOUCH_DEFLECTION})


def attacking_direction_sign(team: Team) -> int:
    """+1 if ``team`` scores at +x (the right goal), else -1."""
    return 1 if team == Team.LEFT else -1


def offside_line_x(players: Iterable[Player], attacking_team: Team, ball_x: float, half_length: float) -> float:
    """x of the offside line for ``attacking_team``: the furthest forward (in
    its attacking direction) of the second-last opponent, the ball and the
    halfway line. Missing opponents (fewer than two) count as standing on the
    attacked goal line."""
    sign = attacking_direction_sign(attacking_team)
    # u = position along the attacking direction; the attacked goal line is u = half_length.
    opp_u = sorted((sign * p.position.x for p in players if p.team != attacking_team), reverse=True)
    while len(opp_u) < 2:
        opp_u.insert(0, half_length)
    second_last_u = opp_u[1]
    line_u = max(second_last_u, sign * ball_x, 0.0)
    return sign * line_u


def distance_beyond_line(player_x: float, team: Team, line_x: float) -> float:
    """Signed distance (m) of a ``team`` player at ``player_x`` beyond that
    team's offside line ``line_x`` (from offside_line_x), along its attacking
    direction: > 0 = offside position, <= 0 = onside (level is 0)."""
    return attacking_direction_sign(team) * (player_x - line_x)


def offside_line_distance(player: Player, players: Iterable[Player], ball_x: float, half_length: float) -> float:
    """Signed distance (m) of ``player`` beyond the offside line of HIS team's
    attacking direction: > 0 = in an offside position, <= 0 = onside (level
    is 0). Negative in his own half by construction (the line is never behind
    halfway)."""
    line_x = offside_line_x(players, player.team, ball_x, half_length)
    return distance_beyond_line(player.position.x, player.team, line_x)


def is_offside_position(player: Player, players: Iterable[Player], ball_x: float, half_length: float) -> bool:
    """True if ``player`` is strictly beyond the offside line (see module docstring)."""
    return offside_line_distance(player, players, ball_x, half_length) > 0.0


@dataclass(frozen=True)
class OffsideCall:
    """An offside offence: ``player_id`` touched the ball while restricted."""
    player_id: str
    team: Team
    tick_index: int
    time_s: float
    touch_kind: str


@dataclass
class OffsideState:
    """Per-match offside bookkeeping (owned by Match, copied with it).

    ``restricted``: ids of players restricted by the last judging touch of a
    teammate (see the module docstring). ``call``: the first offside call of
    the match, or None; set once and kept (callers end the trial on it), the
    restricted set is cleared when it is made.
    """
    restricted: set[str] = field(default_factory=set)
    call: Optional[OffsideCall] = None

    def copy(self) -> "OffsideState":
        return OffsideState(restricted=set(self.restricted), call=self.call)

    def is_restricted(self, player_id: str) -> bool:
        return player_id in self.restricted

    def on_touch(
        self,
        toucher: Player,
        kind: str,
        players: list[Player],
        ball_position: "Vector3",
        half_length: float,
        tick_index: int,
        time_s: float,
    ) -> Optional[OffsideCall]:
        """Apply one touch of the ball by ``toucher``. Returns the new
        OffsideCall if this touch is an offside offence, else None."""
        if kind not in TOUCH_KINDS:
            raise ValueError(f"unknown touch kind {kind!r}")
        if toucher.player_id in self.restricted:
            new_call = OffsideCall(toucher.player_id, toucher.team, tick_index, time_s, kind)
            if self.call is None:
                self.call = new_call
            self.restricted.clear()
            return new_call
        if kind in DELIBERATE_TOUCHES:
            # An opponent of a restricted player deliberately plays the ball: released.
            self.restricted = {
                pid for pid in self.restricted
                if _team_of(players, pid) == toucher.team
            }
        if kind in JUDGING_TOUCHES:
            # Re-judge every teammate of the toucher at this touch.
            teammates = [p for p in players if p.team == toucher.team and p.player_id != toucher.player_id]
            self.restricted = {pid for pid in self.restricted if _team_of(players, pid) != toucher.team}
            self.restricted.update(
                p.player_id for p in teammates
                if is_offside_position(p, players, ball_position.x, half_length)
            )
        return None


def _team_of(players: Iterable[Player], player_id: str) -> Optional[Team]:
    for p in players:
        if p.player_id == player_id:
            return p.team
    return None
