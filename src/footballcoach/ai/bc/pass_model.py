"""Small pass model: P(goal), P(teammate receives) for a kick (yaw, pitch,
power) by the ball carrier, and P(goal) of the carrier's own play
(agent_plans/passing_2v2.md).

Trained offline on searched and played-out passes of the 2v2 trial (the
receiver's run rules-driven). ``PassModel.choose`` samples many kicks around
the receiver, refines the best and returns the preferred kick when its
(pessimistic) goal chance beats the carrier's own play by ``margin``, else None.
Used as the ball carrier's teacher in the distill refit
(role_experts.PassModelExpert, config ``distill_pretrain.pass_teacher``).

2v2 phase-2 trials only: exactly the players attacker, attacker_2, defender,
keeper. Features are in the attacking frame (the carrier's team attacks +x).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

KICK_SPEED_MAX_MPS = 32.0     # feature scale only (as trained), not a physics limit
GRAVITY = 9.81
SLOTS = ("carrier", "mate", "defender", "keeper")


class PassNet(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        self.n = nn.Sequential(
            nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.n((x - self.mu) / self.sd)


def state_features(players: dict, sign: int, beyond_line_m: float, time_s: float, half_length: float) -> tuple:
    """(features, {slot: (x, y, vx, vy)} in the attacking frame). ``players``:
    slot -> Player; must match the offline trainer's layout."""
    import dataclasses
    frame = {s: (sign * p.position.x, sign * p.position.y, sign * p.velocity.x, sign * p.velocity.y)
             for s, p in players.items()}
    ax, ay = frame["carrier"][:2]
    f: list[float] = []
    for s in SLOTS:
        x, y, vx, vy = frame[s]
        p = players[s]
        h = p.heading_rad + (0.0 if sign > 0 else math.pi)
        at = {k: float(v) for k, v in dataclasses.asdict(p.attributes).items() if isinstance(v, (int, float))}
        f += [(x - ax) / 20, (y - ay) / 20, vx / 8, vy / 8, math.cos(h), math.sin(h), (half_length - x) / 30, y / 20,
              math.hypot(x - ax, y - ay) / 20, math.hypot(half_length - x, y) / 30, p.stamina]
        f += [at[k] for k in sorted(at)]
    f += [beyond_line_m / 10, time_s / 10]
    return np.array(f, np.float32), frame


def kick_features(frame: dict, yaw, pitch, power, sign: int, half_length: float) -> np.ndarray:
    """(N, F) features of N kicks (world yaw, pitch rad, power fraction)."""
    a = yaw + (0.0 if sign > 0 else np.pi)
    c, s = np.cos(a), np.sin(a)
    ax, ay, avx, avy = frame["carrier"]
    sp = power * KICK_SPEED_MAX_MPS * np.cos(pitch)
    flight = 2 * power * KICK_SPEED_MAX_MPS * np.sin(pitch) / GRAVITY
    gx = half_length - ax
    f = [c, s, pitch, power, np.sin(pitch) * power * KICK_SPEED_MAX_MPS / 10, sp / 20, flight, sp * flight / 20,
         avx * c / 8 + avy * s / 8,
         (np.where(c > .05, ay + s / np.maximum(c, .05) * gx, 99 * np.sign(s)) / 20).clip(-3, 3)]
    for slot in SLOTS[1:]:
        x, y, vx, vy = frame[slot]
        dx, dy = x - ax, y - ay
        al, pe = dx * c + dy * s, -dx * s + dy * c
        va, vp = vx * c + vy * s, -vx * s + vy * c
        t = np.clip(al / np.maximum(sp, 2), 0, 3)
        f += [al / 20, pe / 10, va / 8, vp / 8, t, np.abs(pe) / 10, (pe + vp * t) / 10, np.abs(pe + vp * t) / 10,
              np.arctan2(pe, al)]
    return np.stack([np.broadcast_to(np.asarray(z, np.float32), np.shape(yaw)) for z in f], 1).astype(np.float32)


class PassModel:
    def __init__(self, path: str) -> None:
        d = torch.load(path, map_location="cpu", weights_only=True)

        def net(sd):
            m = PassNet(sd["mu"].shape[0], sd["n.8.weight"].shape[0], sd["n.0.weight"].shape[0])
            m.load_state_dict(sd)
            return m.eval()
        self.kick_nets = [net(x) for x in d["K"]]
        self.own_nets = [net(x) for x in d["O"]]

    @torch.no_grad()
    def choose(self, players: dict, sign: int, beyond_line_m: float, time_s: float, half_length: float,
               half_width: float, rng: np.random.Generator, *, margin: float, pessimism: float = 1.0,
               min_receive_prob: float = 0.0, n_samples: int = 1500,
               max_pitch_deg: Optional[float] = None, always: bool = False) -> Optional[dict]:
        """The preferred kick {"yaw", "pitch", "power", "p_goal", "p_receive",
        "p_own", "score"} (world yaw; score = p_goal - p_own), or None to leave
        the carrier to his own play. ``always``: return the best kick even when
        it does not beat the carrier's own play by ``margin`` (soft labels,
        PassModelExpert ``soft_temperature``).
        ``max_pitch_deg``: only kicks up to this elevation (None = flat ones and
        chips up to 40 deg): flat-only keeps ~95% of the value and the label no
        longer jumps between two kinds of pass (agent_plans/passing_2v2.md)."""
        sf, frame = state_features(players, sign, beyond_line_m, time_s, half_length)
        p_own = float(torch.stack([torch.sigmoid(m(torch.tensor(sf)[None])) for m in self.own_nets]).mean())
        mate, me = players["mate"].position, players["carrier"].position
        gx = sign * half_length
        ux, uy = gx - mate.x, -mate.y
        n = math.hypot(ux, uy) or 1.0
        ux, uy = ux / n, uy / n
        ahead, side = rng.uniform(-3, 18, n_samples), rng.uniform(-8, 8, n_samples)
        yaw = np.arctan2(mate.y + ahead * uy + side * ux - me.y, mate.x + ahead * ux - side * uy - me.x)
        if max_pitch_deg is None:
            max_pitch = .7
            pitch = np.radians(np.where(rng.random(n_samples) < .65, rng.uniform(0, 4, n_samples),
                                        rng.uniform(8, 40, n_samples)))
        else:
            max_pitch = math.radians(max_pitch_deg)
            pitch = rng.uniform(0, max_pitch, n_samples)
        power = rng.uniform(.12, .85, n_samples)
        state = np.append(sf, 1.0).astype(np.float32)   # 1 = the receiver's run is rules-driven

        def score(yaw, pitch, power):
            acc = []
            for dy in (-.04, 0.0, .04):      # average over small aim errors
                k = kick_features(frame, yaw + dy, pitch, power, sign, half_length)
                x = torch.tensor(np.concatenate([np.tile(state, (len(yaw), 1)), k], 1))
                acc.append(torch.stack([torch.sigmoid(m(x)) for m in self.kick_nets]))
            e = torch.stack(acc).mean(0)
            mean = e.mean(0)
            goal = mean[:, 0] - pessimism * e[:, :, 0].std(0)
            return torch.where(mean[:, 1] >= min_receive_prob, goal, goal - 1.0).numpy(), mean[:, 1].numpy()

        goal, _ = score(yaw, pitch, power)
        top = np.argsort(-goal)[:40]
        k = len(top) * 10
        yaw = np.concatenate([yaw[top], np.repeat(yaw[top], 10) + rng.normal(0, .05, k)])
        pitch = np.concatenate([pitch[top], np.clip(np.repeat(pitch[top], 10) + rng.normal(0, .04, k), 0, max_pitch)])
        power = np.concatenate([power[top], np.clip(np.repeat(power[top], 10) * np.exp(rng.normal(0, .12, k)), .1, .9)])
        goal, receive = score(yaw, pitch, power)
        b = int(goal.argmax())
        if goal[b] - p_own <= margin and not always:
            return None
        return {"yaw": float(yaw[b]), "pitch": float(pitch[b]), "power": float(power[b]), "p_goal": float(goal[b]),
                "p_receive": float(receive[b]), "p_own": p_own, "score": float(goal[b] - p_own)}


@lru_cache(maxsize=2)
def load_pass_model(path: str) -> PassModel:
    return PassModel(path)
