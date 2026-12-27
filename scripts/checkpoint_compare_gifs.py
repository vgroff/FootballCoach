#!/usr/bin/env python3
"""Side-by-side GIFs of two checkpoints playing the SAME episodes (same seed, deterministic actions).

Rendered with the game's own Renderer drawing offscreen (SDL dummy driver), so frames look like the UI.

Two steps:
  1. Screen: run both checkpoints on N seeds, recording each episode's outcome and possession
     sequence (cheap, no rendering).
  2. Render: pick seeds by --select, re-run just those (episodes are reproducible from the seed under
     deterministic actions; the script checks the re-run's outcome matches the screen) and write one
     GIF per seed, old on the left, new on the right.

Examples::

    # Episodes where the new net completes an attacker<->attacker_2 pass and scores but the old one didn't score
    uv run python scripts/checkpoint_compare_gifs.py \\
        --old checkpoints/phase2_run117/checkpoint9.pt --old-label "run117 ckpt9" \\
        --new checkpoints/phase2_run121/checkpoint155.pt --new-label "run121 ckpt155" \\
        --spec attackers_vs_rules_2v2 --n-seeds 250 --select pass_improved --max-gifs 3 --out results/gifs

    # Specific seeds, no screening
    uv run python scripts/checkpoint_compare_gifs.py --old A.pt --new B.pt --seeds 70122 70066 --out results/gifs

--select: pass_improved (default; new passes + goal, old no goal), improved (new goal, old no goal),
regressed (old goal, new no goal), differ (outcomes differ), any,
counter_goal (phase 3: new conceded, old did not).
Spec names are phase eval_specs names (e.g. attackers_vs_rules_2v2, all_neural_2v2). Single process.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PASS_PAIR = {"attacker", "attacker_2"}
TICKS_PER_FRAME = 2  # 0.04 s sim ticks -> 0.08 s frames, played back at real time


def count_passes(seq: list[str]) -> int:
    """Completed passes: consecutive holders are the two attackers (no opponent holding in between)."""
    return sum({a, b} == PASS_PAIR for a, b in zip(seq, seq[1:]))


def run_episode(trainer, phase, spec, seed, on_new_match=None, on_tick=None):
    """Play one seeded episode with deterministic actions. Returns (possession sequence, outcome)."""
    from footballcoach.ai.curriculum.envs import build_role_env
    from footballcoach.ai.eval.seeded_eval import run_seeded_evaluation

    controllers = dict(spec["controllers"])
    weights = {role: {controllers[role]: 1} for role in set(phase.roles.values())}
    cur: dict = {}
    st = {"m": None, "seq": []}

    def note_holder(m):
        h = m.ball.possessed_by
        if h is not None and (not st["seq"] or st["seq"][-1] != h):
            st["seq"].append(h)

    def factory(s, _swap):
        env = build_role_env(phase, controller_weights=weights)
        env.controller_overrides = controllers
        env.scenario_kwargs = {**env.scenario_kwargs, **dict(spec.get("scenario_kwargs") or {}), "seed": s}
        cur["env"] = env
        return env

    def policy(obs, **_kw):
        m = cur["env"]._loop.match
        if st["m"] is not m:
            if st["m"] is not None:
                raise RuntimeError("more than one match in a single-seed episode")
            st["m"] = m
            orig = m.step

            def step(*a, **k):
                orig(*a, **k)
                note_holder(m)
                if on_tick is not None:
                    on_tick(m)
            m.step = step
            note_holder(m)
            if on_new_match is not None:
                on_new_match(m)
        return trainer._sample_action(obs, deterministic=True)

    r = run_seeded_evaluation(factory, policy, [seed], repeats_per_seed=1, win_outcome="goal")
    return st["seq"], list(r.outcomes_list)[0]


class FrameRecorder:
    """Renders the live match offscreen every TICKS_PER_FRAME ticks, cropped to the attacking half."""

    def __init__(self, crop_from_x_m: float, pixels_per_metre: float):
        self.crop_from_x_m, self.ppm = crop_from_x_m, pixels_per_metre
        self.frames = []
        self._k = 0

    def start(self, m):
        import pygame
        from footballcoach.ui.camera import Camera
        from footballcoach.ui.renderer import Renderer
        self.cam = Camera.fit_to_pitch(m.pitch, pixels_per_metre=self.ppm, margin_px=20)
        self.renderer = Renderer(self.cam)
        self.surf = pygame.Surface((self.cam.screen_width, self.cam.screen_height))
        self._draw(m)

    def tick(self, m):
        self._k += 1
        if self._k % TICKS_PER_FRAME == 0:
            self._draw(m)

    def _draw(self, m):
        import pygame
        from PIL import Image
        r, dt = self.renderer, m.dt_s * TICKS_PER_FRAME
        r.update_player_animations(m.players, dt)
        r.update_ball_effects(m.ball, dt)
        r.update_flag_flutter(dt)
        r.draw_pitch_and_ball(self.surf, m.pitch, m.ball, players=m.players)
        for p in sorted(m.players, key=lambda p: p.player_id == m.ball.possessed_by):  # carrier on top
            r.draw_player(self.surf, p, legs=False)
        img = Image.frombytes("RGB", self.surf.get_size(), pygame.image.tobytes(self.surf, "RGB"))
        x0 = int(self.cam.offset_x + (m.pitch.length_m / 2 + self.crop_from_x_m) * self.cam.pixels_per_metre)
        self.frames.append(img.crop((max(0, x0), 0, img.width, img.height)))


def caption(img, title, sub):
    from PIL import Image, ImageDraw, ImageFont
    out = Image.new("RGB", (img.width, img.height + 44), (25, 25, 25))
    out.paste(img, (0, 44))
    d = ImageDraw.Draw(out)
    try:
        f1, f2 = ImageFont.truetype("arialbd.ttf", 18), ImageFont.truetype("arial.ttf", 14)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((8, 3), title, fill=(255, 255, 255), font=f1)
    d.text((8, 25), sub, fill=(200, 200, 200), font=f2)
    return out


def write_gif(panels, path, scale, hold_frames=15):
    from PIL import Image
    n = max(len(p) for p in panels)
    w, h = panels[0][0].width, panels[0][0].height
    frames = []
    for i in range(n + hold_frames):
        c = Image.new("RGB", (len(panels) * w + 6 * (len(panels) - 1), h), (0, 0, 0))
        for j, p in enumerate(panels):
            c.paste(p[min(i, len(p) - 1)], (j * (w + 6), 0))
        frames.append(c.resize((int(c.width * scale), int(c.height * scale))).quantize(colors=128))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * 0.04 * TICKS_PER_FRAME),
                   loop=0, optimize=True)


SELECTORS = {
    "pass_improved": lambda o, n: count_passes(n[0]) > 0 and n[1] == "goal" and o[1] != "goal",
    "improved": lambda o, n: n[1] == "goal" and o[1] != "goal",
    "regressed": lambda o, n: o[1] == "goal" and n[1] != "goal",
    "differ": lambda o, n: o[1] != n[1],
    "any": lambda o, n: True,
    # Phase 3 play-out: the team that started without the ball scored (outcome "conceded");
    # render with a negative --crop-from-x (e.g. -53) so the counter-attack stays in frame.
    "counter_goal": lambda o, n: n[1] == "conceded" and o[1] != "conceded",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old-label", default=None)
    ap.add_argument("--new-label", default=None)
    ap.add_argument("--phase", type=int, default=2)
    ap.add_argument("--spec", default="attackers_vs_rules_2v2")
    ap.add_argument("--seeds", type=int, nargs="*", help="render these seeds directly (skips screening)")
    ap.add_argument("--n-seeds", type=int, default=250)
    ap.add_argument("--seed-start", type=int, default=70000)
    ap.add_argument("--select", choices=sorted(SELECTORS), default="pass_improved")
    ap.add_argument("--max-gifs", type=int, default=3)
    ap.add_argument("--crop-from-x", type=float, default=8.0, help="left edge, metres into the attacking half")
    ap.add_argument("--ppm", type=float, default=12.0, help="render pixels per metre")
    ap.add_argument("--scale", type=float, default=2 / 3, help="final GIF downscale")
    ap.add_argument("--out", default="results/gifs")
    a = ap.parse_args(argv)

    import pygame
    import torch
    from footballcoach.ai.curriculum.phases import PHASES_BY_ID
    from footballcoach.ai.ppo.ppo_trainer import PPOTrainer

    torch.set_num_threads(1)
    phase = PHASES_BY_ID[a.phase]
    spec = next(s for s in phase.eval_specs if s["name"] == a.spec)
    nets = [(a.old_label or Path(a.old).parent.name + "/" + Path(a.old).stem, PPOTrainer.load_for_inference(Path(a.old))),
            (a.new_label or Path(a.new).parent.name + "/" + Path(a.new).stem, PPOTrainer.load_for_inference(Path(a.new)))]

    screened: dict[int, list] = {}
    if a.seeds:
        seeds = a.seeds
    else:
        pick = SELECTORS[a.select]
        seeds = []
        for s in range(a.seed_start, a.seed_start + a.n_seeds):
            screened[s] = [run_episode(tr, phase, spec, s) for _, tr in nets]
        for i, (lab, _) in enumerate(nets):
            res = [v[i] for v in screened.values()]
            print(f"{lab}: goals {sum(r[1] == 'goal' for r in res)}/{len(res)}, "
                  f"episodes with a pass {sum(count_passes(r[0]) > 0 for r in res)}/{len(res)}")
        matches = [s for s, (o, n) in screened.items() if pick(o, n)]
        print(f"--select {a.select}: {len(matches)} of {len(screened)} seeds match")
        seeds = matches[: a.max_gifs]

    pygame.init()
    pygame.display.set_mode((1, 1))
    os.makedirs(a.out, exist_ok=True)
    for s in seeds:
        panels = []
        for i, (lab, tr) in enumerate(nets):
            rec = FrameRecorder(a.crop_from_x, a.ppm)
            seq, outcome = run_episode(tr, phase, spec, s, on_new_match=rec.start, on_tick=rec.tick)
            if s in screened and (seq, outcome) != tuple(screened[s][i]):
                print(f"  WARNING seed {s} {lab}: re-run differs from screen ({screened[s][i]} -> {(seq, outcome)})")
            print(f"seed {s} {lab}: {outcome}, holders {seq}")
            sub = f"outcome: {outcome.replace('_', ' ')}   passes: {count_passes(seq)}"
            panels.append([caption(f, lab, sub) for f in rec.frames])
        path = os.path.join(a.out, f"compare_seed{s}.gif")
        write_gif(panels, path, a.scale)
        print(f"  wrote {path} ({os.path.getsize(path) // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
