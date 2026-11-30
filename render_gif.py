"""Render a policy (or the do-nothing baseline) as an animated GIF.

Usage:
  python render_gif.py --policy policy.npz --out assets/trained.gif
  python render_gif.py --zero --out assets/untrained.gif

Draws the stick man with Pillow: torso, head, arms that swing against the
legs, ground markers every metre, and a camera that follows him.
"""
import argparse

import numpy as np
import gymnasium as gym
from PIL import Image, ImageDraw, ImageFont
import stick_walker  # noqa: F401
from stick_walker.env import StickWalkerEnv

W, H, SCALE = 640, 360, 130  # px, px, px per metre
GROUND_Y = 290


def frame_image(env: StickWalkerEnv, title: str, step: int):
    img = Image.new("RGB", (W, H), (250, 250, 247))
    d = ImageDraw.Draw(img)
    cam_x = env.x - 1.2  # camera follows, he stays left-of-centre

    def px(p):
        return ((p[0] - cam_x) * SCALE, GROUND_Y - p[1] * SCALE)

    # Ground + metre markers
    d.line([(0, GROUND_Y), (W, GROUND_Y)], fill=(90, 90, 90), width=3)
    first = int(np.floor(cam_x))
    for m in range(first, first + 7):
        gx = (m - cam_x) * SCALE
        d.line([(gx, GROUND_Y), (gx, GROUND_Y + 8)], fill=(90, 90, 90), width=2)
        d.text((gx - 4, GROUND_Y + 12), f"{m}m", fill=(110, 110, 110))
    pts = env.joint_positions()
    lw = 5
    # Far-side limbs (lighter)
    for side, col in (("R", (170, 170, 170)), ("L", (30, 30, 30))):
        d.line([px(pts["shoulder"]), px(pts[f"elbow_{side}"]),
                px(pts[f"hand_{side}"])], fill=col, width=lw, joint="curve")
        d.line([px(pts["hip"]), px(pts[f"knee_{side}"]),
                px(pts[f"foot_{side}"])], fill=col, width=lw, joint="curve")
    # Torso + head
    d.line([px(pts["hip"]), px(pts["shoulder"])], fill=(30, 30, 30), width=6)
    hx, hy = px(pts["head"])
    d.ellipse([hx - 13, hy - 13, hx + 13, hy + 13], outline=(30, 30, 30), width=4)
    d.text((14, 12), title, fill=(30, 30, 30))
    d.text((14, 32), f"step {step}   distance {env.x:.2f} m   "
                     f"lean {env.lean:+.2f}", fill=(90, 90, 90))
    return img


def rollout(policy_fn, seed=3, max_frames=220, every=2):
    env = gym.make("StickWalker-v0")
    obs, _ = env.reset(seed=seed)
    frames, done, step = [], False, 0
    while not done and len(frames) < max_frames:
        if step % every == 0:
            frames.append(frame_image(env.unwrapped, TITLE, step))
        obs, _, term, trunc, _ = env.step(policy_fn(obs))
        step += 1
        done = term or trunc
    frames.append(frame_image(env.unwrapped, TITLE, step))
    return frames, env.unwrapped.x, step


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=220)
    ap.add_argument("--duration", type=int, default=90)
    args = ap.parse_args()
    TITLE = args.title or ("StickWalker - untrained" if not args.policy
                           else "StickWalker - trained (CEM)")

    if args.policy:
        from train_cem import unpack
        if args.policy.endswith(".json"):
            import json
            with open(args.policy) as f:
                theta = np.array(json.load(f)["theta"])
        else:
            theta = np.load(args.policy)["theta"]
        Wm, bm = unpack(theta)
        fn = lambda o: np.tanh(Wm @ o + bm)  # noqa: E731
    elif args.random:
        rng = np.random.default_rng(0)
        fn = lambda o: rng.uniform(-1, 1, size=4)  # noqa: E731
    else:
        fn = lambda o: np.zeros(4)  # noqa: E731

    frames, dist, steps = rollout(fn, every=args.every,
                                  max_frames=args.max_frames)
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=args.duration, loop=0, optimize=True)
    print(f"wrote {args.out}: {len(frames)} frames, walked {dist:.2f} m "
          f"in {steps} steps")
