"""Optional: train StickWalker-v0 with PPO (Stable-Baselines3).

The CEM trainer (train_cem.py) is the dependency-light reference result
in the README. This script is the standard deep-RL route to the same
problem, for comparison:

    pip install stable-baselines3
    python train_ppo.py --timesteps 300000

Saves ppo_stickwalker.zip; evaluate it with render_gif.py by loading the
model instead of policy.npz (left as an exercise - or raise an issue).
"""
import argparse

import gymnasium as gym
import stick_walker  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=300_000)
    args = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    venv = make_vec_env("StickWalker-v0", n_envs=8)
    model = PPO("MlpPolicy", venv, verbose=1)
    model.learn(total_timesteps=args.timesteps)
    model.save("ppo_stickwalker")

    env = gym.make("StickWalker-v0")
    import numpy as np
    dists = []
    for s in range(20):
        obs, _ = env.reset(seed=3000 + s)
        done, info = False, {"x": 0.0}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        dists.append(info["x"])
    print(f"PPO final: mean distance {float(np.mean(dists)):.2f} m "
          f"over 20 episodes")


if __name__ == "__main__":
    main()
