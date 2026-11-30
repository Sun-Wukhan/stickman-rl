"""Train StickWalker-v0 with the Cross-Entropy Method (CEM).

The policy is linear:  action = tanh(W @ obs + b)   (48 parameters).
CEM is a simple, honest form of reinforcement learning: sample a
population of policies, keep the elites, refit the sampling distribution
to them, repeat. No gradients, no physics engine, runs in minutes on CPU.

Run:  python train_cem.py [--iterations 60] [--pop 64]
Saves: policy.npz (W, b) and training_curve.json
"""
import argparse
import json

import numpy as np
import gymnasium as gym
import stick_walker  # noqa: F401

OBS_DIM, ACT_DIM = 11, 4
PARAM_DIM = ACT_DIM * OBS_DIM + ACT_DIM


def unpack(theta):
    W = theta[:ACT_DIM * OBS_DIM].reshape(ACT_DIM, OBS_DIM)
    b = theta[ACT_DIM * OBS_DIM:]
    return W, b


def evaluate(theta, seeds):
    W, b = unpack(theta)
    env = gym.make("StickWalker-v0")
    returns, dists = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        total, done = 0.0, False
        info = {"x": 0.0}
        while not done:
            action = np.tanh(W @ obs + b)
            obs, r, term, trunc, info = env.step(action)
            total += r
            done = term or trunc
        returns.append(total)
        dists.append(info["x"])
    return float(np.mean(returns)), float(np.mean(dists))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    mean = np.zeros(PARAM_DIM)
    std = np.full(PARAM_DIM, 0.5)
    train_seeds = [1000 + i for i in range(3)]
    curve = []

    base_ret, base_dist = evaluate(mean, train_seeds)
    print(f"initial policy: return {base_ret:+.2f}, distance {base_dist:+.2f} m",
          flush=True)
    curve.append({"iteration": 0, "return": base_ret, "distance": base_dist})

    for it in range(1, args.iterations + 1):
        pop = rng.normal(mean, std, size=(args.pop, PARAM_DIM))
        scored = []
        for cand in pop:
            ret, dist = evaluate(cand, train_seeds)
            scored.append((ret, dist, cand))
        scored.sort(key=lambda t: t[0], reverse=True)
        elites = np.stack([c for _, _, c in scored[:args.elites]])
        mean = elites.mean(axis=0)
        std = elites.std(axis=0) + 0.02
        best_ret, best_dist = scored[0][0], scored[0][1]
        curve.append({"iteration": it, "return": best_ret,
                      "distance": best_dist})
        if it % 5 == 0 or it == 1:
            print(f"iter {it:>3}: best return {best_ret:+.2f}, "
                  f"distance {best_dist:+.2f} m", flush=True)

    np.savez("policy.npz", theta=mean)
    # Text copy of the same weights, so the policy can live in a plain
    # git repo (and on GitHub) without a binary file.
    with open("policy.json", "w") as f:
        json.dump({"theta": mean.tolist()}, f)
    with open("training_curve.json", "w") as f:
        json.dump(curve, f, indent=2)

    test_seeds = [2000 + i for i in range(20)]
    ret, dist = evaluate(mean, test_seeds)
    print(f"\nFINAL (20 unseen seeds): return {ret:+.2f}, "
          f"distance {dist:+.2f} m")
    print("Saved policy.npz and training_curve.json")


if __name__ == "__main__":
    main()
