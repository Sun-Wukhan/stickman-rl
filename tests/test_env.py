import numpy as np
import gymnasium as gym
import stick_walker  # noqa: F401
from gymnasium.utils.env_checker import check_env


def test_passes_gymnasium_checker():
    check_env(gym.make("StickWalker-v0").unwrapped, skip_render_check=True)


def test_reset_and_step_shapes():
    env = gym.make("StickWalker-v0")
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert "x" in info


def test_do_nothing_falls_over():
    """An inverted pendulum with no stepping should not survive."""
    env = gym.make("StickWalker-v0")
    env.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, _, term, trunc, _ = env.step(np.zeros(4))
        steps += 1
        done = term or trunc
    assert term and steps < 200  # fell, didn't time out


def test_trained_policy_walks():
    """The shipped CEM policy must beat the do-nothing baseline clearly."""
    import os
    import pytest
    from train_cem import unpack
    base = os.path.join(os.path.dirname(__file__), "..")
    npz = os.path.join(base, "policy.npz")
    js = os.path.join(base, "policy.json")
    if os.path.exists(npz):
        theta = np.load(npz)["theta"]
    elif os.path.exists(js):
        import json
        with open(js) as f:
            theta = np.array(json.load(f)["theta"])
    else:
        pytest.skip("no trained policy found")
    W, b = unpack(theta)
    env = gym.make("StickWalker-v0")
    dists = []
    for s in range(2000, 2010):
        obs, _ = env.reset(seed=s)
        done, info = False, {"x": 0.0}
        while not done:
            obs, _, term, trunc, info = env.step(np.tanh(W @ obs + b))
            done = term or trunc
        dists.append(info["x"])
    assert float(np.mean(dists)) > 1.0
