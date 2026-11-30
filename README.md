# StickWalker — a stick man learns to walk (reinforcement learning)

A tiny Gymnasium environment with a two-legged stick man, and an agent
that teaches itself to walk in it. No physics engine, no GPU: the whole
world is ~150 lines of NumPy kinematics, and training is a linear policy
improved by the Cross-Entropy Method (CEM).

## Before: he does nothing, and falls over

![Untrained stick man falling over](assets/untrained.gif)

## After: 120 iterations of CEM

![Trained stick man walking](assets/trained.gif)

He walks the full 25-second episode without falling: **17.1 m** on
average over 20 unseen start seeds, torso upright (hip height 0.98 m,
lean ≈ 0).

## Results (verified 30 Nov 2026)

| Policy | Mean return | Mean distance | Outcome |
|---|---|---|---|
| Do nothing | −10.46 | 0.00 m | Falls in ~37 steps |
| Random actions | ≈ −9.8 | ≈ 0.2 m | Falls quickly |
| **CEM-trained (this repo)** | **+31.38** | **17.11 m** | **Survives all 500 steps, 20/20 seeds** |

## How the world works

- **Legs** are two segments (thigh + shin) per side; forward kinematics
  place the feet. The hip rides at the height of the longest leg, so one
  foot is always planted.
- **Walking is stance propulsion:** while a foot is planted its world
  position stays put, so as that leg sweeps back relative to the hip,
  the body is pushed forward — the same mechanic as a real step.
- **Balance is an inverted pendulum:** the torso topples unless the
  agent keeps stepping its feet under (or ahead of) the lean. Standing
  still is a losing strategy; the do-nothing baseline proves it.
- **Observation (11):** lean, lean velocity, 4 joint angles, hip height,
  forward velocity, a gait clock (sin/cos), ground contact.
- **Actions (4):** continuous moves for hip/knee of each leg.
- **Reward:** +2.0 × forward distance, −0.05 × |lean|, −0.5 × crouch,
  −0.001 × effort, +0.002/step survival; **−10 and done if he falls.**

## The reward-hacking chapter (the honest part)

The first two trained versions did *not* learn to walk. They learned
to cheat:

1. **Scissor-sprint:** both legs swept backwards at once, harvesting
   stance propulsion until the joints hit their limits — 2.5 m, then
   collapse.
2. **Crouch-crawl:** knees fully bent, hip at 0.6 m, scuttling forward
   low and fast.

Both exploits died when the crouch penalty was raised so that crawling
costs as much as it earns. Only then did CEM find the real solution:
an upright, alternating gait. If you take one lesson from this repo,
take that one — *the agent optimises the reward you wrote, not the
behaviour you pictured.*

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest tests/ -q     # env checker + policy test
.venv/bin/python train_cem.py            # ~10 min on CPU, saves policy
.venv/bin/python render_gif.py --policy policy.json --out assets/trained.gif
.venv/bin/python render_gif.py --zero --out assets/untrained.gif
```

The trained policy ships as `policy.json` (48 numbers: a 4×11 weight
matrix + bias, `action = tanh(W·obs + b)`), with the full learning
curve in `training_curve.json`.

## Files

| File | What it is |
|---|---|
| `stick_walker/env.py` | The `StickWalker-v0` Gymnasium environment |
| `train_cem.py` | CEM trainer (the reference result above) |
| `train_ppo.py` | Optional PPO route via Stable-Baselines3, for comparison |
| `render_gif.py` | Pillow renderer that produced the GIFs above |
| `tests/test_env.py` | Gymnasium checker, fall test, trained-policy test |
| `policy.json` / `training_curve.json` | Trained weights + learning curve |

## Next steps

- Randomise the start pose and lean during training for a gait that
  recovers from pushes; add a `push` disturbance to the env.
- Longer legs / uneven ground height in the observation.
- Compare CEM vs PPO sample efficiency on the same reward.

Built with [Gymnasium](https://gymnasium.farama.org/) and NumPy.
