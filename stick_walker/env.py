"""StickWalkerEnv - a stick man learning to walk, as a Gymnasium env.

A deliberately small kinematic biped (no physics engine needed):

- Two legs (thigh + shin) hang from a hip; forward kinematics place the feet.
- The hip rides at the height of the longest leg, so at least one foot is
  always on the ground. A foot is "in contact" when it is at ground level.
- Walking emerges from the stance rule: while a foot is planted, its world
  position stays put, so as that leg sweeps backwards relative to the hip,
  the body is pushed forwards - exactly how a step propels you.
- Balance is real, though: the torso is an inverted pendulum. It topples
  unless the agent keeps stepping its feet under/ahead of the lean.

Observation (11): [lean, lean_vel, hip_L, knee_L, hip_R, knee_R,
                   hip_height, vx, sin(phase), cos(phase), has_contact]
Action (4): continuous joint moves for [hip_L, knee_L, hip_R, knee_R],
            each in [-1, 1], scaled to 0.20 rad per step.
Reward: +2.0 * forward_distance - 0.05 * |lean| - 0.001 * effort
        + 0.002 survival;  -10 and episode ends if he falls.
Episode: 500 steps (25 s at dt=0.05) unless he falls.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

L1, L2 = 0.50, 0.50       # thigh, shin (m)
DT = 0.05
MAX_STEPS = 500
MAX_JOINT_STEP = 0.20     # rad per step at |action| = 1
HIP_RANGE = (-1.2, 1.2)
KNEE_RANGE = (0.0, 1.8)   # knees only bend backwards, like yours
FALL_ANGLE = 0.9          # rad of lean he can survive
MIN_HIP_HEIGHT = 0.40     # below this he has collapsed
GAIT_FREQ = 1.4           # Hz, clock given to the policy in the obs


def foot_rel(hip, knee):
    """Foot position relative to the hip (x forwards, y up)."""
    fx = L1 * np.sin(hip) + L2 * np.sin(hip + knee)
    fy = -(L1 * np.cos(hip) + L2 * np.cos(hip + knee))
    return fx, fy


class StickWalkerEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 20}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        high = np.array([np.pi, 10, 1.2, 1.8, 1.2, 1.8, 1.2, 5, 1, 1, 1],
                        dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self._reset_state(seed=None)

    # -- internal ---------------------------------------------------------
    def _reset_state(self, seed):
        rng = np.random.default_rng(seed)
        self.lean = float(rng.uniform(-0.08, 0.08))
        self.lean_vel = 0.0
        # Start mid-stride, stance foot (R) planted under the hip.
        self.joints = np.array([0.40, 0.50, -0.05, 0.10], dtype=np.float64)
        self.x = 0.0
        self.vx = 0.0
        self.steps = 0
        self.phase = 0.0
        self._prev_fx, self._prev_contact, _ = self._feet()

    def _feet(self):
        """(relative foot xs, contact flags, hip height)."""
        fx_l, fy_l = foot_rel(self.joints[0], self.joints[1])
        fx_r, fy_r = foot_rel(self.joints[2], self.joints[3])
        hip_h = max(-fy_l, -fy_r)
        contact = np.array([abs(hip_h + fy_l) < 0.03,
                            abs(hip_h + fy_r) < 0.03])
        return np.array([fx_l, fx_r]), contact, hip_h

    def _obs(self):
        _, contact, hip_h = self._feet()
        return np.array([
            self.lean, self.lean_vel,
            self.joints[0], self.joints[1], self.joints[2], self.joints[3],
            hip_h, self.vx,
            np.sin(self.phase), np.cos(self.phase),
            1.0 if contact.any() else 0.0,
        ], dtype=np.float32)

    # -- Gymnasium API ----------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state(seed if seed is not None else
                          int(self.np_random.integers(0, 2**31)))
        return self._obs(), {"x": self.x}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # 1) Move the joints.
        self.joints = self.joints + action * MAX_JOINT_STEP
        self.joints[0] = np.clip(self.joints[0], *HIP_RANGE)
        self.joints[2] = np.clip(self.joints[2], *HIP_RANGE)
        self.joints[1] = np.clip(self.joints[1], *KNEE_RANGE)
        self.joints[3] = np.clip(self.joints[3], *KNEE_RANGE)

        # 2) Stance propulsion: feet planted in both frames pin the body.
        fx, contact, hip_h = self._feet()
        planted = contact & self._prev_contact
        if planted.any():
            dx = float(-np.mean((fx - self._prev_fx)[planted]))
            dx = float(np.clip(dx, -0.03, 0.05))  # <= 1 m/s forwards
        else:
            dx = 0.0
        self.x += dx
        self.vx = 0.8 * self.vx + 0.2 * (dx / DT)
        self._prev_fx, self._prev_contact = fx, contact

        # 3) Balance: inverted pendulum, caught by where the feet are.
        support = float(np.mean(fx[contact])) if contact.any() else 0.0
        lean_acc = (4.0 * np.sin(self.lean) - 9.0 * support
                    - 0.6 * self.lean_vel
                    + 0.30 * (action[0] - action[2]))
        self.lean_vel += lean_acc * DT
        self.lean += self.lean_vel * DT

        # 4) Clock + counters.
        self.phase += 2 * np.pi * GAIT_FREQ * DT
        self.steps += 1

        fallen = abs(self.lean) > FALL_ANGLE or hip_h < MIN_HIP_HEIGHT
        crouch = max(0.0, 0.85 - hip_h)  # discourage crawling exploits
        reward = (2.0 * dx - 0.05 * abs(self.lean) - 0.50 * crouch
                  - 0.001 * float(np.sum(action ** 2)) + 0.002)
        terminated = bool(fallen)
        if fallen:
            reward -= 10.0
        truncated = self.steps >= MAX_STEPS and not terminated
        info = {"x": self.x, "hip_height": hip_h, "fallen": fallen}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        fx, contact, hip_h = self._feet()
        pose = (f"x={self.x:5.2f}m lean={self.lean:+.2f} "
                f"hip_h={hip_h:.2f} joints={np.round(self.joints, 2)} "
                f"contact={'LR'[contact[0]] if contact[0] else ''}"
                f"{'R' if contact[1] else ''}")
        return pose

    def joint_positions(self):
        """World coordinates for drawing: dict of named (x, y) points."""
        fx, _, hip_h = self._feet()
        hip = np.array([self.x, hip_h])
        # Torso leans around the hip; head above it.
        torso_dir = np.array([np.sin(self.lean), np.cos(self.lean)])
        shoulder = hip + 0.55 * torso_dir
        head = hip + 0.72 * torso_dir
        pts = {"hip": hip, "shoulder": shoulder, "head": head}
        for side, (h, k) in (("L", self.joints[:2]), ("R", self.joints[2:])):
            knee = hip + np.array([L1 * np.sin(h), -L1 * np.cos(h)])
            _, fy = foot_rel(h, k)
            foot = np.array([hip[0] + (L1 * np.sin(h) + L2 * np.sin(h + k)),
                             hip_h + fy])
            pts[f"knee_{side}"] = knee
            pts[f"foot_{side}"] = foot
        # Arms swing opposite to the same-side leg.
        for side, h in (("L", self.joints[0]), ("R", self.joints[2])):
            swing = -0.6 * h
            elbow = shoulder + 0.28 * np.array([np.sin(swing), -np.cos(swing)])
            hand = elbow + 0.26 * np.array([np.sin(swing * 1.3),
                                            -np.cos(swing * 1.3)])
            pts[f"elbow_{side}"] = elbow
            pts[f"hand_{side}"] = hand
        return pts

    def close(self):
        pass
