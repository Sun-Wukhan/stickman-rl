from gymnasium.envs.registration import register

try:
    register(id="StickWalker-v0", entry_point="stick_walker.env:StickWalkerEnv")
except Exception:
    pass  # already registered on re-import

from stick_walker.env import StickWalkerEnv

__all__ = ["StickWalkerEnv"]
