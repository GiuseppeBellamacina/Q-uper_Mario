"""Environment creation and wrappers for Super Mario Bros.

Supports progressive levels: when Mario clears a stage, the env advances.
If he dies, it resets to 1-1.
"""
import gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
import numpy as np
import torch
from gym.spaces import Box
from gym.wrappers import FrameStack
from nes_py.wrappers import JoypadSpace
from torchvision import transforms as T

# All 32 worlds in order (8 worlds × 4 stages)
ALL_LEVELS = [
    f"SuperMarioBros-{w}-{s}-v0" for w in range(1, 9) for s in range(1, 5)
]


class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        for _ in range(self._skip):
            obs, reward, done, trunk, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, trunk, info


class GrayScaleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        obs_shape = self.observation_space.shape[:2]
        self.observation_space = Box(low=0, high=255, shape=obs_shape, dtype=np.uint8)

    def permute_orientation(self, observation):
        observation = np.transpose(observation, (2, 0, 1))
        return torch.tensor(observation.copy(), dtype=torch.float)

    def observation(self, observation):
        observation = self.permute_orientation(observation)
        return T.Grayscale()(observation)


class ResizeObservation(gym.ObservationWrapper):
    def __init__(self, env, shape):
        super().__init__(env)
        self.shape = (shape, shape) if isinstance(shape, int) else tuple(shape)
        obs_shape = self.shape + self.observation_space.shape[2:]
        self.observation_space = Box(low=0, high=255, shape=obs_shape, dtype=np.uint8)

    def observation(self, observation):
        transforms = T.Compose([T.Resize(self.shape, antialias=True), T.Normalize(0, 255)])
        return transforms(observation).squeeze(0)


class ProgressiveLevelEnv(gym.Wrapper):
    """Wrapper that advances to the next level when Mario gets the flag.

    On death → reset to level 1-1.
    On flag  → advance to next level (reward bonus).
    """

    LEVEL_CLEAR_BONUS = 500.0

    def __init__(self, env_factory, levels=None):
        self._levels = levels or ALL_LEVELS
        self._factory = env_factory
        self._level_idx = 0
        self._active_level = self._levels[0]
        env = self._factory(self._active_level)
        super().__init__(env)
        self.current_level = self._active_level
        self.highest_level_reached = 0

    def _swap_env(self, level_idx):
        """Only create a new env (and window) when the level actually changes."""
        self._level_idx = level_idx
        self.current_level = self._levels[self._level_idx]
        if self.current_level != self._active_level:
            # Close old env to free the window
            try:
                self.env.close()
            except Exception:
                pass
            self._active_level = self.current_level
            self.env = self._factory(self._active_level)
        return self.env.reset()

    def reset(self, **kwargs):
        return self._swap_env(self._level_idx)

    def step(self, action):
        obs, reward, done, trunc, info = self.env.step(action)
        info["level"] = self.current_level
        info["level_idx"] = self._level_idx

        if info.get("flag_get", False):
            reward += self.LEVEL_CLEAR_BONUS
            info["level_cleared"] = True
            if self._level_idx < len(self._levels) - 1:
                self._level_idx += 1
                self.highest_level_reached = max(self.highest_level_reached, self._level_idx)
                self.current_level = self._levels[self._level_idx]
                info["next_level"] = self.current_level
            done = True  # end episode, next reset will load new level
        elif done:
            # Mario died → restart from 1-1
            info["level_cleared"] = False
            self._level_idx = 0
            self.current_level = self._levels[0]

        return obs, reward, done, trunc, info


def _make_base_env(level, render_mode="rgb", actions=None):
    """Create a base (unwrapped) env for a given level."""
    if actions is None:
        # Extended action set: adds left, crouch, sprint, etc.
        actions = COMPLEX_MOVEMENT

    if gym.__version__ < "0.26":
        env = gym_super_mario_bros.make(level, new_step_api=True)
    else:
        env = gym_super_mario_bros.make(
            level, render_mode=render_mode, apply_api_compatibility=True
        )
    return JoypadSpace(env, actions)


def _wrap_env(env, skip=4, shape=84, num_stack=4):
    """Apply standard preprocessing wrappers."""
    env = SkipFrame(env, skip=skip)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=shape)
    if gym.__version__ < "0.26":
        env = FrameStack(env, num_stack=num_stack, new_step_api=True)
    else:
        env = FrameStack(env, num_stack=num_stack)
    return env


def make_env(level="SuperMarioBros-1-1-v0", render_mode="rgb"):
    """Create a single-level wrapped environment."""
    env = _make_base_env(level, render_mode=render_mode)
    return _wrap_env(env)


def make_progressive_env(render_mode="rgb", levels=None):
    """Create a progressive multi-level environment.

    Mario advances through levels on flag_get. Dies → back to 1-1.
    """
    def factory(level):
        return _wrap_env(_make_base_env(level, render_mode=render_mode))

    return ProgressiveLevelEnv(factory, levels=levels)


# ---------------------------------------------------------------------------
# Parallel (vectorized) environments via subprocess workers
# ---------------------------------------------------------------------------
import multiprocessing as _mp
import multiprocessing.connection


def _worker(remote: _mp.connection.Connection, parent_remote: _mp.connection.Connection, env_fn):
    """Subprocess worker that runs a single environment."""
    parent_remote.close()
    # Apply patches inside the subprocess
    from src.patches import apply_all as _apply
    _apply()

    env = env_fn()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, done, trunc, info = env.step(data)
                if done:
                    obs = env.reset()
                remote.send((obs, reward, done, trunc, info))
            elif cmd == "reset":
                obs = env.reset()
                remote.send(obs)
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "action_space":
                remote.send(env.action_space)
            else:
                raise ValueError(f"Unknown command: {cmd}")
    except EOFError:
        env.close()


class SubprocVecEnv:
    """Run N environments in parallel subprocesses.

    Automatically resets each env when done (info still has the terminal info).
    """

    def __init__(self, env_fns):
        self.n_envs = len(env_fns)
        self.waiting = False

        # Use 'spawn' on Windows to avoid fork issues
        ctx = _mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(
            *[ctx.Pipe() for _ in range(self.n_envs)]
        )
        self.ps = []
        for wr, env_fn in zip(self.work_remotes, env_fns):
            p = ctx.Process(target=_worker, args=(wr, self.remotes[0], env_fn), daemon=True)
            p.start()
            self.ps.append(p)
        for wr in self.work_remotes:
            wr.close()

        # Cache action space
        self.remotes[0].send(("action_space", None))
        self.action_space = self.remotes[0].recv()

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        return [remote.recv() for remote in self.remotes]

    def step(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, dones, truncs, infos = zip(*results)
        return list(obs), list(rewards), list(dones), list(truncs), list(infos)

    def close(self):
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=5)


class _EnvFactory:
    """Picklable callable that creates a wrapped Mario env (needed for spawn on Windows)."""

    def __init__(self, level="SuperMarioBros-1-1-v0", render_mode="rgb"):
        self.level = level
        self.render_mode = render_mode

    def __call__(self):
        return _wrap_env(_make_base_env(self.level, render_mode=self.render_mode))


def make_vec_env(n_envs=8, render_mode="rgb"):
    """Create N parallel single-level environments (level 1-1, auto-reset on death)."""
    return SubprocVecEnv([_EnvFactory(render_mode=render_mode) for _ in range(n_envs)])
