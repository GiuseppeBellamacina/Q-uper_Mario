"""Record a video of Mario playing from a checkpoint.

Usage:
    python record_video.py --checkpoint checkpoints/.../mario_net_1.chkpt --output mario_gameplay.mp4
    python record_video.py --checkpoint checkpoints/.../mario_net_1.chkpt --output mario.gif --format gif
"""
import argparse

import numpy as np
import torch

from src.patches import apply_all

apply_all()

import gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym.wrappers import FrameStack

from src.environment import SkipFrame, GrayScaleObservation, ResizeObservation
from src.agent import Mario


def make_envs():
    """Return (wrapped_env for agent, raw_env for RGB frames)."""
    from src.environment import make_env

    wrapped = make_env(render_mode="rgb")

    if gym.__version__ < "0.26":
        raw = gym_super_mario_bros.make("SuperMarioBros-1-1-v0", new_step_api=True)
    else:
        raw = gym_super_mario_bros.make(
            "SuperMarioBros-1-1-v0", render_mode="rgb_array", apply_api_compatibility=True
        )
    raw = JoypadSpace(raw, [["right"], ["right", "A"]])
    return wrapped, raw


def parse_args():
    p = argparse.ArgumentParser(description="Record Mario gameplay video")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .chkpt file")
    p.add_argument("--output", type=str, default="mario_gameplay.mp4", help="Output file path")
    p.add_argument("--format", choices=["mp4", "gif"], default="mp4", help="Video format")
    p.add_argument("--max-steps", type=int, default=5000, help="Max steps per episode")
    p.add_argument("--fps", type=int, default=30, help="Video FPS")
    return p.parse_args()


def main():
    args = parse_args()

    wrapped_env, raw_env = make_envs()
    mario = Mario(state_dim=(4, 84, 84), action_dim=wrapped_env.action_space.n, save_dir=".")
    mario.load(args.checkpoint)
    mario.exploration_rate = 0.0

    state = wrapped_env.reset()
    raw_env.reset()

    frames = []
    total_reward = 0.0
    steps = 0

    print(f"Recording gameplay from {args.checkpoint}...")

    while steps < args.max_steps:
        state_arr = state[0].__array__() if isinstance(state, tuple) else state.__array__()
        state_t = torch.tensor(state_arr, device=mario.device).unsqueeze(0)
        action_values = mario.net(state_t, model="online")
        action = torch.argmax(action_values, axis=1).item()

        next_state, reward, done, trunc, info = wrapped_env.step(action)
        # Step raw env the same number of times (SkipFrame does 4 steps)
        for _ in range(4):
            raw_result = raw_env.step(action)
            frame = raw_env.render()
            if frame is not None:
                frames.append(np.array(frame))
            if raw_result[2]:  # done
                break

        total_reward += reward
        steps += 1
        state = next_state

        if done or info.get("flag_get", False):
            break

    wrapped_env.close()
    raw_env.close()

    status = "FLAG!" if info.get("flag_get", False) else "died"
    print(f"Episode: reward={total_reward:.0f}, steps={steps}, {status}")
    print(f"Captured {len(frames)} frames")

    if not frames:
        print("No frames captured!")
        return

    import imageio

    if args.format == "gif":
        # Subsample for smaller gif
        frames = frames[::2]
        imageio.mimsave(args.output, frames, fps=args.fps // 2, loop=0)
    else:
        imageio.mimsave(args.output, frames, fps=args.fps)

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
