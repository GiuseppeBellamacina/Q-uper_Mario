"""Evaluate a trained Mario agent and record video.

Usage:
    python evaluate.py --checkpoint checkpoints/2026-.../mario_net_1.chkpt --episodes 5
    python evaluate.py --checkpoint checkpoints/2026-.../mario_net_1.chkpt --episodes 1 --no-video
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.patches import apply_all

apply_all()

import gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace

from src.agent import Mario


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate trained Mario agent")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .chkpt file")
    p.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    p.add_argument("--no-video", action="store_true", help="Skip video recording")
    p.add_argument("--output-dir", type=str, default="eval_results", help="Output directory")
    return p.parse_args()


def make_raw_env():
    """Create an un-wrapped env for evaluation (full RGB frames for video)."""
    if gym.__version__ < "0.26":
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0", new_step_api=True)
    else:
        env = gym_super_mario_bros.make(
            "SuperMarioBros-1-1-v0", render_mode="rgb_array", apply_api_compatibility=True
        )
    return JoypadSpace(env, [["right"], ["right", "A"]])


def make_wrapped_env():
    """Wrapped env for agent input."""
    from src.environment import make_env
    return make_env(render_mode="rgb")


def run_episode(mario, wrapped_env, raw_env, record_frames=True):
    """Run one episode. Returns (total_reward, length, frames, flag_reached)."""
    state = wrapped_env.reset()
    raw_env.reset()

    frames = []
    total_reward = 0.0
    length = 0
    flag = False

    while True:
        # Greedy action
        state_arr = state[0].__array__() if isinstance(state, tuple) else state.__array__()
        state_t = torch.tensor(state_arr, device=mario.device).unsqueeze(0)
        action_values = mario.net(state_t, model="online")
        action = torch.argmax(action_values, axis=1).item()

        next_state, reward, done, trunc, info = wrapped_env.step(action)
        raw_obs, _, _, _, _ = raw_env.step(action)

        if record_frames:
            frame = raw_env.render()
            if frame is not None:
                frames.append(np.array(frame))

        total_reward += reward
        length += 1
        state = next_state

        if info.get("flag_get", False):
            flag = True
            break
        if done:
            break

    return total_reward, length, frames, flag


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load agent
    wrapped_env = make_wrapped_env()
    mario = Mario(state_dim=(4, 84, 84), action_dim=wrapped_env.action_space.n, save_dir=output_dir)
    mario.load(args.checkpoint)
    mario.exploration_rate = 0.0  # pure greedy

    raw_env = make_raw_env()

    print(f"Evaluating checkpoint: {args.checkpoint}")
    print(f"Episodes: {args.episodes}")
    print(f"Device: {mario.device}")
    print()

    rewards = []
    lengths = []
    flags = []

    for ep in range(args.episodes):
        record = not args.no_video
        total_reward, length, frames, flag = run_episode(mario, wrapped_env, raw_env, record_frames=record)
        rewards.append(total_reward)
        lengths.append(length)
        flags.append(flag)

        status = "FLAG!" if flag else "died"
        print(f"Episode {ep+1}/{args.episodes}: reward={total_reward:.1f}, length={length}, {status}")

        if record and frames:
            try:
                import imageio
                video_path = output_dir / f"eval_episode_{ep}.mp4"
                imageio.mimsave(str(video_path), frames, fps=30)
                print(f"  -> Video: {video_path}")
            except ImportError:
                print("  -> Install imageio[ffmpeg] to save videos")

    wrapped_env.close()
    raw_env.close()

    print(f"\n--- Results ---")
    print(f"Mean reward:  {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")
    print(f"Mean length:  {np.mean(lengths):.0f}")
    print(f"Flag reached: {sum(flags)}/{args.episodes}")


if __name__ == "__main__":
    main()
