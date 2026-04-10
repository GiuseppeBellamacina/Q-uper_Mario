"""Train Mario with LIVE rendering — watch the agent learn in real time.

Features:
- Progressive levels (flag = advance, death = back to 1-1)
- Adjustable speed via --speed (0.5x to 4x)
- Rich logging with level tracking
- Resume from checkpoint with --resume

Usage:
    python train_live.py --episodes 200
    python train_live.py --episodes 500 --speed 2.0
    python train_live.py --episodes 500 --speed 0.5 --log-every 5
    python train_live.py --resume checkpoints/.../mario_step_50000.chkpt --episodes 200
"""
import argparse
import datetime
import time
from pathlib import Path

from src.patches import apply_all

apply_all()

import gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from gym.wrappers import FrameStack
from nes_py.wrappers import JoypadSpace

from src.environment import SkipFrame, GrayScaleObservation, ResizeObservation, ProgressiveLevelEnv
from src.agent import Mario
from src.logger import MetricLogger


def make_live_progressive_env(levels=None):
    """Create a live-rendered progressive environment."""

    def factory(level):
        if gym.__version__ < "0.26":
            env = gym_super_mario_bros.make(level, new_step_api=True)
        else:
            env = gym_super_mario_bros.make(
                level, render_mode="human", apply_api_compatibility=True
            )
        env = JoypadSpace(env, COMPLEX_MOVEMENT)
        env = SkipFrame(env, skip=4)
        env = GrayScaleObservation(env)
        env = ResizeObservation(env, shape=84)
        if gym.__version__ < "0.26":
            env = FrameStack(env, num_stack=4, new_step_api=True)
        else:
            env = FrameStack(env, num_stack=4)
        return env

    return ProgressiveLevelEnv(factory, levels=levels)


def parse_args():
    p = argparse.ArgumentParser(description="Train Mario live with progressive levels")
    p.add_argument("--episodes", type=int, default=200, help="Number of training episodes")
    p.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory")
    p.add_argument("--log-every", type=int, default=10, help="Log metrics every N episodes")
    p.add_argument("--speed", type=float, default=1.0, help="Game speed multiplier (0.5=slow, 1=normal, 2=fast, 4=turbo)")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    return p.parse_args()


def main():
    args = parse_args()

    # Compute frame delay from speed
    base_delay = 1.0 / 60.0  # 60 FPS base
    frame_delay = base_delay / max(0.1, args.speed)

    save_dir = (
        Path(args.save_dir) if args.save_dir
        else Path("checkpoints") / datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    env = make_live_progressive_env()
    mario = Mario(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)

    resume = args.resume is not None
    if resume:
        mario.load(args.resume, resume_training=True)

    logger = MetricLogger(save_dir, resume=resume)

    print(f"╔══════════════════════════════════════════╗")
    print(f"║       Q-UPER MARIO — LIVE TRAINING       ║")
    print(f"╠══════════════════════════════════════════╣")
    print(f"║  Episodes:  {args.episodes:<28d}║")
    print(f"║  Speed:     {args.speed:<28.1f}║")
    print(f"║  Device:    {mario.device:<28s}║")
    print(f"║  Save dir:  {str(save_dir)[:28]:<28s}║")
    if resume:
        print(f"║  Resumed:   step {mario.curr_step:<21d}║")
    print(f"╠══════════════════════════════════════════╣")
    print(f"║  Controls:  Ctrl+C to stop & save        ║")
    print(f"╚══════════════════════════════════════════╝")
    print()

    best_reward = -float("inf")

    try:
        for e in range(args.episodes):
            state = env.reset()
            ep_reward = 0.0
            x_pos = 0

            while True:
                action = mario.act(state)
                next_state, reward, done, trunc, info = env.step(action)
                mario.cache(state, next_state, action, reward, done)
                q, loss = mario.learn()
                logger.log_step(reward, loss, q)
                state = next_state
                ep_reward += reward
                x_pos = info.get("x_pos", x_pos)

                # Speed control
                if args.speed < 4.0:
                    time.sleep(frame_delay)

                if done or info.get("flag_get", False):
                    break

            level = info.get("level", env.current_level if hasattr(env, "current_level") else "?")
            flag = info.get("flag_get", False)
            logger.log_episode(level=level, flag=flag, x_pos=x_pos)
            mario.total_episodes += 1

            # Save best
            if ep_reward > best_reward:
                best_reward = ep_reward
                mario.save_best()

            if (e % args.log_every == 0) or (e == args.episodes - 1):
                logger.record(episode=mario.total_episodes, epsilon=mario.exploration_rate, step=mario.curr_step)

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    finally:
        mario.save(tag="latest")
        env.close()
        print(f"\nCheckpoints saved in {save_dir}")
        print(f"Best reward: {best_reward:.1f}")


if __name__ == "__main__":
    main()
