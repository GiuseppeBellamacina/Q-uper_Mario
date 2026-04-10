"""Train Mario agent (headless, fast) with progressive levels.

Usage:
    python train.py --episodes 2000
    python train.py --episodes 5000 --save-dir my_run
    python train.py --resume checkpoints/.../mario_latest.chkpt --episodes 1000
"""
import argparse
import datetime
from pathlib import Path

from src.patches import apply_all

apply_all()

from src.environment import make_progressive_env
from src.agent import Mario
from src.logger import MetricLogger


def parse_args():
    p = argparse.ArgumentParser(description="Train Mario DQN agent (headless)")
    p.add_argument("--episodes", type=int, default=2000, help="Number of training episodes")
    p.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory")
    p.add_argument("--log-every", type=int, default=20, help="Log metrics every N episodes")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    return p.parse_args()


def main():
    args = parse_args()

    save_dir = (
        Path(args.save_dir) if args.save_dir
        else Path("checkpoints") / datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    env = make_progressive_env(render_mode="rgb")
    mario = Mario(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)

    resume = args.resume is not None
    if resume:
        mario.load(args.resume, resume_training=True)

    logger = MetricLogger(save_dir, resume=resume)

    print(f"Training for {args.episodes} episodes (headless)")
    print(f"Device: {mario.device}")
    print(f"Save dir: {save_dir}")
    if resume:
        print(f"Resumed from step {mario.curr_step}")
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

                if done or info.get("flag_get", False):
                    break

            level = info.get("level", "?")
            flag = info.get("flag_get", False)
            logger.log_episode(level=level, flag=flag, x_pos=x_pos)
            mario.total_episodes += 1

            if ep_reward > best_reward:
                best_reward = ep_reward
                mario.save_best()

            if (e % args.log_every == 0) or (e == args.episodes - 1):
                logger.record(episode=mario.total_episodes, epsilon=mario.exploration_rate, step=mario.curr_step)

    except KeyboardInterrupt:
        print("\nTraining interrupted.")
    finally:
        mario.save(tag="latest")
        env.close()
        print(f"\nDone. Best reward: {best_reward:.1f}")
        print(f"Checkpoints in {save_dir}")


if __name__ == "__main__":
    main()
