"""Fast parallel training with N subprocess environments.

Each subprocess runs its own NES emulator on a separate CPU core.
The agent collects N transitions per step → ~Nx faster than single-env.

Usage:
    python train_fast.py --episodes 10000 --n-envs 8
    python train_fast.py --episodes 5000 --n-envs 4 --save-dir my_run
    python train_fast.py --resume checkpoints/.../mario_latest.chkpt --episodes 5000
"""
import argparse
import datetime
from pathlib import Path

from src.patches import apply_all

apply_all()

from src.environment import make_vec_env
from src.agent import Mario
from src.logger import MetricLogger


def parse_args():
    p = argparse.ArgumentParser(description="Fast parallel Mario training")
    p.add_argument("--episodes", type=int, default=10000, help="Total episodes across all envs")
    p.add_argument("--n-envs", type=int, default=8, help="Number of parallel environments")
    p.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory")
    p.add_argument("--log-every", type=int, default=50, help="Log metrics every N episodes")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    return p.parse_args()


def main():
    args = parse_args()

    save_dir = (
        Path(args.save_dir) if args.save_dir
        else Path("checkpoints") / datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("╔══════════════════════════════════════════════╗")
    print("║    Q-UPER MARIO — FAST PARALLEL TRAINING     ║")
    print("╠══════════════════════════════════════════════╣")
    print(f"║  Spawning {args.n_envs} parallel environments...          ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    vec_env = make_vec_env(n_envs=args.n_envs, render_mode="rgb")
    mario = Mario(
        state_dim=(4, 84, 84),
        action_dim=vec_env.action_space.n,
        save_dir=save_dir,
    )

    resume = args.resume is not None
    if resume:
        mario.load(args.resume, resume_training=True)

    logger = MetricLogger(save_dir, resume=resume)

    print(f"  Episodes target:  {args.episodes}")
    print(f"  Parallel envs:    {args.n_envs}")
    print(f"  Device:           {mario.device}")
    print(f"  Save dir:         {save_dir}")
    if resume:
        print(f"  Resumed from step {mario.curr_step}")
    print()

    # State tracking per sub-env
    states = vec_env.reset()
    ep_rewards = [0.0] * args.n_envs
    ep_lengths = [0] * args.n_envs
    ep_x_pos = [0] * args.n_envs

    total_episodes = 0
    best_reward = -float("inf")

    try:
        while total_episodes < args.episodes:
            # Choose actions for all envs
            actions = mario.act_batch(states)

            # Step all envs in parallel
            next_states, rewards, dones, truncs, infos = vec_env.step(actions)

            # Store transitions from each env
            for i in range(args.n_envs):
                mario.cache(states[i], next_states[i], actions[i], rewards[i], dones[i])
                ep_rewards[i] += rewards[i]
                ep_lengths[i] += 1
                ep_x_pos[i] = infos[i].get("x_pos", ep_x_pos[i])

                if dones[i]:
                    flag = infos[i].get("flag_get", False)
                    level = infos[i].get("level", "1-1")
                    logger.log_episode(level=str(level), flag=flag, x_pos=ep_x_pos[i])
                    mario.total_episodes += 1
                    total_episodes += 1

                    if ep_rewards[i] > best_reward:
                        best_reward = ep_rewards[i]
                        mario.save_best()

                    # Reset per-env accumulators
                    ep_rewards[i] = 0.0
                    ep_lengths[i] = 0
                    ep_x_pos[i] = 0

                    if total_episodes % args.log_every == 0:
                        logger.record(
                            episode=total_episodes,
                            epsilon=mario.exploration_rate,
                            step=mario.curr_step,
                        )

                    if total_episodes >= args.episodes:
                        break

                # Log each step for the current episode
                q, loss = mario.learn()
                logger.log_step(rewards[i], loss, q)

            states = next_states

    except KeyboardInterrupt:
        print("\n\nTraining interrupted.")
    finally:
        mario.save(tag="latest")
        logger.record(episode=total_episodes, epsilon=mario.exploration_rate, step=mario.curr_step)
        vec_env.close()
        print(f"\nDone! {total_episodes} episodes completed.")
        print(f"Best reward: {best_reward:.1f}")
        print(f"Checkpoints in {save_dir}")


if __name__ == "__main__":
    main()
