"""Watch Mario play live in a window.

Usage:
    python watch.py --checkpoint checkpoints/2026-.../mario_net_1.chkpt
    python watch.py --checkpoint checkpoints/2026-.../mario_net_1.chkpt --episodes 3
"""
import argparse

import numpy as np
import torch

from src.patches import apply_all

apply_all()

from src.environment import make_env
from src.agent import Mario


def parse_args():
    p = argparse.ArgumentParser(description="Watch Mario play live")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .chkpt file")
    p.add_argument("--episodes", type=int, default=1, help="Number of episodes to watch")
    return p.parse_args()


def main():
    args = parse_args()
    env = make_env(render_mode="human")

    mario = Mario(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=".")
    mario.load(args.checkpoint)
    mario.exploration_rate = 0.0

    print(f"Watching Mario play (checkpoint: {args.checkpoint})")
    print("Close the game window or press Ctrl+C to stop.\n")

    try:
        for ep in range(args.episodes):
            state = env.reset()
            total_reward = 0.0
            steps = 0

            while True:
                state_arr = state[0].__array__() if isinstance(state, tuple) else state.__array__()
                state_t = torch.tensor(state_arr, device=mario.device).unsqueeze(0)
                action_values = mario.net(state_t, model="online")
                action = torch.argmax(action_values, axis=1).item()

                next_state, reward, done, trunc, info = env.step(action)
                total_reward += reward
                steps += 1
                state = next_state

                if done or info.get("flag_get", False):
                    status = "FLAG!" if info.get("flag_get", False) else "died"
                    print(f"Episode {ep+1}: reward={total_reward:.0f}, steps={steps}, {status}")
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
