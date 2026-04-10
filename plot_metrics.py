"""Plot training metrics from checkpoint directory.

Usage:
    python plot_metrics.py --log-dir checkpoints/2026-04-10T12-00-00/
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Plot training metrics")
    p.add_argument("--log-dir", type=str, required=True, help="Checkpoint directory containing 'log' file")
    p.add_argument("--output", type=str, default=None, help="Save figure to file (e.g. metrics.png)")
    p.add_argument("--show", action="store_true", help="Show interactive plot window")
    return p.parse_args()


def load_log(log_path):
    episodes, steps, epsilons = [], [], []
    mean_rewards, mean_lengths, mean_losses, mean_qs = [], [], [], []

    with open(log_path, "r") as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.split()
            if len(parts) < 8:
                continue
            episodes.append(int(parts[0]))
            steps.append(int(parts[1]))
            epsilons.append(float(parts[2]))
            mean_rewards.append(float(parts[3]))
            mean_lengths.append(float(parts[4]))
            mean_losses.append(float(parts[5]))
            mean_qs.append(float(parts[6]))

    return {
        "episodes": np.array(episodes),
        "steps": np.array(steps),
        "epsilons": np.array(epsilons),
        "mean_rewards": np.array(mean_rewards),
        "mean_lengths": np.array(mean_lengths),
        "mean_losses": np.array(mean_losses),
        "mean_qs": np.array(mean_qs),
    }


def main():
    args = parse_args()
    log_path = Path(args.log_dir) / "log"

    if not log_path.exists():
        print(f"Log file not found: {log_path}")
        return

    data = load_log(log_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Mario DQN Training Metrics", fontsize=16, fontweight="bold")

    # Reward
    ax = axes[0, 0]
    ax.plot(data["episodes"], data["mean_rewards"], color="tab:blue", linewidth=1.5)
    ax.set_title("Mean Reward (last 100 episodes)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)

    # Episode length
    ax = axes[0, 1]
    ax.plot(data["episodes"], data["mean_lengths"], color="tab:orange", linewidth=1.5)
    ax.set_title("Mean Episode Length (last 100)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.grid(True, alpha=0.3)

    # Loss
    ax = axes[1, 0]
    ax.plot(data["episodes"], data["mean_losses"], color="tab:red", linewidth=1.5)
    ax.set_title("Mean Loss (last 100)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    # Q-value
    ax = axes[1, 1]
    ax.plot(data["episodes"], data["mean_qs"], color="tab:green", linewidth=1.5)
    ax.set_title("Mean Q-Value (last 100)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Q-Value")
    ax.grid(True, alpha=0.3)

    # Epsilon overlay on reward plot
    ax2 = axes[0, 0].twinx()
    ax2.plot(data["episodes"], data["epsilons"], color="tab:gray", alpha=0.5, linestyle="--", label="epsilon")
    ax2.set_ylabel("Epsilon", color="tab:gray")
    ax2.legend(loc="upper right")

    plt.tight_layout()

    if args.output:
        plt.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.output}")

    if args.show:
        plt.show()

    if not args.output and not args.show:
        output = Path(args.log_dir) / "training_metrics.png"
        plt.savefig(str(output), dpi=150, bbox_inches="tight")
        print(f"Saved to {output}")


if __name__ == "__main__":
    main()
