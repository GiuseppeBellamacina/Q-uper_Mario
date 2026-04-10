"""Metric logging, plotting, and CSV export."""
import csv
import datetime
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class MetricLogger:
    def __init__(self, save_dir, resume=False):
        self.save_dir = Path(save_dir)
        self.save_log = self.save_dir / "log.csv"
        self.save_json = self.save_dir / "metrics.json"

        # Plot paths
        self.ep_rewards_plot = self.save_dir / "reward_plot.png"
        self.ep_lengths_plot = self.save_dir / "length_plot.png"
        self.ep_avg_losses_plot = self.save_dir / "loss_plot.png"
        self.ep_avg_qs_plot = self.save_dir / "q_plot.png"
        self.combined_plot = self.save_dir / "training_overview.png"

        # Episode-level history
        self.ep_rewards = []
        self.ep_lengths = []
        self.ep_avg_losses = []
        self.ep_avg_qs = []
        self.ep_levels = []          # which level this episode was on
        self.ep_flags = []           # did Mario get the flag?
        self.ep_x_positions = []     # how far Mario got

        # Moving averages (appended at each record call)
        self.moving_avg_ep_rewards = []
        self.moving_avg_ep_lengths = []
        self.moving_avg_ep_avg_losses = []
        self.moving_avg_ep_avg_qs = []

        self.total_episodes = 0

        if resume and self.save_json.exists():
            self._load_history()
        else:
            self._init_csv()

        self.init_episode()
        self.record_time = time.time()
        self._start_time = time.time()

    def _init_csv(self):
        with open(self.save_log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode", "step", "epsilon", "reward", "length",
                "avg_loss", "avg_q", "level", "flag", "x_pos",
                "mean_reward_100", "mean_length_100", "mean_loss_100", "mean_q_100",
                "time_delta", "wall_time",
            ])

    def _load_history(self):
        """Restore metrics from a previous run."""
        with open(self.save_json, "r") as f:
            data = json.load(f)
        self.ep_rewards = data.get("ep_rewards", [])
        self.ep_lengths = data.get("ep_lengths", [])
        self.ep_avg_losses = data.get("ep_avg_losses", [])
        self.ep_avg_qs = data.get("ep_avg_qs", [])
        self.ep_levels = data.get("ep_levels", [])
        self.ep_flags = data.get("ep_flags", [])
        self.ep_x_positions = data.get("ep_x_positions", [])
        self.moving_avg_ep_rewards = data.get("moving_avg_ep_rewards", [])
        self.moving_avg_ep_lengths = data.get("moving_avg_ep_lengths", [])
        self.moving_avg_ep_avg_losses = data.get("moving_avg_ep_avg_losses", [])
        self.moving_avg_ep_avg_qs = data.get("moving_avg_ep_avg_qs", [])
        self.total_episodes = data.get("total_episodes", len(self.ep_rewards))
        print(f"Resumed metrics from episode {self.total_episodes}")

    def _save_history(self):
        data = {
            "ep_rewards": self.ep_rewards,
            "ep_lengths": self.ep_lengths,
            "ep_avg_losses": self.ep_avg_losses,
            "ep_avg_qs": self.ep_avg_qs,
            "ep_levels": self.ep_levels,
            "ep_flags": self.ep_flags,
            "ep_x_positions": self.ep_x_positions,
            "moving_avg_ep_rewards": self.moving_avg_ep_rewards,
            "moving_avg_ep_lengths": self.moving_avg_ep_lengths,
            "moving_avg_ep_avg_losses": self.moving_avg_ep_avg_losses,
            "moving_avg_ep_avg_qs": self.moving_avg_ep_avg_qs,
            "total_episodes": self.total_episodes,
        }
        with open(self.save_json, "w") as f:
            json.dump(data, f)

    # --- Per-step ---
    def log_step(self, reward, loss, q):
        self.curr_ep_reward += reward
        self.curr_ep_length += 1
        if loss:
            self.curr_ep_loss += loss
            self.curr_ep_q += q
            self.curr_ep_loss_length += 1

    # --- Per-episode ---
    def log_episode(self, level="?", flag=False, x_pos=0):
        self.ep_rewards.append(self.curr_ep_reward)
        self.ep_lengths.append(self.curr_ep_length)
        self.ep_levels.append(level)
        self.ep_flags.append(flag)
        self.ep_x_positions.append(x_pos)

        if self.curr_ep_loss_length == 0:
            ep_avg_loss = 0.0
            ep_avg_q = 0.0
        else:
            ep_avg_loss = round(self.curr_ep_loss / self.curr_ep_loss_length, 5)
            ep_avg_q = round(self.curr_ep_q / self.curr_ep_loss_length, 5)
        self.ep_avg_losses.append(ep_avg_loss)
        self.ep_avg_qs.append(ep_avg_q)

        self.total_episodes += 1
        self.init_episode()

    def init_episode(self):
        self.curr_ep_reward = 0.0
        self.curr_ep_length = 0
        self.curr_ep_loss = 0.0
        self.curr_ep_q = 0.0
        self.curr_ep_loss_length = 0

    # --- Periodic recording ---
    def record(self, episode, epsilon, step):
        n = min(100, len(self.ep_rewards))
        mean_reward = round(float(np.mean(self.ep_rewards[-n:])), 3)
        mean_length = round(float(np.mean(self.ep_lengths[-n:])), 3)
        mean_loss = round(float(np.mean(self.ep_avg_losses[-n:])), 3)
        mean_q = round(float(np.mean(self.ep_avg_qs[-n:])), 3)

        self.moving_avg_ep_rewards.append(mean_reward)
        self.moving_avg_ep_lengths.append(mean_length)
        self.moving_avg_ep_avg_losses.append(mean_loss)
        self.moving_avg_ep_avg_qs.append(mean_q)

        last_record_time = self.record_time
        self.record_time = time.time()
        dt = round(self.record_time - last_record_time, 3)
        total_elapsed = round(self.record_time - self._start_time, 1)

        last_level = self.ep_levels[-1] if self.ep_levels else "?"
        last_flag = self.ep_flags[-1] if self.ep_flags else False
        last_x = self.ep_x_positions[-1] if self.ep_x_positions else 0
        flags_100 = sum(self.ep_flags[-n:]) if self.ep_flags else 0

        print(
            f"Ep {episode:>5d} | Step {step:>8d} | ε {epsilon:.4f} | "
            f"R {mean_reward:>8.1f} | L {mean_length:>6.0f} | "
            f"Loss {mean_loss:>8.4f} | Q {mean_q:>7.3f} | "
            f"Flags(100) {flags_100:>2d} | Level {last_level} | "
            f"xPos {last_x:>4d} | Δt {dt:.1f}s | Total {total_elapsed:.0f}s"
        )

        # Append to CSV
        with open(self.save_log, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, step, round(epsilon, 6),
                self.ep_rewards[-1] if self.ep_rewards else 0,
                self.ep_lengths[-1] if self.ep_lengths else 0,
                self.ep_avg_losses[-1] if self.ep_avg_losses else 0,
                self.ep_avg_qs[-1] if self.ep_avg_qs else 0,
                last_level, last_flag, last_x,
                mean_reward, mean_length, mean_loss, mean_q,
                dt, datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            ])

        # Save JSON snapshot
        self._save_history()

        # Update plots
        self._update_plots()

    def _update_plots(self):
        try:
            self._plot_combined()
        except Exception:
            pass  # don't crash training for plot errors

    def _plot_combined(self):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Q-uper Mario Training", fontsize=16, fontweight="bold")

        x = range(len(self.moving_avg_ep_rewards))

        ax = axes[0, 0]
        ax.plot(list(x), self.moving_avg_ep_rewards, "b-", linewidth=1.5)
        ax.set_title("Mean Reward (last 100)")
        ax.set_xlabel("Record #")
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        ax.plot(list(x), self.moving_avg_ep_lengths, color="tab:orange", linewidth=1.5)
        ax.set_title("Mean Episode Length (last 100)")
        ax.set_xlabel("Record #")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        ax.plot(list(x), self.moving_avg_ep_avg_losses, "r-", linewidth=1.5)
        ax.set_title("Mean Loss (last 100)")
        ax.set_xlabel("Record #")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        ax.plot(list(x), self.moving_avg_ep_avg_qs, "g-", linewidth=1.5)
        ax.set_title("Mean Q-Value (last 100)")
        ax.set_xlabel("Record #")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(self.combined_plot), dpi=120)
        plt.close(fig)
