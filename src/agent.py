"""Mario agent: Dueling Double DQN with experience replay and gradient clipping.

Improvements over vanilla DQN:
- Dueling network architecture (separate V and A streams)
- Double DQN (online selects action, target evaluates)
- Gradient clipping for stable training
- Richer checkpointing (optimizer state, step counter, full resume)
- Higher gamma (0.99) for better long-term planning
- Larger replay buffer and batch size
"""
import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import TensorDictReplayBuffer, LazyTensorStorage

from .model import MarioNet


class Mario:
    def __init__(self, state_dim, action_dim, save_dir, hparams=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.save_dir = save_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Hyperparameters (with better defaults)
        hp = hparams or {}
        self.exploration_rate = hp.get("exploration_rate", 1.0)
        self.exploration_rate_decay = hp.get("exploration_rate_decay", 0.99999975)
        self.exploration_rate_min = hp.get("exploration_rate_min", 0.02)
        self.batch_size = hp.get("batch_size", 64)
        self.gamma = hp.get("gamma", 0.99)
        self.lr = hp.get("lr", 0.00025)
        self.burnin = int(hp.get("burnin", 5000))
        self.learn_every = int(hp.get("learn_every", 3))
        self.sync_every = int(hp.get("sync_every", 10000))
        self.save_every = int(hp.get("save_every", 50000))
        self.memory_size = int(hp.get("memory_size", 100000))
        self.grad_clip = hp.get("grad_clip", 10.0)

        self.curr_step = 0
        self.total_episodes = 0

        # Network
        self.net = MarioNet(self.state_dim, self.action_dim).float().to(self.device)

        # Memory
        self.memory = TensorDictReplayBuffer(
            storage=LazyTensorStorage(self.memory_size, device=torch.device("cpu"))
        )

        # Optimizer & loss
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.loss_fn = torch.nn.SmoothL1Loss()

    # --- Act ---
    def act(self, state):
        if np.random.rand() < self.exploration_rate:
            action_idx = np.random.randint(self.action_dim)
        else:
            state = state[0].__array__() if isinstance(state, tuple) else state.__array__()
            state = torch.tensor(state, device=self.device).unsqueeze(0)
            action_values = self.net(state, model="online")
            action_idx = torch.argmax(action_values, axis=1).item()

        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        self.curr_step += 1
        return action_idx

    def act_batch(self, states):
        """Choose actions for N states at once (vectorized envs)."""
        actions = []
        for state in states:
            if np.random.rand() < self.exploration_rate:
                actions.append(np.random.randint(self.action_dim))
            else:
                s = state[0].__array__() if isinstance(state, tuple) else state.__array__()
                s = torch.tensor(s, device=self.device).unsqueeze(0)
                q = self.net(s, model="online")
                actions.append(torch.argmax(q, axis=1).item())

        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        self.curr_step += len(states)
        return actions

    # --- Cache ---
    def cache(self, state, next_state, action, reward, done):
        def first_if_tuple(x):
            return x[0] if isinstance(x, tuple) else x

        state = torch.tensor(first_if_tuple(state).__array__())
        next_state = torch.tensor(first_if_tuple(next_state).__array__())
        action = torch.tensor([action])
        reward = torch.tensor([reward])
        done = torch.tensor([done])

        self.memory.add(
            TensorDict(
                {"state": state, "next_state": next_state, "action": action, "reward": reward, "done": done},
                batch_size=[],
            )
        )

    # --- Recall ---
    def recall(self):
        batch = self.memory.sample(self.batch_size).to(self.device)
        state, next_state, action, reward, done = (
            batch.get(key) for key in ("state", "next_state", "action", "reward", "done")
        )
        return state, next_state, action.squeeze(), reward.squeeze(), done.squeeze()

    # --- Learn ---
    def td_estimate(self, state, action):
        return self.net(state, model="online")[np.arange(0, self.batch_size), action]

    @torch.no_grad()
    def td_target(self, reward, next_state, done):
        next_state_Q = self.net(next_state, model="online")
        best_action = torch.argmax(next_state_Q, axis=1)
        next_Q = self.net(next_state, model="target")[np.arange(0, self.batch_size), best_action]
        return (reward + (1 - done.float()) * self.gamma * next_Q).float()

    def update_Q_online(self, td_estimate, td_target):
        loss = self.loss_fn(td_estimate, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
        self.optimizer.step()
        return loss.item()

    def sync_Q_target(self):
        self.net.target.load_state_dict(self.net.online.state_dict())

    def learn(self):
        if self.curr_step % self.sync_every == 0:
            self.sync_Q_target()
        if self.curr_step % self.save_every == 0 and self.curr_step > 0:
            self.save()
        if self.curr_step < self.burnin:
            return None, None
        if self.curr_step % self.learn_every != 0:
            return None, None

        state, next_state, action, reward, done = self.recall()
        td_est = self.td_estimate(state, action)
        td_tgt = self.td_target(reward, next_state, done)
        loss = self.update_Q_online(td_est, td_tgt)
        return td_est.mean().item(), loss

    # --- Checkpointing ---
    def save(self, tag=None):
        if tag:
            name = f"mario_{tag}.chkpt"
        else:
            name = f"mario_step_{self.curr_step}.chkpt"
        save_path = self.save_dir / name

        torch.save({
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "total_episodes": self.total_episodes,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
        }, save_path)
        print(f"  💾 Checkpoint saved: {save_path} (step {self.curr_step})")
        return save_path

    def save_best(self):
        return self.save(tag="best")

    def load(self, path, resume_training=False):
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(data["model"])

        if resume_training:
            if "optimizer" in data:
                self.optimizer.load_state_dict(data["optimizer"])
            self.exploration_rate = data.get("exploration_rate", self.exploration_rate)
            self.curr_step = data.get("curr_step", 0)
            self.total_episodes = data.get("total_episodes", 0)
            print(f"Resumed training from step {self.curr_step}, episode {self.total_episodes}, ε={self.exploration_rate:.4f}")
        else:
            self.exploration_rate = 0.0
            print(f"Loaded model from {path} (eval mode)")

        # Sync target
        self.net.target.load_state_dict(self.net.online.state_dict())
