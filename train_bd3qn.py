"""
train_bd3qn.py
Trains a simple, lightweight Branching Dueling Double DQN (BD3QN) agent on the
3GPP TR 38.901 InF-DH Industrial 5G environment using ONLY SINR and PDR inputs.
"""

import argparse
from collections import deque
import os
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from config import FactoryConfig
from env import Industrial5GPyEnv


class BranchingDuelingQNet(nn.Module):
    """
    Simple Factored Dueling Q-Network for multi-gNB BWP allocation.
    Maps (SINR, PDR) state -> shared value V(s) + per-gNB channel advantages A_i(s, c).
    """

    def __init__(self, obs_dim: int, num_gnbs: int, num_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.num_gnbs = num_gnbs
        self.num_channels = num_channels

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.adv_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, num_channels),
                )
                for _ in range(num_gnbs)
            ]
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(obs)
        val = self.value_head(feat).unsqueeze(1)  # (B, 1, 1)
        advs = torch.stack([head(feat) for head in self.adv_heads], dim=1)  # (B, G, C)
        return val + (advs - advs.mean(dim=2, keepdim=True))


class BD3QNAgent:
    """
    Simple Branching Dueling Double DQN (BD3QN) agent with standard replay buffer
    and epsilon-greedy exploration.
    """

    def __init__(
        self,
        env: Industrial5GPyEnv,
        lr: float = 1e-3,
        gamma: float = 0.95,
        buffer_size: int = 30000,
        batch_size: int = 128,
        tau_soft: float = 0.01,
        seed: int = 1,
    ):
        self.env = env
        self.num_gnbs = env.num_gnbs
        self.num_channels = env.num_channels
        self.obs_dim = env.observation_space.shape[0]
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau_soft = tau_soft

        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        self.device = torch.device("cpu")
        self.online_net = BranchingDuelingQNet(self.obs_dim, self.num_gnbs, self.num_channels).to(self.device)
        self.target_net = BranchingDuelingQNet(self.obs_dim, self.num_gnbs, self.num_channels).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer: deque = deque(maxlen=buffer_size)

    def select_action(self, obs: np.ndarray, epsilon: float = 0.0, deterministic: bool = False) -> int:
        """Select joint BWP action via simple epsilon-greedy / greedy argmax per gNB."""
        if not deterministic and self.rng.random() < epsilon:
            proposed = self.rng.integers(0, self.num_channels, size=self.num_gnbs).tolist()
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_vals = self.online_net(obs_t).squeeze(0).cpu().numpy()  # (G, C)
            proposed = np.argmax(q_vals, axis=1).astype(int).tolist()

        raw_action = self.env._encode_action(proposed)
        return self.env.gate_discrete_action(raw_action)

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        """Drop-in compatibility method."""
        action = self.select_action(obs, epsilon=0.0, deterministic=deterministic)
        return np.array(action), None

    def _update_network(self) -> None:
        """Perform one Double-DQN gradient update."""
        if len(self.replay_buffer) < max(512, self.batch_size):
            return

        batch = random.sample(self.replay_buffer, self.batch_size)
        obs_b = torch.as_tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        act_b = torch.as_tensor(np.array([b[1] for b in batch]), dtype=torch.long, device=self.device)
        rew_b = torch.as_tensor(np.array([b[2] for b in batch]), dtype=torch.float32, device=self.device)
        nxt_b = torch.as_tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=self.device)
        done_b = torch.as_tensor(np.array([b[4] for b in batch]), dtype=torch.float32, device=self.device)

        q_all = self.online_net(obs_b)  # (B, G, C)
        q_taken = q_all.gather(2, act_b.unsqueeze(-1)).squeeze(-1)  # (B, G)

        with torch.no_grad():
            best_next_actions = self.online_net(nxt_b).argmax(dim=2, keepdim=True)  # (B, G, 1)
            next_q = self.target_net(nxt_b).gather(2, best_next_actions).squeeze(-1)  # (B, G)
            rew_mat = rew_b if rew_b.ndim == 2 else rew_b.unsqueeze(1)
            targets = rew_mat + self.gamma * (1.0 - done_b.unsqueeze(1)) * next_q

        loss = self.loss_fn(q_taken, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
        self.optimizer.step()

        for p_on, p_tgt in zip(self.online_net.parameters(), self.target_net.parameters()):
            p_tgt.data.mul_(1.0 - self.tau_soft).add_(self.tau_soft * p_on.data)

    def _configure_episode_emi(self, ep: int, emi_prob: float) -> str:
        """Inject randomized EMI bursts after warmup episodes."""
        warmup_eps = 40
        if ep <= warmup_eps or emi_prob <= 0.0 or self.rng.random() >= emi_prob:
            self.env.cfg.enable_industrial_emi = False
            return "Clean"

        self.env.cfg.enable_industrial_emi = True
        jammed_ch = int(self.rng.integers(0, self.num_channels))
        self.env.cfg.emi_channel = jammed_ch
        self.env.cfg.emi_position = (
            float(self.rng.uniform(15.0, self.env.cfg.hall_width - 15.0)),
            float(self.rng.uniform(10.0, self.env.cfg.hall_height - 10.0)),
        )
        t_low = min(1.5, 0.25 * self.env.cfg.sim_time)
        t_high = max(t_low + 0.25, self.env.cfg.sim_time - 2.0)
        t_start = float(self.rng.uniform(t_low, t_high))
        t_dur = float(self.rng.uniform(1.5, 2.5))
        self.env.cfg.emi_start_time = t_start
        self.env.cfg.emi_end_time = min(self.env.cfg.sim_time - 0.1, t_start + t_dur)
        self.env.cfg.emi_peak_power_dbm = float(self.rng.uniform(-46.0, -38.0))
        return f"EMI-Ch{jammed_ch}"

    def train(self, episodes: int = 400, out_dir: str = "plots_py", emi_prob: float = 0.5) -> dict:
        """Train simple BD3QN across episodes."""
        os.makedirs(out_dir, exist_ok=True)
        history = {"return": [], "sinr": [], "pdr": [], "ch_shares": []}
        print_every = max(1, episodes // 10)

        for ep in range(1, episodes + 1):
            regime = self._configure_episode_emi(ep, emi_prob)
            obs, _ = self.env.reset()

            frac = min(1.0, ep / (0.80 * episodes))
            eps = 0.90 * (1.0 - frac) + 0.02 * frac

            ep_ret = 0.0
            ep_sinrs = []
            ep_pdrs = []
            ep_ch_counts = np.zeros(self.num_channels, dtype=np.int64)
            done = False
            prev_channels = list(self.env.gnb_channels)

            while not done:
                action = self.select_action(obs, epsilon=eps, deterministic=False)
                exec_channels = self.env._decode_action(action)
                nxt_obs, ext_reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                gnbs_info = info["raw_msg"]["gnbs"]
                branch_rewards = np.zeros(self.num_gnbs, dtype=np.float32)
                for idx_g, g_dict in enumerate(gnbs_info):
                    c = exec_channels[idx_g]
                    sinr_g = float(g_dict["sinr_db"])
                    pdr_g = float(g_dict["pdr"])
                    switched = 1.0 if c != prev_channels[idx_g] else 0.0
                    outage_g = 1.0 if (g_dict["ues"] > 0 and sinr_g < self.env.cfg.sinr_threshold_db) else 0.0
                    r_local = (
                        np.clip((sinr_g + 5.0) / 42.0, -0.3, 1.15)
                        + 0.80 * pdr_g
                        - 0.50 * outage_g
                        - 0.10 * switched
                    )
                    branch_rewards[idx_g] = float(0.60 * r_local + 0.40 * ext_reward)

                for c in exec_channels:
                    ep_ch_counts[c] += 1
                prev_channels = list(exec_channels)

                self.replay_buffer.append((obs, exec_channels, branch_rewards, nxt_obs, float(done)))
                self._update_network()

                obs = nxt_obs
                ep_ret += float(ext_reward)
                active = [g for g in gnbs_info if g["ues"] > 0]
                if active:
                    ep_sinrs.append(np.mean([g["sinr_db"] for g in active]))
                    ep_pdrs.append(np.mean([g["pdr"] for g in active]))

            shares = 100.0 * ep_ch_counts / max(1, np.sum(ep_ch_counts))
            history["return"].append(ep_ret)
            history["sinr"].append(float(np.mean(ep_sinrs)) if ep_sinrs else 0.0)
            history["pdr"].append(float(np.mean(ep_pdrs)) if ep_pdrs else 1.0)
            history["ch_shares"].append(shares)

            if ep == 1 or ep % print_every == 0:
                usage_str = ", ".join(f"Ch{c}: {shares[c]:4.1f}%" for c in range(self.num_channels))
                print(
                    f"[Episode {ep:03d} | {regime:7s}] Return: {ep_ret:6.2f} | "
                    f"SINR: {history['sinr'][-1]:5.2f} dB | PDR: {history['pdr'][-1]:.4f} | {usage_str}"
                )

        self.env.cfg.enable_industrial_emi = False
        self._plot_convergence(history, out_dir)
        return history

    def _plot_convergence(self, history: dict, out_dir: str) -> None:
        """Save training SINR and 4-channel utilization curves."""
        episodes = np.arange(1, len(history["return"]) + 1)
        shares = np.array(history["ch_shares"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

        ax1.plot(episodes, history["sinr"], alpha=0.35, color="#27ae60")
        w = min(20, max(1, len(episodes) // 5))
        smooth = np.convolve(history["sinr"], np.ones(w) / w, mode="valid")
        ax1.plot(episodes[w - 1 :], smooth, color="#1e8449", lw=2.2, label="Mean SINR (dB)")
        ax1.axhline(15.0, color="red", ls="--", lw=1.0, label="15 dB Gate")
        ax1.set_title("BD3QN Downlink SINR Progression")
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Mean SINR (dB)")
        ax1.legend()
        ax1.grid(True, ls="--", alpha=0.4)

        palette = ["#e74c3c", "#27ae60", "#2980b9", "#8e44ad", "#f39c12"]
        for c in range(self.num_channels):
            col = palette[c % len(palette)]
            sm_c = np.convolve(shares[:, c], np.ones(w) / w, mode="valid")
            ax2.plot(episodes[w - 1 :], sm_c, color=col, lw=2.0, label=f"Channel {c}")
        ax2.set_title("4-BWP Channel Allocation Share Across Training")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Allocation Share (%)")
        ax2.legend()
        ax2.grid(True, ls="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig0_bd3qn_convergence.png"), dpi=200)
        plt.close(fig)

    def save(self, path: str) -> None:
        """Save trained PyTorch weights and architecture metadata."""
        out = path if path.endswith(".pt") else f"{path}.pt"
        torch.save(
            {
                "state_dict": self.online_net.state_dict(),
                "obs_dim": self.obs_dim,
                "num_gnbs": self.num_gnbs,
                "num_channels": self.num_channels,
            },
            out,
        )

    @classmethod
    def load(cls, path: str, env: Industrial5GPyEnv | None = None) -> "BD3QNAgent":
        """Load trained BD3QN weights for evaluation."""
        in_path = path if path.endswith(".pt") else f"{path}.pt"
        ckpt = torch.load(in_path, map_location="cpu", weights_only=True)
        if env is None:
            cfg = FactoryConfig(
                num_gnbs=int(ckpt.get("num_gnbs", FactoryConfig.num_gnbs)),
                num_channels=int(ckpt.get("num_channels", FactoryConfig.num_channels)),
            )
            env = Industrial5GPyEnv(cfg=cfg, use_sinr_gate=True)
        if (
            int(ckpt["obs_dim"]) != env.observation_space.shape[0]
            or int(ckpt["num_gnbs"]) != env.num_gnbs
            or int(ckpt["num_channels"]) != env.num_channels
        ):
            raise ValueError(
                f"Checkpoint dimensions ({ckpt['obs_dim']}, {ckpt['num_gnbs']}, {ckpt['num_channels']}) "
                f"do not match environment ({env.observation_space.shape[0]}, {env.num_gnbs}, {env.num_channels})."
            )
        agent = cls(env)
        agent.online_net.load_state_dict(ckpt["state_dict"])
        agent.target_net.load_state_dict(ckpt["state_dict"])
        agent.online_net.eval()
        return agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--sim-time", type=float, default=6.0)
    parser.add_argument("--save-path", type=str, default="bd3qn_3gpp_inf_dh")
    parser.add_argument("--out-dir", type=str, default="plots_py")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--emi-prob", type=float, default=0.5, help="Probability of randomized EMI burst after warmup")
    args = parser.parse_args()

    cfg = FactoryConfig(sim_time=args.sim_time)
    env = Industrial5GPyEnv(cfg=cfg, use_sinr_gate=True, seed=args.seed)
    agent = BD3QNAgent(env, seed=args.seed)
    agent.train(episodes=args.episodes, out_dir=args.out_dir, emi_prob=args.emi_prob)
    agent.save(args.save_path)
    print(f"Saved BD3QN model to '{args.save_path}.pt'.")


if __name__ == "__main__":
    main()