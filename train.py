"""
train.py
Trains the off-policy Gated-DQN baseline (Stable-Baselines3 DQN) on the pure-Python
3GPP InF-DH Industrial 5G environment with the exact same 4-channel setup, SINR+PDR
observations, EMI curriculum, and hyperparameters as train_bd3qn.py.
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from config import FactoryConfig
from env import Industrial5GPyEnv


class GatedDQN(DQN):
    """
    Custom DQN subclass that applies the SINR+PDR trigger gate inside _sample_action()
    so that off-policy replay buffer transitions store the exact post-gate action executed
    in the environment.
    """

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        actions, buffer_actions = super()._sample_action(
            learning_starts, action_noise=action_noise, n_envs=n_envs
        )
        base_env = self.env.envs[0].unwrapped
        gated_act = base_env.gate_discrete_action(int(actions[0]))
        actions[0] = gated_act
        buffer_actions[0] = gated_act
        return actions, buffer_actions


class TrainingMetricsCallback(BaseCallback):
    """
    Applies the per-episode EMI curriculum (matching train_bd3qn.py) and records
    Return, SINR, PDR, Delay, Switches, and 4-BWP channel usage.
    """

    def __init__(
        self,
        num_channels: int = 4,
        emi_prob: float = 0.5,
        warmup_eps: int = 40,
        seed: int = 1,
        print_every: int = 25,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.num_channels = num_channels
        self.emi_prob = emi_prob
        self.warmup_eps = warmup_eps
        self.rng = np.random.default_rng(seed + 777)
        self.print_every = print_every
        self.history = {
            "return": [],
            "sinr": [],
            "pdr": [],
            "delay": [],
            "switches": [],
            "ch_shares": [],
        }
        self._ep_ret = 0.0
        self._ep_sw = 0
        self._ep_sinr = []
        self._ep_pdr = []
        self._ep_delay = []
        self._ep_ch_counts = np.zeros(num_channels, dtype=np.int64)
        self._curr_regime = "Clean"

    def _configure_episode_emi(self, ep_idx: int) -> str:
        """Match train_bd3qn.py's randomized EMI burst schedule."""
        base_env = self.training_env.envs[0].unwrapped
        if ep_idx <= self.warmup_eps or self.emi_prob <= 0.0 or self.rng.random() >= self.emi_prob:
            base_env.cfg.enable_industrial_emi = False
            return "Clean"

        base_env.cfg.enable_industrial_emi = True
        jammed_ch = int(self.rng.integers(0, self.num_channels))
        base_env.cfg.emi_channel = jammed_ch
        base_env.cfg.emi_position = (
            float(self.rng.uniform(15.0, base_env.cfg.hall_width - 15.0)),
            float(self.rng.uniform(10.0, base_env.cfg.hall_height - 10.0)),
        )
        t_low = min(1.5, 0.25 * base_env.cfg.sim_time)
        t_high = max(t_low + 0.25, base_env.cfg.sim_time - 2.0)
        t_start = float(self.rng.uniform(t_low, t_high))
        t_dur = float(self.rng.uniform(1.5, 2.5))
        base_env.cfg.emi_start_time = t_start
        base_env.cfg.emi_end_time = min(base_env.cfg.sim_time - 0.1, t_start + t_dur)
        base_env.cfg.emi_peak_power_dbm = float(self.rng.uniform(-46.0, -38.0))
        return f"EMI-Ch{jammed_ch}"

    def _on_training_start(self) -> None:
        self._curr_regime = self._configure_episode_emi(ep_idx=1)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        if infos:
            info = infos[0]
            self._ep_ret += float(rewards[0])
            self._ep_sw += int(info.get("switches", 0))
            for c in info.get("channels", []):
                self._ep_ch_counts[int(c)] += 1

            gnbs = info.get("raw_msg", {}).get("gnbs", [])
            active = [g for g in gnbs if g["ues"] > 0]
            if active:
                self._ep_sinr.append(np.mean([g["sinr_db"] for g in active]))
                self._ep_pdr.append(np.mean([g["pdr"] for g in active]))
                self._ep_delay.append(np.mean([g["delay_ms"] for g in active]))

            if bool(dones[0]):
                shares = 100.0 * self._ep_ch_counts / max(1, np.sum(self._ep_ch_counts))
                self.history["return"].append(self._ep_ret)
                self.history["sinr"].append(float(np.mean(self._ep_sinr)) if self._ep_sinr else 0.0)
                self.history["pdr"].append(float(np.mean(self._ep_pdr)) if self._ep_pdr else 1.0)
                self.history["delay"].append(float(np.mean(self._ep_delay)) if self._ep_delay else 0.0)
                self.history["switches"].append(self._ep_sw)
                self.history["ch_shares"].append(shares)

                ep_idx = len(self.history["return"])
                if ep_idx == 1 or ep_idx % self.print_every == 0:
                    usage_str = ", ".join(
                        f"Ch{c}:{shares[c]:4.1f}%" for c in range(self.num_channels)
                    )
                    print(
                        f"[Episode {ep_idx:03d} | {self._curr_regime:7s}] "
                        f"Return: {self._ep_ret:6.2f} | "
                        f"SINR: {self.history['sinr'][-1]:5.2f} dB | "
                        f"PDR: {self.history['pdr'][-1]:.4f} | "
                        f"Switches: {self._ep_sw:2d} | "
                        f"BWP -> {usage_str}"
                    )

                self._ep_ret = 0.0
                self._ep_sw = 0
                self._ep_sinr.clear()
                self._ep_pdr.clear()
                self._ep_delay.clear()
                self._ep_ch_counts.fill(0)
                self._curr_regime = self._configure_episode_emi(ep_idx=ep_idx + 1)

        return True


def plot_training_curve(history: dict, out_dir: str) -> None:
    """Plot raw and moving-average Return & SINR across training episodes."""
    os.makedirs(out_dir, exist_ok=True)
    returns = np.array(history["return"])
    sinrs = np.array(history["sinr"])
    episodes = np.arange(1, len(returns) + 1)

    window = min(20, max(1, len(returns) // 5))
    kernel = np.ones(window) / window
    smooth_ret = np.convolve(returns, kernel, mode="valid")
    smooth_sinr = np.convolve(sinrs, kernel, mode="valid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax1.plot(episodes, returns, alpha=0.25, color="#2980b9", label="Episode Return")
    ax1.plot(
        episodes[window - 1 :],
        smooth_ret,
        color="#1f618d",
        linewidth=2.2,
        label=f"{window}-Ep Moving Avg",
    )
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Cumulative Return")
    ax1.set_title("Gated-DQN Convergence (3GPP InF-DH)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(episodes, sinrs, alpha=0.25, color="#27ae60", label="Mean SINR")
    ax2.plot(
        episodes[window - 1 :],
        smooth_sinr,
        color="#1e8449",
        linewidth=2.2,
        label=f"{window}-Ep Moving Avg",
    )
    ax2.axhline(15.0, color="red", linestyle="--", linewidth=1.0, label="15 dB Gate")
    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Mean Downlink SINR (dB)")
    ax2.set_title("Gated-DQN Downlink SINR Progression")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig0_dqn_convergence.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--sim-time", type=float, default=6.0)
    parser.add_argument("--save-path", type=str, default="dqn_3gpp_inf_dh")
    parser.add_argument("--out-dir", type=str, default="plots_py")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--emi-prob",
        type=float,
        default=0.5,
        help="Probability of randomized EMI burst after warmup (matches train_bd3qn.py)",
    )
    args = parser.parse_args()

    cfg = FactoryConfig(sim_time=args.sim_time)
    env = Industrial5GPyEnv(cfg=cfg, use_sinr_gate=True, seed=args.seed)
    total_timesteps = args.episodes * env.max_steps

    print(
        f"Training Gated-DQN on 3GPP TR 38.901 InF-DH for {args.episodes} episodes "
        f"({total_timesteps} steps | {cfg.num_channels} BWPs | obs_dim={env.observation_space.shape[0]} | "
        f"action_space={env.action_space.n} | emi_prob={args.emi_prob})..."
    )

    model = GatedDQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=30000,
        learning_starts=512,
        batch_size=128,
        gamma=0.95,
        tau=0.01,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=1,
        exploration_fraction=0.80,
        exploration_initial_eps=0.90,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=args.seed,
        verbose=0,
    )

    callback = TrainingMetricsCallback(
        num_channels=cfg.num_channels,
        emi_prob=args.emi_prob,
        warmup_eps=40,
        seed=args.seed,
        print_every=max(1, args.episodes // 10),
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.cfg.enable_industrial_emi = False
    model.save(args.save_path)
    plot_training_curve(callback.history, args.out_dir)

    np.savez(
        os.path.join(args.out_dir, "dqn_history.npz"),
        **{k: np.array(v) for k, v in callback.history.items()},
    )
    print(f"Saved model to '{args.save_path}.zip' and metrics to '{args.out_dir}/'.")


if __name__ == "__main__":
    main()