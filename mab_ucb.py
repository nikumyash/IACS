"""
mab_ucb.py
Evaluation-only Multi-Armed Bandit Upper Confidence Bound (Discounted UCB) policy
for online per-gNB Bandwidth Part (BWP) allocation without offline training.
"""

import numpy as np


class MABUCBPolicy:
    """
    Decentralized per-gNB Discounted Upper Confidence Bound (D-UCB) bandit policy.
    Each gNB treats the K orthogonal BWPs as bandit arms and updates arm values online
    from observed SINR and PDR feedback. Discounting (gamma < 1.0) allows rapid
    adaptation when non-stationary EMI bursts jam an active channel.
    """

    def __init__(
        self,
        num_gnbs: int,
        num_channels: int,
        exploration_c: float = 0.65,
        discount: float = 0.85,
        seed: int = 123,
    ):
        self.num_gnbs = int(num_gnbs)
        self.num_channels = int(num_channels)
        self.exploration_c = float(exploration_c)
        self.discount = float(discount)
        self.rng = np.random.default_rng(seed)
        self.reset_episode()

    def reset_episode(self) -> None:
        """Reset per-arm discounted counts and reward accumulators at episode start."""
        self.counts = np.zeros((self.num_gnbs, self.num_channels), dtype=np.float64)
        self.reward_sums = np.zeros((self.num_gnbs, self.num_channels), dtype=np.float64)
        self.last_channels: list[int] | None = None

    def update(self, gnbs: list[dict], sinr_threshold_db: float = 15.0) -> None:
        """Update bandit arm estimates using the latest SINR and PDR telemetry."""
        if self.last_channels is None:
            return

        # Discount historical statistics to track non-stationary EMI and AGV mobility
        self.counts *= self.discount
        self.reward_sums *= self.discount

        for g_idx in range(self.num_gnbs):
            g = gnbs[g_idx]
            arm = int(self.last_channels[g_idx])
            if g["ues"] > 0:
                sinr_norm = float(np.clip((g["sinr_db"] + 5.0) / 42.0, -0.3, 1.15))
                pdr_val = float(np.clip(g["pdr"], 0.0, 1.0))
                outage_pen = 0.50 if float(g["sinr_db"]) < sinr_threshold_db else 0.0
                r = sinr_norm + 0.80 * pdr_val - outage_pen
            else:
                r = 0.90

            self.counts[g_idx, arm] += 1.0
            self.reward_sums[g_idx, arm] += r

    def select_action(self, env) -> int:
        """Choose the BWP arm maximizing the UCB index for each gNB."""
        chosen_channels = []
        for g_idx in range(self.num_gnbs):
            unexplored = np.where(self.counts[g_idx] < 1e-6)[0]
            if unexplored.size > 0:
                arm = int(self.rng.choice(unexplored))
            else:
                total_pulls = max(float(np.sum(self.counts[g_idx])), 1.0001)
                mean_rewards = self.reward_sums[g_idx] / self.counts[g_idx]
                bonuses = self.exploration_c * np.sqrt(
                    (2.0 * np.log(total_pulls)) / self.counts[g_idx]
                )
                ucb_scores = mean_rewards + bonuses
                arm = int(np.argmax(ucb_scores))
            chosen_channels.append(arm)

        self.last_channels = list(chosen_channels)
        return env._encode_action(chosen_channels)