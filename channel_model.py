"""
channel_model.py
Vectorized implementation of the 3GPP TR 38.901 Indoor Factory Dense High (InF-DH)
wireless propagation model, including LoS probability, path loss, spatially correlated
log-normal shadowing, Rayleigh/Rician small-scale fading, and co-channel BWP interference.
"""

import numpy as np
from config import FactoryConfig


class ThreeGPPInFDHChannel:
    """
    Computes link gains, path loss, shadowing, and downlink SINR according to
    3GPP TR 38.901 Tables 7.4.1-1 and 7.4.2-1 (InF-DH scenario).
    """

    def __init__(self, cfg: FactoryConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.total_ues = cfg.num_stationary_ues + cfg.num_mobile_agvs

        # Thermal noise power across 10 MHz BWP: -174 dBm/Hz + 10*log10(B) + NF
        self.noise_power_dbm = (
            -174.0 + 10.0 * np.log10(cfg.bwp_bandwidth_hz) + cfg.noise_figure_db
        )
        self.noise_power_mw = 10.0 ** (self.noise_power_dbm / 10.0)

        # 3GPP TR 38.901 Table 7.4.2-1 LoS decay constant k_subsce for InF-DH (h_BS > h_c)
        height_ratio = (cfg.bs_height_m - cfg.ut_height_m) / (
            cfg.clutter_height_m - cfg.ut_height_m
        )
        self.k_subsce = -(cfg.clutter_size_m / np.log(1.0 - cfg.clutter_density)) * height_ratio

        self.shadow_db = self.rng.normal(0.0, 4.0, size=(cfg.num_gnbs, self.total_ues))
        self.los_state = np.ones((cfg.num_gnbs, self.total_ues), dtype=bool)

    def reset(self, ue_positions: np.ndarray) -> None:
        """Sample initial LoS/NLoS link states and log-normal shadow fading at episode start."""
        d_2d, _ = self._compute_distances(ue_positions)
        pr_los = np.exp(-d_2d / self.k_subsce)
        self.los_state = self.rng.random(size=d_2d.shape) < pr_los
        sigma = np.where(self.los_state, 4.3, 4.0)
        self.shadow_db = self.rng.normal(0.0, sigma)

    def _compute_distances(self, ue_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute pairwise 2D horizontal and 3D slant distances between all gNBs and UEs."""
        diff = self.cfg.gnb_positions[:, np.newaxis, :] - ue_positions[np.newaxis, :, :]
        d_2d = np.linalg.norm(diff, axis=2)
        d_2d = np.maximum(d_2d, 1.0)

        dz = self.cfg.bs_height_m - self.cfg.ut_height_m
        d_3d = np.sqrt(d_2d ** 2 + dz ** 2)
        return d_2d, d_3d

    def update_channel_gains(
        self, ue_positions: np.ndarray, ue_speeds: np.ndarray
    ) -> np.ndarray:
        """Compute instantaneous received signal power (in dBm) from every gNB to every UE."""
        d_2d, d_3d = self._compute_distances(ue_positions)
        fc = self.cfg.carrier_freq_ghz

        # 1. Update LoS/NLoS state transitions (scaled by step_dt)
        pr_los = np.exp(-d_2d / self.k_subsce)
        base_flip = np.where(ue_speeds[np.newaxis, :] > 0.1, 0.15, 0.02)
        flip_prob = base_flip * (self.cfg.step_dt / 0.25)
        flip_mask = self.rng.random(size=d_2d.shape) < flip_prob
        new_los = self.rng.random(size=d_2d.shape) < pr_los
        self.los_state = np.where(flip_mask, new_los, self.los_state)

        # 2. 3GPP TR 38.901 Table 7.4.1-1 Path Loss Equations (InF-DH)
        pl_los = 31.84 + 21.50 * np.log10(d_3d) + 19.00 * np.log10(fc)
        pl_nlos_raw = 33.63 + 21.90 * np.log10(d_3d) + 20.00 * np.log10(fc)
        pl_nlos = np.maximum(pl_los, pl_nlos_raw)
        path_loss_db = np.where(self.los_state, pl_los, pl_nlos)

        # 3. Gudmundson Autoregressive Log-Normal Shadowing
        dist_moved = ue_speeds[np.newaxis, :] * self.cfg.step_dt
        corr = np.exp(-dist_moved / self.cfg.shadow_corr_dist_m)
        sigma_sf = np.where(self.los_state, 4.3, 4.0)
        innovation = self.rng.normal(0.0, sigma_sf)
        self.shadow_db = corr * self.shadow_db + np.sqrt(1.0 - corr ** 2) * innovation

        # 4. Small-scale fading
        rayleigh_gain = self.rng.exponential(scale=1.0, size=d_2d.shape)
        fading_db = np.where(
            self.los_state,
            self.rng.normal(0.0, 1.5, size=d_2d.shape),
            10.0 * np.log10(np.maximum(rayleigh_gain, 1e-3)),
        )

        rx_power_dbm = self.cfg.tx_power_dbm - path_loss_db - self.shadow_db + fading_db
        return rx_power_dbm

    def compute_ue_sinr(
        self,
        rx_power_dbm: np.ndarray,
        serving_gnb: np.ndarray,
        gnb_channels: list[int],
        gnb_prb_load: np.ndarray,
    ) -> np.ndarray:
        """Calculate downlink SINR (in dB) for each UE."""
        rx_power_mw = 10.0 ** (rx_power_dbm / 10.0)
        channels_arr = np.asarray(gnb_channels, dtype=int)
        sinr_db = np.zeros(self.total_ues, dtype=np.float64)

        for u in range(self.total_ues):
            srv = serving_gnb[u]
            srv_ch = channels_arr[srv]
            sig_mw = rx_power_mw[srv, u]

            co_channel_mask = (channels_arr == srv_ch) & (np.arange(self.cfg.num_gnbs) != srv)
            interf_mw = np.sum(rx_power_mw[co_channel_mask, u] * gnb_prb_load[co_channel_mask])

            sinr_linear = sig_mw / (self.noise_power_mw + interf_mw)
            sinr_db[u] = 10.0 * np.log10(max(sinr_linear, 1e-6))

        return sinr_db