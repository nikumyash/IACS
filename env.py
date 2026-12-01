"""
env.py
Pure-Python Gymnasium environment modeling the Private 5G Industrial Small-Cell
Network with 3GPP InF-DH propagation, AGV mobility, Event A3 handovers, TdmaPF
scheduling, PHY+MAC packet delivery ratio (PDR), and SINR+PDR-only state observations.
"""

from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from config import FactoryConfig
from channel_model import ThreeGPPInFDHChannel


class Industrial5GPyEnv(gym.Env):
    """
    RL environment for Dynamic Bandwidth Part (BWP) allocation across industrial gNBs.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: FactoryConfig | None = None,
        use_sinr_gate: bool = True,
        seed: int = 1,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else FactoryConfig()
        self.use_sinr_gate = bool(use_sinr_gate)
        self.base_seed = int(seed)
        self.rng = np.random.default_rng(self.base_seed)

        self.num_gnbs = self.cfg.num_gnbs
        self.num_channels = self.cfg.num_channels
        self.total_ues = self.cfg.num_stationary_ues + self.cfg.num_mobile_agvs
        self.max_steps = int(round((self.cfg.sim_time - self.cfg.warmup_time) / self.cfg.step_dt))

        # Joint discrete action space: 4^7 = 16,384 BWP combinations
        self.action_space = spaces.Discrete(self.num_channels ** self.num_gnbs)

        # Minimalist observation space: ONLY [sinr_norm, pdr] per gNB (2 * num_gnbs = 14)
        obs_dim = self.num_gnbs * 2
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(obs_dim,), dtype=np.float32
        )

        self.channel_model = ThreeGPPInFDHChannel(self.cfg, self.rng)
        self.hops_to_leader = self._compute_backhaul_hops()

        pos = np.asarray(self.cfg.gnb_positions, dtype=np.float64)
        self.gnb_dist_matrix = np.linalg.norm(pos[:, np.newaxis, :] - pos[np.newaxis, :, :], axis=2)

        # Dynamic simulation state arrays
        self.ue_positions = np.zeros((self.total_ues, 2), dtype=np.float64)
        self.ue_velocities = np.zeros((self.total_ues, 2), dtype=np.float64)
        self.ue_rates_mbps = np.zeros(self.total_ues, dtype=np.float64)
        self.ue_sinrs_db = np.zeros(self.total_ues, dtype=np.float64)
        self.serving_gnb = np.zeros(self.total_ues, dtype=int)
        self.gnb_channels = [0] * self.num_gnbs
        self.gnb_prb_load = np.full(self.num_gnbs, 0.3, dtype=np.float64)
        self.gnb_sinrs_db = np.full(self.num_gnbs, 20.0, dtype=np.float64)
        self.prev_gnb_sinrs_db = np.full(self.num_gnbs, 20.0, dtype=np.float64)
        self.prev_gnbs: list[dict] = []
        self.current_step = 0

    def _compute_backhaul_hops(self) -> dict[int, int]:
        """Compute hop counts from every gNB to the central leader via BFS."""
        edges = getattr(self.cfg, "backhaul_edges", [])
        if not edges:
            return {g: (0 if g == self.num_gnbs - 1 else 1) for g in range(self.num_gnbs)}

        children_map: dict[int, list[int]] = {g: [] for g in range(self.num_gnbs)}
        has_parent = set()
        for child, parent in edges:
            if 0 <= parent < self.num_gnbs and 0 <= child < self.num_gnbs:
                children_map[parent].append(child)
                has_parent.add(child)

        roots = [g for g in range(self.num_gnbs) if g not in has_parent]
        if not roots:
            roots = [self.num_gnbs - 1]

        hops = {r: 0 for r in roots}
        queue = deque(roots)
        while queue:
            curr = queue.popleft()
            for nxt in children_map.get(curr, []):
                if nxt not in hops:
                    hops[nxt] = hops[curr] + 1
                    queue.append(nxt)

        for g in range(self.num_gnbs):
            hops.setdefault(g, 1)
        return hops

    @property
    def sim_time(self) -> float:
        """Current simulation timestamp in seconds."""
        return float(self.cfg.warmup_time + self.current_step * self.cfg.step_dt)

    def _decode_action(self, action: int) -> list[int]:
        """Convert flat discrete action integer into per-gNB BWP list."""
        channels = []
        val = int(action)
        for _ in range(self.num_gnbs):
            channels.append(val % self.num_channels)
            val //= self.num_channels
        return channels

    def _encode_action(self, channels: list[int]) -> int:
        """Convert per-gNB BWP channel list back into a single discrete action integer."""
        action = 0
        for i, ch in enumerate(channels):
            action += int(ch) * (self.num_channels ** i)
        return action

    def _is_emi_active(self, t_now: float) -> bool:
        """Return whether industrial EMI is active at timestamp t_now."""
        if not getattr(self.cfg, "enable_industrial_emi", False):
            return False
        if float(getattr(self.cfg, "sim_time", 10.0)) > 15.0:
            period = float(getattr(self.cfg, "emi_cycle_period", 25.0))
            duty = float(getattr(self.cfg, "emi_duty_duration", 10.0))
            return (t_now >= 5.0) and (((t_now - 5.0) % period) < duty)
        return float(self.cfg.emi_start_time) <= t_now <= float(self.cfg.emi_end_time)

    def _apply_industrial_emi_to_ues(self, ue_sinr_db: np.ndarray, t_now: float) -> tuple[np.ndarray, bool]:
        """Degrade downlink SINR for UEs attached to gNBs operating on the jammed EMI channel."""
        active = self._is_emi_active(t_now)
        if not active:
            return ue_sinr_db, False

        mx, my = self.cfg.emi_position
        p_emi_mw = 10.0 ** (float(self.cfg.emi_peak_power_dbm) / 10.0)
        noise_mw = self.channel_model.noise_power_mw
        d0 = float(self.cfg.emi_ref_dist_m)
        jammed_ch = int(self.cfg.emi_channel)

        degraded = ue_sinr_db.copy()
        for u_idx in range(self.total_ues):
            srv = int(self.serving_gnb[u_idx])
            if int(self.gnb_channels[srv]) == jammed_ch:
                d_u = float(np.hypot(self.ue_positions[u_idx, 0] - mx, self.ue_positions[u_idx, 1] - my))
                inr_u = (p_emi_mw / (1.0 + (d_u / d0) ** 2)) / noise_mw
                lin_u = 10.0 ** (float(degraded[u_idx]) / 10.0)
                degraded[u_idx] = float(10.0 * np.log10(max(1e-6, lin_u / (1.0 + inr_u))))

        return degraded, True

    def _apply_sinr_gate(
        self, gnbs: list[dict], proposed_channels: list[int]
    ) -> list[int]:
        """
        SINR + PDR Trigger Gate:
          - Step 0: Unlocked to break initial all-Channel-0 collision.
          - Unlocked when SINR < 15 dB, PDR < 0.98, SINR drops >= 3 dB,
            or a nearby neighbor (< 42 m) shares the same channel with SINR < 22 dB.
        """
        if self.current_step == 0:
            return [int(c) for c in proposed_channels]

        gated = []
        for i in range(self.num_gnbs):
            g = gnbs[i]
            curr_ch = int(g["channel"])
            sinr = float(g["sinr_db"])
            pdr = float(g["pdr"])
            sinr_drop = float(self.prev_gnb_sinrs_db[i]) - sinr

            has_nearby_peer = any(
                j != i
                and gnbs[j]["ues"] > 0
                and int(gnbs[j]["channel"]) == curr_ch
                and self.gnb_dist_matrix[i, j] < 42.0
                for j in range(self.num_gnbs)
            )

            if g["ues"] > 0 and (
                sinr < self.cfg.sinr_threshold_db
                or pdr < self.cfg.urllc_pdr_target
                or sinr_drop >= 3.0
                or (sinr < 22.0 and has_nearby_peer)
            ):
                gated.append(int(proposed_channels[i]))
            else:
                gated.append(curr_ch)
        return gated

    def gate_discrete_action(self, action: int) -> int:
        """Return the post-gate discrete action actually executed in the environment."""
        if not self.use_sinr_gate or not self.prev_gnbs:
            return int(action)
        proposed = self._decode_action(action)
        gated = self._apply_sinr_gate(self.prev_gnbs, proposed)
        return self._encode_action(gated)

    def _init_ues(self) -> None:
        """Place stationary URLLC machines and spawn mobile AGVs across the factory hall."""
        n_stat = self.cfg.num_stationary_ues
        n_agv = self.cfg.num_mobile_agvs

        for u in range(n_stat):
            anchor_gnb = u % self.num_gnbs
            angle = self.rng.uniform(0, 2 * np.pi)
            radius = self.rng.uniform(4.0, 14.0)
            pos = self.cfg.gnb_positions[anchor_gnb] + radius * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            self.ue_positions[u, 0] = np.clip(pos[0], 2.0, self.cfg.hall_width - 2.0)
            self.ue_positions[u, 1] = np.clip(pos[1], 2.0, self.cfg.hall_height - 2.0)
            self.ue_velocities[u] = 0.0
            self.ue_rates_mbps[u] = self.cfg.urllc_rate_mbps

        for idx in range(n_agv):
            u = n_stat + idx
            self.ue_positions[u, 0] = self.rng.uniform(5.0, self.cfg.hall_width - 5.0)
            self.ue_positions[u, 1] = self.rng.uniform(5.0, self.cfg.hall_height - 5.0)
            speed = self.rng.uniform(self.cfg.agv_min_speed, self.cfg.agv_max_speed)
            heading = self.rng.uniform(0, 2 * np.pi)
            self.ue_velocities[u] = speed * np.array([np.cos(heading), np.sin(heading)])
            self.ue_rates_mbps[u] = self.cfg.agv_rate_mbps

    def _move_agvs(self) -> None:
        """Advance mobile AGV positions by step_dt with specular wall reflections."""
        n_stat = self.cfg.num_stationary_ues
        self.ue_positions[n_stat:] += self.ue_velocities[n_stat:] * self.cfg.step_dt

        for u in range(n_stat, self.total_ues):
            if self.ue_positions[u, 0] < 2.0:
                self.ue_positions[u, 0] = 2.0
                self.ue_velocities[u, 0] *= -1.0
            elif self.ue_positions[u, 0] > self.cfg.hall_width - 2.0:
                self.ue_positions[u, 0] = self.cfg.hall_width - 2.0
                self.ue_velocities[u, 0] *= -1.0

            if self.ue_positions[u, 1] < 2.0:
                self.ue_positions[u, 1] = 2.0
                self.ue_velocities[u, 1] *= -1.0
            elif self.ue_positions[u, 1] > self.cfg.hall_height - 2.0:
                self.ue_positions[u, 1] = self.cfg.hall_height - 2.0
                self.ue_velocities[u, 1] *= -1.0

            turn_prob = 0.10 * (self.cfg.step_dt / 0.25)
            if self.rng.random() < turn_prob:
                speed = np.linalg.norm(self.ue_velocities[u])
                turn = self.rng.choice([-np.pi / 2, np.pi / 2])
                curr_ang = np.arctan2(self.ue_velocities[u, 1], self.ue_velocities[u, 0]) + turn
                self.ue_velocities[u] = speed * np.array([np.cos(curr_ang), np.sin(curr_ang)])

    def _update_handovers(self, rx_power_dbm: np.ndarray, initial: bool = False) -> None:
        """Perform Event A3 RSRP-based cell association."""
        if initial:
            self.serving_gnb = np.argmax(rx_power_dbm, axis=0)
            return

        for u in range(self.total_ues):
            curr = self.serving_gnb[u]
            best = int(np.argmax(rx_power_dbm[:, u]))
            if best != curr:
                if rx_power_dbm[best, u] > rx_power_dbm[curr, u] + self.cfg.a3_hysteresis_db:
                    self.serving_gnb[u] = best

    def _evaluate_cell_kpis(self) -> tuple[list[dict], bool]:
        """
        Simulate physical-layer SINR, TdmaPF scheduling capacity, PHY+MAC packet drops
        (PDR), queueing + star backhaul delay, and throughput per gNB.
        """
        speeds = np.linalg.norm(self.ue_velocities, axis=1)
        rx_power_dbm = self.channel_model.update_channel_gains(self.ue_positions, speeds)
        self._update_handovers(rx_power_dbm, initial=False)

        ue_sinr_db = self.channel_model.compute_ue_sinr(
            rx_power_dbm, self.serving_gnb, self.gnb_channels, self.gnb_prb_load
        )
        ue_sinr_db, emi_active = self._apply_industrial_emi_to_ues(ue_sinr_db, self.sim_time)
        self.ue_sinrs_db = ue_sinr_db

        eff_bw_mhz = (self.cfg.bwp_bandwidth_hz / 1e6) * 0.75 * 0.80
        sinr_lin = 10.0 ** (ue_sinr_db / 10.0)
        spec_eff = np.minimum(np.log2(1.0 + sinr_lin), 5.5)
        ue_link_cap_mbps = eff_bw_mhz * spec_eff

        gnbs_telemetry = []
        new_prb_load = np.zeros(self.num_gnbs, dtype=np.float64)

        for g_id in range(self.num_gnbs):
            attached = np.where(self.serving_gnb == g_id)[0]
            n_ues = len(attached)

            if n_ues == 0:
                new_prb_load[g_id] = 0.05
                gnbs_telemetry.append(
                    {
                        "id": g_id,
                        "ues": 0,
                        "channel": int(self.gnb_channels[g_id]),
                        "sinr_db": 30.0,
                        "pdr": 1.0,
                        "delay_ms": 2.0,
                        "throughput_mbps": 0.0,
                        "packets_tx": 0,
                        "packets_rx": 0,
                    }
                )
                continue

            per_ue_alloc_cap = ue_link_cap_mbps[attached] / n_ues
            offered_rates = self.ue_rates_mbps[attached]
            attached_sinrs = ue_sinr_db[attached]

            prb_util = float(
                np.clip(np.sum(offered_rates / np.maximum(ue_link_cap_mbps[attached], 0.5)), 0.05, 1.0)
            )
            new_prb_load[g_id] = prb_util

            # 1. PHY-layer decoding success probability (drops sharply when SINR < 6 dB)
            phy_succ = 1.0 / (1.0 + np.exp(-0.55 * (attached_sinrs - 2.0)))
            mean_phy_succ = float(np.mean(phy_succ))

            # 2. MAC buffer/congestion success probability when offered load exceeds BWP capacity
            total_offered = float(np.sum(offered_rates))
            load_ratio = total_offered / max(float(np.sum(per_ue_alloc_cap)), 0.1)
            if load_ratio <= 0.85:
                mac_succ = 1.0 - 0.015 * load_ratio
            else:
                mac_succ = float(np.clip(0.85 / load_ratio, 0.15, 0.985))

            pdr = float(np.clip(mean_phy_succ * mac_succ, 0.0, 1.0))

            # Concrete packet counts over step_dt (assuming 1 kB average packet size)
            packets_tx = max(1, int(round((total_offered * 1e6 * self.cfg.step_dt) / 8000.0)))
            packets_rx = int(self.rng.binomial(packets_tx, pdr))

            # Effective throughput reflects both allocated link capacity and surviving packets
            achieved_rates = np.minimum(offered_rates, per_ue_alloc_cap) * phy_succ
            total_tput = float(np.sum(achieved_rates))

            # End-to-End Delay = Air-interface HARQ (3.5 ms) + RLC queueing + Direct star hop to Leader
            queue_delay_ms = 2.0 + 18.0 * (max(0.0, load_ratio - 0.35) ** 1.6)
            backhaul_delay_ms = 1.2 * self.hops_to_leader.get(g_id, 1)
            avg_delay_ms = float(np.clip(3.5 + queue_delay_ms + backhaul_delay_ms, 3.5, 65.0))

            avg_sinr_db = float(np.mean(attached_sinrs))

            gnbs_telemetry.append(
                {
                    "id": g_id,
                    "ues": int(n_ues),
                    "channel": int(self.gnb_channels[g_id]),
                    "sinr_db": avg_sinr_db,
                    "pdr": pdr,
                    "delay_ms": avg_delay_ms,
                    "throughput_mbps": total_tput,
                    "packets_tx": packets_tx,
                    "packets_rx": packets_rx,
                }
            )

        self.gnb_prb_load = new_prb_load
        self.prev_gnb_sinrs_db = self.gnb_sinrs_db.copy()
        self.gnb_sinrs_db = np.array([g["sinr_db"] for g in gnbs_telemetry], dtype=np.float64)
        return gnbs_telemetry, emi_active

    def _build_obs(self, gnbs: list[dict]) -> np.ndarray:
        """
        Minimalist state vector containing ONLY normalized SINR and PDR per gNB.
        """
        feats = []
        for i in range(self.num_gnbs):
            g = gnbs[i]
            if g["ues"] > 0:
                sinr_norm = float(np.clip((g["sinr_db"] + 5.0) / 40.0, -0.5, 1.5))
                pdr = float(np.clip(g["pdr"], 0.0, 1.0))
            else:
                sinr_norm = 0.9
                pdr = 1.0
            feats.extend([sinr_norm, pdr])
        return np.asarray(feats, dtype=np.float32)

    def _compute_reward(
        self, curr_gnbs: list[dict], switches: int
    ) -> float:
        """
        SINR + PDR + Outage Avoidance reward minus BWP switching overhead.
        """
        active_curr = [g for g in curr_gnbs if g["ues"] > 0]
        if not active_curr:
            return 0.0

        sinrs = np.array([g["sinr_db"] for g in active_curr], dtype=np.float64)
        pdrs = np.array([g["pdr"] for g in active_curr], dtype=np.float64)

        sinr_score = float(np.mean(np.clip((sinrs + 5.0) / 42.0, -0.2, 1.15)))
        min_sinr_score = float(np.clip((np.min(sinrs) + 5.0) / 42.0, -0.3, 1.0))
        pdr_penalty = float(np.mean(np.maximum(0.0, (self.cfg.urllc_pdr_target - pdrs) * 8.0)))
        outage_frac = float(np.mean(sinrs < self.cfg.sinr_threshold_db))

        n_act = len(active_curr)
        c_switch = 0.08 * (switches / n_act)

        reward = (
            1.40 * sinr_score
            + 0.45 * min_sinr_score
            + 1.20 * float(np.mean(pdrs))
            - pdr_penalty
            - 0.65 * outage_frac
            - c_switch
        )
        return float(reward)

    def _build_raw_msg(self, gnbs: list[dict], emi_active: bool) -> dict:
        """Assemble telemetry dictionary compatible with evaluation scripts."""
        msg = {
            "time": self.sim_time,
            "gnbs": gnbs,
            "emi_active": bool(emi_active),
        }
        if getattr(self.cfg, "enable_industrial_emi", False):
            msg["emi_pos"] = list(self.cfg.emi_position)
            msg["emi_channel"] = int(self.cfg.emi_channel)
        return msg

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Reset factory UE positions, initial channel assignments, and 3GPP InF-DH channel states."""
        super().reset(seed=seed)
        if seed is not None:
            self.base_seed = int(seed)
        else:
            self.base_seed += 1
        self.rng = np.random.default_rng(self.base_seed)
        self.channel_model.rng = self.rng

        self.current_step = 0
        self.gnb_channels = [0] * self.num_gnbs
        self.gnb_prb_load = np.full(self.num_gnbs, 0.35, dtype=np.float64)

        self._init_ues()
        self.channel_model.reset(self.ue_positions)

        speeds = np.linalg.norm(self.ue_velocities, axis=1)
        rx_power_dbm = self.channel_model.update_channel_gains(self.ue_positions, speeds)
        self._update_handovers(rx_power_dbm, initial=True)

        self.prev_gnbs, emi_active = self._evaluate_cell_kpis()
        self.prev_gnb_sinrs_db = self.gnb_sinrs_db.copy()
        obs = self._build_obs(self.prev_gnbs)
        return obs, {"raw_msg": self._build_raw_msg(self.prev_gnbs, emi_active), "switches": 0}

    def step(self, action: int):
        """Execute one 0.10 s control step: apply gated BWP allocation, move AGVs, and evaluate KPIs."""
        proposed = self._decode_action(action)
        if self.use_sinr_gate and self.prev_gnbs:
            exec_channels = self._apply_sinr_gate(self.prev_gnbs, proposed)
        else:
            exec_channels = proposed

        switches = sum(
            1 for i in range(self.num_gnbs) if int(self.gnb_channels[i]) != int(exec_channels[i])
        )
        self.gnb_channels = list(exec_channels)

        self._move_agvs()
        self.current_step += 1
        curr_gnbs, emi_active = self._evaluate_cell_kpis()
        reward = self._compute_reward(curr_gnbs, switches)

        self.prev_gnbs = curr_gnbs
        terminated = self.current_step >= self.max_steps

        obs = self._build_obs(curr_gnbs)
        info = {
            "raw_msg": self._build_raw_msg(curr_gnbs, emi_active),
            "switches": switches,
            "channels": exec_channels,
        }
        return obs, reward, terminated, False, info