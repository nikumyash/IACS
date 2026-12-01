"""
config.py
Central configuration module defining the physical factory topology, 3GPP TR 38.901
InF-DH radio parameters, URLLC/AGV traffic profiles, and BD3QN settings.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class FactoryConfig:
    """Holds all physical, radio, traffic, and RL parameters for the simulation."""

    # --- Factory Hall Dimensions (meters) ---
    hall_width: float = 100.0
    hall_height: float = 60.0

    # --- Small-Cell gNB Topology (7 Ceiling-Mounted gNBs -> Direct Star Links to Leader gNB 6) ---
    num_gnbs: int = 7
    gnb_positions: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [18.0, 15.0],  # gNB 0
                [50.0, 15.0],  # gNB 1
                [82.0, 15.0],  # gNB 2
                [18.0, 45.0],  # gNB 3
                [50.0, 45.0],  # gNB 4
                [82.0, 45.0],  # gNB 5
                [50.0, 30.0],  # gNB 6 (Central Leader)
            ],
            dtype=np.float64,
        )
    )
    # Every gNB connects directly to the single central leader (gNB 6)
    backhaul_edges: list[tuple[int, int]] = field(
        default_factory=lambda: [(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6)]
    )
    num_stationary_ues: int = 16
    num_mobile_agvs: int = 12
    agv_min_speed: float = 1.5  # m/s
    agv_max_speed: float = 3.0  # m/s

    # --- 3GPP TR 38.901 Indoor Factory Dense-High (InF-DH) Radio Parameters ---
    carrier_freq_ghz: float = 3.7       # 5G NR Band n78 (3.7 GHz)
    num_channels: int = 4               # 4 orthogonal 10 MHz BWPs (Ch 0, 1, 2, 3)
    bwp_bandwidth_hz: float = 10e6      # 10 MHz per BWP
    tx_power_dbm: float = 24.0          # Small-cell downlink transmit power (24 dBm)
    noise_figure_db: float = 7.0        # UE receiver noise figure
    bs_height_m: float = 6.0            # Ceiling-mounted gNB height (h_BS > h_clutter)
    ut_height_m: float = 1.5            # Machine / AGV antenna height (h_UT)
    clutter_height_m: float = 2.0       # Average metallic machinery height (h_c)
    clutter_size_m: float = 2.0         # Typical clutter element diameter (d_clutter)
    clutter_density: float = 0.60       # Dense factory clutter coverage (r = 60%)
    shadow_corr_dist_m: float = 10.0    # Gudmundson spatial shadowing decorrelation distance

    # --- Mobility, Handover & Traffic Profiles ---
    step_dt: float = 0.10               # Fast 100 ms RL control interval
    sim_time: float = 6.0               # Episode duration (seconds -> 55 RL steps)
    warmup_time: float = 0.5            # Initial warm-up before RL steps begin
    a3_hysteresis_db: float = 3.0       # Event A3 RSRP handover margin (dB)
    urllc_rate_mbps: float = 0.41       # 410 kbps periodic sensor/actuator traffic
    agv_rate_mbps: float = 8.5          # 8.5 Mbps telemetry/vision stream per AGV

    # --- 15 dB SINR Safety Gate & Reward Targets ---
    sinr_threshold_db: float = 15.0     # Trigger threshold unlocking BWP reconfiguration
    urllc_delay_budget_ms: float = 10.0 # Target end-to-end latency budget
    urllc_pdr_target: float = 0.98      # Target 98% packet delivery ratio

    # --- Localized Industrial Motor / Arc-Welder EMI Burst ---
    enable_industrial_emi: bool = False
    emi_position: tuple[float, float] = (50.0, 30.0)
    emi_channel: int = 0
    emi_start_time: float = 2.0
    emi_end_time: float = 4.5
    emi_peak_power_dbm: float = -42.0
    emi_ref_dist_m: float = 18.0
    emi_cycle_period: float = 25.0
    emi_duty_duration: float = 10.0