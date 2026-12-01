"""
eval.py
Evaluates BD3QN, Gated-DQN, MAB-UCB, Same-Channel Static, and Random BWP allocation
on the 3GPP TR 38.901 InF-DH Industrial 5G environment across paired Clean and EMI
episodes, saving every single plot as its own standalone image file.
"""

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from config import FactoryConfig
from env import Industrial5GPyEnv
from mab_ucb import MABUCBPolicy
from train_bd3qn import BD3QNAgent


class StaticPolicy:
    """
    Single-channel static BWP assignment: allocates all gNBs to the exact same
    channel (Channel 0) with no spatial coloring.
    """

    def __init__(self, num_gnbs: int, num_channels: int, fixed_channel: int = 0):
        self.num_gnbs = num_gnbs
        self.num_channels = num_channels
        self.channels = [int(fixed_channel) % num_channels] * num_gnbs

    def select_action(self, env: Industrial5GPyEnv) -> int:
        return env._encode_action(self.channels)


class RandomPolicy:
    """Uniform random BWP selection per gNB on every control step."""

    def __init__(self, num_gnbs: int, num_channels: int, seed: int = 123):
        self.num_gnbs = num_gnbs
        self.num_channels = num_channels
        self.rng = np.random.default_rng(seed)

    def select_action(self, env: Industrial5GPyEnv) -> int:
        channels = self.rng.integers(0, self.num_channels, size=self.num_gnbs).tolist()
        return env._encode_action(channels)


def configure_eval_episode(env: Industrial5GPyEnv, ep_idx: int, emi_mode: str, rng: np.random.Generator) -> bool:
    """Configure deterministic Clean or EMI test scenarios so every policy faces identical conditions."""
    if emi_mode == "clean":
        use_emi = False
    elif emi_mode == "emi":
        use_emi = True
    else:
        use_emi = (ep_idx % 2 == 1)

    if not use_emi:
        env.cfg.enable_industrial_emi = False
        return False

    env.cfg.enable_industrial_emi = True
    jammed_ch = int(rng.integers(0, env.num_channels))
    env.cfg.emi_channel = jammed_ch
    env.cfg.emi_position = (
        float(rng.uniform(20.0, env.cfg.hall_width - 20.0)),
        float(rng.uniform(12.0, env.cfg.hall_height - 12.0)),
    )
    t_low = min(1.5, 0.25 * env.cfg.sim_time)
    t_high = max(t_low + 0.25, env.cfg.sim_time - 2.0)
    t_start = float(rng.uniform(t_low, t_high))
    t_dur = float(rng.uniform(1.5, 2.5))
    env.cfg.emi_start_time = t_start
    env.cfg.emi_end_time = min(env.cfg.sim_time - 0.1, t_start + t_dur)
    env.cfg.emi_peak_power_dbm = float(rng.uniform(-46.0, -38.0))
    return True


def evaluate_policy(
    policy_name: str,
    policy_obj,
    cfg: FactoryConfig,
    num_episodes: int,
    base_seed: int,
    emi_mode: str,
    use_sinr_gate: bool,
) -> dict:
    """Run `num_episodes` paired rollouts and collect granular per-step and per-gNB telemetry."""
    env = Industrial5GPyEnv(cfg=FactoryConfig(**vars(cfg)), use_sinr_gate=use_sinr_gate, seed=base_seed)
    scenario_rng = np.random.default_rng(base_seed + 9999)

    data = {
        "policy": policy_name,
        "sinr_overall": [],
        "sinr_clean_steps": [],
        "sinr_emi_steps": [],
        "sinr_clean_episodes": [],
        "sinr_emi_episodes": [],
        "sinr_per_gnb": {g: [] for g in range(env.num_gnbs)},
        "pdr_overall": [],
        "delay_overall": [],
        "throughput_overall": [],
        "switches_per_step": [],
        "episode_returns": [],
        "emi_recovery_steps": [],
        "packets_tx_total": 0,
        "packets_rx_total": 0,
    }

    for ep in range(num_episodes):
        ep_seed = base_seed + ep
        is_emi_ep = configure_eval_episode(env, ep, emi_mode, scenario_rng)
        obs, _ = env.reset(seed=ep_seed)

        if hasattr(policy_obj, "reset_episode"):
            policy_obj.reset_episode()

        ep_return = 0.0
        done = False
        emi_onset_seen = False
        steps_since_emi_onset = 0
        recovered_after_emi = False

        while not done:
            if policy_name == "BD3QN":
                policy_obj.env = env
                action = policy_obj.select_action(obs, epsilon=0.0, deterministic=True)
            elif policy_name == "Gated-DQN":
                raw_act, _ = policy_obj.predict(obs, deterministic=True)
                action = env.gate_discrete_action(int(raw_act))
            elif policy_name == "MAB-UCB":
                action = policy_obj.select_action(env)
                if use_sinr_gate:
                    action = env.gate_discrete_action(action)
                    policy_obj.last_channels = env._decode_action(action)
            else:
                action = policy_obj.select_action(env)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_return += float(reward)

            raw_msg = info["raw_msg"]
            gnbs = raw_msg["gnbs"]
            emi_active_now = bool(raw_msg.get("emi_active", False))

            if policy_name == "MAB-UCB":
                policy_obj.update(gnbs, sinr_threshold_db=cfg.sinr_threshold_db)

            active_sinrs = []
            active_pdrs = []
            active_delays = []
            total_tput = 0.0

            for g in gnbs:
                gid = int(g["id"])
                total_tput += float(g["throughput_mbps"])
                data["packets_tx_total"] += int(g.get("packets_tx", 0))
                data["packets_rx_total"] += int(g.get("packets_rx", 0))
                if g["ues"] > 0:
                    s_val = float(g["sinr_db"])
                    active_sinrs.append(s_val)
                    active_pdrs.append(float(g["pdr"]))
                    active_delays.append(float(g["delay_ms"]))
                    data["sinr_per_gnb"][gid].append(s_val)

            if active_sinrs:
                data["sinr_overall"].extend(active_sinrs)
                data["pdr_overall"].extend(active_pdrs)
                data["delay_overall"].extend(active_delays)
                data["throughput_overall"].append(total_tput)

                if emi_active_now:
                    data["sinr_emi_steps"].extend(active_sinrs)
                else:
                    data["sinr_clean_steps"].extend(active_sinrs)

                if is_emi_ep:
                    data["sinr_emi_episodes"].extend(active_sinrs)
                else:
                    data["sinr_clean_episodes"].extend(active_sinrs)

            data["switches_per_step"].append(int(info.get("switches", 0)))

            if emi_active_now:
                if not emi_onset_seen:
                    emi_onset_seen = True
                    steps_since_emi_onset = 0
                    recovered_after_emi = False
                if not recovered_after_emi:
                    if active_sinrs and min(active_sinrs) >= cfg.sinr_threshold_db:
                        data["emi_recovery_steps"].append(steps_since_emi_onset)
                        recovered_after_emi = True
                    else:
                        steps_since_emi_onset += 1

        if emi_onset_seen and not recovered_after_emi:
            data["emi_recovery_steps"].append(steps_since_emi_onset)

        data["episode_returns"].append(ep_return)

    for k in (
        "sinr_overall",
        "sinr_clean_steps",
        "sinr_emi_steps",
        "sinr_clean_episodes",
        "sinr_emi_episodes",
        "pdr_overall",
        "delay_overall",
        "throughput_overall",
        "switches_per_step",
        "episode_returns",
        "emi_recovery_steps",
    ):
        data[k] = np.asarray(data[k], dtype=np.float64)

    for g in range(env.num_gnbs):
        data["sinr_per_gnb"][g] = np.asarray(data["sinr_per_gnb"][g], dtype=np.float64)

    return data


def compute_cdf_quantiles(arr: np.ndarray, probs=(5, 10, 25, 50, 75, 90, 95)) -> dict[str, float]:
    """Compute empirical CDF percentiles and summary moments."""
    if arr.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), **{f"P{p}": float("nan") for p in probs}}
    q_vals = np.percentile(arr, probs)
    out = {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }
    for p, val in zip(probs, q_vals):
        out[f"P{p}"] = float(val)
    return out


def compute_ecdf(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted values x and exact empirical CDF probabilities y = 1/N .. 1."""
    if arr.size == 0:
        return np.array([]), np.array([])
    x = np.sort(arr)
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def print_comparison_tables(results: dict[str, dict], cfg: FactoryConfig) -> dict:
    """Format and print comprehensive console tables for SINR CDFs, PDR, packet drops, and per-gNB stats."""
    policies = list(results.keys())
    summary_export = {}

    print("\n" + "=" * 106)
    print("OVERALL NETWORK KPI, PACKET DROP & URLLC SLA SUMMARY")
    print("=" * 106)
    header = (
        f"{'Policy':<11} | {'EpRet':>7} | {'MeanSINR':>8} | {'P5 SINR':>7} | "
        f"{'Outage<15dB':>11} | {'MeanPDR':>7} | {'PktDrop%':>8} | {'P95Delay':>8} | {'Tput(Mbps)':>10} | {'Sw/Step':>7}"
    )
    print(header)
    print("-" * 106)

    for name in policies:
        d = results[name]
        sinr = d["sinr_overall"]
        pdr = d["pdr_overall"]
        delay = d["delay_overall"]
        tput = d["throughput_overall"]
        sw = d["switches_per_step"]

        outage_pct = 100.0 * float(np.mean(sinr < cfg.sinr_threshold_db)) if sinr.size else float("nan")
        pkt_tx = max(1, d["packets_tx_total"])
        pkt_rx = d["packets_rx_total"]
        pkt_drop_pct = 100.0 * (1.0 - (pkt_rx / pkt_tx))
        p5_sinr = float(np.percentile(sinr, 5)) if sinr.size else float("nan")
        p95_delay = float(np.percentile(delay, 95)) if delay.size else float("nan")

        print(
            f"{name:<11} | {np.mean(d['episode_returns']):7.2f} | {np.mean(sinr):8.2f} | {p5_sinr:7.2f} | "
            f"{outage_pct:10.2f}% | {np.mean(pdr):7.4f} | {pkt_drop_pct:7.2f}% | {p95_delay:7.2f}ms | "
            f"{np.mean(tput):10.2f} | {np.mean(sw):7.2f}"
        )

        rec = d["emi_recovery_steps"]
        rec_ms = float(np.mean(rec) * cfg.step_dt * 1000.0) if rec.size else float("nan")
        summary_export[name] = {
            "mean_episode_return": float(np.mean(d["episode_returns"])),
            "outage_below_15db_pct": outage_pct,
            "packet_drop_pct": pkt_drop_pct,
            "packets_tx_total": int(d["packets_tx_total"]),
            "packets_rx_total": int(d["packets_rx_total"]),
            "mean_throughput_mbps": float(np.mean(tput)) if tput.size else float("nan"),
            "mean_switches_per_step": float(np.mean(sw)) if sw.size else float("nan"),
            "mean_emi_recovery_ms": rec_ms,
            "sinr_cdf_overall": compute_cdf_quantiles(sinr),
            "sinr_cdf_clean_steps": compute_cdf_quantiles(d["sinr_clean_steps"]),
            "sinr_cdf_emi_steps": compute_cdf_quantiles(d["sinr_emi_steps"]),
            "sinr_cdf_clean_episodes": compute_cdf_quantiles(d["sinr_clean_episodes"]),
            "sinr_cdf_emi_episodes": compute_cdf_quantiles(d["sinr_emi_episodes"]),
            "pdr_cdf": compute_cdf_quantiles(pdr),
            "delay_cdf": compute_cdf_quantiles(delay),
            "sinr_cdf_per_gnb": {
                f"gNB_{g}": compute_cdf_quantiles(d["sinr_per_gnb"][g]) for g in range(cfg.num_gnbs)
            },
        }

    regimes = [
        ("OVERALL SINR CDF (dB)", "sinr_overall"),
        ("CLEAN STEPS SINR CDF (dB)", "sinr_clean_steps"),
        ("EMI-ACTIVE STEPS SINR CDF (dB)", "sinr_emi_steps"),
        ("CLEAN EPISODES SINR CDF (dB)", "sinr_clean_episodes"),
        ("EMI EPISODES SINR CDF (dB)", "sinr_emi_episodes"),
        ("OVERALL PDR CDF", "pdr_overall"),
    ]
    for title, key in regimes:
        print("\n" + "=" * 96)
        print(title)
        print("=" * 96)
        print(
            f"{'Policy':<11} | {'Samples':>7} | {'Mean':>6} | {'P5':>6} | {'P10':>6} | "
            f"{'P25':>6} | {'P50(Med)':>8} | {'P75':>6} | {'P90':>6} | {'P95':>6}"
        )
        print("-" * 96)
        for name in policies:
            q = compute_cdf_quantiles(results[name][key])
            print(
                f"{name:<11} | {q['count']:7d} | {q['mean']:6.3f} | {q['P5']:6.3f} | {q['P10']:6.3f} | "
                f"{q['P25']:6.3f} | {q['P50']:8.3f} | {q['P75']:6.3f} | {q['P90']:6.3f} | {q['P95']:6.3f}"
            )

    print("\n" + "=" * 96)
    print("EMI INTERFERENCE RECOVERY METRICS")
    print("=" * 96)
    for name in policies:
        rec = results[name]["emi_recovery_steps"]
        if rec.size > 0:
            print(
                f"{name:<11} | EMI Events: {rec.size:3d} | Mean Recovery: {np.mean(rec):5.2f} steps "
                f"({np.mean(rec) * cfg.step_dt * 1000.0:6.1f} ms) | Median: {np.median(rec):4.1f} steps"
            )
        else:
            print(f"{name:<11} | EMI Events:   0 (Run with --emi-mode emi or mixed to measure)")

    print("\n" + "=" * 96)
    print("PER-gNB SINR CDF QUANTILES (dB)")
    print("=" * 96)
    for g in range(cfg.num_gnbs):
        print(f"\n--- gNB {g} (pos={cfg.gnb_positions[g].tolist()}) ---")
        print(f"{'Policy':<11} | {'Mean':>6} | {'P10':>6} | {'P25':>6} | {'P50(Med)':>8} | {'P75':>6} | {'P90':>6} | {'<15dB%':>7}")
        print("-" * 75)
        for name in policies:
            arr = results[name]["sinr_per_gnb"][g]
            q = compute_cdf_quantiles(arr)
            out_g = 100.0 * float(np.mean(arr < cfg.sinr_threshold_db)) if arr.size else float("nan")
            print(
                f"{name:<11} | {q['mean']:6.2f} | {q['P10']:6.2f} | {q['P25']:6.2f} | "
                f"{q['P50']:8.2f} | {q['P75']:6.2f} | {q['P90']:6.2f} | {out_g:6.2f}%"
            )

    return summary_export


def _save_single_cdf_plot(
    results: dict[str, dict],
    data_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: str,
    styles: dict,
    vline_x: float | None = None,
    vline_label: str | None = None,
    legend_loc: str = "upper left",
    per_gnb_idx: int | None = None,
) -> None:
    """Helper to save a single standalone CDF figure."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    has_data = False
    for name, d in results.items():
        arr = d["sinr_per_gnb"][per_gnb_idx] if per_gnb_idx is not None else d[data_key]
        x, y = compute_ecdf(arr)
        if x.size > 0:
            has_data = True
            st = styles.get(name, {"lw": 2.0})
            ax.plot(x, y, label=name, **st)

    if not has_data:
        plt.close(fig)
        return

    if vline_x is not None:
        ax.axvline(vline_x, color="black", ls=":", lw=1.3, label=vline_label)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc=legend_loc)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _save_single_bar_plot(
    names: list[str],
    values: list[float],
    colors: list[str],
    title: str,
    ylabel: str,
    out_path: str,
    fmt: str = "{:.2f}",
) -> None:
    """Helper to save a single standalone bar chart figure."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, values, width=0.52, color=colors, edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, values):
        if np.isfinite(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_evaluation_cdfs(results: dict[str, dict], cfg: FactoryConfig, out_dir: str) -> None:
    """Save EVERY diagram as its own standalone image file inside `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    styles = {
        "BD3QN": {"color": "#1e8449", "ls": "-", "lw": 2.4},
        "Gated-DQN": {"color": "#8e44ad", "ls": "--", "lw": 2.1},
        "MAB-UCB": {"color": "#d35400", "ls": (0, (5, 2, 1, 2)), "lw": 2.1},
        "Static": {"color": "#2874a6", "ls": ":", "lw": 2.0},
        "Random": {"color": "#c0392b", "ls": "-.", "lw": 1.8},
    }
    palette_map = {
        "BD3QN": "#1e8449",
        "Gated-DQN": "#8e44ad",
        "MAB-UCB": "#d35400",
        "Static": "#2874a6",
        "Random": "#c0392b",
    }

    # 1. Separate SINR Regime CDF Images
    _save_single_cdf_plot(
        results,
        "sinr_overall",
        "Overall Downlink SINR CDF",
        "Downlink SINR (dB)",
        "Empirical CDF  P(SINR ≤ x)",
        os.path.join(out_dir, "fig1_cdf_sinr_overall.png"),
        styles,
        vline_x=cfg.sinr_threshold_db,
        vline_label="15 dB Gate",
        legend_loc="upper left",
    )
    _save_single_cdf_plot(
        results,
        "sinr_clean_steps",
        "Clean Steps Downlink SINR CDF",
        "Downlink SINR (dB)",
        "Empirical CDF  P(SINR ≤ x)",
        os.path.join(out_dir, "fig2_cdf_sinr_clean.png"),
        styles,
        vline_x=cfg.sinr_threshold_db,
        vline_label="15 dB Gate",
        legend_loc="upper left",
    )
    _save_single_cdf_plot(
        results,
        "sinr_emi_steps",
        "EMI-Active Steps Downlink SINR CDF",
        "Downlink SINR (dB)",
        "Empirical CDF  P(SINR ≤ x)",
        os.path.join(out_dir, "fig3_cdf_sinr_emi.png"),
        styles,
        vline_x=cfg.sinr_threshold_db,
        vline_label="15 dB Gate",
        legend_loc="upper left",
    )

    # 2. Separate QoS CDF Images (PDR and Delay)
    _save_single_cdf_plot(
        results,
        "pdr_overall",
        "Packet Delivery Ratio (PDR) CDF",
        "Packet Delivery Ratio (PDR)",
        "Empirical CDF  P(PDR ≤ x)",
        os.path.join(out_dir, "fig4_cdf_pdr.png"),
        styles,
        vline_x=cfg.urllc_pdr_target,
        vline_label="0.98 PDR Target",
        legend_loc="upper left",
    )
    _save_single_cdf_plot(
        results,
        "delay_overall",
        "End-to-End Delay CDF",
        "End-to-End Delay (ms)",
        "Empirical CDF  P(Delay ≤ x)",
        os.path.join(out_dir, "fig5_cdf_delay.png"),
        styles,
        vline_x=cfg.urllc_delay_budget_ms,
        vline_label="10 ms URLLC Budget",
        legend_loc="lower right",
    )

    # 3. Separate Bar Chart Images (Outage, Packet Drop Rate, Throughput, EMI Recovery)
    names = list(results.keys())
    colors = [palette_map.get(n, "#566573") for n in names]

    outage_vals = [100.0 * float(np.mean(results[n]["sinr_overall"] < cfg.sinr_threshold_db)) for n in names]
    _save_single_bar_plot(
        names,
        outage_vals,
        colors,
        "SINR Outage Rate (< 15 dB)",
        "Outage Percentage (%)",
        os.path.join(out_dir, "fig6_bar_outage.png"),
        fmt="{:.2f}%",
    )

    drop_vals = [
        100.0 * (1.0 - (results[n]["packets_rx_total"] / max(1, results[n]["packets_tx_total"])))
        for n in names
    ]
    _save_single_bar_plot(
        names,
        drop_vals,
        colors,
        "Packet Drop Rate (%)",
        "Dropped Packets (%)",
        os.path.join(out_dir, "fig7_bar_packet_drop.png"),
        fmt="{:.2f}%",
    )

    tput_vals = [float(np.mean(results[n]["throughput_overall"])) for n in names]
    _save_single_bar_plot(
        names,
        tput_vals,
        colors,
        "Mean Network Throughput (Mbps)",
        "Throughput (Mbps)",
        os.path.join(out_dir, "fig8_bar_throughput.png"),
        fmt="{:.2f}",
    )

    rec_vals = [
        float(np.mean(results[n]["emi_recovery_steps"]) * cfg.step_dt * 1000.0)
        if results[n]["emi_recovery_steps"].size > 0
        else 0.0
        for n in names
    ]
    if any(v > 0 for v in rec_vals):
        _save_single_bar_plot(
            names,
            rec_vals,
            colors,
            "Mean EMI Interference Recovery Time (ms)",
            "Recovery Time (ms)",
            os.path.join(out_dir, "fig9_bar_emi_recovery.png"),
            fmt="{:.1f} ms",
        )

    # 4. Separate Per-gNB SINR CDF Images (One image per gNB)
    for g in range(cfg.num_gnbs):
        _save_single_cdf_plot(
            results,
            "sinr_per_gnb",
            f"gNB {g} Downlink SINR CDF (pos={cfg.gnb_positions[g].tolist()})",
            "Downlink SINR (dB)",
            "Empirical CDF  P(SINR ≤ x)",
            os.path.join(out_dir, f"fig10_cdf_sinr_gnb_{g}.png"),
            styles,
            vline_x=cfg.sinr_threshold_db,
            vline_label="15 dB Gate",
            legend_loc="upper left",
            per_gnb_idx=g,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate BD3QN vs Gated-DQN, MAB-UCB, Static, and Random BWP Allocation"
    )
    parser.add_argument("--model-path", type=str, default="bd3qn_3gpp_inf_dh.pt", help="Path to trained BD3QN .pt model")
    parser.add_argument("--dqn-path", type=str, default="dqn_3gpp_inf_dh.zip", help="Path to trained Gated-DQN .zip model")
    parser.add_argument("--episodes", type=int, default=50, help="Number of paired evaluation episodes")
    parser.add_argument("--sim-time", type=float, default=6.0, help="Episode duration in seconds")
    parser.add_argument(
        "--emi-mode",
        type=str,
        choices=["clean", "emi", "mixed"],
        default="mixed",
        help="Evaluation scenario: 'clean', 'emi', or 'mixed'",
    )
    parser.add_argument("--out-dir", type=str, default="eval_results", help="Directory for standalone plots and JSON report")
    parser.add_argument("--seed", type=int, default=100, help="Base evaluation seed")
    parser.add_argument(
        "--gate-baselines",
        action="store_true",
        help="Apply the SINR gate to MAB-UCB/Static/Random baselines too",
    )
    args = parser.parse_args()

    cfg = FactoryConfig(sim_time=args.sim_time)
    dummy_env = Industrial5GPyEnv(cfg=cfg, use_sinr_gate=True, seed=args.seed)

    if not os.path.exists(args.model_path) and not os.path.exists(f"{args.model_path}.pt"):
        raise FileNotFoundError(
            f"Trained BD3QN checkpoint '{args.model_path}' not found. Run train_bd3qn.py first."
        )

    bd3qn_agent = BD3QNAgent.load(args.model_path, env=dummy_env)
    mab_ucb_policy = MABUCBPolicy(cfg.num_gnbs, cfg.num_channels, exploration_c=0.65, discount=0.85, seed=args.seed)
    static_policy = StaticPolicy(cfg.num_gnbs, cfg.num_channels, fixed_channel=0)
    random_policy = RandomPolicy(cfg.num_gnbs, cfg.num_channels, seed=args.seed)

    policies = [("BD3QN", bd3qn_agent, True)]

    dqn_file = args.dqn_path if args.dqn_path.endswith(".zip") else f"{args.dqn_path}.zip"
    if os.path.exists(dqn_file):
        dqn_agent = DQN.load(dqn_file, env=dummy_env)
        policies.append(("Gated-DQN", dqn_agent, True))
    else:
        print(f"Note: '{dqn_file}' not found; skipping Gated-DQN (run train.py to include it).")

    policies.extend(
        [
            ("MAB-UCB", mab_ucb_policy, args.gate_baselines),
            ("Static", static_policy, args.gate_baselines),
            ("Random", random_policy, args.gate_baselines),
        ]
    )

    results = {}
    for name, policy_obj, use_gate in policies:
        print(f"Evaluating {name} across {args.episodes} episodes (emi_mode={args.emi_mode})...")
        results[name] = evaluate_policy(
            policy_name=name,
            policy_obj=policy_obj,
            cfg=cfg,
            num_episodes=args.episodes,
            base_seed=args.seed,
            emi_mode=args.emi_mode,
            use_sinr_gate=use_gate,
        )

    summary_export = print_comparison_tables(results, cfg)
    plot_evaluation_cdfs(results, cfg, args.out_dir)

    json_path = os.path.join(args.out_dir, "eval_metrics_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_export, f, indent=2)

    print(f"\nSaved all individual diagram images and JSON summary to '{args.out_dir}/'.")


if __name__ == "__main__":
    main()