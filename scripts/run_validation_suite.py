"""v2 6-DOF Monte Carlo Sweep, 3-Way Controller Benchmark, MEKF15 Bias/NIS & C++ PIL Latency Suite."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import chi2

from rpo.config import R_EARTH, SimConfig
from rpo.guidance import GlideSlopeGuidance, LQRGuidance, SlidingModeGuidance
from rpo.physics import mean_motion
from rpo.sim import SimulationEngine

ASSETS_DIR = ROOT / "docs" / "assets"


@dataclass
class CaseMetrics:
    law: str
    status: str
    docked: bool
    lat_x_m: float
    lat_z_m: float
    radial_m: float
    pos_err_m: float
    vel_err_mps: float
    att_err_deg: float
    fov_locked: bool
    rw_sat_pct: float
    pulse_count: int
    dv_mps: float
    dock_time_s: float
    mean_nis: float


def _run_case(args: tuple[int, str, float]) -> CaseMetrics:
    idx, law, dt_s = args
    rng = np.random.default_rng(5000 + idx)
    rho0 = np.array([15.0, -80.0, -6.0]) + rng.normal(0.0, [2.0, 4.0, 1.5])
    rho_dot0 = np.array([0.0, 0.05, 0.0]) + rng.normal(0.0, [0.015, 0.03, 0.015])
    init_att_err_deg = float(rng.normal(0.0, 8.0))

    cfg = SimConfig(
        dt_s=dt_s,
        max_time_s=480.0,
        seed=1000 + idx,
        actuator_mode="pwpf",
        dof_mode="6dof",
        nav_mode="mekf15",
    )
    n_orb = mean_motion(R_EARTH + cfg.orbit.altitude_m)
    guidance = {
        "lqr": LQRGuidance(n_orb, dt_guidance=1.0 / cfg.guidance_rate_hz),
        "smc": SlidingModeGuidance(n_orb),
        "glideslope": GlideSlopeGuidance(n_orb),
    }[law]

    res = SimulationEngine(cfg, guidance=guidance).run(
        rho0, rho_dot0, log_stride=10, stop_on_dock=True, init_att_err_deg=init_att_err_deg
    )

    dr_port = res.rho_true[-1] - res.port_pos[-1]
    p_norm = float(np.linalg.norm(res.port_pos[-1]))
    u_ax = res.port_pos[-1] / p_norm if p_norm > 1e-6 else np.array([0.0, -1.0, 0.0])
    axial = float(np.dot(dr_port, u_ax))
    lat_vec = dr_port - axial * u_ax
    radial = float(np.linalg.norm(lat_vec))

    valid_nis = res.nis[res.meas_accepted & (~np.isnan(res.nis))]
    att_err = float(res.attitude_err_deg[-1]) if res.attitude_err_deg is not None else 0.0
    fov_ok = bool(res.fov_locked[-1]) if res.fov_locked is not None else True
    rw_sat = float(np.max(res.rw_saturation_pct)) if res.rw_saturation_pct is not None else 0.0

    return CaseMetrics(
        law=law,
        status=res.status,
        docked=res.docked,
        lat_x_m=float(lat_vec[0]),
        lat_z_m=float(lat_vec[2]),
        radial_m=radial,
        pos_err_m=float(res.final_pos_err_m),
        vel_err_mps=float(res.final_vel_err_mps),
        att_err_deg=att_err,
        fov_locked=fov_ok,
        rw_sat_pct=rw_sat,
        pulse_count=int(res.pulse_count),
        dv_mps=float(res.dv_used[-1]),
        dock_time_s=float(res.dock_time_s),
        mean_nis=float(np.mean(valid_nis)) if valid_nis.size else float("nan"),
    )


def plot_monte_carlo(mc_cases: list[CaseMetrics], bench: dict[str, list[CaseMetrics]]) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), dpi=300)

    n_tot = len(mc_cases)
    docked = [c for c in mc_cases if c.status == "DOCKED"]
    failed = [c for c in mc_cases if c.status != "DOCKED"]

    radials = np.array([c.radial_m for c in mc_cases])
    cep50 = float(np.percentile(radials, 50))
    cep95 = float(np.percentile(radials, 95))

    ax1.scatter(
        [c.lat_x_m * 100.0 for c in docked],
        [c.lat_z_m * 100.0 for c in docked],
        s=22, alpha=0.72, color="#0284c7", edgecolors="none", label=f"Docked ({len(docked)}/{n_tot})"
    )
    if failed:
        ax1.scatter(
            [c.lat_x_m * 100.0 for c in failed],
            [c.lat_z_m * 100.0 for c in failed],
            s=40, marker="x", color="#dc2626", linewidths=1.5, label=f"Non-Dock ({len(failed)}/{n_tot})"
        )

    ax1.add_patch(Circle((0, 0), cep50 * 100.0, fill=False, color="#16a34a", lw=2.0, ls="-",
                         label=f"50% CEP = {cep50 * 100.0:.2f} cm"))
    ax1.add_patch(Circle((0, 0), cep95 * 100.0, fill=False, color="#f59e0b", lw=2.0, ls="--",
                         label=f"95% Containment = {cep95 * 100.0:.2f} cm"))
    ax1.add_patch(Circle((0, 0), 5.0, fill=False, color="#1e293b", lw=1.4, ls=":",
                         label="IDA Latch Gate (5.0 cm)"))

    lim = max(6.0, min(20.0, cep95 * 135.0))
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_aspect("equal", "box")
    ax1.set_xlabel("Radial Cross-Track Error [cm]", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Out-of-Plane Error [cm]", fontsize=10, fontweight="bold")
    ax1.set_title(f"{n_tot}-Case 6-DOF + MEKF15 + PWPF Dispersion (LQR)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    n_col = sum(1 for c in mc_cases if c.status == "COLLISION")
    n_hc = sum(1 for c in mc_cases if c.status == "HARD_CONTACT")
    n_mis = sum(1 for c in mc_cases if c.status in ("MISSED", "TIMEOUT"))
    mean_att = float(np.mean([c.att_err_deg for c in docked])) if docked else float("nan")
    stats_txt = (
        f"Success: {100.0 * len(docked) / n_tot:.1f}% ({len(docked)}/{n_tot})\n"
        f"Col: {n_col} | Hard: {n_hc} | Miss/Tout: {n_mis}\n"
        f"Mean Δv: {np.mean([c.dv_mps for c in mc_cases]):.2f} m/s | Mean Att: {mean_att:.2f}°"
    )
    ax1.text(0.03, 0.03, stats_txt, transform=ax1.transAxes, fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.94))

    # Right panel: 3-Way Controller Benchmark
    laws = ["lqr", "smc", "glideslope"]
    labels = ["LQR\n(Riccati)", "Sliding Mode\n(SMC)", "Hablani\nGlide-Slope"]
    succ_rates = [100.0 * sum(c.docked for c in bench[k]) / len(bench[k]) for k in laws]
    mean_dvs = [float(np.mean([c.dv_mps for c in bench[k]])) for k in laws]
    cep50_cm = [float(np.median([c.radial_m for c in bench[k]])) * 100.0 for k in laws]

    x = np.arange(len(laws))
    w = 0.26
    b1 = ax2.bar(x - w, succ_rates, width=w, color="#0284c7", label="Docking Success [%]")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x, mean_dvs, width=w, color="#16a34a", label="Mean Δv [m/s]")
    b3 = ax2_r.bar(x + w, cep50_cm, width=w, color="#f59e0b", label="50% CEP [cm]")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 134)
    ax2_r.set_ylim(0, max(max(mean_dvs), max(cep50_cm), 1.0) * 1.48)
    ax2.set_ylabel("Success Rate [%]", fontsize=10, fontweight="bold", color="#0284c7")
    ax2_r.set_ylabel("Δv [m/s]  /  50% CEP [cm]", fontsize=10, fontweight="bold", color="#334155")
    ax2.set_title(f"6-DOF 3-Way Guidance Benchmark ({len(bench['lqr'])} Cases Each)", fontsize=11.5, fontweight="bold")
    ax2_r.grid(False)

    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in b2:
        ax2_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                   f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in b3:
        ax2_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                   f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2,
               frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "monte_carlo_cep.png", dpi=300)
    plt.close(fig)


def plot_ekf_consistency() -> dict[str, float]:
    cfg = SimConfig(
        dt_s=0.01,
        max_time_s=480.0,
        seed=101,
        actuator_mode="pwpf",
        dof_mode="6dof",
        nav_mode="mekf15",
    )
    n_orb = mean_motion(R_EARTH + cfg.orbit.altitude_m)
    rho0 = np.array([15.0, -80.0, -6.0])
    rho_dot0 = np.array([0.0, 0.05, 0.0])

    # Start at 35 deg off-boresight (> 30 deg FoV half-angle) to capture COAST_IMU -> MID_LIDAR -> CLOSE_VBS
    res = SimulationEngine(
        cfg, guidance=LQRGuidance(n_orb, dt_guidance=1.0 / cfg.guidance_rate_hz)
    ).run(rho0, rho_dot0, log_stride=5, stop_on_dock=True, init_att_err_deg=35.0)

    t = res.t
    sensors = res.active_sensor
    acc_mask = res.meas_accepted & (~np.isnan(res.nis))
    rej_mask = res.meas_attempted & (~res.meas_accepted) & (~np.isnan(res.nis))

    mask_3dof = acc_mask & np.isin(sensors, ["FAR_GPS", "MID_LIDAR"])
    mask_6dof = acc_mask & (sensors == "CLOSE_VBS")

    chi3_lo, chi3_hi = float(chi2.ppf(0.025, df=3)), float(chi2.ppf(0.975, df=3))
    chi6_lo, chi6_hi = float(chi2.ppf(0.025, df=6)), float(chi2.ppf(0.975, df=6))

    mean_nis_3 = float(np.mean(res.nis[mask_3dof])) if np.any(mask_3dof) else float("nan")
    mean_nis_6 = float(np.mean(res.nis[mask_6dof])) if np.any(mask_6dof) else float("nan")

    in3 = ((res.nis[mask_3dof] >= chi3_lo) & (res.nis[mask_3dof] <= chi3_hi)) if np.any(mask_3dof) else np.array([], dtype=bool)
    in6 = ((res.nis[mask_6dof] >= chi6_lo) & (res.nis[mask_6dof] <= chi6_hi)) if np.any(mask_6dof) else np.array([], dtype=bool)
    in_all = np.concatenate([in3, in6])
    in_bounds_pct = 100.0 * float(np.mean(in_all)) if in_all.size else float("nan")

    # Identify handover time and contiguous COAST_IMU spans
    vbs_indices = np.where(sensors == "CLOSE_VBS")[0]
    t_handover = float(t[vbs_indices[0]]) if vbs_indices.size else float(t[-1])

    coast_spans: list[tuple[float, float]] = []
    in_coast = False
    c_start = 0.0
    for i_s, mode in enumerate(sensors):
        if mode == "COAST_IMU" and not in_coast:
            in_coast = True
            c_start = float(t[i_s])
        elif mode != "COAST_IMU" and in_coast:
            in_coast = False
            coast_spans.append((c_start, float(t[i_s])))
    if in_coast:
        coast_spans.append((c_start, float(t[-1])))

    pos_err = res.x_hat[:, 0:3] - res.rho_true
    pos_sig3 = 3.0 * res.p_std15[:, 0:3]

    bg_err_urad = (res.gyro_bias_est - res.gyro_bias_true) * 1e6
    bg_sig3_urad = 3.0 * res.p_std15[:, 9:12] * 1e6

    ba_err_mm = (res.accel_bias_est - res.accel_bias_true) * 1e3
    ba_sig3_mm = 3.0 * res.p_std15[:, 12:15] * 1e3

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(4, 1, figsize=(12.0, 11.4), dpi=300, sharex=True)
    ax1, ax2, ax3, ax4 = axes

    for idx_sp, (cs, ce) in enumerate(coast_spans):
        ax1.axvspan(cs, ce, color="#cbd5e1", alpha=0.45, label="COAST_IMU Window" if idx_sp == 0 else None)

    ax1.axhspan(chi3_lo, chi3_hi, xmin=0.0, xmax=max(0.01, (t_handover - t[0]) / max(t[-1] - t[0], 1e-6)),
                color="#0284c7", alpha=0.10, label=f"95% χ²(3) [{chi3_lo:.2f}, {chi3_hi:.2f}]")
    ax1.axhspan(chi6_lo, chi6_hi, xmin=min(0.99, (t_handover - t[0]) / max(t[-1] - t[0], 1e-6)), xmax=1.0,
                color="#16a34a", alpha=0.12, label=f"95% χ²(6) [{chi6_lo:.2f}, {chi6_hi:.2f}]")

    if np.any(mask_3dof):
        ax1.scatter(t[mask_3dof], res.nis[mask_3dof], s=10, alpha=0.70, color="#0284c7",
                    label=f"MID_LIDAR NIS (df=3, mean={mean_nis_3:.2f})")
    if np.any(mask_6dof):
        ax1.scatter(t[mask_6dof], res.nis[mask_6dof], s=10, alpha=0.70, color="#16a34a",
                    label=f"CLOSE_VBS NIS (df=6, mean={mean_nis_6:.2f})")
    if np.any(rej_mask):
        ax1.scatter(t[rej_mask], np.minimum(res.nis[rej_mask], 25.0), s=32, marker="^", color="#dc2626",
                    label=f"Rejected Outliers (n={int(np.sum(rej_mask))})")

    ax1.axhline(cfg.mekf.chi2_gate_3dof, color="#0369a1", ls="--", lw=1.1, label=f"3-DOF Gate ({cfg.mekf.chi2_gate_3dof:.2f})")
    ax1.axhline(cfg.mekf.chi2_gate_6dof, color="#dc2626", ls="--", lw=1.1, label=f"6-DOF Gate ({cfg.mekf.chi2_gate_6dof:.2f})")
    ax1.axvline(t_handover, color="#475569", ls="-.", lw=1.2)
    ax1.set_ylim(0.0, 26.5)
    ax1.set_ylabel("NIS (d²)", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        f"15-State MEKF Regime-Aware NIS Consistency ({in_bounds_pct:.1f}% in 95% Bounds) & Sensor Handover",
        fontsize=11.0, fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=7.6, ncol=3, frameon=True, facecolor="white", framealpha=0.92)

    colors = ["#0284c7", "#16a34a", "#d97706"]
    axis_names = ["X (Radial)", "Y (In-Track)", "Z (Cross-Track)"]
    for i in range(3):
        ax2.plot(t, pos_err[:, i], color=colors[i], lw=1.15, label=f"{axis_names[i]}")
        ax2.plot(t, pos_sig3[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70, label="±3σ Envelope" if i == 0 else None)
        ax2.plot(t, -pos_sig3[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70)
    ax2.axvline(t_handover, color="#475569", ls="-.", lw=1.2, label=f"VBS Handover ({t_handover:.1f}s)")
    ax2.set_ylim(-0.35, 0.35)
    ax2.set_ylabel("Pos Error [m]", fontsize=9.5, fontweight="bold")
    ax2.set_title("MEKF15 Position Error vs. ±3σ Covariance Envelopes", fontsize=11.0, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, ncol=3, frameon=True, facecolor="white", framealpha=0.92)

    b_axes = ["X", "Y", "Z"]
    for i in range(3):
        ax3.plot(t, bg_err_urad[:, i], color=colors[i], lw=1.15, label=f"b_g,{b_axes[i]}")
        ax3.plot(t, bg_sig3_urad[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70, label="±3σ Envelope" if i == 0 else None)
        ax3.plot(t, -bg_sig3_urad[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70)
    ax3.axvline(t_handover, color="#475569", ls="-.", lw=1.2)
    ax3.set_ylabel("Gyro Bias Err [µrad/s]", fontsize=9.5, fontweight="bold")
    ax3.set_title("MEKF15 Gyro Bias Estimation Error vs. ±3σ Covariance", fontsize=11.0, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=8.0, ncol=4, frameon=True, facecolor="white", framealpha=0.92)

    for i in range(3):
        ax4.plot(t, ba_err_mm[:, i], color=colors[i], lw=1.15, label=f"b_a,{b_axes[i]}")
        ax4.plot(t, ba_sig3_mm[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70, label="±3σ Envelope" if i == 0 else None)
        ax4.plot(t, -ba_sig3_mm[:, i], color=colors[i], lw=0.9, ls="--", alpha=0.70)
    ax4.axvline(t_handover, color="#475569", ls="-.", lw=1.2)
    ax4.set_xlabel("Mission Elapsed Time [s]", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Accel Bias Err [mm/s²]", fontsize=9.5, fontweight="bold")
    ax4.set_title("MEKF15 Accelerometer Bias Estimation Error vs. ±3σ Covariance", fontsize=11.0, fontweight="bold")
    ax4.legend(loc="upper right", fontsize=8.0, ncol=4, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "ekf_nis_consistency.png", dpi=300)
    plt.close(fig)

    return {
        "mean_nis_3dof": mean_nis_3,
        "mean_nis_6dof": mean_nis_6,
        "in_bounds_pct": in_bounds_pct,
        "n_rejected": float(np.sum(rej_mask)),
        "t_handover_s": t_handover,
        "final_bg_err_urad": float(np.linalg.norm(bg_err_urad[-1])),
        "init_bg_err_urad": float(np.linalg.norm(bg_err_urad[0])),
        "final_ba_err_mm": float(np.linalg.norm(ba_err_mm[-1])),
        "init_ba_err_mm": float(np.linalg.norm(ba_err_mm[0])),
        "dock_time_s": float(res.dock_time_s),
        "status": res.status,
    }


def plot_pil_latency(dt_s: float = 0.01) -> dict[str, float]:
    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    n_orb = mean_motion(R_EARTH + 400_000.0)

    cfg_py = SimConfig(
        dt_s=dt_s, max_time_s=480.0, seed=101,
        actuator_mode="pwpf", dof_mode="6dof", nav_mode="mekf15", pil_mode=False,
    )
    cfg_pil = SimConfig(
        dt_s=dt_s, max_time_s=480.0, seed=101,
        actuator_mode="pwpf", dof_mode="6dof", nav_mode="mekf15", pil_mode=True,
    )

    t0 = time.perf_counter()
    res_py = SimulationEngine(cfg_py, guidance=LQRGuidance(n_orb)).run(
        rho0, rho_dot0, log_stride=10, stop_on_dock=True, init_att_err_deg=25.0
    )
    wall_py_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_pil = SimulationEngine(cfg_pil, guidance=LQRGuidance(n_orb)).run(
        rho0, rho_dot0, log_stride=10, stop_on_dock=True, init_att_err_deg=25.0
    )
    wall_pil_s = time.perf_counter() - t1

    exec_us = res_pil.pil_exec_us if res_pil.pil_exec_us is not None else np.array([0.0])
    rtt_us = res_pil.pil_rtt_us if res_pil.pil_rtt_us is not None else np.array([0.0])

    exec_p50 = float(np.percentile(exec_us, 50))
    exec_mean = float(np.mean(exec_us))
    exec_p95 = float(np.percentile(exec_us, 95))
    exec_p99 = float(np.percentile(exec_us, 99))
    exec_max = float(np.max(exec_us))

    rtt_p50 = float(np.percentile(rtt_us, 50))
    rtt_mean = float(np.mean(rtt_us))
    rtt_p95 = float(np.percentile(rtt_us, 95))
    rtt_p99 = float(np.percentile(rtt_us, 99))
    rtt_max = float(np.max(rtt_us))

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=300)

    lo = max(1.0, float(np.min(exec_us)) * 0.8)
    hi = max(15000.0, exec_max * 1.4, rtt_max * 1.2)
    bins = np.logspace(math.log10(lo), math.log10(hi), 65)
    ax1.hist(exec_us, bins=bins, alpha=0.72, color="#0284c7", edgecolor="none",
             label=f"C++ Flight Cycle exec_us (mean={exec_mean:.1f} µs)")
    ax1.hist(rtt_us, bins=bins, alpha=0.45, color="#f59e0b", edgecolor="none",
             label=f"Python↔C++ Pipe RTT (mean={rtt_mean:.1f} µs)")

    ax1.axvline(exec_p50, color="#0369a1", ls="-", lw=1.4, label=f"exec p50 = {exec_p50:.1f} µs")
    ax1.axvline(exec_p99, color="#7c3aed", ls="--", lw=1.4, label=f"exec p99 = {exec_p99:.1f} µs")
    ax1.axvline(10_000.0, color="#dc2626", ls="-.", lw=1.8, label="100 Hz Budget (10,000 µs)")

    ax1.set_xscale("log")
    ax1.set_xlabel("Cycle Latency [µs] (log scale)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cycle Count", fontsize=10, fontweight="bold")
    ax1.set_title(f"C++17 Zero-Heap PIL Cycle Latency ({res_pil.pil_cycles:,} Cycles)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    cycles = np.arange(exec_us.size)
    stride = max(1, exec_us.size // 4000)
    ax2.scatter(cycles[::stride], rtt_us[::stride], s=4, alpha=0.35, color="#f59e0b", label="Pipe RTT [µs]")
    ax2.scatter(cycles[::stride], exec_us[::stride], s=4, alpha=0.55, color="#0284c7", label="C++ exec_us [µs]")
    ax2.axhline(10_000.0, color="#dc2626", ls="-.", lw=1.6, label="10,000 µs (100 Hz Budget)")
    ax2.set_yscale("log")
    ax2.set_ylim(1.2, max(25_000.0, rtt_max * 1.6))
    ax2.set_xlabel("Flight Computer Cycle Index (100 Hz)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Latency [µs] (log scale)", fontsize=10, fontweight="bold")
    ax2.set_title("Closed-Loop 100 Hz Execution Profile & Python/C++ Parity", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    att_diff = abs(float(res_pil.attitude_err_deg[-1]) - float(res_py.attitude_err_deg[-1]))
    pos_diff = abs(float(res_pil.final_pos_err_m) - float(res_py.final_pos_err_m))
    dt_diff = abs(float(res_pil.dock_time_s) - float(res_py.dock_time_s))
    speedup = wall_py_s / max(wall_pil_s, 1e-6)
    summary_txt = (
        f"Parity (Py vs C++ PIL): {res_pil.status} @ {res_pil.dock_time_s:.2f}s\n"
        f"|Δt_dock|={dt_diff:.1e}s | |Δpos|={pos_diff:.1e}m | |Δatt|={att_diff:.1e}°\n"
        f"Pulses: {res_pil.pulse_count} vs {res_py.pulse_count} | Δv: {res_pil.dv_used[-1]:.3f} m/s\n"
        f"Wall: Py {wall_py_s:.2f}s vs PIL {wall_pil_s:.2f}s ({speedup:.2f}x faster)\n"
        f"exec p50={exec_p50:.1f} | p95={exec_p95:.1f} | p99={exec_p99:.1f} | max={exec_max:.1f} µs"
    )
    ax2.text(0.03, 0.04, summary_txt, transform=ax2.transAxes, fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.95))

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "pil_latency_benchmark.png", dpi=300)
    plt.close(fig)

    return {
        "cycles": float(res_pil.pil_cycles),
        "dock_time_s": float(res_pil.dock_time_s),
        "final_pos_err_m": float(res_pil.final_pos_err_m),
        "final_vel_err_mps": float(res_pil.final_vel_err_mps),
        "att_err_deg": float(res_pil.attitude_err_deg[-1]),
        "pulse_count": float(res_pil.pulse_count),
        "dv_mps": float(res_pil.dv_used[-1]),
        "wall_py_s": wall_py_s,
        "wall_pil_s": wall_pil_s,
        "speedup": speedup,
        "exec_p50_us": exec_p50,
        "exec_mean_us": exec_mean,
        "exec_p95_us": exec_p95,
        "exec_p99_us": exec_p99,
        "exec_max_us": exec_max,
        "rtt_p50_us": rtt_p50,
        "rtt_mean_us": rtt_mean,
        "rtt_p95_us": rtt_p95,
        "rtt_p99_us": rtt_p99,
        "rtt_max_us": rtt_max,
        "dt_diff": dt_diff,
        "pos_diff": pos_diff,
        "att_diff": att_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Orbital Latch v2 Validation Suite")
    parser.add_argument("--mc-cases", type=int, default=100, help="Number of LQR Monte Carlo cases")
    parser.add_argument("--bench-cases", type=int, default=30, help="Cases per law in 3-way benchmark")
    parser.add_argument("--dt", type=float, default=0.025, help="MC physics step dt_s (default 0.025s = 40 Hz)")
    parser.add_argument("--workers", type=int, default=min(max(1, (os.cpu_count() or 2) - 1), 16), help="Process workers")
    parser.add_argument("--pil-dt", type=float, default=0.01, help="PIL latency benchmark dt_s (default 0.01s = 100 Hz)")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, args.workers)
    dt_mc = args.dt

    t_start = time.perf_counter()
    n_lqr = max(args.mc_cases, args.bench_cases)
    tasks = (
        [(i, "lqr", dt_mc) for i in range(n_lqr)]
        + [(i, "smc", dt_mc) for i in range(args.bench_cases)]
        + [(i, "glideslope", dt_mc) for i in range(args.bench_cases)]
    )
    print(
        f"Running {args.mc_cases}-case 6-DOF + MEKF15 + PWPF Monte Carlo + "
        f"3-way benchmark ({args.bench_cases}x3, {len(tasks)} total runs, dt={dt_mc}s) on {n_workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        all_results = list(pool.map(_run_case, tasks, chunksize=1))

    mc_cases = all_results[:args.mc_cases]
    bench: dict[str, list[CaseMetrics]] = {
        "lqr": all_results[:args.bench_cases],
        "smc": all_results[n_lqr : n_lqr + args.bench_cases],
        "glideslope": all_results[n_lqr + args.bench_cases :],
    }

    plot_monte_carlo(mc_cases, bench)
    print("Generating MEKF15 bias & regime-aware NIS consistency plot...", flush=True)
    mekf_stats = plot_ekf_consistency()
    print("Running C++17 PIL closed-loop parity & latency benchmark...", flush=True)
    pil_stats = plot_pil_latency(dt_s=args.pil_dt)

    n_mc = len(mc_cases)
    radials = np.array([c.radial_m for c in mc_cases])
    docked_mc = [c for c in mc_cases if c.docked]
    print(f"\n=== {n_mc}-CASE 6-DOF MONTE CARLO SUMMARY (LQR, dt={dt_mc}s) ===")
    print(f"  Docked:       {len(docked_mc)}/{n_mc} ({100.0 * len(docked_mc) / n_mc:.1f}%)")
    print(f"  Collision:    {sum(c.status == 'COLLISION' for c in mc_cases)}/{n_mc}")
    print(f"  Hard Contact: {sum(c.status == 'HARD_CONTACT' for c in mc_cases)}/{n_mc}")
    print(f"  Missed/Tout:  {sum(c.status in ('MISSED', 'TIMEOUT') for c in mc_cases)}/{n_mc}")
    print(f"  50% CEP:      {np.percentile(radials, 50) * 100:.2f} cm")
    print(f"  95% Contain:  {np.percentile(radials, 95) * 100:.2f} cm")
    print(f"  Mean dv:      {np.mean([c.dv_mps for c in mc_cases]):.3f} m/s")
    print(f"  Mean Att Err: {np.mean([c.att_err_deg for c in docked_mc]) if docked_mc else float('nan'):.3f} deg")
    print(f"  Mean Pulses:  {np.mean([c.pulse_count for c in mc_cases]):.0f}")

    print(f"\n=== 6-DOF 3-WAY BENCHMARK ({args.bench_cases} CASES EACH) ===")
    for law, items in bench.items():
        r = np.array([c.radial_m for c in items])
        print(f"  {law:10s} | success={100*sum(c.docked for c in items)/len(items):5.1f}% | "
              f"CEP50={np.median(r)*100:5.2f} cm | dv={np.mean([c.dv_mps for c in items]):5.3f} m/s | "
              f"att={np.mean([c.att_err_deg for c in items]):5.2f} deg | "
              f"t_dock={np.mean([c.dock_time_s for c in items]):6.1f} s")

    print("\n=== MEKF15 BIAS & NIS CONSISTENCY (dt=0.01s, init_att_err=35 deg) ===")
    print(f"  Status:          {mekf_stats['status']} at {mekf_stats['dock_time_s']:.2f}s (VBS handover @ {mekf_stats['t_handover_s']:.2f}s)")
    print(f"  Mean NIS (df=3): {mekf_stats['mean_nis_3dof']:.3f} | (df=6): {mekf_stats['mean_nis_6dof']:.3f}")
    print(f"  95% In-Bounds:   {mekf_stats['in_bounds_pct']:.1f}% | Outliers Rejected: {int(mekf_stats['n_rejected'])}")
    print(f"  Gyro Bias Err:   {mekf_stats['init_bg_err_urad']:.1f} -> {mekf_stats['final_bg_err_urad']:.1f} urad/s")
    print(f"  Accel Bias Err:  {mekf_stats['init_ba_err_mm']:.3f} -> {mekf_stats['final_ba_err_mm']:.3f} mm/s^2")

    print(f"\n=== C++17 PIL PARITY & LATENCY BENCHMARK (dt={args.pil_dt}s) ===")
    print(f"  Cycles:     {int(pil_stats['cycles'])} | Docked @ {pil_stats['dock_time_s']:.2f}s | "
          f"pos={pil_stats['final_pos_err_m']:.4f}m | vel={pil_stats['final_vel_err_mps']:.4f}m/s | "
          f"att={pil_stats['att_err_deg']:.3f}deg | pulses={int(pil_stats['pulse_count'])} | dv={pil_stats['dv_mps']:.3f}m/s")
    print(f"  Parity Diff: |dt|={pil_stats['dt_diff']:.1e}s | |dpos|={pil_stats['pos_diff']:.1e}m | |datt|={pil_stats['att_diff']:.1e}deg")
    print(f"  Wall Clock:  Py={pil_stats['wall_py_s']:.2f}s vs PIL={pil_stats['wall_pil_s']:.2f}s ({pil_stats['speedup']:.2f}x)")
    print(f"  C++ exec_us: p50={pil_stats['exec_p50_us']:.2f} | mean={pil_stats['exec_mean_us']:.2f} | "
          f"p95={pil_stats['exec_p95_us']:.2f} | p99={pil_stats['exec_p99_us']:.2f} | max={pil_stats['exec_max_us']:.2f} us")
    print(f"  Pipe rtt_us: p50={pil_stats['rtt_p50_us']:.2f} | mean={pil_stats['rtt_mean_us']:.2f} | "
          f"p95={pil_stats['rtt_p95_us']:.2f} | p99={pil_stats['rtt_p99_us']:.2f} | max={pil_stats['rtt_max_us']:.2f} us")
    print(f"\nSaved plots to {ASSETS_DIR} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
