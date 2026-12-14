"""Generate deterministic v2 golden vectors from Python M1/M2 flight modules."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpo.actuators import PWPFActuator
from rpo.attitude import (
    ReactionWheelController,
    axis_angle_to_quat,
    desired_docking_attitude,
    quat_mul,
    quat_norm,
    quat_to_dcm,
)
from rpo.config import AttitudeConfig, IMUConfig, MEKFConfig, OrbitConfig, PWPFConfig, R_EARTH
from rpo.guidance import LQRGuidance
from rpo.navigation import MEKF15, measurement_h
from rpo.physics import PortState, circular_orbit_state, eci_to_lvlh_dcm, mean_motion

OUT_DIR = ROOT / "cpp" / "test" / "golden_vectors_v2"


def _save_csv(path: Path, arr: np.ndarray) -> None:
    np.savetxt(path, arr, delimiter=",", fmt="%.17g")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dt = 0.01
    n_steps = 120
    mass_kg = 480.0
    n_orb = mean_motion(R_EARTH + OrbitConfig().altitude_m)
    imu_cfg = IMUConfig()
    mekf_cfg = MEKFConfig()
    att_cfg = AttitudeConfig()
    pwpf_cfg = PWPFConfig()

    rng = np.random.default_rng(2026)

    rho0 = np.array([6.0, -65.0, -2.5], dtype=float)
    v0 = np.array([0.05, 0.85, -0.02], dtype=float)
    q0_bl = quat_norm(np.array([0.996, 0.03, -0.05, 0.06], dtype=float))
    bg0 = np.array([4.0e-5, -3.0e-5, 2.5e-5], dtype=float)
    ba0 = np.array([-2.0e-4, 3.0e-4, -1.5e-4], dtype=float)
    P0 = np.diag(
        [0.5**2] * 3
        + [0.03**2] * 3
        + [math.radians(1.0) ** 2] * 3
        + [1e-4**2] * 3
        + [5e-4**2] * 3
    )

    mekf = MEKF15(
        n_orb,
        rho0,
        v0,
        q0_bl,
        P0=P0,
        imu_cfg=imu_cfg,
        mekf_cfg=mekf_cfg,
        b_g0=bg0,
        b_a0=ba0,
    )
    rw_ctrl = ReactionWheelController(att_cfg)
    lqr = LQRGuidance(n_orb)
    pwpf = PWPFActuator(pwpf_cfg, max_thrust_n=22.0)

    _save_csv(OUT_DIR / "scalars.csv", np.array([[n_orb, dt, mass_kg]], dtype=float))
    _save_csv(OUT_DIR / "rho0.csv", rho0.reshape(1, 3))
    _save_csv(OUT_DIR / "v0.csv", v0.reshape(1, 3))
    _save_csv(OUT_DIR / "q0_bl.csv", q0_bl.reshape(1, 4))
    _save_csv(OUT_DIR / "bg0.csv", bg0.reshape(1, 3))
    _save_csv(OUT_DIR / "ba0.csv", ba0.reshape(1, 3))
    _save_csv(OUT_DIR / "P0.csv", P0)
    _save_csv(OUT_DIR / "K_lqr.csv", lqr.K)

    imu_seq = np.zeros((n_steps, 6), dtype=float)
    meas_meta_seq = np.zeros((n_steps, 3), dtype=float)
    z_seq = np.zeros((n_steps, 7), dtype=float)
    R_flat_seq = np.zeros((n_steps, 36), dtype=float)
    att_in_seq = np.zeros((n_steps, 31), dtype=float)
    lqr_in_seq = np.zeros((n_steps, 9), dtype=float)
    pwpf_in_seq = np.zeros((n_steps, 3), dtype=float)

    mekf_state_seq = np.zeros((n_steps, 16), dtype=float)
    P15_seq = np.zeros((n_steps, 225), dtype=float)
    rw_out_seq = np.zeros((n_steps, 14), dtype=float)
    lqr_out_seq = np.zeros((n_steps, 3), dtype=float)
    pwpf_out_seq = np.zeros((n_steps, 7), dtype=float)

    # Synthetic truth trajectory for generating IMU + sensor packets
    rho_true = rho0.copy() + np.array([0.2, -0.3, 0.1])
    v_true = v0.copy() + np.array([-0.01, 0.02, 0.0])
    q_true_bl = quat_mul(q0_bl, axis_angle_to_quat(np.array([0.2, -0.4, 0.8]), math.radians(0.8)))
    bg_true = bg0 + np.array([2e-5, -1e-5, 1.5e-5])
    ba_true = ba0 + np.array([1.5e-4, -2.0e-4, 1.0e-4])

    r_t0, v_t0 = circular_orbit_state(OrbitConfig().altitude_m, OrbitConfig().inclination_rad)
    C_base = eci_to_lvlh_dcm(r_t0, v_t0)

    R_gps = (mekf_cfg.gps_pos_std_m ** 2) * np.eye(3)
    R_lidar = np.diag([0.08**2, 0.002**2, 0.002**2])
    R_vbs = np.diag([mekf_cfg.vbs_pos_std_m**2] * 3 + [mekf_cfg.vbs_att_std_rad**2] * 3)

    for k in range(n_steps):
        a_cmd_true_b = np.array([
            0.018 * math.sin(0.11 * k),
            0.024 * math.cos(0.07 * k),
            -0.012 * math.sin(0.13 * k),
        ], dtype=float)
        R_true = quat_to_dcm(q_true_bl)
        omega_true_b = np.array([
            0.015 * math.cos(0.08 * k),
            -0.012 * math.sin(0.09 * k),
            n_orb + 0.02 * math.sin(0.05 * k),
        ], dtype=float)
        omega_bl_true = omega_true_b - R_true.T @ np.array([0.0, 0.0, n_orb])
        dq_true = axis_angle_to_quat(omega_bl_true, float(np.linalg.norm(omega_bl_true)) * dt)
        q_true_bl = quat_norm(quat_mul(q_true_bl, dq_true))
        a_true_l = R_true @ a_cmd_true_b
        rho_true = rho_true + v_true * dt + 0.5 * a_true_l * (dt**2)
        v_true = v_true + a_true_l * dt

        gyro_b = omega_true_b + bg_true + rng.normal(0.0, imu_cfg.gyro_noise_std_rads, 3)
        accel_b = a_cmd_true_b + ba_true + rng.normal(0.0, imu_cfg.accel_noise_std_mps2, 3)

        mekf.predict(gyro_b, accel_b, dt)

        # Exercise all 3 sensor modes + COAST_IMU + outliers
        if k in (15, 45, 90):
            mode_id = 0  # COAST_IMU
            nis, accepted = 0.0, False
        elif k < 30:
            mode_id = 1  # FAR_GPS
            z_gps = rho_true + rng.normal(0.0, mekf_cfg.gps_pos_std_m, 3)
            z_seq[k, :3] = z_gps
            R_mat = np.zeros((6, 6), dtype=float)
            R_mat[:3, :3] = R_gps
            R_flat_seq[k] = R_mat.reshape(36)
            upd = mekf.update_gps(z_gps, R_gps)
            nis, accepted = upd.nis, upd.accepted
        elif k < 80:
            mode_id = 2  # MID_LIDAR
            z_lid = measurement_h(rho_true) + rng.normal(0.0, [0.08, 0.002, 0.002])
            if k == 55:
                z_lid[0] += 15.0  # Intentional outlier -> rejected by 14.156 gate
            z_seq[k, :3] = z_lid
            R_mat = np.zeros((6, 6), dtype=float)
            R_mat[:3, :3] = R_lidar
            R_flat_seq[k] = R_mat.reshape(36)
            upd = mekf.update_lidar(z_lid, R_lidar)
            nis, accepted = upd.nis, upd.accepted
        else:
            mode_id = 3  # CLOSE_VBS
            z_p = rho_true + rng.normal(0.0, mekf_cfg.vbs_pos_std_m, 3)
            th_n = rng.normal(0.0, mekf_cfg.vbs_att_std_rad, 3)
            z_q = quat_mul(q_true_bl, axis_angle_to_quat(th_n, float(np.linalg.norm(th_n))))
            if k == 100:
                z_p += np.array([0.8, -0.7, 0.6])
                z_q = quat_mul(z_q, axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.radians(12.0)))
            z_seq[k, :3] = z_p
            z_seq[k, 3:7] = z_q
            R_flat_seq[k] = R_vbs.reshape(36)
            upd = mekf.update_vbs(z_p, z_q, R_vbs)
            nis, accepted = upd.nis, upd.accepted

        imu_seq[k] = np.concatenate((gyro_b, accel_b))
        meas_meta_seq[k] = [float(mode_id), 1.0 if accepted else 0.0, float(nis)]
        mekf_state_seq[k] = np.concatenate(
            (mekf.rho_hat, mekf.v_hat, mekf.q_hat, mekf.b_g_hat, mekf.b_a_hat)
        )
        P15_seq[k] = mekf.P.reshape(225)

        ang_c = 0.02 * k
        C_k = np.array([
            [math.cos(ang_c), math.sin(ang_c), 0.0],
            [-math.sin(ang_c), math.cos(ang_c), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ C_base
        port_pos = np.array([0.0, -2.0, 0.0], dtype=float)
        port_vel = np.array([0.0, 0.0, 0.0], dtype=float)
        tumble = np.array([0.0, 0.0, 0.0], dtype=float)

        if k < 25:
            rho_att = mekf.rho_hat.copy()
        elif k < 55:
            # Near-nadir LOS to exercise w_sing singularity avoidance
            rho_att = np.array([-18.0 + 0.2 * (k - 25), -3.5, 0.5], dtype=float)
        elif k < 90:
            # Inside 15 m with tumbling port -> Rodrigues roll-blend
            tumble = np.array([0.012, -0.008, -0.020], dtype=float)
            port_pos = np.array([0.5 * math.sin(0.05 * k), -2.0 * math.cos(0.05 * k), 0.3], dtype=float)
            port_vel = np.cross(tumble, port_pos)
            frac = (k - 55) / 35.0
            rho_att = port_pos + np.array([0.3, -12.0 * (1.0 - 0.95 * frac), 0.2], dtype=float)
        else:
            # Collinear tumble axis & < 1 m / 1..5 m final port alignment
            tumble = np.array([0.0, 0.025, 0.0], dtype=float)
            port_pos = np.array([0.0, -2.0, 0.0], dtype=float)
            port_vel = np.cross(tumble, port_pos)
            rho_att = port_pos + np.array([0.05, -0.6 - 0.05 * (k - 90), 0.02], dtype=float)

        q_des_bi, _, w_des_b = desired_docking_attitude(rho_att, port_pos, tumble, C_k, n_orb)

        if k % 3 == 0:
            q_bi_in = quat_mul(q_des_bi, axis_angle_to_quat(np.array([0.3, -0.7, 0.6]), math.radians(8.5)))
        else:
            q_bi_in = quat_mul(q_des_bi, axis_angle_to_quat(np.array([0.4, 0.5, -0.2]), math.radians(1.2)))
        omega_b_in = w_des_b + np.array([0.01 * math.sin(0.2 * k), -0.008 * math.cos(0.15 * k), 0.005])
        if k >= 95:
            h_rw_in = np.array([25.2, -25.1, 22.0], dtype=float)
        elif k >= 70:
            h_rw_in = np.array([22.5, -21.8, 10.0], dtype=float)
        else:
            h_rw_in = np.array([4.0 * math.sin(0.1 * k), -3.5 * math.cos(0.1 * k), 2.0], dtype=float)

        tau_rw, tau_dump, sat_pct = rw_ctrl.command(q_bi_in, omega_b_in, h_rw_in, q_des_bi, w_des_b)
        att_in_seq[k] = np.concatenate((
            rho_att, C_k.reshape(9), port_pos, port_vel, tumble, h_rw_in, q_bi_in, omega_b_in
        ))
        rw_out_seq[k] = np.concatenate((q_des_bi, w_des_b, tau_rw, tau_dump, [sat_pct]))

        if k < 30:
            x_lqr = np.array([2.0, 2.5, 0.5, -0.05, -0.1, 0.02, 0.0, 0.0, 0.0], dtype=float)
        elif k < 75:
            x_lqr = np.array([1.5, -14.0, -0.8, 0.02, 0.18, 0.01, 0.0002, -0.0001, 0.0], dtype=float)
        else:
            x_lqr = np.array([0.04, -5.0 + 0.08 * (k - 75), -0.02, -0.005, 0.06, 0.002, 0.0, 0.0, 0.0], dtype=float)
        lqr_in_seq[k] = x_lqr
        a_lqr = lqr.command(k * dt, x_lqr, PortState(pos_lvlh=port_pos, vel_lvlh=port_vel))
        lqr_out_seq[k] = a_lqr

        a_pwpf_in = np.array([
            0.03 * math.sin(0.18 * k),
            0.04 * math.cos(0.12 * k),
            -0.02 * math.sin(0.22 * k),
        ], dtype=float)
        pwpf_in_seq[k] = a_pwpf_in
        pwpf_res = pwpf.step_substepped(a_pwpf_in, mass_kg, dt)
        pwpf_out_seq[k] = np.concatenate((
            pwpf_res.f_avg_lvlh,
            pwpf_res.rcs_state.astype(float),
            [float(pwpf_res.pulse_count)],
        ))

    _save_csv(OUT_DIR / "imu.csv", imu_seq)
    _save_csv(OUT_DIR / "meas_meta.csv", meas_meta_seq)
    _save_csv(OUT_DIR / "z.csv", z_seq)
    _save_csv(OUT_DIR / "R_flat.csv", R_flat_seq)
    _save_csv(OUT_DIR / "att_in.csv", att_in_seq)
    _save_csv(OUT_DIR / "lqr_in.csv", lqr_in_seq)
    _save_csv(OUT_DIR / "pwpf_in.csv", pwpf_in_seq)
    _save_csv(OUT_DIR / "mekf_state.csv", mekf_state_seq)
    _save_csv(OUT_DIR / "P15.csv", P15_seq)
    _save_csv(OUT_DIR / "rw_out.csv", rw_out_seq)
    _save_csv(OUT_DIR / "lqr_out.csv", lqr_out_seq)
    _save_csv(OUT_DIR / "pwpf_out.csv", pwpf_out_seq)

    print(f"Exported {n_steps} v2 golden-vector steps to {OUT_DIR}")


if __name__ == "__main__":
    main()
