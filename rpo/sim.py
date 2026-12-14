"""Closed-Loop Multi-Rate Simulation Engine & Parallel Monte Carlo Runner."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import math
import os
import numpy as np
from numpy.typing import NDArray

from rpo.actuators import PWPFActuator
from rpo.attitude import (ReactionWheelController, axis_angle_to_quat, dcm_to_quat,
                          desired_docking_attitude, quat_angle_err_deg, quat_mul, quat_to_dcm)
from rpo.config import EKFConfig, R_EARTH, SensorConfig, SimConfig
from rpo.guidance import GlideSlopeGuidance, LQRGuidance, SlidingModeGuidance, ThrusterActuator
from rpo.imu import StrapdownIMU
from rpo.navigation import EKF9, LidarSensor, MEKF15
from rpo.physics import (Spacecraft, TargetMotionModel, circular_orbit_state,
                         eci_to_lvlh_dcm, eci_to_lvlh_relative, lvlh_to_eci_relative, mean_motion)
from rpo.sensors import MultiSensorSuite, check_fov_lock

_AUTO = object()


def _extract_ekf_state(ekf) -> tuple[NDArray, NDArray]:
    x_hat = ekf.x.copy()
    if hasattr(ekf, "p_std9"):
        p_std = ekf.p_std9.copy()
    elif hasattr(ekf, "p_std"):
        p_std = np.asarray(ekf.p_std, dtype=float)[:9].copy()
    else:
        p_std = np.sqrt(np.maximum(np.diag(ekf.P)[:9], 0.0))
    return x_hat, p_std


def _fdir_safe_hold_command(x_hat: NDArray, n_orb: float, standoff_m: float = 30.0) -> NDArray:
    """FDIR Blind-Coast Safe Hold: null closing velocity and retreat to safe standoff."""
    pos = x_hat[0:3]
    vel = x_hat[3:6]
    r = float(np.linalg.norm(pos))
    u_away = (pos / r) if r > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=float)
    a_cw = np.array([
        3.0 * n_orb * n_orb * pos[0] + 2.0 * n_orb * vel[1],
        -2.0 * n_orb * vel[0],
        -n_orb * n_orb * pos[2],
    ], dtype=float)
    if r < standoff_m:
        v_des = 0.10 * u_away
        a_cmd = -0.35 * (vel - v_des) - a_cw
    else:
        p_hold = standoff_m * u_away
        a_cmd = -0.02 * (pos - p_hold) - 0.25 * vel - a_cw
    return np.clip(a_cmd, -0.08, 0.08)


# === 1. CLOSED-LOOP MULTI-RATE SIMULATION ENGINE ===
@dataclass
class SimResult:
    t: NDArray
    rho_true: NDArray
    rho_dot_true: NDArray
    a_t_true: NDArray
    port_pos: NDArray
    x_hat: NDArray
    p_std: NDArray
    a_act: NDArray
    dv_used: NDArray
    nis: NDArray
    meas_accepted: NDArray
    meas_attempted: NDArray
    docked: bool
    dock_time_s: float
    final_pos_err_m: float
    final_vel_err_mps: float
    final_lat_vel_mps: float
    status: str = "TIMEOUT"
    rcs_state: NDArray | None = None
    pulse_count: int = 0
    q_chaser: NDArray | None = None
    attitude_err_deg: NDArray | None = None
    boresight_deg: NDArray | None = None
    fov_locked: NDArray | None = None
    rw_saturation_pct: NDArray | None = None
    gyro_bias_est: NDArray | None = None
    accel_bias_est: NDArray | None = None
    active_sensor: NDArray | None = None
    pil_mean_latency_us: float | None = None   # Mean C++ flight-cycle execution time [us]
    pil_max_latency_us: float | None = None    # Worst-case C++ flight-cycle execution time [us]
    pil_mean_rtt_us: float | None = None       # Mean Python<->C++ pipe round trip [us]
    pil_max_rtt_us: float | None = None        # Worst-case pipe round trip [us]
    pil_cycles: int = 0                        # Number of flight cycles executed by the C++ server
    gyro_bias_true: NDArray | None = None
    accel_bias_true: NDArray | None = None
    p_std15: NDArray | None = None
    pil_exec_us: NDArray | None = None
    pil_rtt_us: NDArray | None = None


class SimulationEngine:
    """Runs 100 Hz truth dynamics, multi-sensor / LIDAR + MEKF15/EKF9 updates, and autopilot."""

    def __init__(self, cfg: SimConfig, guidance=None, sensor=_AUTO, ekf=_AUTO) -> None:
        self.cfg = cfg
        self.guidance = guidance
        p_hz = int(round(1.0 / cfg.dt_s))
        self.sensor_stride = max(1, p_hz // cfg.sensor.rate_hz)
        self.gps_stride = max(1, p_hz // max(1, cfg.mekf.gps_rate_hz))
        self.guidance_stride = max(1, p_hz // cfg.guidance_rate_hz)
        self.pwpf_mode = (cfg.actuator_mode == "pwpf")
        self.six_dof_mode = (cfg.dof_mode == "6dof")

        has_user_sensor = (sensor is not _AUTO) and (sensor is not None)
        if sensor is _AUTO:
            if guidance is not None:
                self.sensor = (
                    MultiSensorSuite(cfg.sensor, cfg.mekf)
                    if cfg.nav_mode == "mekf15"
                    else LidarSensor(cfg.sensor)
                )
            else:
                self.sensor = None
        else:
            self.sensor = sensor

        self._auto_ekf = (ekf is _AUTO) and (guidance is not None or has_user_sensor)
        self._user_ekf = None if ekf is _AUTO else ekf
        self.ekf = self._user_ekf
        self.imu = StrapdownIMU(cfg.imu)

        if self.pwpf_mode:
            self.actuator = PWPFActuator(cfg.pwpf, max_thrust_n=cfg.chaser.max_thrust_n)
        else:
            self.actuator = ThrusterActuator(cfg.chaser.valve_tau_s, cfg.chaser.max_accel_mps2)
        self.rw_ctrl = ReactionWheelController(cfg.attitude)
        self.target_model = TargetMotionModel(
            cfg.target.port_offset_body_m, cfg.target.tumble_omega_rps, cfg.target.residual_accel_mps2
        )

    def run(self, rho0: NDArray, rho_dot0: NDArray, log_stride: int = 10, stop_on_dock: bool = True,
            init_att_err_deg: float = 0.0, init_att_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> SimResult:
        if self.cfg.pil_mode:
            return self._run_pil(rho0, rho_dot0, log_stride, stop_on_dock, init_att_err_deg, init_att_axis)
        cfg, dt = self.cfg, self.cfg.dt_s
        rng = np.random.default_rng(cfg.seed)
        n_steps = int(round(cfg.max_time_s / dt))

        r_t0, v_t0 = circular_orbit_state(cfg.orbit.altitude_m, cfg.orbit.inclination_rad)
        r_c0, v_c0 = lvlh_to_eci_relative(r_t0, v_t0, rho0, rho_dot0)
        tgt = Spacecraft(r_t0.copy(), v_t0.copy(), cfg.target.mass_kg, cfg.target.dry_mass_kg, max_thrust=100.0, j2=cfg.orbit.j2_enabled)
        chaser_max_t = cfg.chaser.max_thrust_n * math.sqrt(3.0) if self.pwpf_mode else cfg.chaser.max_thrust_n
        chs = Spacecraft(
            r_c0.copy(), v_c0.copy(), cfg.chaser.mass_kg, cfg.chaser.dry_mass_kg,
            cfg.chaser.isp_s, chaser_max_t, j2=cfg.orbit.j2_enabled,
            inertia_diag=cfg.attitude.inertia_diag_kgm2,
        )
        n_orb = mean_motion(R_EARTH + cfg.orbit.altitude_m)
        C0 = eci_to_lvlh_dcm(r_t0, v_t0)
        if self.six_dof_mode:
            p0 = self.target_model.port_state(0.0).pos_lvlh
            q_des0, _, w_des0 = desired_docking_attitude(rho0, p0, cfg.target.tumble_omega_rps, C0, n_orb)
            if abs(init_att_err_deg) > 1e-9:
                q_err = axis_angle_to_quat(np.array(init_att_axis, dtype=float), math.radians(init_att_err_deg))
                chs.q_bi = quat_mul(q_des0, q_err)
            else:
                chs.q_bi = q_des0.copy()
            chs.omega_b = w_des0.copy()
            q_bl0 = dcm_to_quat(C0 @ quat_to_dcm(chs.q_bi))
        else:
            q_bl0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        if self._user_ekf is not None:
            self.ekf = self._user_ekf
        elif self._auto_ekf:
            if cfg.nav_mode == "mekf15":
                rho_hat0 = np.asarray(rho0, dtype=float) + rng.normal(0.0, cfg.mekf.init_pos_std_m, 3)
                v_hat0 = np.asarray(rho_dot0, dtype=float) + rng.normal(0.0, cfg.mekf.init_vel_std_mps, 3)
                att_err0 = rng.normal(0.0, cfg.mekf.init_att_std_rad, 3)
                q_hat0 = quat_mul(q_bl0, axis_angle_to_quat(att_err0, float(np.linalg.norm(att_err0))))
                self.ekf = MEKF15(n_orb, rho_hat0, v_hat0, q_hat0, imu_cfg=cfg.imu, mekf_cfg=cfg.mekf)
            else:
                x0_ekf = np.concatenate((
                    np.asarray(rho0, dtype=float) + rng.normal(0.0, 0.5, 3),
                    np.asarray(rho_dot0, dtype=float) + rng.normal(0.0, 0.02, 3),
                    np.zeros(3, dtype=float),
                ))
                P0 = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4])
                self.ekf = EKF9(n_orb, dt, x0_ekf, P0, cfg.ekf)
        else:
            self.ekf = None

        if isinstance(self.ekf, MEKF15):
            self.imu.reset(rng)
        last_gyro_b = chs.omega_b.copy() if self.six_dof_mode else np.array([0.0, 0.0, n_orb], dtype=float)

        self.actuator.reset()

        max_logs = n_steps // max(1, log_stride) + 2
        t_log = np.empty(max_logs)
        rho_log, rdot_log = np.empty((max_logs, 3)), np.empty((max_logs, 3))
        at_log, port_log, act_log = np.empty((max_logs, 3)), np.empty((max_logs, 3)), np.empty((max_logs, 3))
        rcs_log = np.zeros((max_logs, 3), dtype=int)
        q_log = np.zeros((max_logs, 4), dtype=float)
        q_log[:, 0] = 1.0
        atterr_log = np.zeros(max_logs, dtype=float)
        bore_log = np.zeros(max_logs, dtype=float)
        fov_log = np.ones(max_logs, dtype=bool)
        rwsat_log = np.zeros(max_logs, dtype=float)
        xhat_log, pstd_log = np.empty((max_logs, 9)), np.empty((max_logs, 9))
        bg_log = np.zeros((max_logs, 3), dtype=float)
        ba_log = np.zeros((max_logs, 3), dtype=float)
        bg_true_log = np.zeros((max_logs, 3), dtype=float)
        ba_true_log = np.zeros((max_logs, 3), dtype=float)
        pstd15_log = np.zeros((max_logs, 15), dtype=float)
        sensor_log = np.empty(max_logs, dtype="<U10")
        dv_log = np.empty(max_logs)
        nis_log = np.full(max_logs, np.nan)
        acc_log, att_log = np.zeros(max_logs, dtype=bool), np.zeros(max_logs, dtype=bool)
        idx = 0

        a_cmd, a_act = np.zeros(3), np.zeros(3)
        rcs_state = np.zeros(3, dtype=int)
        docked, dock_time, status = False, cfg.max_time_s, "TIMEOUT"
        pos_err = vel_err = lat_vel = float("inf")
        coast_duration_s = 0.0
        fdir_safe_hold = False
        fdir_latched = False
        healthy_vbs_count = 0
        fdir_hold_s = 0.0
        fdir_retries = 0
        last_blackout_reason = ""

        for k in range(n_steps + 1):
            t = k * dt
            C = eci_to_lvlh_dcm(tgt.r, tgt.v)
            rho_true, rho_dot_true = eci_to_lvlh_relative(tgt.r, tgt.v, chs.r, chs.v)
            a_t_lvlh = self.target_model.acceleration_lvlh(t)
            port = self.target_model.port_state(t)

            if self.ekf is not None:
                x_hat, p_std = _extract_ekf_state(self.ekf)
            else:
                x_hat = np.concatenate((rho_true, rho_dot_true, a_t_lvlh))
                p_std = np.zeros(9)

            if self.six_dof_mode:
                R_l_from_b = C @ quat_to_dcm(chs.q_bi)
                q_bl = dcm_to_quat(R_l_from_b)
                q_sun_bl = None
                fov_locked, boresight_deg = check_fov_lock(
                    q_bl, rho_true, port.pos_lvlh, cfg.attitude.fov_half_angle_deg
                )
                q_des_bi, _, w_des_b = desired_docking_attitude(
                    x_hat[0:3], port.pos_lvlh, cfg.target.tumble_omega_rps, C, n_orb
                )
                att_err_deg = quat_angle_err_deg(chs.q_bi, q_des_bi)
                rate_err_deg_s = math.degrees(float(np.linalg.norm(chs.omega_b - w_des_b)))
                rw_sat_pct = min(100.0, 100.0 * float(np.max(np.abs(chs.h_rw))) / max(cfg.attitude.rw_max_momentum_nms, 1e-9))
            else:
                R_l_from_b = np.eye(3)
                q_bl = np.array([1.0, 0.0, 0.0, 0.0])
                _, q_sun_bl, _ = desired_docking_attitude(
                    x_hat[0:3], port.pos_lvlh, cfg.target.tumble_omega_rps, C, n_orb
                )
                fov_locked, boresight_deg = True, 0.0
                q_des_bi, w_des_b = chs.q_bi, np.zeros(3)
                att_err_deg, rate_err_deg_s, rw_sat_pct = 0.0, 0.0, 0.0

            nis, accepted, attempted = np.nan, False, False
            if isinstance(self.sensor, MultiSensorSuite):
                step_sensor_mode, blackout_reason = self.sensor.current_mode(
                    rho_true, q_bl, tgt.r, C, fov_locked=fov_locked, q_sun_bl=q_sun_bl
                )
                is_meas_tick = (
                    (k % self.gps_stride == 0)
                    if step_sensor_mode == "FAR_GPS"
                    else (k % self.sensor_stride == 0)
                )
                if is_meas_tick:
                    attempted = True
                    meas = self.sensor.measure(
                        rho_true, q_bl, tgt.r, C, rng, fov_locked=fov_locked, q_sun_bl=q_sun_bl
                    )
                    step_sensor_mode = meas.sensor_mode
                    if meas.blackout_reason:
                        blackout_reason = meas.blackout_reason
                    if meas.z is not None and self.ekf is not None:
                        if isinstance(self.ekf, MEKF15):
                            if meas.sensor_mode == "FAR_GPS":
                                upd = self.ekf.update_gps(meas.z, meas.R)
                            elif meas.sensor_mode == "MID_LIDAR":
                                upd = self.ekf.update_lidar(meas.z, meas.R)
                            else:
                                upd = self.ekf.update_vbs(meas.z[0:3], meas.z[3:7], meas.R)
                            nis, accepted = upd.nis, upd.accepted
                            x_hat, p_std = _extract_ekf_state(self.ekf)
                        elif meas.sensor_mode == "MID_LIDAR":
                            upd = self.ekf.update(meas.z, meas.R)
                            nis, accepted = upd.nis, upd.accepted
                            x_hat, p_std = _extract_ekf_state(self.ekf)
                if isinstance(self.ekf, MEKF15):
                    if step_sensor_mode == "COAST_IMU":
                        coast_duration_s += dt
                        fdir_hold_s = 0.0
                        if blackout_reason in ("ECLIPSE", "SUN_GLARE"):
                            healthy_vbs_count = 0
                        if blackout_reason:
                            last_blackout_reason = blackout_reason
                        est_range = float(np.linalg.norm(x_hat[0:3]))
                        trigger_s = 1.0 if last_blackout_reason in ("ECLIPSE", "SUN_GLARE") else 1.5
                        if est_range < cfg.mekf.close_vbs_range_m and coast_duration_s >= trigger_s:
                            fdir_safe_hold = True
                            if last_blackout_reason in ("ECLIPSE", "SUN_GLARE"):
                                fdir_latched = True
                    else:
                        coast_duration_s = 0.0
                        last_blackout_reason = ""
                        if fdir_latched:
                            if step_sensor_mode == "CLOSE_VBS" and accepted:
                                healthy_vbs_count += 1
                                if healthy_vbs_count >= 5:
                                    fdir_latched = False
                                    fdir_safe_hold = False
                                    healthy_vbs_count = 0
                                    fdir_hold_s = 0.0
                            elif step_sensor_mode == "MID_LIDAR" and float(np.linalg.norm(x_hat[0:3])) >= 28.0:
                                fdir_hold_s += dt
                                if fdir_hold_s >= 15.0 and fdir_retries < 1:
                                    fdir_retries += 1
                                    fdir_latched = False
                                    fdir_safe_hold = False
                                    healthy_vbs_count = 0
                                    fdir_hold_s = 0.0
                            else:
                                fdir_hold_s = 0.0
                        else:
                            fdir_safe_hold = False
                            healthy_vbs_count = 0
                            fdir_hold_s = 0.0
            elif self.sensor is not None:
                step_sensor_mode = "MID_LIDAR" if fov_locked else "COAST_IMU"
                if k % self.sensor_stride == 0:
                    attempted = True
                    meas = self.sensor.measure(rho_true, rng) if fov_locked else None
                    if meas is None:
                        step_sensor_mode = "COAST_IMU"
                    elif self.ekf is not None:
                        upd = self.ekf.update(meas.z, meas.R)
                        nis, accepted = upd.nis, upd.accepted
                        x_hat, p_std = _extract_ekf_state(self.ekf)
            else:
                step_sensor_mode = "COAST_IMU"

            if (k % self.guidance_stride == 0) and self.guidance is not None:
                if fdir_safe_hold:
                    a_cmd = _fdir_safe_hold_command(x_hat, n_orb)
                else:
                    a_cmd = self.guidance.command(t, x_hat, port)

            dr_port = rho_true - port.pos_lvlh
            dv_port = rho_dot_true - port.vel_lvlh
            pos_err = float(np.linalg.norm(dr_port))
            vel_err = float(np.linalg.norm(dv_port))
            p_norm = float(np.linalg.norm(port.pos_lvlh))
            if p_norm > 1e-6:
                u_ax = port.pos_lvlh / p_norm
                axial_m = float(np.dot(dr_port, u_ax))
                radial_m = float(np.linalg.norm(dr_port - axial_m * u_ax))
                closing_speed = -float(np.dot(dv_port, u_ax))
                lat_vel = float(np.linalg.norm(dv_port - float(np.dot(dv_port, u_ax)) * u_ax))
            else:
                axial_m = float(dr_port[1])
                radial_m = float(math.hypot(dr_port[0], dr_port[2]))
                closing_speed = -float(dv_port[1])
                lat_vel = vel_err

            cone_breach = stop_on_dock and (0.2 < axial_m < 10.0) and (radial_m > max(0.5, axial_m * math.tan(math.radians(25.0))))
            body_collision = stop_on_dock and (axial_m < 0.0) and (0.05 < radial_m < 2.0)
            at_ida_contact = stop_on_dock and (axial_m <= 0.015) and (radial_m <= 0.05)

            term_now = cone_breach or body_collision or at_ida_contact
            if (k % log_stride == 0 or term_now) and idx < max_logs:
                t_log[idx], rho_log[idx], rdot_log[idx] = t, rho_true, rho_dot_true
                at_log[idx], port_log[idx], act_log[idx] = a_t_lvlh, port.pos_lvlh, a_act
                rcs_log[idx] = rcs_state
                q_log[idx] = q_bl
                atterr_log[idx] = att_err_deg
                bore_log[idx] = boresight_deg
                fov_log[idx] = fov_locked
                rwsat_log[idx] = rw_sat_pct
                xhat_log[idx], pstd_log[idx], dv_log[idx] = x_hat, p_std, chs.total_dv
                if isinstance(self.ekf, MEKF15):
                    bg_log[idx] = self.ekf.b_g_hat
                    ba_log[idx] = self.ekf.b_a_hat
                    bg_true_log[idx] = self.imu.b_g
                    ba_true_log[idx] = self.imu.b_a
                    pstd15_log[idx] = self.ekf.p_std15
                sensor_log[idx] = step_sensor_mode
                nis_log[idx], acc_log[idx], att_log[idx] = nis, accepted, attempted
                idx += 1

            if cone_breach or body_collision:
                docked, dock_time, status = False, t, "COLLISION"
                break

            if at_ida_contact:
                att_ok = (not self.six_dof_mode) or (
                    att_err_deg <= cfg.attitude.max_dock_att_err_deg
                    and rate_err_deg_s <= cfg.attitude.max_dock_rate_deg_s
                )
                if (0.0 <= closing_speed <= 0.10) and (vel_err <= cfg.docking.max_vel_err_mps) and (lat_vel <= cfg.docking.max_lat_vel_mps) and att_ok:
                    docked, dock_time, status = True, t, "DOCKED"
                    break
                if axial_m <= 0.0:
                    docked, dock_time = False, t
                    status = "HARD_CONTACT" if (closing_speed > 0.10 or vel_err > cfg.docking.max_vel_err_mps or not att_ok) else "MISSED"
                    break
            if k == n_steps:
                break

            tgt.step(C.T @ (tgt.mass * a_t_lvlh), dt)
            if self.six_dof_mode:
                if isinstance(self.ekf, MEKF15) and getattr(self.sensor, "provides_attitude", False):
                    q_hat_bi = quat_mul(dcm_to_quat(C.T), self.ekf.q_hat)
                    omega_hat_b = last_gyro_b - self.ekf.b_g_hat
                    tau_rw, tau_dump, _ = self.rw_ctrl.command(
                        q_hat_bi, omega_hat_b, chs.h_rw, q_des_bi, w_des_b
                    )
                    a_cmd_b = quat_to_dcm(self.ekf.q_hat).T @ a_cmd
                else:
                    tau_rw, tau_dump, _ = self.rw_ctrl.command(chs.q_bi, chs.omega_b, chs.h_rw, q_des_bi, w_des_b)
                    a_cmd_b = R_l_from_b.T @ a_cmd
                com_off = np.array(cfg.attitude.com_offset_body_m, dtype=float)
                omega_before = chs.omega_b.copy()
                if self.pwpf_mode:
                    act_res = self.actuator.step_substepped(a_cmd_b, chs.mass, dt)
                    f_sub_b = act_res.f_substeps_lvlh
                    n_sub = max(1, len(f_sub_b))
                    dt_sub = dt / n_sub
                    m_before = chs.mass
                    f_eci_acc = np.zeros(3, dtype=float)
                    f_b_acc = np.zeros(3, dtype=float)
                    for s_i in range(len(f_sub_b)):
                        fb = f_sub_b[s_i]
                        R_ib_now = quat_to_dcm(chs.q_bi)
                        f_sub_eci = chs.step(R_ib_now @ fb, dt_sub)
                        f_eci_acc += f_sub_eci
                        f_b_acc += R_ib_now.T @ f_sub_eci
                        tau_dist = np.cross(com_off, fb)
                        chs.step_attitude(tau_rw, tau_dist + tau_dump, dt_sub, gravity_gradient=True)
                    m_mid = max(0.5 * (m_before + chs.mass), 1.0)
                    a_act = (C @ (f_eci_acc / n_sub)) / m_mid
                    a_nongrav_true_b = (f_b_acc / n_sub) / m_mid
                    omega_true_b = 0.5 * (omega_before + chs.omega_b)
                    rcs_state = act_res.rcs_state
                else:
                    a_act_b = self.actuator.step(a_cmd_b, dt)
                    rcs_state = np.sign(a_act_b).astype(int)
                    m_before = chs.mass
                    fb = m_before * a_act_b
                    R_ib_before = quat_to_dcm(chs.q_bi)
                    f_applied = chs.step(R_ib_before @ fb, dt)
                    chs.step_attitude(tau_rw, np.cross(com_off, fb) + tau_dump, dt, gravity_gradient=True)
                    m_mid = max(0.5 * (m_before + chs.mass), 1.0)
                    a_act = (C @ f_applied) / max(chs.mass, 1.0)
                    a_nongrav_true_b = (R_ib_before.T @ f_applied) / m_mid
                    omega_true_b = 0.5 * (omega_before + chs.omega_b)
            elif self.pwpf_mode:
                act_res = self.actuator.step_substepped(a_cmd, chs.mass, dt)
                f_sub_eci = act_res.f_substeps_lvlh @ C
                dt_sub = dt / len(act_res.f_substeps_lvlh)
                m_before = chs.mass
                f_applied_eci = chs.step_substeps(f_sub_eci, dt_sub)
                a_act = (C @ f_applied_eci) / max(0.5 * (m_before + chs.mass), 1.0)
                a_nongrav_true_b = a_act.copy()
                omega_true_b = np.array([0.0, 0.0, n_orb], dtype=float)
                rcs_state = act_res.rcs_state
            else:
                a_act = self.actuator.step(a_cmd, dt)
                rcs_state = np.sign(a_act).astype(int)
                m_before = chs.mass
                f_applied = chs.step(C.T @ (m_before * a_act), dt)
                a_nongrav_true_b = (C @ f_applied) / max(0.5 * (m_before + chs.mass), 1.0)
                omega_true_b = np.array([0.0, 0.0, n_orb], dtype=float)

            if isinstance(self.ekf, MEKF15):
                imu_sample = self.imu.sample(omega_true_b, a_nongrav_true_b, dt, rng)
                last_gyro_b = imu_sample.gyro_b
                self.ekf.predict(imu_sample.gyro_b, imu_sample.accel_b, dt)
            elif self.ekf is not None:
                if self.pwpf_mode:
                    self.ekf.predict(a_act + rng.normal(0.0, cfg.pwpf.accel_noise_std_mps2, 3))
                else:
                    self.ekf.predict(a_act)

        return SimResult(
            t=t_log[:idx], rho_true=rho_log[:idx], rho_dot_true=rdot_log[:idx], a_t_true=at_log[:idx],
            port_pos=port_log[:idx], x_hat=xhat_log[:idx], p_std=pstd_log[:idx], a_act=act_log[:idx],
            dv_used=dv_log[:idx], nis=nis_log[:idx], meas_accepted=acc_log[:idx], meas_attempted=att_log[:idx],
            docked=docked, dock_time_s=dock_time, final_pos_err_m=pos_err,
            final_vel_err_mps=vel_err, final_lat_vel_mps=lat_vel, status=status,
            rcs_state=rcs_log[:idx], pulse_count=int(getattr(self.actuator, "pulse_count", 0)),
            q_chaser=q_log[:idx], attitude_err_deg=atterr_log[:idx],
            boresight_deg=bore_log[:idx], fov_locked=fov_log[:idx], rw_saturation_pct=rwsat_log[:idx],
            gyro_bias_est=bg_log[:idx], accel_bias_est=ba_log[:idx], active_sensor=sensor_log[:idx],
            gyro_bias_true=bg_true_log[:idx] if isinstance(self.ekf, MEKF15) else None,
            accel_bias_true=ba_true_log[:idx] if isinstance(self.ekf, MEKF15) else None,
            p_std15=pstd15_log[:idx] if isinstance(self.ekf, MEKF15) else None,
        )
    def _run_pil(self, rho0: NDArray, rho_dot0: NDArray, log_stride: int, stop_on_dock: bool,
                 init_att_err_deg: float, init_att_axis: tuple[float, float, float]) -> SimResult:
        """Processor-in-the-loop run: Python is the truth plant, the C++17 flight binary is the computer.

        Each 100 Hz cycle Python sends IMU + sensor packets; the C++ server runs MEKF15 predict/update,
        FDIR, guidance, the RW attitude controller and PWPF modulation, and returns thruster pulses and
        wheel torques which Python integrates into the truth dynamics.
        """
        from rpo.pil_bridge import PILBridge

        cfg, dt = self.cfg, self.cfg.dt_s
        if cfg.nav_mode != "mekf15" or cfg.dof_mode != "6dof":
            raise ValueError("pil_mode=True requires nav_mode='mekf15' and dof_mode='6dof'")
        if self.guidance is None or not isinstance(self.sensor, MultiSensorSuite):
            raise ValueError("pil_mode=True requires a guidance law and the MultiSensorSuite sensor")

        rng = np.random.default_rng(cfg.seed)
        n_steps = int(round(cfg.max_time_s / dt))

        # --- Truth plant initialisation (identical RNG order to the Python path) ---
        r_t0, v_t0 = circular_orbit_state(cfg.orbit.altitude_m, cfg.orbit.inclination_rad)
        r_c0, v_c0 = lvlh_to_eci_relative(r_t0, v_t0, rho0, rho_dot0)
        tgt = Spacecraft(r_t0.copy(), v_t0.copy(), cfg.target.mass_kg, cfg.target.dry_mass_kg,
                         max_thrust=100.0, j2=cfg.orbit.j2_enabled)
        chaser_max_t = cfg.chaser.max_thrust_n * math.sqrt(3.0) if self.pwpf_mode else cfg.chaser.max_thrust_n
        chs = Spacecraft(r_c0.copy(), v_c0.copy(), cfg.chaser.mass_kg, cfg.chaser.dry_mass_kg,
                         cfg.chaser.isp_s, chaser_max_t, j2=cfg.orbit.j2_enabled,
                         inertia_diag=cfg.attitude.inertia_diag_kgm2)
        n_orb = mean_motion(R_EARTH + cfg.orbit.altitude_m)
        C0 = eci_to_lvlh_dcm(r_t0, v_t0)
        p0 = self.target_model.port_state(0.0).pos_lvlh
        q_des0, _, w_des0 = desired_docking_attitude(rho0, p0, cfg.target.tumble_omega_rps, C0, n_orb)
        if abs(init_att_err_deg) > 1e-9:
            q_err = axis_angle_to_quat(np.array(init_att_axis, dtype=float), math.radians(init_att_err_deg))
            chs.q_bi = quat_mul(q_des0, q_err)
        else:
            chs.q_bi = q_des0.copy()
        chs.omega_b = w_des0.copy()
        q_bl0 = dcm_to_quat(C0 @ quat_to_dcm(chs.q_bi))

        rho_hat0 = np.asarray(rho0, dtype=float) + rng.normal(0.0, cfg.mekf.init_pos_std_m, 3)
        v_hat0 = np.asarray(rho_dot0, dtype=float) + rng.normal(0.0, cfg.mekf.init_vel_std_mps, 3)
        att_err0 = rng.normal(0.0, cfg.mekf.init_att_std_rad, 3)
        q_hat0 = quat_mul(q_bl0, axis_angle_to_quat(att_err0, float(np.linalg.norm(att_err0))))
        py_ekf = MEKF15(n_orb, rho_hat0, v_hat0, q_hat0, imu_cfg=cfg.imu, mekf_cfg=cfg.mekf)  # initial state only
        P0_diag = np.diag(py_ekf.P).astype(float)
        self.imu.reset(rng)
        init_gyro_b = chs.omega_b.copy()

        max_logs = n_steps // max(1, log_stride) + 2
        t_log = np.empty(max_logs)
        rho_log, rdot_log = np.empty((max_logs, 3)), np.empty((max_logs, 3))
        at_log, port_log, act_log = np.empty((max_logs, 3)), np.empty((max_logs, 3)), np.empty((max_logs, 3))
        rcs_log = np.zeros((max_logs, 3), dtype=int)
        q_log = np.zeros((max_logs, 4), dtype=float)
        q_log[:, 0] = 1.0
        atterr_log = np.zeros(max_logs, dtype=float)
        bore_log = np.zeros(max_logs, dtype=float)
        fov_log = np.ones(max_logs, dtype=bool)
        rwsat_log = np.zeros(max_logs, dtype=float)
        xhat_log, pstd_log = np.empty((max_logs, 9)), np.empty((max_logs, 9))
        bg_log, ba_log = np.zeros((max_logs, 3), dtype=float), np.zeros((max_logs, 3), dtype=float)
        bg_true_log, ba_true_log = np.zeros((max_logs, 3), dtype=float), np.zeros((max_logs, 3), dtype=float)
        sensor_log = np.empty(max_logs, dtype="<U10")
        dv_log = np.empty(max_logs)
        nis_log = np.full(max_logs, np.nan)
        acc_log, att_log = np.zeros(max_logs, dtype=bool), np.zeros(max_logs, dtype=bool)
        idx = 0

        a_act = np.zeros(3)
        rcs_state = np.zeros(3, dtype=int)
        docked, dock_time, status = False, cfg.max_time_s, "TIMEOUT"
        pos_err = vel_err = lat_vel = float("inf")
        last_gyro_b, last_accel_b = init_gyro_b.copy(), np.zeros(3)
        have_imu = False
        pulse_count = 0

        with PILBridge() as bridge:
            bridge.reset(cfg, n_orb, guidance=self.guidance, ekf=None,
                         rho_hat0=rho_hat0, v_hat0=v_hat0, q_hat0=q_hat0, P0_diag=P0_diag,
                         init_gyro_b=init_gyro_b,
                         provides_attitude=bool(getattr(self.sensor, "provides_attitude", True)))

            for k in range(n_steps + 1):
                t = k * dt
                C = eci_to_lvlh_dcm(tgt.r, tgt.v)
                rho_true, rho_dot_true = eci_to_lvlh_relative(tgt.r, tgt.v, chs.r, chs.v)
                a_t_lvlh = self.target_model.acceleration_lvlh(t)
                port = self.target_model.port_state(t)

                # --- Truth-side sensing (what the instruments would measure) ---
                q_bl = dcm_to_quat(C @ quat_to_dcm(chs.q_bi))
                fov_locked, boresight_deg = check_fov_lock(
                    q_bl, rho_true, port.pos_lvlh, cfg.attitude.fov_half_angle_deg
                )
                step_sensor_mode, blackout_reason = self.sensor.current_mode(
                    rho_true, q_bl, tgt.r, C, fov_locked=fov_locked, q_sun_bl=None
                )
                is_meas_tick = (
                    (k % self.gps_stride == 0) if step_sensor_mode == "FAR_GPS" else (k % self.sensor_stride == 0)
                )
                attempted = False
                meas_mode, z_meas, R_meas = "NONE", None, None
                if is_meas_tick:
                    attempted = True
                    meas = self.sensor.measure(rho_true, q_bl, tgt.r, C, rng, fov_locked=fov_locked, q_sun_bl=None)
                    step_sensor_mode = meas.sensor_mode
                    if meas.blackout_reason:
                        blackout_reason = meas.blackout_reason
                    if meas.z is not None:
                        meas_mode, z_meas, R_meas = meas.sensor_mode, meas.z, meas.R

                # --- One C++ flight cycle: predict, update, FDIR, guidance, attitude control, PWPF ---
                out = bridge.step(
                    t_s=t, dt_s=dt, has_imu=have_imu, gyro_b=last_gyro_b, accel_b=last_accel_b,
                    C_lvlh_from_eci=C, port_pos=port.pos_lvlh, port_vel=port.vel_lvlh,
                    mass_kg=chs.mass, h_rw=chs.h_rw, q_bi_truth=chs.q_bi, omega_b_truth=chs.omega_b,
                    sensor_mode=step_sensor_mode, blackout_reason=blackout_reason,
                    meas_mode=meas_mode, z=z_meas, R=R_meas,
                    run_guidance=(k % self.guidance_stride == 0), do_actuate=True,
                )
                x_hat = np.concatenate((out.rho_hat, out.v_hat, np.zeros(3)))
                p_std = out.p_std9.copy()
                nis = out.nis if (meas_mode != "NONE") else np.nan
                accepted = bool(out.accepted) if meas_mode != "NONE" else False
                rcs_state = out.rcs_state
                pulse_count = out.pulse_count
                att_err_deg = quat_angle_err_deg(chs.q_bi, out.q_des_bi)
                rate_err_deg_s = math.degrees(float(np.linalg.norm(chs.omega_b - out.w_des_b)))
                rw_sat_pct = float(out.rw_sat_pct)

                # --- Contact / collision logic (identical to the Python path) ---
                dr_port = rho_true - port.pos_lvlh
                dv_port = rho_dot_true - port.vel_lvlh
                pos_err = float(np.linalg.norm(dr_port))
                vel_err = float(np.linalg.norm(dv_port))
                p_norm = float(np.linalg.norm(port.pos_lvlh))
                if p_norm > 1e-6:
                    u_ax = port.pos_lvlh / p_norm
                    axial_m = float(np.dot(dr_port, u_ax))
                    radial_m = float(np.linalg.norm(dr_port - axial_m * u_ax))
                    closing_speed = -float(np.dot(dv_port, u_ax))
                    lat_vel = float(np.linalg.norm(dv_port - float(np.dot(dv_port, u_ax)) * u_ax))
                else:
                    axial_m = float(dr_port[1])
                    radial_m = float(math.hypot(dr_port[0], dr_port[2]))
                    closing_speed = -float(dv_port[1])
                    lat_vel = vel_err

                cone_breach = stop_on_dock and (0.2 < axial_m < 10.0) and (radial_m > max(0.5, axial_m * math.tan(math.radians(25.0))))
                body_collision = stop_on_dock and (axial_m < 0.0) and (0.05 < radial_m < 2.0)
                at_ida_contact = stop_on_dock and (axial_m <= 0.015) and (radial_m <= 0.05)
                term_now = cone_breach or body_collision or at_ida_contact

                if (k % log_stride == 0 or term_now) and idx < max_logs:
                    t_log[idx], rho_log[idx], rdot_log[idx] = t, rho_true, rho_dot_true
                    at_log[idx], port_log[idx], act_log[idx] = a_t_lvlh, port.pos_lvlh, a_act
                    rcs_log[idx] = rcs_state
                    q_log[idx] = q_bl
                    atterr_log[idx], bore_log[idx] = att_err_deg, boresight_deg
                    fov_log[idx], rwsat_log[idx] = fov_locked, rw_sat_pct
                    xhat_log[idx], pstd_log[idx], dv_log[idx] = x_hat, p_std, chs.total_dv
                    bg_log[idx], ba_log[idx] = out.b_g_hat, out.b_a_hat
                    bg_true_log[idx], ba_true_log[idx] = self.imu.b_g, self.imu.b_a
                    sensor_log[idx] = step_sensor_mode
                    nis_log[idx], acc_log[idx], att_log[idx] = nis, accepted, attempted
                    idx += 1

                if cone_breach or body_collision:
                    docked, dock_time, status = False, t, "COLLISION"
                    break
                if at_ida_contact:
                    att_ok = (att_err_deg <= cfg.attitude.max_dock_att_err_deg
                              and rate_err_deg_s <= cfg.attitude.max_dock_rate_deg_s)
                    if (0.0 <= closing_speed <= 0.10) and (vel_err <= cfg.docking.max_vel_err_mps) \
                            and (lat_vel <= cfg.docking.max_lat_vel_mps) and att_ok:
                        docked, dock_time, status = True, t, "DOCKED"
                        break
                    if axial_m <= 0.0:
                        docked, dock_time = False, t
                        status = "HARD_CONTACT" if (closing_speed > 0.10 or vel_err > cfg.docking.max_vel_err_mps or not att_ok) else "MISSED"
                        break
                if k == n_steps:
                    break

                # --- Truth plant propagation with the flight computer's commands ---
                tgt.step(C.T @ (tgt.mass * a_t_lvlh), dt)
                com_off = np.array(cfg.attitude.com_offset_body_m, dtype=float)
                f_sub_b = out.f_sub_b
                n_sub = max(1, len(f_sub_b))
                dt_sub = dt / n_sub
                omega_before = chs.omega_b.copy()
                m_before = chs.mass
                f_eci_acc = np.zeros(3, dtype=float)
                f_b_acc = np.zeros(3, dtype=float)
                for s_i in range(len(f_sub_b)):
                    fb = f_sub_b[s_i]
                    R_ib_now = quat_to_dcm(chs.q_bi)
                    f_sub_eci = chs.step(R_ib_now @ fb, dt_sub)
                    f_eci_acc += f_sub_eci
                    f_b_acc += R_ib_now.T @ f_sub_eci
                    chs.step_attitude(out.tau_rw, np.cross(com_off, fb) + out.tau_dump, dt_sub, gravity_gradient=True)
                m_mid = max(0.5 * (m_before + chs.mass), 1.0)
                a_act = (C @ (f_eci_acc / n_sub)) / m_mid
                a_nongrav_true_b = (f_b_acc / n_sub) / m_mid
                omega_true_b = 0.5 * (omega_before + chs.omega_b)

                imu_sample = self.imu.sample(omega_true_b, a_nongrav_true_b, dt, rng)
                last_gyro_b, last_accel_b = imu_sample.gyro_b, imu_sample.accel_b
                have_imu = True

            exec_us = np.asarray(bridge.exec_us_history, dtype=float)
            rtt_us = np.asarray(bridge.rtt_us_history, dtype=float)

        return SimResult(
            t=t_log[:idx], rho_true=rho_log[:idx], rho_dot_true=rdot_log[:idx], a_t_true=at_log[:idx],
            port_pos=port_log[:idx], x_hat=xhat_log[:idx], p_std=pstd_log[:idx], a_act=act_log[:idx],
            dv_used=dv_log[:idx], nis=nis_log[:idx], meas_accepted=acc_log[:idx], meas_attempted=att_log[:idx],
            docked=docked, dock_time_s=dock_time, final_pos_err_m=pos_err,
            final_vel_err_mps=vel_err, final_lat_vel_mps=lat_vel, status=status,
            rcs_state=rcs_log[:idx], pulse_count=int(pulse_count),
            q_chaser=q_log[:idx], attitude_err_deg=atterr_log[:idx],
            boresight_deg=bore_log[:idx], fov_locked=fov_log[:idx], rw_saturation_pct=rwsat_log[:idx],
            gyro_bias_est=bg_log[:idx], accel_bias_est=ba_log[:idx], active_sensor=sensor_log[:idx],
            gyro_bias_true=bg_true_log[:idx], accel_bias_true=ba_true_log[:idx],
            pil_mean_latency_us=float(exec_us.mean()) if exec_us.size else None,
            pil_max_latency_us=float(exec_us.max()) if exec_us.size else None,
            pil_mean_rtt_us=float(rtt_us.mean()) if rtt_us.size else None,
            pil_max_rtt_us=float(rtt_us.max()) if rtt_us.size else None,
            pil_cycles=int(exec_us.size),
            pil_exec_us=exec_us if exec_us.size else None,
            pil_rtt_us=rtt_us if rtt_us.size else None,
        )


# === 2. PARALLEL MONTE CARLO & CEP METRICS ===
@dataclass
class RunOutcome:
    docked: bool
    dock_time_s: float
    final_pos_err_m: float
    dv_used_mps: float
    mean_nis: float


@dataclass
class MonteCarloSummary:
    n_runs: int
    law_name: str
    success_rate: float
    cep50_pos_m: float
    mean_dv_mps: float
    mean_nis: float


def _run_mc_one(args: tuple[int, str, SimConfig]) -> RunOutcome:
    idx, law_name, base_cfg = args
    seed = base_cfg.seed + idx
    rng = np.random.default_rng(seed)
    rho0 = np.array([15.0, -80.0, 0.0]) + rng.normal(0.0, [5.0, 10.0, 5.0])
    rho_dot0 = np.array([0.0, 0.05, 0.0]) + rng.normal(0.0, [0.02, 0.03, 0.02])
    n_orb = mean_motion(R_EARTH + base_cfg.orbit.altitude_m)
    x0_ekf = np.concatenate((rho0 + rng.normal(0.0, 0.5, 3), rho_dot0 + rng.normal(0.0, 0.02, 3), np.zeros(3)))
    P0 = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4])
    cfg = replace(base_cfg, seed=seed)
    ekf = EKF9(n_orb, cfg.dt_s, x0_ekf, P0, cfg.ekf)
    guidance = {"lqr": LQRGuidance(n_orb), "smc": SlidingModeGuidance(n_orb), "glideslope": GlideSlopeGuidance(n_orb)}[law_name]
    res = SimulationEngine(cfg, guidance=guidance, sensor=LidarSensor(cfg.sensor), ekf=ekf).run(rho0, rho_dot0, log_stride=25)
    valid = res.nis[res.meas_accepted]
    return RunOutcome(res.docked, res.dock_time_s, res.final_pos_err_m, float(res.dv_used[-1]),
                      float(np.mean(valid)) if valid.size else float("nan"))


def run_monte_carlo(n_runs: int = 40, law_name: str = "lqr", workers: int | None = None) -> tuple[MonteCarloSummary, list[RunOutcome]]:
    base_cfg = SimConfig(max_time_s=450.0, seed=1000, sensor=SensorConfig(), ekf=EKFConfig())
    tasks = [(i, law_name.lower(), base_cfg) for i in range(n_runs)]
    n_w = workers if workers is not None else min(max(1, (os.cpu_count() or 2) - 1), 8)
    if n_w <= 1 or n_runs < 4:
        outcomes = [_run_mc_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as pool:
            outcomes = list(pool.map(_run_mc_one, tasks, chunksize=max(1, n_runs // (n_w * 4))))
    nis_vals = [o.mean_nis for o in outcomes if np.isfinite(o.mean_nis)]
    return MonteCarloSummary(
        n_runs=n_runs, law_name=law_name,
        success_rate=sum(o.docked for o in outcomes) / n_runs,
        cep50_pos_m=float(np.median([o.final_pos_err_m for o in outcomes])),
        mean_dv_mps=float(np.mean([o.dv_used_mps for o in outcomes])),
        mean_nis=float(np.mean(nis_vals)) if nis_vals else float("nan"),
    ), outcomes
