"""Focused Verification Suite for Orbital Latch RPO GNC Simulation."""
from functools import partial
import math
from pathlib import Path
import subprocess
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from rpo.actuators import PWPFActuator
from rpo.attitude import ReactionWheelController, axis_angle_to_quat, quat_angle_err_deg, quat_mul, quat_to_dcm
from rpo.config import AttitudeConfig, EKFConfig, G0, IMUConfig, MEKFConfig, PWPFConfig, R_EARTH, SensorConfig, SimConfig
from rpo.guidance import GlideSlopeGuidance, LQRGuidance, SlidingModeGuidance, ThrusterActuator
from rpo.imu import StrapdownIMU
from rpo.navigation import EKF9, LidarSensor, MEKF15, measurement_h, measurement_jacobian, wrap_angle
from rpo.physics import (Spacecraft, TargetMotionModel, circular_orbit_state, cw_stm,
                         eci_to_lvlh_relative, lvlh_to_eci_relative, mean_motion,
                         orbital_period, propagate, spacecraft_eom, specific_energy)
from rpo.pil_bridge import default_pil_server_path
from rpo.sim import SimulationEngine, run_monte_carlo

N_ORB = mean_motion(R_EARTH + 400e3)
T_ORB = orbital_period(R_EARTH + 400e3)


# === 1. ORBITAL PHYSICS, RK4 & FRAMES ===
def test_rk4_order_and_energy_conservation():
    r, v = circular_orbit_state(400e3, math.radians(51.6))
    x0 = np.r_[r, v, 500.0]
    xf = propagate(partial(spacecraft_eom, j2=False), x0, np.zeros(3), T_ORB, 1.0)
    assert abs((specific_energy(xf[:3], xf[3:6]) - specific_energy(r, v)) / specific_energy(r, v)) < 1e-9
    assert np.linalg.norm(xf[:3] - r) < 1e-3  # Closes circular orbit within 1 mm


def test_tsiolkovsky_mass_depletion():
    x0 = np.array([0, 0, 0, 0, 0, 0, 500.0])
    xf = propagate(partial(spacecraft_eom, isp=220.0, mu=0.0), x0, np.array([22.0, 0, 0]), 100.0, 0.01)
    dv_expected = 220.0 * G0 * math.log(500.0 / xf[6])
    assert abs(xf[3] - dv_expected) / dv_expected < 1e-8


def test_frames_and_cw_safety_ellipse():
    rt, vt = circular_orbit_state(400e3, math.radians(51.6))
    s0 = np.array([100.0, 0.0, 0.0, 0.0, -2.0 * N_ORB * 100.0, 0.0])
    rc, vc = lvlh_to_eci_relative(rt, vt, s0[:3], s0[3:])
    rho, rdot = eci_to_lvlh_relative(rt, vt, rc, vc)
    assert np.allclose(rho, s0[:3], atol=1e-7) and np.allclose(rdot, s0[3:], atol=1e-9)
    assert np.allclose(cw_stm(N_ORB, T_ORB) @ s0, s0, atol=1e-9)


# === 2. SENSOR, JACOBIAN & 9-STATE EKF ===
def test_analytic_jacobian_and_angle_wrap():
    rho = np.array([15.0, -80.0, -6.0])
    H = measurement_jacobian(rho)
    H_num = np.vstack([approx_fprime(rho, lambda p, i=i: measurement_h(p)[i], 1e-7) for i in range(3)])
    assert np.allclose(H[:, 0:3], H_num, rtol=1e-5, atol=1e-6)
    assert math.isclose(wrap_angle(math.pi + 0.1), -math.pi + 0.1, abs_tol=1e-12)


def test_ekf_spd_and_outlier_gating():
    P0 = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4])
    x0 = np.array([10.0, -100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ekf = EKF9(N_ORB, 0.01, x0, P0, EKFConfig(gating_enabled=True))
    bad_sensor = LidarSensor(SensorConfig(glare_dropout_prob=0.0, outlier_prob=1.0, outlier_range_bias_m=20.0))
    rng = np.random.default_rng(7)
    for _ in range(10):
        res = ekf.update(bad_sensor.measure(x0[:3], rng).z, np.diag([0.01, 1e-5, 1e-5]))
        assert not res.accepted and res.nis > 14.156
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0.0)


# === 3. ACTUATOR, AUTOPILOTS & MONTE CARLO ===
@pytest.mark.parametrize("law", ["lqr", "smc", "glideslope"])
def test_closed_loop_soft_docking(law: str):
    cfg = SimConfig(max_time_s=480.0, seed=101, actuator_mode="continuous", dof_mode="3dof")
    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    ekf = EKF9(N_ORB, cfg.dt_s, np.r_[rho0 + [0.5, -0.5, 0.2], rho_dot0, 0, 0, 0],
               np.diag([4, 4, 4, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4]), cfg.ekf)
    guidance = {"lqr": LQRGuidance(N_ORB), "smc": SlidingModeGuidance(N_ORB), "glideslope": GlideSlopeGuidance(N_ORB)}[law]
    res = SimulationEngine(cfg, guidance=guidance, sensor=LidarSensor(cfg.sensor), ekf=ekf).run(rho0, rho_dot0)
    assert res.docked and res.status == "DOCKED"
    assert res.final_pos_err_m <= 0.10 and res.final_vel_err_mps <= 0.10


def test_collision_and_glideslope_latch():
    cfg = SimConfig(max_time_s=120.0, seed=7)
    # Unguided aggressive trajectory impacting target body outside the 5 cm IDA port
    rho0 = np.array([0.8, -8.0, 0.0])
    rho_dot0 = np.array([0.0, 1.5, 0.0])
    res_col = SimulationEngine(cfg, guidance=None, sensor=None, ekf=None).run(rho0, rho_dot0)
    assert not res_col.docked
    assert res_col.status == "COLLISION"

    # Nominal Hablani Glide-Slope run passes IDA latch gates
    cfg_gs = SimConfig(max_time_s=480.0, seed=101)
    rho_gs, v_gs = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    ekf = EKF9(N_ORB, cfg_gs.dt_s, np.r_[rho_gs + [0.5, -0.5, 0.2], v_gs, 0, 0, 0],
               np.diag([4, 4, 4, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4]), cfg_gs.ekf)
    res_gs = SimulationEngine(cfg_gs, guidance=GlideSlopeGuidance(N_ORB), sensor=LidarSensor(cfg_gs.sensor), ekf=ekf).run(rho_gs, v_gs)
    assert res_gs.docked and res_gs.status == "DOCKED"


def test_actuator_and_monte_carlo_batch():
    act = ThrusterActuator(tau_s=0.04, max_accel_mps2=0.05)
    assert np.isclose(np.linalg.norm(act.step(np.array([0.3, 0.4, 0.0]), 0.01)), 0.05 * (1 - math.exp(-0.01 / 0.04)))
    summary, _ = run_monte_carlo(n_runs=6, law_name="lqr", workers=2)
    assert summary.success_rate >= 0.8


def test_pwpf_static_gain_and_mib():
    pwpf_cfg = PWPFConfig()
    max_f = 22.0
    mass = 500.0
    a_max = max_f / mass

    # 1. Static gain linearity across 10% - 90% duty cycle
    for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
        act = PWPFActuator(pwpf_cfg, max_thrust_n=max_f)
        a_cmd = np.array([frac * a_max, 0.0, 0.0])
        f_sum = 0.0
        n_steps = 200  # 2.0 s @ 100 Hz
        for _ in range(n_steps):
            res = act.step_substepped(a_cmd, mass, 0.01)
            f_sum += res.f_avg_lvlh[0]
        f_avg = f_sum / n_steps
        assert abs(f_avg / max_f - frac) < 0.04

    # 2. Minimum Impulse Bit (20 ms) enforcement
    act_mib = PWPFActuator(pwpf_cfg, max_thrust_n=max_f)
    on_steps = 0
    dt_sub = pwpf_cfg.substep_dt_s
    # Ramp up until valve opens, then immediately drop command to zero
    for k in range(200):
        cmd = np.array([0.8 * a_max, 0.0, 0.0]) if act_mib.pulse_count == 0 else np.zeros(3)
        act_mib.step_substepped(cmd, mass, dt_sub)
        if act_mib.state[0] != 0:
            on_steps += 1
        elif act_mib.pulse_count > 0:
            break
    assert on_steps * dt_sub + 1e-12 >= pwpf_cfg.min_impulse_bit_s


def test_pwpf_closed_loop_docking():
    cfg = SimConfig(max_time_s=480.0, seed=101, actuator_mode="pwpf", dof_mode="3dof")
    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    ekf = EKF9(N_ORB, cfg.dt_s, np.r_[rho0 + [0.5, -0.5, 0.2], rho_dot0, 0, 0, 0],
               np.diag([4, 4, 4, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4]), cfg.ekf)
    res = SimulationEngine(cfg, guidance=LQRGuidance(N_ORB), sensor=LidarSensor(cfg.sensor), ekf=ekf).run(rho0, rho_dot0)
    assert res.docked and res.status == "DOCKED"
    assert res.pulse_count > 0
    assert res.rcs_state is not None and set(np.unique(res.rcs_state)).issubset({-1, 0, 1})


# === 4. COUPLED 6-DOF ATTITUDE, RW CONTROL & FOV LOCK ===
def test_6dof_torque_free_conservation():
    J = np.array([2800.0, 4200.0, 3500.0])
    sc = Spacecraft(
        r=np.array([7000e3, 0.0, 0.0]),
        v=np.zeros(3),
        mass=500.0,
        dry_mass=350.0,
        mu=0.0,
        inertia_diag=tuple(J),
    )
    sc.omega_b = np.array([0.05, -0.08, 0.04])
    T0 = 0.5 * float(np.sum(J * (sc.omega_b ** 2)))
    H0_eci = quat_to_dcm(sc.q_bi) @ (J * sc.omega_b)

    for _ in range(10000):  # 100 s @ 100 Hz
        sc.step_attitude(np.zeros(3), np.zeros(3), 0.01, gravity_gradient=False)

    Tf = 0.5 * float(np.sum(J * (sc.omega_b ** 2)))
    Hf_eci = quat_to_dcm(sc.q_bi) @ (J * sc.omega_b)
    assert abs(Tf - T0) / T0 < 1e-8
    assert np.linalg.norm(Hf_eci - H0_eci) / np.linalg.norm(H0_eci) < 1e-8
    assert abs(np.linalg.norm(sc.q_bi) - 1.0) < 1e-12


def test_6dof_quaternion_slew_convergence():
    att_cfg = AttitudeConfig()
    rw_ctrl = ReactionWheelController(att_cfg)
    sc = Spacecraft(
        r=np.array([7000e3, 0.0, 0.0]),
        v=np.zeros(3),
        mass=500.0,
        dry_mass=350.0,
        mu=0.0,
        inertia_diag=att_cfg.inertia_diag_kgm2,
    )
    sc.q_bi = axis_angle_to_quat(np.array([0.0, 1.0, 1.0]), math.radians(45.0))
    q_des = np.array([1.0, 0.0, 0.0, 0.0])
    w_des = np.zeros(3)

    for _ in range(16000):  # 160 s @ 100 Hz
        tau_rw, tau_dump, _ = rw_ctrl.command(sc.q_bi, sc.omega_b, sc.h_rw, q_des, w_des)
        sc.step_attitude(tau_rw, tau_dump, 0.01, gravity_gradient=False)

    assert quat_angle_err_deg(sc.q_bi, q_des) < 0.2


def test_6dof_closed_loop_off_boresight_docking():
    cfg = SimConfig(max_time_s=480.0, seed=101, actuator_mode="pwpf", dof_mode="6dof")
    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    ekf = EKF9(N_ORB, cfg.dt_s, np.r_[rho0 + [0.5, -0.5, 0.2], rho_dot0, 0, 0, 0],
               np.diag([4, 4, 4, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4]), cfg.ekf)
    res = SimulationEngine(
        cfg, guidance=LQRGuidance(N_ORB), sensor=LidarSensor(cfg.sensor), ekf=ekf
    ).run(rho0, rho_dot0, init_att_err_deg=25.0)
    assert res.docked and res.status == "DOCKED"
    assert res.attitude_err_deg is not None and res.attitude_err_deg[-1] <= cfg.attitude.max_dock_att_err_deg
    assert res.fov_locked is not None and bool(res.fov_locked[-1]) is True


def test_6dof_rw_momentum_exchange():
    J = np.array([2800.0, 4200.0, 3500.0])
    sc = Spacecraft(
        r=np.array([7000e3, 0.0, 0.0]),
        v=np.zeros(3),
        mass=500.0,
        dry_mass=350.0,
        mu=0.0,
        inertia_diag=tuple(J),
    )
    sc.omega_b = np.array([0.01, -0.02, 0.015])
    H0_eci = quat_to_dcm(sc.q_bi) @ (J * sc.omega_b + sc.h_rw)

    tau_rw = np.array([0.12, -0.08, 0.05])
    for _ in range(500):  # 5 s @ 100 Hz internal torque exchange only
        sc.step_attitude(tau_rw, np.zeros(3), 0.01, gravity_gradient=False)

    Hf_eci = quat_to_dcm(sc.q_bi) @ (J * sc.omega_b + sc.h_rw)
    assert np.linalg.norm(sc.h_rw) > 0.5
    assert np.linalg.norm(Hf_eci - H0_eci) / np.linalg.norm(H0_eci) < 1e-8


def test_6dof_fov_dropout_recovery_and_docking():
    cfg = SimConfig(max_time_s=480.0, seed=101, actuator_mode="pwpf", dof_mode="6dof", nav_mode="mekf15")
    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    res = SimulationEngine(cfg, guidance=LQRGuidance(N_ORB)).run(
        rho0, rho_dot0, log_stride=5, init_att_err_deg=45.0
    )
    assert res.fov_locked is not None and not bool(res.fov_locked[0])
    assert res.boresight_deg is not None and res.boresight_deg[0] > cfg.attitude.fov_half_angle_deg
    assert res.active_sensor is not None
    sensors_seen = set(res.active_sensor.tolist())
    assert "COAST_IMU" in sensors_seen
    assert "CLOSE_VBS" in sensors_seen
    assert bool(res.fov_locked[-1]) is True
    assert res.docked and res.status == "DOCKED"
    assert res.final_pos_err_m <= cfg.docking.max_pos_err_m
    assert res.final_vel_err_mps <= cfg.docking.max_vel_err_mps
    assert res.attitude_err_deg is not None and res.attitude_err_deg[-1] <= cfg.attitude.max_dock_att_err_deg


def test_mekf15_bias_convergence_and_nis_consistency():
    rng = np.random.default_rng(2026)
    imu_cfg = IMUConfig()
    mekf_cfg = MEKFConfig(gating_enabled=True)
    imu = StrapdownIMU(imu_cfg)
    imu.b_g = np.array([2.5e-4, -2.0e-4, 1.5e-4], dtype=float)
    imu.b_a = np.array([-8.0e-4, 6.0e-4, -5.0e-4], dtype=float)

    rho = np.array([1.0, -12.0, 0.5], dtype=float)
    vel = np.array([0.0, 0.03, 0.0], dtype=float)
    q_bl = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    A_vr = np.diag([3.0 * N_ORB * N_ORB, 0.0, -N_ORB * N_ORB])
    A_vv = np.array([[0.0, 2.0 * N_ORB, 0.0], [-2.0 * N_ORB, 0.0, 0.0], [0.0, 0.0, 0.0]])
    omega_L = np.array([0.0, 0.0, N_ORB], dtype=float)

    mekf = MEKF15(
        N_ORB,
        rho + rng.normal(0.0, 0.1, 3),
        vel + rng.normal(0.0, 0.01, 3),
        quat_mul(q_bl, axis_angle_to_quat(np.array([1.0, -0.5, 0.3]), math.radians(0.5))),
        imu_cfg=imu_cfg,
        mekf_cfg=mekf_cfg,
    )
    init_bg_err = float(np.linalg.norm(mekf.b_g_hat - imu.b_g))
    init_ba_err = float(np.linalg.norm(mekf.b_a_hat - imu.b_a))

    R_vbs = np.diag([mekf_cfg.vbs_pos_std_m ** 2] * 3 + [mekf_cfg.vbs_att_std_rad ** 2] * 3)
    dt = 0.01
    nis_vals = []
    for k in range(5000):  # 50 s @ 100 Hz IMU, 20 Hz VBS
        t = k * dt
        omega_bi = np.array([
            0.04 * math.sin(0.5 * t),
            0.035 * math.cos(0.4 * t),
            N_ORB + 0.03 * math.sin(0.3 * t),
        ])
        a_b = np.array([
            0.03 * math.cos(0.35 * t),
            -0.025 * math.sin(0.45 * t),
            0.02 * math.sin(0.25 * t),
        ])
        R_lb = quat_to_dcm(q_bl)
        a_cw = A_vr @ rho + A_vv @ vel + R_lb @ a_b
        rho = rho + vel * dt + 0.5 * a_cw * dt * dt
        vel = vel + a_cw * dt
        omega_bl = omega_bi - R_lb.T @ omega_L
        q_bl = quat_mul(q_bl, axis_angle_to_quat(omega_bl, float(np.linalg.norm(omega_bl)) * dt))
        q_bl = q_bl / np.linalg.norm(q_bl)

        samp = imu.sample(omega_bi, a_b, dt, rng)
        mekf.predict(samp.gyro_b, samp.accel_b, dt)

        if k % 5 == 0:
            z_pos = rho + rng.normal(0.0, mekf_cfg.vbs_pos_std_m, 3)
            th_n = rng.normal(0.0, mekf_cfg.vbs_att_std_rad, 3)
            z_q = quat_mul(q_bl, axis_angle_to_quat(th_n, float(np.linalg.norm(th_n))))
            upd = mekf.update_vbs(z_pos, z_q, R_vbs)
            assert upd.accepted
            nis_vals.append(upd.nis)

    # Outlier rejection checks for both 3-DOF LIDAR and 6-DOF VBS gates
    R_lidar = np.diag([0.05 ** 2, 1e-6, 1e-6])
    out_lidar = mekf.update_lidar(measurement_h(rho) + np.array([5.0, 0.0, 0.0]), R_lidar)
    assert (not out_lidar.accepted) and (out_lidar.nis > mekf_cfg.chi2_gate_3dof)

    out_vbs = mekf.update_vbs(
        rho + np.array([0.8, 0.0, 0.0]),
        quat_mul(q_bl, axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.radians(10.0))),
        R_vbs,
    )
    assert (not out_vbs.accepted) and (out_vbs.nis > mekf_cfg.chi2_gate_6dof)

    final_bg_err = float(np.linalg.norm(mekf.b_g_hat - imu.b_g))
    final_ba_err = float(np.linalg.norm(mekf.b_a_hat - imu.b_a))
    assert final_bg_err < 0.20 * init_bg_err
    assert final_ba_err < 0.50 * init_ba_err
    mean_nis = float(np.mean(nis_vals))
    assert 4.5 <= mean_nis <= 7.5
    assert np.linalg.norm(mekf.rho_hat - rho) < 0.05
    assert quat_angle_err_deg(mekf.q_hat, q_bl) < 0.15
    assert np.all(np.linalg.eigvalsh(mekf.P) > 0.0)
    assert abs(float(np.linalg.norm(mekf.q_hat)) - 1.0) < 1e-12


def test_cpp_golden_v2_and_live_pil_loop():
    root = Path(__file__).resolve().parent.parent
    cpp_dir = root / "cpp"
    pil_bin = default_pil_server_path()
    golden_v1 = pil_bin.with_name("test_pil_golden.exe" if pil_bin.suffix == ".exe" else "test_pil_golden")
    golden_v2 = pil_bin.with_name("test_pil_golden_v2.exe" if pil_bin.suffix == ".exe" else "test_pil_golden_v2")
    assert pil_bin.is_file(), f"Missing C++ PIL server binary: {pil_bin}"
    assert golden_v1.is_file(), f"Missing C++ golden v1 binary: {golden_v1}"
    assert golden_v2.is_file(), f"Missing C++ golden v2 binary: {golden_v2}"

    p1 = subprocess.run([str(golden_v1), "test/golden_vectors"], cwd=str(cpp_dir), capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"test_pil_golden failed:\n{p1.stdout}\n{p1.stderr}"
    assert "PASSED" in p1.stdout

    p2 = subprocess.run([str(golden_v2), "test/golden_vectors_v2"], cwd=str(cpp_dir), capture_output=True, text=True, check=False)
    assert p2.returncode == 0, f"test_pil_golden_v2 failed:\n{p2.stdout}\n{p2.stderr}"
    assert "PASSED" in p2.stdout

    rho0, rho_dot0 = np.array([15.0, -80.0, -6.0]), np.array([0.0, 0.05, 0.0])
    cfg_py = SimConfig(max_time_s=480.0, seed=101, actuator_mode="pwpf", dof_mode="6dof", nav_mode="mekf15", pil_mode=False)
    cfg_pil = SimConfig(max_time_s=480.0, seed=101, actuator_mode="pwpf", dof_mode="6dof", nav_mode="mekf15", pil_mode=True)

    res_py = SimulationEngine(cfg_py, guidance=LQRGuidance(N_ORB)).run(rho0, rho_dot0, log_stride=10, init_att_err_deg=25.0)
    res_pil = SimulationEngine(cfg_pil, guidance=LQRGuidance(N_ORB)).run(rho0, rho_dot0, log_stride=10, init_att_err_deg=25.0)

    assert res_pil.docked and res_pil.status == "DOCKED"
    assert res_pil.status == res_py.status
    assert math.isclose(res_pil.dock_time_s, res_py.dock_time_s, abs_tol=1e-9)
    assert math.isclose(res_pil.final_pos_err_m, res_py.final_pos_err_m, abs_tol=1e-10)
    assert math.isclose(res_pil.final_vel_err_mps, res_py.final_vel_err_mps, abs_tol=1e-10)
    assert res_pil.attitude_err_deg is not None and res_py.attitude_err_deg is not None
    assert math.isclose(float(res_pil.attitude_err_deg[-1]), float(res_py.attitude_err_deg[-1]), abs_tol=1e-9)
    assert res_pil.pulse_count == res_py.pulse_count
    assert math.isclose(float(res_pil.dv_used[-1]), float(res_py.dv_used[-1]), abs_tol=1e-10)
    assert res_pil.pil_cycles > 20000
    assert res_pil.pil_mean_latency_us is not None and 0.0 < res_pil.pil_mean_latency_us < 1000.0
