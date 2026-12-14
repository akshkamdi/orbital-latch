"""LIDAR Sensor Model, Analytical Measurement Jacobian, Chi-Square Gate & 9-State EKF."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from rpo.attitude import axis_angle_to_quat, quat_conj, quat_mul, quat_norm, quat_to_dcm
from rpo.config import EKFConfig, IMUConfig, MEKFConfig, SensorConfig
from rpo.physics import cw_matrices


# === 1. SPHERICAL LIDAR SENSOR & ANALYTICAL JACOBIAN H_k ===
def wrap_angle(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def measurement_h(rho: NDArray) -> NDArray:
    """Nonlinear measurement h(rho) -> [range, azimuth, elevation]."""
    lx, ly, lz = -float(rho[0]), -float(rho[1]), -float(rho[2])
    r_xy = math.hypot(lx, ly)
    return np.array([math.hypot(r_xy, lz), math.atan2(ly, lx), math.atan2(lz, r_xy)], dtype=float)


def measurement_jacobian(rho: NDArray, eps: float = 1e-6) -> NDArray:
    """Analytical 3x9 Jacobian H_k = dh / dx for state [rho(3), rho_dot(3), a_T(3)]."""
    x, y, z = float(rho[0]), float(rho[1]), float(rho[2])
    r_xy = max(math.hypot(x, y), eps)
    r = max(math.sqrt(x * x + y * y + z * z), eps)
    r_xy2, r2 = r_xy * r_xy, r * r
    H = np.zeros((3, 9), dtype=float)
    H[0, 0], H[0, 1], H[0, 2] = x / r, y / r, z / r
    H[1, 0], H[1, 1] = -y / r_xy2, x / r_xy2
    H[2, 0], H[2, 1], H[2, 2] = (x * z) / (r2 * r_xy), (y * z) / (r2 * r_xy), -r_xy / r2
    return H


@dataclass
class Measurement:
    z: NDArray
    R: NDArray
    is_outlier: bool


class LidarSensor:
    """20 Hz spherical LIDAR with range-dependent glint noise, dropouts, and outliers."""

    def __init__(self, cfg: SensorConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else SensorConfig()

    def noise_std(self, r: float) -> tuple[float, float, float]:
        r_safe = max(r, 0.25)
        sig_r = self.cfg.sigma_r0_m + self.cfg.sigma_r_scale * r_safe
        sig_ang = math.hypot(self.cfg.sigma_ang0_rad, self.cfg.sigma_ang_range_m / r_safe)
        return sig_r, sig_ang, sig_ang

    def measure(self, rho_true: NDArray, rng: np.random.Generator) -> Measurement | None:
        if rng.random() < self.cfg.glare_dropout_prob:
            return None
        z_clean = measurement_h(rho_true)
        sr, saz, sel = self.noise_std(float(z_clean[0]))
        R = np.diag([sr * sr, saz * saz, sel * sel])
        z = z_clean + rng.normal(0.0, [sr, saz, sel])

        is_outlier = False
        if rng.random() < self.cfg.outlier_prob:
            is_outlier = True
            z[0] = max(0.05, z[0] + (1.0 if rng.random() >= 0.5 else -1.0) * self.cfg.outlier_range_bias_m)
            s_a = 1.0 if rng.random() >= 0.5 else -1.0
            z[1] += s_a * self.cfg.outlier_ang_bias_rad
            z[2] -= s_a * 0.5 * self.cfg.outlier_ang_bias_rad

        z[0] = max(0.05, z[0])
        z[1] = wrap_angle(z[1])
        z[2] = float(np.clip(z[2], -0.5 * math.pi + 1e-4, 0.5 * math.pi - 1e-4))
        return Measurement(z=z, R=R, is_outlier=is_outlier)


# === 2. MAHALANOBIS CHI-SQUARE OUTLIER GATE ===
def chi2_gate(innovation: NDArray, S: NDArray, threshold: float) -> tuple[bool, float]:
    d2 = float(innovation @ np.linalg.solve(S, innovation))
    return d2 <= threshold, d2


# === 3. 9-STATE EXTENDED KALMAN FILTER (VAN LOAN + JOSEPH FORM) ===
@dataclass
class UpdateResult:
    accepted: bool
    nis: float
    innovation: NDArray


def van_loan_discretize(n: float, cfg: EKFConfig, dt: float) -> tuple[NDArray, NDArray, NDArray]:
    """Exact discrete (Phi, Bd, Qd) for the 9-state CW + Singer target model."""
    A_cw, _ = cw_matrices(n)
    F = np.zeros((9, 9), dtype=float)
    F[0:6, 0:6] = A_cw
    F[3:6, 6:9] = -np.eye(3)
    F[6:9, 6:9] = -(1.0 / cfg.tau_target_s) * np.eye(3)

    B = np.zeros((9, 3), dtype=float)
    B[3:6, :] = np.eye(3)

    Qc = np.zeros((9, 9), dtype=float)
    Qc[0:3, 0:3] = cfg.q_pos_scale * np.eye(3)
    Qc[3:6, 3:6] = cfg.q_vel_scale * np.eye(3)
    Qc[6:9, 6:9] = (2.0 * (cfg.sigma_a_target_mps2 ** 2) / cfg.tau_target_s) * np.eye(3)

    M = np.zeros((18, 18), dtype=float)
    M[:9, :9], M[:9, 9:], M[9:, 9:] = -F * dt, Qc * dt, F.T * dt
    EM = expm(M)
    Phi = EM[9:, 9:].T
    Qd = 0.5 * (Phi @ EM[:9, 9:] + (Phi @ EM[:9, 9:]).T)

    aug = np.zeros((12, 12), dtype=float)
    aug[:9, :9], aug[:9, 9:] = F * dt, B * dt
    Bd = expm(aug)[:9, 9:]
    return Phi, Bd, Qd


class EKF9:
    """9-state EKF estimating [relative_pos(3), relative_vel(3), target_accel(3)]."""

    def __init__(self, n_mean_motion: float, dt: float, x0: NDArray, P0: NDArray,
                 cfg: EKFConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else EKFConfig()
        self.x = np.array(x0, dtype=float).reshape(9)
        self.P = np.array(P0, dtype=float).reshape(9, 9)
        self.Phi, self.Bd, self.Qd = van_loan_discretize(float(n_mean_motion), self.cfg, float(dt))
        self._I9 = np.eye(9, dtype=float)

    def predict(self, a_chaser_lvlh: NDArray) -> None:
        self.x = self.Phi @ self.x + self.Bd @ np.asarray(a_chaser_lvlh, dtype=float)
        self.P = 0.5 * (self.Phi @ self.P @ self.Phi.T + self.Qd)
        self.P = self.P + self.P.T

    def update(self, z: NDArray, R: NDArray) -> UpdateResult:
        y = np.asarray(z, dtype=float) - measurement_h(self.x[0:3])
        y[1] = wrap_angle(y[1])
        y[2] = wrap_angle(y[2])

        H = measurement_jacobian(self.x[0:3])
        S = 0.5 * (H @ self.P @ H.T + R)
        S = S + S.T

        if self.cfg.gating_enabled:
            accepted, nis = chi2_gate(y, S, self.cfg.chi2_gate_threshold)
        else:
            accepted, nis = True, float(y @ np.linalg.solve(S, y))

        if not accepted:
            return UpdateResult(accepted=False, nis=nis, innovation=y)

        K = np.linalg.solve(S.T, (self.P @ H.T).T).T
        self.x = self.x + K @ y
        I_KH = self._I9 - K @ H
        P_new = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (P_new + P_new.T)
        return UpdateResult(accepted=True, nis=nis, innovation=y)


# === 4. 15-STATE MULTIPLICATIVE EXTENDED KALMAN FILTER (MEKF15) ===
def _skew(v: NDArray) -> NDArray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=float)


class MEKF15:
    """15-state error-state MEKF: dx = [d_rho(3), d_v(3), d_theta(3), d_bg(3), d_ba(3)].

    Nominal state uses scalar-first q_hat = q_bl (Body-to-LVLH, R_{L <- B} = quat_to_dcm(q_hat)).
    """

    def __init__(
        self,
        n_mean_motion: float,
        rho0: NDArray,
        v0: NDArray,
        q0_bl: NDArray,
        P0: NDArray | None = None,
        imu_cfg: IMUConfig | None = None,
        mekf_cfg: MEKFConfig | None = None,
        b_g0: NDArray | None = None,
        b_a0: NDArray | None = None,
    ) -> None:
        self.n_orb = float(n_mean_motion)
        self.imu_cfg = imu_cfg if imu_cfg is not None else IMUConfig()
        self.cfg = mekf_cfg if mekf_cfg is not None else MEKFConfig()

        self.rho_hat = np.array(rho0, dtype=float).reshape(3)
        self.v_hat = np.array(v0, dtype=float).reshape(3)
        self.q_hat = quat_norm(np.array(q0_bl, dtype=float).reshape(4))
        self.b_g_hat = np.zeros(3, dtype=float) if b_g0 is None else np.array(b_g0, dtype=float).reshape(3)
        self.b_a_hat = np.zeros(3, dtype=float) if b_a0 is None else np.array(b_a0, dtype=float).reshape(3)

        if P0 is None:
            c = self.cfg
            diag_std = np.array(
                [c.init_pos_std_m] * 3
                + [c.init_vel_std_mps] * 3
                + [c.init_att_std_rad] * 3
                + [c.init_bg_std_rads] * 3
                + [c.init_ba_std_mps2] * 3,
                dtype=float,
            )
            self.P = np.diag(diag_std * diag_std)
        else:
            self.P = np.array(P0, dtype=float).reshape(15, 15)

        self._I15 = np.eye(15, dtype=float)
        self._I3 = np.eye(3, dtype=float)
        self.A_vr = np.diag([3.0 * self.n_orb * self.n_orb, 0.0, -self.n_orb * self.n_orb])
        self.A_vv = np.array([
            [0.0, 2.0 * self.n_orb, 0.0],
            [-2.0 * self.n_orb, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=float)
        self.omega_L = np.array([0.0, 0.0, self.n_orb], dtype=float)

    @property
    def x(self) -> NDArray:
        return np.concatenate((self.rho_hat, self.v_hat, np.zeros(3, dtype=float)))

    @property
    def x9(self) -> NDArray:
        return self.x

    @property
    def p_std(self) -> NDArray:
        return np.sqrt(np.maximum(np.diag(self.P)[0:9], 0.0))

    @property
    def p_std9(self) -> NDArray:
        return self.p_std

    @property
    def p_std15(self) -> NDArray:
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))

    @property
    def gyro_bias_est(self) -> NDArray:
        return self.b_g_hat.copy()

    @property
    def accel_bias_est(self) -> NDArray:
        return self.b_a_hat.copy()

    @property
    def b_g(self) -> NDArray:
        return self.b_g_hat

    @property
    def b_a(self) -> NDArray:
        return self.b_a_hat

    def _exp_t4(self, A: NDArray) -> NDArray:
        I = self._I15
        return I + A @ (I + 0.5 * A @ (I + (1.0 / 3.0) * A @ (I + 0.25 * A)))

    def predict(self, gyro_b: NDArray, accel_b: NDArray, dt: float) -> None:
        dt_s = float(dt)
        omega_m = np.asarray(gyro_b, dtype=float).reshape(3)
        accel_m = np.asarray(accel_b, dtype=float).reshape(3)
        omega_bi = omega_m - self.b_g_hat
        a_b = accel_m - self.b_a_hat
        R_hat = quat_to_dcm(self.q_hat)

        # Continuous-time 15x15 error-state Jacobian F & noise matrix Q_s at start of step
        F = np.zeros((15, 15), dtype=float)
        F[0:3, 3:6] = self._I3
        F[3:6, 0:3] = self.A_vr
        F[3:6, 3:6] = self.A_vv
        F[3:6, 6:9] = -R_hat @ _skew(a_b)
        F[3:6, 12:15] = -R_hat
        F[6:9, 6:9] = -_skew(omega_bi)
        F[6:9, 9:12] = -self._I3
        if self.imu_cfg.gyro_bias_tau_s > 1e-6:
            F[9:12, 9:12] = -(1.0 / self.imu_cfg.gyro_bias_tau_s) * self._I3
        if self.imu_cfg.accel_bias_tau_s > 1e-6:
            F[12:15, 12:15] = -(1.0 / self.imu_cfg.accel_bias_tau_s) * self._I3

        f_imu = float(max(self.imu_cfg.rate_hz, 1))
        S_a = (self.imu_cfg.accel_noise_std_mps2 ** 2) / f_imu
        S_g = (self.imu_cfg.gyro_noise_std_rads ** 2) / f_imu
        Q_s = np.zeros((15, 15), dtype=float)
        Q_s[0:3, 0:3] = self.cfg.q_pos_floor * self._I3
        Q_s[3:6, 3:6] = (S_a + self.cfg.q_vel_floor) * self._I3
        Q_s[6:9, 6:9] = S_g * self._I3
        Q_s[9:12, 9:12] = (self.imu_cfg.gyro_bias_rw_std ** 2) * self._I3
        Q_s[12:15, 12:15] = (self.imu_cfg.accel_bias_rw_std ** 2) * self._I3

        # RK4 nominal LVLH propagation
        def _deriv(rho: NDArray, v: NDArray, q: NDArray) -> tuple[NDArray, NDArray, NDArray]:
            qn = quat_norm(q)
            R = quat_to_dcm(qn)
            drho = v
            dv = self.A_vr @ rho + self.A_vv @ v + R @ a_b
            omega_bl = omega_bi - R.T @ self.omega_L
            dq = 0.5 * quat_mul(qn, np.array([0.0, omega_bl[0], omega_bl[1], omega_bl[2]], dtype=float))
            return drho, dv, dq

        rho0, v0, q0 = self.rho_hat, self.v_hat, self.q_hat
        h2 = 0.5 * dt_s
        k1_r, k1_v, k1_q = _deriv(rho0, v0, q0)
        k2_r, k2_v, k2_q = _deriv(rho0 + h2 * k1_r, v0 + h2 * k1_v, q0 + h2 * k1_q)
        k3_r, k3_v, k3_q = _deriv(rho0 + h2 * k2_r, v0 + h2 * k2_v, q0 + h2 * k2_q)
        k4_r, k4_v, k4_q = _deriv(rho0 + dt_s * k3_r, v0 + dt_s * k3_v, q0 + dt_s * k3_q)

        d6 = dt_s / 6.0
        self.rho_hat = rho0 + d6 * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        self.v_hat = v0 + d6 * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        self.q_hat = quat_norm(q0 + d6 * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))

        if self.imu_cfg.gyro_bias_tau_s > 1e-6:
            self.b_g_hat = self.b_g_hat * math.exp(-dt_s / self.imu_cfg.gyro_bias_tau_s)
        if self.imu_cfg.accel_bias_tau_s > 1e-6:
            self.b_a_hat = self.b_a_hat * math.exp(-dt_s / self.imu_cfg.accel_bias_tau_s)

        # Zero-heap-friendly 4th-order Horner Taylor Phi_half^2 + Simpson Qd covariance step
        Phi_half = self._exp_t4(0.5 * dt_s * F)
        Phi = Phi_half @ Phi_half
        Qd = (dt_s / 6.0) * (Q_s + 4.0 * (Phi_half @ Q_s @ Phi_half.T) + (Phi @ Q_s @ Phi.T))
        Qd = 0.5 * (Qd + Qd.T)

        P_next = Phi @ self.P @ Phi.T + Qd
        self.P = 0.5 * (P_next + P_next.T)

    def predict_imu(self, gyro_b: NDArray, accel_b: NDArray, dt: float) -> None:
        self.predict(gyro_b, accel_b, dt)

    def _apply_update(
        self,
        y: NDArray,
        H: NDArray,
        R: NDArray,
        chi2_threshold: float,
    ) -> UpdateResult:
        S_raw = H @ self.P @ H.T + R
        S = 0.5 * (S_raw + S_raw.T)

        if self.cfg.gating_enabled:
            accepted, nis = chi2_gate(y, S, chi2_threshold)
        else:
            nis = float(y @ np.linalg.solve(S, y))
            accepted = True

        if not accepted:
            return UpdateResult(accepted=False, nis=nis, innovation=y)

        K = np.linalg.solve(S.T, (self.P @ H.T).T).T
        dx = K @ y

        self.rho_hat = self.rho_hat + dx[0:3]
        self.v_hat = self.v_hat + dx[3:6]
        dtheta = dx[6:9]
        dq = axis_angle_to_quat(dtheta, float(np.linalg.norm(dtheta)))
        self.q_hat = quat_norm(quat_mul(self.q_hat, dq))
        self.b_g_hat = self.b_g_hat + dx[9:12]
        self.b_a_hat = self.b_a_hat + dx[12:15]

        I_KH = self._I15 - K @ H
        P_upd = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        G_reset = self._I15.copy()
        G_reset[6:9, 6:9] = self._I3 - 0.5 * _skew(dtheta)
        P_rst = G_reset @ P_upd @ G_reset.T
        self.P = 0.5 * (P_rst + P_rst.T)
        return UpdateResult(accepted=True, nis=nis, innovation=y)

    def update_gps(self, z_pos: NDArray, R_pos: NDArray) -> UpdateResult:
        y = np.asarray(z_pos, dtype=float).reshape(3) - self.rho_hat
        H = np.zeros((3, 15), dtype=float)
        H[0:3, 0:3] = self._I3
        return self._apply_update(y, H, np.asarray(R_pos, dtype=float).reshape(3, 3), self.cfg.chi2_gate_3dof)

    def update_lidar(self, z_lidar: NDArray, R_lidar: NDArray) -> UpdateResult:
        y = np.asarray(z_lidar, dtype=float).reshape(3) - measurement_h(self.rho_hat)
        y[1] = wrap_angle(float(y[1]))
        y[2] = wrap_angle(float(y[2]))
        H = np.zeros((3, 15), dtype=float)
        H[:, 0:3] = measurement_jacobian(self.rho_hat)[:, 0:3]
        return self._apply_update(y, H, np.asarray(R_lidar, dtype=float).reshape(3, 3), self.cfg.chi2_gate_3dof)

    def update(self, z_lidar: NDArray, R_lidar: NDArray) -> UpdateResult:
        return self.update_lidar(z_lidar, R_lidar)

    def update_vbs(self, z_pos: NDArray, z_q_bl: NDArray, R_vbs: NDArray) -> UpdateResult:
        y_pos = np.asarray(z_pos, dtype=float).reshape(3) - self.rho_hat
        z_q = quat_norm(np.asarray(z_q_bl, dtype=float).reshape(4))
        q_err = quat_mul(quat_conj(self.q_hat), z_q)
        if q_err[0] < 0.0:
            q_err = -q_err
        v_norm = float(np.linalg.norm(q_err[1:4]))
        if v_norm > 1e-12:
            angle = 2.0 * math.atan2(v_norm, float(q_err[0]))
            y_theta = (angle / v_norm) * q_err[1:4]
        else:
            y_theta = 2.0 * q_err[1:4]
        y = np.concatenate((y_pos, y_theta))

        H = np.zeros((6, 15), dtype=float)
        H[0:3, 0:3] = self._I3
        H[3:6, 6:9] = self._I3
        return self._apply_update(y, H, np.asarray(R_vbs, dtype=float).reshape(6, 6), self.cfg.chi2_gate_6dof)
