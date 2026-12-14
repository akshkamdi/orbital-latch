"""Autopilot Guidance Laws (LQR, Sliding Mode, Glide-Slope) & Thruster Valve Lag."""
from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm, solve_discrete_are

from rpo.physics import PortState, cw_matrices


# === 1. THRUSTER VALVE LAG & ACCELERATION LIMITER ===
class ThrusterActuator:
    """1st-order valve lag (tau * adot + a = a_cmd) with norm acceleration saturation."""

    def __init__(self, tau_s: float = 0.04, max_accel_mps2: float = 0.044) -> None:
        self.tau_s = float(tau_s)
        self.max_accel_mps2 = float(max_accel_mps2)
        self.a_actual = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self.a_actual[:] = 0.0

    def step(self, a_cmd: NDArray, dt: float) -> NDArray:
        cmd = np.asarray(a_cmd, dtype=float)
        norm = math.sqrt(cmd[0] * cmd[0] + cmd[1] * cmd[1] + cmd[2] * cmd[2])
        if norm > self.max_accel_mps2 and norm > 0.0:
            cmd = cmd * (self.max_accel_mps2 / norm)
        if self.tau_s <= 1e-9:
            self.a_actual = cmd.copy()
        else:
            alpha = math.exp(-dt / self.tau_s)
            self.a_actual = alpha * self.a_actual + (1.0 - alpha) * cmd
        out_norm = math.sqrt(self.a_actual[0] ** 2 + self.a_actual[1] ** 2 + self.a_actual[2] ** 2)
        if out_norm > self.max_accel_mps2 and out_norm > 0.0:
            self.a_actual *= self.max_accel_mps2 / out_norm
        return self.a_actual.copy()


def _corridor_target(rho_hat: NDArray, port: PortState) -> tuple[NDArray, NDArray, NDArray]:
    """Real GNC corridor-tracking with centripetal feedforward for a spinning IDA port."""
    p, v = port.pos_lvlh, port.vel_lvlh
    p_norm = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
    if p_norm < 1e-6:
        return p, v, np.zeros(3)
    u_axis = p / p_norm
    wx = (p[1] * v[2] - p[2] * v[1]) / (p_norm * p_norm)
    wy = (p[2] * v[0] - p[0] * v[2]) / (p_norm * p_norm)
    wz = (p[0] * v[1] - p[1] * v[0]) / (p_norm * p_norm)

    def _rot_kin(pos: NDArray) -> tuple[NDArray, NDArray]:
        vel = np.array([wy * pos[2] - wz * pos[1], wz * pos[0] - wx * pos[2], wx * pos[1] - wy * pos[0]])
        acc = np.array([wy * vel[2] - wz * vel[1], wz * vel[0] - wx * vel[2], wx * vel[1] - wy * vel[0]])
        return vel, acc

    dr = rho_hat - p
    axial = float(dr[0] * u_axis[0] + dr[1] * u_axis[1] + dr[2] * u_axis[2])
    lat_vec = dr - axial * u_axis
    lat = math.sqrt(lat_vec[0] ** 2 + lat_vec[1] ** 2 + lat_vec[2] ** 2)

    # Keep-out guard: if behind the ISS port plane, fly around outside 8 m radius
    if axial < 0.5 and (axial < -0.2 or lat > 0.6):
        r_mag = math.sqrt(rho_hat[0] ** 2 + rho_hat[1] ** 2 + rho_hat[2] ** 2)
        if 1e-3 < r_mag < 8.5:
            dir_out = (rho_hat / r_mag) * 6.0 + u_axis * 6.0
            d_norm = math.sqrt(dir_out[0] ** 2 + dir_out[1] ** 2 + dir_out[2] ** 2)
            return (dir_out / d_norm) * 9.0, np.zeros(3), np.zeros(3)

    # Final straight-in capture: actively center lat -> 0 while gliding down the IDA axis
    if 0.0 <= axial < 10.0 and lat < 0.35:
        hold = max(0.0, min(3.0, 3.0 * (lat - 0.05)))
        p_tgt = p + hold * u_axis
        v_tgt, a_tgt = _rot_kin(p_tgt)
        v_tgt = v_tgt - 0.25 * lat_vec
        if axial > 0.0 and lat < 0.12:
            v_tgt = v_tgt - 0.045 * (1.0 - lat / 0.12) * u_axis
        return p_tgt, v_tgt, a_tgt

    standoff = min(10.0, 3.5 * max(0.0, lat - 0.05)) if axial > 0.0 else 10.0
    if standoff > 0.15:
        p_tgt = p + standoff * u_axis
        v_tgt, a_tgt = _rot_kin(p_tgt)
        return p_tgt, v_tgt, a_tgt
    v_port, a_port = _rot_kin(p)
    return p, v_port, a_port


# === 2. DISCRETE LQR AUTOPILOT ===
class LQRGuidance:
    """Fuel-optimal linear quadratic regulator on discretized CW dynamics."""

    def __init__(self, n_mean_motion: float, dt_guidance: float = 0.05,
                 pos_max: float = 10.0, vel_max: float = 0.25, accel_max: float = 0.03) -> None:
        self.A, self.B = cw_matrices(float(n_mean_motion))
        aug = np.zeros((9, 9), dtype=float)
        aug[:6, :6], aug[:6, 6:] = self.A * dt_guidance, self.B * dt_guidance
        E = expm(aug)
        Ad, Bd = E[:6, :6], E[:6, 6:]
        Q = np.diag([1.0 / pos_max ** 2] * 3 + [1.0 / vel_max ** 2] * 3)
        R = np.diag([1.0 / accel_max ** 2] * 3)
        P = solve_discrete_are(Ad, Bd, Q, R)
        self.K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)

    def command(self, t: float, x_hat: NDArray, port: PortState) -> NDArray:
        p_tgt, v_tgt, a_tgt = _corridor_target(x_hat[0:3], port)
        err = np.concatenate((x_hat[0:3] - p_tgt, x_hat[3:6] - v_tgt))
        a_cw_port = self.A[3:6, 0:3] @ p_tgt + self.A[3:6, 3:6] @ v_tgt
        return -self.K @ err + x_hat[6:9] + a_tgt - a_cw_port


# === 3. SLIDING MODE AUTOPILOT (SMC) ===
class SlidingModeGuidance:
    """Robust disturbance-rejecting controller with smooth tanh boundary layer."""

    def __init__(self, n_mean_motion: float, lam: float = 0.04,
                 k_switch: float = 0.03, phi_bl: float = 0.04) -> None:
        self.A, _ = cw_matrices(float(n_mean_motion))
        self.lam, self.k_switch, self.phi_bl = float(lam), float(k_switch), float(phi_bl)

    def command(self, t: float, x_hat: NDArray, port: PortState) -> NDArray:
        p_tgt, v_tgt, a_tgt = _corridor_target(x_hat[0:3], port)
        e_p = x_hat[0:3] - p_tgt
        e_v = x_hat[3:6] - v_tgt
        s = e_v + self.lam * e_p
        a_cw = self.A[3:6, 0:3] @ x_hat[0:3] + self.A[3:6, 3:6] @ x_hat[3:6]
        return -a_cw + x_hat[6:9] + a_tgt - self.lam * e_v - self.k_switch * np.tanh(s / self.phi_bl)


# === 4. HABLANI GLIDE-SLOPE + TERMINAL PD AUTOPILOT ===
class GlideSlopeGuidance:
    """Linear range-rate glide-slope transitioning to terminal PD near capture."""

    def __init__(self, n_mean_motion: float, slope_a: float = 0.012, v_min: float = 0.02,
                 k_v: float = 0.15, r_term: float = 2.0, kp_term: float = 0.025, kd_term: float = 0.25) -> None:
        self.A, _ = cw_matrices(float(n_mean_motion))
        self.slope_a, self.v_min, self.k_v = slope_a, v_min, k_v
        self.r_term, self.kp_term, self.kd_term = r_term, kp_term, kd_term

    def command(self, t: float, x_hat: NDArray, port: PortState) -> NDArray:
        p_tgt, v_tgt, a_tgt = _corridor_target(x_hat[0:3], port)
        e_p = x_hat[0:3] - p_tgt
        e_v = x_hat[3:6] - v_tgt
        r = math.sqrt(e_p[0] ** 2 + e_p[1] ** 2 + e_p[2] ** 2)
        a_cw = self.A[3:6, 0:3] @ x_hat[0:3] + self.A[3:6, 3:6] @ x_hat[3:6]
        if r <= self.r_term:
            a_fb = -self.kp_term * e_p - self.kd_term * e_v
        else:
            v_des = -((self.slope_a * r + self.v_min) / r) * e_p + v_tgt
            a_fb = self.k_v * (v_des - x_hat[3:6])
        return a_fb - a_cw + x_hat[6:9] + a_tgt
