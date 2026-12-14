"""6-DOF Quaternion Attitude Kinematics, Desired Docking Attitude & RW Controller."""
from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray

from rpo.config import AttitudeConfig


# === 1. SCALAR-FIRST QUATERNION UTILITIES: q = [qw, qx, qy, qz] ===
def quat_norm(q: NDArray) -> NDArray:
    n = float(np.linalg.norm(q))
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    qn = np.asarray(q, dtype=float) / n
    return qn


def quat_conj(q: NDArray) -> NDArray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_mul(q1: NDArray, q2: NDArray) -> NDArray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_to_dcm(q: NDArray) -> NDArray:
    """Return 3x3 DCM R_{A <- B} mapping vectors from body B to frame A."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def dcm_to_quat(R: NDArray) -> NDArray:
    """Convert orthonormal 3x3 DCM R_{A <- B} to scalar-first unit quaternion."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return quat_norm(q)


def axis_angle_to_quat(axis: NDArray, angle_rad: float) -> NDArray:
    ax = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle_rad) < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    half = 0.5 * angle_rad
    u = ax / n
    return np.array([math.cos(half), *(math.sin(half) * u)], dtype=float)


def quat_angle_err_deg(q_a: NDArray, q_b: NDArray) -> float:
    dot = min(1.0, abs(float(np.dot(quat_norm(q_a), quat_norm(q_b)))))
    return math.degrees(2.0 * math.acos(dot))


# === 2. DESIRED DOCKING ATTITUDE (+X_B NOSE -> IDA, +Z_B -> NADIR) ===
def desired_docking_attitude(
    rho_hat_lvlh: NDArray,
    port_pos_lvlh: NDArray,
    tumble_omega_lvlh: NDArray,
    C_lvlh_from_eci: NDArray,
    n_orb: float,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return (q_des_bi, q_des_bl, omega_des_b) aligning +X_B nose with IDA LOS."""
    los = np.asarray(port_pos_lvlh, dtype=float) - np.asarray(rho_hat_lvlh, dtype=float)
    dist = float(np.linalg.norm(los))
    p_norm = float(np.linalg.norm(port_pos_lvlh))
    port_inward = (-port_pos_lvlh / p_norm) if p_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    if dist > 5.0:
        x_b_l = los / dist
    elif dist > 1.0:
        alpha = (dist - 1.0) / 4.0
        los_u = los / dist
        vec = alpha * los_u + (1.0 - alpha) * port_inward
        x_b_l = vec / max(float(np.linalg.norm(vec)), 1e-9)
    else:
        x_b_l = port_inward

    # Smooth singularity avoidance when LOS nears +/-X_L (nadir/zenith)
    z_nadir = np.array([-1.0, 0.0, 0.0], dtype=float)
    dot_x = abs(float(np.dot(x_b_l, z_nadir)))
    w_sing = max(0.0, min(1.0, (dot_x - 0.80) / 0.16))
    z_ref_l = (1.0 - w_sing) * z_nadir + w_sing * np.array([0.0, 0.0, -1.0], dtype=float)
    z_ref_l /= max(float(np.linalg.norm(z_ref_l)), 1e-9)

    # Blend smoothly into target port roll frame inside 15 m when target tumbles
    blend = max(0.0, min(1.0, (15.0 - dist) / 10.0))
    w_t = np.asarray(tumble_omega_lvlh, dtype=float)
    w_t_norm = float(np.linalg.norm(w_t))
    s_perp = 1.0
    if w_t_norm > 1e-6 and blend > 0.0:
        u_w = w_t / w_t_norm
        if abs(u_w[2]) >= 0.5 and u_w[2] < 0.0:
            u_w = -u_w
        z_port_raw = np.cross(x_b_l, -u_w)
        zp_norm = float(np.linalg.norm(z_port_raw))
        port_perp_norm = float(np.linalg.norm(np.cross(port_inward, u_w)))
        s_perp = max(0.0, min(1.0, (min(zp_norm, port_perp_norm) - 0.05) / 0.15))
        if zp_norm > 1e-4 and s_perp > 0.0:
            z1 = z_port_raw / zp_norm
            z0_raw = z_ref_l - float(np.dot(z_ref_l, x_b_l)) * x_b_l
            z0_norm = float(np.linalg.norm(z0_raw))
            if z0_norm > 1e-9:
                z0 = z0_raw / z0_norm
                phi = math.atan2(float(np.dot(x_b_l, np.cross(z0, z1))), float(np.dot(z0, z1)))
                angle = blend * s_perp * phi
                z_ref_l = math.cos(angle) * z0 + math.sin(angle) * np.cross(x_b_l, z0)

    y_b_l = np.cross(z_ref_l, x_b_l)
    y_norm = float(np.linalg.norm(y_b_l))
    if y_norm < 1e-9:
        y_b_l = np.array([0.0, 0.0, -1.0], dtype=float)
    else:
        y_b_l /= y_norm
    z_b_l = np.cross(x_b_l, y_b_l)

    R_l_from_b = np.column_stack((x_b_l, y_b_l, z_b_l))
    q_des_bl = dcm_to_quat(R_l_from_b)
    R_i_from_b = C_lvlh_from_eci.T @ R_l_from_b
    q_des_bi = dcm_to_quat(R_i_from_b)

    # Desired angular rate in body frame: LVLH orbit rate + terminal port tumble rate
    # Suppress axial roll rate when tumble axis is collinear with port/boresight (unobservable roll phase)
    w_t_eff = s_perp * w_t if w_t_norm > 1e-6 else w_t
    omega_l = np.array([0.0, 0.0, n_orb], dtype=float) + blend * w_t_eff
    omega_des_b = R_l_from_b.T @ omega_l
    return q_des_bi, q_des_bl, omega_des_b


# === 3. REACTION WHEEL CONTROLLER + MOMENTUM DUMPING ===
class ReactionWheelController:
    """Nonlinear quaternion PD + gyroscopic feedforward with RW saturation & RCS dump assist."""

    def __init__(self, cfg: AttitudeConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else AttitudeConfig()
        self.J = np.diag(self.cfg.inertia_diag_kgm2)

    def command(
        self,
        q_bi: NDArray,
        omega_b: NDArray,
        h_rw: NDArray,
        q_des_bi: NDArray,
        omega_des_b: NDArray,
    ) -> tuple[NDArray, NDArray, float]:
        """Return (tau_rw_b, tau_dump_rcs_b, rw_saturation_pct)."""
        cfg = self.cfg
        q_e = quat_mul(quat_conj(q_des_bi), q_bi)
        sgn = 1.0 if q_e[0] >= 0.0 else -1.0
        gyro = np.cross(omega_b, self.J @ omega_b + h_rw)
        tau_cmd = -cfg.kp * sgn * q_e[1:4] - cfg.kd * (omega_b - omega_des_b) + gyro

        tau_rw = np.clip(tau_cmd, -cfg.rw_max_torque_nm, cfg.rw_max_torque_nm)
        tau_dump = np.zeros(3, dtype=float)
        h_max = cfg.rw_max_momentum_nms

        # Coarse-mode RCS attitude assist for slews (> 3 deg) above RW authority
        att_err_deg = math.degrees(2.0 * math.acos(min(1.0, abs(float(q_e[0])))))
        if att_err_deg > 3.0:
            tau_dump += np.clip(tau_cmd - tau_rw, -6.0, 6.0)

        # Momentum saturation guard & RCS momentum-dump assist above 85%
        for i in range(3):
            if (h_rw[i] >= h_max and tau_rw[i] < 0.0) or (h_rw[i] <= -h_max and tau_rw[i] > 0.0):
                tau_rw[i] = 0.0
            if abs(h_rw[i]) > 0.85 * h_max:
                tau_dump[i] += -cfg.dump_gain_nms * (h_rw[i] / h_max)

        sat_pct = 100.0 * float(np.max(np.abs(h_rw))) / max(h_max, 1e-9)
        return tau_rw, tau_dump, min(100.0, sat_pct)
