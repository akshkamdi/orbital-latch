"""Optical / LIDAR Sensor FoV Coupling, Multi-Sensor Handover & Sun/Eclipse Blackouts."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal
import numpy as np
from numpy.typing import NDArray

from rpo.attitude import axis_angle_to_quat, quat_mul, quat_to_dcm
from rpo.config import MEKFConfig, R_EARTH, SensorConfig
from rpo.navigation import LidarSensor

SensorMode = Literal["FAR_GPS", "MID_LIDAR", "CLOSE_VBS", "COAST_IMU"]

__all__ = [
    "LidarSensor",
    "SensorMode",
    "MultiSensorMeasurement",
    "MultiSensorSuite",
    "check_fov_lock",
    "check_sun_blackout",
]


def check_fov_lock(
    q_bl: NDArray,
    rho_chaser_lvlh: NDArray,
    port_pos_lvlh: NDArray,
    fov_half_angle_deg: float = 30.0,
) -> tuple[bool, float]:
    """Check whether target IDA port lies within +X_body sensor FoV cone."""
    los = np.asarray(port_pos_lvlh, dtype=float) - np.asarray(rho_chaser_lvlh, dtype=float)
    dist = float(np.linalg.norm(los))
    if dist < 0.25:
        return True, 0.0
    R_l_from_b = quat_to_dcm(q_bl)
    x_body_lvlh = R_l_from_b[:, 0]
    cos_ang = max(-1.0, min(1.0, float(np.dot(x_body_lvlh, los / dist))))
    boresight_deg = math.degrees(math.acos(cos_ang))
    return boresight_deg <= fov_half_angle_deg, boresight_deg


@dataclass
class MultiSensorMeasurement:
    sensor_mode: SensorMode
    z: NDArray | None
    R: NDArray | None
    is_outlier: bool = False
    blackout_reason: str = ""  # "", "FOV_UNLOCKED", "SUN_GLARE", "ECLIPSE", "GLARE_DROPOUT"


def check_sun_blackout(
    r_t_eci: NDArray,
    C_lvlh_from_eci: NDArray,
    q_bl: NDArray,
    s_eci: NDArray,
    sun_glare_half_angle_deg: float = 20.0,
    eclipse_enabled: bool = True,
) -> tuple[bool, str]:
    """Return (is_blacked_out, reason) for Earth cylindrical eclipse or optical solar glare."""
    s_arr = np.asarray(s_eci, dtype=float)
    s_norm = float(np.linalg.norm(s_arr))
    if s_norm < 1e-12:
        return False, ""
    s_u = s_arr / s_norm

    if eclipse_enabled:
        r_t = np.asarray(r_t_eci, dtype=float)
        proj = float(np.dot(r_t, s_u))
        if proj < 0.0:
            perp = float(np.linalg.norm(r_t - proj * s_u))
            if perp < R_EARTH:
                return True, "ECLIPSE"

    s_lvlh = np.asarray(C_lvlh_from_eci, dtype=float) @ s_u
    x_body_lvlh = quat_to_dcm(q_bl)[:, 0]
    cos_sun = max(-1.0, min(1.0, float(np.dot(x_body_lvlh, s_lvlh))))
    if math.degrees(math.acos(cos_sun)) < sun_glare_half_angle_deg:
        return True, "SUN_GLARE"
    return False, ""


class MultiSensorSuite:
    """Range-based multi-sensor handover: FAR_GPS (>200m), MID_LIDAR (20-200m), CLOSE_VBS (<20m)."""

    provides_attitude: bool = True

    def __init__(
        self,
        sensor_cfg: SensorConfig | None = None,
        mekf_cfg: MEKFConfig | None = None,
    ) -> None:
        self.sensor_cfg = sensor_cfg if sensor_cfg is not None else SensorConfig()
        self.mekf_cfg = mekf_cfg if mekf_cfg is not None else MEKFConfig()
        self.lidar = LidarSensor(self.sensor_cfg)
        s_dir = np.asarray(self.mekf_cfg.sun_eci_dir, dtype=float)
        s_norm = float(np.linalg.norm(s_dir))
        self.sun_eci = s_dir / max(s_norm, 1e-12)

    def current_mode(
        self,
        rho_true: NDArray,
        q_bl: NDArray,
        r_t_eci: NDArray,
        C_lvlh_from_eci: NDArray,
        fov_locked: bool = True,
        q_sun_bl: NDArray | None = None,
    ) -> tuple[SensorMode, str]:
        r = float(np.linalg.norm(rho_true))
        if r > self.mekf_cfg.far_gps_range_m:
            return "FAR_GPS", ""
        if not fov_locked:
            return "COAST_IMU", "FOV_UNLOCKED"
        if r >= self.mekf_cfg.close_vbs_range_m:
            return "MID_LIDAR", ""
        if self.mekf_cfg.sun_blackout_enabled:
            blacked_out, reason = check_sun_blackout(
                r_t_eci,
                C_lvlh_from_eci,
                q_bl if q_sun_bl is None else q_sun_bl,
                self.sun_eci,
                sun_glare_half_angle_deg=self.mekf_cfg.sun_glare_half_angle_deg,
                eclipse_enabled=True,
            )
            if blacked_out:
                return "COAST_IMU", reason
        return "CLOSE_VBS", ""

    def measure(
        self,
        rho_true: NDArray,
        q_bl: NDArray,
        r_t_eci: NDArray,
        C_lvlh_from_eci: NDArray,
        rng: np.random.Generator,
        fov_locked: bool = True,
        q_sun_bl: NDArray | None = None,
    ) -> MultiSensorMeasurement:
        mode, reason = self.current_mode(
            rho_true, q_bl, r_t_eci, C_lvlh_from_eci, fov_locked=fov_locked, q_sun_bl=q_sun_bl
        )
        if mode == "COAST_IMU":
            return MultiSensorMeasurement(sensor_mode="COAST_IMU", z=None, R=None, blackout_reason=reason)

        rho = np.asarray(rho_true, dtype=float)
        if mode == "FAR_GPS":
            sig = self.mekf_cfg.gps_pos_std_m
            z_pos = rho + rng.normal(0.0, sig, 3)
            R_pos = (sig * sig) * np.eye(3, dtype=float)
            return MultiSensorMeasurement(sensor_mode="FAR_GPS", z=z_pos, R=R_pos)

        if mode == "MID_LIDAR":
            meas = self.lidar.measure(rho, rng)
            if meas is None:
                return MultiSensorMeasurement(
                    sensor_mode="COAST_IMU", z=None, R=None, blackout_reason="GLARE_DROPOUT"
                )
            return MultiSensorMeasurement(
                sensor_mode="MID_LIDAR", z=meas.z, R=meas.R, is_outlier=meas.is_outlier
            )

        # CLOSE_VBS: 6-DOF optical pose [z_pos(3), z_q_bl(4)]
        sig_p = self.mekf_cfg.vbs_pos_std_m
        sig_a = self.mekf_cfg.vbs_att_std_rad
        z_pos = rho + rng.normal(0.0, sig_p, 3)
        theta_noise = rng.normal(0.0, sig_a, 3)
        dq_noise = axis_angle_to_quat(theta_noise, float(np.linalg.norm(theta_noise)))
        z_q = quat_mul(np.asarray(q_bl, dtype=float), dq_noise)

        is_outlier = False
        if self.mekf_cfg.vbs_outlier_prob > 0.0 and rng.random() < self.mekf_cfg.vbs_outlier_prob:
            is_outlier = True
            z_pos = z_pos + rng.choice([-1.0, 1.0], size=3) * 0.5
            dq_out = axis_angle_to_quat(np.array([0.0, 0.0, 1.0], dtype=float), math.radians(8.0))
            z_q = quat_mul(z_q, dq_out)

        z_vbs = np.concatenate((z_pos, z_q))
        R_vbs = np.diag([sig_p * sig_p] * 3 + [sig_a * sig_a] * 3)
        return MultiSensorMeasurement(sensor_mode="CLOSE_VBS", z=z_vbs, R=R_vbs, is_outlier=is_outlier)
