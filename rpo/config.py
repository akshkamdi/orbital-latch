"""Simulation Settings & Physical Constants.

Edit the default values below to change the spacecraft, orbit, sensor, or docking rules.
All units are SI (meters, seconds, kilograms, Newtons, radians).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal
import numpy as np
from numpy.typing import NDArray

# === 1. PHYSICAL CONSTANTS ===
MU_EARTH: float = 3.986004418e14   # Earth gravitational parameter GM [m^3/s^2]
R_EARTH: float = 6378137.0         # Earth equatorial radius [m]
J2: float = 1.08262668e-3          # Earth oblateness (equatorial bulge) [-]
G0: float = 9.80665                # Standard gravity for Isp fuel flow [m/s^2]


# === 2. USER-CONFIGURABLE MISSION SETTINGS ===
@dataclass
class OrbitConfig:
    altitude_m: float = 400_000.0                 # Orbit altitude above Earth (ISS ~400 km)
    inclination_rad: float = math.radians(51.6)   # Orbit tilt relative to equator
    j2_enabled: bool = False                      # Include Earth's equatorial bulge gravity


@dataclass
class VehicleConfig:
    mass_kg: float = 500.0            # Chaser starting mass (with fuel) [kg]
    dry_mass_kg: float = 350.0        # Chaser empty mass [kg]
    isp_s: float = 220.0              # Thruster fuel efficiency [s]
    max_thrust_n: float = 22.0        # Maximum thruster force [N]
    max_accel_mps2: float = 0.044     # Structural acceleration limit [m/s^2]
    valve_tau_s: float = 0.04         # Thruster valve response lag [s]


@dataclass
class TargetConfig:
    mass_kg: float = 400.0            # Target mass [kg]
    dry_mass_kg: float = 300.0        # Target empty mass [kg]
    port_offset_body_m: NDArray = field(default_factory=lambda: np.array([0.0, -2.0, 0.0]))
    tumble_omega_rps: NDArray = field(default_factory=lambda: np.zeros(3))
    residual_accel_mps2: NDArray = field(default_factory=lambda: np.zeros(3))


@dataclass
class SensorConfig:
    rate_hz: int = 20                             # LIDAR measurement rate [Hz]
    sigma_r0_m: float = 0.05                      # Base range noise [m]
    sigma_r_scale: float = 5e-4                   # Range-proportional noise [-]
    sigma_ang0_rad: float = math.radians(0.05)    # Base angle noise [rad]
    sigma_ang_range_m: float = 0.02               # Close-range glint jitter [m]
    glare_dropout_prob: float = 0.05              # Chance of missed frame from sun glare
    outlier_prob: float = 0.02                    # Chance of false sensor spike
    outlier_range_bias_m: float = 15.0            # False spike range jump [m]
    outlier_ang_bias_rad: float = math.radians(8.0)


@dataclass
class EKFConfig:
    tau_target_s: float = 20.0        # Target acceleration correlation time [s]
    sigma_a_target_mps2: float = 2e-3 # Expected target maneuver noise [m/s^2]
    q_pos_scale: float = 1e-4         # Position process noise
    q_vel_scale: float = 1e-4         # Velocity process noise
    chi2_gate_threshold: float = 14.156  # 99.7% chi-square gate for 3-DOF sensor
    gating_enabled: bool = True


@dataclass
class DockingCriteria:
    max_pos_err_m: float = 0.10       # Max position error for capture [m]
    max_vel_err_mps: float = 0.10     # Max total speed at contact [m/s]
    max_lat_vel_mps: float = 0.04     # Max sideways slip at contact [m/s]
    capture_radius_m: float = 0.08    # Latch capture radius [m]


@dataclass
class PWPFConfig:
    km: float = 3.0                       # Modulator static gain [-]
    tau_m_s: float = 0.25                 # Modulator lag time constant [s]
    u_on: float = 0.09                    # Schmitt trigger turn-on threshold [-]
    u_off: float = 0.03                   # Schmitt trigger turn-off threshold [-]
    min_impulse_bit_s: float = 0.020      # Minimum Impulse Bit (MIB) [s]
    valve_delay_s: float = 0.015          # Solenoid valve opening/closing lag [s]
    substep_dt_s: float = 0.0025          # 400 Hz RCS sub-stepping interval [s]
    accel_noise_std_mps2: float = 2e-4    # EKF accelerometer/valve execution noise [m/s^2]


@dataclass
class AttitudeConfig:
    inertia_diag_kgm2: tuple[float, float, float] = (2800.0, 4200.0, 4200.0)
    com_offset_body_m: tuple[float, float, float] = (0.015, -0.020, 0.010)
    rw_max_torque_nm: float = 0.25        # Max Reaction Wheel torque per axis [N*m]
    rw_max_momentum_nms: float = 25.0     # Max Reaction Wheel momentum per axis [N*m*s]
    kp: float = 180.0                     # Quaternion attitude proportional gain [N*m]
    kd: float = 1600.0                    # Angular rate damping gain [N*m*s/rad]
    fov_half_angle_deg: float = 30.0      # LIDAR / optical sensor FoV half-angle [deg]
    max_dock_att_err_deg: float = 4.0     # IDA terminal attitude alignment limit [deg]
    max_dock_rate_deg_s: float = 0.5      # IDA terminal angular rate limit [deg/s]
    dump_gain_nms: float = 0.8            # RCS momentum-dump assist gain above 85% saturation


@dataclass
class IMUConfig:
    rate_hz: int = 100
    gyro_noise_std_rads: float = 1e-4        # 100 Hz ARW white noise [rad/s]
    gyro_bias_rw_std: float = 1e-6           # Gyro bias driving noise [rad/s/sqrt(s)]
    gyro_bias_tau_s: float = 3600.0          # Gyro Gauss-Markov correlation time [s]
    gyro_init_bias_std_rads: float = 1e-4    # Initial gyro turn-on bias 1-sigma [rad/s]
    accel_noise_std_mps2: float = 5e-4       # 100 Hz VRW white noise [m/s^2]
    accel_bias_rw_std: float = 5e-6          # Accel bias driving noise [m/s^2/sqrt(s)]
    accel_bias_tau_s: float = 3600.0         # Accel Gauss-Markov correlation time [s]
    accel_init_bias_std_mps2: float = 5e-4   # Initial accel turn-on bias 1-sigma [m/s^2]


@dataclass
class MEKFConfig:
    init_pos_std_m: float = 0.5
    init_vel_std_mps: float = 0.03
    init_att_std_rad: float = math.radians(1.0)
    init_bg_std_rads: float = 1e-4
    init_ba_std_mps2: float = 5e-4
    q_pos_floor: float = 1e-8                # Continuous position PSD floor [m^2/s]
    q_vel_floor: float = 1e-5                # Continuous velocity PSD floor [m^2/s^3]
    chi2_gate_3dof: float = 14.156           # 99.7% chi-square gate (df=3)
    chi2_gate_6dof: float = 22.458           # 99.9% chi-square gate (df=6)
    gating_enabled: bool = True
    far_gps_range_m: float = 200.0           # > 200 m => FAR_GPS
    close_vbs_range_m: float = 20.0          # < 20 m => CLOSE_VBS
    gps_rate_hz: int = 10                    # Relative GPS update rate [Hz]
    gps_pos_std_m: float = 1.5               # Far-range relative GPS 1-sigma [m]
    vbs_pos_std_m: float = 0.02              # Close-range VBS position 1-sigma [m]
    vbs_att_std_rad: float = math.radians(0.25)  # Close-range VBS attitude 1-sigma [rad]
    vbs_outlier_prob: float = 0.0            # Optional VBS outlier injection probability
    sun_blackout_enabled: bool = True
    sun_glare_half_angle_deg: float = 20.0   # Optical solar exclusion half-angle [deg]
    sun_eci_dir: tuple[float, float, float] = (0.85, 0.35, 0.39)


@dataclass
class SimConfig:
    dt_s: float = 0.01                # Physics step (0.01 s = 100 Hz)
    guidance_rate_hz: int = 20        # Autopilot update rate [Hz]
    max_time_s: float = 480.0         # Simulation timeout [s]
    seed: int = 101                   # Random seed for repeatability
    actuator_mode: Literal["continuous", "pwpf"] = "pwpf"
    dof_mode: Literal["3dof", "6dof"] = "6dof"
    nav_mode: Literal["ekf9", "mekf15"] = "mekf15"
    pil_mode: bool = False
    orbit: OrbitConfig = field(default_factory=OrbitConfig)
    chaser: VehicleConfig = field(default_factory=VehicleConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    docking: DockingCriteria = field(default_factory=DockingCriteria)
    pwpf: PWPFConfig = field(default_factory=PWPFConfig)
    attitude: AttitudeConfig = field(default_factory=AttitudeConfig)
    imu: IMUConfig = field(default_factory=IMUConfig)
    mekf: MEKFConfig = field(default_factory=MEKFConfig)
