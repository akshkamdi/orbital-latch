"""Onboard 100 Hz Strapdown IMU Model (ARW/VRW White Noise + Gauss-Markov Biases)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

from rpo.config import IMUConfig


@dataclass
class IMUSample:
    gyro_b: NDArray   # (3,) measured body angular rate [rad/s]
    accel_b: NDArray  # (3,) measured non-gravitational specific force [m/s^2]
    dt: float         # sampling interval [s]


def _gauss_markov_step(
    bias: NDArray,
    tau_s: float,
    rw_std: float,
    dt_s: float,
    rng: np.random.Generator,
) -> NDArray:
    if tau_s > 1e-6:
        phi = math.exp(-dt_s / tau_s)
        sigma_gm = rw_std * math.sqrt(max(0.0, 0.5 * tau_s * (1.0 - phi * phi)))
    else:
        phi = 1.0
        sigma_gm = rw_std * math.sqrt(max(dt_s, 0.0))
    return phi * bias + rng.normal(0.0, sigma_gm, 3)


class StrapdownIMU:
    """3-axis strapdown gyro + accelerometer with ARW/VRW and Gauss-Markov biases."""

    def __init__(self, cfg: IMUConfig | None = None, rng: np.random.Generator | None = None) -> None:
        self.cfg = cfg if cfg is not None else IMUConfig()
        self.b_g = np.zeros(3, dtype=float)
        self.b_a = np.zeros(3, dtype=float)
        if rng is not None:
            self.reset(rng)

    def reset(self, rng: np.random.Generator) -> None:
        self.b_g = rng.normal(0.0, self.cfg.gyro_init_bias_std_rads, 3)
        self.b_a = rng.normal(0.0, self.cfg.accel_init_bias_std_mps2, 3)

    def sample(
        self,
        omega_true_b: NDArray,
        a_nongrav_true_b: NDArray,
        dt: float,
        rng: np.random.Generator,
    ) -> IMUSample:
        dt_s = float(dt)
        self.b_g = _gauss_markov_step(self.b_g, self.cfg.gyro_bias_tau_s, self.cfg.gyro_bias_rw_std, dt_s, rng)
        self.b_a = _gauss_markov_step(self.b_a, self.cfg.accel_bias_tau_s, self.cfg.accel_bias_rw_std, dt_s, rng)

        dt_nom = 1.0 / max(self.cfg.rate_hz, 1)
        scale = math.sqrt(dt_nom / max(dt_s, 1e-9))
        gyro_meas = (
            np.asarray(omega_true_b, dtype=float)
            + self.b_g
            + rng.normal(0.0, self.cfg.gyro_noise_std_rads * scale, 3)
        )
        accel_meas = (
            np.asarray(a_nongrav_true_b, dtype=float)
            + self.b_a
            + rng.normal(0.0, self.cfg.accel_noise_std_mps2 * scale, 3)
        )
        return IMUSample(gyro_b=gyro_meas, accel_b=accel_meas, dt=dt_s)
