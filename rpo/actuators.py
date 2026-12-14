"""Discrete RCS Thruster Actuation: 3-Axis PWPF Modulator, MIB & Valve Latency."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

from rpo.config import PWPFConfig


@dataclass
class ActuatorStepResult:
    """Outputs from stepping the RCS actuator over one physics interval dt."""
    f_substeps_lvlh: NDArray   # (n_sub, 3) physical force [N] per sub-step
    f_avg_lvlh: NDArray        # (3,) mean force [N] over dt
    a_achieved_lvlh: NDArray   # (3,) mean achieved acceleration [m/s^2] over dt
    rcs_state: NDArray         # (3,) integer discrete valve state in {-1, 0, +1}
    pulse_count: int           # Cumulative 0 -> +/-1 valve opening cycles


class PWPFActuator:
    """3-axis Pulse-Width Pulse-Frequency (PWPF) modulator with MIB and valve lag."""

    def __init__(self, cfg: PWPFConfig | None = None, max_thrust_n: float = 22.0) -> None:
        self.cfg = cfg if cfg is not None else PWPFConfig()
        self.max_thrust_n = float(max_thrust_n)
        self.f_filter = np.zeros(3, dtype=float)
        self.state = np.zeros(3, dtype=int)
        self.on_timer = np.zeros(3, dtype=float)
        self.f_valve = np.zeros(3, dtype=float)
        self.pulse_count = 0

    def reset(self) -> None:
        self.f_filter[:] = 0.0
        self.state[:] = 0
        self.on_timer[:] = 0.0
        self.f_valve[:] = 0.0
        self.pulse_count = 0

    def step_substepped(self, a_cmd_lvlh: NDArray, mass_kg: float, dt: float) -> ActuatorStepResult:
        """Modulate continuous acceleration command into quantized RCS pulses over dt."""
        cfg = self.cfg
        n_sub = max(1, int(round(dt / cfg.substep_dt_s)))
        dt_sub = dt / n_sub
        a_max = max(self.max_thrust_n / max(mass_kg, 1.0), 1e-9)

        u_in = np.clip(np.asarray(a_cmd_lvlh, dtype=float) / a_max, -1.0, 1.0)
        alpha_m = math.exp(-dt_sub / cfg.tau_m_s) if cfg.tau_m_s > 1e-9 else 0.0
        alpha_v = math.exp(-dt_sub / cfg.valve_delay_s) if cfg.valve_delay_s > 1e-9 else 0.0

        f_substeps = np.empty((n_sub, 3), dtype=float)
        for k in range(n_sub):
            for i in range(3):
                err = float(u_in[i]) - float(self.state[i])
                self.f_filter[i] = alpha_m * self.f_filter[i] + (1.0 - alpha_m) * (cfg.km * err)

                s = int(self.state[i])
                f_val = float(self.f_filter[i])
                if s == 0:
                    if f_val >= cfg.u_on:
                        self.state[i] = 1
                        self.on_timer[i] = dt_sub
                        self.pulse_count += 1
                    elif f_val <= -cfg.u_on:
                        self.state[i] = -1
                        self.on_timer[i] = dt_sub
                        self.pulse_count += 1
                else:
                    # Enforce Minimum Impulse Bit (MIB) for full t_on_min before allowing closure
                    if self.on_timer[i] + 1e-12 >= cfg.min_impulse_bit_s and (
                        (s > 0 and f_val <= cfg.u_off) or (s < 0 and f_val >= -cfg.u_off)
                    ):
                        self.state[i] = 0
                        self.on_timer[i] = 0.0
                    else:
                        self.on_timer[i] += dt_sub

                f_target = float(self.state[i]) * self.max_thrust_n
                self.f_valve[i] = alpha_v * self.f_valve[i] + (1.0 - alpha_v) * f_target
                f_substeps[k, i] = self.f_valve[i]

        f_avg = np.mean(f_substeps, axis=0)
        return ActuatorStepResult(
            f_substeps_lvlh=f_substeps,
            f_avg_lvlh=f_avg,
            a_achieved_lvlh=f_avg / max(mass_kg, 1.0),
            rcs_state=self.state.copy(),
            pulse_count=self.pulse_count,
        )
