"""Low-latency binary IPC bridge to the C++17 zero-heap PIL flight server."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from struct import Struct
import subprocess
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rpo.config import SimConfig

PROTO_MAGIC = 0x52504F32  # "RPO2"
CMD_RESET = 1
CMD_STEP = 2
CMD_SHUTDOWN = 3

K_MAX_SUBSTEPS = 32

_HDR_STRUCT = Struct("<IHH")
_RESET_REQ_STRUCT = Struct("<2d8B368d")
_RESET_ACK_STRUCT = Struct("<IHHd")
_STEP_REQ_STRUCT = Struct("<2d8B78d")
_STEP_RESP_STRUCT = Struct("<I4B3iI143d")

SENSOR_MODE_MAP: dict[str, int] = {
    "FAR_GPS": 0,
    "MID_LIDAR": 1,
    "CLOSE_VBS": 2,
    "COAST_IMU": 3,
}

BLACKOUT_REASON_MAP: dict[str, int] = {
    "": 0,
    "FOV_UNLOCKED": 1,
    "SUN_GLARE": 2,
    "ECLIPSE": 3,
    "GLARE_DROPOUT": 4,
}

MEAS_TYPE_MAP: dict[str, int] = {
    "NONE": 0,
    "FAR_GPS": 1,
    "MID_LIDAR": 2,
    "CLOSE_VBS": 3,
}


def default_pil_server_path() -> Path:
    exe_name = "pil_server.exe" if os.name == "nt" else "pil_server"
    return Path(__file__).resolve().parent.parent / "cpp" / "build" / exe_name


def _read_exact(stream: Any, n_bytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            raise EOFError(f"PIL server closed pipe unexpectedly (got {len(buf)}/{n_bytes} bytes)")
        buf.extend(chunk)
    return bytes(buf)


@dataclass
class PILStepOutput:
    rho_hat: NDArray
    v_hat: NDArray
    q_hat: NDArray
    b_g_hat: NDArray
    b_a_hat: NDArray
    p_std9: NDArray
    nis: float
    accepted: bool
    q_des_bi: NDArray
    w_des_b: NDArray
    a_cmd: NDArray
    a_cmd_b: NDArray
    tau_rw: NDArray
    tau_dump: NDArray
    rw_sat_pct: float
    f_sub_b: NDArray
    n_sub: int
    rcs_state: NDArray
    pulse_count: int
    fdir_safe_hold: bool
    exec_us: float
    rtt_us: float


class PILBridge:
    """Manages a persistent C++17 `pil_server` subprocess over binary stdin/stdout pipes."""

    def __init__(self, exe_path: str | Path | None = None) -> None:
        self.exe_path = Path(exe_path) if exe_path is not None else default_pil_server_path()
        if not self.exe_path.is_file():
            raise FileNotFoundError(
                f"C++ PIL server binary not found at '{self.exe_path}'. "
                "Build it first with: mingw32-make -C cpp all"
            )
        self._proc: subprocess.Popen[bytes] | None = None
        self.exec_us_history: list[float] = []
        self.rtt_us_history: list[float] = []
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [str(self.exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def __enter__(self) -> PILBridge:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def mean_latency_us(self) -> float:
        return float(np.mean(self.exec_us_history)) if self.exec_us_history else 0.0

    @property
    def max_latency_us(self) -> float:
        return float(np.max(self.exec_us_history)) if self.exec_us_history else 0.0

    @property
    def mean_rtt_us(self) -> float:
        return float(np.mean(self.rtt_us_history)) if self.rtt_us_history else 0.0

    @property
    def max_rtt_us(self) -> float:
        return float(np.max(self.rtt_us_history)) if self.rtt_us_history else 0.0

    def reset(
        self,
        cfg: SimConfig,
        n_orb: float,
        *,
        guidance: Any = None,
        ekf: Any = None,
        rho_hat0: NDArray | None = None,
        v_hat0: NDArray | None = None,
        q_hat0: NDArray | None = None,
        P0_diag: NDArray | None = None,
        init_gyro_b: NDArray | None = None,
        provides_attitude: bool = True,
    ) -> float:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("PILBridge process is not running")

        self.exec_us_history.clear()
        self.rtt_us_history.clear()

        nav_mode = 1 if cfg.nav_mode == "mekf15" else 0
        actuator_mode = 1 if cfg.actuator_mode == "pwpf" else 0
        dof_mode = 1 if cfg.dof_mode == "6dof" else 0

        guidance_law = 255
        K_lqr = np.zeros((3, 6), dtype=float)
        smc_params = [0.04, 0.03, 0.04]
        glide_params = [0.012, 0.02, 0.15, 2.0, 0.025, 0.25]
        if guidance is not None:
            cls_name = type(guidance).__name__
            if cls_name == "LQRGuidance" or hasattr(guidance, "K"):
                guidance_law = 0
                K_lqr = np.asarray(guidance.K, dtype=float).reshape(3, 6)
            elif cls_name == "SlidingModeGuidance" or hasattr(guidance, "phi_bl"):
                guidance_law = 1
                smc_params = [float(guidance.lam), float(guidance.k_switch), float(guidance.phi_bl)]
            elif cls_name == "GlideSlopeGuidance" or hasattr(guidance, "slope_a"):
                guidance_law = 2
                glide_params = [
                    float(guidance.slope_a),
                    float(guidance.v_min),
                    float(guidance.k_v),
                    float(guidance.r_term),
                    float(guidance.kp_term),
                    float(guidance.kd_term),
                ]

        if rho_hat0 is None:
            rho_hat0 = getattr(ekf, "rho_hat", np.zeros(3, dtype=float))
        if v_hat0 is None:
            v_hat0 = getattr(ekf, "v_hat", np.zeros(3, dtype=float))
        if q_hat0 is None:
            q_hat0 = getattr(ekf, "q_hat", np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
        if P0_diag is None:
            if ekf is not None and hasattr(ekf, "P") and np.asarray(ekf.P).shape == (15, 15):
                P0_diag = np.diag(ekf.P).astype(float)
            else:
                mc = cfg.mekf
                P0_diag = np.array(
                    [mc.init_pos_std_m**2] * 3
                    + [mc.init_vel_std_mps**2] * 3
                    + [mc.init_att_std_rad**2] * 3
                    + [mc.init_bg_std_rads**2] * 3
                    + [mc.init_ba_std_mps2**2] * 3,
                    dtype=float,
                )
        if init_gyro_b is None:
            init_gyro_b = np.zeros(3, dtype=float)

        ekf9_Phi = np.eye(9, dtype=float)
        ekf9_Bd = np.zeros((9, 3), dtype=float)
        ekf9_Qd = np.zeros((9, 9), dtype=float)
        ekf9_x0 = np.zeros(9, dtype=float)
        ekf9_P0 = np.eye(9, dtype=float)
        ekf9_chi2 = float(cfg.ekf.chi2_gate_threshold)
        gating_enabled = bool(cfg.mekf.gating_enabled if nav_mode == 1 else cfg.ekf.gating_enabled)

        if ekf is not None and hasattr(ekf, "Phi"):
            ekf9_Phi = np.asarray(ekf.Phi, dtype=float).reshape(9, 9)
            ekf9_Bd = np.asarray(ekf.Bd, dtype=float).reshape(9, 3)
            ekf9_Qd = np.asarray(ekf.Qd, dtype=float).reshape(9, 9)
            ekf9_x0 = np.asarray(ekf.x, dtype=float).reshape(9)
            ekf9_P0 = np.asarray(ekf.P, dtype=float).reshape(9, 9)
            ekf9_chi2 = float(ekf.cfg.chi2_gate_threshold)
            gating_enabled = bool(ekf.cfg.gating_enabled)
        elif ekf is not None and hasattr(ekf, "cfg") and hasattr(ekf.cfg, "gating_enabled"):
            gating_enabled = bool(ekf.cfg.gating_enabled)

        att = cfg.attitude
        pw = cfg.pwpf
        imu = cfg.imu
        mc = cfg.mekf
        ch = cfg.chaser
        tumble = np.asarray(cfg.target.tumble_omega_rps, dtype=float).reshape(3)
        rho0_arr = np.asarray(rho_hat0, dtype=float).reshape(3)
        v0_arr = np.asarray(v_hat0, dtype=float).reshape(3)
        q0_arr = np.asarray(q_hat0, dtype=float).reshape(4)
        p0_arr = np.asarray(P0_diag, dtype=float).reshape(15)
        g0_arr = np.asarray(init_gyro_b, dtype=float).reshape(3)

        payload = _RESET_REQ_STRUCT.pack(
            float(n_orb),
            float(cfg.dt_s),
            nav_mode,
            guidance_law,
            actuator_mode,
            dof_mode,
            1 if provides_attitude else 0,
            1 if gating_enabled else 0,
            1 if mc.sun_blackout_enabled else 0,
            0,
            *K_lqr.reshape(18).tolist(),
            *smc_params,
            *glide_params,
            float(att.inertia_diag_kgm2[0]),
            float(att.inertia_diag_kgm2[1]),
            float(att.inertia_diag_kgm2[2]),
            float(att.rw_max_torque_nm),
            float(att.rw_max_momentum_nms),
            float(att.kp),
            float(att.kd),
            float(att.dump_gain_nms),
            float(pw.km),
            float(pw.tau_m_s),
            float(pw.u_on),
            float(pw.u_off),
            float(pw.min_impulse_bit_s),
            float(pw.valve_delay_s),
            float(pw.substep_dt_s),
            float(ch.max_thrust_n),
            float(ch.valve_tau_s),
            float(ch.max_accel_mps2),
            float(imu.rate_hz),
            float(imu.gyro_noise_std_rads),
            float(imu.gyro_bias_rw_std),
            float(imu.gyro_bias_tau_s),
            float(imu.accel_noise_std_mps2),
            float(imu.accel_bias_rw_std),
            float(imu.accel_bias_tau_s),
            float(mc.q_pos_floor),
            float(mc.q_vel_floor),
            float(mc.chi2_gate_3dof),
            float(mc.chi2_gate_6dof),
            float(mc.close_vbs_range_m),
            *tumble.tolist(),
            *rho0_arr.tolist(),
            *v0_arr.tolist(),
            *q0_arr.tolist(),
            *p0_arr.tolist(),
            *g0_arr.tolist(),
            *ekf9_Phi.reshape(81).tolist(),
            *ekf9_Bd.reshape(27).tolist(),
            *ekf9_Qd.reshape(81).tolist(),
            *ekf9_x0.tolist(),
            *ekf9_P0.reshape(81).tolist(),
            ekf9_chi2,
        )
        hdr = _HDR_STRUCT.pack(PROTO_MAGIC, CMD_RESET, len(payload))
        self._proc.stdin.write(hdr + payload)
        self._proc.stdin.flush()

        ack_bytes = _read_exact(self._proc.stdout, _RESET_ACK_STRUCT.size)
        magic, status, _pad, exec_us = _RESET_ACK_STRUCT.unpack(ack_bytes)
        if magic != PROTO_MAGIC or status != 0:
            raise RuntimeError(f"PIL server RESET failed (magic=0x{magic:08x}, status={status})")
        return float(exec_us)

    def step(
        self,
        *,
        t_s: float,
        dt_s: float,
        has_imu: bool,
        gyro_b: NDArray,
        accel_b: NDArray,
        C_lvlh_from_eci: NDArray,
        port_pos: NDArray,
        port_vel: NDArray,
        mass_kg: float,
        h_rw: NDArray,
        q_bi_truth: NDArray,
        omega_b_truth: NDArray,
        sensor_mode: str = "COAST_IMU",
        blackout_reason: str = "",
        meas_mode: str = "NONE",
        z: NDArray | None = None,
        R: NDArray | None = None,
        run_guidance: bool = True,
        do_actuate: bool = True,
        has_ekf_a_prev: bool = False,
        a_act_prev_ekf9: NDArray | None = None,
    ) -> PILStepOutput:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("PILBridge process is not running")

        z_buf = np.zeros(7, dtype=float)
        if z is not None:
            z_arr = np.asarray(z, dtype=float).ravel()
            z_buf[: min(7, z_arr.size)] = z_arr[: min(7, z_arr.size)]

        R_buf = np.zeros((6, 6), dtype=float)
        if R is not None:
            R_arr = np.asarray(R, dtype=float)
            nr, nc = min(6, R_arr.shape[0]), min(6, R_arr.shape[1])
            R_buf[:nr, :nc] = R_arr[:nr, :nc]

        a_prev_arr = (
            np.zeros(3, dtype=float)
            if a_act_prev_ekf9 is None
            else np.asarray(a_act_prev_ekf9, dtype=float).reshape(3)
        )

        payload = _STEP_REQ_STRUCT.pack(
            float(t_s),
            float(dt_s),
            1 if has_imu else 0,
            MEAS_TYPE_MAP.get(meas_mode, 0),
            SENSOR_MODE_MAP.get(sensor_mode, 3),
            BLACKOUT_REASON_MAP.get(blackout_reason, 0),
            1 if run_guidance else 0,
            1 if do_actuate else 0,
            1 if has_ekf_a_prev else 0,
            0,
            *np.asarray(gyro_b, dtype=float).reshape(3).tolist(),
            *np.asarray(accel_b, dtype=float).reshape(3).tolist(),
            *np.asarray(C_lvlh_from_eci, dtype=float).reshape(9).tolist(),
            *np.asarray(port_pos, dtype=float).reshape(3).tolist(),
            *np.asarray(port_vel, dtype=float).reshape(3).tolist(),
            float(mass_kg),
            *np.asarray(h_rw, dtype=float).reshape(3).tolist(),
            *np.asarray(q_bi_truth, dtype=float).reshape(4).tolist(),
            *np.asarray(omega_b_truth, dtype=float).reshape(3).tolist(),
            *z_buf.tolist(),
            *R_buf.reshape(36).tolist(),
            *a_prev_arr.tolist(),
        )
        hdr = _HDR_STRUCT.pack(PROTO_MAGIC, CMD_STEP, len(payload))

        t0 = time.perf_counter_ns()
        self._proc.stdin.write(hdr + payload)
        self._proc.stdin.flush()
        resp_bytes = _read_exact(self._proc.stdout, _STEP_RESP_STRUCT.size)
        t1 = time.perf_counter_ns()
        rtt_us = (t1 - t0) * 1e-3

        unpacked = _STEP_RESP_STRUCT.unpack(resp_bytes)
        magic = unpacked[0]
        accepted = bool(unpacked[1])
        fdir_safe_hold = bool(unpacked[2])
        n_sub = int(unpacked[3])
        status = int(unpacked[4])
        if magic != PROTO_MAGIC or status != 0:
            raise RuntimeError(f"PIL server STEP failed (magic=0x{magic:08x}, status={status})")

        rcs_state = np.array(unpacked[5:8], dtype=int)
        pulse_count = int(unpacked[8])
        nis = float(unpacked[9])
        rw_sat_pct = float(unpacked[10])
        exec_us = float(unpacked[11])

        vals = unpacked[12:]
        rho_hat = np.array(vals[0:3], dtype=float)
        v_hat = np.array(vals[3:6], dtype=float)
        q_hat = np.array(vals[6:10], dtype=float)
        b_g_hat = np.array(vals[10:13], dtype=float)
        b_a_hat = np.array(vals[13:16], dtype=float)
        p_std9 = np.array(vals[16:25], dtype=float)
        q_des_bi = np.array(vals[25:29], dtype=float)
        w_des_b = np.array(vals[29:32], dtype=float)
        a_cmd = np.array(vals[32:35], dtype=float)
        a_cmd_b = np.array(vals[35:38], dtype=float)
        tau_rw = np.array(vals[38:41], dtype=float)
        tau_dump = np.array(vals[41:44], dtype=float)
        f_sub_all = np.array(vals[44: 44 + K_MAX_SUBSTEPS * 3], dtype=float).reshape(K_MAX_SUBSTEPS, 3)
        f_sub_b = f_sub_all[:n_sub].copy()

        self.exec_us_history.append(exec_us)
        self.rtt_us_history.append(rtt_us)

        return PILStepOutput(
            rho_hat=rho_hat,
            v_hat=v_hat,
            q_hat=q_hat,
            b_g_hat=b_g_hat,
            b_a_hat=b_a_hat,
            p_std9=p_std9,
            nis=nis,
            accepted=accepted,
            q_des_bi=q_des_bi,
            w_des_b=w_des_b,
            a_cmd=a_cmd,
            a_cmd_b=a_cmd_b,
            tau_rw=tau_rw,
            tau_dump=tau_dump,
            rw_sat_pct=rw_sat_pct,
            f_sub_b=f_sub_b,
            n_sub=n_sub,
            rcs_state=rcs_state,
            pulse_count=pulse_count,
            fdir_safe_hold=fdir_safe_hold,
            exec_us=exec_us,
            rtt_us=rtt_us,
        )

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.write(_HDR_STRUCT.pack(PROTO_MAGIC, CMD_SHUTDOWN, 0))
                    proc.stdin.flush()
                except OSError:
                    pass
                proc.stdin.close()
        finally:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=1.0)
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
