"""Web Server & Simulation API for Orbital Latch 3D UI."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields as dataclass_fields
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import numpy as np

from rpo.config import EKFConfig, IMUConfig, MEKFConfig, OrbitConfig, R_EARTH, SensorConfig, SimConfig, TargetConfig
from rpo.guidance import GlideSlopeGuidance, LQRGuidance, SlidingModeGuidance
from rpo.physics import mean_motion
from rpo.sim import SimulationEngine

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
_SIM_CACHE: dict[str, dict] = {}
_SIM_CACHE_LOCK = threading.Lock()


def _parse_modes(params: dict) -> tuple[str, str, str, str, bool]:
    if not isinstance(params, dict):
        raise ValueError("Request payload must be a JSON object")

    law = str(params.get("law", "lqr")).lower()
    if law not in ("lqr", "smc", "glideslope"):
        raise ValueError(f"Unsupported guidance law: {law!r}")

    actuator_mode = str(params.get("actuator_mode", "pwpf")).lower()
    if actuator_mode not in ("continuous", "pwpf"):
        raise ValueError(f"Unsupported actuator_mode: {actuator_mode!r}")

    dof_mode = str(params.get("dof_mode", "6dof")).lower()
    if dof_mode not in ("3dof", "6dof"):
        raise ValueError(f"Unsupported dof_mode: {dof_mode!r}")

    nav_mode = str(params.get("nav_mode", "mekf15")).lower()
    if nav_mode not in ("ekf9", "mekf15"):
        raise ValueError(f"Unsupported nav_mode: {nav_mode!r}")

    raw_pil = params.get("pil_mode", False)
    if isinstance(raw_pil, bool):
        pil_mode = raw_pil
    elif isinstance(raw_pil, (int, float)):
        pil_mode = bool(raw_pil)
    elif isinstance(raw_pil, str):
        norm = raw_pil.strip().lower()
        if norm in ("1", "true", "yes"):
            pil_mode = True
        elif norm in ("0", "false", "no", ""):
            pil_mode = False
        else:
            raise ValueError(f"Unsupported pil_mode: {raw_pil!r}")
    else:
        raise ValueError(f"Unsupported pil_mode: {raw_pil!r}")

    return law, actuator_mode, dof_mode, nav_mode, pil_mode


# === 1. SIMULATION RUNNER & CACHE ===
def _build_sim(params: dict) -> dict:
    law, actuator_mode, dof_mode, nav_mode, pil_mode = _parse_modes(params)
    cache_params = dict(
        params,
        law=law,
        actuator_mode=actuator_mode,
        dof_mode=dof_mode,
        nav_mode=nav_mode,
        pil_mode=pil_mode,
    )
    cache_key = json.dumps(cache_params, sort_keys=True)
    if not pil_mode:
        with _SIM_CACHE_LOCK:
            if cache_key in _SIM_CACHE:
                return _SIM_CACHE[cache_key]

    rho0 = np.array(params.get("rho0", [14.4, -76.8, -6.4]), dtype=float)
    rho_dot0 = np.array(params.get("rho_dot0", [0.0, 0.05, 0.0]), dtype=float)
    if rho0.shape != (3,) or rho_dot0.shape != (3,):
        raise ValueError("rho0 and rho_dot0 must be 3-element vectors")

    cfg_kwargs: dict = {
        "dt_s": 0.025,                    # 40 Hz web step (exact multiple of 20 Hz LIDAR & guidance)
        "max_time_s": float(params.get("max_time_s", 480.0)),
        "seed": int(params.get("seed", 101)),
        "actuator_mode": actuator_mode,
        "dof_mode": dof_mode,
        "orbit": OrbitConfig(j2_enabled=bool(params.get("j2", False))),
        "target": TargetConfig(
            tumble_omega_rps=np.array([0.0, 0.0, math.radians(float(params.get("tumble_deg_s", 0.5)))]),
            residual_accel_mps2=np.array([0.0, float(params.get("target_accel_y", 0.0)), 0.0]),
        ),
        "sensor": SensorConfig(
            glare_dropout_prob=float(params.get("glare_prob", 0.05)),
            outlier_prob=float(params.get("outlier_prob", 0.02)),
        ),
        "ekf": EKFConfig(),
    }
    valid_cfg_fields = {f.name for f in dataclass_fields(SimConfig)}
    if "nav_mode" in valid_cfg_fields:
        cfg_kwargs["nav_mode"] = nav_mode
    if "pil_mode" in valid_cfg_fields:
        cfg_kwargs["pil_mode"] = pil_mode
    if "imu" in valid_cfg_fields:
        cfg_kwargs["imu"] = IMUConfig()
    if "mekf" in valid_cfg_fields:
        cfg_kwargs["mekf"] = MEKFConfig()
    cfg = SimConfig(**cfg_kwargs)

    n_orb = mean_motion(R_EARTH + cfg.orbit.altitude_m)
    guidance = {
        "lqr": LQRGuidance(n_orb, dt_guidance=1.0 / cfg.guidance_rate_hz),
        "smc": SlidingModeGuidance(n_orb),
        "glideslope": GlideSlopeGuidance(n_orb),
    }[law]

    res = SimulationEngine(cfg, guidance=guidance).run(
        rho0, rho_dot0, log_stride=5, stop_on_dock=True
    )

    n = len(res.t)
    idx = np.arange(0, n, max(1, n // 360)) if n > 0 else np.arange(0)
    if n > 0 and idx[-1] != n - 1:
        idx = np.append(idx, n - 1)

    rcs_raw = getattr(res, "rcs_state", None)
    q_raw = getattr(res, "q_chaser", None)
    att_raw = getattr(res, "attitude_err_deg", None)
    bore_raw = getattr(res, "boresight_deg", None)
    fov_raw = getattr(res, "fov_locked", None)
    rwsat_raw = getattr(res, "rw_saturation_pct", None)
    bg_raw = getattr(res, "gyro_bias_est", None)
    ba_raw = getattr(res, "accel_bias_est", None)
    sensor_raw = getattr(res, "active_sensor", None)
    pil_mean_raw = getattr(res, "pil_mean_latency_us", None)
    pil_max_raw = getattr(res, "pil_max_latency_us", None)

    fov_list = [bool(v) for v in fov_raw[idx]] if fov_raw is not None else [True for _ in range(len(idx))]

    valid_nis = res.nis[res.meas_accepted]
    out = {
        "law": law,
        "nav_mode": nav_mode,
        "dof_mode": dof_mode,
        "pil_mode": pil_mode,
        "summary": {
            "docked": bool(res.docked),
            "status": res.status,
            "nav_mode": nav_mode,
            "dof_mode": dof_mode,
            "pil_mode": pil_mode,
            "dock_time_s": round(float(res.dock_time_s), 2),
            "final_pos_err_m": round(float(res.final_pos_err_m), 4),
            "final_vel_err_mps": round(float(res.final_vel_err_mps), 4),
            "dv_total_mps": round(float(res.dv_used[-1]), 3),
            "mean_nis": round(float(np.mean(valid_nis)), 2) if valid_nis.size else None,
            "rejected_measurements": int(np.sum(res.meas_attempted & (~res.meas_accepted) & (~np.isnan(res.nis)))),
            "pulse_count": int(res.pulse_count),
            "pil_mean_latency_us": round(float(pil_mean_raw), 2) if (pil_mean_raw is not None and np.isfinite(pil_mean_raw)) else None,
            "pil_max_latency_us": round(float(pil_max_raw), 2) if (pil_max_raw is not None and np.isfinite(pil_max_raw)) else None,
        },
        "t": np.round(res.t[idx], 2).tolist(),
        "rho_true": np.round(res.rho_true[idx], 4).tolist(),
        "rho_dot_true": np.round(res.rho_dot_true[idx], 4).tolist(),
        "x_hat": np.round(res.x_hat[idx], 4).tolist(),
        "p_std": np.round(res.p_std[idx], 4).tolist(),
        "port_pos": np.round(res.port_pos[idx], 4).tolist(),
        "a_act": np.round(res.a_act[idx], 5).tolist(),
        "rcs_state": rcs_raw[idx].tolist() if rcs_raw is not None else [[0, 0, 0] for _ in range(len(idx))],
        "q_chaser": np.round(q_raw[idx], 5).tolist() if q_raw is not None else [[1.0, 0.0, 0.0, 0.0] for _ in range(len(idx))],
        "attitude_err_deg": np.round(att_raw[idx], 2).tolist() if att_raw is not None else [0.0 for _ in range(len(idx))],
        "boresight_deg": np.round(bore_raw[idx], 2).tolist() if bore_raw is not None else [0.0 for _ in range(len(idx))],
        "fov_locked": fov_list,
        "rw_saturation_pct": np.round(rwsat_raw[idx], 1).tolist() if rwsat_raw is not None else [0.0 for _ in range(len(idx))],
        "gyro_bias_est": np.round(bg_raw[idx], 8).tolist() if bg_raw is not None else [[0.0, 0.0, 0.0] for _ in range(len(idx))],
        "accel_bias_est": np.round(ba_raw[idx], 8).tolist() if ba_raw is not None else [[0.0, 0.0, 0.0] for _ in range(len(idx))],
        "active_sensor": [str(s) for s in sensor_raw[idx]] if sensor_raw is not None else ["MID_LIDAR" if fl else "COAST_IMU" for fl in fov_list],
        "dv_used": np.round(res.dv_used[idx], 4).tolist(),
        "nis": [None if (np.isnan(v) or not acc) else round(float(v), 3) for v, acc in zip(res.nis[idx], res.meas_accepted[idx])],
        "nis_outliers": [bool(att and (not acc) and (not np.isnan(v))) for att, acc, v in zip(res.meas_attempted[idx], res.meas_accepted[idx], res.nis[idx])],
    }
    if not pil_mode:
        with _SIM_CACHE_LOCK:
            if len(_SIM_CACHE) > 32:
                _SIM_CACHE.clear()
            _SIM_CACHE[cache_key] = out
    return out


# === 2. HTTP SERVER & JSON ENDPOINTS ===
class RPOHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        super().end_headers()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else ""
            params = json.loads(raw_body) if raw_body.strip() else {}
            if self.path == "/api/simulate":
                self._send_json(_build_sim(params))
            elif self.path == "/api/compare":
                _parse_modes(params)
                tasks = [dict(params, law=law) for law in ("lqr", "smc", "glideslope")]
                with ProcessPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(_build_sim, tasks))
                self._send_json({"runs": dict(zip(("lqr", "smc", "glideslope"), results))})
            else:
                self._send_json({"error": "Not found"}, status=404)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def log_message(self, format, *args):
        pass


def serve(host: str = "127.0.0.1", port: int = 8050) -> None:
    print(f"Orbital Latch running at http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), RPOHandler).serve_forever()


if __name__ == "__main__":
    serve()
