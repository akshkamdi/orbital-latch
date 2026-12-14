"""Generate deterministic golden vectors from Python EKF9 for C++17 PIL verification."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpo.config import EKFConfig, OrbitConfig, R_EARTH
from rpo.navigation import EKF9, measurement_h
from rpo.physics import mean_motion

OUT_DIR = ROOT / "cpp" / "test" / "golden_vectors"


def _save_csv(path: Path, arr: np.ndarray) -> None:
    np.savetxt(path, arr, delimiter=",", fmt="%.17g")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dt = 0.05
    n_steps = 80
    n_orb = mean_motion(R_EARTH + OrbitConfig().altitude_m)
    cfg = EKFConfig()

    x0 = np.array([15.0, -80.0, -5.0, -0.05, 0.25, 0.02, 0.0005, -0.0002, 0.0001], dtype=float)
    P0 = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4])
    R = np.diag([0.05 ** 2, 0.002 ** 2, 0.002 ** 2])

    ekf = EKF9(n_orb, dt, x0, P0, cfg)

    _save_csv(OUT_DIR / "phi.csv", ekf.Phi)
    _save_csv(OUT_DIR / "bd.csv", ekf.Bd)
    _save_csv(OUT_DIR / "qd.csv", ekf.Qd)
    _save_csv(OUT_DIR / "x0.csv", x0.reshape(1, 9))
    _save_csv(OUT_DIR / "p0.csv", P0)
    _save_csv(OUT_DIR / "R.csv", R)

    rng = np.random.default_rng(42)
    rho_true = x0[0:3].copy() + np.array([0.4, -0.3, 0.15])
    vel_true = x0[3:6].copy()

    u_seq = np.zeros((n_steps, 3), dtype=float)
    z_seq = np.zeros((n_steps, 3), dtype=float)
    x_hat_seq = np.zeros((n_steps, 9), dtype=float)
    P_seq = np.zeros((n_steps, 81), dtype=float)
    nis_seq = np.zeros((n_steps, 2), dtype=float)  # [nis, accepted]

    for k in range(n_steps):
        u_k = np.array([
            0.004 * np.sin(0.15 * k),
            0.006 * np.cos(0.10 * k),
            -0.002 * np.sin(0.20 * k),
        ], dtype=float)
        rho_true = rho_true + vel_true * dt + 0.5 * u_k * (dt ** 2)
        vel_true = vel_true + u_k * dt

        z_k = measurement_h(rho_true) + rng.normal(0.0, [0.05, 0.002, 0.002])
        if k == 35:
            # Inject an intentional outlier to verify chi-square gating parity
            z_k[0] += 8.0

        ekf.predict(u_k)
        res = ekf.update(z_k, R)

        u_seq[k] = u_k
        z_seq[k] = z_k
        x_hat_seq[k] = ekf.x
        P_seq[k] = ekf.P.reshape(81)
        nis_seq[k] = [res.nis, 1.0 if res.accepted else 0.0]

    _save_csv(OUT_DIR / "u.csv", u_seq)
    _save_csv(OUT_DIR / "z.csv", z_seq)
    _save_csv(OUT_DIR / "x_hat.csv", x_hat_seq)
    _save_csv(OUT_DIR / "P.csv", P_seq)
    _save_csv(OUT_DIR / "nis.csv", nis_seq)

    print(f"Exported {n_steps} golden-vector steps to {OUT_DIR}")


if __name__ == "__main__":
    main()
