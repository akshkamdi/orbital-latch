"""Orbital Physics, LVLH Coordinate Frames, Clohessy-Wiltshire Model & Spacecraft Truth."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from rpo.config import G0, J2, MU_EARTH, R_EARTH

Dynamics = Callable[[float, NDArray, NDArray], NDArray]


def _cross3(a: NDArray, b: NDArray) -> NDArray:
    return np.array([
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ], dtype=float)


def _norm3(a: NDArray) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


# === 1. RK4 INTEGRATOR ===
def rk4_step(f: Dynamics, t: float, x: NDArray, u: NDArray, dt: float) -> NDArray:
    """4th-order Runge-Kutta step with Zero-Order Hold control u."""
    k1 = f(t, x, u)
    k2 = f(t + 0.5 * dt, x + 0.5 * dt * k1, u)
    k3 = f(t + 0.5 * dt, x + 0.5 * dt * k2, u)
    k4 = f(t + dt, x + dt * k3, u)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate(f: Dynamics, x0: NDArray, u: NDArray, t_final: float, dt: float) -> NDArray:
    """Propagate ODE from t=0 to t_final with constant u."""
    x = np.array(x0, dtype=float)
    t = 0.0
    n_full = int(math.floor(t_final / dt + 1e-12))
    for _ in range(n_full):
        x = rk4_step(f, t, x, u, dt)
        t += dt
    rem = t_final - n_full * dt
    if rem > 1e-12:
        x = rk4_step(f, t, x, u, rem)
    return x


# === 2. TWO-BODY + J2 ORBITAL DYNAMICS ===
def accel_two_body(r: NDArray, mu: float = MU_EARTH) -> NDArray:
    rn = _norm3(r)
    return (-mu / (rn * rn * rn)) * r


def accel_j2(r: NDArray, mu: float = MU_EARTH) -> NDArray:
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    r2 = x * x + y * y + z * z
    rn = math.sqrt(r2)
    k = -1.5 * J2 * mu * R_EARTH * R_EARTH / (r2 * r2 * rn)
    zr2 = 5.0 * z * z / r2
    return k * np.array([x * (1.0 - zr2), y * (1.0 - zr2), z * (3.0 - zr2)])


def spacecraft_eom(t: float, x: NDArray, u: NDArray, *, isp: float = 220.0,
                   mu: float = MU_EARTH, j2: bool = False) -> NDArray:
    """7-state ECI equations of motion: x = [r(3), v(3), mass]."""
    r, v, m = x[0:3], x[3:6], float(x[6])
    a = accel_two_body(r, mu) if mu != 0.0 else np.zeros(3)
    if j2:
        a = a + accel_j2(r, mu)
    thrust = _norm3(u)
    mdot = 0.0
    if thrust > 0.0:
        a = a + u / m
        mdot = -thrust / (isp * G0)
    return np.concatenate((v, a, [mdot]))


def circular_orbit_state(altitude: float, inc: float = 0.0, raan: float = 0.0,
                         arg_lat: float = 0.0, mu: float = MU_EARTH) -> tuple[NDArray, NDArray]:
    a = R_EARTH + altitude
    vc = math.sqrt(mu / a)
    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cu, su = math.cos(arg_lat), math.sin(arg_lat)
    r = a * np.array([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si])
    v = vc * np.array([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si])
    return r, v


def mean_motion(a: float, mu: float = MU_EARTH) -> float:
    return math.sqrt(mu / a ** 3)


def orbital_period(a: float, mu: float = MU_EARTH) -> float:
    return 2.0 * math.pi / mean_motion(a, mu)


def specific_energy(r: NDArray, v: NDArray, mu: float = MU_EARTH, j2: bool = False) -> float:
    rn = _norm3(r)
    U = mu / rn
    if j2:
        U -= mu / rn * J2 * (R_EARTH / rn) ** 2 * 0.5 * (3.0 * (r[2] / rn) ** 2 - 1.0)
    return 0.5 * float(v @ v) - U


# === 3. ECI <-> LVLH (HILL) FRAME TRANSFORMS ===
def eci_to_lvlh_dcm(r_t: NDArray, v_t: NDArray) -> NDArray:
    """Rows = R_hat (radial out), S_hat (along-track), H_hat (orbit normal)."""
    R = r_t / _norm3(r_t)
    h = _cross3(r_t, v_t)
    H = h / _norm3(h)
    S = _cross3(H, R)
    return np.vstack((R, S, H))


def eci_to_lvlh_relative(r_t: NDArray, v_t: NDArray, r_c: NDArray, v_c: NDArray
                         ) -> tuple[NDArray, NDArray]:
    C = eci_to_lvlh_dcm(r_t, v_t)
    w = _cross3(r_t, v_t) / float(r_t[0] * r_t[0] + r_t[1] * r_t[1] + r_t[2] * r_t[2])
    dr = r_c - r_t
    dv = v_c - v_t
    return C @ dr, C @ (dv - _cross3(w, dr))


def lvlh_to_eci_relative(r_t: NDArray, v_t: NDArray, rho: NDArray, rho_dot: NDArray
                         ) -> tuple[NDArray, NDArray]:
    C = eci_to_lvlh_dcm(r_t, v_t)
    w = _cross3(r_t, v_t) / float(r_t[0] * r_t[0] + r_t[1] * r_t[1] + r_t[2] * r_t[2])
    dr = C.T @ rho
    dv = C.T @ rho_dot + _cross3(w, dr)
    return r_t + dr, v_t + dv


# === 4. CLOHESSY-WILTSHIRE LINEAR MODEL ===
def cw_matrices(n: float) -> tuple[NDArray, NDArray]:
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3.0 * n * n
    A[5, 2] = -n * n
    A[3, 4] = 2.0 * n
    A[4, 3] = -2.0 * n
    B = np.zeros((6, 3))
    B[3:6, :] = np.eye(3)
    return A, B


def cw_stm(n: float, t: float) -> NDArray:
    nt = n * t
    s, c = math.sin(nt), math.cos(nt)
    return np.array([
        [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0],
        [6 * (s - nt), 1, 0, -2 * (1 - c) / n, (4 * s - 3 * nt) / n, 0],
        [0, 0, c, 0, 0, s / n],
        [3 * n * s, 0, 0, c, 2 * s, 0],
        [-6 * n * (1 - c), 0, 0, -2 * s, 4 * c - 3, 0],
        [0, 0, -n * s, 0, 0, c],
    ])


# === 5. SPACECRAFT TRUTH & TUMBLING DOCKING PORT ===
@dataclass
class Spacecraft:
    r: NDArray
    v: NDArray
    mass: float
    dry_mass: float
    isp: float = 220.0
    max_thrust: float = 22.0
    mu: float = MU_EARTH
    j2: bool = False
    t: float = 0.0
    total_dv: float = field(default=0.0, init=False)
    q_bi: NDArray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
    omega_b: NDArray = field(default_factory=lambda: np.zeros(3, dtype=float))
    h_rw: NDArray = field(default_factory=lambda: np.zeros(3, dtype=float))
    inertia_diag: tuple[float, float, float] = (2800.0, 4200.0, 4200.0)

    def _limit_thrust(self, thrust_eci: NDArray, dt: float) -> NDArray:
        T = np.asarray(thrust_eci, dtype=float)
        mag = _norm3(T)
        if mag == 0.0:
            return np.zeros(3)
        if mag > self.max_thrust:
            T = T * (self.max_thrust / mag)
            mag = self.max_thrust
        prop = self.mass - self.dry_mass
        fuel_needed = mag / (self.isp * G0) * dt
        if fuel_needed > prop:
            if prop <= 0.0:
                return np.zeros(3)
            T = T * (prop / fuel_needed)
        return T

    def step(self, thrust_eci: NDArray, dt: float) -> NDArray:
        """Fast inlined 7-state RK4 step (zero per-stage array allocations)."""
        T = self._limit_thrust(thrust_eci, dt)
        m0 = self.mass
        tx, ty, tz = float(T[0]), float(T[1]), float(T[2])
        t_mag = math.sqrt(tx * tx + ty * ty + tz * tz)
        mdot = -t_mag / (self.isp * G0) if t_mag > 0.0 else 0.0
        mu, j2 = self.mu, self.j2

        def deriv(rx, ry, rz, vx, vy, vz, m):
            if mu != 0.0:
                r2 = rx * rx + ry * ry + rz * rz
                rn = math.sqrt(r2)
                inv_r3 = -mu / (r2 * rn)
                ax, ay, az = inv_r3 * rx, inv_r3 * ry, inv_r3 * rz
                if j2:
                    k = -1.5 * J2 * mu * R_EARTH * R_EARTH / (r2 * r2 * rn)
                    zr2 = 5.0 * rz * rz / r2
                    ax += k * rx * (1.0 - zr2)
                    ay += k * ry * (1.0 - zr2)
                    az += k * rz * (3.0 - zr2)
            else:
                ax = ay = az = 0.0
            if t_mag > 0.0:
                inv_m = 1.0 / m
                ax += tx * inv_m
                ay += ty * inv_m
                az += tz * inv_m
            return vx, vy, vz, ax, ay, az, mdot

        rx, ry, rz = float(self.r[0]), float(self.r[1]), float(self.r[2])
        vx, vy, vz = float(self.v[0]), float(self.v[1]), float(self.v[2])
        h2 = 0.5 * dt
        k1 = deriv(rx, ry, rz, vx, vy, vz, m0)
        k2 = deriv(rx + h2 * k1[0], ry + h2 * k1[1], rz + h2 * k1[2],
                   vx + h2 * k1[3], vy + h2 * k1[4], vz + h2 * k1[5], m0 + h2 * k1[6])
        k3 = deriv(rx + h2 * k2[0], ry + h2 * k2[1], rz + h2 * k2[2],
                   vx + h2 * k2[3], vy + h2 * k2[4], vz + h2 * k2[5], m0 + h2 * k2[6])
        k4 = deriv(rx + dt * k3[0], ry + dt * k3[1], rz + dt * k3[2],
                   vx + dt * k3[3], vy + dt * k3[4], vz + dt * k3[5], m0 + dt * k3[6])

        d6 = dt / 6.0
        self.r = np.array([rx + d6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                           ry + d6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                           rz + d6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])])
        self.v = np.array([vx + d6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
                           vy + d6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]),
                           vz + d6 * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5])])
        self.mass = max(m0 + d6 * (k1[6] + 2 * k2[6] + 2 * k3[6] + k4[6]), self.dry_mass)
        if self.mass < m0:
            self.total_dv += self.isp * G0 * math.log(m0 / self.mass)
        self.t += dt
        return T

    def step_substeps(self, thrusts_eci: NDArray, dt_sub: float) -> NDArray:
        """Integrate sub-stepped discrete RCS pulses and return mean applied ECI force."""
        n_sub = len(thrusts_eci)
        f_acc = np.zeros(3, dtype=float)
        for k in range(n_sub):
            f_acc += self.step(thrusts_eci[k], dt_sub)
        return f_acc / max(1, n_sub)

    def step_attitude(self, tau_rw_b: NDArray, tau_ext_b: NDArray, dt: float,
                      gravity_gradient: bool = True) -> None:
        """RK4 integration of quaternion kinematics, Euler rigid-body dynamics & RW momentum."""
        J = np.array(self.inertia_diag, dtype=float)
        inv_J = 1.0 / J
        trw = np.asarray(tau_rw_b, dtype=float)
        text = np.asarray(tau_ext_b, dtype=float)

        def q_to_R_bi(q: NDArray) -> NDArray:
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            return np.array([
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ], dtype=float)

        r_eci = self.r
        rn = _norm3(r_eci)
        gg_coeff = (3.0 * self.mu / (rn ** 5)) if (gravity_gradient and self.mu != 0.0 and rn > 1e3) else 0.0

        def deriv(q: NDArray, w: NDArray, h: NDArray) -> tuple[NDArray, NDArray, NDArray]:
            qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
            dq = 0.5 * np.array([
                -qx * wx - qy * wy - qz * wz,
                qw * wx + qy * wz - qz * wy,
                qw * wy - qx * wz + qz * wx,
                qw * wz + qx * wy - qy * wx,
            ], dtype=float)
            tau_gg = np.zeros(3, dtype=float)
            if gg_coeff != 0.0:
                rb = q_to_R_bi(q).T @ r_eci
                tau_gg = gg_coeff * _cross3(rb, J * rb)
            H_tot = J * w + h
            dw = inv_J * (trw + text + tau_gg - _cross3(w, H_tot))
            dh = -trw
            return dq, dw, dh

        q0, w0, h0 = self.q_bi, self.omega_b, self.h_rw
        dq1, dw1, dh1 = deriv(q0, w0, h0)
        h2 = 0.5 * dt
        dq2, dw2, dh2 = deriv(q0 + h2 * dq1, w0 + h2 * dw1, h0 + h2 * dh1)
        dq3, dw3, dh3 = deriv(q0 + h2 * dq2, w0 + h2 * dw2, h0 + h2 * dh2)
        dq4, dw4, dh4 = deriv(q0 + dt * dq3, w0 + dt * dw3, h0 + dt * dh3)

        d6 = dt / 6.0
        q_new = q0 + d6 * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4)
        self.q_bi = q_new / max(float(np.linalg.norm(q_new)), 1e-15)
        self.omega_b = w0 + d6 * (dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4)
        self.h_rw = h0 + d6 * (dh1 + 2.0 * dh2 + 2.0 * dh3 + dh4)


@dataclass
class PortState:
    pos_lvlh: NDArray
    vel_lvlh: NDArray


class TargetMotionModel:
    """Computes rotating docking port kinematics (Rodrigues) and target residual accel."""

    def __init__(self, port_offset_body: NDArray, tumble_omega: NDArray,
                 residual_accel: NDArray | None = None) -> None:
        self.port_offset_body = np.asarray(port_offset_body, dtype=float)
        self.tumble_omega = np.asarray(tumble_omega, dtype=float)
        self.residual_accel = np.zeros(3) if residual_accel is None else np.asarray(residual_accel, dtype=float)

    def port_state(self, t: float) -> PortState:
        w = self.tumble_omega
        w_mag = _norm3(w)
        if w_mag < 1e-15 or t == 0.0:
            p = self.port_offset_body.copy()
        else:
            theta = w_mag * t
            u = w / w_mag
            c, s = math.cos(theta), math.sin(theta)
            v = self.port_offset_body
            dot = float(u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
            p = v * c + _cross3(u, v) * s + u * dot * (1.0 - c)
        return PortState(pos_lvlh=p, vel_lvlh=_cross3(w, p))

    def acceleration_lvlh(self, t: float) -> NDArray:
        return self.residual_accel.copy()
