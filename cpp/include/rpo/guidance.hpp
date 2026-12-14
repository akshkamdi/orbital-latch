#pragma once
// Zero-heap-allocation guidance laws & RCS actuators (1st-order + 400 Hz PWPF) for embedded PIL.
// Compile with -DEIGEN_NO_MALLOC to verify zero dynamic allocations at runtime.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace rpo {

template <typename Scalar = double>
struct PortState {
    Eigen::Matrix<Scalar, 3, 1> pos_lvlh = Eigen::Matrix<Scalar, 3, 1>::Zero();
    Eigen::Matrix<Scalar, 3, 1> vel_lvlh = Eigen::Matrix<Scalar, 3, 1>::Zero();
};

template <typename Scalar = double>
class ThrusterActuator {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    Scalar tau_s = static_cast<Scalar>(0.04);
    Scalar max_accel = static_cast<Scalar>(0.044);
    Vec3 a_actual = Vec3::Zero();

    void reset() {
        a_actual.setZero();
    }

    Vec3 step(const Vec3& a_cmd, Scalar dt) {
        Vec3 cmd = a_cmd;
        const Scalar norm = cmd.norm();
        if (norm > max_accel && norm > Scalar(0)) {
            cmd *= (max_accel / norm);
        }
        if (tau_s <= static_cast<Scalar>(1e-9)) {
            a_actual = cmd;
        } else {
            const Scalar alpha = std::exp(-dt / tau_s);
            a_actual = alpha * a_actual + (Scalar(1) - alpha) * cmd;
        }
        const Scalar out_norm = a_actual.norm();
        if (out_norm > max_accel && out_norm > Scalar(0)) {
            a_actual *= (max_accel / out_norm);
        }
        return a_actual;
    }
};

template <typename Scalar = double>
struct PWPFConfig {
    Scalar km = static_cast<Scalar>(3.0);
    Scalar tau_m_s = static_cast<Scalar>(0.25);
    Scalar u_on = static_cast<Scalar>(0.09);
    Scalar u_off = static_cast<Scalar>(0.03);
    Scalar min_impulse_bit_s = static_cast<Scalar>(0.020);
    Scalar valve_delay_s = static_cast<Scalar>(0.015);
    Scalar substep_dt_s = static_cast<Scalar>(0.0025);
    Scalar accel_noise_std_mps2 = static_cast<Scalar>(2e-4);
};

template <typename Scalar = double>
struct PWPFStepResult {
    static constexpr int kMaxSubsteps = 32;
    Scalar f_substeps[kMaxSubsteps][3] = {};
    int n_sub = 0;
    Eigen::Matrix<Scalar, 3, 1> f_avg = Eigen::Matrix<Scalar, 3, 1>::Zero();
    Eigen::Matrix<Scalar, 3, 1> a_achieved = Eigen::Matrix<Scalar, 3, 1>::Zero();
    Eigen::Matrix<int, 3, 1> rcs_state = Eigen::Matrix<int, 3, 1>::Zero();
    int pulse_count = 0;
};

template <typename Scalar = double>
class PWPFActuator {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec3i = Eigen::Matrix<int, 3, 1>;

    PWPFConfig<Scalar> cfg;
    Scalar max_thrust_n = static_cast<Scalar>(22.0);
    Vec3 f_filter = Vec3::Zero();
    Vec3i state = Vec3i::Zero();
    Vec3 on_timer = Vec3::Zero();
    Vec3 f_valve = Vec3::Zero();
    int pulse_count = 0;

    PWPFActuator() = default;
    PWPFActuator(const PWPFConfig<Scalar>& config, Scalar max_thrust)
        : cfg(config), max_thrust_n(max_thrust) {}

    void reset() {
        f_filter.setZero();
        state.setZero();
        on_timer.setZero();
        f_valve.setZero();
        pulse_count = 0;
    }

    PWPFStepResult<Scalar> step_substepped(const Vec3& a_cmd, Scalar mass_kg, Scalar dt) {
        PWPFStepResult<Scalar> res;
        const int raw_n = std::max(1, static_cast<int>(std::llround(dt / cfg.substep_dt_s)));
        const int n_sub = std::min(raw_n, PWPFStepResult<Scalar>::kMaxSubsteps);
        const Scalar dt_sub = dt / static_cast<Scalar>(n_sub);
        const Scalar safe_mass = std::max(mass_kg, Scalar(1));
        const Scalar a_max = std::max(max_thrust_n / safe_mass, static_cast<Scalar>(1e-9));

        Vec3 u_in;
        for (int i = 0; i < 3; ++i) {
            u_in(i) = std::max(Scalar(-1), std::min(Scalar(1), a_cmd(i) / a_max));
        }

        const Scalar alpha_m = (cfg.tau_m_s > static_cast<Scalar>(1e-9))
            ? std::exp(-dt_sub / cfg.tau_m_s)
            : Scalar(0);
        const Scalar alpha_v = (cfg.valve_delay_s > static_cast<Scalar>(1e-9))
            ? std::exp(-dt_sub / cfg.valve_delay_s)
            : Scalar(0);

        Vec3 f_sum = Vec3::Zero();
        res.n_sub = n_sub;
        for (int k = 0; k < n_sub; ++k) {
            for (int i = 0; i < 3; ++i) {
                const Scalar err = u_in(i) - static_cast<Scalar>(state(i));
                f_filter(i) = alpha_m * f_filter(i) + (Scalar(1) - alpha_m) * (cfg.km * err);

                const int s = state(i);
                const Scalar f_val = f_filter(i);
                if (s == 0) {
                    if (f_val >= cfg.u_on) {
                        state(i) = 1;
                        on_timer(i) = dt_sub;
                        ++pulse_count;
                    } else if (f_val <= -cfg.u_on) {
                        state(i) = -1;
                        on_timer(i) = dt_sub;
                        ++pulse_count;
                    }
                } else {
                    if (on_timer(i) + static_cast<Scalar>(1e-12) >= cfg.min_impulse_bit_s &&
                        ((s > 0 && f_val <= cfg.u_off) || (s < 0 && f_val >= -cfg.u_off))) {
                        state(i) = 0;
                        on_timer(i) = Scalar(0);
                    } else {
                        on_timer(i) += dt_sub;
                    }
                }

                const Scalar f_target = static_cast<Scalar>(state(i)) * max_thrust_n;
                f_valve(i) = alpha_v * f_valve(i) + (Scalar(1) - alpha_v) * f_target;
                res.f_substeps[k][i] = f_valve(i);
                f_sum(i) += f_valve(i);
            }
        }

        res.f_avg = f_sum / static_cast<Scalar>(n_sub);
        res.a_achieved = res.f_avg / safe_mass;
        res.rcs_state = state;
        res.pulse_count = pulse_count;
        return res;
    }
};

template <typename Scalar = double>
struct CorridorTarget {
    Eigen::Matrix<Scalar, 3, 1> p_tgt;
    Eigen::Matrix<Scalar, 3, 1> v_tgt;
    Eigen::Matrix<Scalar, 3, 1> a_tgt;
};

template <typename Scalar = double>
inline CorridorTarget<Scalar> corridor_target(
    const Eigen::Matrix<Scalar, 3, 1>& rho_hat,
    const PortState<Scalar>& port
) {
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    const Vec3& p = port.pos_lvlh;
    const Vec3& v = port.vel_lvlh;
    const Scalar p_norm = p.norm();
    if (p_norm < static_cast<Scalar>(1e-6)) {
        return {p, v, Vec3::Zero()};
    }

    const Vec3 u_axis = p / p_norm;
    const Scalar p_norm2 = p_norm * p_norm;
    const Scalar wx = (p(1) * v(2) - p(2) * v(1)) / p_norm2;
    const Scalar wy = (p(2) * v(0) - p(0) * v(2)) / p_norm2;
    const Scalar wz = (p(0) * v(1) - p(1) * v(0)) / p_norm2;

    auto rot_kin = [&](const Vec3& pos, Vec3& vel, Vec3& acc) {
        vel = Vec3(wy * pos(2) - wz * pos(1), wz * pos(0) - wx * pos(2), wx * pos(1) - wy * pos(0));
        acc = Vec3(wy * vel(2) - wz * vel(1), wz * vel(0) - wx * vel(2), wx * vel(1) - wy * vel(0));
    };

    const Vec3 dr = rho_hat - p;
    const Scalar axial = dr.dot(u_axis);
    const Vec3 lat_vec = dr - axial * u_axis;
    const Scalar lat = lat_vec.norm();

    // Keep-out guard: if behind the ISS port plane, fly around outside 8 m radius
    if (axial < static_cast<Scalar>(0.5) && (axial < static_cast<Scalar>(-0.2) || lat > static_cast<Scalar>(0.6))) {
        const Scalar r_mag = rho_hat.norm();
        if (r_mag > static_cast<Scalar>(1e-3) && r_mag < static_cast<Scalar>(8.5)) {
            const Vec3 dir_out = (rho_hat / r_mag) * Scalar(6) + u_axis * Scalar(6);
            const Scalar d_norm = dir_out.norm();
            return {(dir_out / d_norm) * Scalar(9), Vec3::Zero(), Vec3::Zero()};
        }
    }

    // Final straight-in capture: actively center lat -> 0 while gliding down the IDA axis
    if (axial >= Scalar(0) && axial < Scalar(10) && lat < static_cast<Scalar>(0.35)) {
        const Scalar hold = std::max(Scalar(0), std::min(Scalar(3), Scalar(3) * (lat - static_cast<Scalar>(0.05))));
        const Vec3 p_tgt = p + hold * u_axis;
        Vec3 v_tgt, a_tgt;
        rot_kin(p_tgt, v_tgt, a_tgt);
        v_tgt -= static_cast<Scalar>(0.25) * lat_vec;
        if (axial > Scalar(0) && lat < static_cast<Scalar>(0.12)) {
            v_tgt -= static_cast<Scalar>(0.045) * (Scalar(1) - lat / static_cast<Scalar>(0.12)) * u_axis;
        }
        return {p_tgt, v_tgt, a_tgt};
    }

    const Scalar standoff = (axial > Scalar(0))
        ? std::min(Scalar(10), static_cast<Scalar>(3.5) * std::max(Scalar(0), lat - static_cast<Scalar>(0.05)))
        : Scalar(10);
    if (standoff > static_cast<Scalar>(0.15)) {
        const Vec3 p_tgt = p + standoff * u_axis;
        Vec3 v_tgt, a_tgt;
        rot_kin(p_tgt, v_tgt, a_tgt);
        return {p_tgt, v_tgt, a_tgt};
    }
    Vec3 v_port, a_port;
    rot_kin(p, v_port, a_port);
    return {p, v_port, a_port};
}

template <typename Scalar = double>
class LQRGuidance {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec6 = Eigen::Matrix<Scalar, 6, 1>;
    using Vec9 = Eigen::Matrix<Scalar, 9, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
    using Mat36 = Eigen::Matrix<Scalar, 3, 6>;

    Mat36 K = Mat36::Zero();
    Mat3 A21 = Mat3::Zero();
    Mat3 A22 = Mat3::Zero();

    void init_cw(Scalar n) {
        A21.setZero();
        A21(0, 0) = Scalar(3) * n * n;
        A21(2, 2) = -n * n;
        A22.setZero();
        A22(0, 1) = Scalar(2) * n;
        A22(1, 0) = -Scalar(2) * n;
    }

    void set_gain(const Mat36& k_gain) {
        K = k_gain;
    }

    Vec3 command(const Vec9& x_hat, const PortState<Scalar>& port) const {
        Vec6 err;
        err.template head<3>() = x_hat.template head<3>() - port.pos_lvlh;
        err.template tail<3>() = x_hat.template segment<3>(3) - port.vel_lvlh;
        const Vec3 a_cw_port = A21 * port.pos_lvlh + A22 * port.vel_lvlh;
        return -K * err + x_hat.template tail<3>() - a_cw_port;
    }

    Vec3 command_corridor(const Vec9& x_hat, const PortState<Scalar>& port) const {
        const auto tgt = corridor_target(Vec3(x_hat.template head<3>()), port);
        Vec6 err;
        err.template head<3>() = x_hat.template head<3>() - tgt.p_tgt;
        err.template tail<3>() = x_hat.template segment<3>(3) - tgt.v_tgt;
        const Vec3 a_cw_port = A21 * tgt.p_tgt + A22 * tgt.v_tgt;
        return -K * err + x_hat.template tail<3>() + tgt.a_tgt - a_cw_port;
    }
};

template <typename Scalar = double>
class SlidingModeGuidance {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec9 = Eigen::Matrix<Scalar, 9, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;

    Mat3 A21 = Mat3::Zero();
    Mat3 A22 = Mat3::Zero();
    Scalar lam = static_cast<Scalar>(0.04);
    Scalar k_switch = static_cast<Scalar>(0.03);
    Scalar phi_bl = static_cast<Scalar>(0.04);

    void init_cw(Scalar n) {
        A21.setZero();
        A21(0, 0) = Scalar(3) * n * n;
        A21(2, 2) = -n * n;
        A22.setZero();
        A22(0, 1) = Scalar(2) * n;
        A22(1, 0) = -Scalar(2) * n;
    }

    Vec3 command(const Vec9& x_hat, const PortState<Scalar>& port) const {
        const Vec3 rho = x_hat.template head<3>();
        const Vec3 vel = x_hat.template segment<3>(3);
        const auto tgt = corridor_target(rho, port);
        const Vec3 e_p = rho - tgt.p_tgt;
        const Vec3 e_v = vel - tgt.v_tgt;
        const Vec3 s = e_v + lam * e_p;
        const Vec3 a_cw = A21 * rho + A22 * vel;
        Vec3 sw;
        for (int i = 0; i < 3; ++i) {
            sw(i) = k_switch * std::tanh(s(i) / phi_bl);
        }
        return -a_cw + x_hat.template tail<3>() + tgt.a_tgt - lam * e_v - sw;
    }
};

template <typename Scalar = double>
class GlideSlopeGuidance {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec9 = Eigen::Matrix<Scalar, 9, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;

    Mat3 A21 = Mat3::Zero();
    Mat3 A22 = Mat3::Zero();
    Scalar slope_a = static_cast<Scalar>(0.012);
    Scalar v_min = static_cast<Scalar>(0.02);
    Scalar k_v = static_cast<Scalar>(0.15);
    Scalar r_term = static_cast<Scalar>(2.0);
    Scalar kp_term = static_cast<Scalar>(0.025);
    Scalar kd_term = static_cast<Scalar>(0.25);

    void init_cw(Scalar n) {
        A21.setZero();
        A21(0, 0) = Scalar(3) * n * n;
        A21(2, 2) = -n * n;
        A22.setZero();
        A22(0, 1) = Scalar(2) * n;
        A22(1, 0) = -Scalar(2) * n;
    }

    Vec3 command(const Vec9& x_hat, const PortState<Scalar>& port) const {
        const Vec3 rho = x_hat.template head<3>();
        const Vec3 vel = x_hat.template segment<3>(3);
        const auto tgt = corridor_target(rho, port);
        const Vec3 e_p = rho - tgt.p_tgt;
        const Vec3 e_v = vel - tgt.v_tgt;
        const Scalar r = e_p.norm();
        const Vec3 a_cw = A21 * rho + A22 * vel;
        Vec3 a_fb;
        if (r <= r_term) {
            a_fb = -kp_term * e_p - kd_term * e_v;
        } else {
            const Vec3 v_des = -((slope_a * r + v_min) / r) * e_p + tgt.v_tgt;
            a_fb = k_v * (v_des - vel);
        }
        return a_fb - a_cw + x_hat.template tail<3>() + tgt.a_tgt;
    }
};

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 3, 1> fdir_safe_hold_command(
    const Eigen::Matrix<Scalar, 9, 1>& x_hat,
    Scalar n_orb,
    Scalar standoff_m = static_cast<Scalar>(30.0)
) {
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    const Vec3 pos = x_hat.template head<3>();
    const Vec3 vel = x_hat.template segment<3>(3);
    const Scalar r = pos.norm();
    const Vec3 u_away = (r > static_cast<Scalar>(1e-6))
        ? (pos / r)
        : Vec3(Scalar(0), Scalar(-1), Scalar(0));
    const Vec3 a_cw(
        Scalar(3) * n_orb * n_orb * pos(0) + Scalar(2) * n_orb * vel(1),
        -Scalar(2) * n_orb * vel(0),
        -n_orb * n_orb * pos(2)
    );
    Vec3 a_cmd;
    if (r < standoff_m) {
        const Vec3 v_des = static_cast<Scalar>(0.10) * u_away;
        a_cmd = -static_cast<Scalar>(0.35) * (vel - v_des) - a_cw;
    } else {
        const Vec3 p_hold = standoff_m * u_away;
        a_cmd = -static_cast<Scalar>(0.02) * (pos - p_hold) - static_cast<Scalar>(0.25) * vel - a_cw;
    }
    for (int i = 0; i < 3; ++i) {
        a_cmd(i) = std::max(static_cast<Scalar>(-0.08), std::min(static_cast<Scalar>(0.08), a_cmd(i)));
    }
    return a_cmd;
}

}  // namespace rpo
