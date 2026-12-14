#pragma once
// Zero-heap-allocation 6-DOF quaternion utilities, desired docking attitude & RW controller.
// Compile with -DEIGEN_NO_MALLOC to verify zero dynamic allocations at runtime.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace rpo {

template <typename Scalar = double>
struct AttitudeConfig {
    Eigen::Matrix<Scalar, 3, 1> inertia_diag_kgm2{
        static_cast<Scalar>(2800.0),
        static_cast<Scalar>(4200.0),
        static_cast<Scalar>(4200.0),
    };
    Eigen::Matrix<Scalar, 3, 1> com_offset_body_m{
        static_cast<Scalar>(0.015),
        static_cast<Scalar>(-0.020),
        static_cast<Scalar>(0.010),
    };
    Scalar rw_max_torque_nm = static_cast<Scalar>(0.25);
    Scalar rw_max_momentum_nms = static_cast<Scalar>(25.0);
    Scalar kp = static_cast<Scalar>(180.0);
    Scalar kd = static_cast<Scalar>(1600.0);
    Scalar fov_half_angle_deg = static_cast<Scalar>(30.0);
    Scalar max_dock_att_err_deg = static_cast<Scalar>(4.0);
    Scalar max_dock_rate_deg_s = static_cast<Scalar>(0.5);
    Scalar dump_gain_nms = static_cast<Scalar>(0.8);
};

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 3, 3> skew(const Eigen::Matrix<Scalar, 3, 1>& v) {
    Eigen::Matrix<Scalar, 3, 3> S;
    S << Scalar(0), -v(2), v(1),
         v(2), Scalar(0), -v(0),
        -v(1), v(0), Scalar(0);
    return S;
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 4, 1> quat_norm(const Eigen::Matrix<Scalar, 4, 1>& q) {
    const Scalar n = q.norm();
    if (n < static_cast<Scalar>(1e-15)) {
        return Eigen::Matrix<Scalar, 4, 1>(Scalar(1), Scalar(0), Scalar(0), Scalar(0));
    }
    return q / n;
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 4, 1> quat_conj(const Eigen::Matrix<Scalar, 4, 1>& q) {
    return Eigen::Matrix<Scalar, 4, 1>(q(0), -q(1), -q(2), -q(3));
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 4, 1> quat_mul(
    const Eigen::Matrix<Scalar, 4, 1>& q1,
    const Eigen::Matrix<Scalar, 4, 1>& q2
) {
    const Scalar w1 = q1(0), x1 = q1(1), y1 = q1(2), z1 = q1(3);
    const Scalar w2 = q2(0), x2 = q2(1), y2 = q2(2), z2 = q2(3);
    return Eigen::Matrix<Scalar, 4, 1>(
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    );
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 3, 3> quat_to_dcm(const Eigen::Matrix<Scalar, 4, 1>& q) {
    const Scalar w = q(0), x = q(1), y = q(2), z = q(3);
    Eigen::Matrix<Scalar, 3, 3> R;
    R(0, 0) = Scalar(1) - Scalar(2) * (y * y + z * z);
    R(0, 1) = Scalar(2) * (x * y - w * z);
    R(0, 2) = Scalar(2) * (x * z + w * y);
    R(1, 0) = Scalar(2) * (x * y + w * z);
    R(1, 1) = Scalar(1) - Scalar(2) * (x * x + z * z);
    R(1, 2) = Scalar(2) * (y * z - w * x);
    R(2, 0) = Scalar(2) * (x * z - w * y);
    R(2, 1) = Scalar(2) * (y * z + w * x);
    R(2, 2) = Scalar(1) - Scalar(2) * (x * x + y * y);
    return R;
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 4, 1> dcm_to_quat(const Eigen::Matrix<Scalar, 3, 3>& R) {
    const Scalar tr = R(0, 0) + R(1, 1) + R(2, 2);
    Eigen::Matrix<Scalar, 4, 1> q;
    if (tr > Scalar(0)) {
        const Scalar s = Scalar(2) * std::sqrt(tr + Scalar(1));
        q << static_cast<Scalar>(0.25) * s,
             (R(2, 1) - R(1, 2)) / s,
             (R(0, 2) - R(2, 0)) / s,
             (R(1, 0) - R(0, 1)) / s;
    } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
        const Scalar s = Scalar(2) * std::sqrt(Scalar(1) + R(0, 0) - R(1, 1) - R(2, 2));
        q << (R(2, 1) - R(1, 2)) / s,
             static_cast<Scalar>(0.25) * s,
             (R(0, 1) + R(1, 0)) / s,
             (R(0, 2) + R(2, 0)) / s;
    } else if (R(1, 1) > R(2, 2)) {
        const Scalar s = Scalar(2) * std::sqrt(Scalar(1) + R(1, 1) - R(0, 0) - R(2, 2));
        q << (R(0, 2) - R(2, 0)) / s,
             (R(0, 1) + R(1, 0)) / s,
             static_cast<Scalar>(0.25) * s,
             (R(1, 2) + R(2, 1)) / s;
    } else {
        const Scalar s = Scalar(2) * std::sqrt(Scalar(1) + R(2, 2) - R(0, 0) - R(1, 1));
        q << (R(1, 0) - R(0, 1)) / s,
             (R(0, 2) + R(2, 0)) / s,
             (R(1, 2) + R(2, 1)) / s,
             static_cast<Scalar>(0.25) * s;
    }
    return quat_norm(q);
}

template <typename Scalar = double>
inline Eigen::Matrix<Scalar, 4, 1> axis_angle_to_quat(
    const Eigen::Matrix<Scalar, 3, 1>& axis,
    Scalar angle_rad
) {
    const Scalar n = axis.norm();
    if (n < static_cast<Scalar>(1e-12) || std::abs(angle_rad) < static_cast<Scalar>(1e-15)) {
        return Eigen::Matrix<Scalar, 4, 1>(Scalar(1), Scalar(0), Scalar(0), Scalar(0));
    }
    const Scalar half = static_cast<Scalar>(0.5) * angle_rad;
    const Scalar s = std::sin(half);
    const Eigen::Matrix<Scalar, 3, 1> u = axis / n;
    return Eigen::Matrix<Scalar, 4, 1>(std::cos(half), s * u(0), s * u(1), s * u(2));
}

template <typename Scalar = double>
inline Scalar quat_angle_err_deg(
    const Eigen::Matrix<Scalar, 4, 1>& q_a,
    const Eigen::Matrix<Scalar, 4, 1>& q_b
) {
    constexpr Scalar kRadToDeg = static_cast<Scalar>(180.0 / 3.14159265358979323846);
    const Scalar dot = std::min(Scalar(1), std::abs(quat_norm(q_a).dot(quat_norm(q_b))));
    return Scalar(2) * std::acos(dot) * kRadToDeg;
}

template <typename Scalar = double>
struct DesiredAttitudeResult {
    Eigen::Matrix<Scalar, 4, 1> q_des_bi;
    Eigen::Matrix<Scalar, 4, 1> q_des_bl;
    Eigen::Matrix<Scalar, 3, 1> omega_des_b;
};

template <typename Scalar = double>
inline DesiredAttitudeResult<Scalar> desired_docking_attitude(
    const Eigen::Matrix<Scalar, 3, 1>& rho_hat_lvlh,
    const Eigen::Matrix<Scalar, 3, 1>& port_pos_lvlh,
    const Eigen::Matrix<Scalar, 3, 1>& tumble_omega_lvlh,
    const Eigen::Matrix<Scalar, 3, 3>& C_lvlh_from_eci,
    Scalar n_orb
) {
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;

    const Vec3 los = port_pos_lvlh - rho_hat_lvlh;
    const Scalar dist = los.norm();
    const Scalar p_norm = port_pos_lvlh.norm();
    const Vec3 port_inward = (p_norm > static_cast<Scalar>(1e-6))
        ? (-port_pos_lvlh / p_norm)
        : Vec3(Scalar(0), Scalar(1), Scalar(0));

    Vec3 x_b_l;
    if (dist > Scalar(5)) {
        x_b_l = los / dist;
    } else if (dist > Scalar(1)) {
        const Scalar alpha = (dist - Scalar(1)) / Scalar(4);
        const Vec3 los_u = los / dist;
        const Vec3 vec = alpha * los_u + (Scalar(1) - alpha) * port_inward;
        x_b_l = vec / std::max(vec.norm(), static_cast<Scalar>(1e-9));
    } else {
        x_b_l = port_inward;
    }

    // Smooth singularity avoidance when LOS nears +/-X_L (nadir/zenith)
    const Vec3 z_nadir(Scalar(-1), Scalar(0), Scalar(0));
    const Scalar dot_x = std::abs(x_b_l.dot(z_nadir));
    const Scalar w_sing = std::max(
        Scalar(0),
        std::min(Scalar(1), (dot_x - static_cast<Scalar>(0.80)) / static_cast<Scalar>(0.16))
    );
    Vec3 z_ref_l = (Scalar(1) - w_sing) * z_nadir
                 + w_sing * Vec3(Scalar(0), Scalar(0), Scalar(-1));
    z_ref_l /= std::max(z_ref_l.norm(), static_cast<Scalar>(1e-9));

    // Blend smoothly into target port roll frame inside 15 m when target tumbles
    const Scalar blend = std::max(
        Scalar(0),
        std::min(Scalar(1), (Scalar(15) - dist) / Scalar(10))
    );
    const Vec3 w_t = tumble_omega_lvlh;
    const Scalar w_t_norm = w_t.norm();
    Scalar s_perp = Scalar(1);
    if (w_t_norm > static_cast<Scalar>(1e-6) && blend > Scalar(0)) {
        Vec3 u_w = w_t / w_t_norm;
        if (std::abs(u_w(2)) >= static_cast<Scalar>(0.5) && u_w(2) < Scalar(0)) {
            u_w = -u_w;
        }
        const Vec3 z_port_raw = x_b_l.cross(-u_w);
        const Scalar zp_norm = z_port_raw.norm();
        const Scalar port_perp_norm = port_inward.cross(u_w).norm();
        s_perp = std::max(
            Scalar(0),
            std::min(Scalar(1), (std::min(zp_norm, port_perp_norm) - static_cast<Scalar>(0.05)) / static_cast<Scalar>(0.15))
        );
        if (zp_norm > static_cast<Scalar>(1e-4) && s_perp > Scalar(0)) {
            const Vec3 z1 = z_port_raw / zp_norm;
            const Vec3 z0_raw = z_ref_l - z_ref_l.dot(x_b_l) * x_b_l;
            const Scalar z0_norm = z0_raw.norm();
            if (z0_norm > static_cast<Scalar>(1e-9)) {
                const Vec3 z0 = z0_raw / z0_norm;
                const Scalar phi = std::atan2(x_b_l.dot(z0.cross(z1)), z0.dot(z1));
                const Scalar angle = blend * s_perp * phi;
                z_ref_l = std::cos(angle) * z0 + std::sin(angle) * x_b_l.cross(z0);
            }
        }
    }

    Vec3 y_b_l = z_ref_l.cross(x_b_l);
    const Scalar y_norm = y_b_l.norm();
    if (y_norm < static_cast<Scalar>(1e-9)) {
        y_b_l = Vec3(Scalar(0), Scalar(0), Scalar(-1));
    } else {
        y_b_l /= y_norm;
    }
    const Vec3 z_b_l = x_b_l.cross(y_b_l);

    Mat3 R_l_from_b;
    R_l_from_b.col(0) = x_b_l;
    R_l_from_b.col(1) = y_b_l;
    R_l_from_b.col(2) = z_b_l;

    DesiredAttitudeResult<Scalar> out;
    out.q_des_bl = dcm_to_quat(R_l_from_b);
    const Mat3 R_i_from_b = C_lvlh_from_eci.transpose() * R_l_from_b;
    out.q_des_bi = dcm_to_quat(R_i_from_b);

    const Vec3 w_t_eff = (w_t_norm > static_cast<Scalar>(1e-6)) ? (s_perp * w_t) : w_t;
    const Vec3 omega_l = Vec3(Scalar(0), Scalar(0), n_orb) + blend * w_t_eff;
    out.omega_des_b = R_l_from_b.transpose() * omega_l;
    return out;
}

template <typename Scalar = double>
struct RWCommandResult {
    Eigen::Matrix<Scalar, 3, 1> tau_rw;
    Eigen::Matrix<Scalar, 3, 1> tau_dump;
    Scalar rw_saturation_pct;
};

template <typename Scalar = double>
class ReactionWheelController {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec4 = Eigen::Matrix<Scalar, 4, 1>;

    AttitudeConfig<Scalar> cfg;

    ReactionWheelController() = default;
    explicit ReactionWheelController(const AttitudeConfig<Scalar>& config) : cfg(config) {}

    RWCommandResult<Scalar> command(
        const Vec4& q_bi,
        const Vec3& omega_b,
        const Vec3& h_rw,
        const Vec4& q_des_bi,
        const Vec3& omega_des_b
    ) const {
        constexpr Scalar kRadToDeg = static_cast<Scalar>(180.0 / 3.14159265358979323846);
        const Vec4 q_e = quat_mul(quat_conj(q_des_bi), q_bi);
        const Scalar sgn = (q_e(0) >= Scalar(0)) ? Scalar(1) : Scalar(-1);
        const Vec3 Jw_plus_h = cfg.inertia_diag_kgm2.cwiseProduct(omega_b) + h_rw;
        const Vec3 gyro = omega_b.cross(Jw_plus_h);
        const Vec3 tau_cmd = -cfg.kp * sgn * q_e.template tail<3>()
                           - cfg.kd * (omega_b - omega_des_b)
                           + gyro;

        Vec3 tau_rw;
        for (int i = 0; i < 3; ++i) {
            tau_rw(i) = std::max(-cfg.rw_max_torque_nm, std::min(cfg.rw_max_torque_nm, tau_cmd(i)));
        }
        Vec3 tau_dump = Vec3::Zero();
        const Scalar h_max = cfg.rw_max_momentum_nms;

        const Scalar q_e0_abs = std::min(Scalar(1), std::abs(q_e(0)));
        const Scalar att_err_deg = Scalar(2) * std::acos(q_e0_abs) * kRadToDeg;
        if (att_err_deg > Scalar(3)) {
            for (int i = 0; i < 3; ++i) {
                const Scalar diff = tau_cmd(i) - tau_rw(i);
                tau_dump(i) += std::max(Scalar(-6), std::min(Scalar(6), diff));
            }
        }

        for (int i = 0; i < 3; ++i) {
            if ((h_rw(i) >= h_max && tau_rw(i) < Scalar(0)) ||
                (h_rw(i) <= -h_max && tau_rw(i) > Scalar(0))) {
                tau_rw(i) = Scalar(0);
            }
            if (std::abs(h_rw(i)) > static_cast<Scalar>(0.85) * h_max) {
                tau_dump(i) += -cfg.dump_gain_nms * (h_rw(i) / h_max);
            }
        }

        const Scalar max_abs_h = h_rw.cwiseAbs().maxCoeff();
        const Scalar sat_pct = Scalar(100) * max_abs_h / std::max(h_max, static_cast<Scalar>(1e-9));
        return {tau_rw, tau_dump, std::min(Scalar(100), sat_pct)};
    }
};

}  // namespace rpo
