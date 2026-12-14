#pragma once
// Zero-heap-allocation 15-state Multiplicative EKF (MEKF15) for embedded PIL.
// Error state: dx = [d_rho(3), d_v(3), d_theta(3), d_bg(3), d_ba(3)].
// Nominal q_hat = q_bl (scalar-first Body-to-LVLH, R_{L <- B} = quat_to_dcm(q_hat)).
// Compile with -DEIGEN_NO_MALLOC to verify zero dynamic allocations at runtime.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

#include "rpo/attitude.hpp"
#include "rpo/ekf9.hpp"

namespace rpo {

template <typename Scalar = double>
struct IMUConfig {
    int rate_hz = 100;
    Scalar gyro_noise_std_rads = static_cast<Scalar>(1e-4);
    Scalar gyro_bias_rw_std = static_cast<Scalar>(1e-6);
    Scalar gyro_bias_tau_s = static_cast<Scalar>(3600.0);
    Scalar gyro_init_bias_std_rads = static_cast<Scalar>(1e-4);
    Scalar accel_noise_std_mps2 = static_cast<Scalar>(5e-4);
    Scalar accel_bias_rw_std = static_cast<Scalar>(5e-6);
    Scalar accel_bias_tau_s = static_cast<Scalar>(3600.0);
    Scalar accel_init_bias_std_mps2 = static_cast<Scalar>(5e-4);
};

template <typename Scalar = double>
struct MEKFConfig {
    static constexpr Scalar kDegToRad = static_cast<Scalar>(3.14159265358979323846 / 180.0);

    Scalar init_pos_std_m = static_cast<Scalar>(0.5);
    Scalar init_vel_std_mps = static_cast<Scalar>(0.03);
    Scalar init_att_std_rad = static_cast<Scalar>(1.0) * kDegToRad;
    Scalar init_bg_std_rads = static_cast<Scalar>(1e-4);
    Scalar init_ba_std_mps2 = static_cast<Scalar>(5e-4);
    Scalar q_pos_floor = static_cast<Scalar>(1e-8);
    Scalar q_vel_floor = static_cast<Scalar>(1e-5);
    Scalar chi2_gate_3dof = static_cast<Scalar>(14.156);
    Scalar chi2_gate_6dof = static_cast<Scalar>(22.458);
    bool gating_enabled = true;
    Scalar far_gps_range_m = static_cast<Scalar>(200.0);
    Scalar close_vbs_range_m = static_cast<Scalar>(20.0);
    int gps_rate_hz = 10;
    Scalar gps_pos_std_m = static_cast<Scalar>(1.5);
    Scalar vbs_pos_std_m = static_cast<Scalar>(0.02);
    Scalar vbs_att_std_rad = static_cast<Scalar>(0.25) * kDegToRad;
    Scalar vbs_outlier_prob = static_cast<Scalar>(0.0);
    bool sun_blackout_enabled = true;
    Scalar sun_glare_half_angle_deg = static_cast<Scalar>(20.0);
    Eigen::Matrix<Scalar, 3, 1> sun_eci_dir{
        static_cast<Scalar>(0.85),
        static_cast<Scalar>(0.35),
        static_cast<Scalar>(0.39),
    };
};

template <typename Scalar = double>
class MEKF15 {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec4 = Eigen::Matrix<Scalar, 4, 1>;
    using Vec6 = Eigen::Matrix<Scalar, 6, 1>;
    using Vec9 = Eigen::Matrix<Scalar, 9, 1>;
    using Vec15 = Eigen::Matrix<Scalar, 15, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
    using Mat6 = Eigen::Matrix<Scalar, 6, 6>;
    using Mat15 = Eigen::Matrix<Scalar, 15, 15>;
    using Mat3_15 = Eigen::Matrix<Scalar, 3, 15>;
    using Mat6_15 = Eigen::Matrix<Scalar, 6, 15>;
    using Mat15_3 = Eigen::Matrix<Scalar, 15, 3>;
    using Mat15_6 = Eigen::Matrix<Scalar, 15, 6>;

    struct UpdateResult {
        bool accepted;
        Scalar nis;
    };

    Scalar n_orb = static_cast<Scalar>(0.00113);
    IMUConfig<Scalar> imu_cfg;
    MEKFConfig<Scalar> cfg;

    Vec3 rho_hat = Vec3::Zero();
    Vec3 v_hat = Vec3::Zero();
    Vec4 q_hat = Vec4(Scalar(1), Scalar(0), Scalar(0), Scalar(0));
    Vec3 b_g_hat = Vec3::Zero();
    Vec3 b_a_hat = Vec3::Zero();
    Mat15 P = Mat15::Identity();

    Mat3 A_vr = Mat3::Zero();
    Mat3 A_vv = Mat3::Zero();
    Vec3 omega_L = Vec3::Zero();

    MEKF15() { init_orbital_matrices(n_orb); init_default_covariance(); }

    void init_orbital_matrices(Scalar n_mean_motion) {
        n_orb = n_mean_motion;
        A_vr.setZero();
        A_vr(0, 0) = Scalar(3) * n_orb * n_orb;
        A_vr(2, 2) = -n_orb * n_orb;
        A_vv.setZero();
        A_vv(0, 1) = Scalar(2) * n_orb;
        A_vv(1, 0) = -Scalar(2) * n_orb;
        omega_L = Vec3(Scalar(0), Scalar(0), n_orb);
    }

    void init_default_covariance() {
        P.setZero();
        const Scalar p_var = cfg.init_pos_std_m * cfg.init_pos_std_m;
        const Scalar v_var = cfg.init_vel_std_mps * cfg.init_vel_std_mps;
        const Scalar a_var = cfg.init_att_std_rad * cfg.init_att_std_rad;
        const Scalar bg_var = cfg.init_bg_std_rads * cfg.init_bg_std_rads;
        const Scalar ba_var = cfg.init_ba_std_mps2 * cfg.init_ba_std_mps2;
        for (int i = 0; i < 3; ++i) {
            P(i, i) = p_var;
            P(3 + i, 3 + i) = v_var;
            P(6 + i, 6 + i) = a_var;
            P(9 + i, 9 + i) = bg_var;
            P(12 + i, 12 + i) = ba_var;
        }
    }

    void init(
        Scalar n_mean_motion,
        const Vec3& rho0,
        const Vec3& v0,
        const Vec4& q0_bl,
        const Mat15* P0 = nullptr,
        const Vec3* b_g0 = nullptr,
        const Vec3* b_a0 = nullptr
    ) {
        init_orbital_matrices(n_mean_motion);
        rho_hat = rho0;
        v_hat = v0;
        q_hat = quat_norm(q0_bl);
        b_g_hat = (b_g0 != nullptr) ? *b_g0 : Vec3::Zero();
        b_a_hat = (b_a0 != nullptr) ? *b_a0 : Vec3::Zero();
        if (P0 != nullptr) {
            P = *P0;
        } else {
            init_default_covariance();
        }
    }

    Vec9 x9() const {
        Vec9 out = Vec9::Zero();
        out.template head<3>() = rho_hat;
        out.template segment<3>(3) = v_hat;
        return out;
    }

    Vec9 p_std9() const {
        Vec9 out;
        for (int i = 0; i < 9; ++i) {
            out(i) = std::sqrt(std::max(P(i, i), Scalar(0)));
        }
        return out;
    }

    Vec15 p_std15() const {
        Vec15 out;
        for (int i = 0; i < 15; ++i) {
            out(i) = std::sqrt(std::max(P(i, i), Scalar(0)));
        }
        return out;
    }

    static Mat15 exp_t4(const Mat15& A) {
        const Mat15 I = Mat15::Identity();
        const Mat15 t1 = I + static_cast<Scalar>(0.25) * A;
        const Mat15 t2 = I + (Scalar(1) / Scalar(3)) * (A * t1);
        const Mat15 t3 = I + static_cast<Scalar>(0.5) * (A * t2);
        return I + A * t3;
    }

    void predict(const Vec3& gyro_b, const Vec3& accel_b, Scalar dt) {
        const Vec3 omega_bi = gyro_b - b_g_hat;
        const Vec3 a_b = accel_b - b_a_hat;
        const Mat3 R_hat = quat_to_dcm(q_hat);

        // Start-of-step continuous 15x15 Jacobian F & noise PSD Q_s
        Mat15 F = Mat15::Zero();
        F.template block<3, 3>(0, 3) = Mat3::Identity();
        F.template block<3, 3>(3, 0) = A_vr;
        F.template block<3, 3>(3, 3) = A_vv;
        F.template block<3, 3>(3, 6) = -R_hat * skew(a_b);
        F.template block<3, 3>(3, 12) = -R_hat;
        F.template block<3, 3>(6, 6) = -skew(omega_bi);
        F.template block<3, 3>(6, 9) = -Mat3::Identity();
        if (imu_cfg.gyro_bias_tau_s > static_cast<Scalar>(1e-6)) {
            F.template block<3, 3>(9, 9) = -(Scalar(1) / imu_cfg.gyro_bias_tau_s) * Mat3::Identity();
        }
        if (imu_cfg.accel_bias_tau_s > static_cast<Scalar>(1e-6)) {
            F.template block<3, 3>(12, 12) = -(Scalar(1) / imu_cfg.accel_bias_tau_s) * Mat3::Identity();
        }

        const Scalar f_imu = static_cast<Scalar>(std::max(imu_cfg.rate_hz, 1));
        const Scalar S_a = (imu_cfg.accel_noise_std_mps2 * imu_cfg.accel_noise_std_mps2) / f_imu;
        const Scalar S_g = (imu_cfg.gyro_noise_std_rads * imu_cfg.gyro_noise_std_rads) / f_imu;
        Mat15 Q_s = Mat15::Zero();
        Q_s.template block<3, 3>(0, 0) = cfg.q_pos_floor * Mat3::Identity();
        Q_s.template block<3, 3>(3, 3) = (S_a + cfg.q_vel_floor) * Mat3::Identity();
        Q_s.template block<3, 3>(6, 6) = S_g * Mat3::Identity();
        Q_s.template block<3, 3>(9, 9) = (imu_cfg.gyro_bias_rw_std * imu_cfg.gyro_bias_rw_std) * Mat3::Identity();
        Q_s.template block<3, 3>(12, 12) = (imu_cfg.accel_bias_rw_std * imu_cfg.accel_bias_rw_std) * Mat3::Identity();

        // 4-stage RK4 nominal LVLH propagation
        auto deriv = [&](const Vec3& rho, const Vec3& v, const Vec4& q,
                         Vec3& drho, Vec3& dv, Vec4& dq) {
            const Vec4 qn = quat_norm(q);
            const Mat3 R = quat_to_dcm(qn);
            drho = v;
            dv = A_vr * rho + A_vv * v + R * a_b;
            const Vec3 omega_bl = omega_bi - R.transpose() * omega_L;
            const Vec4 omega_q(Scalar(0), omega_bl(0), omega_bl(1), omega_bl(2));
            dq = static_cast<Scalar>(0.5) * quat_mul(qn, omega_q);
        };

        const Vec3 rho0 = rho_hat;
        const Vec3 v0 = v_hat;
        const Vec4 q0 = q_hat;
        const Scalar h2 = static_cast<Scalar>(0.5) * dt;

        Vec3 k1_r, k1_v, k2_r, k2_v, k3_r, k3_v, k4_r, k4_v;
        Vec4 k1_q, k2_q, k3_q, k4_q;
        deriv(rho0, v0, q0, k1_r, k1_v, k1_q);
        deriv(rho0 + h2 * k1_r, v0 + h2 * k1_v, q0 + h2 * k1_q, k2_r, k2_v, k2_q);
        deriv(rho0 + h2 * k2_r, v0 + h2 * k2_v, q0 + h2 * k2_q, k3_r, k3_v, k3_q);
        deriv(rho0 + dt * k3_r, v0 + dt * k3_v, q0 + dt * k3_q, k4_r, k4_v, k4_q);

        const Scalar d6 = dt / Scalar(6);
        rho_hat = rho0 + d6 * (k1_r + Scalar(2) * k2_r + Scalar(2) * k3_r + k4_r);
        v_hat = v0 + d6 * (k1_v + Scalar(2) * k2_v + Scalar(2) * k3_v + k4_v);
        q_hat = quat_norm(Vec4(q0 + d6 * (k1_q + Scalar(2) * k2_q + Scalar(2) * k3_q + k4_q)));

        if (imu_cfg.gyro_bias_tau_s > static_cast<Scalar>(1e-6)) {
            b_g_hat *= std::exp(-dt / imu_cfg.gyro_bias_tau_s);
        }
        if (imu_cfg.accel_bias_tau_s > static_cast<Scalar>(1e-6)) {
            b_a_hat *= std::exp(-dt / imu_cfg.accel_bias_tau_s);
        }

        const Mat15 Phi_half = exp_t4(static_cast<Scalar>(0.5) * dt * F);
        const Mat15 Phi = Phi_half * Phi_half;
        Mat15 Qd = (dt / Scalar(6)) * (
            Q_s
            + Scalar(4) * (Phi_half * Q_s * Phi_half.transpose())
            + (Phi * Q_s * Phi.transpose())
        );
        Qd = static_cast<Scalar>(0.5) * (Qd + Qd.transpose());

        const Mat15 P_next = Phi * P * Phi.transpose() + Qd;
        P = static_cast<Scalar>(0.5) * (P_next + P_next.transpose());
    }

    template <int MeasDim>
    UpdateResult apply_update(
        const Eigen::Matrix<Scalar, MeasDim, 1>& y,
        const Eigen::Matrix<Scalar, MeasDim, 15>& H,
        const Eigen::Matrix<Scalar, MeasDim, MeasDim>& R,
        Scalar chi2_threshold
    ) {
        using VecM = Eigen::Matrix<Scalar, MeasDim, 1>;
        using MatM = Eigen::Matrix<Scalar, MeasDim, MeasDim>;
        using MatM15 = Eigen::Matrix<Scalar, MeasDim, 15>;
        using Mat15M = Eigen::Matrix<Scalar, 15, MeasDim>;

        const MatM S_raw = H * P * H.transpose() + R;
        const MatM S = static_cast<Scalar>(0.5) * (S_raw + S_raw.transpose());

        const Eigen::LDLT<MatM> ldlt(S);
        const VecM Sinv_y = ldlt.solve(y);
        const Scalar nis = y.dot(Sinv_y);

        if (cfg.gating_enabled && nis > chi2_threshold) {
            return {false, nis};
        }

        const MatM15 HP = H * P;
        const Mat15M K = ldlt.solve(HP).transpose();
        const Vec15 dx = K * y;

        rho_hat += dx.template segment<3>(0);
        v_hat += dx.template segment<3>(3);
        const Vec3 dtheta = dx.template segment<3>(6);
        const Vec4 dq = axis_angle_to_quat(dtheta, dtheta.norm());
        q_hat = quat_norm(quat_mul(q_hat, dq));
        b_g_hat += dx.template segment<3>(9);
        b_a_hat += dx.template segment<3>(12);

        const Mat15 I_KH = Mat15::Identity() - K * H;
        const Mat15 P_upd = I_KH * P * I_KH.transpose() + K * R * K.transpose();
        Mat15 G_reset = Mat15::Identity();
        G_reset.template block<3, 3>(6, 6) = Mat3::Identity() - static_cast<Scalar>(0.5) * skew(dtheta);
        const Mat15 P_rst = G_reset * P_upd * G_reset.transpose();
        P = static_cast<Scalar>(0.5) * (P_rst + P_rst.transpose());
        return {true, nis};
    }

    UpdateResult update_gps(const Vec3& z_pos, const Mat3& R_pos) {
        const Vec3 y = z_pos - rho_hat;
        Mat3_15 H = Mat3_15::Zero();
        H.template block<3, 3>(0, 0) = Mat3::Identity();
        return apply_update<3>(y, H, R_pos, cfg.chi2_gate_3dof);
    }

    UpdateResult update_lidar(const Vec3& z_lidar, const Mat3& R_lidar) {
        Vec3 y = z_lidar - EKF9<Scalar>::measurement_h(rho_hat);
        y(1) = EKF9<Scalar>::wrap_angle(y(1));
        y(2) = EKF9<Scalar>::wrap_angle(y(2));
        Mat3_15 H = Mat3_15::Zero();
        H.template block<3, 3>(0, 0) = EKF9<Scalar>::measurement_jacobian(rho_hat).template block<3, 3>(0, 0);
        return apply_update<3>(y, H, R_lidar, cfg.chi2_gate_3dof);
    }

    UpdateResult update_vbs(const Vec3& z_pos, const Vec4& z_q_bl, const Mat6& R_vbs) {
        const Vec3 y_pos = z_pos - rho_hat;
        const Vec4 z_q = quat_norm(z_q_bl);
        Vec4 q_err = quat_mul(quat_conj(q_hat), z_q);
        if (q_err(0) < Scalar(0)) {
            q_err = -q_err;
        }
        const Vec3 q_vec = q_err.template tail<3>();
        const Scalar v_norm = q_vec.norm();
        Vec3 y_theta;
        if (v_norm > static_cast<Scalar>(1e-12)) {
            const Scalar angle = Scalar(2) * std::atan2(v_norm, q_err(0));
            y_theta = (angle / v_norm) * q_vec;
        } else {
            y_theta = Scalar(2) * q_vec;
        }

        Vec6 y;
        y.template head<3>() = y_pos;
        y.template tail<3>() = y_theta;

        Mat6_15 H = Mat6_15::Zero();
        H.template block<3, 3>(0, 0) = Mat3::Identity();
        H.template block<3, 3>(3, 6) = Mat3::Identity();
        return apply_update<6>(y, H, R_vbs, cfg.chi2_gate_6dof);
    }
};

}  // namespace rpo
