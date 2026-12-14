#pragma once
// Zero-heap-allocation 9-state EKF for embedded PIL (ESP32 / STM32).
// Compile with -DEIGEN_NO_MALLOC to verify zero dynamic allocations at runtime.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace rpo {

template <typename Scalar = double>
class EKF9 {
public:
    using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
    using Vec9 = Eigen::Matrix<Scalar, 9, 1>;
    using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
    using Mat9 = Eigen::Matrix<Scalar, 9, 9>;
    using Mat93 = Eigen::Matrix<Scalar, 9, 3>;
    using Mat39 = Eigen::Matrix<Scalar, 3, 9>;

    struct UpdateResult {
        bool accepted;
        Scalar nis;
        Vec3 innovation;
    };

    Vec9 x = Vec9::Zero();
    Mat9 P = Mat9::Identity();
    Mat9 Phi = Mat9::Identity();
    Mat93 Bd = Mat93::Zero();
    Mat9 Qd = Mat9::Zero();
    Scalar chi2_threshold = static_cast<Scalar>(14.156);
    bool gating_enabled = true;

    static Scalar wrap_angle(Scalar angle) {
        constexpr Scalar pi = static_cast<Scalar>(3.14159265358979323846);
        constexpr Scalar two_pi = static_cast<Scalar>(2.0) * pi;
        Scalar r = std::fmod(angle + pi, two_pi);
        if (r < Scalar(0)) r += two_pi;
        return r - pi;
    }

    static Vec3 measurement_h(const Vec3& rho) {
        const Scalar lx = -rho(0), ly = -rho(1), lz = -rho(2);
        const Scalar r_xy = std::hypot(lx, ly);
        const Scalar r = std::hypot(r_xy, lz);
        return Vec3(r, std::atan2(ly, lx), std::atan2(lz, r_xy));
    }

    static Mat39 measurement_jacobian(const Vec3& rho, Scalar eps = static_cast<Scalar>(1e-6)) {
        const Scalar x = rho(0), y = rho(1), z = rho(2);
        const Scalar r_xy = std::max(std::hypot(x, y), eps);
        const Scalar r = std::max(std::sqrt(x * x + y * y + z * z), eps);
        const Scalar r_xy2 = r_xy * r_xy;
        const Scalar r2 = r * r;

        Mat39 H = Mat39::Zero();
        H(0, 0) = x / r;
        H(0, 1) = y / r;
        H(0, 2) = z / r;
        H(1, 0) = -y / r_xy2;
        H(1, 1) = x / r_xy2;
        H(2, 0) = (x * z) / (r2 * r_xy);
        H(2, 1) = (y * z) / (r2 * r_xy);
        H(2, 2) = -r_xy / r2;
        return H;
    }

    void predict(const Vec3& a_chaser_lvlh) {
        x = Phi * x + Bd * a_chaser_lvlh;
        P = Phi * P * Phi.transpose() + Qd;
        P = static_cast<Scalar>(0.5) * (P + P.transpose());
    }

    UpdateResult update(const Vec3& z, const Mat3& R) {
        const Vec3 z_pred = measurement_h(x.template head<3>());
        Vec3 y = z - z_pred;
        y(1) = wrap_angle(y(1));
        y(2) = wrap_angle(y(2));

        const Mat39 H = measurement_jacobian(x.template head<3>());
        Mat3 S = H * P * H.transpose() + R;
        S = static_cast<Scalar>(0.5) * (S + S.transpose());

        const Eigen::LDLT<Mat3> ldlt(S);
        const Vec3 Sinv_y = ldlt.solve(y);
        const Scalar nis = y.dot(Sinv_y);

        if (gating_enabled && nis > chi2_threshold) {
            return {false, nis, y};
        }

        // K = P H^T S^{-1}  <=>  K^T = S^{-1} (H P)
        const Mat39 HP = H * P;
        const Mat93 K = ldlt.solve(HP).transpose();

        x += K * y;
        const Mat9 I_KH = Mat9::Identity() - K * H;
        P = I_KH * P * I_KH.transpose() + K * R * K.transpose();
        P = static_cast<Scalar>(0.5) * (P + P.transpose());
        return {true, nis, y};
    }
};

}  // namespace rpo
