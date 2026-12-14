#ifndef EIGEN_NO_MALLOC
#define EIGEN_NO_MALLOC
#endif

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "rpo/ekf9.hpp"

namespace {

constexpr int kMaxSteps = 256;

template <int Rows, int Cols>
bool load_fixed_matrix(const std::string& path, Eigen::Matrix<double, Rows, Cols>& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open " << path << "\n";
        return false;
    }
    std::string line;
    int r = 0;
    while (std::getline(ifs, line) && r < Rows) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        int c = 0;
        while (std::getline(ss, cell, ',') && c < Cols) {
            out(r, c) = std::strtod(cell.c_str(), nullptr);
            ++c;
        }
        if (c != Cols) {
            std::cerr << "Column count mismatch in " << path << " at row " << r << "\n";
            return false;
        }
        ++r;
    }
    if (r != Rows) {
        std::cerr << "Row count mismatch in " << path << " (got " << r << ", expected " << Rows << ")\n";
        return false;
    }
    return true;
}

template <int Cols>
int load_sequence(const std::string& path, double out[kMaxSteps][Cols]) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open " << path << "\n";
        return -1;
    }
    std::string line;
    int r = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (r >= kMaxSteps) {
            std::cerr << "Exceeded kMaxSteps in " << path << "\n";
            return -1;
        }
        std::stringstream ss(line);
        std::string cell;
        int c = 0;
        while (std::getline(ss, cell, ',') && c < Cols) {
            out[r][c] = std::strtod(cell.c_str(), nullptr);
            ++c;
        }
        if (c != Cols) {
            std::cerr << "Column count mismatch in " << path << " at row " << r << "\n";
            return -1;
        }
        ++r;
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = (argc > 1) ? argv[1] : "test/golden_vectors";

    rpo::EKF9<double> ekf;
    Eigen::Matrix<double, 1, 9> x0_row;
    rpo::EKF9<double>::Mat3 R;

    if (!load_fixed_matrix<9, 9>(dir + "/phi.csv", ekf.Phi) ||
        !load_fixed_matrix<9, 3>(dir + "/bd.csv", ekf.Bd) ||
        !load_fixed_matrix<9, 9>(dir + "/qd.csv", ekf.Qd) ||
        !load_fixed_matrix<1, 9>(dir + "/x0.csv", x0_row) ||
        !load_fixed_matrix<9, 9>(dir + "/p0.csv", ekf.P) ||
        !load_fixed_matrix<3, 3>(dir + "/R.csv", R)) {
        return 1;
    }
    ekf.x = x0_row.transpose();

    static double u_seq[kMaxSteps][3];
    static double z_seq[kMaxSteps][3];
    static double x_hat_seq[kMaxSteps][9];
    static double p_seq[kMaxSteps][81];
    static double nis_seq[kMaxSteps][2];

    const int n_u = load_sequence<3>(dir + "/u.csv", u_seq);
    const int n_z = load_sequence<3>(dir + "/z.csv", z_seq);
    const int n_x = load_sequence<9>(dir + "/x_hat.csv", x_hat_seq);
    const int n_p = load_sequence<81>(dir + "/P.csv", p_seq);
    const int n_nis = load_sequence<2>(dir + "/nis.csv", nis_seq);

    if (n_u <= 0 || n_u != n_z || n_u != n_x || n_u != n_p || n_u != n_nis) {
        std::cerr << "Sequence length mismatch across golden CSVs.\n";
        return 1;
    }

    constexpr double kTol = 1e-11;
    double max_x_err = 0.0;
    double max_p_err = 0.0;
    double max_nis_rel_err = 0.0;
    int rejected_count = 0;

    for (int k = 0; k < n_u; ++k) {
        rpo::EKF9<double>::Vec3 u_k(u_seq[k][0], u_seq[k][1], u_seq[k][2]);
        rpo::EKF9<double>::Vec3 z_k(z_seq[k][0], z_seq[k][1], z_seq[k][2]);

        ekf.predict(u_k);
        const auto res = ekf.update(z_k, R);
        if (!res.accepted) {
            ++rejected_count;
        }

        const bool expected_acc = nis_seq[k][1] > 0.5;
        if (res.accepted != expected_acc) {
            std::cerr << "Gating mismatch at step " << k << "\n";
            return 2;
        }

        const double nis_rel_err = std::abs(res.nis - nis_seq[k][0]) / std::max(1.0, std::abs(nis_seq[k][0]));
        if (nis_rel_err > max_nis_rel_err) max_nis_rel_err = nis_rel_err;

        for (int i = 0; i < 9; ++i) {
            const double err = std::abs(ekf.x(i) - x_hat_seq[k][i]);
            if (err > max_x_err) max_x_err = err;
        }
        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                const double err = std::abs(ekf.P(r, c) - p_seq[k][r * 9 + c]);
                if (err > max_p_err) max_p_err = err;
            }
        }
    }

    std::cout << "C++17 EKF9 PIL Golden Verification (" << n_u << " steps, EIGEN_NO_MALLOC):\n"
              << "  rejected_outliers = " << rejected_count << "\n"
              << "  max_x_err         = " << max_x_err << "\n"
              << "  max_P_err         = " << max_p_err << "\n"
              << "  max_nis_rel_err   = " << max_nis_rel_err << "\n";

    if (max_x_err > kTol || max_p_err > kTol || max_nis_rel_err > kTol) {
        std::cerr << "FAILED: Error exceeded tolerance " << kTol << "\n";
        return 3;
    }

    std::cout << "PASSED: Zero-heap C++17 EKF matches Python golden vectors within " << kTol << ".\n";
    return 0;
}
