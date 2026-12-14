#ifndef EIGEN_NO_MALLOC
#define EIGEN_NO_MALLOC
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "rpo/attitude.hpp"
#include "rpo/guidance.hpp"
#include "rpo/mekf15.hpp"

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
    const std::string dir = (argc > 1) ? argv[1] : "test/golden_vectors_v2";

    Eigen::Matrix<double, 1, 3> scalars;
    Eigen::Matrix<double, 1, 3> rho0_row, v0_row, bg0_row, ba0_row;
    Eigen::Matrix<double, 1, 4> q0_row;
    rpo::MEKF15<double>::Mat15 P0;
    rpo::LQRGuidance<double>::Mat36 K_lqr;

    if (!load_fixed_matrix<1, 3>(dir + "/scalars.csv", scalars) ||
        !load_fixed_matrix<1, 3>(dir + "/rho0.csv", rho0_row) ||
        !load_fixed_matrix<1, 3>(dir + "/v0.csv", v0_row) ||
        !load_fixed_matrix<1, 4>(dir + "/q0_bl.csv", q0_row) ||
        !load_fixed_matrix<1, 3>(dir + "/bg0.csv", bg0_row) ||
        !load_fixed_matrix<1, 3>(dir + "/ba0.csv", ba0_row) ||
        !load_fixed_matrix<15, 15>(dir + "/P0.csv", P0) ||
        !load_fixed_matrix<3, 6>(dir + "/K_lqr.csv", K_lqr)) {
        return 1;
    }

    const double n_orb = scalars(0, 0);
    const double dt = scalars(0, 1);
    const double mass_kg = scalars(0, 2);

    const rpo::MEKF15<double>::Vec3 rho0 = rho0_row.transpose();
    const rpo::MEKF15<double>::Vec3 v0 = v0_row.transpose();
    const rpo::MEKF15<double>::Vec4 q0_bl = q0_row.transpose();
    const rpo::MEKF15<double>::Vec3 bg0 = bg0_row.transpose();
    const rpo::MEKF15<double>::Vec3 ba0 = ba0_row.transpose();

    rpo::MEKF15<double> mekf;
    mekf.init(n_orb, rho0, v0, q0_bl, &P0, &bg0, &ba0);

    rpo::ReactionWheelController<double> rw_ctrl;
    rpo::LQRGuidance<double> lqr;
    lqr.init_cw(n_orb);
    lqr.set_gain(K_lqr);
    rpo::PWPFActuator<double> pwpf;

    static double imu_seq[kMaxSteps][6];
    static double meta_seq[kMaxSteps][3];
    static double z_seq[kMaxSteps][7];
    static double r_seq[kMaxSteps][36];
    static double att_in_seq[kMaxSteps][31];
    static double lqr_in_seq[kMaxSteps][9];
    static double pwpf_in_seq[kMaxSteps][3];
    static double mekf_out_seq[kMaxSteps][16];
    static double p15_out_seq[kMaxSteps][225];
    static double rw_out_seq[kMaxSteps][14];
    static double lqr_out_seq[kMaxSteps][3];
    static double pwpf_out_seq[kMaxSteps][7];

    const int n = load_sequence<6>(dir + "/imu.csv", imu_seq);
    if (n <= 0 ||
        load_sequence<3>(dir + "/meas_meta.csv", meta_seq) != n ||
        load_sequence<7>(dir + "/z.csv", z_seq) != n ||
        load_sequence<36>(dir + "/R_flat.csv", r_seq) != n ||
        load_sequence<31>(dir + "/att_in.csv", att_in_seq) != n ||
        load_sequence<9>(dir + "/lqr_in.csv", lqr_in_seq) != n ||
        load_sequence<3>(dir + "/pwpf_in.csv", pwpf_in_seq) != n ||
        load_sequence<16>(dir + "/mekf_state.csv", mekf_out_seq) != n ||
        load_sequence<225>(dir + "/P15.csv", p15_out_seq) != n ||
        load_sequence<14>(dir + "/rw_out.csv", rw_out_seq) != n ||
        load_sequence<3>(dir + "/lqr_out.csv", lqr_out_seq) != n ||
        load_sequence<7>(dir + "/pwpf_out.csv", pwpf_out_seq) != n) {
        std::cerr << "Sequence length mismatch across v2 golden CSVs.\n";
        return 1;
    }

    constexpr double kTol = 1e-11;
    double max_rho_err = 0.0;
    double max_v_err = 0.0;
    double max_q_err = 0.0;
    double max_bg_err = 0.0;
    double max_ba_err = 0.0;
    double max_P_err = 0.0;
    double max_nis_rel_err = 0.0;
    double max_qdes_err = 0.0;
    double max_wdes_err = 0.0;
    double max_tau_rw_err = 0.0;
    double max_tau_dump_err = 0.0;
    double max_sat_err = 0.0;
    double max_lqr_err = 0.0;
    double max_pwpf_f_err = 0.0;
    int rejected_count = 0;

    for (int k = 0; k < n; ++k) {
        const rpo::MEKF15<double>::Vec3 gyro_b(imu_seq[k][0], imu_seq[k][1], imu_seq[k][2]);
        const rpo::MEKF15<double>::Vec3 accel_b(imu_seq[k][3], imu_seq[k][4], imu_seq[k][5]);
        mekf.predict(gyro_b, accel_b, dt);

        const int mode_id = static_cast<int>(std::llround(meta_seq[k][0]));
        const bool expected_acc = meta_seq[k][1] > 0.5;
        const double expected_nis = meta_seq[k][2];

        rpo::MEKF15<double>::UpdateResult upd{false, 0.0};
        if (mode_id == 1) {
            const rpo::MEKF15<double>::Vec3 z_gps(z_seq[k][0], z_seq[k][1], z_seq[k][2]);
            rpo::MEKF15<double>::Mat3 R_gps;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R_gps(r, c) = r_seq[k][r * 6 + c];
                }
            }
            upd = mekf.update_gps(z_gps, R_gps);
        } else if (mode_id == 2) {
            const rpo::MEKF15<double>::Vec3 z_lid(z_seq[k][0], z_seq[k][1], z_seq[k][2]);
            rpo::MEKF15<double>::Mat3 R_lid;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R_lid(r, c) = r_seq[k][r * 6 + c];
                }
            }
            upd = mekf.update_lidar(z_lid, R_lid);
        } else if (mode_id == 3) {
            const rpo::MEKF15<double>::Vec3 z_pos(z_seq[k][0], z_seq[k][1], z_seq[k][2]);
            const rpo::MEKF15<double>::Vec4 z_q(z_seq[k][3], z_seq[k][4], z_seq[k][5], z_seq[k][6]);
            rpo::MEKF15<double>::Mat6 R_vbs;
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    R_vbs(r, c) = r_seq[k][r * 6 + c];
                }
            }
            upd = mekf.update_vbs(z_pos, z_q, R_vbs);
        }

        if (mode_id != 0) {
            if (!upd.accepted) {
                ++rejected_count;
            }
            if (upd.accepted != expected_acc) {
                std::cerr << "Gating mismatch at step " << k << " (mode=" << mode_id
                          << ", got=" << upd.accepted << ", expected=" << expected_acc << ")\n";
                return 2;
            }
            const double nis_rel = std::abs(upd.nis - expected_nis) / std::max(1.0, std::abs(expected_nis));
            max_nis_rel_err = std::max(max_nis_rel_err, nis_rel);
        }

        for (int i = 0; i < 3; ++i) {
            max_rho_err = std::max(max_rho_err, std::abs(mekf.rho_hat(i) - mekf_out_seq[k][i]));
            max_v_err = std::max(max_v_err, std::abs(mekf.v_hat(i) - mekf_out_seq[k][3 + i]));
            max_bg_err = std::max(max_bg_err, std::abs(mekf.b_g_hat(i) - mekf_out_seq[k][10 + i]));
            max_ba_err = std::max(max_ba_err, std::abs(mekf.b_a_hat(i) - mekf_out_seq[k][13 + i]));
        }
        {
            const rpo::MEKF15<double>::Vec4 q_ref(
                mekf_out_seq[k][6], mekf_out_seq[k][7], mekf_out_seq[k][8], mekf_out_seq[k][9]
            );
            const double q_err = std::min(
                (mekf.q_hat - q_ref).cwiseAbs().maxCoeff(),
                (mekf.q_hat + q_ref).cwiseAbs().maxCoeff()
            );
            max_q_err = std::max(max_q_err, q_err);
        }
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 15; ++c) {
                max_P_err = std::max(max_P_err, std::abs(mekf.P(r, c) - p15_out_seq[k][r * 15 + c]));
            }
        }

        // Attitude + ReactionWheelController verification
        const Eigen::Vector3d rho_att(att_in_seq[k][0], att_in_seq[k][1], att_in_seq[k][2]);
        Eigen::Matrix3d C_k;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                C_k(r, c) = att_in_seq[k][3 + r * 3 + c];
            }
        }
        const Eigen::Vector3d port_pos(att_in_seq[k][12], att_in_seq[k][13], att_in_seq[k][14]);
        const Eigen::Vector3d port_vel(att_in_seq[k][15], att_in_seq[k][16], att_in_seq[k][17]);
        const Eigen::Vector3d tumble(att_in_seq[k][18], att_in_seq[k][19], att_in_seq[k][20]);
        const Eigen::Vector3d h_rw_in(att_in_seq[k][21], att_in_seq[k][22], att_in_seq[k][23]);
        const Eigen::Vector4d q_bi_in(att_in_seq[k][24], att_in_seq[k][25], att_in_seq[k][26], att_in_seq[k][27]);
        const Eigen::Vector3d omega_b_in(att_in_seq[k][28], att_in_seq[k][29], att_in_seq[k][30]);

        const auto des = rpo::desired_docking_attitude(rho_att, port_pos, tumble, C_k, n_orb);
        const auto rw_res = rw_ctrl.command(q_bi_in, omega_b_in, h_rw_in, des.q_des_bi, des.omega_des_b);

        {
            const Eigen::Vector4d qd_ref(rw_out_seq[k][0], rw_out_seq[k][1], rw_out_seq[k][2], rw_out_seq[k][3]);
            const double qd_err = std::min(
                (des.q_des_bi - qd_ref).cwiseAbs().maxCoeff(),
                (des.q_des_bi + qd_ref).cwiseAbs().maxCoeff()
            );
            max_qdes_err = std::max(max_qdes_err, qd_err);
        }
        for (int i = 0; i < 3; ++i) {
            max_wdes_err = std::max(max_wdes_err, std::abs(des.omega_des_b(i) - rw_out_seq[k][4 + i]));
            max_tau_rw_err = std::max(max_tau_rw_err, std::abs(rw_res.tau_rw(i) - rw_out_seq[k][7 + i]));
            max_tau_dump_err = std::max(max_tau_dump_err, std::abs(rw_res.tau_dump(i) - rw_out_seq[k][10 + i]));
        }
        max_sat_err = std::max(max_sat_err, std::abs(rw_res.rw_saturation_pct - rw_out_seq[k][13]));

        // LQR corridor guidance verification
        rpo::LQRGuidance<double>::Vec9 x_lqr;
        for (int i = 0; i < 9; ++i) {
            x_lqr(i) = lqr_in_seq[k][i];
        }
        const rpo::PortState<double> port{port_pos, port_vel};
        const Eigen::Vector3d a_lqr = lqr.command_corridor(x_lqr, port);
        for (int i = 0; i < 3; ++i) {
            max_lqr_err = std::max(max_lqr_err, std::abs(a_lqr(i) - lqr_out_seq[k][i]));
        }

        // PWPF 400 Hz actuator verification
        const Eigen::Vector3d a_pwpf(pwpf_in_seq[k][0], pwpf_in_seq[k][1], pwpf_in_seq[k][2]);
        const auto pwpf_res = pwpf.step_substepped(a_pwpf, mass_kg, dt);
        for (int i = 0; i < 3; ++i) {
            max_pwpf_f_err = std::max(max_pwpf_f_err, std::abs(pwpf_res.f_avg(i) - pwpf_out_seq[k][i]));
            const int exp_state = static_cast<int>(std::llround(pwpf_out_seq[k][3 + i]));
            if (pwpf_res.rcs_state(i) != exp_state) {
                std::cerr << "PWPF rcs_state mismatch at step " << k << " axis " << i
                          << " (got=" << pwpf_res.rcs_state(i) << ", expected=" << exp_state << ")\n";
                return 2;
            }
        }
        const int exp_pulses = static_cast<int>(std::llround(pwpf_out_seq[k][6]));
        if (pwpf_res.pulse_count != exp_pulses) {
            std::cerr << "PWPF pulse_count mismatch at step " << k
                      << " (got=" << pwpf_res.pulse_count << ", expected=" << exp_pulses << ")\n";
            return 2;
        }
    }

    std::cout << "C++17 v2 Flight Parity Verification (" << n << " steps, EIGEN_NO_MALLOC):\n"
              << "  rejected_outliers = " << rejected_count << "\n"
              << "  max_rho_err       = " << max_rho_err << "\n"
              << "  max_v_err         = " << max_v_err << "\n"
              << "  max_q_err         = " << max_q_err << "\n"
              << "  max_bg_err        = " << max_bg_err << "\n"
              << "  max_ba_err        = " << max_ba_err << "\n"
              << "  max_P_err         = " << max_P_err << "\n"
              << "  max_nis_rel_err   = " << max_nis_rel_err << "\n"
              << "  max_qdes_err      = " << max_qdes_err << "\n"
              << "  max_wdes_err      = " << max_wdes_err << "\n"
              << "  max_tau_rw_err    = " << max_tau_rw_err << "\n"
              << "  max_tau_dump_err  = " << max_tau_dump_err << "\n"
              << "  max_sat_err       = " << max_sat_err << "\n"
              << "  max_lqr_err       = " << max_lqr_err << "\n"
              << "  max_pwpf_f_err    = " << max_pwpf_f_err << "\n";

    if (max_rho_err > kTol || max_v_err > kTol || max_q_err > kTol ||
        max_bg_err > kTol || max_ba_err > kTol || max_P_err > kTol ||
        max_nis_rel_err > kTol || max_qdes_err > kTol || max_wdes_err > kTol ||
        max_tau_rw_err > kTol || max_tau_dump_err > kTol || max_sat_err > kTol ||
        max_lqr_err > kTol || max_pwpf_f_err > kTol) {
        std::cerr << "FAILED: Error exceeded tolerance " << kTol << "\n";
        return 3;
    }

    std::cout << "PASSED: Zero-heap C++17 MEKF15/Attitude/LQR/PWPF matches Python v2 golden vectors within "
              << kTol << ".\n";
    return 0;
}
