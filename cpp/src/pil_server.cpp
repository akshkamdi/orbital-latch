#ifndef EIGEN_NO_MALLOC
#define EIGEN_NO_MALLOC
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "rpo/attitude.hpp"
#include "rpo/ekf9.hpp"
#include "rpo/guidance.hpp"
#include "rpo/mekf15.hpp"

namespace {

constexpr uint32_t kProtoMagic = 0x52504F32u;  // "RPO2"
constexpr uint16_t kCmdReset = 1;
constexpr uint16_t kCmdStep = 2;
constexpr uint16_t kCmdShutdown = 3;

#pragma pack(push, 1)
struct FrameHeader {
    uint32_t magic;
    uint16_t cmd;
    uint16_t payload_bytes;
};

struct ResetRequest {
    double n_orb;
    double dt_s;
    uint8_t nav_mode;
    uint8_t guidance_law;
    uint8_t actuator_mode;
    uint8_t dof_mode;
    uint8_t provides_attitude;
    uint8_t gating_enabled;
    uint8_t sun_blackout_enabled;
    uint8_t pad0;
    double K_lqr[18];
    double smc_params[3];
    double glide_params[6];
    double att_J_diag[3];
    double att_rw_max_torque;
    double att_rw_max_momentum;
    double att_kp;
    double att_kd;
    double att_dump_gain;
    double pwpf_km;
    double pwpf_tau_m_s;
    double pwpf_u_on;
    double pwpf_u_off;
    double pwpf_min_impulse_bit_s;
    double pwpf_valve_delay_s;
    double pwpf_substep_dt_s;
    double pwpf_max_thrust_n;
    double thruster_tau_s;
    double thruster_max_accel;
    double imu_rate_hz;
    double imu_gyro_noise_std;
    double imu_gyro_bias_rw;
    double imu_gyro_bias_tau;
    double imu_accel_noise_std;
    double imu_accel_bias_rw;
    double imu_accel_bias_tau;
    double mekf_q_pos_floor;
    double mekf_q_vel_floor;
    double mekf_chi2_3dof;
    double mekf_chi2_6dof;
    double mekf_close_vbs_range_m;
    double tumble_omega[3];
    double rho_hat0[3];
    double v_hat0[3];
    double q_hat0[4];
    double P0_diag[15];
    double init_gyro_b[3];
    double ekf9_Phi[81];
    double ekf9_Bd[27];
    double ekf9_Qd[81];
    double ekf9_x0[9];
    double ekf9_P0[81];
    double ekf9_chi2_thresh;
};

struct ResetAck {
    uint32_t magic;
    uint16_t status;
    uint16_t pad;
    double exec_us;
};

struct StepRequest {
    double t_s;
    double dt_s;
    uint8_t has_imu;
    uint8_t meas_type;
    uint8_t sensor_mode;
    uint8_t blackout_reason;
    uint8_t run_guidance;
    uint8_t do_actuate;
    uint8_t has_ekf_a_prev;
    uint8_t pad0;
    double gyro_b[3];
    double accel_b[3];
    double C_lvlh_from_eci[9];
    double port_pos[3];
    double port_vel[3];
    double mass_kg;
    double h_rw[3];
    double q_bi_truth[4];
    double omega_b_truth[3];
    double z[7];
    double R_mat[36];
    double a_act_prev_ekf9[3];
};

struct StepResponse {
    static constexpr int kMaxSubsteps = 32;
    uint32_t magic;
    uint8_t accepted;
    uint8_t fdir_safe_hold;
    uint8_t n_sub;
    uint8_t status;
    int32_t rcs_state[3];
    uint32_t pulse_count;
    double nis;
    double rw_sat_pct;
    double exec_us;
    double rho_hat[3];
    double v_hat[3];
    double q_hat[4];
    double b_g_hat[3];
    double b_a_hat[3];
    double p_std9[9];
    double q_des_bi[4];
    double w_des_b[3];
    double a_cmd[3];
    double a_cmd_b[3];
    double tau_rw[3];
    double tau_dump[3];
    double f_sub_b[kMaxSubsteps][3];
};
#pragma pack(pop)

static_assert(std::is_trivially_copyable_v<FrameHeader>, "FrameHeader must be POD");
static_assert(std::is_trivially_copyable_v<ResetRequest>, "ResetRequest must be POD");
static_assert(std::is_trivially_copyable_v<ResetAck>, "ResetAck must be POD");
static_assert(std::is_trivially_copyable_v<StepRequest>, "StepRequest must be POD");
static_assert(std::is_trivially_copyable_v<StepResponse>, "StepResponse must be POD");
static_assert(sizeof(FrameHeader) == 8, "FrameHeader size mismatch");
static_assert(sizeof(ResetRequest) == 2968, "ResetRequest size mismatch");
static_assert(sizeof(ResetAck) == 16, "ResetAck size mismatch");
static_assert(sizeof(StepRequest) == 648, "StepRequest size mismatch");
static_assert(sizeof(StepResponse) == 1168, "StepResponse size mismatch");

struct FlightComputerState {
    double n_orb = 0.00113;
    uint8_t nav_mode = 1;
    uint8_t guidance_law = 0;
    uint8_t actuator_mode = 1;
    uint8_t dof_mode = 1;
    uint8_t provides_attitude = 1;

    rpo::MEKF15<double> mekf;
    rpo::EKF9<double> ekf9;
    rpo::ReactionWheelController<double> rw_ctrl;
    rpo::LQRGuidance<double> lqr;
    rpo::SlidingModeGuidance<double> smc;
    rpo::GlideSlopeGuidance<double> glide;
    rpo::PWPFActuator<double> pwpf;
    rpo::ThrusterActuator<double> thruster;

    Eigen::Vector3d tumble_omega = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_gyro_b = Eigen::Vector3d::Zero();
    Eigen::Vector3d a_cmd = Eigen::Vector3d::Zero();
    Eigen::Matrix<int, 3, 1> rcs_state = Eigen::Matrix<int, 3, 1>::Zero();

    // FDIR Blind-Coast Safe Hold state machine
    double coast_duration_s = 0.0;
    bool fdir_safe_hold = false;
    bool fdir_latched = false;
    int healthy_vbs_count = 0;
    double fdir_hold_s = 0.0;
    int fdir_retries = 0;
    uint8_t last_blackout_reason = 0;

    void apply_reset(const ResetRequest& r) {
        n_orb = r.n_orb;
        nav_mode = r.nav_mode;
        guidance_law = r.guidance_law;
        actuator_mode = r.actuator_mode;
        dof_mode = r.dof_mode;
        provides_attitude = r.provides_attitude;

        tumble_omega = Eigen::Vector3d(r.tumble_omega[0], r.tumble_omega[1], r.tumble_omega[2]);
        last_gyro_b = Eigen::Vector3d(r.init_gyro_b[0], r.init_gyro_b[1], r.init_gyro_b[2]);
        a_cmd.setZero();
        rcs_state.setZero();

        coast_duration_s = 0.0;
        fdir_safe_hold = false;
        fdir_latched = false;
        healthy_vbs_count = 0;
        fdir_hold_s = 0.0;
        fdir_retries = 0;
        last_blackout_reason = 0;

        // Attitude controller
        rpo::AttitudeConfig<double> att_cfg;
        att_cfg.inertia_diag_kgm2 = Eigen::Vector3d(r.att_J_diag[0], r.att_J_diag[1], r.att_J_diag[2]);
        att_cfg.rw_max_torque_nm = r.att_rw_max_torque;
        att_cfg.rw_max_momentum_nms = r.att_rw_max_momentum;
        att_cfg.kp = r.att_kp;
        att_cfg.kd = r.att_kd;
        att_cfg.dump_gain_nms = r.att_dump_gain;
        rw_ctrl.cfg = att_cfg;

        // Actuators
        pwpf.cfg.km = r.pwpf_km;
        pwpf.cfg.tau_m_s = r.pwpf_tau_m_s;
        pwpf.cfg.u_on = r.pwpf_u_on;
        pwpf.cfg.u_off = r.pwpf_u_off;
        pwpf.cfg.min_impulse_bit_s = r.pwpf_min_impulse_bit_s;
        pwpf.cfg.valve_delay_s = r.pwpf_valve_delay_s;
        pwpf.cfg.substep_dt_s = r.pwpf_substep_dt_s;
        pwpf.max_thrust_n = r.pwpf_max_thrust_n;
        pwpf.reset();

        thruster.tau_s = r.thruster_tau_s;
        thruster.max_accel = r.thruster_max_accel;
        thruster.reset();

        // Guidance
        lqr.init_cw(n_orb);
        rpo::LQRGuidance<double>::Mat36 K_mat;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 6; ++col) {
                K_mat(row, col) = r.K_lqr[row * 6 + col];
            }
        }
        lqr.set_gain(K_mat);

        smc.init_cw(n_orb);
        smc.lam = r.smc_params[0];
        smc.k_switch = r.smc_params[1];
        smc.phi_bl = r.smc_params[2];

        glide.init_cw(n_orb);
        glide.slope_a = r.glide_params[0];
        glide.v_min = r.glide_params[1];
        glide.k_v = r.glide_params[2];
        glide.r_term = r.glide_params[3];
        glide.kp_term = r.glide_params[4];
        glide.kd_term = r.glide_params[5];

        // Navigation filters
        mekf.imu_cfg.rate_hz = static_cast<int>(std::llround(r.imu_rate_hz));
        mekf.imu_cfg.gyro_noise_std_rads = r.imu_gyro_noise_std;
        mekf.imu_cfg.gyro_bias_rw_std = r.imu_gyro_bias_rw;
        mekf.imu_cfg.gyro_bias_tau_s = r.imu_gyro_bias_tau;
        mekf.imu_cfg.accel_noise_std_mps2 = r.imu_accel_noise_std;
        mekf.imu_cfg.accel_bias_rw_std = r.imu_accel_bias_rw;
        mekf.imu_cfg.accel_bias_tau_s = r.imu_accel_bias_tau;

        mekf.cfg.gating_enabled = (r.gating_enabled != 0);
        mekf.cfg.sun_blackout_enabled = (r.sun_blackout_enabled != 0);
        mekf.cfg.q_pos_floor = r.mekf_q_pos_floor;
        mekf.cfg.q_vel_floor = r.mekf_q_vel_floor;
        mekf.cfg.chi2_gate_3dof = r.mekf_chi2_3dof;
        mekf.cfg.chi2_gate_6dof = r.mekf_chi2_6dof;
        mekf.cfg.close_vbs_range_m = r.mekf_close_vbs_range_m;

        rpo::MEKF15<double>::Mat15 P0_mekf = rpo::MEKF15<double>::Mat15::Zero();
        for (int i = 0; i < 15; ++i) {
            P0_mekf(i, i) = r.P0_diag[i];
        }
        const Eigen::Vector3d rho0(r.rho_hat0[0], r.rho_hat0[1], r.rho_hat0[2]);
        const Eigen::Vector3d v0(r.v_hat0[0], r.v_hat0[1], r.v_hat0[2]);
        const Eigen::Vector4d q0(r.q_hat0[0], r.q_hat0[1], r.q_hat0[2], r.q_hat0[3]);
        mekf.init(n_orb, rho0, v0, q0, &P0_mekf);

        for (int row = 0; row < 9; ++row) {
            ekf9.x(row) = r.ekf9_x0[row];
            for (int col = 0; col < 9; ++col) {
                ekf9.Phi(row, col) = r.ekf9_Phi[row * 9 + col];
                ekf9.Qd(row, col) = r.ekf9_Qd[row * 9 + col];
                ekf9.P(row, col) = r.ekf9_P0[row * 9 + col];
            }
            for (int col = 0; col < 3; ++col) {
                ekf9.Bd(row, col) = r.ekf9_Bd[row * 3 + col];
            }
        }
        ekf9.chi2_threshold = r.ekf9_chi2_thresh;
        ekf9.gating_enabled = (r.gating_enabled != 0);
    }

    void run_step(const StepRequest& req, StepResponse& resp) {
        std::memset(&resp, 0, sizeof(resp));
        resp.magic = kProtoMagic;
        resp.status = 0;
        resp.nis = std::numeric_limits<double>::quiet_NaN();

        const auto t0 = std::chrono::steady_clock::now();

        // 1. Fold prior step's IMU/dynamics prediction to start of current step
        if (nav_mode == 1 && req.has_imu != 0) {
            const Eigen::Vector3d gyro_b(req.gyro_b[0], req.gyro_b[1], req.gyro_b[2]);
            const Eigen::Vector3d accel_b(req.accel_b[0], req.accel_b[1], req.accel_b[2]);
            mekf.predict(gyro_b, accel_b, req.dt_s);
            last_gyro_b = gyro_b;
        } else if (nav_mode == 0 && req.has_ekf_a_prev != 0) {
            const Eigen::Vector3d a_prev(
                req.a_act_prev_ekf9[0], req.a_act_prev_ekf9[1], req.a_act_prev_ekf9[2]
            );
            ekf9.predict(a_prev);
        }

        auto extract_state = [&](Eigen::Matrix<double, 9, 1>& x_out, Eigen::Matrix<double, 9, 1>& p_out) {
            if (nav_mode == 1) {
                x_out = mekf.x9();
                p_out = mekf.p_std9();
            } else {
                x_out = ekf9.x;
                for (int i = 0; i < 9; ++i) {
                    p_out(i) = std::sqrt(std::max(ekf9.P(i, i), 0.0));
                }
            }
        };

        Eigen::Matrix<double, 9, 1> x_hat;
        Eigen::Matrix<double, 9, 1> p_std;
        extract_state(x_hat, p_std);

        Eigen::Matrix3d C;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                C(r, c) = req.C_lvlh_from_eci[r * 3 + c];
            }
        }
        const rpo::PortState<double> port{
            Eigen::Vector3d(req.port_pos[0], req.port_pos[1], req.port_pos[2]),
            Eigen::Vector3d(req.port_vel[0], req.port_vel[1], req.port_vel[2])
        };
        const Eigen::Vector4d q_bi_truth(
            req.q_bi_truth[0], req.q_bi_truth[1], req.q_bi_truth[2], req.q_bi_truth[3]
        );
        const Eigen::Vector3d omega_b_truth(
            req.omega_b_truth[0], req.omega_b_truth[1], req.omega_b_truth[2]
        );
        const Eigen::Vector3d h_rw(req.h_rw[0], req.h_rw[1], req.h_rw[2]);

        // 2. Pre-update desired docking attitude (matches rpo/sim.py:237)
        Eigen::Vector4d q_des_bi;
        Eigen::Vector3d w_des_b;
        if (dof_mode == 1) {
            const auto des = rpo::desired_docking_attitude(
                Eigen::Vector3d(x_hat.head<3>()), port.pos_lvlh, tumble_omega, C, n_orb
            );
            q_des_bi = des.q_des_bi;
            w_des_b = des.omega_des_b;
        } else {
            q_des_bi = q_bi_truth;
            w_des_b.setZero();
        }

        // 3. Measurement update
        bool accepted = false;
        if (req.meas_type != 0) {
            if (nav_mode == 1) {
                rpo::MEKF15<double>::UpdateResult upd{false, 0.0};
                if (req.meas_type == 1) {
                    const Eigen::Vector3d z3(req.z[0], req.z[1], req.z[2]);
                    Eigen::Matrix3d R3;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            R3(r, c) = req.R_mat[r * 6 + c];
                        }
                    }
                    upd = mekf.update_gps(z3, R3);
                } else if (req.meas_type == 2) {
                    const Eigen::Vector3d z3(req.z[0], req.z[1], req.z[2]);
                    Eigen::Matrix3d R3;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            R3(r, c) = req.R_mat[r * 6 + c];
                        }
                    }
                    upd = mekf.update_lidar(z3, R3);
                } else if (req.meas_type == 3) {
                    const Eigen::Vector3d zp(req.z[0], req.z[1], req.z[2]);
                    const Eigen::Vector4d zq(req.z[3], req.z[4], req.z[5], req.z[6]);
                    Eigen::Matrix<double, 6, 6> R6;
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) {
                            R6(r, c) = req.R_mat[r * 6 + c];
                        }
                    }
                    upd = mekf.update_vbs(zp, zq, R6);
                }
                resp.nis = upd.nis;
                accepted = upd.accepted;
                extract_state(x_hat, p_std);
            } else if (req.meas_type == 2) {
                const Eigen::Vector3d z3(req.z[0], req.z[1], req.z[2]);
                Eigen::Matrix3d R3;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        R3(r, c) = req.R_mat[r * 6 + c];
                    }
                }
                const auto upd = ekf9.update(z3, R3);
                resp.nis = upd.nis;
                accepted = upd.accepted;
                extract_state(x_hat, p_std);
            }
        }

        // 4. FDIR Blind-Coast Safe Hold state machine (nav_mode == MEKF15)
        // sensor_mode: 0=FAR_GPS, 1=MID_LIDAR, 2=CLOSE_VBS, 3=COAST_IMU
        // blackout_reason: 0=NONE, 1=FOV_UNLOCKED, 2=SUN_GLARE, 3=ECLIPSE, 4=GLARE_DROPOUT
        if (nav_mode == 1) {
            if (req.sensor_mode == 3) {
                coast_duration_s += req.dt_s;
                fdir_hold_s = 0.0;
                if (req.blackout_reason == 2 || req.blackout_reason == 3) {
                    healthy_vbs_count = 0;
                }
                if (req.blackout_reason != 0) {
                    last_blackout_reason = req.blackout_reason;
                }
                const double est_range = x_hat.head<3>().norm();
                const double trigger_s =
                    (last_blackout_reason == 2 || last_blackout_reason == 3) ? 1.0 : 1.5;
                if (est_range < mekf.cfg.close_vbs_range_m && coast_duration_s >= trigger_s) {
                    fdir_safe_hold = true;
                    if (last_blackout_reason == 2 || last_blackout_reason == 3) {
                        fdir_latched = true;
                    }
                }
            } else {
                coast_duration_s = 0.0;
                last_blackout_reason = 0;
                if (fdir_latched) {
                    if (req.sensor_mode == 2 && accepted) {
                        ++healthy_vbs_count;
                        if (healthy_vbs_count >= 5) {
                            fdir_latched = false;
                            fdir_safe_hold = false;
                            healthy_vbs_count = 0;
                            fdir_hold_s = 0.0;
                        }
                    } else if (req.sensor_mode == 1 && x_hat.head<3>().norm() >= 28.0) {
                        fdir_hold_s += req.dt_s;
                        if (fdir_hold_s >= 15.0 && fdir_retries < 1) {
                            ++fdir_retries;
                            fdir_latched = false;
                            fdir_safe_hold = false;
                            healthy_vbs_count = 0;
                            fdir_hold_s = 0.0;
                        }
                    } else {
                        fdir_hold_s = 0.0;
                    }
                } else {
                    fdir_safe_hold = false;
                    healthy_vbs_count = 0;
                    fdir_hold_s = 0.0;
                }
            }
        }

        // 5. Guidance
        if (req.run_guidance != 0) {
            if (fdir_safe_hold) {
                a_cmd = rpo::fdir_safe_hold_command(x_hat, n_orb);
            } else if (guidance_law == 0) {
                a_cmd = lqr.command_corridor(x_hat, port);
            } else if (guidance_law == 1) {
                a_cmd = smc.command(x_hat, port);
            } else if (guidance_law == 2) {
                a_cmd = glide.command(x_hat, port);
            } else {
                a_cmd.setZero();
            }
        }

        // 6. Actuation (RW controller + PWPF / Thruster)
        Eigen::Vector3d a_cmd_b = a_cmd;
        Eigen::Vector3d tau_rw = Eigen::Vector3d::Zero();
        Eigen::Vector3d tau_dump = Eigen::Vector3d::Zero();
        double rw_sat_pct = 0.0;
        if (dof_mode == 1) {
            const double h_max = rw_ctrl.cfg.rw_max_momentum_nms;
            rw_sat_pct = std::min(100.0, 100.0 * h_rw.cwiseAbs().maxCoeff() / std::max(h_max, 1e-9));
        }

        if (req.do_actuate != 0) {
            if (dof_mode == 1) {
                rpo::RWCommandResult<double> rw_res;
                if (nav_mode == 1 && provides_attitude != 0) {
                    const Eigen::Vector4d q_hat_bi = rpo::quat_mul(
                        rpo::dcm_to_quat(Eigen::Matrix3d(C.transpose())), mekf.q_hat
                    );
                    const Eigen::Vector3d omega_hat_b = last_gyro_b - mekf.b_g_hat;
                    rw_res = rw_ctrl.command(q_hat_bi, omega_hat_b, h_rw, q_des_bi, w_des_b);
                    a_cmd_b = rpo::quat_to_dcm(mekf.q_hat).transpose() * a_cmd;
                } else {
                    rw_res = rw_ctrl.command(q_bi_truth, omega_b_truth, h_rw, q_des_bi, w_des_b);
                    const Eigen::Matrix3d R_l_from_b = C * rpo::quat_to_dcm(q_bi_truth);
                    a_cmd_b = R_l_from_b.transpose() * a_cmd;
                }
                tau_rw = rw_res.tau_rw;
                tau_dump = rw_res.tau_dump;
                rw_sat_pct = rw_res.rw_saturation_pct;

                if (actuator_mode == 1) {
                    const auto act_res = pwpf.step_substepped(a_cmd_b, req.mass_kg, req.dt_s);
                    resp.n_sub = static_cast<uint8_t>(act_res.n_sub);
                    for (int k = 0; k < act_res.n_sub; ++k) {
                        for (int i = 0; i < 3; ++i) {
                            resp.f_sub_b[k][i] = act_res.f_substeps[k][i];
                        }
                    }
                    rcs_state = act_res.rcs_state;
                } else {
                    const Eigen::Vector3d a_act_b = thruster.step(a_cmd_b, req.dt_s);
                    resp.n_sub = 1;
                    for (int i = 0; i < 3; ++i) {
                        resp.f_sub_b[0][i] = req.mass_kg * a_act_b(i);
                        rcs_state(i) = (a_act_b(i) > 0.0) ? 1 : ((a_act_b(i) < 0.0) ? -1 : 0);
                    }
                }
            } else {
                a_cmd_b = a_cmd;
                if (actuator_mode == 1) {
                    const auto act_res = pwpf.step_substepped(a_cmd, req.mass_kg, req.dt_s);
                    resp.n_sub = static_cast<uint8_t>(act_res.n_sub);
                    for (int k = 0; k < act_res.n_sub; ++k) {
                        for (int i = 0; i < 3; ++i) {
                            resp.f_sub_b[k][i] = act_res.f_substeps[k][i];
                        }
                    }
                    rcs_state = act_res.rcs_state;
                } else {
                    const Eigen::Vector3d a_act_l = thruster.step(a_cmd, req.dt_s);
                    resp.n_sub = 1;
                    for (int i = 0; i < 3; ++i) {
                        resp.f_sub_b[0][i] = req.mass_kg * a_act_l(i);
                        rcs_state(i) = (a_act_l(i) > 0.0) ? 1 : ((a_act_l(i) < 0.0) ? -1 : 0);
                    }
                }
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        resp.exec_us = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
        ) * 1e-3;

        resp.accepted = accepted ? 1 : 0;
        resp.fdir_safe_hold = fdir_safe_hold ? 1 : 0;
        resp.rw_sat_pct = rw_sat_pct;
        resp.pulse_count = static_cast<uint32_t>(pwpf.pulse_count);
        for (int i = 0; i < 3; ++i) {
            resp.rcs_state[i] = rcs_state(i);
            resp.rho_hat[i] = x_hat(i);
            resp.v_hat[i] = x_hat(3 + i);
            resp.b_g_hat[i] = (nav_mode == 1) ? mekf.b_g_hat(i) : 0.0;
            resp.b_a_hat[i] = (nav_mode == 1) ? mekf.b_a_hat(i) : 0.0;
            resp.w_des_b[i] = w_des_b(i);
            resp.a_cmd[i] = a_cmd(i);
            resp.a_cmd_b[i] = a_cmd_b(i);
            resp.tau_rw[i] = tau_rw(i);
            resp.tau_dump[i] = tau_dump(i);
        }
        for (int i = 0; i < 4; ++i) {
            resp.q_hat[i] = (nav_mode == 1) ? mekf.q_hat(i) : ((i == 0) ? 1.0 : 0.0);
            resp.q_des_bi[i] = q_des_bi(i);
        }
        for (int i = 0; i < 9; ++i) {
            resp.p_std9[i] = p_std(i);
        }
    }
};

}  // namespace

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    static FlightComputerState fc;
    static ResetRequest reset_req;
    static ResetAck reset_ack;
    static StepRequest step_req;
    static StepResponse step_resp;

    FrameHeader hdr{};
    while (std::fread(&hdr, sizeof(hdr), 1, stdin) == 1) {
        if (hdr.magic != kProtoMagic) {
            return 2;
        }
        if (hdr.cmd == kCmdShutdown) {
            break;
        }
        if (hdr.cmd == kCmdReset) {
            if (hdr.payload_bytes != sizeof(ResetRequest)) {
                return 3;
            }
            if (std::fread(&reset_req, sizeof(ResetRequest), 1, stdin) != 1) {
                return 4;
            }
            const auto t0 = std::chrono::steady_clock::now();
            fc.apply_reset(reset_req);
            const auto t1 = std::chrono::steady_clock::now();
            reset_ack.magic = kProtoMagic;
            reset_ack.status = 0;
            reset_ack.pad = 0;
            reset_ack.exec_us = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
            ) * 1e-3;
            std::fwrite(&reset_ack, sizeof(reset_ack), 1, stdout);
            std::fflush(stdout);
        } else if (hdr.cmd == kCmdStep) {
            if (hdr.payload_bytes != sizeof(StepRequest)) {
                return 5;
            }
            if (std::fread(&step_req, sizeof(StepRequest), 1, stdin) != 1) {
                return 6;
            }
            fc.run_step(step_req, step_resp);
            std::fwrite(&step_resp, sizeof(step_resp), 1, stdout);
            std::fflush(stdout);
        } else {
            return 7;
        }
    }
    return 0;
}
