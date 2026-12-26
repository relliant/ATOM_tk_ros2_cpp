#pragma once

#include <string>

#include <Eigen/Core>

namespace tienkung_policy_runner {

enum class StateEstimatorMode {
  Odometry,
  OdometryWithFkFallback,
  FkStance,
  FixedStanding,
};

StateEstimatorMode parse_state_estimator_mode(const std::string & mode);
const char * state_estimator_mode_name(StateEstimatorMode mode) noexcept;

struct SuperMimicEstimatorConfig {
  StateEstimatorMode mode{StateEstimatorMode::OdometryWithFkFallback};
  double odom_timeout_sec{0.15};
  bool odom_velocity_in_world{false};
  float odom_z_offset_m{0.0F};
  float standing_height_m{0.89F};
  float z_min_m{0.35F};
  float z_max_m{1.25F};
  float max_abs_vel_mps{4.0F};
  float fk_height_alpha{0.35F};
  float fk_velocity_alpha{0.25F};
  float double_support_dz_m{0.02F};
  bool allow_fixed_standing_in_production{false};
};

struct SuperMimicEstimatedState {
  float root_z{0.89F};
  Eigen::Vector3f root_lin_vel_b{Eigen::Vector3f::Zero()};
  bool valid{false};
  bool used_fk_fallback{false};
  bool used_odometry{false};
  float left_sole_z_rel{0.0F};
  float right_sole_z_rel{0.0F};
};

struct WalkerLegFkResult {
  Eigen::Vector3f left_ankle_pos_b{Eigen::Vector3f::Zero()};
  Eigen::Vector3f right_ankle_pos_b{Eigen::Vector3f::Zero()};
  float left_lowest_sole_z_w{0.0F};
  float right_lowest_sole_z_w{0.0F};
  float pelvis_height_m{0.89F};
  Eigen::Vector3f stance_vel_b{Eigen::Vector3f::Zero()};
};

// Exact analytical FK + Jacobian for the 30-DoF Walker Tienkung EI legs
// (derived directly from the MJCF used to train baseline_s4_pdv2_34k_20261226).
WalkerLegFkResult compute_walker_leg_fk(
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  float double_support_dz_m = 0.02F);

class SuperMimicStateEstimator {
public:
  explicit SuperMimicStateEstimator(const SuperMimicEstimatorConfig & config = {});

  void reset();

  void ingest_odometry(
    const Eigen::Vector3f & position_w,
    const Eigen::Vector3f & linear_velocity,
    double stamp_sec);

  SuperMimicEstimatedState estimate(
    double now_sec,
    const Eigen::Vector4f & root_quat_wxyz,
    const Eigen::Vector3f & root_ang_vel_b,
    const Eigen::VectorXf & joint_pos,
    const Eigen::VectorXf & joint_vel);

  const SuperMimicEstimatorConfig & config() const noexcept { return config_; }

private:
  SuperMimicEstimatorConfig config_;
  bool has_odom_{false};
  double odom_timestamp_sec_{0.0};
  Eigen::Vector3f odom_pos_w_{Eigen::Vector3f::Zero()};
  Eigen::Vector3f odom_lin_vel_{Eigen::Vector3f::Zero()};

  bool fk_initialized_{false};
  float filtered_z_{0.89F};
  Eigen::Vector3f filtered_v_b_{Eigen::Vector3f::Zero()};
};

}  // namespace tienkung_policy_runner
