#include "tienkung_policy_runner/supermimic_state_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>

#include "tienkung_policy_runner/supermimic_obs.hpp"

namespace tienkung_policy_runner {
namespace {

struct LegJointDesc {
  Eigen::Vector3f offset;
  Eigen::Vector3f axis;
};

// Extracted verbatim from WalkerSimulation MJCF (baseline_s4_pdv2_34k_20261226).
const std::array<LegJointDesc, 6> & kLeftLegChain()
{
  static const std::array<LegJointDesc, 6> chain = {{
    {Eigen::Vector3f(0.0F, 0.028F, -0.0857F), Eigen::Vector3f::UnitX()},        // hip_roll_l
    {Eigen::Vector3f(0.0F, 0.122F, -0.046F), Eigen::Vector3f::UnitY()},         // hip_pitch_l
    {Eigen::Vector3f(0.0F, -0.00015F, -0.0987F), Eigen::Vector3f::UnitZ()},     // hip_yaw_l
    {Eigen::Vector3f(0.0F, 0.00010715F, -0.3013F), Eigen::Vector3f::UnitY()},   // knee_pitch_l
    {Eigen::Vector3f(0.0F, 0.0F, -0.4F), Eigen::Vector3f::UnitY()},             // ankle_pitch_l
    {Eigen::Vector3f(0.0F, 0.0F, 0.0F), Eigen::Vector3f::UnitX()},              // ankle_roll_l
  }};
  return chain;
}

const std::array<LegJointDesc, 6> & kRightLegChain()
{
  static const std::array<LegJointDesc, 6> chain = {{
    {Eigen::Vector3f(0.0F, -0.028F, -0.0857F), Eigen::Vector3f::UnitX()},       // hip_roll_r
    {Eigen::Vector3f(0.0F, -0.122F, -0.046F), Eigen::Vector3f::UnitY()},        // hip_pitch_r
    {Eigen::Vector3f(0.0F, 0.0F, -0.0987F), Eigen::Vector3f::UnitZ()},          // hip_yaw_r
    {Eigen::Vector3f(0.0F, 9.9938e-5F, -0.3013F), Eigen::Vector3f::UnitY()},    // knee_pitch_r
    {Eigen::Vector3f(0.0F, 0.00099989F, -0.4F), Eigen::Vector3f::UnitY()},      // ankle_pitch_r
    {Eigen::Vector3f(0.0F, 0.0F, 0.0F), Eigen::Vector3f::UnitX()},              // ankle_roll_r
  }};
  return chain;
}

// Foot cylinder geometry in ankle_roll frame:
// pos=[0.035, +-0.025, -0.042], axis=X, half_len=0.115, radius=0.015 => bottom z=-0.057.
const std::array<Eigen::Vector3f, 4> & kSoleContactPoints()
{
  static const std::array<Eigen::Vector3f, 4> points = {{
    Eigen::Vector3f(0.150F, 0.025F, -0.057F),
    Eigen::Vector3f(-0.080F, 0.025F, -0.057F),
    Eigen::Vector3f(0.150F, -0.025F, -0.057F),
    Eigen::Vector3f(-0.080F, -0.025F, -0.057F),
  }};
  return points;
}

Eigen::Matrix3f axis_angle_rot(const Eigen::Vector3f & axis, float angle)
{
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
  if (axis.x() > 0.5F) {
    R(1, 1) = c;
    R(1, 2) = -s;
    R(2, 1) = s;
    R(2, 2) = c;
  } else if (axis.y() > 0.5F) {
    R(0, 0) = c;
    R(0, 2) = s;
    R(2, 0) = -s;
    R(2, 2) = c;
  } else {
    R(0, 0) = c;
    R(0, 1) = -s;
    R(1, 0) = s;
    R(1, 1) = c;
  }
  return R;
}

struct SingleLegKinematics {
  Eigen::Vector3f ankle_pos_b{Eigen::Vector3f::Zero()};
  float lowest_sole_z_w{0.0F};
  Eigen::Vector3f estimated_base_vel_b{Eigen::Vector3f::Zero()};
};

SingleLegKinematics eval_leg(
  const std::array<LegJointDesc, 6> & chain,
  const Eigen::Matrix3f & R_wb,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::Matrix<float, 6, 1> & q,
  const Eigen::Matrix<float, 6, 1> & qd)
{
  std::array<Eigen::Vector3f, 6> j_pos;
  std::array<Eigen::Vector3f, 6> j_axis;
  Eigen::Vector3f p = Eigen::Vector3f::Zero();
  Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
  for (std::size_t i = 0; i < 6; ++i) {
    p += R * chain[i].offset;
    j_pos[i] = p;
    j_axis[i] = R * chain[i].axis;
    R = R * axis_angle_rot(chain[i].axis, q[static_cast<Eigen::Index>(i)]);
  }

  const auto contacts = kSoleContactPoints();
  float lowest_z_w = 1.0e9F;
  Eigen::Vector3f lowest_contact_b = p;
  for (const auto & c_local : contacts) {
    const Eigen::Vector3f c_b = p + R * c_local;
    const float z_w = (R_wb.row(2) * c_b)(0);
    if (z_w < lowest_z_w) {
      lowest_z_w = z_w;
      lowest_contact_b = c_b;
    }
  }

  // Linear velocity of the lowest contact point relative to pelvis, in pelvis frame.
  Eigen::Vector3f v_contact_rel_b = Eigen::Vector3f::Zero();
  for (std::size_t i = 0; i < 6; ++i) {
    const Eigen::Vector3f col = j_axis[i].cross(lowest_contact_b - j_pos[i]);
    v_contact_rel_b += col * qd[static_cast<Eigen::Index>(i)];
  }
  // Zero world velocity at stance contact: v_b + w_b x p_c_b + v_c_rel_b = 0.
  SingleLegKinematics out;
  out.ankle_pos_b = p;
  out.lowest_sole_z_w = lowest_z_w;
  out.estimated_base_vel_b = -(v_contact_rel_b + root_ang_vel_b.cross(lowest_contact_b));
  return out;
}

Eigen::Vector3f clamp_vec(const Eigen::Vector3f & v, float limit)
{
  return v.cwiseMax(-limit).cwiseMin(limit);
}

}  // namespace

StateEstimatorMode parse_state_estimator_mode(const std::string & mode)
{
  if (mode == "odometry") {
    return StateEstimatorMode::Odometry;
  }
  if (mode == "odometry_with_fk_fallback") {
    return StateEstimatorMode::OdometryWithFkFallback;
  }
  if (mode == "fk_stance") {
    return StateEstimatorMode::FkStance;
  }
  if (mode == "fixed_standing") {
    return StateEstimatorMode::FixedStanding;
  }
  throw std::runtime_error("Unsupported supermimic estimator mode: " + mode);
}

const char * state_estimator_mode_name(StateEstimatorMode mode) noexcept
{
  switch (mode) {
    case StateEstimatorMode::Odometry:
      return "odometry";
    case StateEstimatorMode::OdometryWithFkFallback:
      return "odometry_with_fk_fallback";
    case StateEstimatorMode::FkStance:
      return "fk_stance";
    case StateEstimatorMode::FixedStanding:
      return "fixed_standing";
  }
  return "unknown";
}

WalkerLegFkResult compute_walker_leg_fk(
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  float double_support_dz_m)
{
  if (joint_pos.size() < 12 || joint_vel.size() < 12) {
    throw std::runtime_error("compute_walker_leg_fk requires at least 12 leg joints");
  }
  const Eigen::Matrix3f R_wb = sm_matrix_from_quat(root_quat_wxyz);
  const auto left = eval_leg(
    kLeftLegChain(), R_wb, root_ang_vel_b,
    joint_pos.segment<6>(0), joint_vel.segment<6>(0));
  const auto right = eval_leg(
    kRightLegChain(), R_wb, root_ang_vel_b,
    joint_pos.segment<6>(6), joint_vel.segment<6>(6));

  WalkerLegFkResult out;
  out.left_ankle_pos_b = left.ankle_pos_b;
  out.right_ankle_pos_b = right.ankle_pos_b;
  out.left_lowest_sole_z_w = left.lowest_sole_z_w;
  out.right_lowest_sole_z_w = right.lowest_sole_z_w;
  out.pelvis_height_m = -std::min(left.lowest_sole_z_w, right.lowest_sole_z_w);

  // Lower foot receives larger stance weight. Smoothly blends during double support.
  const float dz = std::max(1.0e-4F, double_support_dz_m);
  const float w_right = std::clamp(
    0.5F + (left.lowest_sole_z_w - right.lowest_sole_z_w) / (2.0F * dz), 0.0F, 1.0F);
  out.stance_vel_b = (1.0F - w_right) * left.estimated_base_vel_b +
    w_right * right.estimated_base_vel_b;
  return out;
}

SuperMimicStateEstimator::SuperMimicStateEstimator(const SuperMimicEstimatorConfig & config)
: config_(config),
  filtered_z_(config.standing_height_m)
{
  if (!(config_.z_min_m > 0.0F) || !(config_.z_max_m > config_.z_min_m)) {
    throw std::runtime_error("Invalid state estimator height bounds");
  }
  if (!(config_.max_abs_vel_mps > 0.0F) || !std::isfinite(config_.max_abs_vel_mps)) {
    throw std::runtime_error("Invalid state estimator velocity bound");
  }
  if (!(config_.odom_timeout_sec > 0.0) || !std::isfinite(config_.odom_timeout_sec)) {
    throw std::runtime_error("Invalid state estimator odom_timeout_sec");
  }
  if (!(config_.fk_height_alpha > 0.0F && config_.fk_height_alpha <= 1.0F) ||
    !(config_.fk_velocity_alpha > 0.0F && config_.fk_velocity_alpha <= 1.0F))
  {
    throw std::runtime_error("State estimator filter alphas must lie in (0, 1]");
  }
}

void SuperMimicStateEstimator::reset()
{
  has_odom_ = false;
  odom_timestamp_sec_ = 0.0;
  odom_pos_w_.setZero();
  odom_lin_vel_.setZero();
  fk_initialized_ = false;
  filtered_z_ = config_.standing_height_m;
  filtered_v_b_.setZero();
}

void SuperMimicStateEstimator::ingest_odometry(
  const Eigen::Vector3f & position_w,
  const Eigen::Vector3f & linear_velocity,
  double stamp_sec)
{
  if (!position_w.allFinite() || !linear_velocity.allFinite() || !std::isfinite(stamp_sec)) {
    return;
  }
  odom_pos_w_ = position_w;
  odom_lin_vel_ = linear_velocity;
  odom_timestamp_sec_ = stamp_sec;
  has_odom_ = true;
}

SuperMimicEstimatedState SuperMimicStateEstimator::estimate(
  double now_sec,
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel)
{
  SuperMimicEstimatedState out;
  if (!root_quat_wxyz.allFinite() || !root_ang_vel_b.allFinite() ||
    !joint_pos.allFinite() || !joint_vel.allFinite())
  {
    return out;
  }

  const bool odom_fresh = has_odom_ && odom_timestamp_sec_ > 0.0 &&
    (now_sec - odom_timestamp_sec_) <= config_.odom_timeout_sec;

  auto run_fk = [&]() {
      const auto fk = compute_walker_leg_fk(
        root_quat_wxyz, root_ang_vel_b, joint_pos, joint_vel, config_.double_support_dz_m);
      const float z_raw = std::clamp(fk.pelvis_height_m, config_.z_min_m, config_.z_max_m);
      const Eigen::Vector3f v_raw = clamp_vec(fk.stance_vel_b, config_.max_abs_vel_mps);
      if (!fk_initialized_) {
        filtered_z_ = z_raw;
        filtered_v_b_ = v_raw;
        fk_initialized_ = true;
      } else {
        filtered_z_ += config_.fk_height_alpha * (z_raw - filtered_z_);
        filtered_v_b_ += config_.fk_velocity_alpha * (v_raw - filtered_v_b_);
      }
      out.root_z = std::clamp(filtered_z_, config_.z_min_m, config_.z_max_m);
      out.root_lin_vel_b = clamp_vec(filtered_v_b_, config_.max_abs_vel_mps);
      out.left_sole_z_rel = fk.left_lowest_sole_z_w;
      out.right_sole_z_rel = fk.right_lowest_sole_z_w;
      out.valid = std::isfinite(out.root_z) && out.root_lin_vel_b.allFinite();
    };

  if (config_.mode == StateEstimatorMode::FixedStanding) {
    out.root_z = std::clamp(config_.standing_height_m, config_.z_min_m, config_.z_max_m);
    out.root_lin_vel_b.setZero();
    out.valid = true;
    return out;
  }

  if ((config_.mode == StateEstimatorMode::Odometry ||
    config_.mode == StateEstimatorMode::OdometryWithFkFallback) && odom_fresh)
  {
    const Eigen::Vector3f v_b = config_.odom_velocity_in_world ?
      sm_quat_apply_inverse(root_quat_wxyz, odom_lin_vel_) : odom_lin_vel_;
    out.root_z = std::clamp(
      odom_pos_w_[2] + config_.odom_z_offset_m, config_.z_min_m, config_.z_max_m);
    out.root_lin_vel_b = clamp_vec(v_b, config_.max_abs_vel_mps);
    out.used_odometry = true;
    out.valid = std::isfinite(out.root_z) && out.root_lin_vel_b.allFinite();
    return out;
  }

  if (config_.mode == StateEstimatorMode::FkStance) {
    run_fk();
    return out;
  }

  if (config_.mode == StateEstimatorMode::OdometryWithFkFallback) {
    run_fk();
    out.used_fk_fallback = out.valid;
    return out;
  }

  // StateEstimatorMode::Odometry without fresh odometry -> fail closed (valid=false).
  return out;
}

}  // namespace tienkung_policy_runner
