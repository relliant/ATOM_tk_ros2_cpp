#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace tienkung_policy_runner {

inline constexpr std::size_t kSuperMimicNumJoints = 30;
inline constexpr std::size_t kSuperMimicNumGoalFrames = 10;
inline constexpr std::size_t kSuperMimicGoalFrameStride = 5;
inline constexpr std::size_t kSuperMimicStateDim = 10 + 2 * kSuperMimicNumJoints;  // 70
inline constexpr std::size_t kSuperMimicGoalContentDim =
  kSuperMimicNumGoalFrames * 2 * kSuperMimicNumJoints;  // 600
inline constexpr std::size_t kSuperMimicGoalOriDim = kSuperMimicNumGoalFrames * 6;  // 60
inline constexpr std::size_t kSuperMimicGoalDim =
  kSuperMimicGoalContentDim + kSuperMimicGoalOriDim;  // 660
inline constexpr std::size_t kSuperMimicObsDim =
  kSuperMimicStateDim + kSuperMimicGoalDim;  // 730
inline constexpr float kSuperMimicDefaultStandingHeight = 0.89F;

inline constexpr std::array<std::size_t, kSuperMimicNumGoalFrames> kSuperMimicGoalOffsets = {
  0, 5, 10, 15, 20, 25, 30, 35, 40, 45
};

struct SuperMimicReference {
  bool valid{false};
  bool gmr_pose_aligned{false};
  bool segment_start{false};
  double timestamp_sec{0.0};
  std::array<Eigen::Vector3f, kSuperMimicNumGoalFrames> root_pos_w{};
  // Stored in wxyz order to match SuperMimic / MuJoCo directly.
  std::array<Eigen::Vector4f, kSuperMimicNumGoalFrames> root_quat_w{};
  std::array<Eigen::Matrix<float, kSuperMimicNumJoints, 1>, kSuperMimicNumGoalFrames> joint_pos{};
  std::array<Eigen::Matrix<float, kSuperMimicNumJoints, 1>, kSuperMimicNumGoalFrames> joint_vel{};
  Eigen::Vector3f root_lin_vel_w{Eigen::Vector3f::Zero()};
  Eigen::Vector3f root_ang_vel_w{Eigen::Vector3f::Zero()};

  SuperMimicReference();
};

// All quaternion arguments use SuperMimic/MuJoCo wxyz ordering.
Eigen::Vector4f sm_quat_normalize(const Eigen::Vector4f & q_wxyz);
Eigen::Vector4f sm_quat_inv(const Eigen::Vector4f & q_wxyz);
Eigen::Vector4f sm_quat_mul(const Eigen::Vector4f & q1_wxyz, const Eigen::Vector4f & q2_wxyz);
Eigen::Vector3f sm_quat_apply(const Eigen::Vector4f & q_wxyz, const Eigen::Vector3f & v);
Eigen::Vector3f sm_quat_apply_inverse(const Eigen::Vector4f & q_wxyz, const Eigen::Vector3f & v);
Eigen::Matrix3f sm_matrix_from_quat(const Eigen::Vector4f & q_wxyz);
// First two columns of R flattened row-major: [R00, R01, R10, R11, R20, R21].
Eigen::Matrix<float, 6, 1> sm_quat_to_rot6d(const Eigen::Vector4f & q_wxyz);
// Convert intrinsic XYZ Euler (roll, pitch, yaw) to wxyz quaternion.
Eigen::Vector4f sm_quat_from_euler_xyz(const Eigen::Vector3f & rpy);
float sm_quat_yaw_rad(const Eigen::Vector4f & q_wxyz);
Eigen::Vector4f sm_quat_from_yaw(float yaw_rad);
Eigen::Vector4f sm_quat_slerp(
  const Eigen::Vector4f & q0_wxyz, const Eigen::Vector4f & q1_wxyz, float alpha);
// Shortest-arc angle between unit quaternions in [0, pi].
float sm_quat_angle_diff(const Eigen::Vector4f & q0_wxyz, const Eigen::Vector4f & q1_wxyz);

SuperMimicReference build_standing_supermimic_reference(
  const std::vector<float> & default_dof_pos,
  float yaw_rad = 0.0F,
  float standing_height_m = kSuperMimicDefaultStandingHeight);

SuperMimicReference align_supermimic_reference_yaw(
  const SuperMimicReference & ref,
  float yaw_offset_rad);

SuperMimicReference interpolate_supermimic_reference(
  const SuperMimicReference & start,
  const SuperMimicReference & target,
  float alpha);

// Exact match to supermimic.walker.runtime.reference.motion_observation:
// rep_state = [z(1), g_b(3), v_b(3), w_b(3), qj(30), vj(30)] (70)
// goal = [refs_0..9 (qj(30), vj(30)), rel_ori_rot6d_0..9 (6)] (660)
Eigen::VectorXf build_supermimic_observation(
  float root_z,
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_lin_vel_b,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  const SuperMimicReference & reference);

// Convenience wrapper taking full world-frame state matching motion_observation(state, window).
Eigen::VectorXf build_supermimic_observation_world(
  const Eigen::Vector3f & root_pos_w,
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_lin_vel_w,
  const Eigen::Vector3f & root_ang_vel_w,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  const SuperMimicReference & reference);

}  // namespace tienkung_policy_runner
