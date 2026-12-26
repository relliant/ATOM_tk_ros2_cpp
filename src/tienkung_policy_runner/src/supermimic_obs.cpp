#include "tienkung_policy_runner/supermimic_obs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>

namespace tienkung_policy_runner {
namespace {

float wrap_angle(float angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

}  // namespace

SuperMimicReference::SuperMimicReference()
{
  for (std::size_t i = 0; i < kSuperMimicNumGoalFrames; ++i) {
    root_pos_w[i].setZero();
    root_quat_w[i] = Eigen::Vector4f(1.0F, 0.0F, 0.0F, 0.0F);
    joint_pos[i].setZero();
    joint_vel[i].setZero();
  }
}

Eigen::Vector4f sm_quat_normalize(const Eigen::Vector4f & q_wxyz)
{
  const float n = q_wxyz.norm();
  if (!(n > 1.0e-8F) || !std::isfinite(n)) {
    return Eigen::Vector4f(1.0F, 0.0F, 0.0F, 0.0F);
  }
  return q_wxyz / n;
}

Eigen::Vector4f sm_quat_inv(const Eigen::Vector4f & q_wxyz)
{
  const Eigen::Vector4f q = sm_quat_normalize(q_wxyz);
  return Eigen::Vector4f(q[0], -q[1], -q[2], -q[3]);
}

Eigen::Vector4f sm_quat_mul(const Eigen::Vector4f & q1, const Eigen::Vector4f & q2)
{
  const float w1 = q1[0], x1 = q1[1], y1 = q1[2], z1 = q1[3];
  const float w2 = q2[0], x2 = q2[1], y2 = q2[2], z2 = q2[3];
  return Eigen::Vector4f(
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2);
}

Eigen::Vector3f sm_quat_apply(const Eigen::Vector4f & q_wxyz, const Eigen::Vector3f & v)
{
  const Eigen::Vector4f q = sm_quat_normalize(q_wxyz);
  const Eigen::Vector3f xyz(q[1], q[2], q[3]);
  const Eigen::Vector3f t = 2.0F * xyz.cross(v);
  return v + q[0] * t + xyz.cross(t);
}

Eigen::Vector3f sm_quat_apply_inverse(const Eigen::Vector4f & q_wxyz, const Eigen::Vector3f & v)
{
  return sm_quat_apply(sm_quat_inv(q_wxyz), v);
}

Eigen::Matrix3f sm_matrix_from_quat(const Eigen::Vector4f & q_wxyz)
{
  const Eigen::Vector4f q = sm_quat_normalize(q_wxyz);
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, xz = x * z, yz = y * z;
  const float wx = w * x, wy = w * y, wz = w * z;

  Eigen::Matrix3f R;
  R(0, 0) = 1.0F - 2.0F * (yy + zz);
  R(0, 1) = 2.0F * (xy - wz);
  R(0, 2) = 2.0F * (xz + wy);
  R(1, 0) = 2.0F * (xy + wz);
  R(1, 1) = 1.0F - 2.0F * (xx + zz);
  R(1, 2) = 2.0F * (yz - wx);
  R(2, 0) = 2.0F * (xz - wy);
  R(2, 1) = 2.0F * (yz + wx);
  R(2, 2) = 1.0F - 2.0F * (xx + yy);
  return R;
}

Eigen::Matrix<float, 6, 1> sm_quat_to_rot6d(const Eigen::Vector4f & q_wxyz)
{
  // Matches supermimic.utils.helpers.quat_to_rot6d:
  // matrix_from_quat(quat)[..., :2].flatten(-2, -1) -> row-major first two columns.
  const Eigen::Matrix3f R = sm_matrix_from_quat(q_wxyz);
  Eigen::Matrix<float, 6, 1> out;
  out[0] = R(0, 0);
  out[1] = R(0, 1);
  out[2] = R(1, 0);
  out[3] = R(1, 1);
  out[4] = R(2, 0);
  out[5] = R(2, 1);
  return out;
}

Eigen::Vector4f sm_quat_from_euler_xyz(const Eigen::Vector3f & rpy)
{
  // Extrinsic XYZ = Rz(yaw) * Ry(pitch) * Rx(roll), matching scipy Rotation.from_euler("xyz").
  const float cr = std::cos(rpy[0] * 0.5F);
  const float sr = std::sin(rpy[0] * 0.5F);
  const float cp = std::cos(rpy[1] * 0.5F);
  const float sp = std::sin(rpy[1] * 0.5F);
  const float cy = std::cos(rpy[2] * 0.5F);
  const float sy = std::sin(rpy[2] * 0.5F);
  return sm_quat_normalize(Eigen::Vector4f(
    cr * cp * cy + sr * sp * sy,
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy));
}

float sm_quat_yaw_rad(const Eigen::Vector4f & q_wxyz)
{
  const Eigen::Vector4f q = sm_quat_normalize(q_wxyz);
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float siny_cosp = 2.0F * (w * z + x * y);
  const float cosy_cosp = 1.0F - 2.0F * (y * y + z * z);
  return std::atan2(siny_cosp, cosy_cosp);
}

Eigen::Vector4f sm_quat_from_yaw(float yaw_rad)
{
  return Eigen::Vector4f(std::cos(yaw_rad * 0.5F), 0.0F, 0.0F, std::sin(yaw_rad * 0.5F));
}

Eigen::Vector4f sm_quat_slerp(
  const Eigen::Vector4f & q0_wxyz, const Eigen::Vector4f & q1_wxyz, float alpha)
{
  const float t = std::clamp(alpha, 0.0F, 1.0F);
  const Eigen::Vector4f q0 = sm_quat_normalize(q0_wxyz);
  Eigen::Vector4f q1 = sm_quat_normalize(q1_wxyz);
  float dot = q0.dot(q1);
  if (dot < 0.0F) {
    q1 = -q1;
    dot = -dot;
  }
  if (dot > 0.9995F) {
    return sm_quat_normalize(q0 + t * (q1 - q0));
  }
  const float theta_0 = std::acos(std::clamp(dot, -1.0F, 1.0F));
  const float sin_theta_0 = std::sin(theta_0);
  const float theta = theta_0 * t;
  const float s0 = std::cos(theta) - dot * std::sin(theta) / sin_theta_0;
  const float s1 = std::sin(theta) / sin_theta_0;
  return sm_quat_normalize(s0 * q0 + s1 * q1);
}

float sm_quat_angle_diff(const Eigen::Vector4f & q0_wxyz, const Eigen::Vector4f & q1_wxyz)
{
  const float dot = std::clamp(
    std::abs(sm_quat_normalize(q0_wxyz).dot(sm_quat_normalize(q1_wxyz))), 0.0F, 1.0F);
  return 2.0F * std::acos(dot);
}

SuperMimicReference build_standing_supermimic_reference(
  const std::vector<float> & default_dof_pos,
  float yaw_rad,
  float standing_height_m)
{
  if (default_dof_pos.size() != kSuperMimicNumJoints) {
    throw std::runtime_error("default_dof_pos must have 30 elements for SuperMimic Walker");
  }
  SuperMimicReference ref;
  ref.valid = true;
  const Eigen::Vector4f q = sm_quat_from_yaw(wrap_angle(yaw_rad));
  const Eigen::Map<const Eigen::Matrix<float, kSuperMimicNumJoints, 1>> qj(default_dof_pos.data());
  for (std::size_t i = 0; i < kSuperMimicNumGoalFrames; ++i) {
    ref.root_pos_w[i] = Eigen::Vector3f(0.0F, 0.0F, standing_height_m);
    ref.root_quat_w[i] = q;
    ref.joint_pos[i] = qj;
    ref.joint_vel[i].setZero();
  }
  return ref;
}

SuperMimicReference align_supermimic_reference_yaw(
  const SuperMimicReference & ref,
  float yaw_offset_rad)
{
  SuperMimicReference out = ref;
  const Eigen::Vector4f q_yaw = sm_quat_from_yaw(yaw_offset_rad);
  for (std::size_t i = 0; i < kSuperMimicNumGoalFrames; ++i) {
    out.root_pos_w[i] = sm_quat_apply(q_yaw, ref.root_pos_w[i]);
    out.root_quat_w[i] = sm_quat_normalize(sm_quat_mul(q_yaw, ref.root_quat_w[i]));
  }
  out.root_lin_vel_w = sm_quat_apply(q_yaw, ref.root_lin_vel_w);
  out.root_ang_vel_w = sm_quat_apply(q_yaw, ref.root_ang_vel_w);
  return out;
}

SuperMimicReference interpolate_supermimic_reference(
  const SuperMimicReference & start,
  const SuperMimicReference & target,
  float alpha)
{
  const float t = std::clamp(alpha, 0.0F, 1.0F);
  SuperMimicReference out;
  out.valid = target.valid;
  out.gmr_pose_aligned = target.gmr_pose_aligned;
  out.segment_start = false;
  out.timestamp_sec = target.timestamp_sec;
  for (std::size_t i = 0; i < kSuperMimicNumGoalFrames; ++i) {
    out.root_pos_w[i] = (1.0F - t) * start.root_pos_w[i] + t * target.root_pos_w[i];
    out.root_quat_w[i] = sm_quat_slerp(start.root_quat_w[i], target.root_quat_w[i], t);
    out.joint_pos[i] = (1.0F - t) * start.joint_pos[i] + t * target.joint_pos[i];
    out.joint_vel[i] = (1.0F - t) * start.joint_vel[i] + t * target.joint_vel[i];
  }
  out.root_lin_vel_w = (1.0F - t) * start.root_lin_vel_w + t * target.root_lin_vel_w;
  out.root_ang_vel_w = (1.0F - t) * start.root_ang_vel_w + t * target.root_ang_vel_w;
  return out;
}

Eigen::VectorXf build_supermimic_observation(
  float root_z,
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_lin_vel_b,
  const Eigen::Vector3f & root_ang_vel_b,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  const SuperMimicReference & reference)
{
  if (joint_pos.size() != static_cast<Eigen::Index>(kSuperMimicNumJoints) ||
    joint_vel.size() != static_cast<Eigen::Index>(kSuperMimicNumJoints))
  {
    throw std::runtime_error("SuperMimic observation requires 30 joint positions and velocities");
  }

  Eigen::VectorXf obs(kSuperMimicObsDim);
  const Eigen::Vector4f q_robot = sm_quat_normalize(root_quat_wxyz);
  const Eigen::Vector4f q_robot_inv = Eigen::Vector4f(q_robot[0], -q_robot[1], -q_robot[2], -q_robot[3]);
  const Eigen::Vector3f g_b = sm_quat_apply(q_robot_inv, Eigen::Vector3f(0.0F, 0.0F, -1.0F));

  // rep_state (70): [z(1), g_b(3), v_b(3), w_b(3), qj(30), vj(30)]
  obs[0] = root_z;
  obs.segment<3>(1) = g_b;
  obs.segment<3>(4) = root_lin_vel_b;
  obs.segment<3>(7) = root_ang_vel_b;
  obs.segment(10, static_cast<Eigen::Index>(kSuperMimicNumJoints)) = joint_pos;
  obs.segment(40, static_cast<Eigen::Index>(kSuperMimicNumJoints)) = joint_vel;

  // goal (660): [refs_0..9 (qj(30), vj(30)), rel_ori_rot6d_0..9 (6)]
  Eigen::Index cursor = static_cast<Eigen::Index>(kSuperMimicStateDim);
  for (std::size_t k = 0; k < kSuperMimicNumGoalFrames; ++k) {
    obs.segment(cursor, static_cast<Eigen::Index>(kSuperMimicNumJoints)) = reference.joint_pos[k];
    cursor += static_cast<Eigen::Index>(kSuperMimicNumJoints);
    obs.segment(cursor, static_cast<Eigen::Index>(kSuperMimicNumJoints)) = reference.joint_vel[k];
    cursor += static_cast<Eigen::Index>(kSuperMimicNumJoints);
  }
  for (std::size_t k = 0; k < kSuperMimicNumGoalFrames; ++k) {
    const Eigen::Vector4f q_rel = sm_quat_mul(q_robot_inv, sm_quat_normalize(reference.root_quat_w[k]));
    obs.segment<6>(cursor) = sm_quat_to_rot6d(q_rel);
    cursor += 6;
  }

  return obs;
}

Eigen::VectorXf build_supermimic_observation_world(
  const Eigen::Vector3f & root_pos_w,
  const Eigen::Vector4f & root_quat_wxyz,
  const Eigen::Vector3f & root_lin_vel_w,
  const Eigen::Vector3f & root_ang_vel_w,
  const Eigen::VectorXf & joint_pos,
  const Eigen::VectorXf & joint_vel,
  const SuperMimicReference & reference)
{
  const Eigen::Vector4f q_inv = sm_quat_inv(root_quat_wxyz);
  const Eigen::Vector3f v_b = sm_quat_apply(q_inv, root_lin_vel_w);
  const Eigen::Vector3f w_b = sm_quat_apply(q_inv, root_ang_vel_w);
  return build_supermimic_observation(
    root_pos_w[2], root_quat_wxyz, v_b, w_b, joint_pos, joint_vel, reference);
}

}  // namespace tienkung_policy_runner
