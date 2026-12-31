#include "tienkung_policy_runner/robot_io.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "tienkung_policy_runner/supermimic_obs.hpp"

namespace tienkung_policy_runner {
namespace {

Eigen::VectorXf zeros_or_value(const Eigen::VectorXf & value, Eigen::Index size)
{
  if (value.size() == 0) {
    return Eigen::VectorXf::Zero(size);
  }
  if (value.size() != size) {
    throw std::runtime_error("Command vector has an unexpected size");
  }
  return value;
}

void require_size(const Eigen::VectorXf & value, std::size_t expected, const char * name)
{
  if (value.size() != static_cast<Eigen::Index>(expected)) {
    throw std::runtime_error(std::string(name) + " has an unexpected size");
  }
}

}  // namespace

RobotIo::RobotIo(const RobotConfig & config)
: config_(config),
  calibration_(config),
  transmission_(make_joint_transmission(config.ankle_transmission)),
  raw_position_(Eigen::VectorXf::Zero(config.motor_num)),
  raw_velocity_(Eigen::VectorXf::Zero(config.motor_num)),
  raw_current_(Eigen::VectorXf::Zero(config.motor_num)),
  last_raw_position_(Eigen::VectorXf::Zero(config.motor_num)),
  last_raw_velocity_(Eigen::VectorXf::Zero(config.motor_num)),
  last_raw_current_(Eigen::VectorXf::Zero(config.motor_num)),
  zero_count_(Eigen::VectorXf::Zero(config.motor_num)),
  valid_mask_(config.motor_num, false),
  fixed_arm_valid_mask_(config.fixed_arm_command.ids.size(), false)
{
  state_.dof_position = Eigen::VectorXf::Zero(config.motor_num);
  state_.dof_velocity = Eigen::VectorXf::Zero(config.motor_num);
  state_.dof_torque = Eigen::VectorXf::Zero(config.motor_num);
  state_.fixed_arm_position = Eigen::VectorXf::Constant(
    config.fixed_arm_command.ids.size(), config.fixed_arm_command.position);
}

void RobotIo::ingest_motor_status(const std::vector<MotorSample> & samples)
{
  std::vector<bool> updated_mask(config_.motor_num, false);
  for (const auto & sample : samples) {
    if (!std::isfinite(sample.position) || !std::isfinite(sample.velocity) ||
      !std::isfinite(sample.current))
    {
      continue;
    }
    const auto fixed_arm = std::find(
      config_.fixed_arm_command.ids.begin(), config_.fixed_arm_command.ids.end(), sample.can_id);
    if (fixed_arm != config_.fixed_arm_command.ids.end()) {
      const auto index = static_cast<std::size_t>(
        fixed_arm - config_.fixed_arm_command.ids.begin());
      state_.fixed_arm_position[static_cast<Eigen::Index>(index)] = sample.position;
      fixed_arm_valid_mask_[index] = true;
      continue;
    }
    const auto found = config_.index_by_can_id.find(sample.can_id);
    if (found == config_.index_by_can_id.end()) {
      continue;
    }
    const auto index = static_cast<Eigen::Index>(found->second);
    raw_position_[index] = sample.position;
    raw_velocity_[index] = sample.velocity;
    raw_current_[index] = sample.current;
    updated_mask[found->second] = true;
  }
  calibration_.reject_large_position_jumps(
    raw_position_, raw_velocity_, raw_current_, last_raw_position_, last_raw_velocity_,
    last_raw_current_, updated_mask, valid_mask_);
  last_raw_position_ = raw_position_;
  last_raw_velocity_ = raw_velocity_;
  last_raw_current_ = raw_current_;
  auto calibrated = calibration_.convert_feedback(
    raw_position_, raw_velocity_, raw_current_, zero_count_);
  zero_count_ = calibrated.zero_count;
  auto joint = apply_motor_to_joint(
    {calibrated.position, calibrated.velocity, calibrated.torque},
    config_.ankle_transmission, *transmission_);
  state_.dof_position = std::move(joint.position);
  state_.dof_velocity = std::move(joint.velocity);
  state_.dof_torque = std::move(joint.torque);
}

void RobotIo::ingest_leg_status(
  const std::vector<MotorSample> & samples, double stamp_sec)
{
  ingest_motor_status(samples);
  state_.leg_timestamp_sec = stamp_sec;
  state_.leg_complete = all_valid(config_.leg_indices);
}

void RobotIo::ingest_arm_status(
  const std::vector<MotorSample> & samples, double stamp_sec)
{
  ingest_motor_status(samples);
  state_.arm_timestamp_sec = stamp_sec;
  state_.arm_complete = all_valid(config_.arm_indices);
  state_.fixed_arm_complete = std::all_of(
    fixed_arm_valid_mask_.begin(), fixed_arm_valid_mask_.end(), [](bool valid) {return valid;});
}

void RobotIo::ingest_head_status(
  const std::vector<MotorSample> & samples, double stamp_sec)
{
  ingest_motor_status(samples);
  state_.head_timestamp_sec = stamp_sec;
  state_.head_complete = all_valid(config_.head_indices);
}

void RobotIo::ingest_waist_status(
  const std::vector<MotorSample> & samples, double stamp_sec)
{
  ingest_motor_status(samples);
  state_.waist_timestamp_sec = stamp_sec;
  state_.waist_complete = all_valid(config_.waist_indices);
}

void RobotIo::ingest_imu(
  const Eigen::Vector3f & rpy,
  const Eigen::Vector3f & angular_velocity,
  double stamp_sec)
{
  if (!rpy.allFinite() || !angular_velocity.allFinite()) {
    return;
  }
  state_.rpy = rpy;
  state_.angular_velocity = angular_velocity;
  state_.root_quat_w = sm_quat_from_euler_xyz(rpy);
  state_.has_orientation_quat = false;
  state_.imu_timestamp_sec = stamp_sec;
}

void RobotIo::ingest_imu_full(
  const Eigen::Vector3f & rpy,
  const Eigen::Vector4f & quat_wxyz,
  const Eigen::Vector3f & angular_velocity,
  const Eigen::Vector3f & linear_acceleration,
  double stamp_sec)
{
  if (!rpy.allFinite() || !angular_velocity.allFinite() || !linear_acceleration.allFinite()) {
    return;
  }
  state_.rpy = rpy;
  state_.angular_velocity = angular_velocity;
  state_.linear_acceleration = linear_acceleration;
  const float q_norm = quat_wxyz.allFinite() ? quat_wxyz.norm() : 0.0F;
  if (q_norm > 1.0e-4F) {
    state_.root_quat_w = quat_wxyz / q_norm;
    state_.has_orientation_quat = true;
  } else {
    state_.root_quat_w = sm_quat_from_euler_xyz(rpy);
    state_.has_orientation_quat = false;
  }
  state_.imu_timestamp_sec = stamp_sec;
}

void RobotIo::ingest_joystick(const JoystickCommand & command)
{
  last_joystick_ = command;
}

bool RobotIo::all_valid(const std::vector<int> & indices) const
{
  return std::all_of(indices.begin(), indices.end(), [this](int index) {
      return valid_mask_[static_cast<std::size_t>(index)];
    });
}

BodyState RobotIo::snapshot() const
{
  return state_;
}

const std::optional<JoystickCommand> & RobotIo::last_joystick() const noexcept
{
  return last_joystick_;
}

RobotCommand RobotIo::build_command(
  const Eigen::VectorXf & target_position,
  const Eigen::VectorXf & kp,
  const Eigen::VectorXf & kd,
  const Eigen::VectorXf & target_velocity,
  const Eigen::VectorXf & torque,
  const Eigen::VectorXf & fixed_arm_target_position) const
{
  require_size(target_position, config_.motor_num, "target_position");
  require_size(kp, config_.motor_num, "kp");
  require_size(kd, config_.motor_num, "kd");
  const auto velocity = zeros_or_value(target_velocity, target_position.size());
  const auto torque_value = zeros_or_value(torque, target_position.size());
  const auto fixed_arm_position = fixed_arm_target_position.size() == 0 ?
    Eigen::VectorXf::Constant(
      config_.fixed_arm_command.ids.size(), config_.fixed_arm_command.position) :
    fixed_arm_target_position;
  require_size(
    fixed_arm_position, config_.fixed_arm_command.ids.size(), "fixed_arm_target_position");
  auto motor_space = apply_joint_to_motor(
    {target_position, velocity, torque_value}, config_.ankle_transmission, *transmission_);
  const auto calibrated = calibration_.convert_command(
    motor_space.position, motor_space.velocity, motor_space.torque, zero_count_);

  Eigen::VectorXf motor_kp = kp;
  Eigen::VectorXf motor_kd = kd;
  if (config_.ankle_transmission.pd_conversion == "pitch_matched_symmetric") {
    const auto & motor_indices = config_.ankle_transmission.motor_indices;
    const auto & joint_indices = config_.ankle_transmission.joint_indices;
    // For funcSPTrans parallel ankles, J = [[1, +-a], [1, -+a]], so equal motor gains
    // k_m = 0.5 * k_pitch produce exact pitch stiffness/damping (2 * k_m = k_pitch)
    // and zero pitch-roll cross-coupling across the full pitch range.
    for (std::size_t pair = 0; pair + 1 < motor_indices.size(); pair += 2) {
      const auto j_pitch = static_cast<Eigen::Index>(joint_indices[pair]);
      const auto m0 = static_cast<Eigen::Index>(motor_indices[pair]);
      const auto m1 = static_cast<Eigen::Index>(motor_indices[pair + 1]);
      const float kp_sym = 0.5F * kp[j_pitch] * config_.ankle_transmission.motor_kp_scale;
      const float kd_sym = 0.5F * kd[j_pitch] * config_.ankle_transmission.motor_kd_scale;
      motor_kp[m0] = kp_sym;
      motor_kp[m1] = kp_sym;
      motor_kd[m0] = kd_sym;
      motor_kd[m1] = kd_sym;
    }
  }

  auto build_group = [&](const std::vector<int> & indices) {
      std::vector<MotorCommand> result;
      result.reserve(indices.size());
      for (const int raw_index : indices) {
        const auto index = static_cast<Eigen::Index>(raw_index);
        result.push_back({
          config_.can_id_by_index[raw_index], motor_kp[index], motor_kd[index],
          calibrated.position[index], calibrated.velocity[index], calibrated.torque[index]});
      }
      return result;
    };

  RobotCommand command;
  command.leg = build_group(config_.leg_indices);
  command.arm = build_group(config_.arm_indices);
  command.head.clear();
  const bool position_control_enabled = kp.maxCoeff() > 0.0F;
  if (config_.robot == "tienkung") {
    for (const int can_id : config_.waist_command.ids) {
      command.waist.push_back({
        can_id, config_.waist_command.position, config_.waist_command.speed,
        config_.waist_command.current});
    }
  } else {
    for (std::size_t cursor = 0; cursor < config_.waist_indices.size(); ++cursor) {
      const auto index = static_cast<Eigen::Index>(config_.waist_indices[cursor]);
      command.waist.push_back({
        config_.waist_command.ids[cursor],
        calibrated.position[index],
        config_.waist_command.speed,
        config_.waist_command.current});
    }
  }
  for (std::size_t index = 0; index < config_.fixed_arm_command.ids.size(); ++index) {
    command.arm.push_back({
      config_.fixed_arm_command.ids[index],
      position_control_enabled ? config_.fixed_arm_command.kp : 0.0F,
      position_control_enabled ? config_.fixed_arm_command.kd : 0.0F,
      fixed_arm_position[static_cast<Eigen::Index>(index)],
      0.0F,
      0.0F});
  }
  return command;
}

}  // namespace tienkung_policy_runner