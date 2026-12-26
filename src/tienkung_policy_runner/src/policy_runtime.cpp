#include "tienkung_policy_runner/policy_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace tienkung_policy_runner {
namespace {

void require_meta_near(float actual, float expected, const std::string & name)
{
  if (!std::isfinite(actual) || std::abs(actual - expected) > 1.0e-4F) {
    throw std::runtime_error(
            "ONNX metadata " + name + "=" + std::to_string(actual) +
            " does not match deployment config " + std::to_string(expected));
  }
}

}  // namespace

PolicyRuntime::PolicyRuntime(
  const RobotConfig & config,
  const std::string & policy_path,
  const std::string & device,
  double zero_duration_sec,
  double motion_reference_interpolation_sec,
  bool infer_in_inactive_modes)
: config_(config),
  observation_builder_(config),
  fsm_(zero_duration_sec),
  policy_(policy_path, device),
  zero_duration_sec_(std::max(1.0e-3, zero_duration_sec)),
  motion_reference_interpolation_sec_(std::max(1.0e-3, motion_reference_interpolation_sec)),
  infer_in_inactive_modes_(infer_in_inactive_modes),
  last_action_(Eigen::VectorXf::Zero(config.actions_size)),
  zero_start_position_(Eigen::Map<const Eigen::VectorXf>(
      config.default_dof_pos.data(), config.default_dof_pos.size())),
  zero_start_fixed_arm_position_(Eigen::VectorXf::Constant(
      config.fixed_arm_command.ids.size(), config.fixed_arm_command.position))
{
  if (config_.is_supermimic()) {
    validate_supermimic_onnx_metadata();
  }
}

void PolicyRuntime::validate_supermimic_onnx_metadata() const
{
  const auto & in_shape = policy_.input_shape();
  const auto & out_shape = policy_.output_shape();
  if (in_shape.size() != 2 || in_shape[1] != static_cast<int64_t>(kSuperMimicObsDim)) {
    throw std::runtime_error(
            "SuperMimic ONNX input shape must be [batch, 730]");
  }
  if (out_shape.size() != 2 || out_shape[1] != static_cast<int64_t>(kSuperMimicNumJoints)) {
    throw std::runtime_error(
            "SuperMimic ONNX output shape must be [batch, 30]");
  }
  const auto meta_str = policy_.custom_metadata("supermimic.walker");
  if (!meta_str) {
    throw std::runtime_error(
            "SuperMimic ONNX is missing required 'supermimic.walker' metadata");
  }
  const YAML::Node meta = YAML::Load(*meta_str);
  const std::string format = meta["format"] ? meta["format"].as<std::string>() : "";
  if (format != "supermimic.walker.gencoord.motion.v1") {
    throw std::runtime_error("Unexpected ONNX metadata format: " + format);
  }
  if (meta["fps"] && std::abs(meta["fps"].as<double>() - config_.policy_frequency_hz) > 1.0e-4) {
    throw std::runtime_error("ONNX metadata fps does not match policy_frequency_hz");
  }
  if (!meta["offsets"] ||
    meta["offsets"].as<std::vector<std::size_t>>() !=
    std::vector<std::size_t>(kSuperMimicGoalOffsets.begin(), kSuperMimicGoalOffsets.end()))
  {
    throw std::runtime_error("ONNX metadata offsets do not match [0,5,...,45]");
  }
  if (!meta["joint_names"] ||
    meta["joint_names"].as<std::vector<std::string>>() != config_.joint_order_policy)
  {
    throw std::runtime_error("ONNX metadata joint_names do not match deployment config");
  }
  if (meta["scale"]) {
    require_meta_near(meta["scale"].as<float>(), config_.action_scale, "scale");
  } else {
    throw std::runtime_error("ONNX metadata is missing 'scale'");
  }
  const auto defaults = meta["default_joint_pos"].as<std::vector<float>>();
  const auto kp = meta["kp"].as<std::vector<float>>();
  const auto kd = meta["kd"].as<std::vector<float>>();
  if (defaults.size() != kSuperMimicNumJoints ||
    kp.size() != kSuperMimicNumJoints ||
    kd.size() != kSuperMimicNumJoints)
  {
    throw std::runtime_error("ONNX metadata vector sizes must equal 30");
  }
  for (std::size_t i = 0; i < kSuperMimicNumJoints; ++i) {
    require_meta_near(
      defaults[i], config_.default_dof_pos[i], "default_joint_pos[" + std::to_string(i) + "]");
    require_meta_near(kp[i], config_.joint_kp[i], "kp[" + std::to_string(i) + "]");
    require_meta_near(kd[i], config_.joint_kd[i], "kd[" + std::to_string(i) + "]");
  }
}

RuntimeStep PolicyRuntime::step(
  double now_sec,
  const BodyState & state,
  const JoystickCommand & joystick,
  const Eigen::VectorXf & mimic,
  bool state_ready,
  bool motion_ready,
  bool motion_reference_valid)
{
  RuntimeStep result;
  result.mode = fsm_.update(now_sec, joystick, state_ready, motion_ready, true);

  if (result.mode == ControlMode::Zero && previous_mode_ != ControlMode::Zero) {
    zero_start_time_sec_ = now_sec;
    zero_start_position_ = state.dof_position;
    zero_start_fixed_arm_position_ = state.fixed_arm_position;
  } else if (result.mode != ControlMode::Zero) {
    zero_start_time_sec_.reset();
  }

  if (result.mode == ControlMode::Stop) {
    result.target_position = state.dof_position;
  } else if (result.mode == ControlMode::Zero) {
    if (!zero_start_time_sec_) {
      zero_start_time_sec_ = now_sec;
      zero_start_position_ = state.dof_position;
      zero_start_fixed_arm_position_ = state.fixed_arm_position;
    }
    const float alpha = static_cast<float>(std::clamp(
        (now_sec - *zero_start_time_sec_) / zero_duration_sec_, 0.0, 1.0));
    const auto default_position = Eigen::Map<const Eigen::VectorXf>(
      config_.default_dof_pos.data(), config_.default_dof_pos.size());
    result.target_position = zero_start_position_ +
      (default_position - zero_start_position_) * quintic_blend(alpha);
    result.fixed_arm_target_position = zero_start_fixed_arm_position_ +
      (Eigen::VectorXf::Constant(
        zero_start_fixed_arm_position_.size(), config_.fixed_arm_command.position) -
      zero_start_fixed_arm_position_) * quintic_blend(alpha);
  }

  Eigen::VectorXf effective_mimic = mimic;
  if (result.mode == ControlMode::Policy) {
    effective_mimic = interpolated_mimic(now_sec, mimic, motion_reference_valid);
  } else {
    motion_reference_start_time_sec_.reset();
    motion_reference_start_.resize(0);
    motion_reference_target_.resize(0);
  }

  const bool run_inference = result.mode == ControlMode::Policy || infer_in_inactive_modes_;
  if (run_inference) {
    result.observation = observation_builder_.build_observation(
      effective_mimic, state.angular_velocity, state.rpy, state.dof_position, state.dof_velocity,
      last_action_);
    const auto started = std::chrono::steady_clock::now();
    result.raw_action = policy_.infer(result.observation);
    if (result.raw_action.size() != static_cast<Eigen::Index>(config_.actions_size)) {
      throw std::runtime_error("ONNX policy output size does not match actions_size");
    }
    if (!result.raw_action.allFinite()) {
      throw std::runtime_error("ONNX policy output contains NaN or Inf");
    }
    const auto finished = std::chrono::steady_clock::now();
    result.inference_latency_ms =
      std::chrono::duration<double, std::milli>(finished - started).count();
    result.inference_executed = true;
  }

  if (result.mode == ControlMode::Policy) {
    last_action_ = result.raw_action;
    result.target_position = postprocess_action(result.raw_action, config_);
  } else {
    last_action_.setZero();
  }

  previous_mode_ = result.mode;
  return result;
}

RuntimeStep PolicyRuntime::step_supermimic(
  double now_sec,
  const BodyState & state,
  const JoystickCommand & joystick,
  float root_z,
  const Eigen::Vector3f & root_lin_vel_b,
  const SuperMimicReference & reference,
  bool state_ready,
  bool motion_ready,
  bool motion_reference_valid)
{
  RuntimeStep result;
  result.mode = fsm_.update(now_sec, joystick, state_ready, motion_ready, true);

  if (result.mode == ControlMode::Zero && previous_mode_ != ControlMode::Zero) {
    zero_start_time_sec_ = now_sec;
    zero_start_position_ = state.dof_position;
    zero_start_fixed_arm_position_ = state.fixed_arm_position;
  } else if (result.mode != ControlMode::Zero) {
    zero_start_time_sec_.reset();
  }

  if (result.mode == ControlMode::Stop) {
    result.target_position = state.dof_position;
  } else if (result.mode == ControlMode::Zero) {
    if (!zero_start_time_sec_) {
      zero_start_time_sec_ = now_sec;
      zero_start_position_ = state.dof_position;
      zero_start_fixed_arm_position_ = state.fixed_arm_position;
    }
    const float alpha = static_cast<float>(std::clamp(
        (now_sec - *zero_start_time_sec_) / zero_duration_sec_, 0.0, 1.0));
    const auto default_position = Eigen::Map<const Eigen::VectorXf>(
      config_.default_dof_pos.data(), config_.default_dof_pos.size());
    result.target_position = zero_start_position_ +
      (default_position - zero_start_position_) * quintic_blend(alpha);
    result.fixed_arm_target_position = zero_start_fixed_arm_position_ +
      (Eigen::VectorXf::Constant(
        zero_start_fixed_arm_position_.size(), config_.fixed_arm_command.position) -
      zero_start_fixed_arm_position_) * quintic_blend(alpha);
  }

  if (result.mode != ControlMode::Policy) {
    has_segment_yaw_offset_ = false;
    sm_interp_start_time_sec_.reset();
    sm_prev_ref_valid_ = false;
  }

  const bool run_inference = result.mode == ControlMode::Policy || infer_in_inactive_modes_;
  if (run_inference) {
    const SuperMimicReference effective_ref = resolve_supermimic_reference(
      now_sec, state.root_quat_w, reference, motion_reference_valid);
    result.observation = build_supermimic_observation(
      root_z, state.root_quat_w, root_lin_vel_b, state.angular_velocity,
      state.dof_position, state.dof_velocity, effective_ref);
    if (!result.observation.allFinite()) {
      throw std::runtime_error("SuperMimic observation contains NaN or Inf");
    }
    const auto started = std::chrono::steady_clock::now();
    result.raw_action = policy_.infer(result.observation);
    if (result.raw_action.size() != static_cast<Eigen::Index>(config_.actions_size)) {
      throw std::runtime_error("ONNX policy output size does not match actions_size");
    }
    if (!result.raw_action.allFinite()) {
      throw std::runtime_error("ONNX policy output contains NaN or Inf");
    }
    const auto finished = std::chrono::steady_clock::now();
    result.inference_latency_ms =
      std::chrono::duration<double, std::milli>(finished - started).count();
    result.inference_executed = true;
  }

  if (result.mode == ControlMode::Policy) {
    last_action_ = result.raw_action;
    result.target_position = postprocess_action(result.raw_action, config_);
  } else {
    last_action_.setZero();
  }

  previous_mode_ = result.mode;
  return result;
}

SuperMimicReference PolicyRuntime::resolve_supermimic_reference(
  double now_sec,
  const Eigen::Vector4f & robot_quat_wxyz,
  const SuperMimicReference & reference,
  bool motion_reference_valid)
{
  const float robot_yaw = sm_quat_yaw_rad(robot_quat_wxyz);
  const SuperMimicReference standing = build_standing_supermimic_reference(
    config_.default_dof_pos, robot_yaw, config_.standing_height_m);

  if (!motion_reference_valid || !reference.valid) {
    has_segment_yaw_offset_ = false;
    sm_interp_start_time_sec_.reset();
    sm_prev_ref_valid_ = false;
    return standing;
  }

  if (!sm_prev_ref_valid_ || reference.segment_start || !has_segment_yaw_offset_) {
    if (config_.align_heading_on_segment_start) {
      segment_yaw_offset_rad_ = robot_yaw - sm_quat_yaw_rad(reference.root_quat_w[0]);
    } else {
      segment_yaw_offset_rad_ = 0.0F;
    }
    has_segment_yaw_offset_ = true;
    sm_interp_start_ = standing;
    sm_interp_start_time_sec_ = now_sec;
  }
  sm_prev_ref_valid_ = true;

  const SuperMimicReference aligned = config_.align_heading_on_segment_start ?
    align_supermimic_reference_yaw(reference, segment_yaw_offset_rad_) : reference;

  if (sm_interp_start_time_sec_.has_value()) {
    const double elapsed = now_sec - *sm_interp_start_time_sec_;
    if (elapsed >= motion_reference_interpolation_sec_) {
      sm_interp_start_time_sec_.reset();
      return aligned;
    }
    const float alpha = static_cast<float>(std::clamp(
        elapsed / motion_reference_interpolation_sec_, 0.0, 1.0));
    return interpolate_supermimic_reference(sm_interp_start_, aligned, quintic_blend(alpha));
  }
  return aligned;
}

Eigen::VectorXf PolicyRuntime::interpolated_mimic(
  double now_sec, const Eigen::VectorXf & mimic, bool motion_reference_valid)
{
  const auto default_mimic = default_mimic_observation(config_);
  const Eigen::VectorXf target = mimic.size() == default_mimic.size() ? mimic : default_mimic;
  if (!motion_reference_start_time_sec_) {
    motion_reference_start_time_sec_ = now_sec;
    motion_reference_start_ = default_mimic;
    motion_reference_target_ = motion_reference_valid ? target : default_mimic;
  }
  const double elapsed = now_sec - *motion_reference_start_time_sec_;
  if (elapsed >= motion_reference_interpolation_sec_) {
    return motion_reference_target_;
  }
  const float alpha = static_cast<float>(std::clamp(
      elapsed / motion_reference_interpolation_sec_, 0.0, 1.0));
  return motion_reference_start_ +
    (motion_reference_target_ - motion_reference_start_) * alpha;
}

const Eigen::VectorXf & PolicyRuntime::last_action() const noexcept
{
  return last_action_;
}

float PolicyRuntime::quintic_blend(float alpha)
{
  alpha = std::clamp(alpha, 0.0F, 1.0F);
  return alpha * alpha * alpha * (10.0F - 15.0F * alpha + 6.0F * alpha * alpha);
}

}  // namespace tienkung_policy_runner