#pragma once

#include <optional>

#include <Eigen/Core>

#include "tienkung_policy_runner/fsm.hpp"
#include "tienkung_policy_runner/observation_builder.hpp"
#include "tienkung_policy_runner/onnx_policy.hpp"
#include "tienkung_policy_runner/robot_config.hpp"
#include "tienkung_policy_runner/robot_io.hpp"
#include "tienkung_policy_runner/supermimic_obs.hpp"

namespace tienkung_policy_runner {

struct RuntimeStep {
  ControlMode mode{ControlMode::Stop};
  Eigen::VectorXf target_position;
  Eigen::VectorXf fixed_arm_target_position;
  Eigen::VectorXf observation;
  Eigen::VectorXf raw_action;
  bool inference_executed{false};
  double inference_latency_ms{};
};

class PolicyRuntime {
public:
  PolicyRuntime(
    const RobotConfig & config,
    const std::string & policy_path,
    const std::string & device,
    double zero_duration_sec,
    double motion_reference_interpolation_sec,
    bool infer_in_inactive_modes);

  RuntimeStep step(
    double now_sec,
    const BodyState & state,
    const JoystickCommand & joystick,
    const Eigen::VectorXf & mimic,
    bool state_ready,
    bool motion_ready,
    bool motion_reference_valid);
  RuntimeStep step_supermimic(
    double now_sec,
    const BodyState & state,
    const JoystickCommand & joystick,
    float root_z,
    const Eigen::Vector3f & root_lin_vel_b,
    const SuperMimicReference & reference,
    bool state_ready,
    bool motion_ready,
    bool motion_reference_valid);
  const Eigen::VectorXf & last_action() const noexcept;
  const OnnxPolicy & policy() const noexcept { return policy_; }

private:
  static float quintic_blend(float alpha);
  void validate_supermimic_onnx_metadata() const;
  Eigen::VectorXf interpolated_mimic(
    double now_sec, const Eigen::VectorXf & mimic, bool motion_reference_valid);
  SuperMimicReference resolve_supermimic_reference(
    double now_sec,
    const Eigen::Vector4f & robot_quat_wxyz,
    const SuperMimicReference & reference,
    bool motion_reference_valid);

  const RobotConfig & config_;
  ObservationBuilder observation_builder_;
  PolicyFsm fsm_;
  OnnxPolicy policy_;
  double zero_duration_sec_{};
  double motion_reference_interpolation_sec_{};
  bool infer_in_inactive_modes_{};
  Eigen::VectorXf last_action_;
  Eigen::VectorXf zero_start_position_;
  Eigen::VectorXf zero_start_fixed_arm_position_;
  std::optional<double> zero_start_time_sec_;
  std::optional<double> motion_reference_start_time_sec_;
  Eigen::VectorXf motion_reference_start_;
  Eigen::VectorXf motion_reference_target_;
  bool has_segment_yaw_offset_{false};
  float segment_yaw_offset_rad_{0.0F};
  std::optional<double> sm_interp_start_time_sec_;
  SuperMimicReference sm_interp_start_;
  bool sm_prev_ref_valid_{false};
  ControlMode previous_mode_{ControlMode::Stop};
};

}  // namespace tienkung_policy_runner