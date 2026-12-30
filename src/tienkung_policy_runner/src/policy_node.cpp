#include "tienkung_policy_runner/policy_node.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>

#include <builtin_interfaces/msg/time.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <bodyctrl_msgs/msg/cmd_motor_ctrl.hpp>
#include <bodyctrl_msgs/msg/cmd_set_motor_position.hpp>
#include <bodyctrl_msgs/msg/imu.hpp>
#include <bodyctrl_msgs/msg/motor_ctrl.hpp>
#include <bodyctrl_msgs/msg/motor_status_msg.hpp>
#include <bodyctrl_msgs/msg/set_motor_position.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <tienkung_interfaces/msg/control_mode.hpp>
#include <tienkung_interfaces/msg/motion_reference.hpp>
#include <tienkung_interfaces/msg/super_mimic_reference.hpp>

#include "tienkung_policy_runner/jsonl_logger.hpp"
#include "tienkung_policy_runner/observation_builder.hpp"
#include "tienkung_policy_runner/policy_runtime.hpp"
#include "tienkung_policy_runner/robot_config.hpp"
#include "tienkung_policy_runner/robot_io.hpp"
#include "tienkung_policy_runner/supermimic_obs.hpp"
#include "tienkung_policy_runner/supermimic_state_estimator.hpp"

namespace tienkung_policy_runner {
namespace {

std::vector<MotorSample> motor_samples(const bodyctrl_msgs::msg::MotorStatusMsg & message)
{
  std::vector<MotorSample> samples;
  samples.reserve(message.status.size());
  for (const auto & status : message.status) {
    samples.push_back({
      static_cast<int>(status.name), static_cast<float>(status.pos),
      static_cast<float>(status.speed), static_cast<float>(status.current)});
  }
  return samples;
}

Eigen::VectorXf map_copy(const std::vector<float> & values)
{
  return Eigen::Map<const Eigen::VectorXf>(
    values.data(), static_cast<Eigen::Index>(values.size()));
}

builtin_interfaces::msg::Time time_message(const rclcpp::Time & time)
{
  constexpr int64_t nanoseconds_per_second = 1'000'000'000;
  const int64_t nanoseconds = time.nanoseconds();
  builtin_interfaces::msg::Time message;
  message.sec = static_cast<int32_t>(nanoseconds / nanoseconds_per_second);
  message.nanosec = static_cast<uint32_t>(nanoseconds % nanoseconds_per_second);
  return message;
}

}  // namespace

class PolicyNode::Impl {
public:
  Impl(PolicyNode & node, PolicyNodeMode mode)
  : node_(node), mode_(mode)
  {
    declare_parameters();
    config_ = load_robot_config(parameter<std::string>("robot_config_path"));
    validate_manifest(parameter<std::string>("manifest_path"), config_);
    if (config_.is_supermimic() &&
      mode_ == PolicyNodeMode::Production &&
      config_.supermimic_estimator.mode == StateEstimatorMode::FixedStanding &&
      !config_.supermimic_estimator.allow_fixed_standing_in_production)
    {
      throw std::runtime_error(
              "Refusing to run Production with supermimic_estimator.mode=fixed_standing; "
              "use odometry, odometry_with_fk_fallback, or fk_stance");
    }
    robot_io_ = std::make_unique<RobotIo>(config_);
    runtime_ = std::make_unique<PolicyRuntime>(
      config_, parameter<std::string>("policy_path"), parameter<std::string>("device"),
      parameter<double>("zero_duration_sec"), parameter<double>("motion_reference_interpolation_sec"),
      mode_ == PolicyNodeMode::DryRun);
    if (config_.is_supermimic()) {
      estimator_ = std::make_unique<SuperMimicStateEstimator>(config_.supermimic_estimator);
      latest_motion_.resize(0);
    } else {
      latest_motion_ = default_mimic_observation(config_);
    }
    kp_ = map_copy(config_.joint_kp);
    kd_ = map_copy(config_.joint_kd);
    state_timeout_sec_ = parameter<double>("state_timeout_sec");
    motion_timeout_sec_ = parameter<double>("motion_timeout_sec");
    require_motion_source_ = parameter<bool>("require_motion_source");
    report_interval_sec_ = parameter<double>("report_interval_sec");
    if (parameter<bool>("enable_runtime_log")) {
      logger_ = std::make_unique<JsonlLogger>(
        parameter<std::string>("log_dir"),
        mode_ == PolicyNodeMode::DryRun ? "dry_run_log" : "policy_log");
    }
    create_ros_entities();

    RCLCPP_INFO(
      node_.get_logger(),
      "%s started with config='%s', policy='%s', action_scale=%.3f, "
      "clip_actions=%.3f, raw_action_limit=%.3f",
      mode_ == PolicyNodeMode::DryRun ? "Dry-run node" : "Policy runner",
      parameter<std::string>("robot_config_path").c_str(),
      parameter<std::string>("policy_path").c_str(), config_.action_scale, config_.clip_actions,
      config_.clip_actions / config_.action_scale);
    if (logger_) {
      if (logger_->is_open()) {
        RCLCPP_INFO(node_.get_logger(), "Logging runtime data to %s", logger_->path().c_str());
      } else {
        RCLCPP_WARN(node_.get_logger(), "Runtime log could not be opened");
      }
    } else {
      RCLCPP_INFO(node_.get_logger(), "Runtime data logging is disabled");
    }
    if (mode_ == PolicyNodeMode::DryRun) {
      RCLCPP_WARN(
        node_.get_logger(),
        "Dry-run safety: ZERO sends real motor commands; POLICY performs inference only");
    }
  }

private:
  template<typename T>
  T parameter(const char * name) const
  {
    return node_.get_parameter(name).get_value<T>();
  }

  void declare_parameters()
  {
    node_.declare_parameter("device", "cpu");
    node_.declare_parameter("policy_path", "");
    node_.declare_parameter("manifest_path", "");
    node_.declare_parameter("robot_config_path", "");
    node_.declare_parameter("zero_duration_sec", 2.0);
    node_.declare_parameter("motion_reference_interpolation_sec", 2.0);
    node_.declare_parameter("state_timeout_sec", 0.1);
    node_.declare_parameter("motion_timeout_sec", 0.1);
    node_.declare_parameter("require_motion_source", false);
    node_.declare_parameter("report_interval_sec", 5.0);
    node_.declare_parameter("motion_reference_topic", "/tienkung/motion_reference");
    node_.declare_parameter("supermimic_reference_topic", "/walker_supermimic/reference");
    node_.declare_parameter("odom_topic", "/state_estimator/odom");
    node_.declare_parameter("control_mode_topic", "/tienkung/control_mode");
    node_.declare_parameter("leg_status_topic", "/leg/status");
    node_.declare_parameter("arm_status_topic", "/arm/status");
    node_.declare_parameter("head_status_topic", "/head/status");
    node_.declare_parameter("waist_status_topic", "/waist/status");
    node_.declare_parameter("imu_status_topic", "/imu/status");
    node_.declare_parameter("joy_topic", "/sbus_data");
    node_.declare_parameter("leg_command_topic", "/leg/cmd_ctrl");
    node_.declare_parameter("arm_command_topic", "/arm/cmd_ctrl");
    node_.declare_parameter("waist_command_topic", "/waist/cmd_pos");
    node_.declare_parameter("enable_runtime_log", false);
    node_.declare_parameter("log_dir", "/tmp");
  }

  void create_ros_entities()
  {
    using std::placeholders::_1;
    if (config_.is_supermimic()) {
      supermimic_subscription_ =
        node_.create_subscription<tienkung_interfaces::msg::SuperMimicReference>(
        parameter<std::string>("supermimic_reference_topic"), 10,
        std::bind(&Impl::on_supermimic_reference, this, _1));
      odom_subscription_ = node_.create_subscription<nav_msgs::msg::Odometry>(
        parameter<std::string>("odom_topic"), 10,
        std::bind(&Impl::on_odom, this, _1));
    } else {
      motion_subscription_ = node_.create_subscription<tienkung_interfaces::msg::MotionReference>(
        parameter<std::string>("motion_reference_topic"), 10,
        std::bind(&Impl::on_motion, this, _1));
    }
    leg_subscription_ = node_.create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      parameter<std::string>("leg_status_topic"), 10,
      std::bind(&Impl::on_leg, this, _1));
    arm_subscription_ = node_.create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      parameter<std::string>("arm_status_topic"), 10,
      std::bind(&Impl::on_arm, this, _1));
    head_subscription_ = node_.create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      parameter<std::string>("head_status_topic"), 10,
      std::bind(&Impl::on_head, this, _1));
    waist_subscription_ = node_.create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      parameter<std::string>("waist_status_topic"), 10,
      std::bind(&Impl::on_waist, this, _1));
    imu_subscription_ = node_.create_subscription<bodyctrl_msgs::msg::Imu>(
      parameter<std::string>("imu_status_topic"), 10,
      std::bind(&Impl::on_imu, this, _1));
    joy_subscription_ = node_.create_subscription<sensor_msgs::msg::Joy>(
      parameter<std::string>("joy_topic"), 10,
      std::bind(&Impl::on_joy, this, _1));

    control_mode_publisher_ = node_.create_publisher<tienkung_interfaces::msg::ControlMode>(
      parameter<std::string>("control_mode_topic"), 10);
    leg_command_publisher_ = node_.create_publisher<bodyctrl_msgs::msg::CmdMotorCtrl>(
      parameter<std::string>("leg_command_topic"), 10);
    arm_command_publisher_ = node_.create_publisher<bodyctrl_msgs::msg::CmdMotorCtrl>(
      parameter<std::string>("arm_command_topic"), 10);
    waist_command_publisher_ = node_.create_publisher<bodyctrl_msgs::msg::CmdSetMotorPosition>(
      parameter<std::string>("waist_command_topic"), 10);

    const double frequency = config_.policy_frequency_hz;
    if (!(frequency > 0.0)) {
      throw std::runtime_error("policy_frequency_hz must be positive");
    }
    timer_ = node_.create_wall_timer(
      std::chrono::duration<double>(1.0 / frequency), std::bind(&Impl::tick, this));
  }

  double now_sec() const
  {
    return node_.get_clock()->now().seconds();
  }

  void on_motion(const tienkung_interfaces::msg::MotionReference::SharedPtr message)
  {
    if (message->body_mimic.size() != config_.observation.n_mimic_obs) {
      RCLCPP_WARN(
        node_.get_logger(), "Ignoring motion reference with dim=%zu, expected=%zu",
        message->body_mimic.size(), config_.observation.n_mimic_obs);
      return;
    }
    latest_motion_ = map_copy(message->body_mimic);
    motion_timestamp_sec_ = now_sec();
  }

  void on_leg(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message)
  {
    robot_io_->ingest_leg_status(motor_samples(*message), now_sec());
  }

  void on_arm(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message)
  {
    robot_io_->ingest_arm_status(motor_samples(*message), now_sec());
  }

  void on_head(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message)
  {
    robot_io_->ingest_head_status(motor_samples(*message), now_sec());
  }

  void on_waist(const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message)
  {
    robot_io_->ingest_waist_status(motor_samples(*message), now_sec());
  }

  void on_supermimic_reference(
    const tienkung_interfaces::msg::SuperMimicReference::SharedPtr message)
  {
    SuperMimicReference ref;
    ref.valid = message->valid;
    ref.gmr_pose_aligned = message->gmr_pose_aligned;
    ref.segment_start = message->segment_start;
    ref.timestamp_sec = now_sec();
    for (std::size_t k = 0; k < kSuperMimicNumGoalFrames; ++k) {
      ref.root_pos_w[k] = Eigen::Vector3f(
        message->root_pos_w[k * 3 + 0],
        message->root_pos_w[k * 3 + 1],
        message->root_pos_w[k * 3 + 2]);
      ref.root_quat_w[k] = Eigen::Vector4f(
        message->root_quat_w[k * 4 + 0],
        message->root_quat_w[k * 4 + 1],
        message->root_quat_w[k * 4 + 2],
        message->root_quat_w[k * 4 + 3]);
      if (!ref.root_pos_w[k].allFinite() || !ref.root_quat_w[k].allFinite()) {
        RCLCPP_WARN(node_.get_logger(), "Ignoring non-finite SuperMimic reference pose");
        return;
      }
      for (std::size_t j = 0; j < kSuperMimicNumJoints; ++j) {
        ref.joint_pos[k][static_cast<Eigen::Index>(j)] =
          message->joint_pos[k * kSuperMimicNumJoints + j];
        ref.joint_vel[k][static_cast<Eigen::Index>(j)] =
          message->joint_vel[k * kSuperMimicNumJoints + j];
      }
      if (!ref.joint_pos[k].allFinite() || !ref.joint_vel[k].allFinite()) {
        RCLCPP_WARN(node_.get_logger(), "Ignoring non-finite SuperMimic reference joints");
        return;
      }
    }
    ref.root_lin_vel_w = Eigen::Vector3f(
      message->root_lin_vel_w[0], message->root_lin_vel_w[1], message->root_lin_vel_w[2]);
    ref.root_ang_vel_w = Eigen::Vector3f(
      message->root_ang_vel_w[0], message->root_ang_vel_w[1], message->root_ang_vel_w[2]);
    latest_supermimic_ref_ = ref;
    motion_timestamp_sec_ = ref.timestamp_sec;
  }

  void on_odom(const nav_msgs::msg::Odometry::SharedPtr message)
  {
    if (!estimator_) {
      return;
    }
    estimator_->ingest_odometry(
      Eigen::Vector3f(
        static_cast<float>(message->pose.pose.position.x),
        static_cast<float>(message->pose.pose.position.y),
        static_cast<float>(message->pose.pose.position.z)),
      Eigen::Vector3f(
        static_cast<float>(message->twist.twist.linear.x),
        static_cast<float>(message->twist.twist.linear.y),
        static_cast<float>(message->twist.twist.linear.z)),
      now_sec());
  }

  void on_imu(const bodyctrl_msgs::msg::Imu::SharedPtr message)
  {
    robot_io_->ingest_imu_full(
      Eigen::Vector3f(
        message->euler.roll, message->euler.pitch, message->euler.yaw),
      Eigen::Vector4f(
        static_cast<float>(message->orientation.w),
        static_cast<float>(message->orientation.x),
        static_cast<float>(message->orientation.y),
        static_cast<float>(message->orientation.z)),
      Eigen::Vector3f(
        message->angular_velocity.x, message->angular_velocity.y,
        message->angular_velocity.z),
      Eigen::Vector3f(
        message->linear_acceleration.x, message->linear_acceleration.y,
        message->linear_acceleration.z),
      now_sec());
  }

  void on_joy(const sensor_msgs::msg::Joy::SharedPtr message)
  {
    std::vector<int> buttons(message->buttons.begin(), message->buttons.end());
    robot_io_->ingest_joystick(decode_joy_message(message->axes, buttons));
  }

  void publish_control_mode(ControlMode mode)
  {
    tienkung_interfaces::msg::ControlMode message;
    message.header.stamp = time_message(node_.get_clock()->now());
    message.mode = static_cast<unsigned char>(mode);
    control_mode_publisher_->publish(message);
  }

  void publish_robot_command(const RobotCommand & command)
  {
    bodyctrl_msgs::msg::CmdMotorCtrl leg_message;
    bodyctrl_msgs::msg::CmdMotorCtrl arm_message;
    bodyctrl_msgs::msg::CmdSetMotorPosition waist_message;
    const auto stamp = time_message(node_.get_clock()->now());
    leg_message.header.stamp = stamp;
    arm_message.header.stamp = stamp;
    waist_message.header.stamp = stamp;

    auto append_motor = [](auto & destination, const MotorCommand & source) {
        bodyctrl_msgs::msg::MotorCtrl message;
        message.name = source.can_id;
        message.kp = source.kp;
        message.kd = source.kd;
        message.pos = source.position;
        message.spd = source.velocity;
        message.tor = source.torque;
        destination.cmds.push_back(message);
      };
    for (const auto & item : command.leg) {
      append_motor(leg_message, item);
    }
    for (const auto & item : command.arm) {
      append_motor(arm_message, item);
    }
    for (const auto & item : command.waist) {
      bodyctrl_msgs::msg::SetMotorPosition message;
      message.name = item.can_id;
      message.pos = item.position;
      message.spd = item.speed;
      message.cur = item.current;
      waist_message.cmds.push_back(message);
    }
    leg_command_publisher_->publish(leg_message);
    arm_command_publisher_->publish(arm_message);
    waist_command_publisher_->publish(waist_message);
  }

  void tick()
  {
    JoystickCommand joystick;
    if (robot_io_->last_joystick()) {
      joystick = *robot_io_->last_joystick();
    } else if (mode_ == PolicyNodeMode::Production) {
      return;
    }
    const double now = now_sec();
    const auto state = robot_io_->snapshot();
    const auto fresh = [now, this](double stamp) {
        return stamp > 0.0 && now - stamp <= state_timeout_sec_;
      };
    const bool head_ready = !config_.require_head_status || state.head_complete;
    const bool waist_ready = config_.waist_indices.empty() || state.waist_complete;
    const bool state_ready = state.leg_complete && state.arm_complete && head_ready && waist_ready &&
      state.fixed_arm_complete && fresh(state.leg_timestamp_sec) && fresh(state.arm_timestamp_sec) &&
      (config_.require_head_status ? fresh(state.head_timestamp_sec) : true) &&
      (!config_.waist_indices.empty() ? fresh(state.waist_timestamp_sec) : true) &&
      fresh(state.imu_timestamp_sec);
    const bool motion_ready = !require_motion_source_ ||
      (motion_timestamp_sec_ > 0.0 && now - motion_timestamp_sec_ <= motion_timeout_sec_);
    const bool motion_reference_fresh = motion_timestamp_sec_ > 0.0 &&
      now - motion_timestamp_sec_ <= motion_timeout_sec_;

    RuntimeStep step;
    bool effective_state_ready = state_ready;
    Eigen::VectorXf log_motion_ref = latest_motion_;
    if (config_.is_supermimic()) {
      const auto est = estimator_->estimate(
        now, state.root_quat_w, state.angular_velocity, state.dof_position, state.dof_velocity);
      effective_state_ready = state_ready && est.valid;
      const bool sm_ref_valid = motion_reference_fresh && latest_supermimic_ref_.valid;
      step = runtime_->step_supermimic(
        now, state, joystick, est.root_z, est.root_lin_vel_b, latest_supermimic_ref_,
        effective_state_ready, motion_ready, sm_ref_valid);
      if (logger_) {
        log_motion_ref.resize(static_cast<Eigen::Index>(kSuperMimicNumJoints));
        log_motion_ref = latest_supermimic_ref_.joint_pos[0];
      }
      if (step.mode == ControlMode::Stop) {
        latest_supermimic_ref_ = SuperMimicReference{};
        motion_timestamp_sec_ = 0.0;
      }
    } else {
      const bool motion_reference_valid = motion_reference_fresh &&
        latest_motion_.size() == static_cast<Eigen::Index>(config_.observation.n_mimic_obs);
      step = runtime_->step(
        now, state, joystick, latest_motion_, state_ready, motion_ready,
        motion_reference_valid);
      if (step.mode == ControlMode::Stop) {
        latest_motion_ = default_mimic_observation(config_);
        motion_timestamp_sec_ = 0.0;
      }
    }
    publish_control_mode(step.mode);

    const bool publish = mode_ == PolicyNodeMode::Production ||
      step.mode == ControlMode::Zero || step.mode == ControlMode::Stop;
    if (publish) {
      const Eigen::VectorXf effective_kp = step.mode == ControlMode::Stop ?
        Eigen::VectorXf::Zero(kp_.size()) : kp_;
      const Eigen::VectorXf effective_kd = step.mode == ControlMode::Stop ?
        (kd_ * config_.stop_kd_scale).eval() : kd_;
      publish_robot_command(robot_io_->build_command(
        step.target_position, effective_kp, effective_kd, Eigen::VectorXf(), Eigen::VectorXf(),
        step.fixed_arm_target_position));
    }

    if (logger_) {
      logger_->write(
        now, step.mode, step.observation, step.target_position, state.dof_position,
        state.dof_velocity, log_motion_ref);
    }

    if (step.mode != previous_mode_) {
      RCLCPP_INFO(
        node_.get_logger(), "Control mode changed: %s -> %s",
        mode_name(previous_mode_), mode_name(step.mode));
      previous_mode_ = step.mode;
    }
    if (mode_ == PolicyNodeMode::DryRun && now - last_report_sec_ >= report_interval_sec_) {
      RCLCPP_INFO(
        node_.get_logger(),
        "Dry-run mode=%s state_ready=%s motion_ready=%s inference=%s latency=%.3f ms action_norm=%.4f",
        mode_name(step.mode), effective_state_ready ? "true" : "false",
        motion_ready ? "true" : "false", step.inference_executed ? "true" : "false",
        step.inference_latency_ms,
        step.raw_action.size() > 0 ? step.raw_action.norm() : 0.0F);
      last_report_sec_ = now;
    }
  }

  PolicyNode & node_;
  PolicyNodeMode mode_;
  RobotConfig config_;
  std::unique_ptr<RobotIo> robot_io_;
  std::unique_ptr<PolicyRuntime> runtime_;
  std::unique_ptr<SuperMimicStateEstimator> estimator_;
  std::unique_ptr<JsonlLogger> logger_;
  Eigen::VectorXf latest_motion_;
  SuperMimicReference latest_supermimic_ref_;
  Eigen::VectorXf kp_;
  Eigen::VectorXf kd_;
  double motion_timestamp_sec_{};
  double state_timeout_sec_{};
  double motion_timeout_sec_{};
  double report_interval_sec_{};
  double last_report_sec_{};
  bool require_motion_source_{};
  ControlMode previous_mode_{ControlMode::Stop};

  rclcpp::Subscription<tienkung_interfaces::msg::MotionReference>::SharedPtr motion_subscription_;
  rclcpp::Subscription<tienkung_interfaces::msg::SuperMimicReference>::SharedPtr
    supermimic_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr leg_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr arm_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr head_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr waist_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::Imu>::SharedPtr imu_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_subscription_;
  rclcpp::Publisher<tienkung_interfaces::msg::ControlMode>::SharedPtr control_mode_publisher_;
  rclcpp::Publisher<bodyctrl_msgs::msg::CmdMotorCtrl>::SharedPtr leg_command_publisher_;
  rclcpp::Publisher<bodyctrl_msgs::msg::CmdMotorCtrl>::SharedPtr arm_command_publisher_;
  rclcpp::Publisher<bodyctrl_msgs::msg::CmdSetMotorPosition>::SharedPtr waist_command_publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
};

PolicyNode::PolicyNode(PolicyNodeMode mode)
: rclcpp::Node(
    mode == PolicyNodeMode::DryRun ? "tienkung_dry_run" : "tienkung_policy_runner"),
  impl_(std::make_unique<Impl>(*this, mode))
{
}

PolicyNode::~PolicyNode() = default;

}  // namespace tienkung_policy_runner