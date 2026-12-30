#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <bodyctrl_msgs/msg/imu.hpp>
#include <bodyctrl_msgs/msg/motor_status_msg.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <tienkung_interfaces/msg/control_mode.hpp>
#include <tienkung_interfaces/msg/motion_reference.hpp>
#include <tienkung_interfaces/msg/super_mimic_reference.hpp>

#include "tienkung_policy_runner/fsm.hpp"
#include "tienkung_policy_runner/observation_builder.hpp"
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

template<typename Derived>
std::string format_vector(const Eigen::MatrixBase<Derived> & values)
{
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(3) << '[';
  for (Eigen::Index index = 0; index < values.size(); ++index) {
    if (index != 0) {
      stream << ' ';
    }
    stream << std::showpos << values[index];
  }
  stream << ']';
  return stream.str();
}

const char * estimator_source_name(
  const SuperMimicEstimatorConfig & cfg,
  const SuperMimicEstimatedState & est) noexcept
{
  if (!est.valid) {
    return "invalid";
  }
  if (cfg.mode == StateEstimatorMode::FixedStanding) {
    return "fixed_standing";
  }
  if (est.used_odometry) {
    return "odometry";
  }
  if (est.used_fk_fallback) {
    return "fk_fallback";
  }
  return "fk_stance";
}

}  // namespace

class InputMonitorNode final : public rclcpp::Node {
public:
  InputMonitorNode()
  : Node("tienkung_input_monitor")
  {
    declare_parameter("robot_config_path", "");
    declare_parameter("print_hz", 1.0);
    declare_parameter("verbose", false);
    declare_parameter("leg_status_topic", "/leg/status");
    declare_parameter("arm_status_topic", "/arm/status");
    declare_parameter("head_status_topic", "/head/status");
    declare_parameter("waist_status_topic", "/waist/status");
    declare_parameter("imu_status_topic", "/imu/status");
    declare_parameter("odom_topic", "/state_estimator/odom");
    declare_parameter("motion_reference_topic", "/tienkung/motion_reference");
    declare_parameter("supermimic_reference_topic", "/walker_supermimic/reference");
    declare_parameter("joy_topic", "/sbus_data");
    declare_parameter("control_mode_topic", "/tienkung/control_mode");

    config_ = load_robot_config(get_parameter("robot_config_path").as_string());
    robot_io_ = std::make_unique<RobotIo>(config_);
    verbose_ = get_parameter("verbose").as_bool();

    if (config_.is_supermimic()) {
      estimator_ = std::make_unique<SuperMimicStateEstimator>(config_.supermimic_estimator);
      standing_ref_ = build_standing_supermimic_reference(
        config_.default_dof_pos, 0.0F, config_.standing_height_m);
      odom_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        get_parameter("odom_topic").as_string(), 10,
        [this](const nav_msgs::msg::Odometry::SharedPtr message) {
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
          ++odom_count_;
        });
      supermimic_ref_subscription_ =
        create_subscription<tienkung_interfaces::msg::SuperMimicReference>(
        get_parameter("supermimic_reference_topic").as_string(), 10,
        [this](const tienkung_interfaces::msg::SuperMimicReference::SharedPtr message) {
          supermimic_ref_valid_ = message->valid;
          ++motion_count_;
        });
    } else {
      motion_ = default_mimic_observation(config_);
      motion_subscription_ = create_subscription<tienkung_interfaces::msg::MotionReference>(
        get_parameter("motion_reference_topic").as_string(), 10,
        [this](const tienkung_interfaces::msg::MotionReference::SharedPtr message) {
          if (message->body_mimic.size() == config_.observation.n_mimic_obs) {
            motion_ = Eigen::Map<const Eigen::VectorXf>(
              message->body_mimic.data(), message->body_mimic.size());
          }
          ++motion_count_;
        });
    }

    leg_subscription_ = create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      get_parameter("leg_status_topic").as_string(), 100,
      [this](const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message) {
        robot_io_->ingest_leg_status(motor_samples(*message), now_sec());
        ++leg_count_;
      });
    arm_subscription_ = create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      get_parameter("arm_status_topic").as_string(), 100,
      [this](const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message) {
        robot_io_->ingest_arm_status(motor_samples(*message), now_sec());
        ++arm_count_;
      });
    head_subscription_ = create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      get_parameter("head_status_topic").as_string(), 100,
      [this](const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message) {
        robot_io_->ingest_head_status(motor_samples(*message), now_sec());
        ++head_count_;
      });
    waist_subscription_ = create_subscription<bodyctrl_msgs::msg::MotorStatusMsg>(
      get_parameter("waist_status_topic").as_string(), 100,
      [this](const bodyctrl_msgs::msg::MotorStatusMsg::SharedPtr message) {
        robot_io_->ingest_waist_status(motor_samples(*message), now_sec());
        ++waist_count_;
      });
    imu_subscription_ = create_subscription<bodyctrl_msgs::msg::Imu>(
      get_parameter("imu_status_topic").as_string(), 100,
      [this](const bodyctrl_msgs::msg::Imu::SharedPtr message) {
        robot_io_->ingest_imu_full(
          Eigen::Vector3f(message->euler.roll, message->euler.pitch, message->euler.yaw),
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
        ++imu_count_;
      });
    joy_subscription_ = create_subscription<sensor_msgs::msg::Joy>(
      get_parameter("joy_topic").as_string(), 100,
      [this](const sensor_msgs::msg::Joy::SharedPtr message) {
        joy_axes_ = message->axes;
        joy_buttons_.assign(message->buttons.begin(), message->buttons.end());
        last_joy_cmd_ = decode_joy_message(joy_axes_, joy_buttons_);
        ++joy_count_;
      });
    mode_subscription_ = create_subscription<tienkung_interfaces::msg::ControlMode>(
      get_parameter("control_mode_topic").as_string(), 10,
      [this](const tienkung_interfaces::msg::ControlMode::SharedPtr message) {
        control_mode_ = message->mode;
        ++mode_count_;
      });

    const double print_hz = std::max(0.1, get_parameter("print_hz").as_double());
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / print_hz),
      std::bind(&InputMonitorNode::print_summary, this));
  }

private:
  double now_sec()
  {
    return get_clock()->now().seconds();
  }

  void print_summary()
  {
    const auto state = robot_io_->snapshot();
    const auto defaults = Eigen::Map<const Eigen::VectorXf>(
      config_.default_dof_pos.data(), config_.default_dof_pos.size());
    const Eigen::VectorXf offset = state.dof_position - defaults;

    std::ostringstream stream;
    stream << "\n========================================================================\n"
           << "Input counts leg=" << leg_count_ << " arm=" << arm_count_
           << " waist=" << waist_count_ << " head=" << head_count_
           << " imu=" << imu_count_;
    if (config_.is_supermimic()) {
      stream << " odom=" << odom_count_;
    }
    stream << " motion=" << motion_count_
           << " joy=" << joy_count_ << " mode=" << mode_count_ << '\n'
           << "Complete leg=" << (state.leg_complete ? "true" : "false")
           << " arm=" << (state.arm_complete ? "true" : "false")
           << " waist=" << (state.waist_complete ? "true" : "false")
           << " head=" << (state.head_complete ? "true" : "false")
           << " imu_quat=" << (state.has_orientation_quat ? "true" : "false") << '\n'
           << "Control mode: " << mode_name(static_cast<ControlMode>(control_mode_)) << '\n'
           << "RPY: " << format_vector(state.rpy) << '\n'
           << "Angular velocity: " << format_vector(state.angular_velocity) << '\n';

    if (config_.is_supermimic()) {
      const auto est = estimator_->estimate(
        now_sec(), state.root_quat_w, state.angular_velocity,
        state.dof_position, state.dof_velocity);
      const Eigen::Vector3f g_b = sm_quat_apply_inverse(
        state.root_quat_w, Eigen::Vector3f(0.0F, 0.0F, -1.0F));
      const Eigen::VectorXf obs = build_supermimic_observation(
        est.valid ? est.root_z : config_.standing_height_m,
        state.root_quat_w,
        est.valid ? est.root_lin_vel_b : Eigen::Vector3f::Zero(),
        state.angular_velocity,
        state.dof_position,
        state.dof_velocity,
        standing_ref_);
      stream << std::fixed << std::setprecision(4)
             << "IMU quat (wxyz): " << format_vector(state.root_quat_w)
             << " norm=" << state.root_quat_w.norm()
             << " g_b=" << format_vector(g_b) << '\n'
             << "Estimator: valid=" << (est.valid ? "true" : "false")
             << " source=" << estimator_source_name(config_.supermimic_estimator, est)
             << " z=" << est.root_z << "m"
             << " v_b=" << format_vector(est.root_lin_vel_b)
             << " sole_z_rel=[L=" << est.left_sole_z_rel
             << ", R=" << est.right_sole_z_rel << "]\n"
             << "SuperMimic ref valid=" << (supermimic_ref_valid_ ? "true" : "false")
             << " rep_state_norm=" << obs.head<kSuperMimicStateDim>().norm()
             << " obs_dim=" << obs.size() << '\n';
    } else {
      ObservationBuilder builder(config_);
      const Eigen::VectorXf proprio = builder.build_proprio(
        state.angular_velocity, state.rpy, state.dof_position, state.dof_velocity,
        Eigen::VectorXf::Zero(config_.actions_size));
      stream << "Motion reference: " << format_vector(motion_) << '\n'
             << "Proprio norm: " << proprio.norm() << " dim=" << proprio.size() << '\n';
    }

    stream << "Joint position: " << format_vector(state.dof_position) << '\n'
           << "Joint offset: " << format_vector(offset) << '\n'
           << "Joint velocity: " << format_vector(state.dof_velocity);

    if (verbose_) {
      stream << "\nJoy axes=" << joy_axes_.size() << " buttons=" << joy_buttons_.size();
      if (last_joy_cmd_.has_value()) {
        stream << " requested="
               << (last_joy_cmd_->requested_mode.has_value() ?
          mode_name(*last_joy_cmd_->requested_mode) : "NONE")
               << " disable=" << (last_joy_cmd_->disable ? "true" : "false");
      }
      stream << "\nPer-joint (idx name can_id: pos / offset / vel):";
      for (std::size_t i = 0; i < config_.motor_num; ++i) {
        const auto idx = static_cast<Eigen::Index>(i);
        const std::string & jname = (i < config_.joint_order_policy.size()) ?
          config_.joint_order_policy[i] : ("joint_" + std::to_string(i));
        const int can_id = (i < config_.can_id_by_index.size()) ? config_.can_id_by_index[i] : -1;
        stream << '\n' << "  [" << std::setw(2) << i << "] "
               << std::left << std::setw(22) << jname << std::right
               << " (can=" << std::setw(2) << can_id << "): "
               << std::fixed << std::setprecision(3) << std::showpos
               << "pos=" << state.dof_position[idx]
               << " off=" << offset[idx]
               << " vel=" << state.dof_velocity[idx] << std::noshowpos;
      }
    }
    stream << "\n========================================================================";
    RCLCPP_INFO(get_logger(), "%s", stream.str().c_str());
  }

  RobotConfig config_;
  std::unique_ptr<RobotIo> robot_io_;
  std::unique_ptr<SuperMimicStateEstimator> estimator_;
  SuperMimicReference standing_ref_;
  bool supermimic_ref_valid_{false};
  Eigen::VectorXf motion_;
  std::vector<float> joy_axes_;
  std::vector<int> joy_buttons_;
  std::optional<JoystickCommand> last_joy_cmd_;
  bool verbose_{};
  unsigned char control_mode_{};
  std::size_t leg_count_{};
  std::size_t arm_count_{};
  std::size_t waist_count_{};
  std::size_t head_count_{};
  std::size_t imu_count_{};
  std::size_t odom_count_{};
  std::size_t motion_count_{};
  std::size_t joy_count_{};
  std::size_t mode_count_{};

  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr leg_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr arm_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr head_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::MotorStatusMsg>::SharedPtr waist_subscription_;
  rclcpp::Subscription<bodyctrl_msgs::msg::Imu>::SharedPtr imu_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
  rclcpp::Subscription<tienkung_interfaces::msg::MotionReference>::SharedPtr motion_subscription_;
  rclcpp::Subscription<tienkung_interfaces::msg::SuperMimicReference>::SharedPtr
    supermimic_ref_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_subscription_;
  rclcpp::Subscription<tienkung_interfaces::msg::ControlMode>::SharedPtr mode_subscription_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace tienkung_policy_runner

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<tienkung_policy_runner::InputMonitorNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("input_monitor_node"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}