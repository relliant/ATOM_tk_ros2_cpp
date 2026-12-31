#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include <vector>

#include <gtest/gtest.h>

#include "tienkung_policy_runner/fsm.hpp"
#include "tienkung_policy_runner/joint_transmission.hpp"
#include "tienkung_policy_runner/motor_calibration.hpp"
#include "tienkung_policy_runner/observation_builder.hpp"
#include "tienkung_policy_runner/policy_runtime.hpp"
#include "tienkung_policy_runner/robot_config.hpp"
#include "tienkung_policy_runner/robot_io.hpp"
#include "tienkung_policy_runner/supermimic_obs.hpp"
#include "tienkung_policy_runner/supermimic_state_estimator.hpp"

#ifndef TEST_ROBOT_CONFIG_PATH
#error "TEST_ROBOT_CONFIG_PATH must be defined"
#endif

#ifndef TEST_WALKER_CONFIG_PATH
#error "TEST_WALKER_CONFIG_PATH must be defined"
#endif

#ifndef TEST_SUPERMIMIC_CONFIG_PATH
#error "TEST_SUPERMIMIC_CONFIG_PATH must be defined"
#endif

#ifndef TEST_SUPERMIMIC_MANIFEST_PATH
#error "TEST_SUPERMIMIC_MANIFEST_PATH must be defined"
#endif

namespace tk = tienkung_policy_runner;

TEST(RobotConfig, LoadsUniformActionScaleAndPdGains)
{
  const auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  EXPECT_EQ(config.motor_num, 20U);
  EXPECT_FLOAT_EQ(config.action_scale, 0.5F);
  EXPECT_FLOAT_EQ(config.clip_actions, 5.0F);
  EXPECT_EQ(config.joint_kp.size(), config.motor_num);
  EXPECT_EQ(config.joint_kd.size(), config.motor_num);
  EXPECT_FLOAT_EQ(config.joint_kp[0], 700.0F);
  EXPECT_FLOAT_EQ(config.joint_kd[19], 1.0F);
}

TEST(RobotConfig, LoadsWalkerContractAndBlockedHead)
{
  const auto config = tk::load_robot_config(TEST_WALKER_CONFIG_PATH);
  EXPECT_EQ(config.robot, "walker");
  EXPECT_EQ(config.motor_num, 30U);
  EXPECT_EQ(config.actions_size, 30U);
  EXPECT_EQ(config.observation.n_mimic_obs, 36U);
  EXPECT_EQ(config.observation.n_proprio, 95U);
  EXPECT_EQ(config.observation.total_obs_size, 1477U);
  EXPECT_EQ(config.head_indices, (std::vector<int>{13, 14, 15}));
  EXPECT_FALSE(config.require_head_status);
  EXPECT_EQ(config.blocked_action_indices, (std::vector<int>{13, 14, 15}));
  EXPECT_TRUE(config.fixed_arm_command.ids.empty());
}

TEST(RobotConfig, RejectsNonPositiveActionContractValues)
{
  std::ifstream source(TEST_ROBOT_CONFIG_PATH);
  ASSERT_TRUE(source);
  const std::string content(
    (std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());

  const auto expect_rejected = [&](const std::string & field, const std::string & invalid_value) {
      std::string invalid = content;
      const auto offset = invalid.find(field);
      EXPECT_NE(offset, std::string::npos);
      if (offset == std::string::npos) {
        return;
      }
      invalid.replace(offset, field.size(), invalid_value);
      const auto path = std::filesystem::temp_directory_path() / "invalid_tg22_config.yaml";
      std::ofstream(path) << invalid;
      EXPECT_THROW(tk::load_robot_config(path.string()), std::runtime_error);
      std::filesystem::remove(path);
    };

  expect_rejected("action_scale: 0.5", "action_scale: 0.0");
  expect_rejected("clip_actions: 5.0", "clip_actions: 0.0");
}

TEST(ObservationBuilder, MatchesHistoryAndUniformActionContract)
{
  const auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  tk::ObservationBuilder builder(config);
  const auto mimic = tk::default_mimic_observation(config);
  const Eigen::Vector3f angular_velocity(1.0F, 2.0F, 3.0F);
  const Eigen::Vector3f rpy(0.1F, -0.2F, 0.3F);
  const auto dof_position = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  const auto dof_velocity = Eigen::VectorXf::LinSpaced(config.motor_num, 0.0F, 19.0F);
  const auto last_action = Eigen::VectorXf::Ones(config.actions_size);

  const auto proprio = builder.build_proprio(
    angular_velocity, rpy, dof_position, dof_velocity, last_action);
  ASSERT_EQ(proprio.size(), static_cast<Eigen::Index>(config.observation.n_proprio));
  EXPECT_FLOAT_EQ(proprio[0], 0.25F);
  EXPECT_FLOAT_EQ(proprio[1], 0.5F);
  EXPECT_FLOAT_EQ(proprio[2], 0.75F);
  EXPECT_TRUE(proprio.segment(5, config.motor_num).isZero(1.0e-6F));

  const auto observation = builder.build_observation(
    mimic, angular_velocity, rpy, dof_position, dof_velocity, last_action);
  ASSERT_EQ(observation.size(), static_cast<Eigen::Index>(config.observation.total_obs_size));
  Eigen::VectorXf current(config.observation.n_obs_single);
  current << mimic, proprio;
  for (std::size_t frame = 0; frame < config.observation.history_len; ++frame) {
    const auto start = static_cast<Eigen::Index>(
      config.observation.n_obs_single * (frame + 1));
    EXPECT_TRUE(observation.segment(start, current.size()).isApprox(current));
  }

  const auto raw = Eigen::VectorXf::Constant(config.actions_size, 20.0F);
  const auto target = tk::postprocess_action(raw, config);
  EXPECT_TRUE(target.isApprox((dof_position.array() + 5.0F).matrix()));
}

TEST(ActionPostprocess, DerivesRawClipLimitFromTrainingContract)
{
  auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  config.action_scale = 0.25F;
  config.clip_actions = 5.0F;
  const auto defaults = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());

  const auto within_raw_limit = Eigen::VectorXf::Constant(config.actions_size, 12.0F);
  const auto within_target = tk::postprocess_action(within_raw_limit, config);
  EXPECT_TRUE(within_target.isApprox((defaults.array() + 3.0F).matrix()));

  const auto beyond_raw_limit = Eigen::VectorXf::Constant(config.actions_size, 40.0F);
  const auto clipped_target = tk::postprocess_action(beyond_raw_limit, config);
  EXPECT_TRUE(clipped_target.isApprox((defaults.array() + config.clip_actions).matrix()));
}

TEST(ActionPostprocess, BlocksConfiguredHeadActions)
{
  auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  config.blocked_action_indices = {13, 14, 15};
  const auto defaults = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  const auto raw = Eigen::VectorXf::Constant(config.actions_size, 2.0F);

  const auto target = tk::postprocess_action(raw, config);
  for (const int index : config.blocked_action_indices) {
    EXPECT_FLOAT_EQ(target[index], defaults[index]);
  }
  EXPECT_FLOAT_EQ(target[12], defaults[12] + 1.0F);
  EXPECT_FLOAT_EQ(target[16], defaults[16] + 1.0F);
}

TEST(PolicyFsm, RequiresCompletedZeroTransitionBeforePolicy)
{
  tk::PolicyFsm fsm(2.0);
  tk::JoystickCommand command;
  command.requested_mode = tk::ControlMode::Policy;
  EXPECT_EQ(fsm.update(0.0, command, true, true, true), tk::ControlMode::Zero);
  EXPECT_EQ(fsm.update(1.9, command, true, true, true), tk::ControlMode::Zero);
  EXPECT_EQ(fsm.update(2.0, command, true, true, true), tk::ControlMode::Policy);
  EXPECT_EQ(fsm.update(2.1, command, false, true, true), tk::ControlMode::Stop);
}

TEST(MotorCalibration, FeedbackCommandRoundTrip)
{
  auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  config.motor_num = 2;
  config.zero_pos_offset = {0.1F, 0.2F};
  config.zero_offset = {0.0F, 0.0F};
  config.motor_dir = {1.0F, -1.0F};
  config.ct_scale = {2.0F, 3.0F};
  tk::MotorCalibration calibration(config);
  Eigen::Vector2f position(0.4F, 0.8F);
  Eigen::Vector2f velocity(1.5F, -2.0F);
  Eigen::Vector2f current(0.5F, 1.0F);
  const auto state = calibration.convert_feedback(
    position, velocity, current, Eigen::Vector2f::Zero());
  EXPECT_TRUE(state.position.isApprox(Eigen::Vector2f(0.3F, -0.6F)));
  EXPECT_TRUE(state.velocity.isApprox(Eigen::Vector2f(1.5F, 2.0F)));
  EXPECT_TRUE(state.torque.isApprox(Eigen::Vector2f(1.0F, -3.0F)));
  const auto command = calibration.convert_command(
    state.position, state.velocity, state.torque, state.zero_count);
  EXPECT_TRUE(command.position.isApprox(position));
  EXPECT_TRUE(command.velocity.isApprox(velocity));
}

TEST(JointTransmission, LinearRoundTrip)
{
  Eigen::Matrix2f matrix;
  matrix << 0.5F, 0.5F, 0.5F, -0.5F;
  tk::LinearJointTransmission transmission(matrix);
  const tk::TransmissionState motor{
    Eigen::Vector2f(-0.6F, -0.4F),
    Eigen::Vector2f(1.0F, -0.5F),
    Eigen::Vector2f(2.0F, 0.5F)};
  const auto joint = transmission.motor_to_joint(motor);
  EXPECT_TRUE(joint.position.isApprox(Eigen::Vector2f(-0.5F, -0.1F)));
  EXPECT_TRUE(transmission.joint_to_motor(joint).position.isApprox(motor.position));
}

TEST(RobotIo, WalkerCommandGroupsExcludeBlockedHead)
{
  auto config = tk::load_robot_config(TEST_WALKER_CONFIG_PATH);
  config.ankle_transmission.kind = "identity";
  tk::RobotIo robot_io(config);
  const auto target = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  const auto kp = Eigen::Map<const Eigen::VectorXf>(
    config.joint_kp.data(), config.joint_kp.size());
  const auto kd = Eigen::Map<const Eigen::VectorXf>(
    config.joint_kd.data(), config.joint_kd.size());
  const auto command = robot_io.build_command(target, kp, kd);

  EXPECT_EQ(command.leg.size(), 12U);
  EXPECT_EQ(command.arm.size(), 14U);
  EXPECT_EQ(command.waist.size(), 1U);
  EXPECT_TRUE(command.head.empty());
  EXPECT_EQ(command.waist.front().can_id, 31);
  EXPECT_FLOAT_EQ(command.waist.front().position, target[12]);
  for (const auto & motor : command.leg) {
    EXPECT_NE(motor.can_id, 1);
    EXPECT_NE(motor.can_id, 2);
    EXPECT_NE(motor.can_id, 3);
  }
  for (const auto & motor : command.arm) {
    EXPECT_NE(motor.can_id, 1);
    EXPECT_NE(motor.can_id, 2);
    EXPECT_NE(motor.can_id, 3);
  }
}

TEST(RobotIo, BuildsLegAndArmGroupsFromConfig)
{
  auto config = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  config.ankle_transmission.kind = "identity";
  tk::RobotIo robot_io(config);
  robot_io.ingest_arm_status(
    {{15, 0.1F, 0.0F, 0.0F}, {16, 0.2F, 0.0F, 0.0F}, {17, 0.3F, 0.0F, 0.0F},
      {25, 0.4F, 0.0F, 0.0F}, {26, 0.5F, 0.0F, 0.0F}, {27, 0.6F, 0.0F, 0.0F}},
    1.0);
  const auto state = robot_io.snapshot();
  EXPECT_TRUE(state.fixed_arm_complete);
  EXPECT_TRUE(state.fixed_arm_position.isApprox(
    Eigen::VectorXf::LinSpaced(config.fixed_arm_command.ids.size(), 0.1F, 0.6F)));
  const auto target = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  const auto kp = Eigen::Map<const Eigen::VectorXf>(
    config.joint_kp.data(), config.joint_kp.size());
  const auto kd = Eigen::Map<const Eigen::VectorXf>(
    config.joint_kd.data(), config.joint_kd.size());
  const auto fixed_arm_target = Eigen::VectorXf::Constant(
    config.fixed_arm_command.ids.size(), 0.25F);
  const auto command = robot_io.build_command(
    target, kp, kd, Eigen::VectorXf(), Eigen::VectorXf(), fixed_arm_target);
  ASSERT_EQ(command.leg.size(), 12U);
  ASSERT_EQ(command.arm.size(), 14U);
  EXPECT_EQ(command.leg.front().can_id, 51);
  EXPECT_EQ(command.arm.front().can_id, 11);
  EXPECT_EQ(command.arm[8].can_id, 15);
  EXPECT_EQ(command.arm.back().can_id, 27);
  EXPECT_FLOAT_EQ(command.arm[8].position, 0.25F);
  EXPECT_FLOAT_EQ(command.arm[8].kp, 10.0F);
  EXPECT_FLOAT_EQ(command.arm[8].kd, 1.0F);
  EXPECT_FLOAT_EQ(command.leg.front().kp, 700.0F);
}

TEST(SuperMimic, LoadsContractAndManifestPdV2)
{
  const auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  EXPECT_TRUE(config.is_supermimic());
  EXPECT_EQ(config.robot, "walker");
  EXPECT_EQ(config.motor_num, 30U);
  EXPECT_EQ(config.actions_size, 30U);
  EXPECT_EQ(config.observation.n_proprio, 70U);
  EXPECT_EQ(config.observation.n_mimic_obs, 660U);
  EXPECT_EQ(config.observation.history_len, 1U);
  EXPECT_EQ(config.observation.total_obs_size, 730U);
  EXPECT_FALSE(config.action_clip_enabled);
  EXPECT_FLOAT_EQ(config.action_scale, 0.5F);
  EXPECT_FLOAT_EQ(config.torque_scale, 0.9F);
  EXPECT_FLOAT_EQ(config.joint_kp[4], 90.0F);
  EXPECT_FLOAT_EQ(config.joint_kd[4], 5.5F);
  EXPECT_FLOAT_EQ(config.joint_kp[5], 60.0F);
  EXPECT_FLOAT_EQ(config.joint_kd[5], 4.2F);
  EXPECT_FLOAT_EQ(config.joint_kp[3], 400.0F);
  EXPECT_FLOAT_EQ(config.joint_kp[12], 220.0F);
  EXPECT_EQ(config.blocked_action_indices, (std::vector<int>{13, 14, 15}));
  EXPECT_NO_THROW(tk::validate_manifest(TEST_SUPERMIMIC_MANIFEST_PATH, config));
}

TEST(SuperMimic, RejectsMismatchedManifestPdV2)
{
  auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  config.joint_kp[4] = 100.0F;
  EXPECT_THROW(tk::validate_manifest(TEST_SUPERMIMIC_MANIFEST_PATH, config), std::runtime_error);
}

TEST(SuperMimic, ActionPostprocessUnclippedAndBlocksHead)
{
  const auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  const Eigen::VectorXf raw = Eigen::VectorXf::Constant(30, 12.0F);
  const Eigen::VectorXf target = tk::postprocess_action(raw, config);
  EXPECT_FLOAT_EQ(target[0], config.default_dof_pos[0] + 6.0F);
  EXPECT_FLOAT_EQ(target[13], config.default_dof_pos[13]);
  EXPECT_FLOAT_EQ(target[14], config.default_dof_pos[14]);
  EXPECT_FLOAT_EQ(target[15], config.default_dof_pos[15]);
}

TEST(SuperMimic, ObservationLayoutAndRot6dOrder)
{
  const auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  const Eigen::Vector4f q_robot = tk::sm_quat_from_euler_xyz(Eigen::Vector3f(0.1F, -0.2F, 0.3F));
  const Eigen::Vector3f v_b(0.4F, -0.1F, 0.05F);
  const Eigen::Vector3f w_b(0.02F, -0.03F, 0.5F);
  const Eigen::VectorXf qj = Eigen::VectorXf::LinSpaced(30, -0.5F, 0.5F);
  const Eigen::VectorXf vj = Eigen::VectorXf::LinSpaced(30, -1.0F, 1.0F);
  tk::SuperMimicReference ref = tk::build_standing_supermimic_reference(
    config.default_dof_pos, 0.3F, 0.89F);

  const Eigen::VectorXf obs = tk::build_supermimic_observation(
    0.88F, q_robot, v_b, w_b, qj, vj, ref);
  ASSERT_EQ(obs.size(), 730);
  EXPECT_FLOAT_EQ(obs[0], 0.88F);
  const Eigen::Vector3f g_b = tk::sm_quat_apply_inverse(q_robot, Eigen::Vector3f(0.0F, 0.0F, -1.0F));
  EXPECT_TRUE(obs.segment<3>(1).isApprox(g_b, 1.0e-6F));
  EXPECT_TRUE(obs.segment<3>(4).isApprox(v_b, 1.0e-6F));
  EXPECT_TRUE(obs.segment<3>(7).isApprox(w_b, 1.0e-6F));
  EXPECT_TRUE(obs.segment(10, 30).isApprox(qj, 1.0e-6F));
  EXPECT_TRUE(obs.segment(40, 30).isApprox(vj, 1.0e-6F));
  EXPECT_TRUE(obs.segment(70, 30).isApprox(ref.joint_pos[0], 1.0e-6F));
  EXPECT_TRUE(obs.segment(100, 30).isApprox(ref.joint_vel[0], 1.0e-6F));

  // Verify rot6d matches row-major first two columns of R_rel.
  const Eigen::Vector4f q_rel = tk::sm_quat_mul(tk::sm_quat_inv(q_robot), ref.root_quat_w[0]);
  const Eigen::Matrix3f R_rel = tk::sm_matrix_from_quat(q_rel);
  EXPECT_FLOAT_EQ(obs[670], R_rel(0, 0));
  EXPECT_FLOAT_EQ(obs[671], R_rel(0, 1));
  EXPECT_FLOAT_EQ(obs[672], R_rel(1, 0));
  EXPECT_FLOAT_EQ(obs[673], R_rel(1, 1));
  EXPECT_FLOAT_EQ(obs[674], R_rel(2, 0));
  EXPECT_FLOAT_EQ(obs[675], R_rel(2, 1));
}

TEST(SuperMimic, StateEstimatorFkAndOdometryModes)
{
  const auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  const Eigen::VectorXf qj = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  const Eigen::VectorXf vj = Eigen::VectorXf::Zero(30);
  const Eigen::Vector4f q_id(1.0F, 0.0F, 0.0F, 0.0F);
  const auto fk = tk::compute_walker_leg_fk(q_id, Eigen::Vector3f::Zero(), qj, vj);
  // MuJoCo standing height gives ankle_roll_z = 0.056234, sole bottom = -0.057 -> 0.890766 m.
  EXPECT_NEAR(fk.pelvis_height_m, 0.890766F, 5.0e-4F);
  EXPECT_TRUE(fk.stance_vel_b.isZero(1.0e-5F));

  // Strict odometry fails closed when stale.
  tk::SuperMimicEstimatorConfig odom_cfg;
  odom_cfg.mode = tk::StateEstimatorMode::Odometry;
  odom_cfg.odom_timeout_sec = 0.1;
  odom_cfg.odom_velocity_in_world = true;
  tk::SuperMimicStateEstimator odom_est(odom_cfg);
  EXPECT_FALSE(odom_est.estimate(1.0, q_id, Eigen::Vector3f::Zero(), qj, vj).valid);
  const Eigen::Vector4f q_yaw90 = tk::sm_quat_from_yaw(1.5707963F);
  odom_est.ingest_odometry(Eigen::Vector3f(0.0F, 0.0F, 0.91F), Eigen::Vector3f(0.0F, 1.0F, 0.0F), 1.0);
  const auto est = odom_est.estimate(1.05, q_yaw90, Eigen::Vector3f::Zero(), qj, vj);
  EXPECT_TRUE(est.valid);
  EXPECT_TRUE(est.used_odometry);
  EXPECT_NEAR(est.root_z, 0.91F, 1.0e-5F);
  EXPECT_NEAR(est.root_lin_vel_b.x(), 1.0F, 1.0e-4F);
  EXPECT_NEAR(est.root_lin_vel_b.y(), 0.0F, 1.0e-4F);
  EXPECT_FALSE(odom_est.estimate(1.2, q_yaw90, Eigen::Vector3f::Zero(), qj, vj).valid);

  // odometry_with_fk_fallback falls back smoothly when odom times out.
  tk::SuperMimicEstimatorConfig fb_cfg;
  fb_cfg.mode = tk::StateEstimatorMode::OdometryWithFkFallback;
  fb_cfg.odom_timeout_sec = 0.1;
  tk::SuperMimicStateEstimator fb_est(fb_cfg);
  const auto fb = fb_est.estimate(1.0, q_id, Eigen::Vector3f::Zero(), qj, vj);
  EXPECT_TRUE(fb.valid);
  EXPECT_TRUE(fb.used_fk_fallback);
  EXPECT_NEAR(fb.root_z, 0.890766F, 5.0e-4F);

  // Clamping guards extreme values.
  odom_est.ingest_odometry(Eigen::Vector3f(0.0F, 0.0F, 5.0F), Eigen::Vector3f(50.0F, 0.0F, 0.0F), 2.0);
  const auto clamped = odom_est.estimate(2.01, q_id, Eigen::Vector3f::Zero(), qj, vj);
  EXPECT_FLOAT_EQ(clamped.root_z, odom_cfg.z_max_m);
  EXPECT_FLOAT_EQ(clamped.root_lin_vel_b.x(), odom_cfg.max_abs_vel_mps);
}

TEST(SuperMimic, PolicyRuntimeOnnxMetadataAndFsm)
{
  const std::string onnx_path =
    "/home/vega/lsy_ws/Humanoid/Teleoperation/supermimic/checkpoints/"
    "SuperMimic-GenCoord-Walker/sim2sim/baseline_s4_pdv2_34k_20261226.onnx";
  if (!std::filesystem::exists(onnx_path)) {
    GTEST_SKIP() << "Baseline ONNX not present on this host";
  }
  const auto config = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  tk::PolicyRuntime runtime(config, onnx_path, "cpu", 1.0, 0.5, false);

  tk::BodyState state;
  state.dof_position = Eigen::Map<const Eigen::VectorXf>(
    config.default_dof_pos.data(), config.default_dof_pos.size());
  state.dof_velocity = Eigen::VectorXf::Zero(30);
  state.dof_torque = Eigen::VectorXf::Zero(30);
  state.root_quat_w = Eigen::Vector4f(1.0F, 0.0F, 0.0F, 0.0F);
  state.angular_velocity.setZero();

  tk::JoystickCommand joy;
  joy.requested_mode = tk::ControlMode::Zero;
  tk::SuperMimicReference ref;
  const auto s0 = runtime.step_supermimic(
    0.0, state, joy, 0.89F, Eigen::Vector3f::Zero(), ref, true, true, false);
  EXPECT_EQ(s0.mode, tk::ControlMode::Zero);
  EXPECT_FALSE(s0.inference_executed);

  joy.requested_mode = tk::ControlMode::Policy;
  EXPECT_EQ(
    runtime.step_supermimic(
      0.5, state, joy, 0.89F, Eigen::Vector3f::Zero(), ref, true, true, false).mode,
    tk::ControlMode::Zero);
  const auto s_pol = runtime.step_supermimic(
    1.1, state, joy, 0.89F, Eigen::Vector3f::Zero(), ref, true, true, false);
  EXPECT_EQ(s_pol.mode, tk::ControlMode::Policy);
  EXPECT_TRUE(s_pol.inference_executed);
  ASSERT_EQ(s_pol.observation.size(), 730);
  ASSERT_EQ(s_pol.raw_action.size(), 30);
  EXPECT_TRUE(s_pol.raw_action.allFinite());
  EXPECT_FLOAT_EQ(s_pol.target_position[13], config.default_dof_pos[13]);
  EXPECT_FLOAT_EQ(s_pol.target_position[14], config.default_dof_pos[14]);
  EXPECT_FLOAT_EQ(s_pol.target_position[15], config.default_dof_pos[15]);

  // Dropping state_ready forces STOP immediately.
  const auto s_stop = runtime.step_supermimic(
    1.2, state, joy, 0.89F, Eigen::Vector3f::Zero(), ref, false, true, false);
  EXPECT_EQ(s_stop.mode, tk::ControlMode::Stop);
}

TEST(SuperMimic, StopButtonPriorityAndStopKdScale)
{
  // 12-axis SBUS: C (axes[10]=1) must take priority over D (axes[11]=1) and A (axes[8]=1).
  std::vector<float> sbus_axes(12, 0.0F);
  sbus_axes[8] = 1.0F;   // A -> POLICY
  sbus_axes[10] = 1.0F;  // C -> STOP
  sbus_axes[11] = 1.0F;  // D -> ZERO
  const auto cmd_sbus = tk::decode_joy_message(sbus_axes, {});
  ASSERT_TRUE(cmd_sbus.requested_mode.has_value());
  EXPECT_EQ(*cmd_sbus.requested_mode, tk::ControlMode::Stop);

  // Gamepad fallback: buttons[3] (STOP) must take priority over buttons[2] (ZERO) and buttons[0].
  std::vector<float> pad_axes(6, 0.0F);
  std::vector<int> pad_buttons(8, 0);
  pad_buttons[0] = 1;
  pad_buttons[2] = 1;
  pad_buttons[3] = 1;
  const auto cmd_pad = tk::decode_joy_message(pad_axes, pad_buttons);
  ASSERT_TRUE(cmd_pad.requested_mode.has_value());
  EXPECT_EQ(*cmd_pad.requested_mode, tk::ControlMode::Stop);

  const auto sm_cfg = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  EXPECT_FLOAT_EQ(sm_cfg.stop_kd_scale, 0.25F);
  const auto legacy_cfg = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  EXPECT_FLOAT_EQ(legacy_cfg.stop_kd_scale, 1.0F);
}

TEST(SuperMimic, ParallelAnklePdConversionAndLegacyDefault)
{
  auto sm_cfg = tk::load_robot_config(TEST_SUPERMIMIC_CONFIG_PATH);
  EXPECT_FLOAT_EQ(sm_cfg.supermimic_estimator.fk_velocity_alpha, 0.25F);
  EXPECT_EQ(sm_cfg.ankle_transmission.pd_conversion, "pitch_matched_symmetric");
  EXPECT_FLOAT_EQ(sm_cfg.ankle_transmission.motor_kp_scale, 1.0F);
  EXPECT_FLOAT_EQ(sm_cfg.ankle_transmission.motor_kd_scale, 1.0F);

  const auto legacy_cfg = tk::load_robot_config(TEST_ROBOT_CONFIG_PATH);
  EXPECT_EQ(legacy_cfg.ankle_transmission.pd_conversion, "none");

  tk::RobotIo io(sm_cfg);
  const Eigen::VectorXf q = Eigen::Map<const Eigen::VectorXf>(
    sm_cfg.default_dof_pos.data(), sm_cfg.default_dof_pos.size());
  const Eigen::VectorXf kp = Eigen::Map<const Eigen::VectorXf>(
    sm_cfg.joint_kp.data(), sm_cfg.joint_kp.size());
  const Eigen::VectorXf kd = Eigen::Map<const Eigen::VectorXf>(
    sm_cfg.joint_kd.data(), sm_cfg.joint_kd.size());

  const auto cmd = io.build_command(q, kp, kd);
  ASSERT_EQ(cmd.leg.size(), 12U);
  // Knee (idx 3, CAN 54) stays untouched at joint-space PD-v2 (400 / 22).
  EXPECT_EQ(cmd.leg[3].can_id, 54);
  EXPECT_FLOAT_EQ(cmd.leg[3].kp, 400.0F);
  EXPECT_FLOAT_EQ(cmd.leg[3].kd, 22.0F);
  // Parallel ankle motors (CAN 55/56, 65/66) receive symmetric pitch-matched motor PD (45 / 2.75).
  for (const std::size_t idx : {4U, 5U, 10U, 11U}) {
    EXPECT_FLOAT_EQ(cmd.leg[idx].kp, 45.0F);
    EXPECT_FLOAT_EQ(cmd.leg[idx].kd, 2.75F);
  }

  // STOP mode (kp=0, kd scaled by stop_kd_scale=0.25) keeps symmetric softened ankle damping.
  const auto stop_cmd = io.build_command(
    q, Eigen::VectorXf::Zero(30), kd * sm_cfg.stop_kd_scale);
  for (const std::size_t idx : {4U, 5U, 10U, 11U}) {
    EXPECT_FLOAT_EQ(stop_cmd.leg[idx].kp, 0.0F);
    EXPECT_FLOAT_EQ(stop_cmd.leg[idx].kd, 0.6875F);
  }

  // Optional hardware fine-tuning scales work without breaking ONNX joint_kp_p validation.
  sm_cfg.ankle_transmission.motor_kp_scale = 0.8F;
  sm_cfg.ankle_transmission.motor_kd_scale = 1.1F;
  tk::RobotIo scaled_io(sm_cfg);
  const auto scaled_cmd = scaled_io.build_command(q, kp, kd);
  for (const std::size_t idx : {4U, 5U, 10U, 11U}) {
    EXPECT_FLOAT_EQ(scaled_cmd.leg[idx].kp, 36.0F);
    EXPECT_NEAR(scaled_cmd.leg[idx].kd, 3.025F, 1.0e-5F);
  }
}