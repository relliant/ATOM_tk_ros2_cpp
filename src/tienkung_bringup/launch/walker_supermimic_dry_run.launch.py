from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("tienkung_bringup"))
    robot_config = str(share / "config" / "walker_supermimic_config.yaml")
    manifest_config = str(share / "config" / "walker_supermimic_manifest.yaml")
    node_config = str(share / "config" / "policy_runner.yaml")
    motion_config = str(share / "config" / "walker_supermimic_motion_source.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("policy_path", default_value=""),
        DeclareLaunchArgument("manifest_path", default_value=manifest_config),
        DeclareLaunchArgument("robot_config_path", default_value=robot_config),
        DeclareLaunchArgument("device", default_value="cpu"),
        DeclareLaunchArgument("zero_duration", default_value="2.0"),
        DeclareLaunchArgument("motion_reference_interpolation_sec", default_value="2.0"),
        DeclareLaunchArgument("report_interval", default_value="5.0"),
        DeclareLaunchArgument("use_motion_source", default_value="true"),
        DeclareLaunchArgument("source_mode", default_value="redis"),
        DeclareLaunchArgument("motion_file", default_value=""),
        DeclareLaunchArgument("redis_url", default_value="redis://127.0.0.1:6379/15"),
        DeclareLaunchArgument("preview_steps", default_value="5"),
        DeclareLaunchArgument("gmr_pose", default_value="true"),
        DeclareLaunchArgument("odom_topic", default_value="/state_estimator/odom"),
        DeclareLaunchArgument("use_joy_node", default_value="false"),
        DeclareLaunchArgument("joy_device", default_value="/dev/input/js0"),
        DeclareLaunchArgument("enable_runtime_log", default_value="false"),
        DeclareLaunchArgument("log_dir", default_value="/tmp"),
        Node(
            package="joy",
            executable="joy_node",
            name="walker_supermimic_joy_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("use_joy_node")),
            parameters=[{"device": LaunchConfiguration("joy_device")}],
            remappings=[("joy", "/sbus_data")],
        ),
        Node(
            package="tienkung_motion_source",
            executable="supermimic_motion_source_node",
            name="supermimic_motion_source",
            output="screen",
            condition=IfCondition(LaunchConfiguration("use_motion_source")),
            parameters=[
                motion_config,
                {
                    "source_mode": LaunchConfiguration("source_mode"),
                    "motion_file": LaunchConfiguration("motion_file"),
                    "redis_url": LaunchConfiguration("redis_url"),
                    "preview_steps": ParameterValue(
                        LaunchConfiguration("preview_steps"), value_type=int
                    ),
                    "gmr_pose": ParameterValue(
                        LaunchConfiguration("gmr_pose"), value_type=bool
                    ),
                    "walk_assist": False,
                    "robot_config_path": LaunchConfiguration("robot_config_path"),
                    "control_mode_topic": "/walker_supermimic/control_mode",
                    "supermimic_reference_topic": "/walker_supermimic/reference",
                },
            ],
        ),
        Node(
            package="tienkung_policy_runner",
            executable="dry_run_node",
            name="walker_supermimic_dry_run",
            output="screen",
            parameters=[
                node_config,
                {
                    "policy_path": LaunchConfiguration("policy_path"),
                    "manifest_path": LaunchConfiguration("manifest_path"),
                    "robot_config_path": LaunchConfiguration("robot_config_path"),
                    "device": LaunchConfiguration("device"),
                    "odom_topic": LaunchConfiguration("odom_topic"),
                    "supermimic_reference_topic": "/walker_supermimic/reference",
                    "control_mode_topic": "/walker_supermimic/control_mode",
                    "zero_duration_sec": ParameterValue(
                        LaunchConfiguration("zero_duration"), value_type=float
                    ),
                    "motion_reference_interpolation_sec": ParameterValue(
                        LaunchConfiguration("motion_reference_interpolation_sec"),
                        value_type=float,
                    ),
                    "report_interval_sec": ParameterValue(
                        LaunchConfiguration("report_interval"), value_type=float
                    ),
                    "require_motion_source": ParameterValue(
                        LaunchConfiguration("use_motion_source"), value_type=bool
                    ),
                    "enable_runtime_log": ParameterValue(
                        LaunchConfiguration("enable_runtime_log"), value_type=bool
                    ),
                    "log_dir": LaunchConfiguration("log_dir"),
                },
            ],
        ),
    ])
