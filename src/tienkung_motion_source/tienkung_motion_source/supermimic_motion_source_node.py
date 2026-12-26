from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
import yaml
from rclpy.node import Node

from tienkung_interfaces.msg import ControlMode, SuperMimicReference

from .supermimic_stream import (
    DEFAULT_STANDING_HEIGHT_M,
    FPS,
    STALE_TICKS,
    SuperMimicNpzSource,
    SuperMimicRedisSource,
    build_standing_frame,
    sample_window_to_reference,
)


def _load_defaults(robot_config_path: str) -> tuple[np.ndarray, float]:
    path = Path(robot_config_path)
    if not path.is_file():
        raise ValueError(f"robot_config_path does not exist: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    defaults = np.asarray(config["default_dof_pos"], dtype=np.float32)
    standing_height = float(config.get("standing_height_m", DEFAULT_STANDING_HEIGHT_M))
    return defaults, standing_height


class SuperMimicMotionSourceNode(Node):
    """Publishes SuperMimicReference (10 future frames, 50 Hz) from Redis, NPZ, or standing."""

    def __init__(self) -> None:
        super().__init__("supermimic_motion_source")
        self.declare_parameter("source_mode", "redis")  # "redis", "npz", or "stand"
        self.declare_parameter("robot_config_path", "")
        self.declare_parameter("motion_file", "")
        self.declare_parameter("redis_url", "redis://127.0.0.1:6379/15")
        self.declare_parameter("preview_steps", 5)
        self.declare_parameter("gmr_pose", True)
        self.declare_parameter("walk_assist", False)
        self.declare_parameter("stale_ticks", STALE_TICKS)
        self.declare_parameter("wait_for_fresh", True)
        self.declare_parameter("loop", True)
        self.declare_parameter("start_paused", True)
        self.declare_parameter("publish_hz", float(FPS))
        self.declare_parameter("control_mode_topic", "/walker_supermimic/control_mode")
        self.declare_parameter("supermimic_reference_topic", "/walker_supermimic/reference")

        self.source_mode = str(self.get_parameter("source_mode").value).strip().lower()
        if self.source_mode not in ("redis", "npz", "stand"):
            raise ValueError(f"Unsupported source_mode: {self.source_mode}")
        self.publish_hz = float(self.get_parameter("publish_hz").value)
        if self.publish_hz <= 0.0:
            raise ValueError("publish_hz must be positive")
        self.start_paused = bool(self.get_parameter("start_paused").value)
        self.walk_assist = bool(self.get_parameter("walk_assist").value)
        if self.walk_assist:
            raise ValueError(
                "walk_assist defaults to false for natural stepping and is disabled in this node"
            )

        robot_config_path = str(self.get_parameter("robot_config_path").value)
        default_dof_pos, standing_height = _load_defaults(robot_config_path)
        standing_frame = build_standing_frame(default_dof_pos, standing_height)
        self._standing_sample = sample_window_to_reference(
            np.stack([standing_frame, standing_frame]),
            valid=False,
            gmr_pose_aligned=False,
            segment_start=False,
        )

        self._redis_client = None
        self._redis_source: Optional[SuperMimicRedisSource] = None
        self._npz_source: Optional[SuperMimicNpzSource] = None
        self._last_redis_error_log = 0.0

        if self.source_mode == "redis":
            import redis

            redis_url = str(self.get_parameter("redis_url").value)
            self._redis_client = redis.Redis.from_url(redis_url, socket_timeout=0.1)
            self._redis_source = SuperMimicRedisSource(
                self._redis_client,
                preview_steps=int(self.get_parameter("preview_steps").value),
                gmr_pose=bool(self.get_parameter("gmr_pose").value),
                stale_ticks=int(self.get_parameter("stale_ticks").value),
                wait_for_fresh=bool(self.get_parameter("wait_for_fresh").value),
                walk_assist=False,
            )
            self.get_logger().info(
                f"SuperMimic Redis source configured: url={redis_url} "
                f"preview={self._redis_source.preview_steps} "
                f"gmr_pose={self._redis_source.gmr_pose} "
                f"stale_ticks={self._redis_source.stale_ticks} "
                f"walk_assist=false"
            )
        elif self.source_mode == "npz":
            motion_file = str(self.get_parameter("motion_file").value)
            if not motion_file:
                raise ValueError("motion_file is required when source_mode='npz'")
            self._npz_source = SuperMimicNpzSource(
                motion_file, loop=bool(self.get_parameter("loop").value)
            )
            self.get_logger().info(
                f"SuperMimic NPZ source loaded: {motion_file} "
                f"({len(self._npz_source.frames)} frames, loop={self._npz_source.loop})"
            )
        else:
            self.get_logger().info("SuperMimic standing-only reference mode active")

        self.current_mode = ControlMode.STOP if self.start_paused else ControlMode.POLICY
        self._pub = self.create_publisher(
            SuperMimicReference,
            str(self.get_parameter("supermimic_reference_topic").value),
            10,
        )
        self.create_subscription(
            ControlMode,
            str(self.get_parameter("control_mode_topic").value),
            self._on_control_mode,
            10,
        )
        self.timer = self.create_timer(1.0 / self.publish_hz, self._tick)

    def _on_control_mode(self, msg: ControlMode) -> None:
        if self.current_mode != msg.mode:
            self.get_logger().info(f"Control mode changed: {self.current_mode} -> {msg.mode}")
            if msg.mode == ControlMode.POLICY:
                if self._redis_source is not None:
                    self._redis_source.reset()
                if self._npz_source is not None:
                    self._npz_source.reset()
            self.current_mode = msg.mode

    def _publish(self, sample) -> None:
        msg = SuperMimicReference()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.valid = bool(sample.valid)
        msg.gmr_pose_aligned = bool(sample.gmr_pose_aligned)
        msg.segment_start = bool(sample.segment_start)
        msg.root_pos_w = sample.root_pos_w.reshape(-1).tolist()
        msg.root_quat_w = sample.root_quat_w.reshape(-1).tolist()
        msg.joint_pos = sample.joint_pos.reshape(-1).tolist()
        msg.joint_vel = sample.joint_vel.reshape(-1).tolist()
        msg.root_lin_vel_w = sample.root_lin_vel_w.reshape(-1).tolist()
        msg.root_ang_vel_w = sample.root_ang_vel_w.reshape(-1).tolist()
        self._pub.publish(msg)

    def _tick(self) -> None:
        if self.current_mode != ControlMode.POLICY:
            self._publish(self._standing_sample)
            return

        if self.source_mode == "stand":
            self._publish(self._standing_sample)
            return

        if self.source_mode == "npz" and self._npz_source is not None:
            self._publish(self._npz_source.next_reference())
            return

        if self.source_mode == "redis" and self._redis_source is not None:
            try:
                sample = self._redis_source.poll()
            except Exception as exc:  # noqa: BLE001
                now_sec = self.get_clock().now().nanoseconds / 1e9
                if now_sec - self._last_redis_error_log >= 2.0:
                    self.get_logger().warning(
                        f"Redis poll failed ({exc}); holding local standing reference"
                    )
                    self._last_redis_error_log = now_sec
                self._redis_source.reset()
                sample = None
            self._publish(sample if sample is not None else self._standing_sample)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SuperMimicMotionSourceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
