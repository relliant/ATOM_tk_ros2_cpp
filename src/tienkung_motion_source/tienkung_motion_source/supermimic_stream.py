"""Pure-NumPy SuperMimic Walker Redis (PICO / ATOM_Teleop) and NPZ stream decoder.

Mirrors supermimic.walker.runtime.stream and supermimic.walker.runtime.reference
without requiring scipy or torch on the deployment host.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

FPS = 50
NUM_JOINTS = 30
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
OFFSETS = np.arange(NUM_GOAL_FRAMES, dtype=np.int64) * GOAL_FRAME_STRIDE
PREVIEW = int(OFFSETS[-1])  # 45
STALE_TICKS = 25  # ~0.5 s at 50 Hz
DEFAULT_STANDING_HEIGHT_M = 0.89

WALKER_JOINT_NAMES: tuple[str, ...] = (
    "hip_roll_l_joint",
    "hip_pitch_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_roll_r_joint",
    "hip_pitch_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "waist_yaw_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "head_roll_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_inv_wxyz(q: np.ndarray) -> np.ndarray:
    n2 = float(np.dot(q, q))
    if n2 <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64) / n2


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def _quat_to_euler_xyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = q_wxyz / np.linalg.norm(q_wxyz)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _quat_apply_wxyz(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = q_wxyz / np.linalg.norm(q_wxyz)
    w, xyz = float(q[0]), q[1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _quat_to_rotvec_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = q_wxyz / np.linalg.norm(q_wxyz)
    if q[0] < 0.0:
        q = -q
    xyz = q[1:4]
    sin_half = float(np.linalg.norm(xyz))
    cos_half = float(np.clip(q[0], -1.0, 1.0))
    if sin_half < 1e-8:
        return 2.0 * xyz
    angle = 2.0 * math.atan2(sin_half, cos_half)
    return xyz * (angle / sin_half)


def _rot2d(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class PlanarReference:
    """Align each continuous GMR segment once, matching supermimic.walker.runtime.stream."""

    def __init__(self) -> None:
        self.segment: int | None = None
        self.angle: float = 0.0
        self.rotation: np.ndarray = np.eye(2, dtype=np.float64)
        self.origin: np.ndarray = np.zeros(2, dtype=np.float64)

    @staticmethod
    def parse(stamp: int, packet: bytes | str | None) -> tuple[int, float, float, float] | str | None:
        if stamp < 0 or not packet or len(packet) > 256:
            return None
        try:
            fields = json.loads(packet)
            if (
                not isinstance(fields, list)
                or not fields
                or type(fields[0]) is not int
                or fields[0] != stamp
            ):
                return None
            if fields[1:] == ["hold"]:
                return "hold"
            _, segment, x, y, yaw = fields
            if (
                type(segment) is int
                and 0 < segment < 2**63
                and all(type(v) in (int, float) and abs(v) < 1e5 for v in (x, y, yaw))
                and abs(yaw) <= math.pi + 1e-6
            ):
                return segment, float(x), float(y), float(yaw)
        except (TypeError, ValueError):
            pass
        return None

    def align(self, xy: np.ndarray, heading: float, pose: tuple[int, float, float, float]) -> float:
        segment, x, y, yaw = pose
        if self.segment != segment:
            self.segment = segment
            self.angle = heading - yaw
            self.rotation = _rot2d(self.angle)
            self.origin = xy - self.rotation @ np.array([x, y], dtype=np.float64)
            return heading
        xy[:] = self.origin + self.rotation @ np.array([x, y], dtype=np.float64)
        return self.angle + yaw


def decode_walker_frame(
    packet: bytes | str,
    previous: np.ndarray | None,
    *,
    planar: PlanarReference | None = None,
    stamp: int = -1,
    pose_packet: bytes | str | None = None,
) -> np.ndarray:
    """Decode one 36-D (or 72-D split) action_body_walker packet into a 73-D world frame.

    Layout: [root_pos_w(3), root_quat_wxyz(4), joint_pos(30),
             root_lin_vel_w(3), root_ang_vel_w(3), joint_vel(30)]
    """
    raw = np.asarray(json.loads(packet), dtype=np.float64)
    if raw.shape not in ((36,), (72,)) or not np.isfinite(raw).all():
        raise ValueError("Expected 36 finite action_body_walker values or a pair of frames")
    vx, vy, height, roll, pitch, yaw_rate = (float(v) for v in raw[:6])
    joints = raw[6:36]
    frame = np.zeros(73, dtype=np.float32)
    yaw = 0.0
    old_q: np.ndarray | None = None
    xy = np.zeros(2, dtype=np.float64)
    frame[2] = float(height)
    frame[7:37] = joints.astype(np.float32)
    if previous is not None:
        old_q = np.asarray(previous[3:7], dtype=np.float64)
        yaw = float(_quat_to_euler_xyz(old_q)[2]) + yaw_rate / FPS
        xy = np.asarray(previous[:2], dtype=np.float64) + np.asarray(previous[37:39], dtype=np.float64) / FPS
        frame[39] = float((height - float(previous[2])) * FPS)
        frame[43:] = ((joints - np.asarray(previous[7:37], dtype=np.float64)) * FPS).astype(np.float32)
    if planar is not None:
        pose = planar.parse(stamp, pose_packet)
        if previous is None or pose is None or pose == "hold":
            planar.segment = None
        if pose == "hold":
            vx = vy = yaw_rate = 0.0
            if old_q is not None and previous is not None:
                xy = np.asarray(previous[:2], dtype=np.float64)
                yaw = float(_quat_to_euler_xyz(old_q)[2])
        elif pose is not None:
            yaw = planar.align(xy, yaw, pose)
    frame[:2] = xy.astype(np.float32)
    q_new = _quat_from_euler_xyz(roll, pitch, yaw)
    frame[3:7] = q_new.astype(np.float32)
    frame[37:39] = _quat_apply_wxyz(q_new, np.array([vx, vy, 0.0], dtype=np.float64))[:2].astype(np.float32)
    if old_q is not None:
        q_rel = _quat_mul_wxyz(q_new, _quat_inv_wxyz(old_q))
        frame[40:43] = (_quat_to_rotvec_wxyz(q_rel) * FPS).astype(np.float32)
    else:
        frame[42] = float(yaw_rate)
    if not np.isfinite(frame).all():
        raise ValueError("Non-finite reconstructed Walker frame")
    return frame


def parse_t_action_ms(timestamp: bytes | str | int | None) -> int:
    try:
        stamp = int(timestamp)  # type: ignore[arg-type]
        if 0 <= stamp < 2**63:
            return stamp
    except (TypeError, ValueError):
        pass
    return -1


@dataclass
class ReferenceSample:
    valid: bool
    gmr_pose_aligned: bool
    segment_start: bool
    root_pos_w: np.ndarray  # (10, 3) float32
    root_quat_w: np.ndarray  # (10, 4) float32 wxyz
    joint_pos: np.ndarray  # (10, 30) float32
    joint_vel: np.ndarray  # (10, 30) float32
    root_lin_vel_w: np.ndarray  # (3,) float32
    root_ang_vel_w: np.ndarray  # (3,) float32


def build_standing_frame(
    default_dof_pos: Sequence[float],
    standing_height_m: float = DEFAULT_STANDING_HEIGHT_M,
) -> np.ndarray:
    defaults = np.asarray(default_dof_pos, dtype=np.float32)
    if defaults.shape != (NUM_JOINTS,):
        raise ValueError(f"Expected {NUM_JOINTS} default_dof_pos entries, got {defaults.shape}")
    frame = np.zeros(73, dtype=np.float32)
    frame[2] = float(standing_height_m)
    frame[3] = 1.0  # identity quat wxyz
    frame[7:37] = defaults
    return frame


def sample_window_to_reference(
    window: np.ndarray,
    *,
    valid: bool,
    gmr_pose_aligned: bool,
    segment_start: bool,
) -> ReferenceSample:
    if window.ndim != 2 or window.shape[1] != 73 or window.shape[0] < 1:
        raise ValueError(f"Expected window shape [N>=1, 73], got {window.shape}")
    idx = np.minimum(OFFSETS, window.shape[0] - 1)
    refs = window[idx].astype(np.float32, copy=False)
    return ReferenceSample(
        valid=valid,
        gmr_pose_aligned=gmr_pose_aligned,
        segment_start=segment_start,
        root_pos_w=refs[:, :3].copy(),
        root_quat_w=refs[:, 3:7].copy(),
        joint_pos=refs[:, 7:37].copy(),
        joint_vel=refs[:, 43:73].copy(),
        root_lin_vel_w=refs[0, 37:40].copy(),
        root_ang_vel_w=refs[0, 40:43].copy(),
    )


class SuperMimicRedisSource:
    """Poll ATOM_Teleop Redis DB 15 with stale-packet filtering and 5-frame preview buffer."""

    def __init__(
        self,
        client: Any,
        *,
        preview_steps: int = 5,
        gmr_pose: bool = True,
        stale_ticks: int | None = STALE_TICKS,
        wait_for_fresh: bool = True,
        walk_assist: bool = False,
    ) -> None:
        if not 1 <= preview_steps <= PREVIEW:
            raise ValueError(f"preview_steps must be between 1 and {PREVIEW}")
        if stale_ticks is not None and stale_ticks < 1:
            raise ValueError("stale_ticks must be positive")
        if walk_assist:
            raise ValueError(
                "walk_assist is disabled by default for real-robot natural stepping; "
                "set walk_assist=False"
            )
        self.client = client
        self.preview_steps = int(preview_steps)
        self.gmr_pose = bool(gmr_pose)
        self.stale_ticks = stale_ticks
        self.wait_for_fresh = bool(wait_for_fresh)
        self.walk_assist = False
        self._keys = ["action_body_walker", "motion_done_walker"]
        if self.gmr_pose or self.stale_ticks is not None or self.wait_for_fresh:
            self._keys.append("t_action")
        if self.gmr_pose:
            self._keys.append("gmr_pose_walker")
        self._planar = PlanarReference() if self.gmr_pose else None
        self._queue: deque[tuple[np.ndarray | None, bool]] = deque(
            [(None, False)] * self.preview_steps, maxlen=self.preview_steps + 1
        )
        self._previous: np.ndarray | None = None
        self._primed = not self.wait_for_fresh
        self._waiting_stamp: int | None = None
        self._last_stamp: int | None = None
        self._same_stamp_ticks = 0
        self._in_segment = False
        self._prev_segment_id: int | None = None

    def _reset_stale(self, blocked_stamp: int) -> None:
        self._previous = None
        self._waiting_stamp = blocked_stamp
        self._last_stamp = None
        self._same_stamp_ticks = 0
        self._in_segment = False
        self._prev_segment_id = None
        if self._planar is not None:
            self._planar.segment = None
        self._queue.clear()
        self._queue.extend([(None, False)] * self.preview_steps)

    def reset(self) -> None:
        self._previous = None
        self._primed = not self.wait_for_fresh
        self._waiting_stamp = None
        self._last_stamp = None
        self._same_stamp_ticks = 0
        self._in_segment = False
        self._prev_segment_id = None
        if self._planar is not None:
            self._planar.segment = None
        self._queue.clear()
        self._queue.extend([(None, False)] * self.preview_steps)

    def poll(self) -> ReferenceSample | None:
        """Read one tick from Redis. Returns None when waiting/stale/done."""
        values = dict(zip(self._keys, self.client.mget(self._keys), strict=True))
        packet = values["action_body_walker"]
        gmr_aligned = False
        if packet is None or values["motion_done_walker"] == b"1":
            self._previous = None
            self._primed = True
            self._waiting_stamp = None
            self._last_stamp = None
            self._same_stamp_ticks = 0
            self._in_segment = False
            self._prev_segment_id = None
            if self._planar is not None:
                self._planar.segment = None
            self._queue.append((None, False))
        else:
            action_ms = parse_t_action_ms(values.get("t_action"))
            stale = False
            if not self._primed:
                self._primed = True
                if action_ms >= 0:
                    self._reset_stale(action_ms)
                    stale = True
            elif self._waiting_stamp is not None:
                if action_ms == self._waiting_stamp:
                    stale = True
                else:
                    self._waiting_stamp = None
            if not stale and self.stale_ticks is not None and action_ms >= 0:
                if action_ms == self._last_stamp:
                    self._same_stamp_ticks += 1
                    if self._same_stamp_ticks >= self.stale_ticks:
                        self._reset_stale(action_ms)
                        stale = True
                else:
                    self._last_stamp = action_ms
                    self._same_stamp_ticks = 0
            elif not stale and action_ms < 0:
                self._last_stamp = None
                self._same_stamp_ticks = 0
            if stale:
                return None
            self._previous = decode_walker_frame(
                packet,
                self._previous,
                planar=self._planar,
                stamp=action_ms,
                pose_packet=values.get("gmr_pose_walker"),
            )
            gmr_aligned = self._planar is not None and self._planar.segment is not None
            self._queue.append((self._previous, gmr_aligned))

        frames = []
        flags = []
        for frame, aligned in self._queue:
            if frame is None:
                break
            frames.append(frame)
            flags.append(aligned)
        if len(frames) < 2:
            self._in_segment = False
            return None
        current_segment = self._planar.segment if self._planar is not None else None
        segment_start = (not self._in_segment) or (
            current_segment is not None
            and self._prev_segment_id is not None
            and current_segment != self._prev_segment_id
        )
        self._in_segment = True
        self._prev_segment_id = current_segment
        return sample_window_to_reference(
            np.stack(frames),
            valid=True,
            gmr_pose_aligned=flags[min(1, len(flags) - 1)],
            segment_start=segment_start,
        )

    @staticmethod
    def send_state(
        client: Any,
        angular_vel_b: Sequence[float],
        rpy: Sequence[float],
        joint_pos: Sequence[float],
    ) -> None:
        """Optionally mirror robot proprioception back to Redis for ATOM_Teleop."""
        body = list(angular_vel_b[:3]) + list(rpy[:2]) + list(joint_pos[:NUM_JOINTS])
        client.mset(
            {
                "state_body_walker": json.dumps(body),
                "t_state": int(time.time() * 1000),
            }
        )


def load_supermimic_npz(
    path: str | Path,
    joint_names: Sequence[str] = WALKER_JOINT_NAMES,
) -> np.ndarray:
    """Load a SuperMimic 50 Hz .npz motion clip into [N, 73] float32 frames."""
    clip_path = Path(path)
    with np.load(clip_path, allow_pickle=False) as clip:
        fps = int(np.asarray(clip["fps"]).item())
        names = [str(n) for n in clip["joint_names"].tolist()]
        if fps != FPS or names != list(joint_names):
            raise ValueError(f"{clip_path}: expected {FPS} Hz and 30 joints in Walker MJCF order")
        fields = (
            ("root_pos_w", 3),
            ("root_quat_w", 4),
            ("joint_pos", NUM_JOINTS),
            ("root_lin_vel_w", 3),
            ("root_ang_vel_w", 3),
            ("joint_vel", NUM_JOINTS),
        )
        n = len(clip["joint_pos"])
        if n < 2 or any(clip[k].shape != (n, w) for k, w in fields):
            raise ValueError(f"{clip_path}: invalid Walker motion dimensions or < 2 frames")
        frames = np.column_stack([clip[k] for k, _ in fields]).astype(np.float32)
    if not np.isfinite(frames).all() or not np.allclose(
        np.linalg.norm(frames[:, 3:7], axis=1), 1.0, atol=1e-4
    ):
        raise ValueError(f"{clip_path}: expected finite frames and unit wxyz quaternions")
    return frames


class SuperMimicNpzSource:
    """Offline 50 Hz .npz clip player for safe dry-run and parity testing."""

    def __init__(
        self,
        path: str | Path,
        *,
        loop: bool = True,
        joint_names: Sequence[str] = WALKER_JOINT_NAMES,
    ) -> None:
        self.frames = load_supermimic_npz(path, joint_names=joint_names)
        self.loop = bool(loop)
        self.index = 0
        self._first = True

    def reset(self) -> None:
        self.index = 0
        self._first = True

    def next_reference(self) -> ReferenceSample:
        length = len(self.frames)
        window = self.frames[self.index : self.index + PREVIEW + 1]
        segment_start = self._first
        self._first = False
        sample = sample_window_to_reference(
            window,
            valid=True,
            gmr_pose_aligned=False,
            segment_start=segment_start,
        )
        if self.index + 1 < length - 1:
            self.index += 1
        elif self.loop:
            self.index = 0
            self._first = True
        return sample
