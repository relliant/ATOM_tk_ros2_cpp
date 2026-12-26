import json
from pathlib import Path

import numpy as np
import pytest

from tienkung_motion_source.supermimic_stream import (
    DEFAULT_STANDING_HEIGHT_M,
    OFFSETS,
    STALE_TICKS,
    SuperMimicNpzSource,
    SuperMimicRedisSource,
    build_standing_frame,
    decode_walker_frame,
    sample_window_to_reference,
)


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def mget(self, keys: list[str]) -> list[bytes | None]:
        return [self.store.get(k) for k in keys]


def _packet(vx: float = 0.0, vy: float = 0.0, h: float = 0.89, yaw_rate: float = 0.0, q0: float = 0.0) -> bytes:
    vals = [vx, vy, h, 0.01, -0.02, yaw_rate] + [q0] + [0.0] * 29
    return json.dumps(vals).encode()


def test_decode_walker_frame_integrates_pose_and_vel() -> None:
    f0 = decode_walker_frame(_packet(vx=0.5, vy=0.0, h=0.89, yaw_rate=0.2, q0=0.0), None)
    assert f0.shape == (73,)
    assert np.isclose(np.linalg.norm(f0[3:7]), 1.0, atol=1e-6)
    f1 = decode_walker_frame(_packet(vx=0.5, vy=0.1, h=0.90, yaw_rate=0.2, q0=0.04), f0)
    assert np.isclose(f1[39], 0.5, atol=1e-4)  # dz/dt = 0.01 * 50
    assert np.isclose(f1[43], 2.0, atol=1e-4)  # dq0/dt = 0.04 * 50


def test_redis_wait_for_fresh_and_stale_timeout() -> None:
    r = FakeRedis()
    r.store["action_body_walker"] = _packet(vx=0.3)
    r.store["motion_done_walker"] = b"0"
    r.store["t_action"] = b"1000"
    src = SuperMimicRedisSource(r, preview_steps=5, gmr_pose=True, stale_ticks=STALE_TICKS, wait_for_fresh=True)

    # First read ignores pre-existing stale packet.
    assert src.poll() is None
    assert src.poll() is None

    # Advancing timestamp starts filling the 5-frame preview buffer (6 samples = 5 intervals).
    sample = None
    for step in range(1, 6):
        r.store["t_action"] = str(1000 + step * 20).encode()
        assert src.poll() is None
    r.store["t_action"] = b"1120"
    sample = src.poll()
    assert sample is not None
    assert sample.valid and sample.segment_start
    assert sample.joint_pos.shape == (10, 30)
    assert sample.root_quat_w.shape == (10, 4)

    # Holding identical t_action for STALE_TICKS resets back to None (standing fallback).
    stopped = False
    for _ in range(STALE_TICKS + 1):
        if src.poll() is None:
            stopped = True
            break
    assert stopped


def test_redis_motion_done_and_hold_pause() -> None:
    r = FakeRedis()
    r.store["action_body_walker"] = _packet(vx=0.4, yaw_rate=0.5)
    r.store["motion_done_walker"] = b"0"
    r.store["t_action"] = b"2000"
    r.store["gmr_pose_walker"] = json.dumps([2000, 1, 0.0, 0.0, 0.0]).encode()
    src = SuperMimicRedisSource(r, preview_steps=5, gmr_pose=True, wait_for_fresh=False)
    for step in range(5):
        stamp = 2000 + step * 20
        r.store["t_action"] = str(stamp).encode()
        r.store["gmr_pose_walker"] = json.dumps([stamp, "hold"]).encode()
        assert src.poll() is None
    r.store["t_action"] = b"2100"
    r.store["gmr_pose_walker"] = json.dumps([2100, "hold"]).encode()
    s = src.poll()
    assert s is not None
    assert np.allclose(s.root_lin_vel_w[:2], 0.0, atol=1e-6)

    # motion_done_walker=1 ends stream once the buffered frames drain.
    r.store["motion_done_walker"] = b"1"
    for _ in range(6):
        last = src.poll()
    assert last is None


def test_walk_assist_disabled_by_default_and_rejected() -> None:
    r = FakeRedis()
    with pytest.raises(ValueError, match="disabled"):
        SuperMimicRedisSource(r, walk_assist=True)


def test_standing_and_npz_source_if_available() -> None:
    defaults = [0.0] * 30
    st = build_standing_frame(defaults, DEFAULT_STANDING_HEIGHT_M)
    ref = sample_window_to_reference(
        np.stack([st, st]), valid=False, gmr_pose_aligned=False, segment_start=False
    )
    assert not ref.valid
    assert ref.root_quat_w.shape == (10, 4)
    assert np.allclose(ref.root_quat_w[:, 0], 1.0)
    assert OFFSETS.tolist() == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]

    clip = Path(
        "/home/vega/lsy_ws/Humanoid/Teleoperation/supermimic/logs/"
        "walker_amass_check_20261215/heldout/007.npz"
    )
    if clip.exists():
        npz = SuperMimicNpzSource(clip, loop=True)
        s0 = npz.next_reference()
        s1 = npz.next_reference()
        assert s0.valid and s0.segment_start
        assert s1.valid and not s1.segment_start
        assert s0.joint_pos.shape == (10, 30)
