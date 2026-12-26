#!/usr/bin/env python3
"""Validate a SuperMimic Walker ONNX policy (730 -> 30, PD-v2) against its manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

EXPECTED_INPUT = 730
EXPECTED_OUTPUT = 30
EXPECTED_FORMAT = "supermimic.walker.gencoord.motion.v1"
EXPECTED_METADATA_KEY = "supermimic.walker"
EXPECTED_OFFSETS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_policy(
    policy_path: Path,
    manifest_path: Path | None = None,
    *,
    check_sha256: bool = True,
) -> dict:
    import onnxruntime as ort

    if not policy_path.is_file():
        raise FileNotFoundError(f"ONNX policy not found: {policy_path}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(policy_path), opts, providers=["CPUExecutionProvider"])

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Policy must expose exactly one input and one output")
    if inputs[0].name != "obs" or outputs[0].name != "actions":
        raise ValueError(f"Expected I/O names ('obs', 'actions'), got ({inputs[0].name}, {outputs[0].name})")
    if inputs[0].shape != [1, EXPECTED_INPUT]:
        raise ValueError(f"Expected input shape [1, {EXPECTED_INPUT}], got {inputs[0].shape}")
    if outputs[0].shape != [1, EXPECTED_OUTPUT]:
        raise ValueError(f"Expected output shape [1, {EXPECTED_OUTPUT}], got {outputs[0].shape}")

    meta_map = session.get_modelmeta().custom_metadata_map
    if EXPECTED_METADATA_KEY not in meta_map:
        raise ValueError(f"Missing required ONNX metadata key '{EXPECTED_METADATA_KEY}'")
    meta = json.loads(meta_map[EXPECTED_METADATA_KEY])

    if meta.get("format") != EXPECTED_FORMAT:
        raise ValueError(f"Unexpected format: {meta.get('format')}")
    if meta.get("fps") != 50:
        raise ValueError(f"Expected fps=50, got {meta.get('fps')}")
    if meta.get("offsets") != EXPECTED_OFFSETS:
        raise ValueError(f"Expected offsets={EXPECTED_OFFSETS}, got {meta.get('offsets')}")
    if len(meta.get("joint_names", [])) != EXPECTED_OUTPUT:
        raise ValueError("Metadata joint_names must have 30 entries")
    for key in ("default_joint_pos", "kp", "kd", "torque_limits"):
        if len(meta.get(key, [])) != EXPECTED_OUTPUT:
            raise ValueError(f"Metadata '{key}' must have 30 entries")

    onnx_digest = _sha256(policy_path)
    if manifest_path is not None:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if check_sha256 and manifest.get("onnx_sha256") and manifest["onnx_sha256"] != onnx_digest:
            raise ValueError(
                f"ONNX SHA-256 mismatch: file={onnx_digest}, manifest={manifest['onnx_sha256']}"
            )
        if manifest.get("joint_order_policy") != meta["joint_names"]:
            raise ValueError("joint_order_policy mismatch between ONNX metadata and manifest")
        np.testing.assert_allclose(
            meta["default_joint_pos"], manifest["default_dof_pos"], atol=1e-5, rtol=0.0
        )
        np.testing.assert_allclose(meta["kp"], manifest["joint_kp_p"], atol=1e-5, rtol=0.0)
        np.testing.assert_allclose(meta["kd"], manifest["joint_kd_p"], atol=1e-5, rtol=0.0)
        if "ankle_pd" in manifest and "ankle_pd" in meta:
            np.testing.assert_allclose(meta["ankle_pd"], manifest["ankle_pd"], atol=1e-5, rtol=0.0)
        if "scale" in meta and "action_scale" in manifest:
            np.testing.assert_allclose(
                meta["scale"], manifest["action_scale"][0], atol=1e-6, rtol=0.0
            )

    # Smoke-test one CPU forward pass on zeros
    out = session.run(["actions"], {"obs": np.zeros((1, EXPECTED_INPUT), dtype=np.float32)})[0]
    if out.shape != (1, EXPECTED_OUTPUT) or not np.isfinite(out).all():
        raise ValueError(f"Invalid ONNX smoke-test output: shape={out.shape}")

    print(
        f"valid SuperMimic Walker policy: input={inputs[0].shape} output={outputs[0].shape} "
        f"ankle_pd={meta.get('ankle_pd')} sha256={onnx_digest}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()
    validate_policy(args.policy, args.manifest, check_sha256=not args.skip_sha256)


if __name__ == "__main__":
    main()
