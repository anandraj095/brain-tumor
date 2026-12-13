#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Motion QC from MCFLIRT parameter file")
    parser.add_argument("--motion-par", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params = np.loadtxt(str(args.motion_par), dtype=np.float32)
    if params.ndim == 1:
        params = params[None, :]
    if params.shape[1] < 6:
        raise ValueError(f"Expected >=6 motion parameters per frame, got {params.shape}")

    rotations = params[:, :3]
    translations = params[:, 3:6]
    diff_rot = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(rotations, axis=0)])
    diff_trans = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(translations, axis=0)])
    fd = np.sum(np.abs(diff_trans), axis=1) + 50.0 * np.sum(np.abs(diff_rot), axis=1)

    payload = {
        "motion_parameter_file": str(args.motion_par),
        "n_frames": int(params.shape[0]),
        "mean_fd_mm": float(np.mean(fd)),
        "median_fd_mm": float(np.median(fd)),
        "max_fd_mm": float(np.max(fd)),
        "frames_fd_gt_0p5mm": int(np.sum(fd > 0.5)),
        "frames_fd_gt_1p0mm": int(np.sum(fd > 1.0)),
        "fd_mm": [float(v) for v in fd.tolist()],
        "mean_abs_translation_mm": [float(v) for v in np.mean(np.abs(translations), axis=0).tolist()],
        "mean_abs_rotation_rad": [float(v) for v in np.mean(np.abs(rotations), axis=0).tolist()],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
