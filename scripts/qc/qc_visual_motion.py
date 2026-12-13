#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Motion QC figure from MCFLIRT parameter file")
    parser.add_argument("--motion-par", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params = np.loadtxt(str(args.motion_par), dtype=np.float32)
    if params.ndim == 1:
        params = params[None, :]

    rotations = params[:, :3]
    translations = params[:, 3:6]
    diff_rot = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(rotations, axis=0)])
    diff_trans = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(translations, axis=0)])
    fd = np.sum(np.abs(diff_trans), axis=1) + 50.0 * np.sum(np.abs(diff_rot), axis=1)
    frames = np.arange(params.shape[0])

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(frames, translations)
    axes[0].set_ylabel("mm")
    axes[0].set_title("Translations")
    axes[0].legend(["x", "y", "z"], loc="upper right")

    axes[1].plot(frames, rotations)
    axes[1].set_ylabel("rad")
    axes[1].set_title("Rotations")
    axes[1].legend(["pitch", "roll", "yaw"], loc="upper right")

    axes[2].plot(frames, fd, color="black")
    axes[2].axhline(0.5, color="orange", linestyle="--", linewidth=1)
    axes[2].axhline(1.0, color="red", linestyle="--", linewidth=1)
    axes[2].set_ylabel("FD (mm)")
    axes[2].set_xlabel("Frame")
    axes[2].set_title("Framewise displacement")

    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=160)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
