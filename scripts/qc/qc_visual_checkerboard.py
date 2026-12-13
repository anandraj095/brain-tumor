#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checkerboard registration QC")
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    return parser.parse_args()


def _load_3d(path: Path) -> np.ndarray:
    data = nib.load(str(path)).get_fdata(dtype=np.float32)
    if data.ndim == 4:
        data = np.mean(data, axis=3)
    return data


def _normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    image -= np.min(image)
    denom = float(np.max(image))
    if denom > 0:
        image /= denom
    return image


def _checkerboard(a: np.ndarray, b: np.ndarray, block: int = 12) -> np.ndarray:
    output = np.zeros_like(a)
    for i in range(0, a.shape[0], block):
        for j in range(0, a.shape[1], block):
            use_a = ((i // block) + (j // block)) % 2 == 0
            output[i : i + block, j : j + block] = a[i : i + block, j : j + block] if use_a else b[i : i + block, j : j + block]
    return output


def main() -> int:
    args = parse_args()
    fixed = _load_3d(args.fixed)
    moving = _load_3d(args.moving)
    if fixed.shape != moving.shape:
        raise ValueError(f"Image shape mismatch: {fixed.shape} vs {moving.shape}")

    z = fixed.shape[2] // 2
    fixed_slice = _normalize(np.rot90(fixed[:, :, z]))
    moving_slice = _normalize(np.rot90(moving[:, :, z]))
    checker = _checkerboard(fixed_slice, moving_slice)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(fixed_slice, cmap="gray")
    axes[0].set_title("Fixed")
    axes[1].imshow(moving_slice, cmap="gray")
    axes[1].set_title("Moving")
    axes[2].imshow(checker, cmap="gray")
    axes[2].set_title("Checkerboard")
    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=160)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
