#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIF QC visual")
    parser.add_argument("--aif-json", type=Path, required=True)
    parser.add_argument("--reference-volume", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(args.aif_json.read_text(encoding="utf-8"))
    curve = np.asarray(payload.get("curve", []), dtype=np.float32)
    tr_s = float(payload.get("tr_s", 1.0))
    voxel = payload.get("voxel_indices", [0, 0, 0])

    ref = nib.load(str(args.reference_volume)).get_fdata(dtype=np.float32)
    if ref.ndim == 4:
        ref = np.mean(ref, axis=3)
    z = int(np.clip(voxel[2], 0, ref.shape[2] - 1))
    slice_2d = ref[:, :, z]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(np.arange(curve.size) * tr_s, curve, color="darkred")
    axes[0].set_title("Selected AIF curve")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ΔR2*")

    axes[1].imshow(np.rot90(slice_2d), cmap="gray")
    axes[1].scatter(voxel[0], slice_2d.shape[1] - 1 - voxel[1], c="red", s=35)
    axes[1].set_title(f"AIF voxel @ z={z}")
    axes[1].axis("off")

    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=160)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
