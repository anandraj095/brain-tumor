#!/usr/bin/env python3
"""Montage of DSC perfusion maps (in T1c space) over the T1c anatomy.

Rows: three axial slices through the region of highest rCBV.
Columns: T1c, rCBV, rCBF, MTT, Tmax.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

PANELS = (
    ("rCBV", "rCBV", "magma", (0.0, 5.0)),
    ("rCBF", "rCBF", "magma", (0.0, 5.0)),
    ("MTT", "MTT (a.u.)", "viridis", None),
    ("Tmax", "Tmax (s)", "viridis", (0.0, 12.0)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Perfusion map montage")
    parser.add_argument("--t1c", type=Path, required=True)
    parser.add_argument("--maps-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument("--out-png", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> np.ndarray:
    return nib.as_closest_canonical(nib.load(str(path))).get_fdata(dtype=np.float32)


def window(img: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    values = img[mask] if mask.any() else img.ravel()
    return float(np.percentile(values, 1)), float(np.percentile(values, 99.5))


def main() -> int:
    args = parse_args()
    t1c = load(args.t1c)
    brain = t1c > 0
    maps = {name: load(args.maps_dir / f"{args.prefix}{name}.nii.gz") for name, *_ in PANELS}

    smoothed_rcbv = np.where(brain, maps["rCBV"], 0)
    z_profile = np.array([np.percentile(s[b], 99) if b.any() else 0 for s, b in zip(np.moveaxis(smoothed_rcbv, 2, 0), np.moveaxis(brain, 2, 0))])
    z_center = int(np.argmax(z_profile))
    z_extent = np.flatnonzero(brain.any(axis=(0, 1)))
    step = max(3, (z_extent[-1] - z_extent[0]) // 12) if z_extent.size else 3
    slices = [int(np.clip(z, z_extent[0], z_extent[-1])) for z in (z_center - step, z_center, z_center + step)]

    fig, axes = plt.subplots(len(slices), len(PANELS) + 1, figsize=(2.6 * (len(PANELS) + 1), 2.8 * len(slices)))
    t1_lo, t1_hi = window(t1c, brain)
    for row, z in enumerate(slices):
        anat = np.rot90(t1c[:, :, z])
        axes[row, 0].imshow(anat, cmap="gray", vmin=t1_lo, vmax=t1_hi)
        axes[row, 0].set_ylabel(f"z={z}")
        for col, (name, title, cmap, limits) in enumerate(PANELS, start=1):
            data = maps[name]
            lo, hi = limits if limits else window(data, brain & (data > 0))
            overlay = np.ma.masked_where(~np.rot90(brain[:, :, z]), np.rot90(data[:, :, z]))
            axes[row, col].imshow(anat, cmap="gray", vmin=t1_lo, vmax=t1_hi)
            im = axes[row, col].imshow(overlay, cmap=cmap, vmin=lo, vmax=hi, alpha=0.85)
            if row == 0:
                axes[row, col].set_title(title)
                fig.colorbar(im, ax=axes[:, col], fraction=0.046, pad=0.02, shrink=0.6)
        if row == 0:
            axes[row, 0].set_title("T1c (R on right)")
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
