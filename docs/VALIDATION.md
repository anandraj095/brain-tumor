# Synthetic-phantom validation

Produced by `python validation/validate_synthetic.py` after an end-to-end run of the pipeline on the phantom from
`python validation/make_synthetic_subject.py` (MNI152-based head, right-hemisphere enhancing tumour, T1 contrast
leakage, head motion at DSC frame 35, oblique left–right-flipped DSC grid, SNR 80).

**Result: 22 / 22 acceptance checks passed.**

## Skull stripping (HD-BET)

Dice 0.977 against the true brain mask; 100 % of the tumour retained inside the mask.

## Registration to T1c

Target registration error over brain voxels, computed from the actual FSL/ANTs transform files against the simulated head poses (criterion: mean ≤ 2 mm).

| Series | mean TRE (mm) | max TRE (mm) |
|---|---|---|
| DSC   | 0.38 | 0.67 |
| T1w   | 0.02 | 0.04 |
| FLAIR | 0.50 | 0.85 |
| DCE   | 0.19 | 0.56 |
| DWI   | 0.42 | 0.89 |

## Hemisphere selection

Tumour side detected automatically from T1c enhancement asymmetry: **right** (correct). The NAWM reference was taken from the left hemisphere.

## DSC perfusion

Voxel-wise agreement with ground truth (n = 74,496 voxels): rCBV r = 0.899, rCBF r = 0.869, K2 r = 0.939.
Detected AIF vs true arterial curve: r = 0.993.

| Tissue | n | rCBV est | rCBV true | error | rCBF est | rCBF true | error |
|---|---|---|---|---|---|---|---|
| Grey matter      | 31,186 | 1.65 | 1.72 | 4.4 % | 1.89 | 2.31 | 18.3 % |
| White matter     | 33,376 | 1.09 | 1.09 | 0.7 % | 1.11 | 1.16 | 4.9 % |
| Oedema           | 1,010  | 0.99 | 0.91 | 8.5 % | 1.03 | 0.87 | 17.5 % |
| Enhancing rim    | 567    | 3.55 | 3.74 | 5.2 % | 4.02 | 4.24 | 5.2 % |
| Necrotic core    | 74     | 0.94 | 0.66 | 43.1 % | 1.03 | 0.70 | 47.7 % |

MTT grey/white-matter ratio: 0.89 (truth 0.79).

Leakage correction in the enhancing rim (true rCBV 3.74): uncorrected 1.37, corrected 3.55.

The grey-matter rCBF underestimate is the known SVD bias at TR = 1.5 s (on clean curves oSVD recovers 92 % of GM/WM CBF; cSVD only 85 %); the rest is partial volume of thin cortex at 2 × 2 × 4 mm. The 7 mm necrotic core is biased by partial volume with the surrounding rim.

## Automatic QC

AIF QC passed, perfusion-sanity QC passed, motion event detected at frame 35 (true 35), 0 branch errors.
