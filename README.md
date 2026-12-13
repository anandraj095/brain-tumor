# Brain-Tumour Multiparametric MRI Pipeline: Preprocessing & DSC Perfusion Quantification

An end-to-end, fault-tolerant pipeline that takes raw scanner DICOM exports of brain-tumour patients
and produces co-registered, bias-corrected images plus **quantitative DSC-MRI perfusion maps**
(rCBV, rCBF, MTT, Tmax, TTP, K2) with automatic quality control.

Developed at **SBI Lab, IIIT-Delhi** in collaboration with **AIIMS New Delhi**, **May 2026 – Jul 2026**
(project: *Multimodal Brain Tumour MRI Dataset Curation and Analysis*; guides: Dr. Ajay Garg, AIIMS and Prof. Anubha Gupta, IIIT-Delhi)
for a clinical 3T brain-tumour protocol (T1, T1c, T2, FLAIR, DSC, DCE, ASL, DTI, SWI, APT).
Patient data cannot be shared, so the pipeline is **validated end to end on a synthetic phantom with known
ground truth** ([results below](#validation-on-a-synthetic-phantom-with-ground-truth)).

---

## Pipeline

```mermaid
flowchart LR
    A[Raw DICOM export] --> B[rename.py<br/>pseudonymise folders]
    B --> C[BIDScoin<br/>DICOM → BIDS]
    C --> D[Sequence inventory]
    D --> E[T1c reference<br/>N4 → HD-BET → N4]
    E --> F[T1 / T2 / FLAIR / DCE / DWI / SWI / ASL / APT<br/>bias field · motion correction · ANTs rigid+affine → T1c]
    E --> G[DSC branch]
    G --> G1[MCFLIRT motion correction]
    G1 --> G2[FLIRT DSC↔T1c · FAST GM/WM<br/>contralateral NAWM]
    G2 --> G3[dsc_quantify.py<br/>ΔR2* · AIF · leakage corr. · oSVD]
    G3 --> G4[maps → T1c space<br/>QC JSON + figures]
```

| Stage | Method | Tools |
|---|---|---|
| DICOM → BIDS | Scanner-specific `bidsmap.yaml` (Philips 3T protocol) | BIDScoin, dcm2niix |
| Bias-field correction | N4; **one field per 4D series** (temporal mean), so contrast dynamics are preserved | ANTs |
| Skull stripping | Deep-learning brain extraction on N4-corrected T1c, then N4 refined inside the mask | HD-BET |
| Motion correction | DSC: MCFLIRT to the mean volume; DCE: rigid `antsMotionCorr` to the pre-contrast frame | FSL, ANTs |
| Co-registration | Rigid → affine, Mattes MI, 4-level pyramid; b0 used for DWI | ANTs |
| Tissue masks | FAST PVE ≥ 0.9; NAWM = eroded WM in the hemisphere **contralateral to the tumour** (world-space midline, tumour side auto-detected from T1c asymmetry) | FSL |
| DSC quantification | Signed ΔR2*, automatic AIF with physiological QC, Boxerman–Weisskoff leakage correction, **zero-padded block-circulant oscillation-index SVD** (delay-insensitive), first-pass CBV, robust NAWM normalisation | NumPy |
| QC | Framewise displacement, AIF shape, registration checkerboard, GM/WM CBV ratio, rCBV plausibility → JSON + PNG | Matplotlib |

Every branch is **fault-isolated**: a missing or failing sequence is recorded in the per-session CSV report and the
remaining branches still run; re-runs skip finished outputs unless `--overwrite` is given.

## Validation on a synthetic phantom with ground truth

`validation/make_synthetic_subject.py` builds a full BIDS session from the MNI152 head (with skull) with known physiology:

- enhancing tumour rim, necrotic core and oedema in the right hemisphere
- arteries for automatic AIF selection
- indicator-dilution tissue curves C(t) = CBF·(Cₐ ⊗ e^(−t/MTT)), including recirculation and T1 contrast leakage
- abrupt head motion at frame 35, Gaussian noise (SNR 80), smooth bias fields
- separate head poses for every series, on an oblique, left–right-flipped DSC grid

`validation/validate_synthetic.py` then scores the outputs against the ground truth.

Results (`python validation/validate_synthetic.py`; **22 / 22 acceptance checks passed**, full report in
[`docs/VALIDATION.md`](docs/VALIDATION.md)):

| Component | Metric | Result |
|---|---|---|
| Skull stripping (HD-BET) | Dice vs. true brain mask | **0.977** (tumour 100 % retained) |
| Registration → T1c | mean target registration error | DSC **0.38 mm** · T1w 0.02 mm · FLAIR 0.50 mm · DCE 0.19 mm · DWI 0.42 mm |
| Hemisphere selection | tumour side from T1c asymmetry | correct (right); NAWM taken from the left hemisphere |
| AIF | correlation with true arterial curve | r = **0.993** |
| rCBV / rCBF | voxel-wise Pearson r (74 k voxels) | **0.90 / 0.87** |
| rCBV per tissue | GM · WM · enhancing rim | 1.65 vs 1.72 (4 %) · 1.09 vs 1.09 (1 %) · 3.55 vs 3.74 (5 %) |
| Leakage correction | rim rCBV (true 3.74) | uncorrected **1.37** → corrected **3.55** |
| Motion QC | detected head-motion event | frame 35 (true 35) |

The validation also caught real defects in the original code: whole-series AIF shape filters rejected every true artery
(AIF r 0.76 → 0.99 after the fix), automatic tumour-side detection was too strict, and FLAIR registration to a
skull-stripped target failed (TRE 18 mm → 0.5 mm).

Each run also writes QC figures (perfusion-map montage, motion trace, AIF curve, registration checkerboard)
to `outputs/sub-*/ses-*/dsc/qc_visuals/`, and the validator writes an estimate-vs-truth scatter plot.

## Quick start

```bash
# 1. Environment (ANTs + FSL components + Python deps, ~3 GB)
conda env create -f environment.yml
conda activate brain-tumor

# 2. Unit tests (no imaging tools needed)
pytest -q

# 3. End-to-end run on the synthetic phantom + scoring against ground truth
python validation/make_synthetic_subject.py
python main.py --bids-dir examples/synthetic_bids --derivatives-dir examples/synthetic_output \
               --skip-rename --skip-bidscoiner
python validation/validate_synthetic.py   # writes validation_report.{json,md} + scatter plot
```

A full run takes about 20 CPU-minutes and ~8 GB RAM on an 8-core laptop (HD-BET on CPU).

### Real data

```bash
# Place scanner exports as source_dataset/<anything>_sub-XXX_<anything>/<StudyDate>/<Series>/
python main.py --device cuda            # or cpu / mps
python main.py --subject sub-001 --session ses-1 --tumor-side left --overwrite
```

The DICOM → BIDS step additionally needs `pip install bidscoin`. `--cleanup-source` deletes the raw export after a
successful conversion (off by default).

## Outputs

```
output/derivatives/
├── skull_stripping/sub-*/ses-*/anat/        *_desc-skullstripped, *_desc-brainmask
├── bias_field_correction/sub-*/ses-*/...    *_desc-skullstrippedBiasCorrected (reference), *_space-T1c_desc-registeredBiasCorrected
├── registration_coregistration/...          *_space-T1c_desc-registered (intensities untouched)
├── motion_correction/...                    *_desc-motioncorr (4D DCE)
├── outputs/sub-*/ses-*/dsc/
│   ├── maps_native/   CBV rCBV CBF rCBF MTT Tmax TTP K2 (DSC space)
│   ├── maps_t1c/      the same maps resampled to T1c
│   ├── support/       mean DSC, transforms, GM/WM/NAWM masks, hemisphere_selection.json
│   ├── qc/            motion.json, aif.json, perfusion_sanity.json
│   └── qc_visuals/    motion.png, aif.png, registration.png, perfusion_maps.png
└── reports/           sequence inventory, per-session CSV, motion summaries, run summary
```

## Repository layout

```
main.py                                  end-to-end CLI
scripts/
├── rename.py, bidscoiner.py             ingestion (pseudonymisation + BIDScoin)
├── anatomical_processing_pipeline.py    CLI for the image-processing stage only
├── dsc_quantify.py                      DSC perfusion model
├── anatomical_preprocessing/            workflow, N4, HD-BET, motion, registration, hemisphere, inventory
└── qc/                                  QC metrics and figures
bid_dataset/code/bidscoin/bidsmap.yaml   scanner-specific DICOM → BIDS mapping
validation/                              synthetic phantom generator + ground-truth scorer
tests/                                   unit tests (run in GitHub Actions)
```

## Data privacy

No patient data is stored in this repository. `rename.py` writes the original-folder → pseudonym mapping to
`logs/subject_mapping.tsv`, which is git-ignored together with `source_dataset/`, BIDS subject folders, BIDScoin logs
and all NIfTI files.

## Limitations

- Perfusion values are relative (no haematocrit or tissue-density calibration); rCBV/rCBF are the clinical quantities.
- The midline is a plane at the brain's median world-x position; strongly tilted heads would benefit from a template-based midline.
- SVD deconvolution underestimates high flow at TR = 1.5 s (GM rCBF −18 % on the phantom, partly partial volume);
  very small regions such as the 7 mm necrotic core are biased by partial volume with the surrounding rim.
- Validation uses a digital phantom; clinical accuracy still has to be confirmed against a reference implementation on patient data.

## References

1. Østergaard L. et al. *High resolution measurement of cerebral blood flow using intravascular tracer bolus passages, Part I.* MRM 1996.
2. Wu O. et al. *Tracer arrival timing-insensitive technique for estimating flow in MR perfusion-weighted imaging using singular value decomposition with a block-circulant deconvolution matrix.* MRM 2003.
3. Boxerman J.L. et al. *Relative cerebral blood volume maps corrected for contrast agent extravasation significantly correlate with glioma tumor grade.* AJNR 2006.
4. Isensee F. et al. *Automated brain extraction of multisequence MRI using artificial neural networks (HD-BET).* Hum Brain Mapp 2019.
5. Tustison N.J. et al. *N4ITK: improved N3 bias correction.* IEEE TMI 2010.
