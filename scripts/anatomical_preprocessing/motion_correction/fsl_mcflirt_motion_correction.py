from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..common.helpers import PipelineError, run_command


@dataclass(frozen=True)
class McFlirtResult:
    output_path: Path
    par_path: Path
    log_path: Path
    reference_strategy: str


def _strip_nii_gz(path: Path) -> Path:
    if path.name.endswith(".nii.gz"):
        return path.with_suffix("").with_suffix("")
    if path.suffix == ".nii":
        return path.with_suffix("")
    return path


def run_mcflirt_dsc(
    input_4d_path: Path,
    output_4d_path: Path,
    log_path: Path,
) -> McFlirtResult:
    output_4d_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    output_prefix = _strip_nii_gz(output_4d_path)
    expected_nii = Path(f"{output_prefix}.nii.gz")
    expected_par = Path(f"{output_prefix}.par")

    cmd = [
        "mcflirt",
        "-in",
        str(input_4d_path),
        "-out",
        str(output_prefix),
        "-meanvol",
        "-cost",
        "normcorr",
        "-plots",
    ]

    command_output = run_command(cmd)
    log_path.write_text(command_output, encoding="utf-8")

    if not expected_nii.exists():
        raise PipelineError(f"mcflirt did not produce output image: {expected_nii}")
    if not expected_par.exists():
        raise PipelineError(f"mcflirt did not produce motion parameter file: {expected_par}")

    return McFlirtResult(
        output_path=expected_nii,
        par_path=expected_par,
        log_path=log_path,
        reference_strategy="mcflirt_meanvol_cost_normcorr",
    )
