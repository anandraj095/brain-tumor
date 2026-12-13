"""Unit tests for the DSC quantification maths (no external neuroimaging tools needed)."""
import numpy as np
import pytest

import dsc_quantify as dq

TR = 1.0


def gamma(t, t0=10.0, alpha=3.0, beta=1.5):
    s = np.clip((t - t0) / beta, 0, None)
    g = s ** alpha * np.exp(-s)
    return g / g.max()


def tissue(aif, cbf, mtt, delay=0):
    t = np.arange(aif.size) * TR
    c = cbf * np.convolve(aif, np.exp(-t / mtt))[: aif.size] * TR
    return np.roll(c, delay) if delay else c


@pytest.fixture
def aif():
    return gamma(np.arange(60) * TR).astype(np.float32)


@pytest.mark.parametrize("method", ["osvd", "csvd"])
def test_deconvolution_recovers_relative_cbf(aif, method):
    curves = np.stack([tissue(aif, 0.01, 4.0), tissue(aif, 0.02, 4.0), tissue(aif, 0.04, 4.0)]).astype(np.float32)
    residue, _ = dq.deconvolve_residue(curves, aif, TR, method=method)
    cbf = residue.max(axis=1)
    np.testing.assert_allclose(cbf / cbf[0], [1.0, 2.0, 4.0], rtol=0.05)


def test_circulant_deconvolution_is_delay_insensitive(aif):
    curves = np.stack([tissue(aif, 0.02, 4.0), tissue(aif, 0.02, 4.0, delay=3)]).astype(np.float32)
    residue, _ = dq.deconvolve_residue(curves, aif, TR)
    cbf = residue.max(axis=1)
    assert cbf[1] == pytest.approx(cbf[0], rel=0.1)
    tmax = residue.argmax(axis=1)
    assert tmax[1] - tmax[0] == pytest.approx(3, abs=1)


def test_cbv_is_area_ratio(aif):
    curve = tissue(aif, 0.02, 4.0)
    shape = (1, 1, 1, aif.size)
    maps, _ = dq.compute_perfusion_maps(curve.reshape(shape).astype(np.float32), aif, np.ones((1, 1, 1), bool), TR, (0, aif.size - 1))
    # CBV = CBF x ∫R(t)dt (= CBF x MTT in the continuous limit; discrete sum here)
    expected = 0.02 * np.sum(np.exp(-np.arange(aif.size) * TR / 4.0)) * TR
    assert maps["CBV"][0, 0, 0] == pytest.approx(expected, rel=0.05)


def test_delta_r2star_sign_and_baseline():
    te_ms = 30.0
    signal = np.full((1, 1, 1, 20), 1000.0, dtype=np.float32)
    signal[..., 10] = 1000.0 * np.exp(-0.03 * 10.0)   # ΔR2* = 10 /s
    signal[..., 15] = 1100.0                          # T1 leakage: signal rises above baseline
    delta, baseline = dq.compute_delta_r2star(signal, 8, te_ms)
    assert baseline[0, 0, 0] == pytest.approx(1000.0)
    assert delta[0, 0, 0, 10] == pytest.approx(10.0, rel=1e-3)
    assert delta[0, 0, 0, 15] < 0  # signed values are preserved for leakage fitting


def test_leakage_correction_recovers_k2(aif):
    ref = tissue(aif, 0.02, 5.0)
    k2_true = 0.05
    leaky = ref - k2_true * np.cumsum(ref) * TR
    data = np.stack([ref] * 30 + [leaky]).reshape(31, 1, 1, -1).astype(np.float32)
    brain = np.ones((31, 1, 1), bool)
    nawm = brain.copy()
    nawm[-1] = False
    corrected, k2_map, _, _ = dq.estimate_k2_and_correct(data, nawm, brain, TR, baseline_vols=8)
    assert k2_map[-1, 0, 0] == pytest.approx(k2_true, rel=0.1)
    np.testing.assert_allclose(corrected[-1, 0, 0], ref, atol=0.05 * ref.max())


def test_nawm_normalisation_scale():
    cbv = np.ones((10, 10, 10), np.float32) * 2.0
    nawm = np.zeros_like(cbv, bool)
    nawm[:5] = True
    rcbv, stats = dq.normalize_by_nawm(cbv, nawm)
    assert stats["normalization_scale"] == pytest.approx(2.0)
    assert np.allclose(rcbv, 1.0)


def test_bolus_window_brackets_first_pass(aif):
    (start, end), metrics = dq.detect_bolus_window(aif, baseline_vols=8, tr_s=TR)
    assert start <= int(np.argmax(aif)) <= metrics["aif_return_index"] <= end
    assert aif[start] < 0.05 * aif.max() + 1e-6
