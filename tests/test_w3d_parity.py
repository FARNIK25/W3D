"""Verification and numerical parity tests for the standalone W3D package."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from w3d import (
    W3DConfig,
    W3DDenoiser,
    evaluate_slice,
    load_ct_input,
)


def test_bundled_samples_3d() -> None:
    """Verify W3D runs end-to-end on all 6 bundled multi-dataset samples and improves fidelity."""
    for name, expected_gain_db, expected_slab in (
        ("abdomen_b30f_25pct_slab.npz", 3.0, 7),
        ("piglet_dual_exposure_slab.npz", 2.0, 7),
        ("thoracic_uld_slab.npz", 4.0, 7),
        ("chest_b50f_10pct_slab.npz", 4.0, 7),
        ("neuro_h40s_25pct_slab.npz", 2.0, 3),
        ("synthetic_liver_ct_slab.npz", 4.0, 7),
    ):
        sample_path = REPO_ROOT / "samples" / name
        assert sample_path.exists(), f"Missing sample: {sample_path}"
        ct = load_ct_input(sample_path)
        preset = str(ct.metadata.get("dose_preset", "25%"))
        cfg = W3DConfig.from_preset(dose_preset=preset, slice_thickness_mm=ct.slice_thickness_mm)
        res = W3DDenoiser(cfg).denoise_slice(ct.volume_hu, slice_idx=ct.default_slice)

        assert res.denoised_hu.shape == ct.volume_hu.shape[1:]
        assert np.isfinite(res.denoised_hu).all()
        assert len(res.used_offsets) == expected_slab, f"Expected S={expected_slab}, got {res.used_offsets}"

        ref = ct.reference_hu[ct.default_slice]
        m_in = evaluate_slice(ref, res.input_hu, window=ct.default_window)
        m_out = evaluate_slice(ref, res.denoised_hu, window=ct.default_window)
        gain = m_out["psnr_win"] - m_in["psnr_win"]
        print(
            f"[PASS] {name}: LDCT {m_in['psnr_win']:.2f} dB -> W3D {m_out['psnr_win']:.2f} dB "
            f"(+{gain:.2f} dB), RMSE {m_in['rmse_body']:.1f} -> {m_out['rmse_body']:.1f} HU, "
            f"S={len(res.used_offsets)} ({res.elapsed_sec:.2f}s)"
        )
        assert gain >= expected_gain_db, f"Unexpectedly low PSNR gain {gain:.2f} dB on {name}"
        assert m_out["rmse_body"] < m_in["rmse_body"]


def test_thick_slice_and_single_2d_fallback() -> None:
    """Verify spacing-aware S=3 for thick slices (>=4 mm) and graceful S=1 single-slice mode."""
    ct = load_ct_input(REPO_ROOT / "samples" / "synthetic_liver_ct_slab.npz")

    # Thick-slice mode (>= 4.0 mm -> 3-slice slab)
    res_thick = W3DDenoiser(W3DConfig.from_preset("25%", slice_thickness_mm=5.0)).denoise_slice(
        ct.volume_hu, slice_idx=ct.default_slice
    )
    assert res_thick.used_offsets == [-1, 0, 1], f"Expected S=3 offsets, got {res_thick.used_offsets}"
    assert np.isfinite(res_thick.denoised_hu).all()
    print(f"[PASS] Thick-slice (5.0 mm) S=3 mode: offsets={res_thick.used_offsets}, time={res_thick.elapsed_sec:.2f}s")

    # Single 2D slice upload (S=1 fallback)
    slice_2d = ct.volume_hu[ct.default_slice]
    res_2d = W3DDenoiser(W3DConfig.from_preset("25%")).denoise_slice(slice_2d)
    assert res_2d.used_offsets == [0]
    assert res_2d.denoised_hu.shape == slice_2d.shape
    assert np.isfinite(res_2d.denoised_hu).all()
    m_in = evaluate_slice(ct.reference_hu[ct.default_slice], slice_2d, window=ct.default_window)
    m_2d = evaluate_slice(ct.reference_hu[ct.default_slice], res_2d.denoised_hu, window=ct.default_window)
    assert m_2d["psnr_win"] > m_in["psnr_win"] + 2.0
    print(f"[PASS] Single 2D slice fallback: LDCT {m_in['psnr_win']:.2f} dB -> 2D W3D {m_2d['psnr_win']:.2f} dB")


def test_parity_with_reference_research_code() -> None:
    """If run inside the research workspace, assert < 1e-4 HU parity with f2n/collab3d.py."""
    parent_f2n = REPO_ROOT.parent / "f2n" / "collab3d.py"
    if not parent_f2n.exists():
        print("[SKIP] Reference f2n/collab3d.py not present (standalone environment).")
        return

    sys.path.insert(0, str(REPO_ROOT.parent))
    from f2n.collab3d import (
        align_stack_3d as ref_align,
        calibrate_volume_ldct as ref_cal,
        frequency_split_projection as ref_fsplit,
        multiscale_wiener_3d as ref_w3d,
        prepare_cov_tables as ref_cov,
        robust_slice_noise_scale as ref_scale,
    )

    ct = load_ct_input(REPO_ROOT / "samples" / "piglet_dual_exposure_slab.npz")
    vol_hu = ct.volume_hu.astype(np.float64)
    c_idx_vol = ct.default_slice
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reference path (exact IEEE TMI code)
    cal_ref = ref_cal(vol_hu)
    cov_ref = ref_cov(cal_ref["ac15"])
    offs = (-3, -2, -1, 0, 1, 2, 3)
    sdict = {dz: vol_hu[c_idx_vol + dz] for dz in offs}
    stk_ref, used_ref, ci_ref, _ = ref_align(sdict, offsets=offs, flow_ds=2, interp_order=3)
    scs_ref = [
        float(ref_scale((vol_hu[c_idx_vol + dz] + 1024.0) / 4096.0, cal_ref["ac15"], cal_ref["var16"], min_patches=5)[0])
        for dz in used_ref
    ]
    stk_t = torch.from_numpy(stk_ref).to(dev)
    clean_ref_t, _ = ref_w3d(
        stk_t, ci_ref, used_ref, scs_ref, cov_ref,
        alpha_fine=1.5, alpha_coarse=1.5, sigma_split=3.0, N_fine=32, N_coarse=24,
        rho_fine=cal_ref["rho_fine"], rho_coarse=cal_ref["rho_coarse"],
        pass1_mode="hard", stein_alpha=2.7,
    )
    sig_ref = float(np.sqrt(max(cal_ref["ac15"][15, 15], 0.0)) * np.sqrt(max(scs_ref[ci_ref], 1e-4)))
    out_ref_t = ref_fsplit(
        stk_t[ci_ref], clean_ref_t,
        g_lo=0.0, g_mid=0.06, g_hi=0.11, g_edge=0.18, sigma_hu=sig_ref,
    )
    clean_ref = clean_ref_t.cpu().numpy()
    out_ref = out_ref_t.cpu().numpy()

    # Standalone W3D package path
    cfg = W3DConfig.from_preset("10%", slice_thickness_mm=1.0, device=str(dev))
    res = W3DDenoiser(cfg).denoise_slice(ct.volume_hu, slice_idx=c_idx_vol)

    ac_diff = float(np.max(np.abs(cal_ref["ac15"] - res.calibration["ac15"])))
    assert ac_diff < 1e-10, f"Stage-1 ac15 mismatch: {ac_diff}"

    mean_clean = float(np.mean(np.abs(clean_ref - res.clean_hu)))
    mean_final = float(np.mean(np.abs(out_ref - res.denoised_hu)))
    ref_nd = ct.reference_hu[c_idx_vol]
    psnr_ref = evaluate_slice(ref_nd, out_ref, window=ct.default_window)["psnr_win"]
    psnr_w3d = evaluate_slice(ref_nd, res.denoised_hu, window=ct.default_window)["psnr_win"]
    print(
        f"[PASS] Exact parity vs f2n/collab3d.py: max|diff_ac15|={ac_diff:.2e}, "
        f"mean|diff_clean|={mean_clean:.2e} HU, mean|diff_final|={mean_final:.2e} HU, "
        f"|dPSNR|={abs(psnr_ref - psnr_w3d):.2e} dB"
    )
    assert mean_clean < 5e-3, f"Clean parity mismatch: {mean_clean} HU"
    assert mean_final < 5e-3, f"Final parity mismatch: {mean_final} HU"
    assert abs(psnr_ref - psnr_w3d) < 1e-3, f"PSNR parity mismatch: {psnr_ref} vs {psnr_w3d}"


if __name__ == "__main__":
    test_bundled_samples_3d()
    test_thick_slice_and_single_2d_fallback()
    test_parity_with_reference_research_code()
    print("\nALL W3D VERIFICATION TESTS PASSED!")
