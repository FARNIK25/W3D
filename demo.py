#!/usr/bin/env python3
"""Command-line demo for W3D zero-shot low-dose CT denoising.

Run on bundled samples:
    python demo.py --sample piglet
    python demo.py --sample phantom

Run on your own noisy LDCT scan (DICOM folder, .dcm, .nii/.nii.gz, .npz, or .npy):
    python demo.py --input path/to/ldct_volume.nii.gz --window abdomen --preset 25%
    python demo.py --input path/to/dicom_dir --all-slices --output-dir outputs/patient1
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from w3d import (
    CLINICAL_WINDOWS,
    W3DConfig,
    W3DDenoiser,
    compute_radial_nps,
    evaluate_slice,
    find_nps_rois,
    load_ct_input,
    save_ct_output,
)

REPO_ROOT = Path(__file__).resolve().parent
BUNDLED_SAMPLES: Dict[str, Path] = {
    "abdomen": REPO_ROOT / "samples" / "abdomen_b30f_25pct_slab.npz",
    "piglet": REPO_ROOT / "samples" / "piglet_dual_exposure_slab.npz",
    "thoracic": REPO_ROOT / "samples" / "thoracic_uld_slab.npz",
    "chest": REPO_ROOT / "samples" / "chest_b50f_10pct_slab.npz",
    "neuro": REPO_ROOT / "samples" / "neuro_h40s_25pct_slab.npz",
    "phantom": REPO_ROOT / "samples" / "synthetic_liver_ct_slab.npz",
}


def auto_roi_box(img_hu: np.ndarray, size: int = 128) -> Tuple[int, int, int, int]:
    """Select an informative centered soft-tissue ROI box ``(y0, x0, y1, x1)``."""
    h, w = img_hu.shape
    sz = min(size, h // 2, w // 2)
    cy, cx = h // 2, w // 2
    y0 = max(0, min(h - sz, cy - sz // 2))
    x0 = max(0, min(w - sz, cx - sz // 2))
    return (y0, x0, y0 + sz, x0 + sz)


def render_comparison_figure(
    ldct_hu: np.ndarray,
    clean_hu: np.ndarray,
    final_hu: np.ndarray,
    calibration: dict,
    elapsed_sec: float,
    used_offsets: list[int],
    window: Tuple[float, float],
    g_mid: float,
    g_hi: float,
    g_edge: float = 0.0,
    reference_hu: np.ndarray | None = None,
    roi_box: Tuple[int, int, int, int] | None = None,
    title: str = "W3D Zero-Shot LDCT Denoising",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render a publication-grade diagnostic comparison figure (CT tiles + zoomed ROI + 2D NPS)."""
    lo, hi = window
    y0, x0, y1, x1 = roi_box if roi_box is not None else auto_roi_box(ldct_hu)
    has_ref = reference_hu is not None

    fig = plt.figure(figsize=(16.0, 7.8), dpi=160, facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.52, 1.0], hspace=0.28)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.06)
    gs_bot = outer[1].subgridspec(1, 3, width_ratios=[1.85, 1.05, 1.15], wspace=0.38)

    panels = [
        ("Noisy LDCT Input", ldct_hu, None),
        ("Stage 4: W3D Clean (g = 0)", clean_hu, None),
        (f"Stage 5: W3D ({g_mid:.2f}, {g_edge:.2f}, {g_hi:.2f})", final_hu, None),
    ]
    if has_ref:
        panels.append(("Reference Full-Dose NDCT", reference_hu, None))
    else:
        resid = ldct_hu - final_hu
        r_lim = max(35.0, float(np.percentile(np.abs(resid), 98.5)))
        panels.append(("Removed Residual (LDCT - W3D)", resid, (-r_lim, r_lim)))

    metrics_map: Dict[str, Dict[str, float]] = {}
    if has_ref:
        for lbl, img, _ in panels[:3]:
            metrics_map[lbl] = evaluate_slice(reference_hu, img, window=window)

    for col, (lbl, img, custom_lim) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, col])
        if custom_lim is None:
            ax.imshow(np.clip(img, lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            rect = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.3, edgecolor="#e63946", facecolor="none")
            ax.add_patch(rect)
            # Magnified bottom-right ROI inset
            ins = ax.inset_axes([0.56, 0.02, 0.42, 0.42])
            ins.imshow(np.clip(img[y0:y1, x0:x1], lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor("#e63946")
                sp.set_linewidth(1.3)
        else:
            ax.imshow(img, cmap="RdBu_r", vmin=custom_lim[0], vmax=custom_lim[1], interpolation="nearest")

        ax.set_title(lbl, fontsize=9.8, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        if has_ref and lbl in metrics_map:
            m = metrics_map[lbl]
            badge = f"PSNR {m['psnr_win']:.2f} dB | SSIM {m['ssim_win']:.4f}\nRMSE {m['rmse_body']:.1f} HU"
            ax.text(
                0.03,
                0.97,
                badge,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.8,
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.68, edgecolor="none"),
            )

    # Bottom-left: 2D Radial Soft-Tissue Noise Power Spectrum (NPS)
    ax_nps = fig.add_subplot(gs_bot[0, 0])
    guide = reference_hu if has_ref else clean_hu
    hu_range = (10.0, 75.0) if (lo == 0.0 and hi == 80.0) else (-150.0, 220.0)
    rois = find_nps_rois(guide, hu_range=hu_range)
    if rois:
        n_ld = compute_radial_nps(ldct_hu, rois)
        n_cl = compute_radial_nps(clean_hu, rois)
        n_fn = compute_radial_nps(final_hu, rois)
        freqs = n_ld["freqs"]
        ax_nps.axvspan(0.0, 0.12, color="#fde2e4", alpha=0.55, label="Low-freq blotch band (<0.12 cyc/px)")
        ax_nps.plot(freqs, n_ld["radial_nps"], "--", color="#6c757d", lw=1.6, label=f"LDCT (SD={n_ld['sd_hu']:.1f} HU)")
        ax_nps.plot(freqs, n_cl["radial_nps"], "-", color="#457b9d", lw=1.8, label=f"W3D Clean (SD={n_cl['sd_hu']:.1f} HU)")
        ax_nps.plot(freqs, n_fn["radial_nps"], "-", color="#d62828", lw=2.3, label=f"W3D Final (SD={n_fn['sd_hu']:.1f} HU)")
        if has_ref:
            n_rf = compute_radial_nps(reference_hu, rois)
            ax_nps.plot(freqs, n_rf["radial_nps"], ":", color="#1d3557", lw=2.1, label=f"NDCT Ref (SD={n_rf['sd_hu']:.1f} HU)")
        ax_nps.set_yscale("log")
        ax_nps.set_xlabel("Radial Spatial Frequency (cycles / pixel)", fontsize=9)
        ax_nps.set_ylabel("Soft-Tissue 2D NPS (HU²)", fontsize=9)
        ax_nps.set_title(f"Soft-Tissue 2D Radial Noise Power Spectrum ({len(rois)} flat ROIs)", fontsize=9.8, fontweight="bold")
        ax_nps.grid(True, which="both", alpha=0.25)
        ax_nps.legend(fontsize=7.8, loc="upper right", framealpha=0.9)
    else:
        ax_nps.text(0.5, 0.5, "Insufficient homogeneous soft-tissue ROIs for NPS plot.", ha="center", va="center")
        ax_nps.set_axis_off()

    # Bottom-middle: Stage-1 Blind Calibrated 2D Noise Autocovariance C(delta)
    ax_ac = fig.add_subplot(gs_bot[0, 1])
    ac = calibration["ac15"]
    lag = (ac.shape[0] - 1) // 2
    ac_norm = ac / max(float(ac[lag, lag]), 1e-9)
    im_ac = ax_ac.imshow(ac_norm, cmap="coolwarm", vmin=-0.35, vmax=1.0, extent=[-lag, lag, lag, -lag])
    ax_ac.set_title(f"Stage 1 Blind Autocovariance\n(ref SD = {calibration['ref_sigma_hu']:.1f} HU)", fontsize=9.3, fontweight="bold")
    ax_ac.set_xlabel("Lag Δx (px)", fontsize=8.5)
    ax_ac.set_ylabel("Lag Δy (px)", fontsize=8.5)
    fig.colorbar(im_ac, ax=ax_ac, fraction=0.046, pad=0.04)

    # Bottom-right: Stage-1 Calibrated Inter-Slice Noise Correlation rho(|dz|)
    ax_rho = fig.add_subplot(gs_bot[0, 2])
    dzs = [0, 1, 2, 3]
    rf = [calibration["rho_fine"].get(d, 0.0) for d in dzs]
    rc = [calibration["rho_coarse"].get(d, 0.0) for d in dzs]
    ax_rho.plot(dzs, rc, "o-", color="#e76f51", lw=2.0, label="Coarse band (blotches)")
    ax_rho.plot(dzs, rf, "s-", color="#2a9d8f", lw=2.0, label="Fine band (grain)")
    ax_rho.set_xticks(dzs)
    ax_rho.set_ylim(-0.05, 1.08)
    ax_rho.set_xlabel("Axial Slice Gap |Δz|", fontsize=8.5)
    ax_rho.set_ylabel("Noise Correlation ρ(|Δz|)", fontsize=8.5)
    ax_rho.set_title(
        f"Stage 1 Axial Noise Decay\n(slab S={len(used_offsets)}, {elapsed_sec:.2f} s/slice)",
        fontsize=9.3,
        fontweight="bold",
    )
    ax_rho.grid(True, alpha=0.3)
    ax_rho.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(f"{title}  |  Display Window [{lo:.0f}, {hi:.0f}] HU", fontsize=11.5, fontweight="bold", y=0.985)
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_p), dpi=160, bbox_inches="tight")
    return fig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W3D Zero-Shot Low-Dose CT Denoising Demo")
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--sample",
        choices=list(BUNDLED_SAMPLES.keys()),
        default=None,
        help="Run on a bundled sample slab (abdomen, piglet, thoracic, chest, neuro, phantom). Defaults to 'abdomen'.",
    )
    src.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to your own noisy LDCT file or DICOM folder (.dcm, .nii, .nii.gz, .npz, .npy).",
    )
    p.add_argument("--slice", type=int, default=None, help="Target slice index to denoise (default: slab center).")
    p.add_argument("--all-slices", action="store_true", help="Denoise and save the entire 3D volume.")
    p.add_argument("--thickness", type=float, default=None, help="Slice thickness in mm (auto-detected if omitted).")
    p.add_argument(
        "--preset",
        choices=["25%", "10%", "clean"],
        default=None,
        help="Stage-5 preset for (g_mid, g_edge, g_hi): 25%%=(0.20,0.25,0.25), 10%%=(0.06,0.18,0.11), clean=(0,0,0).",
    )
    p.add_argument("--g-mid", type=float, default=None, help="Override Stage-5 mid-band tissue gain g_mid.")
    p.add_argument("--g-edge", type=float, default=None, help="Override Stage-5 structure-guided edge gain g_edge.")
    p.add_argument("--g-hi", type=float, default=None, help="Override Stage-5 high-band grain gain g_hi.")
    p.add_argument(
        "--window",
        choices=sorted(CLINICAL_WINDOWS.keys()),
        default=None,
        help="Clinical display window preset for visualization & windowed metrics.",
    )
    p.add_argument("--wl", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="Custom HU display window [LO, HI].")
    p.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, or cpu.")
    p.add_argument("--output-dir", type=str, default="outputs", help="Directory to save denoised HU arrays & figure.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is not None:
        in_path = Path(args.input)
        stem = in_path.stem.replace(".nii", "")
    else:
        sample_key = args.sample or "abdomen"
        in_path = BUNDLED_SAMPLES[sample_key]
        stem = sample_key

    ct = load_ct_input(in_path, slice_thickness_mm=args.thickness)
    preset = args.preset or str(ct.metadata.get("dose_preset", "25%"))
    cfg = W3DConfig.from_preset(dose_preset=preset, slice_thickness_mm=ct.slice_thickness_mm, device=args.device)
    if args.g_mid is not None:
        cfg.g_mid = float(args.g_mid)
    if args.g_edge is not None:
        cfg.g_edge = float(args.g_edge)
    if args.g_hi is not None:
        cfg.g_hi = float(args.g_hi)

    if args.wl is not None:
        window = (float(args.wl[0]), float(args.wl[1]))
    elif args.window is not None:
        window = CLINICAL_WINDOWS[args.window]
    else:
        window = ct.default_window

    print(f"Loaded: {ct.metadata.get('name', in_path.name)}")
    print(
        f"  Shape: {ct.volume_hu.shape} | Slice thickness: {ct.slice_thickness_mm:.2f} mm | "
        f"Device: {cfg.resolve_device()} | Stage-5 preset: {preset} "
        f"(g_mid={cfg.g_mid:.2f}, g_edge={cfg.g_edge:.2f}, g_hi={cfg.g_hi:.2f}, g_lo=0)"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    denoiser = W3DDenoiser(cfg)

    if args.all_slices and ct.num_slices > 1:
        print(f"Denoising full volume ({ct.num_slices} slices)...")
        vol_out = denoiser.denoise_volume(
            ct.volume_hu,
            progress_cb=lambda k, n, dt: print(f"  [{k:3d}/{n:3d}] {dt:.2f} s", flush=True),
        )
        out_vol_path = save_ct_output(vol_out, out_dir / f"{stem}_w3d_volume.npy")
        print(f"Saved denoised 3D volume (HU) -> {out_vol_path}")
        target_idx = ct.default_slice if args.slice is None else int(args.slice)
        res = denoiser.denoise_slice(ct.volume_hu, slice_idx=target_idx, recalibrate=False)
    else:
        target_idx = ct.default_slice if args.slice is None else int(args.slice)
        res = denoiser.denoise_slice(ct.volume_hu, slice_idx=target_idx)

    cal = res.calibration
    print(
        f"Stage 1 Blind Calibration ({cal['calibration_sec']:.2f} s): "
        f"ref_sigma={cal['ref_sigma_hu']:.2f} HU, "
        f"rho_fine(1..3)=({cal['rho_fine'][1]:.3f}, {cal['rho_fine'][2]:.3f}, {cal['rho_fine'][3]:.3f}), "
        f"rho_coarse(1..3)=({cal['rho_coarse'][1]:.3f}, {cal['rho_coarse'][2]:.3f}, {cal['rho_coarse'][3]:.3f})"
    )
    print(f"Denoised slice {target_idx} (slab offsets={res.used_offsets}, s_z={res.slice_scale:.3f}) in {res.elapsed_sec:.2f} s")

    ref_slice = None
    if ct.reference_hu is not None:
        ref_slice = ct.reference_hu[target_idx] if ct.reference_hu.shape[0] > target_idx else ct.reference_hu[0]
        m_ld = evaluate_slice(ref_slice, res.input_hu, window=window)
        m_cl = evaluate_slice(ref_slice, res.clean_hu, window=window)
        m_fn = evaluate_slice(ref_slice, res.denoised_hu, window=window)
        print("\nQuantitative Metrics vs. Full-Dose NDCT Reference:")
        print(f"  {'Method':<14} {'PSNR_win':>9} {'SSIM_win':>9} {'RMSE_body':>10} {'NPS_L1':>8} {'LF_Blotch':>10}")
        for name, m in (("LDCT Input", m_ld), ("W3D Clean", m_cl), ("W3D Final", m_fn)):
            print(
                f"  {name:<14} {m['psnr_win']:9.2f} {m['ssim_win']:9.4f} "
                f"{m['rmse_body']:10.2f} {m.get('nps_l1', float('nan')):8.3f} {m.get('lf_blotch', float('nan')):10.3f}"
            )

    out_final = save_ct_output(res.denoised_hu, out_dir / f"{stem}_slice{target_idx}_w3d.npy")
    out_clean = save_ct_output(res.clean_hu, out_dir / f"{stem}_slice{target_idx}_w3d_clean.npy")
    roi_box = tuple(int(v) for v in ct.metadata["roi_box"]) if "roi_box" in ct.metadata else None
    fig_path = out_dir / f"{stem}_slice{target_idx}_comparison.png"
    fig = render_comparison_figure(
        ldct_hu=res.input_hu,
        clean_hu=res.clean_hu,
        final_hu=res.denoised_hu,
        calibration=res.calibration,
        elapsed_sec=res.elapsed_sec,
        used_offsets=res.used_offsets,
        window=window,
        g_mid=cfg.g_mid,
        g_hi=cfg.g_hi,
        g_edge=cfg.g_edge,
        reference_hu=ref_slice,
        roi_box=roi_box,
        title=str(ct.metadata.get("name", f"W3D Demo ({stem}, slice {target_idx})")),
        out_path=fig_path,
    )
    plt.close(fig)
    print(f"\nSaved outputs:\n  Final HU array : {out_final}\n  Clean HU array : {out_clean}\n  Comparison PNG : {fig_path}")


if __name__ == "__main__":
    main()
