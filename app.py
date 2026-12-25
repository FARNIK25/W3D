"""Interactive Gradio web demo for W3D zero-shot low-dose CT denoising.

Run locally:
    pip install -r requirements.txt gradio
    python app.py

Or deploy directly to Hugging Face Spaces (uses app.py + requirements.txt out of the box).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch

from demo import BUNDLED_SAMPLES, render_comparison_figure
from w3d import (
    CLINICAL_WINDOWS,
    DOSE_PRESETS,
    W3DConfig,
    W3DDenoiser,
    evaluate_slice,
    frequency_split_projection,
    load_ct_input,
    save_ct_output,
)

SAMPLE_LABELS = {
    "Mayo 25%-Dose Abdomen CT (L299, 3.0 mm B30f — Liver Metastasis)": "abdomen",
    "Real Dual-Exposure Piglet CT (Slice 66, 1.0 mm)": "piglet",
    "Real Ultra-Low-Dose Thoracic CT (Slice 182 — Photon Starvation)": "thoracic",
    "Mayo 10%-Dose Sharp-Kernel Chest CT (C012, 1.5 mm B50f — Nodule)": "chest",
    "Mayo 25%-Dose Thick-Slice Neuro CT (N005, 5.0 mm H40s — S=3)": "neuro",
    "Synthetic Liver-Metastasis CT Phantom (3.0 mm)": "phantom",
}

WINDOW_LABELS = {
    "Abdomen / Soft Tissue [-160, 240] HU": "abdomen",
    "Lung / Thoracic [-1000, 200] HU": "lung",
    "Brain Parenchyma [0, 80] HU": "brain",
    "Bone [-500, 1500] HU": "bone",
}

PRESET_LABELS = {
    "25% Routine Dose (g_mid=0.20, g_edge=0.25, g_hi=0.25)": "25%",
    "10% / Ultra-Low Dose (g_mid=0.06, g_edge=0.18, g_hi=0.11)": "10%",
    "Stage-4 Clean Only (g_mid=0.00, g_edge=0.00, g_hi=0.00)": "clean",
    "Custom Sliders": "custom",
}


def _apply_preset(preset_label: str, g_mid: float, g_edge: float, g_hi: float) -> Tuple[float, float, float]:
    key = PRESET_LABELS.get(preset_label, "custom")
    if key in DOSE_PRESETS:
        return DOSE_PRESETS[key]
    return float(g_mid), float(g_edge), float(g_hi)


def _format_summary_md(
    title: str,
    ct_shape: tuple,
    slice_idx: int,
    thickness: float,
    cal: dict,
    elapsed: float,
    used_offsets: list[int],
    window: Tuple[float, float],
    ldct_hu: np.ndarray,
    clean_hu: np.ndarray,
    final_hu: np.ndarray,
    ref_hu: np.ndarray | None,
) -> str:
    lines = [
        f"### {title}",
        f"- **Input Shape:** `{ct_shape}` | **Target Slice:** `{slice_idx}` | "
        f"**Slice Thickness:** `{thickness:.2f} mm` | **Slab Offsets:** `{used_offsets}`",
        f"- **Stage 1 Blind Self-Calibration ({cal['calibration_sec']:.2f} s):** "
        f"Ref Noise SD = **`{cal['ref_sigma_hu']:.1f} HU`** | "
        f"`rho_fine(1..3)` = `({cal['rho_fine'][1]:.3f}, {cal['rho_fine'][2]:.3f}, {cal['rho_fine'][3]:.3f})` | "
        f"`rho_coarse(1..3)` = `({cal['rho_coarse'][1]:.3f}, {cal['rho_coarse'][2]:.3f}, {cal['rho_coarse'][3]:.3f})`",
        f"- **Stage 2–5 Denoising Runtime:** **`{elapsed:.2f} s`** on `{torch.device('cuda' if torch.cuda.is_available() else 'cpu')}`",
    ]
    if ct_shape[0] == 1:
        lines.append(
            "- *Single-slice 2D mode detected:* W3D ran blind 2D covariance calibration + 2-scale correlated Wiener. "
            "Upload a 3D `.npz`/`.npy`/`.nii.gz` slab (>=7 slices) to unlock full volumetric axial decorrelation."
        )
    if ref_hu is not None:
        m_ld = evaluate_slice(ref_hu, ldct_hu, window=window)
        m_cl = evaluate_slice(ref_hu, clean_hu, window=window)
        m_fn = evaluate_slice(ref_hu, final_hu, window=window)
        lines.extend([
            "",
            "| Method | PSNR_win (dB) ↑ | SSIM_win ↑ | RMSE_body (HU) ↓ | NPS L1 ↓ | LF Blotch ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Noisy LDCT | {m_ld['psnr_win']:.2f} | {m_ld['ssim_win']:.4f} | {m_ld['rmse_body']:.2f} | {m_ld.get('nps_l1', float('nan')):.3f} | {m_ld.get('lf_blotch', float('nan')):.3f} |",
            f"| Stage-4 W3D Clean (`g=0`) | {m_cl['psnr_win']:.2f} | {m_cl['ssim_win']:.4f} | {m_cl['rmse_body']:.2f} | {m_cl.get('nps_l1', float('nan')):.3f} | {m_cl.get('lf_blotch', float('nan')):.3f} |",
            f"| **Stage-5 W3D Final (`g_lo=0`)** | **{m_fn['psnr_win']:.2f}** | **{m_fn['ssim_win']:.4f}** | **{m_fn['rmse_body']:.2f}** | **{m_fn.get('nps_l1', float('nan')):.3f}** | **{m_fn.get('lf_blotch', float('nan')):.3f}** |",
        ])
    return "\n".join(lines)


def _render_and_export(
    cache: Dict[str, Any],
    g_mid: float,
    g_edge: float,
    g_hi: float,
    window_label: str,
):
    window = CLINICAL_WINDOWS[WINDOW_LABELS[window_label]]
    y0_t = torch.from_numpy(cache["input_hu"].astype(np.float32))
    cl_t = torch.from_numpy(cache["clean_hu"].astype(np.float32))
    final_hu = frequency_split_projection(
        y0_t,
        cl_t,
        g_lo=0.0,
        g_mid=g_mid,
        g_edge=g_edge,
        g_hi=g_hi,
        sigma_hu=cache["sigma_hu"],
    ).numpy().astype(np.float32)

    tmp_dir = Path(tempfile.mkdtemp(prefix="w3d_demo_"))
    png_path = tmp_dir / "w3d_comparison.png"
    npy_path = save_ct_output(final_hu, tmp_dir / "w3d_denoised_hu.npy")

    fig = render_comparison_figure(
        ldct_hu=cache["input_hu"],
        clean_hu=cache["clean_hu"],
        final_hu=final_hu,
        calibration=cache["calibration"],
        elapsed_sec=cache["elapsed_sec"],
        used_offsets=cache["used_offsets"],
        window=window,
        g_mid=g_mid,
        g_edge=g_edge,
        g_hi=g_hi,
        reference_hu=cache["reference_hu"],
        roi_box=cache["roi_box"],
        title=cache["title"],
        out_path=png_path,
    )
    plt.close(fig)

    summary = _format_summary_md(
        title=cache["title"],
        ct_shape=cache["ct_shape"],
        slice_idx=cache["slice_idx"],
        thickness=cache["thickness"],
        cal=cache["calibration"],
        elapsed=cache["elapsed_sec"],
        used_offsets=cache["used_offsets"],
        window=window,
        ldct_hu=cache["input_hu"],
        clean_hu=cache["clean_hu"],
        final_hu=final_hu,
        ref_hu=cache["reference_hu"],
    )
    return str(png_path), summary, str(npy_path), str(png_path)


def run_w3d_pipeline(
    source_mode: str,
    sample_label: str,
    uploaded_file: Any,
    slice_idx: int,
    thickness_mm: float,
    preset_label: str,
    g_mid: float,
    g_edge: float,
    g_hi: float,
    window_label: str,
):
    if source_mode == "Upload Custom LDCT":
        if uploaded_file is None:
            raise gr.Error("Please upload a CT file (.npz, .npy, .nii, .nii.gz, or .dcm) first.")
        in_path = Path(uploaded_file.name if hasattr(uploaded_file, "name") else str(uploaded_file))
        ct = load_ct_input(in_path, slice_thickness_mm=thickness_mm if thickness_mm > 0 else None)
        title = f"Uploaded LDCT: {in_path.name}"
    else:
        sample_key = SAMPLE_LABELS[sample_label]
        ct = load_ct_input(BUNDLED_SAMPLES[sample_key])
        if thickness_mm > 0:
            ct.slice_thickness_mm = float(thickness_mm)
        title = str(ct.metadata.get("name", sample_label))

    idx = int(np.clip(slice_idx, 0, ct.num_slices - 1))
    gm, ge, gh = _apply_preset(preset_label, g_mid, g_edge, g_hi)
    cfg = W3DConfig(slice_thickness_mm=ct.slice_thickness_mm, g_mid=gm, g_edge=ge, g_hi=gh, device="auto")
    res = W3DDenoiser(cfg).denoise_slice(ct.volume_hu, slice_idx=idx)

    ref_slice = None
    if ct.reference_hu is not None:
        ref_slice = ct.reference_hu[idx] if ct.reference_hu.shape[0] > idx else ct.reference_hu[0]
    roi_box = tuple(int(v) for v in ct.metadata["roi_box"]) if "roi_box" in ct.metadata else None

    cache = {
        "input_hu": res.input_hu,
        "clean_hu": res.clean_hu,
        "reference_hu": ref_slice,
        "calibration": res.calibration,
        "sigma_hu": float(res.diagnostics.get("sigma_hu", res.calibration["ref_sigma_hu"])),
        "elapsed_sec": res.elapsed_sec,
        "used_offsets": res.used_offsets,
        "roi_box": roi_box,
        "title": title,
        "ct_shape": ct.volume_hu.shape,
        "slice_idx": idx,
        "thickness": ct.slice_thickness_mm,
    }
    img_out, md_out, npy_out, png_out = _render_and_export(cache, gm, ge, gh, window_label)
    return cache, img_out, md_out, npy_out, png_out, gm, ge, gh


def fast_update_grain(
    cache: Dict[str, Any] | None,
    g_mid: float,
    g_edge: float,
    g_hi: float,
    window_label: str,
):
    if not cache:
        return None, "Run **Denoise with W3D** first to enable instant Stage-5 edge/grain and window adjustments.", None, None
    return _render_and_export(cache, float(g_mid), float(g_edge), float(g_hi), window_label)


def on_sample_change(sample_label: str):
    key = SAMPLE_LABELS[sample_label]
    ct = load_ct_input(BUNDLED_SAMPLES[key])
    preset = str(ct.metadata.get("dose_preset", "25%"))
    preset_lbl = next((lbl for lbl, k in PRESET_LABELS.items() if k == preset), list(PRESET_LABELS.keys())[0])
    gm, ge, gh = DOSE_PRESETS[preset]
    win_lbl = next(
        (lbl for lbl, wk in WINDOW_LABELS.items() if CLINICAL_WINDOWS[wk] == ct.default_window),
        list(WINDOW_LABELS.keys())[0],
    )
    return (
        gr.update(minimum=0, maximum=max(0, ct.num_slices - 1), value=int(ct.default_slice)),
        float(ct.slice_thickness_mm),
        preset_lbl,
        gm,
        ge,
        gh,
        win_lbl,
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="W3D: Zero-Shot 3D Collaborative Wiener LDCT Denoising", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # W3D: Zero-Shot Volumetric Low-Dose CT Denoising
            **Self-Calibrated Multi-Scale 3D Collaborative Wiener Filtering With Structure-Guided Frequency-Split Residual Projection**

            Dataset-free CT restoration operating directly in Hounsfield Units (HU) from a single scan — zero external training data,
            zero paired NDCT images, and zero raw sinograms. Select a bundled CT slab below or upload your own noisy LDCT volume/slice
            (`.npz`, `.npy`, `.nii.gz`, or `.dcm`).
            """
        )

        cache_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                source_mode = gr.Radio(
                    choices=["Bundled Sample", "Upload Custom LDCT"],
                    value="Bundled Sample",
                    label="Input Source",
                )
                sample_dd = gr.Dropdown(
                    choices=list(SAMPLE_LABELS.keys()),
                    value=list(SAMPLE_LABELS.keys())[0],
                    label="Bundled CT Sample Slab",
                )
                upload_file = gr.File(
                    label="Upload Noisy LDCT (.npz / .npy / .nii.gz / .dcm)",
                    file_types=[".npz", ".npy", ".nii", ".gz", ".dcm"],
                    visible=False,
                )
                slice_slider = gr.Slider(0, 8, value=4, step=1, label="Target Slice Index")
                thickness_num = gr.Number(
                    value=3.0,
                    label="Slice Thickness (mm) — S=7 if <4 mm, S=3 if >=4 mm",
                    precision=2,
                )
                preset_dd = gr.Dropdown(
                    choices=list(PRESET_LABELS.keys()),
                    value="25% Routine Dose (g_mid=0.20, g_edge=0.25, g_hi=0.25)",
                    label="Stage-5 Structure-Guided Preset (g_lo = 0 locked)",
                )
                with gr.Row():
                    g_mid_sl = gr.Slider(0.0, 0.40, value=0.20, step=0.01, label="g_mid (tissue)")
                    g_edge_sl = gr.Slider(0.0, 0.50, value=0.25, step=0.01, label="g_edge (edges)")
                    g_hi_sl = gr.Slider(0.0, 0.50, value=0.25, step=0.01, label="g_hi (grain)")
                window_dd = gr.Dropdown(
                    choices=list(WINDOW_LABELS.keys()),
                    value=list(WINDOW_LABELS.keys())[0],
                    label="Clinical Display Window",
                )
                run_btn = gr.Button("Denoise with W3D", variant="primary", size="lg")
                instant_btn = gr.Button("Update Stage-5 Detail / Grain / Window (Instant)", variant="secondary")

            with gr.Column(scale=2):
                out_img = gr.Image(label="W3D Comparison & 2D Radial NPS", type="filepath")
                out_md = gr.Markdown("Click **Denoise with W3D** to run blind Stage-1 calibration and 3D restoration.")
                with gr.Row():
                    dl_npy = gr.File(label="Download Denoised Slice (.npy in HU)")
                    dl_png = gr.File(label="Download Comparison Figure (.png)")

        source_mode.change(
            lambda m: (gr.update(visible=(m == "Bundled Sample")), gr.update(visible=(m == "Upload Custom LDCT"))),
            inputs=[source_mode],
            outputs=[sample_dd, upload_file],
        )
        sample_dd.change(
            on_sample_change,
            inputs=[sample_dd],
            outputs=[slice_slider, thickness_num, preset_dd, g_mid_sl, g_edge_sl, g_hi_sl, window_dd],
        )
        preset_dd.change(
            _apply_preset,
            inputs=[preset_dd, g_mid_sl, g_edge_sl, g_hi_sl],
            outputs=[g_mid_sl, g_edge_sl, g_hi_sl],
        )
        run_btn.click(
            run_w3d_pipeline,
            inputs=[source_mode, sample_dd, upload_file, slice_slider, thickness_num, preset_dd, g_mid_sl, g_edge_sl, g_hi_sl, window_dd],
            outputs=[cache_state, out_img, out_md, dl_npy, dl_png, g_mid_sl, g_edge_sl, g_hi_sl],
        )
        instant_btn.click(
            fast_update_grain,
            inputs=[cache_state, g_mid_sl, g_edge_sl, g_hi_sl, window_dd],
            outputs=[out_img, out_md, dl_npy, dl_png],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the W3D Gradio interactive web demo.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    cli_args = parser.parse_args()
    build_demo().launch(server_name=cli_args.host, server_port=cli_args.port, share=cli_args.share)
