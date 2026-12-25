# W3D: Self-Calibrated Multi-Scale 3D Collaborative Wiener Filtering With Frequency-Split Residual Projection for Zero-Shot Low-Dose CT Denoising

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FARNIK25/W3D/blob/main/notebooks/W3D_Quickstart_Colab.ipynb)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)
![Zero Training Data](https://img.shields.io/badge/Training_Data-None_(Zero--Shot)-2a9d8f.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Authors:** [Farzan Niknejad Mazandarani](mailto:fniknejad@torontomu.ca)<sup>1</sup>, Paul Babyn<sup>2</sup>, and Javad Alirezaie<sup>1</sup>  
<sup>1</sup>Department of Electrical and Computer Engineering, Toronto Metropolitan University, Toronto, ON, Canada  
<sup>2</sup>Department of Medical Imaging, University of Saskatchewan and Saskatoon Health Region, Saskatoon, SK, Canada  

---

## Overview

**W3D** is a **dataset-free, single-volume zero-shot** low-dose CT (LDCT) denoising framework operating directly in **Hounsfield Units (HU)** — requiring **zero external training cohorts, zero paired normal-dose CT images, zero pre-trained weights, and zero raw sinograms**.

W3D exploits a fundamental physical asymmetry of helical CT: reconstruction noise is strongly correlated in-plane ($10\text{--}15\text{ px}$ blotches and streaks), yet decorrelates rapidly across registered neighboring slices ($|\Delta z| \ge 2$), whereas true anatomy and focal lesions persist across slices.

<p align="center">
  <img src="assets/fig1_pipeline.png" alt="W3D Five-Stage Framework Overview" width="100%"/>
</p>

### Key Capabilities
- **Stage 1 — Blind Single-Volume Self-Calibration:** Automatically estimates 2D in-plane noise autocovariance $C(\boldsymbol{\delta})$ (fine and $2\times$-coarse), axial noise decay $\rho(|\Delta z|)$, and per-slice variance scales $s_z$ across a $>30\times$ clinical noise range ($7.8\text{--}300\text{ HU}$).
- **Stage 2 — Spacing-Aware Alignment & Mismatch Rejection:** Selects a 7-slice slab ($<4\text{ mm}$) or 3-slice slab ($\ge 4\text{ mm}$, e.g. $5\text{ mm}$ head CT), aligns gradual organ taper with dense ILK optical flow, and rejects cross-slice anatomical mismatches so focal lesions, vessels, and gas pockets are never blurred.
- **Stages 3 & 4 — Multi-Scale 3D Collaborative Wiener Filtering:** Propagates exact 3D spatial-axial noise covariance into every $8\times 8\times N$ 3D DCT coefficient variance $V_{n,u,v}$ across fine ($8\times 8$) and coarse ($2\times 2$-pooled, $16\times 16$ span) passes to eliminate wide soft-tissue blotches while preserving sharp edges.
- **Stage 5 — Frequency-Split Residual Projection:** Permanently blocks coarse blotches ($g_{\mathrm{lo}} \equiv 0$) while restoring natural high-frequency CT grain inside the patient body mask via $(g_{\mathrm{mid}}, g_{\mathrm{hi}})$.
- **Fast & Deterministic:** Runs in **~1–3 s/slice on GPU** (>50× faster than classical CPU BM4D) with zero generative hallucinations.

---

## Quick Demo (Online & Local)

### Option 1 — One-Click Interactive Google Colab Demo (No Local Setup)
Click the badge below to launch W3D on a free Colab GPU, test both bundled CT slabs, tune Stage-5 clinical grain `(g_mid, g_hi)` interactively, or **upload and denoise your own noisy LDCT scan**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FARNIK25/W3D/blob/main/notebooks/W3D_Quickstart_Colab.ipynb)

### Option 2 — Local Installation & One-Command CLI Demo
```bash
git clone https://github.com/FARNIK25/W3D.git
cd W3D
pip install -r requirements.txt

# 1. Run on bundled real preclinical dual-exposure Piglet CT (11-slice slab)
python demo.py --sample piglet

# 2. Run on bundled synthetic liver-metastasis CT phantom (11-slice slab)
python demo.py --sample phantom
```

### Option 3 — Local Interactive Web UI (Gradio)
Launch a browser interface with one-click sample selection, drag-and-drop LDCT upload, real-time Stage-5 grain sliders (`g_lo = 0` locked), 2D radial NPS plots, and `.npy` / `.png` downloads:
```bash
python app.py
# Add --share to generate a temporary public link
```

---

## Testing Your Own Noisy LDCT Image or 3D Volume

W3D accepts **DICOM series folders**, **single `.dcm` files**, **NIfTI (`.nii`, `.nii.gz`)**, **NumPy `.npz`**, and **`.npy`** arrays. Both raw Hounsfield Units (HU) and `[0, 1]`-normalized Mayo CT arrays (`HU = x * 4096 - 1024`) are auto-detected.

```bash
# Denoise the center slice of a 3D NIfTI volume (auto-reads slice thickness)
python demo.py --input path/to/ldct_volume.nii.gz --window abdomen --preset 25%

# Denoise a full DICOM series folder and save the complete 3D HU volume
python demo.py --input path/to/dicom_series_dir --all-slices --preset 10% --window lung --output-dir outputs/chest_case

# Denoise a single 2D slice (automatically switches to self-calibrated 2D multi-scale correlated Wiener)
python demo.py --input path/to/noisy_slice.npy --window abdomen --preset 25%

# Override Stage-5 grain manually (g_lo = 0 is always preserved)
python demo.py --input path/to/ldct.npz --g-mid 0.15 --g-hi 0.20 --window brain --thickness 5.0
```

> **Tip:** Passing a **3D volume or slab ($\ge 7$ contiguous slices)** unlocks W3D's full volumetric axial noise decorrelation. If only a single 2D slice is uploaded, W3D automatically runs blind single-slice covariance calibration + 2-scale correlated Wiener filtering without crashing.

---

## Bundled Sample Outputs

Two lightweight, ready-to-run 11-slice CT slabs (`~8.6 MB` total) are bundled in [`samples/`](samples/):

### 1. Real Preclinical Dual-Exposure Piglet CT (`samples/piglet_dual_exposure_slab.npz`)
11 contiguous slices (slices 61–71, center = 66, $1.0\text{ mm}$) from the public dual-exposure Piglet CT dataset (Yi & Babyn, *IEEE TMI* 2018) with independent low-dose and full-dose acquisitions:
- **LDCT Input:** `PSNR_win = 24.47 dB`, `SSIM_win = 0.7767`, `NPS L1 = 0.780`, `LF Blotch = 5.16`
- **W3D Final (`10%` preset, `2.96 s`):** **`PSNR_win = 27.08 dB` (`+2.61 dB`)**, **`SSIM_win = 0.8470`**, **`NPS L1 = 0.261` (`3.0×` lower)**, **`LF Blotch = 0.64` (`8.1×` lower)**

<p align="center">
  <img src="assets/demo_piglet_comparison.png" alt="W3D Output on Real Dual-Exposure Piglet CT" width="100%"/>
</p>

### 2. Synthetic Anthropomorphic Liver-Metastasis CT Phantom (`samples/synthetic_liver_ct_slab.npz`)
100% synthetic PHI-free 11-slice ($3.0\text{ mm}$) abdominal phantom featuring a subtle hypodense liver metastasis ($-34\text{ HU}$), small cyst ($-42\text{ HU}$), branching portal vessels, a shifting bowel gas pocket (testing Stage-2 mismatch rejection), and ramp-filtered 3D correlated helical CT noise ($\sigma \approx 30\text{ HU}$):
- **LDCT Input:** `PSNR_win = 27.46 dB`, `SSIM_win = 0.7791`, `RMSE_body = 29.9 HU`
- **W3D Clean (`g = 0`):** **`PSNR_win = 41.60 dB` (`+14.14 dB`)**, **`SSIM_win = 0.9864`**, **`RMSE_body = 6.6 HU`**
- **W3D Final (`25%` preset, `3.06 s`):** **`PSNR_win = 37.65 dB` (`+10.19 dB`)**, **`SSIM_win = 0.9328`**, **`RMSE_body = 9.7 HU`**

<p align="center">
  <img src="assets/demo_phantom_comparison.png" alt="W3D Output on Synthetic Liver-Lesion CT Phantom" width="100%"/>
</p>

---

## Python API

```python
from w3d import W3DConfig, W3DDenoiser, denoise_slice, denoise_volume, load_ct_input

# 1. Load a 3D CT volume (DICOM folder, .nii.gz, .npz, or .npy) in HU
ct = load_ct_input("samples/piglet_dual_exposure_slab.npz")

# 2. One-line denoising of a single target slice (with automatic Stage-1 calibration)
res = denoise_slice(
    ct.volume_hu,
    slice_idx=ct.default_slice,
    slice_thickness_mm=ct.slice_thickness_mm,
    dose_preset="10%",          # "25%" -> (0.20, 0.25), "10%" -> (0.10, 0.15), "clean" -> (0, 0)
)
final_hu = res.denoised_hu      # Stage-5 output in HU
clean_hu = res.clean_hu         # Stage-4 blotch-free output in HU

# 3. Denoise an entire 3D volume (calibrates Stage 1 once, caches per-slice noise scales)
cfg = W3DConfig.from_preset(dose_preset="25%", slice_thickness_mm=3.0, device="auto")
denoiser = W3DDenoiser(cfg)
vol_denoised_hu = denoiser.denoise_volume(ct.volume_hu)
```

---

## Summary of Multi-Domain Benchmark Results (Paper)

All OOD cohorts were evaluated with **zero retraining** and identical fixed defaults across 1,839 unseen slices and 49 radiologist-annotated clinical lesions (Laguerre–Gauss Channelized Hotelling Observer `LG-CHO d'`):

| Cohort (Protocol) | LDCT Input | RED-CNN (Sup) | Mask2Noise (Sup) | Noise2Sim (SSL) | BM4D (ZS) | **W3D (Ours, ZS)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mayo Abdomen Test** (876 sl., 25% B30f) — `PSNR_win` / `NPS L1` | 28.17 / 0.284 | 32.19 / 0.599 | **32.64** / 0.582 | 31.55 / 0.253 | 31.87 / 0.423 | 32.38 / **0.275** |
| **Real Piglet (OOD)** (115 sl., dual-exp.) — `PSNR_win` / `LF Blotch` | 26.05 / 9.61 | 27.67 / 6.81 | 27.58 / 6.25 | 27.88 / 5.42 | 27.72 / 5.31 | **28.47** / **1.76** |
| **Real Thoracic (OOD)** (406 sl., ultra-LD) — `PSNR_win` / `RMSE` | 18.60 / 231.3 | 21.97 / 140.0 | 19.51 / 205.0 | 21.17 / 165.1 | 24.49 / 108.6 | **24.55** / **105.5** |
| **10% B50f Chest (OOD)** (100 sl., 10 pts) — `PSNR_win` / `SSIM` / `LF` | 18.91 / 0.346 / 10.69 | 22.60 / 0.479 / 9.70 | 20.15 / 0.387 / 5.99 | 22.24 / 0.461 / 6.74 | **26.05** / 0.547 / 0.40 | 25.98 / **0.553** / **0.25** |
| **25% H40s Neuro (OOD)** (342 sl., 10 pts) — `PSNR_win` / `RMSE` | 31.32 / 6.78 | 33.11 / 8.37 | 34.20 / 6.42 | 31.56 / 17.26 | 34.45 / 5.31 | **34.74** / **5.22** |
| **49 Clinical Lesions (`LG-CHO d'`)** — Liver / Lung / Brain | 5.93 / 52.0 / 68.5 | 6.36 / 52.2 / 81.3 | 7.51 / 45.2 / 128.1 | 6.30 / 56.4 / 87.3 | 6.90 / 86.2 / 94.4 | **8.78 / 106.0 / 142.2** |

---

## Default Parameters (Fixed Across All Protocols)

| Stage | Parameter | Default |
| :--- | :--- | :--- |
| Stage 1 | Calibration slices; soft-tissue HU range | `20`; `[-140, 220] HU` |
| Stage 1 | Flat-patch sizes (covariance / slice scale) | `32×32` / `16×16 px` |
| Stage 2 | Spacing-aware slab size `S` (`<4 mm` / `≥4 mm`) | `7` (`K=3`) / `3` (`K=1`) |
| Stage 2 | ILK flow radius; flow smoothing; mismatch `(\tau, \gamma)` | `15 px`; `8.0 px`; `(1.35, 0.65)` |
| Stages 3–4 | Patch size; search radii (in-plane / axial); group `N` | `8×8 px`; `10 / 6 px`; `24 / 32 / 24` |
| Stages 3–4 | Hard threshold `\lambda_ht`; Wiener weight `\alpha`; `\sigma_split` | `2.7`; `1.5`; `3.0 px` |
| Stage 5 | Split `(\sigma_lo, \sigma_hi)`; blotch gain `g_lo`; `(g_mid, g_hi)` | `(2.5, 1.0) px`; `0`; `(0.20, 0.25)` or `(0.10, 0.15)` |

---

## Repository Structure

```text
W3D/
├── w3d/                          # Standalone zero-shot W3D Python package
│   ├── calibration.py            # Stage 1: Blind 3D noise self-calibration & basis tables
│   ├── alignment.py              # Stage 2: Spacing-aware ILK alignment & mismatch pre-pilot
│   ├── wiener3d.py               # Stages 3–4: Two-pass multi-scale 3D Collaborative Wiener
│   ├── projection.py             # Stage 5: Body-masked frequency-split residual projection
│   ├── io.py                     # DICOM / NIfTI / NPZ / NPY loader & HU windowing
│   ├── metrics.py                # Windowed PSNR/SSIM, RMSE_body, 2D radial NPS analysis
│   └── pipeline.py               # High-level W3DConfig, W3DDenoiser, denoise_slice/volume
├── demo.py                       # One-command CLI demo (bundled samples or custom LDCT)
├── app.py                        # Interactive Gradio web demo (local or HF Spaces)
├── notebooks/
│   └── W3D_Quickstart_Colab.ipynb # One-click Google Colab GPU demo & custom scan upload
├── samples/                      # Lightweight bundled 11-slice CT slabs (~8.6 MB total)
│   ├── piglet_dual_exposure_slab.npz
│   └── synthetic_liver_ct_slab.npz
├── assets/                       # Pipeline schematic & reproducible demo figures
├── tests/
│   └── test_w3d_parity.py        # End-to-end & numerical parity verification tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Verification Tests

```bash
python tests/test_w3d_parity.py
```

---

## Citation

If you find **W3D** useful in your research, please cite:

```bibtex
@article{niknejad2026w3d,
  title   = {{W3D}: Self-Calibrated Multi-Scale 3D Collaborative Wiener Filtering With Frequency-Split Residual Projection for Zero-Shot Low-Dose CT Denoising},
  author  = {Niknejad Mazandarani, Farzan and Babyn, Paul and Alirezaie, Javad},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  note    = {Manuscript}
}
```

## Acknowledgments
- The bundled preclinical Piglet CT slab is sourced from the public multi-dose Piglet dataset by Yi & Babyn (*IEEE TMI*, 2018).
- Benchmark clinical cohorts used in the paper are from the Mayo Clinic / TCIA Low-Dose CT Image and Projection Data collection (Moen *et al.*, *Med. Phys.*, 2021).
