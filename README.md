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
- **Stage 1 — Blind Single-Volume Self-Calibration:** Automatically isolates plane-detrended soft-tissue flat patches across three complementary geometries (20 spaced 2D slices, 4 aligned 7-slice slabs, and per-slice $16\times 16$ patches) to calibrate 2D in-plane noise autocovariance $C(\boldsymbol{\delta})$ (fine and $2\times$-coarse), axial noise decay $\rho(|\Delta z|)$, and slice variance scales $s_z$ across a $>30\times$ clinical noise span ($7.8\text{--}300\text{ HU}$).
- **Stage 2 — Spacing-Aware Alignment & Mismatch Rejection:** Selects a 7-slice slab ($<4\text{ mm}$) or 3-slice slab ($\ge 4\text{ mm}$, e.g. $5\text{ mm}$ head CT), aligns gradual organ taper with dense ILK optical flow, and rejects cross-slice anatomical mismatches so focal lesions, vessels, and gas pockets are never blurred.
- **Stages 3 & 4 — Multi-Scale 3D Collaborative Wiener Filtering:** Propagates exact 3D spatial-axial noise covariance into every $8\times 8\times N$ 3D DCT coefficient variance $V_{n,u,v}$ across fine ($8\times 8$) and coarse ($2\times 2$-pooled, $16\times 16$ span) passes to eliminate wide soft-tissue blotches while preserving sharp edges.
- **Stage 5 — Structure-Guided Frequency-Split Residual Projection:** Permanently blocks coarse blotches ($g_{\mathrm{lo}} \equiv 0$), boosts mid-frequency anatomical edges along a clean Stage-4 gradient gate $w_{\mathrm{struct}}$ calibrated by Stage-1 $\sigma_0$ via $M_{\mathrm{mid}} = m_{\mathrm{body}} \odot (g_{\mathrm{mid}} + g_{\mathrm{edge}}\,w_{\mathrm{struct}})$, and restores natural high-frequency CT grain inside tissue via $g_{\mathrm{hi}}$.
- **Fast & Deterministic:** Runs in **~0.8–3.0 s/slice on GPU** (>50× faster than classical CPU BM4D) with zero generative hallucinations.

---

## Quick Demo (Online & Local)

### Option 1 — One-Click Interactive Google Colab Demo (No Local Setup)
Click the badge below to launch W3D on a free Colab GPU, test all **6 bundled multi-organ CT datasets**, tune Stage-5 structure-guided controls `(g_mid, g_edge, g_hi)` in real time, or **upload and denoise your own noisy LDCT scan**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FARNIK25/W3D/blob/main/notebooks/W3D_Quickstart_Colab.ipynb)

### Option 2 — Local Installation & One-Command CLI Demo
```bash
git clone https://github.com/FARNIK25/W3D.git
cd W3D
pip install -r requirements.txt

# Run on any of the 6 bundled multi-dataset CT slabs:
python demo.py --sample abdomen     # Mayo 25% B30f Abdomen (liver metastasis)
python demo.py --sample piglet      # Real dual-exposure Piglet CT
python demo.py --sample thoracic    # Real ultra-low-dose Thoracic CT (photon starvation)
python demo.py --sample chest       # Mayo 10% sharp-kernel B50f Chest (pulmonary nodule)
python demo.py --sample neuro       # Mayo 25% thick-slice 5.0 mm H40s Neuro (S=3 mode)
python demo.py --sample phantom     # 100% synthetic liver-lesion CT phantom
```

### Option 3 — Local Interactive Web UI (Gradio)
Launch a browser interface with a dropdown for all 6 bundled datasets, drag-and-drop custom LDCT upload, real-time Stage-5 `(g_mid, g_edge, g_hi)` sliders (`g_lo = 0` locked), 2D radial NPS plots, and `.npy` / `.png` downloads:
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

# Override Stage-5 structure-guided gains manually (g_lo = 0 is always preserved)
python demo.py --input path/to/ldct.npz --g-mid 0.10 --g-edge 0.22 --g-hi 0.18 --window brain --thickness 5.0
```

> **Tip:** Passing a **3D volume or slab ($\ge 7$ contiguous slices)** unlocks W3D's full volumetric axial noise decorrelation. If only a single 2D slice is uploaded, W3D automatically runs blind single-slice covariance calibration + 2-scale correlated Wiener filtering without crashing.

---

## Bundled Multi-Dataset Sample Gallery (6 Datasets Across >25× Noise Span)

Six ready-to-run lossless `int16` HU sample slabs are bundled in [`samples/`](samples/), spanning every clinical and preclinical protocol in the paper — from low-noise `5.0 mm` head CT (`~10 HU`) to photon-starved sharp-kernel `10%`-dose chest CT (`~257 HU`) — all restored with **identical fixed defaults and zero retraining**:

| CLI Key | Dataset & Clinical Protocol | Slab / Thick. | Window (HU) | Blind Cal. $\hat{\sigma}$ | LDCT → **W3D** `PSNR_win` | LDCT → **W3D** `RMSE_body` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `abdomen` | **Mayo 25% Abdomen** (`L299`, B30f, liver metastasis) | 9 sl. / 3.0 mm (`S=7`) | `[-160, 240]` | `33.2 HU` | `26.22 →` **`31.21 dB`** (`+4.99`) | `28.1 →` **`16.3 HU`** |
| `piglet` | **Real Dual-Exposure Piglet** (Yi & Babyn 2018, sl. 66) | 11 sl. / 1.0 mm (`S=7`) | `[-160, 240]` | `35.5 HU` | `24.47 →` **`27.09 dB`** (`+2.62`) | `73.4 →` **`67.6 HU`** |
| `thoracic` | **Real Ultra-LD Thoracic** (dual-exp. photon starvation) | 9 sl. / 1.0 mm (`S=7`) | `[-1000, 200]` | `194.8 HU` | `19.95 →` **`25.03 dB`** (`+5.08`) | `174.0 →` **`101.2 HU`** |
| `chest` | **Mayo 10% Sharp-Kernel Chest** (`C012`, B50f, nodule) | 9 sl. / 1.5 mm (`S=7`) | `[-1000, 200]` | `256.5 HU` | `17.69 →` **`24.66 dB`** (`+6.97`) | `217.5 →` **`91.3 HU`** |
| `neuro` | **Mayo 25% Thick-Slice Neuro** (`N005`, H40s, brain met.) | 7 sl. / 5.0 mm (`S=3`) | `[0, 80]` | `10.4 HU` | `30.09 →` **`32.81 dB`** (`+2.72`) | `7.2 →` **`6.0 HU`** |
| `phantom` | **Synthetic Liver-Lesion Phantom** (PHI-free, 3D corr.) | 11 sl. / 3.0 mm (`S=7`) | `[-160, 240]` | `29.1 HU` | `27.46 →` **`37.40 dB`** (`+9.94`) | `29.9 →` **`10.0 HU`** |

### 1. Mayo Clinic 25%-Dose Abdomen CT — Colorectal Liver Metastasis (`--sample abdomen`)
Held-out test patient `L299` (slice 126, `3.0 mm` B30f): W3D removes hepatic blotches (`LF Blotch: 4.57 → 0.34`, `13.3×` reduction) while preserving crisp metastasis margins and natural CT grain (`NPS L1 = 0.208`).

<p align="center">
  <img src="assets/demo_abdomen_comparison.png" alt="W3D Output on Mayo 25%-Dose Abdomen CT" width="100%"/>
</p>

### 2. Real Preclinical Dual-Exposure Piglet CT (`--sample piglet`)
Real scanner low-dose and full-dose acquisitions (Yi & Babyn, *IEEE TMI* 2018, slice 66): W3D eliminates horizontal streaks and visceral blotches (`LF Blotch: 5.16 → 0.60`, `NPS L1: 0.780 → 0.322`).

<p align="center">
  <img src="assets/demo_piglet_comparison.png" alt="W3D Output on Real Dual-Exposure Piglet CT" width="100%"/>
</p>

### 3. Real Ultra-Low-Dose Thoracic CT — Extreme Photon Starvation (`--sample thoracic`)
Real dual-exposure clinical thoracic scan (slice 182, blind calibrated `ref SD = 194.8 HU`): W3D gains `+5.08 dB` (`RMSE: 174.0 → 101.2 HU`) while preserving fine pulmonary vessels and matching the NDCT NPS slope (`NPS L1 = 0.201`).

<p align="center">
  <img src="assets/demo_thoracic_comparison.png" alt="W3D Output on Real Ultra-Low-Dose Thoracic CT" width="100%"/>
</p>

### 4. Mayo Clinic 10%-Dose Sharp-Kernel B50f Chest CT — Solid Pulmonary Nodule (`--sample chest`)
Patient `C012` (slice 197, `1.5 mm` sharp B50f kernel, blind calibrated `ref SD = 256.5 HU`): Stage 1 blindly captures the negative sidelobe of the B50f reconstruction kernel, delivering `+6.97 dB` (`RMSE: 217.5 → 91.3 HU`) with crisp solid-nodule margins.

<p align="center">
  <img src="assets/demo_chest_comparison.png" alt="W3D Output on Mayo 10%-Dose B50f Chest CT" width="100%"/>
</p>

### 5. Mayo Clinic 25%-Dose Thick-Slice H40s Neuro CT — Spacing-Aware `S=3` Mode (`--sample neuro`)
Patient `N005` (slice 8, `5.0 mm` H40s, tight `[0, 80] HU` brain window, blind calibrated `ref SD = 10.4 HU`): W3D automatically selects the 3-slice slab (`S=3`, `~1.0 s/slice`) and gains `+2.72 dB` (`SSIM: 0.9615 → 0.9680`) without blurring cortical parenchyma.

<p align="center">
  <img src="assets/demo_neuro_comparison.png" alt="W3D Output on Mayo 25%-Dose Neuro CT" width="100%"/>
</p>

### 6. Synthetic Anthropomorphic Liver-Lesion CT Phantom (`--sample phantom`)
100% synthetic PHI-free 11-slice abdominal phantom with subtle hypodense liver lesions (`-34 HU` and `-42 HU`), portal vessels, a shifting bowel gas pocket, and ramp-filtered 3D correlated helical CT noise (`W3D Clean: 41.60 dB / SSIM 0.9864`; `W3D Final: 37.40 dB / SSIM 0.9314`).

<p align="center">
  <img src="assets/demo_phantom_comparison.png" alt="W3D Output on Synthetic Liver-Lesion CT Phantom" width="100%"/>
</p>

---

## Python API

```python
from w3d import W3DConfig, W3DDenoiser, denoise_slice, denoise_volume, load_ct_input

# 1. Load a 3D CT volume (DICOM folder, .nii.gz, .npz, or .npy) in HU
ct = load_ct_input("samples/abdomen_b30f_25pct_slab.npz")

# 2. One-line denoising of a single target slice (with automatic Stage-1 calibration)
#    Presets for (g_mid, g_edge, g_hi): "25%" -> (0.20, 0.25, 0.25), "10%" -> (0.06, 0.18, 0.11), "clean" -> (0, 0, 0)
res = denoise_slice(
    ct.volume_hu,
    slice_idx=ct.default_slice,
    slice_thickness_mm=ct.slice_thickness_mm,
    dose_preset="25%",
)
final_hu = res.denoised_hu      # Stage-5 structure-guided output in HU
clean_hu = res.clean_hu         # Stage-4 blotch-free output in HU

# 3. Denoise an entire 3D volume (calibrates Stage 1 once, caches per-slice noise scales)
cfg = W3DConfig.from_preset(dose_preset="25%", slice_thickness_mm=3.0, device="auto")
denoiser = W3DDenoiser(cfg)
vol_denoised_hu = denoiser.denoise_volume(ct.volume_hu)
```

---

## Summary of Multi-Domain Benchmark Results (Paper)

All OOD cohorts were evaluated with **zero retraining** and identical fixed defaults across 1,839 unseen slices and 49 radiologist-annotated clinical lesions (Laguerre–Gauss Channelized Hotelling Observer `LG-CHO d'`). **W3D ranks #1 across all 12 OOD fidelity metrics** and achieves the highest observer lesion detectability across all three organs:

<p align="center">
  <img src="assets/fig3_nps_cross_protocol.png" alt="W3D 2D Radial NPS, Fidelity vs Texture Pareto, and Cross-Protocol Generalization" width="100%"/>
</p>

| Cohort (Protocol) | LDCT Input | RED-CNN (Sup) | Mask2Noise (Sup) | Noise2Sim (SSL) | BM4D (ZS) | **W3D (Ours, ZS)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mayo Abdomen Test** (876 sl., 25% B30f) — `PSNR_win` / `SSIM` / `NPS L1` | 28.17 / 0.826 / 0.284 | 32.19 / **0.882** / 0.599 | **32.64** / 0.881 / 0.582 | 31.55 / 0.877 / **0.253** | 31.87 / 0.867 / 0.423 | 32.37 / 0.881 / 0.274 |
| **Real Piglet (OOD)** (115 sl., dual-exp.) — `PSNR_win` / `SSIM` / `RMSE` | 26.05 / 0.812 / 54.7 | 27.67 / 0.847 / 49.9 | 27.58 / 0.847 / 50.3 | 27.88 / 0.845 / 50.3 | 27.72 / 0.849 / 49.8 | **28.48** / **0.874** / **48.2** |
| **Real Thoracic (OOD)** (406 sl., ultra-LD) — `PSNR_win` / `SSIM` / `RMSE` | 18.60 / 0.269 / 231.3 | 21.97 / 0.364 / 140.0 | 19.51 / 0.324 / 205.0 | 21.17 / 0.345 / 165.1 | 24.49 / 0.510 / 108.6 | **24.66** / **0.510** / **103.5** |
| **10% B50f Chest (OOD)** (100 sl., 10 pts) — `PSNR_win` / `SSIM` / `RMSE` | 18.91 / 0.346 / 196.2 | 22.60 / 0.479 / 118.0 | 20.15 / 0.387 / 163.9 | 22.24 / 0.461 / 128.7 | 26.05 / 0.547 / 76.5 | **26.08** / **0.552** / **74.6** |
| **25% H40s Neuro (OOD)** (342 sl., 10 pts) — `PSNR_win` / `SSIM` / `RMSE` | 31.32 / 0.931 / 6.78 | 33.11 / 0.944 / 8.37 | 34.20 / 0.944 / 6.42 | 31.56 / 0.943 / 17.26 | 34.45 / 0.945 / 5.31 | **34.77** / **0.945** / **5.21** |
| **49 Clinical Lesions (`LG-CHO d'`)** — Liver (12) / Lung (14) / Brain (23) | 5.93 / 52.0 / 68.5 | 6.36 / 52.2 / 81.3 | 7.51 / 45.2 / 128.1 | 6.30 / 56.4 / 87.3 | 6.90 / 86.2 / 94.4 | **8.78 / 106.1 / 142.0** |

---

## Default Parameters (Fixed Across All Protocols)

| Stage | Parameter | Default |
| :--- | :--- | :--- |
| Stage 1 | Calibration samples (2D slices / 7-slice slabs); soft-tissue window | `20` / `4`; `[-140, 220] HU` |
| Stage 1 | Flat-patch sizes (`C` / `s_z`) | `32×32` / `16×16 px` |
| Stage 2 | Spacing-aware slab size `S` (`<4 mm` / `≥4 mm`) | `7` (`K=3`) / `3` (`K=1`) |
| Stage 2 | ILK flow window; flow smoothing; mismatch `(\tau, \gamma)` | `15 px`; `8.0 px`; `(1.35, 0.65)` |
| Stages 3–4 | Patch size; search radii (in-plane / axial); group `N` | `8×8 px`; `10 / 6 px`; `24 / 32 / 24` |
| Stages 3–4 | Hard threshold `\lambda_ht`; Wiener weight `\alpha`; `\sigma_split` | `2.7`; `1.5`; `3.0 px` |
| Stage 5 | Split `(\sigma_lo, \sigma_hi)`; blotch gain `g_lo` | `(2.5, 1.0) px`; `0` (locked) |
| Stage 5 | Structure gate `(\sigma_g, \sigma_p, \kappa)` | `(0.8, 1.2) px`; `0.9` |
| Stage 5 | Presets `(g_mid, g_edge, g_hi)` — `25%` / `10%` / `clean` | `(0.20, 0.25, 0.25)` / `(0.06, 0.18, 0.11)` / `(0, 0, 0)` |

---

## Repository Structure

```text
W3D/
├── w3d/                          # Standalone zero-shot W3D Python package
│   ├── calibration.py            # Stage 1: Blind 3D noise self-calibration & basis tables
│   ├── alignment.py              # Stage 2: Spacing-aware ILK alignment & mismatch pre-pilot
│   ├── wiener3d.py               # Stages 3–4: Two-pass multi-scale 3D Collaborative Wiener
│   ├── projection.py             # Stage 5: Structure-guided frequency-split residual projection
│   ├── io.py                     # DICOM / NIfTI / NPZ / NPY loader & HU windowing
│   ├── metrics.py                # Windowed PSNR/SSIM, RMSE_body, 2D radial NPS analysis
│   └── pipeline.py               # High-level W3DConfig, W3DDenoiser, denoise_slice/volume
├── demo.py                       # One-command CLI demo (6 bundled datasets or custom LDCT)
├── app.py                        # Interactive Gradio web demo (local or HF Spaces)
├── notebooks/
│   └── W3D_Quickstart_Colab.ipynb # One-click Google Colab GPU demo & custom scan upload
├── samples/                      # 6 bundled multi-dataset CT slabs (lossless int16 HU)
│   ├── abdomen_b30f_25pct_slab.npz
│   ├── piglet_dual_exposure_slab.npz
│   ├── thoracic_uld_slab.npz
│   ├── chest_b50f_10pct_slab.npz
│   ├── neuro_h40s_25pct_slab.npz
│   └── synthetic_liver_ct_slab.npz
├── assets/                       # Pipeline schematic, cross-protocol chart & 6 demo figures
├── tests/
│   └── test_w3d_parity.py        # 6-dataset end-to-end & numerical parity tests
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
- The bundled preclinical Piglet and dual-exposure Thoracic CT slabs are sourced from the public multi-dose datasets by Yi & Babyn (*IEEE TMI*, 2018).
- The bundled Abdomen, Chest, and Neuro clinical CT slabs are de-identified excerpts from the open-access Mayo Clinic / TCIA Low-Dose CT Image and Projection Data collection (Moen *et al.*, *Med. Phys.*, 2021; CC-BY 3.0).
