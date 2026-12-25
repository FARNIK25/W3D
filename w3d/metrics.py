"""CT evaluation metrics and soft-tissue 2D radial Noise Power Spectrum (NPS) analysis."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from .ops import body_mask

CLINICAL_WINDOWS: Dict[str, tuple[float, float]] = {
    "abdomen": (-160.0, 240.0),   # Soft tissue L40 / W400
    "lung": (-1000.0, 200.0),     # Lung / thoracic L-400 / W1200
    "brain": (0.0, 80.0),         # Brain parenchyma L40 / W80
    "bone": (-500.0, 1500.0),     # Bone L500 / W2000
}


def _plane_proj(patch: int) -> np.ndarray:
    c = np.arange(patch, dtype=np.float64) - (patch - 1) / 2.0
    yy, xx = np.meshgrid(c, c, indexing="ij")
    design = np.stack([np.ones(patch * patch), xx.ravel(), yy.ravel()], axis=1)
    return np.eye(patch * patch) - design @ np.linalg.pinv(design)


_P_NPS = 32
_PROJ_NPS = _plane_proj(_P_NPS)
_FY = np.fft.fftfreq(_P_NPS)[:, None]
_FX = np.fft.fftfreq(_P_NPS)[None, :]
_FR = np.hypot(_FX, _FY)
_NZ = (_FR > 0.0) & (_FR <= 0.5)
_RAD_EDGES = np.arange(1.0 / _P_NPS, 0.501, 1.0 / _P_NPS)
_RAD_MASKS = [(_FR >= _RAD_EDGES[i]) & (_FR < _RAD_EDGES[i + 1]) for i in range(len(_RAD_EDGES) - 1)]
_RAD_MASKS = [m for m in _RAD_MASKS if m.any()]
_RAD_CENTERS = np.array([float(_FR[m].mean()) for m in _RAD_MASKS], dtype=np.float64)


def flat_rois(
    ref_hu: np.ndarray,
    body: np.ndarray,
    patch: int = _P_NPS,
    stride: int = 16,
    hu_range: tuple[float, float] = (-150.0, 220.0),
    flat_std_max: float = 3.5,
) -> list[tuple[int, int]]:
    """Locate homogeneous soft-tissue ROIs inside ``body`` for NPS measurement."""
    sm = ndi.gaussian_filter(np.asarray(ref_hu, dtype=np.float64), 3.0)
    rois: list[tuple[int, int]] = []
    for r in range(0, ref_hu.shape[0] - patch + 1, stride):
        for c in range(0, ref_hu.shape[1] - patch + 1, stride):
            s = sm[r : r + patch, c : c + patch]
            if (
                body[r : r + patch, c : c + patch].all()
                and s.min() > hu_range[0]
                and s.max() < hu_range[1]
                and s.std() <= flat_std_max
            ):
                rois.append((r, c))
    return rois


def find_nps_rois(
    guide_hu: np.ndarray,
    hu_range: tuple[float, float] = (-150.0, 220.0),
) -> list[tuple[int, int]]:
    """Find homogeneous soft-tissue 32x32 ROIs (works on either NDCT or a clean denoised guide)."""
    bm = body_mask(guide_hu)
    for thr in (3.5, 6.0, 10.0, 18.0):
        rois = flat_rois(guide_hu, bm, patch=_P_NPS, stride=16, hu_range=hu_range, flat_std_max=thr)
        if len(rois) >= 2:
            return rois
    return flat_rois(guide_hu, bm, patch=_P_NPS, stride=16, hu_range=hu_range, flat_std_max=30.0)


def compute_radial_nps(
    img_hu: np.ndarray,
    rois: Sequence[tuple[int, int]],
) -> Dict[str, Any]:
    """Compute 1D radially averaged 2D Noise Power Spectrum (NPS) over detrended soft-tissue ROIs."""
    if not rois:
        return {
            "freqs": _RAD_CENTERS.copy(),
            "radial_nps": np.zeros_like(_RAD_CENTERS),
            "radial_norm": np.zeros_like(_RAD_CENTERS),
            "sd_hu": float("nan"),
            "favg": float("nan"),
            "lf_power": float("nan"),
            "hf_power": float("nan"),
            "n_rois": 0,
        }

    arr = np.asarray(img_hu, dtype=np.float64)
    psds = []
    sds = []
    for r, c in rois:
        dp = (_PROJ_NPS @ arr[r : r + _P_NPS, c : c + _P_NPS].ravel()).reshape(_P_NPS, _P_NPS)
        psds.append(np.abs(np.fft.fft2(dp)) ** 2 / (_P_NPS * _P_NPS))
        sds.append(float(dp.std()))

    psd2d = np.mean(psds, axis=0)
    rad = np.array([float(psd2d[m].mean()) for m in _RAD_MASKS], dtype=np.float64)
    rad_norm = rad / max(float(rad.sum()), 1e-12)
    tot_nz = float(psd2d[_NZ].sum())
    favg = float((psd2d[_NZ] * _FR[_NZ]).sum() / max(tot_nz, 1e-12))
    lf = float(psd2d[(_FR > 0.0) & (_FR < 0.12)].sum() / (_P_NPS * _P_NPS))
    hf = float(psd2d[(_FR >= 0.20) & (_FR <= 0.5)].sum() / (_P_NPS * _P_NPS))
    return {
        "freqs": _RAD_CENTERS.copy(),
        "radial_nps": rad,
        "radial_norm": rad_norm,
        "sd_hu": float(np.median(sds)),
        "favg": favg,
        "lf_power": lf,
        "hf_power": hf,
        "n_rois": len(rois),
    }


def evaluate_slice(
    ref_hu: np.ndarray,
    out_hu: np.ndarray,
    window: tuple[float, float] = CLINICAL_WINDOWS["abdomen"],
) -> Dict[str, float]:
    """Compute windowed PSNR/SSIM, ``PSNR_2000``, body RMSE (HU), and NPS metrics vs. NDCT."""
    ref = np.asarray(ref_hu, dtype=np.float64)
    out = np.asarray(out_hu, dtype=np.float64)
    lo, hi = window
    bm = body_mask(ref)

    cw_r = np.clip(ref, lo, hi)
    cw_o = np.clip(out, lo, hi)
    psnr_win = float(psnr_fn(cw_r, cw_o, data_range=hi - lo))
    ssim_win = float(ssim_fn(cw_r, cw_o, data_range=hi - lo))
    psnr_2000 = float(psnr_fn(np.clip(ref, -1000.0, 1000.0), np.clip(out, -1000.0, 1000.0), data_range=2000.0))
    rmse_body = float(np.sqrt(np.mean((out[bm] - ref[bm]) ** 2))) if bm.any() else float("nan")

    hu_range = (10.0, 75.0) if (lo == 0.0 and hi == 80.0) else (-150.0, 220.0)
    rois = find_nps_rois(ref, hu_range=hu_range)
    res: Dict[str, float] = {
        "psnr_win": psnr_win,
        "ssim_win": ssim_win,
        "psnr_2000": psnr_2000,
        "rmse_body": rmse_body,
    }
    if rois:
        n_ref = compute_radial_nps(ref, rois)
        n_out = compute_radial_nps(out, rois)
        res.update(
            bg_noise_hu=n_out["sd_hu"],
            nps_favg_ratio=n_out["favg"] / max(n_ref["favg"], 1e-12),
            nps_l1=float(np.abs(n_out["radial_norm"] - n_ref["radial_norm"]).sum()),
            lf_blotch=n_out["lf_power"] / max(n_ref["lf_power"], 1e-12),
        )
    return res
