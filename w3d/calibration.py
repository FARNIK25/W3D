"""Stage 1: Blind single-volume CT noise self-calibration and basis covariance tables."""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.signal import correlate2d

from .alignment import RHO_COARSE_DEFAULT, RHO_FINE_DEFAULT, align_stack_3d
from .ops import body_mask, dct_matrix, gauss_blur_2d_torch, rough_hh_sigma

LMAX = 31


def flat_patches(
    hu: torch.Tensor,
    patch: int = 24,
    stride: int = 12,
    hu_range: tuple[float, float] = (-60.0, 220.0),
    flat_sigma: float = 3.0,
    flat_std_max: float = 4.0,
    max_patches: int = 200,
) -> torch.Tensor:
    """Extract plane-detrended homogeneous soft-tissue patches from one LDCT slice (HU)."""
    hu_f64 = hu.to(torch.float64)
    if hu_f64.shape[0] < patch or hu_f64.shape[1] < patch:
        return torch.empty((0, patch, patch), dtype=torch.float64, device=hu_f64.device)

    sm = gauss_blur_2d_torch(hu_f64[None], flat_sigma)[0]
    patches = hu_f64.unfold(0, patch, stride).unfold(1, patch, stride).reshape(-1, patch, patch)
    sm_patches = sm.unfold(0, patch, stride).unfold(1, patch, stride).reshape(-1, patch, patch)
    ok = (
        (sm_patches.amin((1, 2)) > hu_range[0])
        & (sm_patches.amax((1, 2)) < hu_range[1])
        & (sm_patches.std((1, 2)) <= flat_std_max)
    )
    patches = patches[ok]
    if patches.shape[0] > max_patches:
        patches = patches[torch.linspace(0, patches.shape[0] - 1, max_patches).long()]
    if patches.shape[0] == 0:
        return patches

    c = torch.arange(patch, dtype=torch.float64, device=hu_f64.device) - (patch - 1) / 2.0
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    design = torch.stack([torch.ones_like(xx), xx, yy], dim=-1).reshape(-1, 3)
    coef = torch.linalg.lstsq(design, patches.reshape(patches.shape[0], -1).T).solution
    return patches - (design @ coef).T.reshape(patches.shape)


def autocov(patches: torch.Tensor, max_lag: int = 15) -> torch.Tensor:
    """Sample 2D autocovariance ``C(dy, dx)`` from detrended patches, indexed ``[dy+L, dx+L]``."""
    _, p_side, _ = patches.shape
    lag = max_lag
    out = torch.zeros(2 * lag + 1, 2 * lag + 1, dtype=torch.float64, device=patches.device)
    for dy in range(0, lag + 1):
        for dx in range(-lag, lag + 1):
            a = patches[:, : p_side - dy, max(0, -dx) : p_side - max(0, dx)]
            b = patches[:, dy:, max(0, dx) : p_side + min(0, dx)]
            val = (a * b).mean()
            out[lag + dy, lag + dx] = val
            out[lag - dy, lag - dx] = val
    return out


def psd_autocov(
    ac: np.ndarray,
    n: int = 512,
    lag: int = LMAX,
    truncate: bool = False,
) -> tuple[np.ndarray, float]:
    """Project an empirical autocovariance onto the positive-semidefinite cone on an ``n x n`` torus."""
    src_lag = (ac.shape[0] - 1) // 2
    if truncate:
        out = np.zeros((2 * lag + 1, 2 * lag + 1), dtype=np.float64)
        out[lag - src_lag : lag + src_lag + 1, lag - src_lag : lag + src_lag + 1] = ac
        return out, 0.0

    emb = np.zeros((n, n), dtype=np.float64)
    for dy in range(-src_lag, src_lag + 1):
        for dx in range(-src_lag, src_lag + 1):
            emb[dy % n, dx % n] = ac[dy + src_lag, dx + src_lag]
    spec = np.fft.fft2(emb).real
    neg = float(spec.min())
    cov_field = np.fft.ifft2(np.clip(spec, 0.0, None)).real
    idx = np.arange(-lag, lag + 1) % n
    denom = max(float(ac[src_lag, src_lag]), 1e-12)
    return cov_field[np.ix_(idx, idx)], neg / denom


def basis_cross_cov(ac_large: np.ndarray, patch: int = 8, max_disp: int = 24) -> torch.Tensor:
    """Precompute 2D DCT basis cross-covariance table ``M[uv, D+dy, D+dx]`` for ``|dy|,|dx| <= D``."""
    lag = (ac_large.shape[0] - 1) // 2
    if lag < max_disp + patch - 1:
        raise ValueError(f"Autocovariance lag {lag} must be >= D + P - 1 = {max_disp + patch - 1}.")
    dm = dct_matrix(patch, dtype=torch.float64)
    basis = torch.einsum("ui,vj->uvij", dm, dm).reshape(patch * patch, 1, patch, patch)
    rb = F.conv2d(
        F.pad(basis.reshape(1, patch * patch, patch, patch), (patch - 1,) * 4),
        basis,
        groups=patch * patch,
    )[0][:, None]
    cov_t = torch.as_tensor(ac_large, dtype=torch.float64)[None, None]
    c0 = lag - (max_disp + patch - 1)
    cov_t = cov_t[..., c0 : cov_t.shape[-2] - c0, c0 : cov_t.shape[-1] - c0]
    return F.conv2d(cov_t.expand(1, patch * patch, -1, -1).contiguous(), rb, groups=patch * patch)[0]


def downsample_autocov_2x(ac_full: np.ndarray) -> np.ndarray:
    """Exact autocovariance of 2x2 average-pooled noise from full-resolution autocovariance."""
    lag = (ac_full.shape[0] - 1) // 2
    lag2 = lag // 2
    out = np.zeros((2 * lag2 + 1, 2 * lag2 + 1), dtype=np.float64)
    for dy in range(-lag2, lag2 + 1):
        for dx in range(-lag2, lag2 + 1):
            acc = 0.0
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        for d in (0, 1):
                            ly = 2 * dy + a - c
                            lx = 2 * dx + b - d
                            if abs(ly) <= lag and abs(lx) <= lag:
                                acc += ac_full[ly + lag, lx + lag]
            out[dy + lag2, dx + lag2] = acc / 16.0
    return out


def prepare_cov_tables(
    ac15: np.ndarray,
    patch: int = 8,
    d_fine: int = 24,
    d_coarse: int = 24,
) -> Dict[str, Any]:
    """Precompute PSD autocovariances and fine/coarse 2D DCT basis cross-covariance tables."""
    l_need = max(d_fine, d_coarse) + patch - 1
    ac_fine, _ = psd_autocov(ac15, n=512, lag=l_need)
    m_fine = basis_cross_cov(ac_fine, patch=patch, max_disp=d_fine)

    ac_half = downsample_autocov_2x(ac15)
    ac_coarse, _ = psd_autocov(ac_half, n=256, lag=l_need)
    m_coarse = basis_cross_cov(ac_coarse, patch=patch, max_disp=d_coarse)

    # Exact variance of G_1.0-smoothed unit-scale noise for Stage 2 mismatch calibration
    r = int(math.ceil(3.0 * 1.0))
    t = np.arange(-r, r + 1, dtype=np.float64)
    k1 = np.exp(-0.5 * (t / 1.0) ** 2)
    k1 /= k1.sum()
    k2 = np.outer(k1, k1)
    rk = correlate2d(k2, k2, mode="full")
    lr = (rk.shape[0] - 1) // 2
    var_g10 = 0.0
    for dy in range(-lr, lr + 1):
        for dx in range(-lr, lr + 1):
            if abs(dy) <= l_need and abs(dx) <= l_need:
                var_g10 += rk[dy + lr, dx + lr] * ac_fine[dy + l_need, dx + l_need]

    return {
        "M_fine": m_fine,
        "M_coarse": m_coarse,
        "var_g10": float(var_g10),
        "D_fine": d_fine,
        "D_coarse": d_coarse,
    }


def calibrate_volume_ldct(
    volume_slices_hu: Sequence[np.ndarray] | np.ndarray,
    max_slices_ac: int = 20,
    n_z_probes: int = 4,
    flow_ds: int = 2,
    max_lag: int = 15,
) -> Dict[str, Any]:
    """Blind single-volume LDCT-only calibration of spatial autocovariance & axial decay.

    Scale-invariant from low-noise brain CT (~8 HU) to ultra-low-dose thoracic CT (~300 HU).
    For standard volumetric inputs (``S >= 7``), calibrates full ``ac15``, ``var16``,
    ``rho_fine(dz)``, and ``rho_coarse(dz)`` for ``dz in {1, 2, 3}``. For short slabs
    (``3 <= S < 7``) or single 2D slices (``S == 1``), still estimates ``ac15`` and ``var16``
    directly from the input and smoothly falls back to default axial priors for unavailable lags.
    """
    s_tot = len(volume_slices_hu)
    if s_tot < 1:
        raise ValueError("volume_slices_hu must contain at least one 2D slice.")

    mid_hu = np.asarray(volume_slices_hu[s_tot // 2], dtype=np.float64)
    sig_rough = rough_hh_sigma(mid_hu)
    base_fstd = max(4.0, 0.14 * sig_rough)
    fstd_ladder = (base_fstd, 1.6 * base_fstd, 2.5 * base_fstd, 4.0 * base_fstd)

    # 1. Spatial autocovariance AC15 (lags <= max_lag) and VAR16 from evenly spaced LDCT slices
    idx_ac = np.unique(np.linspace(0, s_tot - 1, min(s_tot, max_slices_ac)).round().astype(int))
    p32_list: list[torch.Tensor] = []
    p16_list: list[torch.Tensor] = []
    for flat_std in fstd_ladder:
        p32_list.clear()
        p16_list.clear()
        for idx in idx_ac:
            hu_t = torch.as_tensor(np.asarray(volume_slices_hu[idx], dtype=np.float64))
            p32 = flat_patches(
                hu_t, patch=32, stride=16, hu_range=(-140.0, 220.0),
                flat_sigma=3.0, flat_std_max=flat_std, max_patches=120,
            )
            if p32.shape[0] > 0:
                p32_list.append(p32)
            p16 = flat_patches(
                hu_t, patch=16, stride=8, hu_range=(-140.0, 220.0),
                flat_sigma=3.0, flat_std_max=flat_std, max_patches=200,
            )
            if p16.shape[0] > 0:
                p16_list.append(p16)
        if sum(p.shape[0] for p in p32_list) >= 25:
            break

    if sum(p.shape[0] for p in p32_list) >= 5:
        all32 = torch.cat(p32_list, dim=0)
        ac_t = autocov(all32, max_lag=max_lag)
        ac15 = (0.25 * (ac_t + ac_t.flip(0) + ac_t.flip(1) + ac_t.flip(0).flip(1))).cpu().numpy()
        yy, xx = np.meshgrid(np.arange(-max_lag, max_lag + 1), np.arange(-max_lag, max_lag + 1), indexing="ij")
        rad = np.hypot(yy, xx)
        taper = np.clip((16.0 - rad) / 4.0, 0.0, 1.0)
        ac15 = ac15 * taper
        n_p32 = int(all32.shape[0])
    else:
        ac15 = np.zeros((2 * max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
        ac15[max_lag, max_lag] = max(sig_rough ** 2, 100.0)
        n_p32 = 0

    if sum(p.shape[0] for p in p16_list) >= 5:
        all16 = torch.cat(p16_list, dim=0)
        var16 = float((all16 ** 2).mean().item())
        n_p16 = int(all16.shape[0])
    else:
        var16 = float(ac15[max_lag, max_lag])
        n_p16 = 0

    # 2. Inter-slice noise correlation rho_fine(dz) and rho_coarse(dz) for dz in {1, 2, 3}
    n_z_rois = 0
    if s_tot >= 3:
        max_k = min(3, (s_tot - 1) // 2)
        probe_offs = tuple(range(-max_k, max_k + 1))
        valid_centers = np.arange(max_k, s_tot - max_k)
        probe_idx = np.unique(
            valid_centers[
                np.linspace(0, len(valid_centers) - 1, min(len(valid_centers), n_z_probes)).round().astype(int)
            ]
        )
        num_f = {1: 0.0, 2: 0.0, 3: 0.0}
        den_f = {1: 0.0, 2: 0.0, 3: 0.0}
        num_c = {1: 0.0, 2: 0.0, 3: 0.0}
        den_c = {1: 0.0, 2: 0.0, 3: 0.0}

        patch_z = 24
        c_g = np.arange(patch_z, dtype=np.float64) - (patch_z - 1) / 2.0
        gy, gx = np.meshgrid(c_g, c_g, indexing="ij")
        a_pl = np.stack([np.ones(patch_z * patch_z), gx.ravel(), gy.ravel()], axis=1)
        proj = np.eye(patch_z * patch_z) - a_pl @ np.linalg.pinv(a_pl)
        mean_shift_max = max(12.0, 0.45 * math.sqrt(max(ac15[max_lag, max_lag], 100.0)))

        for ci in probe_idx:
            sdict = {dz: np.asarray(volume_slices_hu[ci + dz], dtype=np.float64) for dz in probe_offs}
            stk, offs, c0, _ = align_stack_3d(sdict, offsets=probe_offs, flow_ds=flow_ds)
            stk = stk.astype(np.float64)
            sm3 = np.stack([ndi.gaussian_filter(stk[s], 3.0) for s in range(len(offs))], axis=0)
            sm2 = np.stack([ndi.gaussian_filter(stk[s], 2.0) for s in range(len(offs))], axis=0)
            height, width = stk.shape[1:]
            cand_coords: list[tuple[int, int]] = []
            for flat_std in fstd_ladder:
                cand_coords.clear()
                for r in range(16, height - patch_z - 16, 16):
                    for c in range(16, width - patch_z - 16, 16):
                        patch_s = sm3[c0, r : r + patch_z, c : c + patch_z]
                        if patch_s.min() > -140.0 and patch_s.max() < 220.0 and patch_s.std() <= flat_std:
                            cand_coords.append((r, c))
                if len(cand_coords) >= 8:
                    break
            if not cand_coords:
                continue
            for r, c in cand_coords:
                m_all = sm3[:, r : r + patch_z, c : c + patch_z].mean((1, 2))
                if np.max(np.abs(m_all - m_all[c0])) > mean_shift_max:
                    continue
                p_raw = np.stack(
                    [proj @ stk[s, r : r + patch_z, c : c + patch_z].ravel() for s in range(len(offs))],
                    axis=0,
                )
                p_lo = np.stack(
                    [proj @ sm2[s, r : r + patch_z, c : c + patch_z].ravel() for s in range(len(offs))],
                    axis=0,
                )
                p_hi = p_raw - p_lo
                n_z_rois += 1
                for s1 in range(len(offs)):
                    for s2 in range(s1 + 1, len(offs)):
                        dz = abs(offs[s2] - offs[s1])
                        if dz not in (1, 2, 3):
                            continue
                        num_f[dz] += float(np.dot(p_hi[s1], p_hi[s2]))
                        den_f[dz] += float(
                            np.sqrt(np.dot(p_hi[s1], p_hi[s1]) * np.dot(p_hi[s2], p_hi[s2]) + 1e-12)
                        )
                        num_c[dz] += float(np.dot(p_lo[s1], p_lo[s2]))
                        den_c[dz] += float(
                            np.sqrt(np.dot(p_lo[s1], p_lo[s1]) * np.dot(p_lo[s2], p_lo[s2]) + 1e-12)
                        )

        if n_z_rois >= 5:
            rf = {0: 1.0}
            rc = {0: 1.0}
            for dz in (1, 2, 3):
                if den_f[dz] > 1e-9:
                    rf[dz] = float(np.clip(num_f[dz] / den_f[dz], 0.0, 0.85))
                    rc[dz] = float(np.clip(num_c[dz] / den_c[dz], 0.0, 0.85))
                else:
                    rf[dz] = RHO_FINE_DEFAULT[dz]
                    rc[dz] = RHO_COARSE_DEFAULT[dz]
            rf[2] = min(rf[2], rf[1])
            rf[3] = min(rf[3], rf[2])
            rc[2] = min(rc[2], rc[1])
            rc[3] = min(rc[3], rc[2])
        else:
            rf = dict(RHO_FINE_DEFAULT)
            rc = dict(RHO_COARSE_DEFAULT)
    else:
        rf = dict(RHO_FINE_DEFAULT)
        rc = dict(RHO_COARSE_DEFAULT)

    return {
        "ac15": ac15,
        "var16": var16,
        "rho_fine": rf,
        "rho_coarse": rc,
        "ref_sigma_hu": float(math.sqrt(max(float(ac15[max_lag, max_lag]), 0.0))),
        "n_patches_ac": n_p32,
        "n_patches_16": n_p16,
        "n_z_rois": n_z_rois,
    }


def robust_slice_noise_scale(
    img_hu: np.ndarray,
    ac15: np.ndarray,
    var16: float,
    min_patches: int = 5,
) -> tuple[float, int, str]:
    """Per-slice LDCT-only noise variance scale ``s_z`` relative to volume calibration ``ac15``.

    Parameters
    ----------
    img_hu:
        2D CT slice in Hounsfield Units.
    ac15, var16:
        Volume autocovariance and reference 16x16 variance from :func:`calibrate_volume_ldct`.
    min_patches:
        Minimum qualifying flat 16x16 patches before falling back to AC15-calibrated Haar MAD.

    Returns
    -------
    (scale, n_patches, mode):
        Dimensionless variance scale ``s_z``, count of qualifying patches, and estimator mode.
    """
    arr = np.asarray(img_hu, dtype=np.float64)
    lag = (ac15.shape[0] - 1) // 2
    ref_sd = math.sqrt(max(float(ac15[lag, lag]), 1.0))

    if ref_sd <= 40.0:
        p16 = flat_patches(
            torch.as_tensor(arr, dtype=torch.float64),
            patch=16,
            stride=8,
            hu_range=(-60.0, 220.0),
            flat_sigma=3.0,
            flat_std_max=4.0,
            max_patches=400,
        )
        npat = int(p16.shape[0])
        if npat >= min_patches:
            return float((p16 ** 2).mean().item() / max(var16, 1e-6)), npat, "flat16"
    else:
        p16 = flat_patches(
            torch.as_tensor(arr, dtype=torch.float64),
            patch=16,
            stride=8,
            hu_range=(-140.0, 220.0),
            flat_sigma=3.0,
            flat_std_max=max(4.0, 0.16 * ref_sd),
            max_patches=400,
        )
        npat = int(p16.shape[0])
        if npat >= min_patches:
            return float(np.clip((p16 ** 2).mean().item() / max(var16, 1e-6), 0.1, 100.0)), npat, "flat16_ad"

    # Fallback: exact AC15-calibrated 2x2 Haar HH-subband MAD inside low-gradient body interior
    h_hh = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float64)
    rk = correlate2d(h_hh, h_hh, mode="full")
    lr = (rk.shape[0] - 1) // 2
    var_hh_ref = float((rk * ac15[lag - lr : lag + lr + 1, lag - lr : lag + lr + 1]).sum())

    bm = body_mask(arr)
    sig_rough = rough_hh_sigma(arr)
    gmax = max(25.0, 0.35 * sig_rough)
    sm = ndi.gaussian_filter(arr, 2.0)
    gx, gy = np.gradient(sm)
    gmag = np.hypot(gx, gy)
    valid = bm & (arr > -250.0) & (arr < 300.0) & (gmag < gmax)
    if int(valid.sum()) < 500:
        valid = bm & (gmag < gmax * 1.6)
    if int(valid.sum()) < 200:
        valid = bm

    hh = 0.5 * (arr[:-1, :-1] - arr[:-1, 1:] - arr[1:, :-1] + arr[1:, 1:])
    vm = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    vals = np.abs(hh[vm])
    if vals.size < 100:
        return 1.0, 0, "default"
    sig = float(np.median(vals) / 0.67448975)
    return float(np.clip((sig * sig) / max(var_hh_ref, 1e-6), 0.1, 100.0)), npat, "hh_mad"
