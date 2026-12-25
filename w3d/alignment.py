"""Stage 2: Spacing-aware 2D optical-flow slab alignment and mismatch-rejecting pre-pilot."""
from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.registration import optical_flow_ilk

from .ops import gauss_blur_2d_torch

# Default axial correlation priors used only as fallback when a volume has too few slices/ROIs
RHO_FINE_DEFAULT: Dict[int, float] = {0: 1.0, 1: 0.294, 2: 0.039, 3: 0.019}
RHO_COARSE_DEFAULT: Dict[int, float] = {0: 1.0, 1: 0.536, 2: 0.105, 3: 0.080}


def axial_offsets_for_thickness(slice_thickness_mm: float | None = 3.0) -> tuple[int, ...]:
    """Select spacing-aware axial slab offsets ``(-K, ..., +K)`` from physical slice thickness.

    - Thin / standard body CT (``< 4.0 mm``): 7-slice slab ``(-3, -2, -1, 0, 1, 2, 3)``.
    - Thick-slice CT (``>= 4.0 mm``, e.g., 5.0 mm head CT): 3-slice slab ``(-1, 0, 1)``.
    """
    if slice_thickness_mm is not None and float(slice_thickness_mm) >= 4.0:
        return (-1, 0, 1)
    return (-3, -2, -1, 0, 1, 2, 3)


def _ilk_pair(
    a_hu: np.ndarray,
    b_hu: np.ndarray,
    coarse_sigma: float = 3.0,
    radius: int = 15,
    flow_smooth: float = 8.0,
    max_shift: float = 4.0,
    flow_ds: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth dense ILK optical flow mapping coordinates of ``a_hu`` onto ``b_hu``."""
    height, width = a_hu.shape
    a_sm = ndi.gaussian_filter(np.clip(a_hu, -1000.0, 600.0), coarse_sigma, mode="reflect")
    b_sm = ndi.gaussian_filter(np.clip(b_hu, -1000.0, 600.0), coarse_sigma, mode="reflect")
    a_n = (a_sm + 1000.0) / 1600.0
    b_n = (b_sm + 1000.0) / 1600.0

    if flow_ds > 1:
        a_s = a_n[::flow_ds, ::flow_ds]
        b_s = b_n[::flow_ds, ::flow_ds]
        rad_s = max(4, int(round(radius / flow_ds)))
        v_s, u_s = optical_flow_ilk(a_s, b_s, radius=rad_s, num_warp=5, gaussian=True, prefilter=False)
        fs_s = flow_smooth / flow_ds
        if fs_s > 0:
            v_s = ndi.gaussian_filter(v_s, fs_s, mode="reflect")
            u_s = ndi.gaussian_filter(u_s, fs_s, mode="reflect")
        v = ndi.zoom(v_s, (height / v_s.shape[0], width / v_s.shape[1]), order=1) * flow_ds
        u = ndi.zoom(u_s, (height / u_s.shape[0], width / u_s.shape[1]), order=1) * flow_ds
    else:
        v, u = optical_flow_ilk(a_n, b_n, radius=radius, num_warp=5, gaussian=True, prefilter=False)
        if flow_smooth > 0:
            v = ndi.gaussian_filter(v, flow_smooth, mode="reflect")
            u = ndi.gaussian_filter(u, flow_smooth, mode="reflect")

    mag = np.hypot(v, u)
    scale = np.minimum(1.0, max_shift / np.maximum(mag, 1e-9))
    return v * scale, u * scale


def align_stack_3d(
    slices_by_dz: Mapping[int, np.ndarray],
    offsets: Sequence[int] = (-3, -2, -1, 0, 1, 2, 3),
    coarse_sigma: float = 3.0,
    radius: int = 15,
    flow_smooth: float = 8.0,
    max_shift_step: float = 4.0,
    flow_ds: int = 2,
    interp_order: int = 3,
) -> tuple[np.ndarray, list[int], int, dict]:
    """Align neighboring slices ``dz != 0`` onto center slice ``0`` via chained adjacent ILK flows.

    Parameters
    ----------
    slices_by_dz:
        Mapping from integer slice offset ``dz`` to 2D ``(H, W)`` array in HU. Must include ``0``
        and contiguous intermediate integers between ``min(offsets)`` and ``max(offsets)``.
    offsets:
        Desired signed slice offsets around the center slice.

    Returns
    -------
    stack:
        ``(S, H, W)`` float32 aligned noisy slab in HU (center slice is unaltered).
    used_offsets:
        Sorted list of slice offsets included in ``stack``.
    center_idx:
        Index of offset ``0`` inside ``stack``.
    meta:
        Dictionary containing RMS registration displacement per offset (``disp_rms``).
    """
    valid_offsets = sorted(int(z) for z in offsets if int(z) in slices_by_dz)
    if 0 not in valid_offsets:
        raise ValueError("Center slice offset 0 must be present in slices_by_dz and offsets.")

    c0 = np.asarray(slices_by_dz[0], dtype=np.float64)
    height, width = c0.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )

    z_min, z_max = min(valid_offsets), max(valid_offsets)
    warped: Dict[int, np.ndarray] = {0: c0}
    disp_rms: Dict[int, float] = {0: 0.0}

    for sign, z_end in ((+1, z_max), (-1, z_min)):
        cy, cx = yy.copy(), xx.copy()
        cur = 0
        while cur != z_end:
            nxt = cur + sign
            if nxt not in slices_by_dz:
                break
            v, u = _ilk_pair(
                np.asarray(slices_by_dz[cur], dtype=np.float64),
                np.asarray(slices_by_dz[nxt], dtype=np.float64),
                coarse_sigma=coarse_sigma,
                radius=radius,
                flow_smooth=flow_smooth,
                max_shift=max_shift_step,
                flow_ds=flow_ds,
            )
            vy = ndi.map_coordinates(v, [cy, cx], order=1, mode="nearest")
            ux = ndi.map_coordinates(u, [cy, cx], order=1, mode="nearest")
            cy = cy + vy
            cx = cx + ux
            cur = nxt
            if cur in valid_offsets:
                warped[cur] = ndi.map_coordinates(
                    np.asarray(slices_by_dz[cur], dtype=np.float64),
                    [cy, cx],
                    order=interp_order,
                    mode="nearest",
                )
                disp_rms[cur] = float(np.sqrt(np.mean((cy - yy) ** 2 + (cx - xx) ** 2)))

    used = [z for z in valid_offsets if z in warped]
    stack = np.stack([warped[z].astype(np.float32) for z in used], axis=0)
    center_idx = used.index(0)
    return stack, used, center_idx, {"disp_rms": disp_rms}


@torch.no_grad()
def temporal_prepilot(
    stack: torch.Tensor,
    offsets: Sequence[int],
    scales: Sequence[float],
    ac_var_g10: float = 210.0,
    rho_lo: Mapping[int, float] | None = None,
    tau_diff: float = 1.35,
    gamma_m: float = 0.65,
    smooth_match: float = 1.0,
    pool_sigma: float = 2.0,
) -> torch.Tensor:
    """Covariance-calibrated mismatch-rejecting temporal pre-pilot across an aligned slab.

    Suppresses uncorrelated streaks and mottle across anatomically consistent tissue while
    reverting cleanly to each slice wherever anatomy changes across z (focal lesions, vessels,
    bowel gas).
    """
    rho_map = rho_lo if rho_lo is not None else RHO_COARSE_DEFAULT
    s_count, height, width = stack.shape
    if s_count == 1:
        return stack.clone()

    sm = gauss_blur_2d_torch(stack, smooth_match)
    out = torch.empty_like(stack)
    for c in range(s_count):
        z0 = offsets[c]
        s0 = float(scales[c])
        w_sum = torch.zeros((height, width), device=stack.device, dtype=stack.dtype)
        acc = torch.zeros((height, width), device=stack.device, dtype=stack.dtype)
        for j in range(s_count):
            dz = abs(offsets[j] - z0)
            sj = float(scales[j])
            r = float(rho_map.get(dz, 0.0))
            if j == c:
                w = torch.ones((height, width), device=stack.device, dtype=stack.dtype)
            else:
                v_diff = max((s0 + sj - 2.0 * r * math.sqrt(s0 * sj)) * ac_var_g10, 1.0)
                p_diff = gauss_blur_2d_torch(((sm[j] - sm[c]) ** 2)[None], pool_sigma)[0]
                excess = (p_diff / v_diff - tau_diff).clamp_min(0.0)
                w = torch.exp(-excess / gamma_m)
                if dz == 1:
                    w = w * 0.75
            acc = acc + w * stack[j]
            w_sum = w_sum + w
        out[c] = acc / w_sum.clamp_min(1e-6)
    return out
