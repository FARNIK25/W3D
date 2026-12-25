"""Stage 5: Structure-guided, body-masked frequency-split residual projection."""
from __future__ import annotations

import torch

from .ops import gauss_blur_2d_torch

# Paper operating presets for (g_mid, g_edge, g_hi), always with g_lo = 0.0 (zero blotch re-injection)
DOSE_PRESETS: dict[str, tuple[float, float, float]] = {
    "25%": (0.20, 0.25, 0.25),   # Routine 25%-dose clinical CT (e.g. Abdomen, Neuro)
    "10%": (0.06, 0.18, 0.11),   # Low / ultra-low-dose CT (e.g. 10% Chest, Piglet, Thoracic)
    "clean": (0.0, 0.0, 0.0),    # Pure Stage-4 minimum-variance estimate (no residual projection)
}


def _gpu_haar_sigma(y0_t: torch.Tensor, body_w: torch.Tensor) -> float:
    """Fast GPU 2x2 Haar HH-subband noise gauge fallback when calibrated sigma_hu is omitted."""
    hh = 0.5 * (y0_t[:-1, :-1] - y0_t[:-1, 1:] - y0_t[1:, :-1] + y0_t[1:, 1:])
    vm = (body_w[:-1, :-1] > 0.5) & (body_w[:-1, 1:] > 0.5) & (body_w[1:, :-1] > 0.5) & (body_w[1:, 1:] > 0.5)
    vals = hh[vm].abs() if int(vm.sum().item()) >= 200 else hh.reshape(-1).abs()
    return float(vals.median().item() / 0.67448975) * 2.2


def compute_structure_gate(
    clean_t: torch.Tensor,
    sigma_hu: float,
    grad_smooth: float = 0.8,
    pool_sigma: float = 1.2,
    kappa: float = 0.9,
) -> torch.Tensor:
    """Compute clean Stage-4 anatomical structure gate ``w_struct in [0, 1]``."""
    c_sm = gauss_blur_2d_torch(clean_t[None], grad_smooth)[0]
    gy = torch.empty_like(c_sm)
    gx = torch.empty_like(c_sm)
    gy[1:-1] = 0.5 * (c_sm[2:] - c_sm[:-2])
    gy[0] = c_sm[1] - c_sm[0]
    gy[-1] = c_sm[-1] - c_sm[-2]
    gx[:, 1:-1] = 0.5 * (c_sm[:, 2:] - c_sm[:, :-2])
    gx[:, 0] = c_sm[:, 1] - c_sm[:, 0]
    gx[:, -1] = c_sm[:, -1] - c_sm[:, -2]
    g2 = gauss_blur_2d_torch((gx * gx + gy * gy)[None], pool_sigma)[0]
    denom = g2 + (float(kappa) * max(float(sigma_hu), 1.0)) ** 2
    return g2 / denom.clamp_min(1e-6)


@torch.no_grad()
def frequency_split_projection(
    y0_t: torch.Tensor,
    clean_t: torch.Tensor,
    g_lo: float = 0.0,
    g_mid: float = 0.20,
    g_hi: float = 0.25,
    g_edge: float | None = None,
    sigma_hu: float | None = None,
    sig_lo: float = 2.5,
    sig_hi: float = 1.0,
    struct_kappa: float = 0.9,
) -> torch.Tensor:
    """Decompose ``e = y0 - clean`` into low-, mid-, and high-frequency bands with structure guidance.

    Setting ``g_lo = 0.0`` permanently blocks coarse low-frequency blotches and streaks, while
    ``M_mid(p) = m_body(p) * (g_mid + g_edge * w_struct(p))`` selectively boosts mid-frequency
    anatomical edge and vessel detail along clean Stage-4 gradients and ``g_hi`` retains natural
    high-frequency CT quantum grain inside tissue:

        e_lo  = G_{sig_lo}(e)
        e_mid = G_{sig_hi}(e) - e_lo
        e_hi  = e - G_{sig_hi}(e)
        out   = clean + m_body * ((g_mid + g_edge * w_struct) * e_mid + g_hi * e_hi)
    """
    if g_edge is None:
        if g_lo > 0.0 or (g_mid == 0.0 and g_hi == 0.0):
            ge = 0.0
        else:
            ge = 0.25 if g_mid >= 0.15 else 0.18
    else:
        ge = float(g_edge)

    if g_lo == 0.0 and g_mid == 0.0 and g_hi == 0.0 and ge == 0.0:
        return clean_t

    resid = y0_t - clean_t
    r_lo = gauss_blur_2d_torch(resid[None], sig_lo)[0]
    r_s1 = gauss_blur_2d_torch(resid[None], sig_hi)[0]
    r_mid = r_s1 - r_lo
    r_hi = resid - r_s1
    y_sm = gauss_blur_2d_torch(y0_t[None], 2.0)[0]
    body_w = ((y_sm + 600.0) / 200.0).clamp(0.0, 1.0)

    if ge > 0.0:
        sig = _gpu_haar_sigma(y0_t, body_w) if sigma_hu is None else float(sigma_hu)
        w_struct = compute_structure_gate(clean_t, sig, kappa=struct_kappa)
        mid_gain = float(g_mid) + ge * w_struct
    else:
        mid_gain = float(g_mid)

    return clean_t + body_w * (float(g_lo) * r_lo + mid_gain * r_mid + float(g_hi) * r_hi)
