"""Stage 5: Body-masked frequency-split residual projection for natural CT grain preservation."""
from __future__ import annotations

import torch

from .ops import gauss_blur_2d_torch

# Paper operating presets for (g_mid, g_hi), always with g_lo = 0.0 (zero blotch re-injection)
DOSE_PRESETS: dict[str, tuple[float, float]] = {
    "25%": (0.20, 0.25),   # Routine 25%-dose clinical CT (e.g. Abdomen, Neuro)
    "10%": (0.10, 0.15),   # Low / ultra-low-dose CT (e.g. 10% Chest, Piglet, Thoracic)
    "clean": (0.0, 0.0),   # Pure Stage-4 minimum-variance estimate (no grain re-injection)
}


@torch.no_grad()
def frequency_split_projection(
    y0_t: torch.Tensor,
    clean_t: torch.Tensor,
    g_lo: float = 0.0,
    g_mid: float = 0.20,
    g_hi: float = 0.25,
    sig_lo: float = 2.5,
    sig_hi: float = 1.0,
) -> torch.Tensor:
    """Decompose ``e = y0 - clean`` into low-, mid-, and high-frequency bands inside the body.

    Setting ``g_lo = 0.0`` permanently blocks coarse low-frequency blotches and streaks while
    ``(g_mid, g_hi)`` restore natural high-frequency CT noise texture inside the patient body:

        e_lo  = G_{sig_lo}(e)
        e_mid = G_{sig_hi}(e) - e_lo
        e_hi  = e - G_{sig_hi}(e)
        out   = clean + m_body * (g_lo * e_lo + g_mid * e_mid + g_hi * e_hi)
    """
    if g_lo == 0.0 and g_mid == 0.0 and g_hi == 0.0:
        return clean_t

    resid = y0_t - clean_t
    r_lo = gauss_blur_2d_torch(resid[None], sig_lo)[0]
    r_s1 = gauss_blur_2d_torch(resid[None], sig_hi)[0]
    r_mid = r_s1 - r_lo
    r_hi = resid - r_s1
    y_sm = gauss_blur_2d_torch(y0_t[None], 2.0)[0]
    body_w = ((y_sm + 600.0) / 200.0).clamp(0.0, 1.0)
    return clean_t + body_w * (float(g_lo) * r_lo + float(g_mid) * r_mid + float(g_hi) * r_hi)
