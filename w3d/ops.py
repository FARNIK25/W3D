"""Shared low-level mathematical and image operations for W3D."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi


def dct_matrix(n: int, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal 1D Type-II DCT matrix of shape ``(n, n)``."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    d = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n)) * math.sqrt(2.0 / n)
    d[0] /= math.sqrt(2.0)
    return d.to(device=device, dtype=dtype)


def ref_grid(height: int, width: int, patch: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference patch top-left coordinates covering the full ``(height, width)`` image."""
    r = list(range(0, height - patch + 1, stride))
    c = list(range(0, width - patch + 1, stride))
    if not r or r[-1] != height - patch:
        r.append(height - patch)
    if not c or c[-1] != width - patch:
        c.append(width - patch)
    return torch.tensor(r, dtype=torch.long), torch.tensor(c, dtype=torch.long)


def gauss_blur_2d_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable reflect-padded 2D Gaussian blur on a ``(B, H, W)`` tensor."""
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    z = F.pad(x[:, None], (radius, radius, radius, radius), mode="reflect")
    z = F.conv2d(z, k.view(1, 1, 1, -1))
    z = F.conv2d(z, k.view(1, 1, -1, 1))
    return z[:, 0]


def body_mask(img_hu: np.ndarray) -> np.ndarray:
    """Extract eroded patient body interior mask from a CT slice in Hounsfield Units."""
    mask = ndi.gaussian_filter(np.asarray(img_hu, dtype=np.float64), 2.0) > -400.0
    labels, n_comp = ndi.label(mask)
    if n_comp == 0:
        return mask
    sizes = ndi.sum(mask, labels, range(1, n_comp + 1))
    mask = labels == (1 + int(np.argmax(sizes)))
    return ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=8)


def rough_hh_sigma(img_hu: np.ndarray) -> float:
    """Fast rough noise standard deviation (HU) inside the body via 2x2 Haar HH-subband MAD."""
    arr = np.asarray(img_hu, dtype=np.float64)
    bm = body_mask(arr)
    hh = 0.5 * (arr[:-1, :-1] - arr[:-1, 1:] - arr[1:, :-1] + arr[1:, 1:])
    vm = bm[:-1, :-1] & bm[:-1, 1:] & bm[1:, :-1] & bm[1:, 1:]
    vals = np.abs(hh[vm]) if int(vm.sum()) >= 200 else np.abs(hh.ravel())
    return float(np.median(vals) / 0.67448975) * 2.2
