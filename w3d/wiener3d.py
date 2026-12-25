"""Stages 3 & 4: Two-pass multi-scale 3D Collaborative Wiener filtering with exact noise covariance."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn.functional as F

from .alignment import RHO_COARSE_DEFAULT, RHO_FINE_DEFAULT, temporal_prepilot
from .ops import dct_matrix, gauss_blur_2d_torch, ref_grid


def _rho_matrix(
    offsets: Sequence[int],
    rho_dict: Mapping[int, float],
    device: torch.device,
) -> torch.Tensor:
    s_count = len(offsets)
    r_mat = torch.zeros((s_count, s_count), dtype=torch.float32, device=device)
    for i, zi in enumerate(offsets):
        for j, zj in enumerate(offsets):
            r_mat[i, j] = float(rho_dict.get(abs(zi - zj), 0.0))
    evals, evecs = torch.linalg.eigh(r_mat)
    evals = evals.clamp_min(1e-4)
    r_mat = (evecs * evals[None, :]) @ evecs.T
    diag = torch.sqrt(r_mat.diag().clamp_min(1e-6))
    return r_mat / (diag[:, None] * diag[None, :])


@torch.no_grad()
def block_match_3d(
    pilot_stack: torch.Tensor,
    center_idx: int,
    patch: int = 8,
    stride: int = 3,
    r_same: int = 10,
    r_nbr: int = 6,
    group_size: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU/CPU 3D patch matching on ``pilot_stack (S, H, W)`` for reference grid on ``center_idx``."""
    dev = pilot_stack.device
    s_count, height, width = pilot_stack.shape
    ry, rx = ref_grid(height, width, patch, stride)
    gy, gx = torch.meshgrid(ry, rx, indexing="ij")
    gy, gx = gy.reshape(-1).to(dev), gx.reshape(-1).to(dev)
    n_groups = len(gy)

    ref_img = pilot_stack[center_idx].float()
    cands_s, cands_dy, cands_dx, dist_cols = [], [], [], []

    for s in range(s_count):
        rad = r_same if s == center_idx else r_nbr
        img_s = pilot_stack[s].float()
        pad = F.pad(img_s[None, None], (rad, rad, rad, rad), mode="constant", value=float("nan"))[0, 0]
        disps = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
        ds = torch.empty((n_groups, len(disps)), device=dev, dtype=torch.float32)
        for k, (dy, dx) in enumerate(disps):
            shifted = pad[rad + dy : rad + dy + height, rad + dx : rad + dx + width]
            d2 = (ref_img - shifted) ** 2
            ssd = F.avg_pool2d(d2[None, None], patch, 1)[0, 0] * (patch * patch)
            ds[:, k] = ssd[gy, gx]
        ds = torch.nan_to_num(ds, nan=float("inf"))
        if s == center_idx:
            ds[:, disps.index((0, 0))] = -1.0  # reference patch is always member 0
        k_keep = min(group_size, len(disps))
        top_d, top_i = torch.topk(ds, k_keep, dim=1, largest=False)
        dd = torch.tensor(disps, device=dev, dtype=torch.long)[top_i]
        dist_cols.append(top_d)
        cands_s.append(torch.full((n_groups, k_keep), s, device=dev, dtype=torch.long))
        cands_dy.append(dd[..., 0])
        cands_dx.append(dd[..., 1])

    all_d = torch.cat(dist_cols, dim=1)
    all_s = torch.cat(cands_s, dim=1)
    all_dy = torch.cat(cands_dy, dim=1)
    all_dx = torch.cat(cands_dx, dim=1)

    n_eff = min(group_size, all_d.shape[1])
    dist, idx = torch.topk(all_d, n_eff, dim=1, largest=False)
    pos_s = torch.gather(all_s, 1, idx)
    pos_y = gy[:, None] + torch.gather(all_dy, 1, idx)
    pos_x = gx[:, None] + torch.gather(all_dx, 1, idx)
    return gy, gx, pos_s, pos_y, pos_x, dist.clamp_min(0.0)


def gather_3d(
    stack: torch.Tensor,
    pos_s: torch.Tensor,
    pos_y: torch.Tensor,
    pos_x: torch.Tensor,
    patch: int = 8,
) -> torch.Tensor:
    """Gather ``(G, N, P, P)`` patches from ``(S, H, W)`` aligned slab."""
    o = torch.arange(patch, device=stack.device)
    ss = pos_s[..., None, None].expand(-1, -1, patch, patch)
    yy = pos_y[..., None, None] + o[None, None, :, None]
    xx = pos_x[..., None, None] + o[None, None, None, :]
    return stack[ss, yy, xx]


@torch.no_grad()
def group_coef_var_3d(
    pos_s: torch.Tensor,
    pos_y: torch.Tensor,
    pos_x: torch.Tensor,
    m_table: torch.Tensor,
    r_slice: torch.Tensor,
    scales: Sequence[float],
    group_size: int,
    patch: int = 8,
    max_disp: int = 24,
    chunk: int = 2048,
) -> torch.Tensor:
    """Exact 3D group DCT coefficient noise variance ``V_{n,u,v}`` of shape ``(G, N, P, P)``."""
    dev = pos_s.device
    n_groups = pos_s.shape[0]
    dn = dct_matrix(group_size, dev, torch.float32)
    m_dev = m_table.to(dev).float()
    sc_t = torch.as_tensor(scales, dtype=torch.float32, device=dev)
    r_sc = r_slice.to(dev).float() * torch.sqrt(sc_t[:, None] * sc_t[None, :])

    out = torch.empty((n_groups, group_size, patch * patch), device=dev, dtype=torch.float32)
    for st in range(0, n_groups, chunk):
        ps = pos_s[st : st + chunk]
        py = pos_y[st : st + chunk]
        px = pos_x[st : st + chunk]
        dy = (py[:, :, None] - py[:, None, :]).clamp(-max_disp, max_disp) + max_disp
        dx = (px[:, :, None] - px[:, None, :]).clamp(-max_disp, max_disp) + max_disp
        k_sp = m_dev[:, dy, dx]
        k_sl = r_sc[ps[:, :, None], ps[:, None, :]]
        k_3d = k_sp * k_sl[None]
        v = torch.einsum("nj,kgjl,nl->gnk", dn, k_3d, dn)
        out[st : st + chunk] = v.clamp_min(1e-6)
    return out.reshape(n_groups, group_size, patch, patch)


def aggregate_center_3d(
    est: torch.Tensor,
    pos_s: torch.Tensor,
    pos_y: torch.Tensor,
    pos_x: torch.Tensor,
    wgrp: torch.Tensor,
    center_idx: int,
    height: int,
    width: int,
    patch: int = 8,
    all_center_members: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance-weighted overlap-add of estimated patches onto slice ``center_idx``."""
    dev = est.device
    o = torch.arange(patch, device=dev)
    if all_center_members:
        mask = pos_s == center_idx
        g_idx, n_idx = torch.nonzero(mask, as_tuple=True)
        patches = est[g_idx, n_idx]
        py = pos_y[g_idx, n_idx]
        px = pos_x[g_idx, n_idx]
        w = wgrp[g_idx]
    else:
        patches = est[:, 0]
        py = pos_y[:, 0]
        px = pos_x[:, 0]
        w = wgrp

    yy = py[:, None, None] + o[None, :, None]
    xx = px[:, None, None] + o[None, None, :]
    lin = (yy * width + xx).reshape(-1)
    w_exp = w[:, None, None].expand_as(patches).reshape(-1)
    num = torch.zeros(height * width, device=dev, dtype=est.dtype)
    den = torch.zeros(height * width, device=dev, dtype=est.dtype)
    num.index_add_(0, lin, (patches * w[:, None, None]).reshape(-1))
    den.index_add_(0, lin, w_exp)
    return (num / den.clamp_min(1e-12)).reshape(height, width), den.reshape(height, width)


@torch.no_grad()
def wiener_3d_pass(
    noisy_stack: torch.Tensor,
    pilot_stack: torch.Tensor,
    center_idx: int,
    offsets: Sequence[int],
    scales: Sequence[float],
    m_table: torch.Tensor,
    rho_dict: Mapping[int, float],
    patch: int = 8,
    stride: int = 3,
    r_same: int = 10,
    r_nbr: int = 6,
    group_size: int = 24,
    alpha: float = 1.5,
    mode: str = "wiener",
    d_max: int = 24,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Single 3D collaborative filtering pass (``mode='hard'``, ``'stein'``, or ``'wiener'``)."""
    dev = noisy_stack.device
    _, height, width = noisy_stack.shape
    _, _, pos_s, pos_y, pos_x, dist = block_match_3d(
        pilot_stack,
        center_idx,
        patch=patch,
        stride=stride,
        r_same=r_same,
        r_nbr=r_nbr,
        group_size=group_size,
    )
    n_eff = pos_s.shape[1]
    d2 = dct_matrix(patch, dev, torch.float32)
    dn = dct_matrix(n_eff, dev, torch.float32)

    def fwd_3d(g: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nm,gmij->gnij", dn, torch.einsum("ui,gnij,vj->gnuv", d2, g, d2))

    def inv_3d(c: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ui,gnuv,vj->gnij", d2, torch.einsum("nm,gnuv->gmuv", dn, c), d2)

    yn = fwd_3d(gather_3d(noisy_stack, pos_s, pos_y, pos_x, patch))
    r_sl = _rho_matrix(offsets, rho_dict, dev)
    vgrp = group_coef_var_3d(
        pos_s, pos_y, pos_x, m_table, r_sl, scales, group_size=n_eff, patch=patch, max_disp=d_max
    )

    if mode == "stein":
        w_gain = (yn ** 2 - alpha * vgrp).clamp_min(0.0) / (yn ** 2 + 1e-6)
        w_gain[:, 0, 0, 0] = 1.0
    elif mode == "hard":
        w_gain = (yn ** 2 >= (alpha * alpha) * vgrp).to(yn.dtype)
        w_gain[:, 0, 0, 0] = 1.0
    else:
        yp = fwd_3d(gather_3d(pilot_stack, pos_s, pos_y, pos_x, patch))
        w_gain = (yp ** 2) / (yp ** 2 + alpha * vgrp)
        w_gain[:, 0, 0, 0] = 1.0

    est = inv_3d(w_gain * yn)
    if mode == "hard":
        wgrp = 1.0 / (w_gain * vgrp).sum((1, 2, 3)).clamp_min(1e-6)
    else:
        wgrp = 1.0 / (w_gain ** 2 * vgrp).sum((1, 2, 3)).clamp_min(1e-6)

    out, _ = aggregate_center_3d(est, pos_s, pos_y, pos_x, wgrp, center_idx, height, width, patch=patch)
    offs_t = torch.as_tensor(offsets, device=dev, dtype=torch.long)
    dz_abs = (offs_t[pos_s] - offsets[center_idx]).abs()
    frac_other = float((pos_s != center_idx).float().mean().item())
    frac_dz = {int(d): float((dz_abs == d).float().mean().item()) for d in range(4)}
    return out, {
        "frac_other_slice": frac_other,
        "frac_dz": frac_dz,
        "mean_dist": float(dist[:, 1:].mean().item()) if n_eff > 1 else 0.0,
    }


@torch.no_grad()
def multiscale_wiener_3d(
    noisy_stack: torch.Tensor,
    center_idx: int,
    offsets: Sequence[int],
    scales: Sequence[float],
    cov_tables: Mapping[str, Any],
    pilot_stack: torch.Tensor | None = None,
    alpha_fine: float = 1.5,
    alpha_coarse: float = 1.5,
    sigma_split: float = 3.0,
    n_fine: int = 32,
    n_coarse: int = 24,
    r_same: int = 10,
    r_nbr: int = 6,
    rho_fine: Mapping[int, float] | None = None,
    rho_coarse: Mapping[int, float] | None = None,
    pass1_all_slices: bool = True,
    pass1_mode: str = "hard",
    lambda_ht: float = 2.7,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Two-pass, multi-scale 3D Collaborative Wiener filter returning Stage-4 ``x_clean`` (HU).

    Combines a full-resolution 8x8 fine pass (preserving sharp vessels and lesion margins) with a
    2x2 average-pooled coarse pass (16x16 native blotch support) recombined across ``sigma_split``.
    """
    rf = rho_fine if rho_fine is not None else RHO_FINE_DEFAULT
    rc = rho_coarse if rho_coarse is not None else RHO_COARSE_DEFAULT
    s_count, height, width = noisy_stack.shape
    m_f = cov_tables["M_fine"]
    m_c = cov_tables["M_coarse"]
    d_f = cov_tables["D_fine"]
    d_c = cov_tables["D_coarse"]

    # Stage 2b + Stage 3 (Pass 1): Build clean 3D structural pilot slab
    if pilot_stack is None:
        pre = temporal_prepilot(
            noisy_stack,
            offsets,
            scales,
            ac_var_g10=cov_tables["var_g10"],
            rho_lo=rc,
        )
        if pass1_all_slices:
            p1_list = []
            for s in range(s_count):
                p1_s, _ = wiener_3d_pass(
                    noisy_stack,
                    pre,
                    center_idx=s,
                    offsets=offsets,
                    scales=scales,
                    m_table=m_f,
                    rho_dict=rf,
                    patch=8,
                    stride=4,
                    r_same=8,
                    r_nbr=5,
                    group_size=min(n_fine, 24),
                    alpha=lambda_ht,
                    mode=pass1_mode,
                    d_max=d_f,
                )
                p1_list.append(p1_s)
            pilot_stack = torch.stack(p1_list, dim=0)
        else:
            pilot_stack = pre

    # Stage 4a: Fine-scale full-resolution 3D Collaborative Wiener
    out_fine, info_f = wiener_3d_pass(
        noisy_stack,
        pilot_stack,
        center_idx=center_idx,
        offsets=offsets,
        scales=scales,
        m_table=m_f,
        rho_dict=rf,
        patch=8,
        stride=3,
        r_same=r_same,
        r_nbr=r_nbr,
        group_size=n_fine,
        alpha=alpha_fine,
        mode="wiener",
        d_max=d_f,
    )
    info: Dict[str, Any] = {
        "fine_frac_other": info_f["frac_other_slice"],
        "fine_frac_dz": info_f["frac_dz"],
        "fine_mean_dist": info_f["mean_dist"],
    }

    # Stage 4b: Coarse 2x-downsampled 3D Collaborative Wiener (16x16 native blotch support)
    if alpha_coarse is not None and alpha_coarse > 0 and min(height, width) >= 32:
        ns_2x = F.avg_pool2d(noisy_stack[:, None], 2, 2)[:, 0]
        ps_2x = F.avg_pool2d(pilot_stack[:, None], 2, 2)[:, 0]
        out_c2x, info_c = wiener_3d_pass(
            ns_2x,
            ps_2x,
            center_idx=center_idx,
            offsets=offsets,
            scales=scales,
            m_table=m_c,
            rho_dict=rc,
            patch=8,
            stride=2,
            r_same=max(8, r_same),
            r_nbr=max(5, r_nbr),
            group_size=n_coarse,
            alpha=alpha_coarse,
            mode="wiener",
            d_max=d_c,
        )
        out_c_up = F.interpolate(
            out_c2x[None, None], size=(height, width), mode="bicubic", align_corners=False
        )[0, 0]
        lo_c = gauss_blur_2d_torch(out_c_up[None], sigma_split)[0]
        lo_f = gauss_blur_2d_torch(out_fine[None], sigma_split)[0]
        out = lo_c + (out_fine - lo_f)
        info.update(
            coarse_frac_other=info_c["frac_other_slice"],
            coarse_mean_dist=info_c["mean_dist"],
        )
    else:
        out = out_fine

    return out, info
