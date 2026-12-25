"""High-level user API for zero-shot single-volume W3D low-dose CT denoising."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Sequence

import numpy as np
import torch

from .alignment import align_stack_3d, axial_offsets_for_thickness
from .calibration import calibrate_volume_ldct, prepare_cov_tables, robust_slice_noise_scale
from .projection import DOSE_PRESETS, frequency_split_projection
from .wiener3d import multiscale_wiener_3d


@dataclass
class W3DConfig:
    """Configuration matching Table I default parameters of the W3D IEEE TMI paper."""

    # Spacing-aware axial slab selection (auto: S=7 for <4 mm, S=3 for >=4 mm)
    slice_thickness_mm: float = 3.0
    offsets: tuple[int, ...] | None = None

    # Stage 1: Blind single-volume self-calibration
    max_slices_ac: int = 20
    n_z_probes: int = 4
    flow_ds: int = 2

    # Stages 3-4: Two-pass multi-scale 3D Collaborative Wiener
    alpha_fine: float = 1.5
    alpha_coarse: float = 1.5
    sigma_split: float = 3.0
    n_fine: int = 32
    n_coarse: int = 24
    r_same: int = 10
    r_nbr: int = 6
    lambda_ht: float = 2.7
    pass1_mode: str = "hard"

    # Stage 5: Structure-guided frequency-split residual projection (g_lo = 0 blocks blotch re-injection)
    g_lo: float = 0.0
    g_mid: float = 0.20
    g_edge: float = 0.25
    g_hi: float = 0.25
    sig_lo: float = 2.5
    sig_hi: float = 1.0
    struct_kappa: float = 0.9

    # Execution device ("auto", "cuda", "mps", or "cpu")
    device: str = "auto"

    @classmethod
    def from_preset(
        cls,
        dose_preset: str = "25%",
        slice_thickness_mm: float = 3.0,
        device: str = "auto",
        **kwargs: Any,
    ) -> "W3DConfig":
        """Create a paper-standard config for ``'25%'``, ``'10%'``, or ``'clean'`` dose presets."""
        key = dose_preset.strip().lower()
        if key not in DOSE_PRESETS:
            raise ValueError(f"Unknown dose_preset '{dose_preset}'. Choose from {list(DOSE_PRESETS)}.")
        g_mid, g_edge, g_hi = DOSE_PRESETS[key]
        return cls(
            slice_thickness_mm=slice_thickness_mm,
            g_mid=g_mid,
            g_edge=g_edge,
            g_hi=g_hi,
            device=device,
            **kwargs,
        )

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(self.device)

    def resolve_offsets(self) -> tuple[int, ...]:
        if self.offsets is not None:
            return tuple(int(z) for z in self.offsets)
        return axial_offsets_for_thickness(self.slice_thickness_mm)


@dataclass
class W3DResult:
    """Output bundle from denoising a single slice or target slab."""

    denoised_hu: np.ndarray
    clean_hu: np.ndarray
    input_hu: np.ndarray
    elapsed_sec: float
    calibration: Dict[str, Any]
    slice_scale: float
    used_offsets: list[int]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class W3DDenoiser:
    """Dataset-free W3D denoiser with per-volume blind self-calibration caching.

    Example
    -------
    >>> from w3d import W3DDenoiser, W3DConfig
    >>> denoiser = W3DDenoiser(W3DConfig.from_preset("10%", slice_thickness_mm=1.0))
    >>> res = denoiser.denoise_slice(volume_hu, slice_idx=5)
    >>> clean_hu, final_hu = res.clean_hu, res.denoised_hu
    """

    def __init__(self, config: W3DConfig | None = None) -> None:
        self.config = config or W3DConfig()
        self.device = self.config.resolve_device()
        self._cal: Dict[str, Any] | None = None
        self._cov: Dict[str, Any] | None = None
        self._scale_cache: Dict[int, float] = {}

    def calibrate(self, volume_hu: np.ndarray | Sequence[np.ndarray]) -> Dict[str, Any]:
        """Run Stage 1 blind self-calibration once on a 3D volume (or single 2D slice) in HU."""
        vol = np.asarray(volume_hu, dtype=np.float32)
        if vol.ndim == 2:
            vol = vol[None, :, :]
        t0 = time.perf_counter()
        self._cal = calibrate_volume_ldct(
            vol,
            max_slices_ac=self.config.max_slices_ac,
            n_z_probes=self.config.n_z_probes,
            flow_ds=self.config.flow_ds,
        )
        self._cov = prepare_cov_tables(self._cal["ac15"])
        self._scale_cache.clear()
        self._cal["calibration_sec"] = float(time.perf_counter() - t0)
        return self._cal

    def _slice_scale(self, vol: np.ndarray, idx: int) -> float:
        assert self._cal is not None
        if idx not in self._scale_cache:
            sc, _, _ = robust_slice_noise_scale(
                vol[idx], self._cal["ac15"], self._cal["var16"], min_patches=5
            )
            self._scale_cache[idx] = float(sc)
        return self._scale_cache[idx]

    @torch.no_grad()
    def denoise_slice(
        self,
        volume_hu: np.ndarray,
        slice_idx: int | None = None,
        g_mid: float | None = None,
        g_edge: float | None = None,
        g_hi: float | None = None,
        recalibrate: bool = False,
    ) -> W3DResult:
        """Denoise one target slice (with its local 3D slab) from ``volume_hu`` ``(S, H, W)`` or ``(H, W)``."""
        vol = np.asarray(volume_hu, dtype=np.float32)
        if vol.ndim == 2:
            vol = vol[None, :, :]
        n_slices = vol.shape[0]
        idx = n_slices // 2 if slice_idx is None else int(slice_idx)
        if not (0 <= idx < n_slices):
            raise IndexError(f"slice_idx {idx} out of range for volume with {n_slices} slices.")

        if recalibrate or self._cal is None or self._cov is None:
            self.calibrate(vol)
        assert self._cal is not None and self._cov is not None

        t0 = time.perf_counter()
        offs = self.config.resolve_offsets()
        valid_offs = tuple(dz for dz in offs if 0 <= idx + dz < n_slices)
        sl_dict = {dz: np.asarray(vol[idx + dz], dtype=np.float64) for dz in valid_offs}

        stk_np, used_off, c_idx, align_meta = align_stack_3d(
            sl_dict,
            offsets=valid_offs,
            flow_ds=self.config.flow_ds,
            interp_order=3,
        )
        scales = [self._slice_scale(vol, idx + dz) for dz in used_off]

        stk_t = torch.from_numpy(stk_np).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        clean_t, wiener_info = multiscale_wiener_3d(
            stk_t,
            center_idx=c_idx,
            offsets=used_off,
            scales=scales,
            cov_tables=self._cov,
            alpha_fine=self.config.alpha_fine,
            alpha_coarse=self.config.alpha_coarse,
            sigma_split=self.config.sigma_split,
            n_fine=self.config.n_fine,
            n_coarse=self.config.n_coarse,
            r_same=self.config.r_same,
            r_nbr=self.config.r_nbr,
            rho_fine=self._cal["rho_fine"],
            rho_coarse=self._cal["rho_coarse"],
            pass1_mode=self.config.pass1_mode,
            lambda_ht=self.config.lambda_ht,
        )

        gm = self.config.g_mid if g_mid is None else float(g_mid)
        gh = self.config.g_hi if g_hi is None else float(g_hi)
        if g_edge is not None:
            ge = float(g_edge)
        else:
            ge = 0.0 if (gm == 0.0 and gh == 0.0) else self.config.g_edge
        sig_z = float((max(scales[c_idx], 1e-4) ** 0.5) * self._cal["ref_sigma_hu"])
        out_t = frequency_split_projection(
            stk_t[c_idx],
            clean_t,
            g_lo=self.config.g_lo,
            g_mid=gm,
            g_hi=gh,
            g_edge=ge,
            sigma_hu=sig_z,
            sig_lo=self.config.sig_lo,
            sig_hi=self.config.sig_hi,
            struct_kappa=self.config.struct_kappa,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = float(time.perf_counter() - t0)

        return W3DResult(
            denoised_hu=out_t.cpu().numpy().astype(np.float32),
            clean_hu=clean_t.cpu().numpy().astype(np.float32),
            input_hu=vol[idx].copy(),
            elapsed_sec=elapsed,
            calibration=dict(self._cal),
            slice_scale=float(scales[c_idx]),
            used_offsets=list(used_off),
            diagnostics={**wiener_info, **align_meta, "sigma_hu": sig_z, "device": str(self.device)},
        )

    def denoise_volume(
        self,
        volume_hu: np.ndarray,
        slice_indices: Sequence[int] | None = None,
        progress_cb: Callable[[int, int, float], None] | None = None,
    ) -> np.ndarray:
        """Denoise all slices (or selected ``slice_indices``) of a 3D CT volume in HU."""
        vol = np.asarray(volume_hu, dtype=np.float32)
        single_2d = vol.ndim == 2
        if single_2d:
            vol = vol[None, :, :]

        self.calibrate(vol)
        indices = list(range(vol.shape[0])) if slice_indices is None else [int(i) for i in slice_indices]
        outputs = np.empty((len(indices), vol.shape[1], vol.shape[2]), dtype=np.float32)

        for k, idx in enumerate(indices):
            res = self.denoise_slice(vol, slice_idx=idx, recalibrate=False)
            outputs[k] = res.denoised_hu
            if progress_cb is not None:
                progress_cb(k + 1, len(indices), res.elapsed_sec)

        return outputs[0] if single_2d else outputs


def denoise_slice(
    volume_hu: np.ndarray,
    slice_idx: int | None = None,
    slice_thickness_mm: float = 3.0,
    dose_preset: str = "25%",
    g_mid: float | None = None,
    g_edge: float | None = None,
    g_hi: float | None = None,
    device: str = "auto",
) -> W3DResult:
    """Convenience one-call function to denoise one slice from a 3D slab or single 2D slice (HU)."""
    cfg = W3DConfig.from_preset(dose_preset=dose_preset, slice_thickness_mm=slice_thickness_mm, device=device)
    if g_mid is not None:
        cfg.g_mid = float(g_mid)
    if g_edge is not None:
        cfg.g_edge = float(g_edge)
    if g_hi is not None:
        cfg.g_hi = float(g_hi)
    return W3DDenoiser(cfg).denoise_slice(volume_hu, slice_idx=slice_idx)


def denoise_volume(
    volume_hu: np.ndarray,
    slice_thickness_mm: float = 3.0,
    dose_preset: str = "25%",
    g_mid: float | None = None,
    g_edge: float | None = None,
    g_hi: float | None = None,
    device: str = "auto",
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> np.ndarray:
    """Convenience one-call function to denoise an entire 3D LDCT volume (or single 2D slice) in HU."""
    cfg = W3DConfig.from_preset(dose_preset=dose_preset, slice_thickness_mm=slice_thickness_mm, device=device)
    if g_mid is not None:
        cfg.g_mid = float(g_mid)
    if g_edge is not None:
        cfg.g_edge = float(g_edge)
    if g_hi is not None:
        cfg.g_hi = float(g_hi)
    return W3DDenoiser(cfg).denoise_volume(volume_hu, progress_cb=progress_cb)
