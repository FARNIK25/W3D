"""CT volume and slice I/O utilities (DICOM, NIfTI, NumPy .npy/.npz, and HU display windowing)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import numpy as np


@dataclass
class CTVolume:
    """Standardized 3D CT volume container in Hounsfield Units (shape ``(S, H, W)``)."""

    volume_hu: np.ndarray
    slice_thickness_mm: float = 3.0
    reference_hu: np.ndarray | None = None
    default_slice: int | None = None
    default_window: tuple[float, float] = (-160.0, 240.0)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.volume_hu, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(f"Expected 2D (H, W) or 3D (S, H, W) CT array, got shape {arr.shape}.")
        self.volume_hu = arr
        if self.reference_hu is not None:
            ref = np.asarray(self.reference_hu, dtype=np.float32)
            if ref.ndim == 2:
                ref = ref[None, :, :]
            self.reference_hu = ref
        if self.default_slice is None:
            self.default_slice = self.volume_hu.shape[0] // 2

    @property
    def num_slices(self) -> int:
        return int(self.volume_hu.shape[0])


def ensure_hu(arr: np.ndarray, assume_unit_scale: bool | None = None) -> tuple[np.ndarray, bool]:
    """Convert CT array to Hounsfield Units if stored in standard ``[0, 1]`` Mayo normalization.

    Returns ``(arr_hu, was_converted)``. If ``assume_unit_scale`` is ``None`` (auto), arrays
    bounded within ``[-0.05, 1.25]`` with dynamic range ``<= 1.25`` are mapped via
    ``HU = x * 4096.0 - 1024.0``; otherwise values are treated as already in HU.
    """
    a = np.asarray(arr, dtype=np.float32)
    vmin, vmax = float(np.nanmin(a)), float(np.nanmax(a))
    if assume_unit_scale is None:
        is_unit = (vmin >= -0.05) and (vmax <= 1.25) and ((vmax - vmin) <= 1.25)
    else:
        is_unit = bool(assume_unit_scale)
    if is_unit:
        return (a * 4096.0 - 1024.0).astype(np.float32), True
    return a, False


def window_to_uint8(img_hu: np.ndarray, window: tuple[float, float] = (-160.0, 240.0)) -> np.ndarray:
    """Apply a clinical HU display window ``(lo, hi)`` and scale to ``uint8 [0, 255]``."""
    lo, hi = window
    norm = np.clip((np.asarray(img_hu, dtype=np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (norm * 255.0).round().astype(np.uint8)


def _read_dicom_slice(path: Path) -> tuple[np.ndarray, float, float]:
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("Reading DICOM files requires `pydicom` (`pip install pydicom`).") from exc

    ds = pydicom.dcmread(str(path))
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = ds.pixel_array.astype(np.float32) * slope + intercept
    ipp = getattr(ds, "ImagePositionPatient", None)
    z_pos = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else float(getattr(ds, "InstanceNumber", 0.0))
    thickness = float(getattr(ds, "SliceThickness", 3.0))
    return hu, z_pos, thickness


def _load_dicom_dir(folder: Path) -> CTVolume:
    dcm_files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and (p.suffix.lower() in (".dcm", ".ima", "") and not p.name.startswith("."))
    )
    slices = []
    for p in dcm_files:
        try:
            slices.append(_read_dicom_slice(p))
        except Exception:
            continue
    if not slices:
        raise ValueError(f"No readable DICOM slices found in {folder}.")

    slices.sort(key=lambda item: item[1])
    vol = np.stack([s[0] for s in slices], axis=0)
    z_positions = [s[1] for s in slices]
    if len(z_positions) >= 2:
        diffs = [abs(z_positions[i + 1] - z_positions[i]) for i in range(len(z_positions) - 1)]
        med_dz = float(np.median([d for d in diffs if d > 1e-3])) if any(d > 1e-3 for d in diffs) else slices[0][2]
        thickness = med_dz if med_dz > 0 else slices[0][2]
    else:
        thickness = slices[0][2]
    return CTVolume(
        volume_hu=vol,
        slice_thickness_mm=thickness,
        metadata={"source": str(folder), "format": "dicom_series"},
    )


def _load_nifti(path: Path) -> CTVolume:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("Reading NIfTI files requires `nibabel` (`pip install nibabel`).") from exc

    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    zooms = img.header.get_zooms()
    if data.ndim == 3:
        # Standard NIfTI stores (X, Y, Z) -> transpose to (Z, Y, X) for axial (S, H, W)
        vol = np.transpose(data, (2, 1, 0))
        thickness = float(zooms[2]) if len(zooms) >= 3 else 3.0
    elif data.ndim == 2:
        vol = data[None, :, :]
        thickness = 3.0
    else:
        raise ValueError(f"Unsupported NIfTI dimensions: {data.shape}")

    vol_hu, converted = ensure_hu(vol)
    return CTVolume(
        volume_hu=vol_hu,
        slice_thickness_mm=thickness,
        metadata={"source": str(path), "format": "nifti", "converted_from_unit": converted},
    )


def _load_npz(path: Path) -> CTVolume:
    z = np.load(str(path), allow_pickle=False)
    keys = list(z.keys())
    ld_key = next((k for k in ("ldct", "noisy", "input", "volume", "vol", "x", "arr_0") if k in z), keys[0])
    ref_key = next((k for k in ("ndct", "clean", "target", "ref", "reference") if k in z and k != ld_key), None)

    vol_hu, converted = ensure_hu(z[ld_key])
    ref_hu = None
    if ref_key is not None:
        ref_hu, _ = ensure_hu(z[ref_key], assume_unit_scale=converted)

    thickness = float(z["slice_thickness_mm"]) if "slice_thickness_mm" in z else 3.0
    default_slice = int(z["center_index"]) if "center_index" in z else vol_hu.shape[0] // 2
    if "window" in z:
        w = z["window"]
        default_window = (float(w[0]), float(w[1]))
    else:
        default_window = (-160.0, 240.0)

    meta: Dict[str, Any] = {"source": str(path), "format": "npz", "converted_from_unit": converted}
    for extra in ("name", "description", "dose_preset", "roi_box"):
        if extra in z:
            val = z[extra]
            meta[extra] = val.item() if getattr(val, "ndim", 1) == 0 else val.tolist()
    return CTVolume(
        volume_hu=vol_hu,
        slice_thickness_mm=thickness,
        reference_hu=ref_hu,
        default_slice=default_slice,
        default_window=default_window,
        metadata=meta,
    )


def load_ct_input(path: str | os.PathLike, slice_thickness_mm: float | None = None) -> CTVolume:
    """Load a CT volume or single slice from DICOM folder, ``.dcm``, ``.nii[.gz]``, ``.npz``, or ``.npy``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CT input path not found: {p}")

    if p.is_dir():
        ct = _load_dicom_dir(p)
    else:
        name_l = p.name.lower()
        if name_l.endswith(".nii") or name_l.endswith(".nii.gz"):
            ct = _load_nifti(p)
        elif name_l.endswith(".npz"):
            ct = _load_npz(p)
        elif name_l.endswith(".npy"):
            vol_hu, converted = ensure_hu(np.load(str(p)))
            ct = CTVolume(
                volume_hu=vol_hu,
                slice_thickness_mm=3.0,
                metadata={"source": str(p), "format": "npy", "converted_from_unit": converted},
            )
        elif name_l.endswith(".dcm") or name_l.endswith(".ima"):
            hu, _, thickness = _read_dicom_slice(p)
            ct = CTVolume(
                volume_hu=hu[None, :, :],
                slice_thickness_mm=thickness,
                metadata={"source": str(p), "format": "dicom_single"},
            )
        else:
            raise ValueError(
                f"Unsupported CT input '{p.name}'. Supported formats: DICOM folder, .dcm, .nii, .nii.gz, .npz, .npy."
            )

    if slice_thickness_mm is not None:
        ct.slice_thickness_mm = float(slice_thickness_mm)
    return ct


def save_ct_output(arr_hu: np.ndarray, output_path: str | os.PathLike) -> Path:
    """Save denoised CT array (HU) to ``.npy``, ``.npz``, or ``.nii.gz``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name_l = out.name.lower()
    data = np.asarray(arr_hu, dtype=np.float32)

    if name_l.endswith(".npy"):
        np.save(str(out), data)
    elif name_l.endswith(".npz"):
        np.savez_compressed(str(out), denoised_hu=data)
    elif name_l.endswith(".nii") or name_l.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("Saving NIfTI files requires `nibabel` (`pip install nibabel`).") from exc
        vol = np.transpose(data, (2, 1, 0)) if data.ndim == 3 else data
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(out))
    else:
        raise ValueError(f"Unsupported output extension for '{out.name}'. Use .npy, .npz, or .nii.gz.")
    return out
