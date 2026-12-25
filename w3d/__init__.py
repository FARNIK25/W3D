"""W3D: Self-Calibrated Multi-Scale 3D Collaborative Wiener Filtering for Zero-Shot LDCT Denoising."""
from .alignment import align_stack_3d, axial_offsets_for_thickness, temporal_prepilot
from .calibration import calibrate_volume_ldct, prepare_cov_tables, robust_slice_noise_scale
from .io import CTVolume, ensure_hu, load_ct_input, save_ct_output, window_to_uint8
from .metrics import CLINICAL_WINDOWS, compute_radial_nps, evaluate_slice, find_nps_rois
from .pipeline import W3DConfig, W3DDenoiser, W3DResult, denoise_slice, denoise_volume
from .projection import DOSE_PRESETS, compute_structure_gate, frequency_split_projection
from .wiener3d import multiscale_wiener_3d

__version__ = "1.0.0"

__all__ = [
    "CLINICAL_WINDOWS",
    "CTVolume",
    "DOSE_PRESETS",
    "W3DConfig",
    "W3DDenoiser",
    "W3DResult",
    "__version__",
    "align_stack_3d",
    "axial_offsets_for_thickness",
    "calibrate_volume_ldct",
    "compute_radial_nps",
    "compute_structure_gate",
    "denoise_slice",
    "denoise_volume",
    "ensure_hu",
    "evaluate_slice",
    "find_nps_rois",
    "frequency_split_projection",
    "load_ct_input",
    "multiscale_wiener_3d",
    "prepare_cov_tables",
    "robust_slice_noise_scale",
    "save_ct_output",
    "temporal_prepilot",
    "window_to_uint8",
]
