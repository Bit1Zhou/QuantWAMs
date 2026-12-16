"""QuantWAMs FastWAM Real-Quant v2 release quantization package."""

from .recipe import (
    ALLOWED_W8_FRACTIONS,
    CALIBRATION_SAMPLES,
    NUM_INFERENCE_STEPS,
    REAL_PACKED_V4_FORMAT,
    RECIPE_NAME,
    SUPPORTED_TARGETS,
    WEIGHT_HIGH_FRACTION,
    QuantizationSummary,
    apply_quantwams,
    can_use_cpu_first_real_packed_load,
    default_hadamard_for_target,
    ensure_cpu_checkpoint_if_needed,
    finalize_cpu_first_real_packed_model,
)

__all__ = [
    "ALLOWED_W8_FRACTIONS",
    "CALIBRATION_SAMPLES",
    "NUM_INFERENCE_STEPS",
    "REAL_PACKED_V4_FORMAT",
    "RECIPE_NAME",
    "SUPPORTED_TARGETS",
    "WEIGHT_HIGH_FRACTION",
    "QuantizationSummary",
    "apply_quantwams",
    "can_use_cpu_first_real_packed_load",
    "default_hadamard_for_target",
    "ensure_cpu_checkpoint_if_needed",
    "finalize_cpu_first_real_packed_model",
]
