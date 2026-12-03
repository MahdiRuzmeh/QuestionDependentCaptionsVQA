"""Caption validation: rule checks (during generation) and one LLM validation (``validate_captions``)."""

from validation.checks import _VALIDATION_FAIL_REASONS, caption_hard_reject_reason, caption_soft_flags
from validation.config import FAST_VALIDATOR_VERSION, ValidationConfig
from validation.details import rejection_detail
from validation.fast_validator import FastResult, FastVerdict, fast_validate
from validation.overlap import compute_overlap_ratio
from validation.rules import CaptionValidation, check_generated_batch

__all__ = ["FAST_VALIDATOR_VERSION", "ValidationConfig", "FastResult", "FastVerdict", "fast_validate", "compute_overlap_ratio",
           "CaptionValidation", "check_generated_batch", "caption_hard_reject_reason", "caption_soft_flags",
           "rejection_detail", "_VALIDATION_FAIL_REASONS"]
