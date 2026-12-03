"""Rule checks for a batch of generated captions (no LLM)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from validation.config import ValidationConfig
from validation.fast_validator import fast_validate


@dataclass
class CaptionValidation:
    """Outcome of the rule checks for one caption. ``ok=False`` = hard reject: regenerate it."""

    ok: bool
    reason: str = "ok"
    flags: List[str] = field(default_factory=list)


def check_generated_batch(items: Sequence[Tuple[str, str, str]], *, config: Optional[ValidationConfig] = None,
                          batch_pairs: Optional[Sequence[Tuple[str, str]]] = None,
                          batch_captions: Optional[Sequence[Optional[str]]] = None) -> List[CaptionValidation]:
    """Rule-check (question, answer, caption) items; the batch gives the context for the contamination check."""
    out: List[CaptionValidation] = []
    for i, (question, answer, caption) in enumerate(items):
        fast = fast_validate(question, answer, caption, config=config or ValidationConfig(), batch_pairs=batch_pairs,
                             batch_captions=batch_captions, self_index=i)
        reason = (fast.reasons[0] if fast.reasons else "rule_fail") if fast.is_fail else "ok"
        out.append(CaptionValidation(ok=not fast.is_fail, reason=reason, flags=fast.flags))
    return out
