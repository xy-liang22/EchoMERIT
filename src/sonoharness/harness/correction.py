"""Optional GT-free Tool Error Prediction & Correction Hook for VerificationHarness.

Provides a clean plugin boundary so external error-prediction / correction modules
(such as models developed in `ultrasound-verge`) can be toggled ON or OFF cleanly
during ablation studies (`none`, `m0`, `m2`, `m2_dist`, `vlm`, `hybrid_vlm`), without
coupling the SonoHarness core runtime to any specific correction model weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal, Protocol, runtime_checkable

FORBIDDEN_KEYS = frozenset({
    "ground_truth",
    "reference",
    "y_true",
    "target_value",
    "target_class",
    "clinical_reference",
    "oracle",
    "answer",
})

CorrectionAction = Literal["no_op", "flag_uncertain", "recommend_crosscheck", "adjust_value"]


@dataclass(frozen=True)
class CorrectionDecision:
    """Normalized, reference-free output returned by an optional tool correction hook."""

    action: CorrectionAction = "no_op"
    model_version: str = "none"
    predicted_error: float | None = None
    corrected_value: float | None = None
    corrected_probs: dict[str, float] | None = None
    corrected_class: str | None = None
    corrected_abnormal: bool | None = None
    error_risk: float | None = None
    ensemble_std: float | None = None
    fold_agreement: float | None = None
    suggested_tool: dict[str, Any] | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        for fname in ("predicted_error", "corrected_value", "error_risk", "ensemble_std", "fold_agreement"):
            val = getattr(self, fname)
            if val is not None and not isfinite(val):
                raise ValueError(f"{fname} must be finite")
        if self.corrected_probs is not None:
            for k, v in self.corrected_probs.items():
                if not isfinite(float(v)):
                    raise ValueError(f"corrected_probs[{k!r}] must be finite")
        if self.action == "adjust_value" and self.corrected_value is None and self.corrected_probs is None:
            raise ValueError("action='adjust_value' requires a finite corrected_value or corrected_probs")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}


def assert_gt_free_payload(obj: Any, path: str = "root") -> None:
    """Guard against accidental leakage of ground-truth keys into correction hooks."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_KEYS or "ground_truth" in kl:
                raise ValueError(f"Forbidden ground-truth key in correction hook payload: {path}.{k}")
            assert_gt_free_payload(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_gt_free_payload(item, f"{path}[{i}]")


@runtime_checkable
class ToolCorrectionHook(Protocol):
    """Protocol implemented by optional external tool-error prediction / correction models."""

    name: str

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> CorrectionDecision | None:
        ...


class NullCorrectionHook:
    """Default no-op correction hook (`without_correction` ablation mode)."""

    name = "none"

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> CorrectionDecision | None:
        return None
