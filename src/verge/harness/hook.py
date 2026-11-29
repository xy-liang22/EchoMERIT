"""SonoHarness v2 GT-Free Tool Correction Hook (`VergeCorrectionHook`).

Strictly implements the `sonoharness.v2.correction.ToolCorrectionHook` protocol
without modifying `ultrasound-a2`. When `sonoharness` is importable, real
`sonoharness.v2.correction.CorrectionDecision` instances are returned so
`isinstance(dec, CorrectionDecision)` holds inside `VerificationHarnessV2`.
When running standalone (e.g. unit tests without `ultrasound-a2` on `sys.path`),
a structurally identical frozen dataclass fallback is used.

Supports two execution modes:
1. Fast Precomputed Cache Mode (`cache_path` / `cache_records`): O(1) dictionary
   lookup (<0.01 ms) over Day-2/Day-3 OOF Train + Val JSONL predictions for
   SonoHarness SFT/GRPO and deterministic 66-task replay.
2. Live Neural Inference Mode (`live_predictor`): callback hook running a
   loaded neural/VLM corrector on unseen clips/studies.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# SonoHarness v2 Contract Binding (Real import if available, exact fallback else)
# ---------------------------------------------------------------------------
FORBIDDEN_KEYS: frozenset[str] = frozenset({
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
class _FallbackCorrectionDecision:
    """Structurally identical standalone mirror of `sonoharness.v2.correction.CorrectionDecision`."""

    action: CorrectionAction = "no_op"
    model_version: str = "none"
    predicted_error: float | None = None
    corrected_value: float | None = None
    suggested_tool: dict[str, Any] | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.predicted_error is not None and not math.isfinite(self.predicted_error):
            raise ValueError("predicted_error must be finite")
        if self.corrected_value is not None and not math.isfinite(self.corrected_value):
            raise ValueError("corrected_value must be finite")
        if self.action == "adjust_value" and self.corrected_value is None:
            raise ValueError("action='adjust_value' requires a finite corrected_value")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}


def _fallback_assert_gt_free_payload(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_KEYS or "ground_truth" in kl:
                raise ValueError(f"Forbidden ground-truth key in correction hook payload: {path}.{k}")
            _fallback_assert_gt_free_payload(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _fallback_assert_gt_free_payload(item, f"{path}[{i}]")


@runtime_checkable
class _FallbackToolCorrectionHook(Protocol):
    name: str

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> Any: ...


class _FallbackNullCorrectionHook:
    name = "none"

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> Any:
        return None


_CORRECTION_MODULE_PATHS = ("sonoharness.harness.correction", "sonoharness.v2.correction")
SONOHARNESS_AVAILABLE = False
for _mod_path in _CORRECTION_MODULE_PATHS:
    try:
        _cmod = __import__(_mod_path, fromlist=["CorrectionDecision", "NullCorrectionHook", "ToolCorrectionHook", "assert_gt_free_payload"])
        CorrectionDecision = _cmod.CorrectionDecision
        NullCorrectionHook = _cmod.NullCorrectionHook
        ToolCorrectionHook = _cmod.ToolCorrectionHook
        assert_gt_free_payload = _cmod.assert_gt_free_payload
        SONOHARNESS_AVAILABLE = True
        break
    except ImportError:
        continue

if not SONOHARNESS_AVAILABLE:
    CorrectionDecision = _FallbackCorrectionDecision  # type: ignore[misc,assignment]
    NullCorrectionHook = _FallbackNullCorrectionHook  # type: ignore[misc,assignment]
    ToolCorrectionHook = _FallbackToolCorrectionHook  # type: ignore[misc,assignment]
    assert_gt_free_payload = _fallback_assert_gt_free_payload


def _resolve_decision_cls() -> type:
    """Return real `CorrectionDecision` from loaded `sonoharness.harness` or `sonoharness.v2`."""
    for mod_name in _CORRECTION_MODULE_PATHS:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "CorrectionDecision"):
            return mod.CorrectionDecision
    return CorrectionDecision


def make_correction_decision(
    *,
    action: CorrectionAction = "no_op",
    model_version: str = "verge",
    predicted_error: float | None = None,
    corrected_value: float | None = None,
    suggested_tool: dict[str, Any] | None = None,
    reason: str = "",
) -> Any:
    """Construct a `CorrectionDecision` bound to the active SonoHarness runtime class."""
    cls = _resolve_decision_cls()
    return cls(
        action=action,
        model_version=model_version,
        predicted_error=predicted_error,
        corrected_value=corrected_value,
        suggested_tool=suggested_tool,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Catalog Mirror (Real `sonoharness.v2.catalog` when importable, exact mirror else)
# ---------------------------------------------------------------------------
_FALLBACK_UNSUPPORTED_CONCEPTS: dict[str, dict[str, Any]] = {
    "asd_pfo": {
        "name": "Atrial Septal Defect / Patent Foramen Ovale (ASD/PFO)",
        "patterns": [r"\batrial septal defect\b", r"\basd\b", r"\bpatent foramen ovale\b", r"\bpfo\b", r"\binteratrial septum\b", r"\bseptal aneurysm\b"],
        "reason": "No deployed vision expert covers atrial septal defects or interatrial shunt detection.",
    },
    "mvp": {
        "name": "Mitral Valve Prolapse (MVP)",
        "patterns": [r"\bmitral valve prolapse\b", r"\bmvp\b", r"\bprolapse of the mitral\b", r"\bmyxomatous mitral\b"],
        "reason": "No deployed vision expert covers mitral valve prolapse morphology.",
    },
    "pulmonic_valve": {
        "name": "Pulmonic Valve Disease / Leaflets",
        "patterns": [r"\bpulmonic valve\b", r"\bpulmonary valve\b", r"\bpulmonic regurgitation\b", r"\bpulmonary regurgitation\b", r"\bpulmonic stenosis\b"],
        "reason": "No deployed vision expert covers pulmonic valve morphology, stenosis, or regurgitation.",
    },
    "mass_thrombus": {
        "name": "Intracardiac Mass or Thrombus",
        "patterns": [r"\bthrombus\b", r"\bthrombi\b", r"\bintracardiac mass\b", r"\bcardiac mass\b", r"\bmasses or thrombi\b", r"\bvegetation\b"],
        "reason": "No deployed vision expert detects intracardiac masses, thrombi, or vegetations.",
    },
    "aortic_coarctation": {
        "name": "Aortic Coarctation",
        "patterns": [r"\bcoarctation\b"],
        "reason": "No deployed vision expert detects aortic arch coarctation.",
    },
    "paravalvular_leak": {
        "name": "Paravalvular Leak",
        "patterns": [r"\bparavalvular leak\b", r"\bperivalvular leak\b"],
        "reason": "No deployed vision expert detects prosthetic paravalvular leak.",
    },
}

_FALLBACK_CROSS_CHECK_MAP: dict[str, list[dict[str, Any]]] = {
    "EF": [
        {"model": "echoprime", "concepts": ["ejection_fraction"], "note": "Independent EchoPrime EF cross-check"},
        {"model": "panecho", "concepts": ["LVSystolicFunction"], "note": "Cross-check LV systolic function class"},
    ],
    "ejection_fraction": [
        {"model": "panecho", "concepts": ["EF"], "note": "Independent PanEcho EF cross-check"},
    ],
    "LASize": [
        {"model": "panecho", "concepts": ["LAVol", "LAIDs2D"], "note": "Check quantitative LAVol + demographics -> LAVI (mL/m2) or LAIDs2D"},
        {"model": "echoprime", "concepts": ["left_atrium_dilation"], "note": "Independent retrieval check for LA dilation"},
    ],
    "LAVol": [
        {"model": "panecho", "concepts": ["LASize", "LAIDs2D"], "note": "Cross-check qualitative LA size and linear LAIDs2D"},
    ],
    "LVWallThickness-increased-any": [
        {"model": "panecho", "concepts": ["IVSd", "LVPWd"], "note": "Cross-check quantitative wall thickness IVSd/LVPWd against ASE LVH cutoff"},
    ],
    "LVWallThickness-increased-modsev": [
        {"model": "panecho", "concepts": ["IVSd", "LVPWd", "LVWallThickness-increased-any"], "note": "Cross-check quantitative wall thickness IVSd/LVPWd"},
    ],
    "LVSystolicFunction": [
        {"model": "panecho", "concepts": ["EF"], "note": "Cross-check quantitative EF (%) via check_guideline(lvef)"},
        {"model": "echoprime", "concepts": ["ejection_fraction"], "note": "Independent EchoPrime EF cross-check"},
    ],
    "LVWallMotionAbnormalities": [
        {"model": "panecho", "concepts": ["EF", "LVSystolicFunction"], "note": "Cross-check global systolic function & EF"},
    ],
    "LVSize": [
        {"model": "panecho", "concepts": ["LVIDd", "LVEDV"], "note": "Cross-check quantitative LVIDd via check_guideline(lvidd)"},
    ],
    "LVIDd": [
        {"model": "panecho", "concepts": ["LVSize", "LVEDV"], "note": "Cross-check LV cavity dilation class and LVEDV"},
    ],
    "AVStenosis": [
        {"model": "panecho", "concepts": ["AVPkVel(m|s)"], "note": "Cross-check quantitative AV peak velocity via check_guideline(av_pk_vel)"},
        {"model": "echoprime", "concepts": ["aortic_stenosis"], "note": "Independent EchoPrime AS retrieval check"},
    ],
    "AVPkVel(m|s)": [
        {"model": "panecho", "concepts": ["AVStenosis"], "note": "Cross-check qualitative AV stenosis class"},
        {"model": "echoprime", "concepts": ["aortic_stenosis"], "note": "Independent EchoPrime AS retrieval check"},
    ],
    "RVSystolicFunction": [
        {"model": "panecho", "concepts": ["TAPSE", "RVSVel"], "note": "Cross-check quantitative TAPSE (<1.7cm) and RV S' (<9.5cm/s)"},
        {"model": "echoprime", "concepts": ["rv_systolic_function_depressed"], "note": "Independent EchoPrime RV dysfunction check"},
    ],
    "TAPSE": [
        {"model": "panecho", "concepts": ["RVSystolicFunction", "RVSVel"], "note": "Cross-check RV systolic function and RV S' velocity"},
    ],
    "RVSize": [
        {"model": "panecho", "concepts": ["RVIDd"], "note": "Cross-check quantitative RVIDd via check_guideline(rv_diam)"},
    ],
    "RASize": [
        {"model": "panecho", "concepts": ["RADimensionM-L(cm)"], "note": "Cross-check quantitative RA dimension via check_guideline(ra_length)"},
    ],
    "MVRegurgitation": [
        {"model": "echoprime", "concepts": ["mitral_regurgitation"], "note": "Independent EchoPrime MR check"},
    ],
    "TVRegurgitation": [
        {"model": "echoprime", "concepts": ["tricuspid_valve_regurgitation"], "note": "Independent EchoPrime TR check"},
    ],
    "AVRegurg": [
        {"model": "echoprime", "concepts": ["aortic_regurgitation"], "note": "Independent EchoPrime AR check"},
    ],
    "RVSP": [
        {"model": "panecho", "concepts": ["TVPkGrad", "RAP-8-or-higher"], "note": "Cross-check TR gradient and RAP >= 8 mmHg"},
        {"model": "echoprime", "concepts": ["pulmonary_artery_pressure_continuous"], "note": "Independent EchoPrime PASP estimate"},
    ],
    "TVPkGrad": [
        {"model": "panecho", "concepts": ["RVSP", "RAP-8-or-higher"], "note": "Cross-check estimated RVSP and RAP"},
    ],
    "AORoot": [
        {"model": "echoprime", "concepts": ["aortic_root_dilation"], "note": "Independent EchoPrime aortic root dilation check"},
    ],
}

# Canonical head types & multiclass specs (aligned 100% with sonoharness.v2.catalog)
HEAD_SPECS: dict[str, dict[str, Any]] = {
    # PanEcho regression (21)
    "EF": {"type": "regression", "unit": "%", "min_adjust": 0.5, "bounds": (5.0, 95.0)},
    "GLS": {"type": "regression", "unit": "%", "min_adjust": 0.4, "bounds": (-35.0, 0.0)},
    "LVEDV": {"type": "regression", "unit": "mL", "min_adjust": 2.0, "bounds": (20.0, 500.0)},
    "LVESV": {"type": "regression", "unit": "mL", "min_adjust": 1.5, "bounds": (5.0, 400.0)},
    "LVSV": {"type": "regression", "unit": "mL", "min_adjust": 1.5, "bounds": (10.0, 220.0)},
    "IVSd": {"type": "regression", "unit": "cm", "min_adjust": 0.03, "bounds": (0.3, 3.2)},
    "LVPWd": {"type": "regression", "unit": "cm", "min_adjust": 0.03, "bounds": (0.3, 3.2)},
    "LVIDs": {"type": "regression", "unit": "cm", "min_adjust": 0.05, "bounds": (1.0, 8.5)},
    "LVIDd": {"type": "regression", "unit": "cm", "min_adjust": 0.05, "bounds": (2.0, 9.5)},
    "LVOTDiam": {"type": "regression", "unit": "cm", "min_adjust": 0.03, "bounds": (1.0, 3.5)},
    "E|EAvg": {"type": "regression", "unit": "ratio", "min_adjust": 0.3, "bounds": (2.0, 45.0)},
    "RVSP": {"type": "regression", "unit": "mmHg", "min_adjust": 1.0, "bounds": (10.0, 130.0)},
    "RVIDd": {"type": "regression", "unit": "cm", "min_adjust": 0.05, "bounds": (1.5, 8.0)},
    "TAPSE": {"type": "regression", "unit": "cm", "min_adjust": 0.04, "bounds": (0.4, 4.2)},
    "RVSVel": {"type": "regression", "unit": "cm/s", "min_adjust": 0.3, "bounds": (2.0, 28.0)},
    "LAIDs2D": {"type": "regression", "unit": "cm", "min_adjust": 0.05, "bounds": (1.5, 8.5)},
    "LAVol": {"type": "regression", "unit": "mL", "min_adjust": 1.5, "bounds": (10.0, 350.0)},
    "RADimensionM-L(cm)": {"type": "regression", "unit": "cm", "min_adjust": 0.05, "bounds": (2.0, 9.5)},
    "AVPkVel(m|s)": {"type": "regression", "unit": "m/s", "min_adjust": 0.05, "bounds": (0.5, 7.0)},
    "TVPkGrad": {"type": "regression", "unit": "mmHg", "min_adjust": 1.0, "bounds": (2.0, 120.0)},
    "AORoot": {"type": "regression", "unit": "cm", "min_adjust": 0.04, "bounds": (1.8, 6.5)},
    # EchoPrime regression (2)
    "ejection_fraction": {"type": "regression", "unit": "%", "min_adjust": 0.5, "bounds": (5.0, 95.0)},
    "pulmonary_artery_pressure_continuous": {"type": "regression", "unit": "mmHg", "min_adjust": 1.0, "bounds": (10.0, 130.0)},
    # Spatial video EF regression (1)
    "direct_ef": {"type": "spatial_regression", "unit": "%", "min_adjust": 0.5, "bounds": (5.0, 95.0)},
    "direct_ef_video": {"type": "spatial_regression", "unit": "%", "min_adjust": 0.5, "bounds": (5.0, 95.0)},
    # Spatial segmentation / landmarks (2)
    "lv_mask": {"type": "spatial_qc"},
    "lv_segmentation": {"type": "spatial_qc"},
    "plax_landmarks": {"type": "spatial_qc"},
    # PanEcho binary (10)
    "pericardial-effusion": {"type": "binary"},
    "LVWallThickness-increased-any": {"type": "binary"},
    "LVWallThickness-increased-modsev": {"type": "binary"},
    "LVWallMotionAbnormalities": {"type": "binary"},
    "RVSystolicFunction": {"type": "binary"},
    "RASize": {"type": "binary"},
    "AVStructure": {"type": "binary"},
    "LVOT20mmHg": {"type": "binary"},
    "MVStenosis": {"type": "binary"},
    "RAP-8-or-higher": {"type": "binary"},
    # PanEcho multiclass (9)
    "LVSize": {"type": "multiclass", "classes": ["Mildly Increased", "Moderately|Severely Increased", "Normal"], "normal_index": 2},
    "LVSystolicFunction": {"type": "multiclass", "classes": ["Mildly Decreased", "Moderately|Severely Decreased", "Normal|Hyperdynamic"], "normal_index": 2},
    "LVDiastolicFunction": {"type": "multiclass", "classes": ["Mild|Indeterminate", "Moderate|Severe", "Normal"], "normal_index": 2},
    "RVSize": {"type": "multiclass", "classes": ["Mildly Increased", "Moderately|Severely Increased", "Normal"], "normal_index": 2},
    "LASize": {"type": "multiclass", "classes": ["Mildly Dilated", "Moderately|Severely Dilated", "Normal"], "normal_index": 2},
    "AVStenosis": {"type": "multiclass", "classes": ["Mild|Moderate", "None", "Severe"], "normal_index": 1},
    "AVRegurg": {"type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"], "normal_index": 2},
    "MVRegurgitation": {"type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"], "normal_index": 2},
    "TVRegurgitation": {"type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"], "normal_index": 2},
    # EchoPrime retrieval scores (19) -> treated as binary/probability scores in [0, 1]
    "rv_systolic_function_depressed": {"type": "binary"},
    "right_ventricle_dilation": {"type": "binary"},
    "left_atrium_dilation": {"type": "binary"},
    "right_atrium_dilation": {"type": "binary"},
    "mitral_annular_calcification": {"type": "binary"},
    "mitral_stenosis": {"type": "binary"},
    "mitral_regurgitation": {"type": "binary"},
    "aortic_stenosis": {"type": "binary"},
    "aortic_regurgitation": {"type": "binary"},
    "bicuspid_aov_morphology": {"type": "binary"},
    "tricuspid_stenosis": {"type": "binary"},
    "tricuspid_valve_regurgitation": {"type": "binary"},
    "pericardial_effusion": {"type": "binary"},
    "aortic_root_dilation": {"type": "binary"},
    "dilated_ivc": {"type": "binary"},
    "impella": {"type": "binary"},
    "pacemaker": {"type": "binary"},
    "mitraclip": {"type": "binary"},
    "tavr": {"type": "binary"},
}

_CATALOG_LOADED = False
for _cat_path in ("sonoharness.tools.catalog", "sonoharness.v2.catalog"):
    try:
        _cat_mod = __import__(_cat_path, fromlist=["CROSS_CHECK_MAP", "detect_unsupported_concepts"])
        CROSS_CHECK_MAP: dict[str, list[dict[str, Any]]] = {**_FALLBACK_CROSS_CHECK_MAP, **_cat_mod.CROSS_CHECK_MAP}
        detect_unsupported_concepts = _cat_mod.detect_unsupported_concepts
        _CATALOG_LOADED = True
        break
    except (ImportError, AttributeError):
        continue

if not _CATALOG_LOADED:
    CROSS_CHECK_MAP = dict(_FALLBACK_CROSS_CHECK_MAP)

    def detect_unsupported_concepts(text: str) -> list[dict[str, str]]:
        """Standalone mirror of `sonoharness.tools.catalog.detect_unsupported_concepts`."""
        low = (text or "").lower()
        hits = []
        for cid, spec in _FALLBACK_UNSUPPORTED_CONCEPTS.items():
            if any(re.search(pat, low, re.I) for pat in spec["patterns"]):
                hits.append({"concept_id": cid, "name": spec["name"], "reason": spec["reason"]})
        return hits


# ---------------------------------------------------------------------------
# Normalization & Safe Cache Utilities
# ---------------------------------------------------------------------------
_ACTOR_SAFE_PRED_FIELDS = (
    "study_key",
    "study_handle",
    "study_id",
    "clip_key",
    "video_id",
    "sample_id",
    "gran_level",
    "tool",
    "model",
    "source_model",
    "native_head",
    "head",
    "task",
    "task_id",
    "task_type",
    "predicted_error",
    "delta_y",
    "corrected_value",
    "corrected_probs",
    "class_probs",
    "predicted_class",
    "error_risk",
    "action_hint",
    "reason",
    "visual_diagnosis",
    "heatmap_entropy",
    "heatmap_dispersion",
    "proto_diff_score",
    "model_version",
)


def _norm_model_name(model: str | None) -> str:
    if not model:
        return ""
    m = str(model).strip().lower()
    if m.startswith("echoprime"):
        return "echoprime"
    if m.startswith("panecho"):
        return "panecho"
    if "dynamic" in m:
        return "echonet_dynamic"
    if "lvh" in m:
        return "echonet_lvh"
    return m


def _norm_head_name(head: str | None) -> str:
    if not head:
        return ""
    s = str(head).strip()
    if s in HEAD_SPECS:
        return s
    # Case-insensitive exact lookup
    low = s.lower()
    for canon in HEAD_SPECS:
        if canon.lower() == low:
            return canon
    aliases = {
        "direct_ef_video": "direct_ef",
        "lv_segmentation": "lv_mask",
        "av_pk_vel": "AVPkVel(m|s)",
        "e_e_prime": "E|EAvg",
        "ra_length": "RADimensionM-L(cm)",
    }
    return aliases.get(low, s)


def _extract_key_from_record(rec: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for field in ("study_key", "study_handle", "study_id", "clip_key", "video_id", "sample_id", "case_id"):
        val = rec.get(field)
        if val is not None and str(val).strip():
            sv = str(val).strip()
            if sv not in keys:
                keys.append(sv)
    return keys


def _extract_keys_from_evidence(evidence: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    prov = evidence.get("provenance") or {}
    for container in (prov, evidence):
        for field in ("study_id", "study_handle", "study_key", "video_id", "clip_key", "artifact_path", "sample_id"):
            val = container.get(field)
            if val is not None and str(val).strip():
                sv = str(val).strip()
                if field == "artifact_path":
                    sv = Path(sv).stem
                if sv not in keys:
                    keys.append(sv)
                # Deterministic heatmap_cache_v1 study_key alias: sha256(study_handle)[:16]
                if field in ("study_id", "study_handle") and len(sv) != 16:
                    hk = hashlib.sha256(sv.encode("utf-8")).hexdigest()[:16]
                    if hk not in keys:
                        keys.append(hk)
    return keys


def _sanitize_prediction_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep ONLY GT-free prediction attributes; never retain any ground-truth fields."""
    out: dict[str, Any] = {}
    for k in _ACTOR_SAFE_PRED_FIELDS:
        if k in raw and raw[k] is not None:
            out[k] = raw[k]
    return out


def export_actor_safe_cache(input_paths: str | Path | Iterable[str | Path], output_path: str | Path) -> int:
    """Strip all ground-truth columns from offline OOF/Val JSONL files for SonoHarness runtime."""
    paths = [Path(input_paths)] if isinstance(input_paths, (str, Path)) else [Path(p) for p in input_paths]
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_p.open("w", encoding="utf-8") as fout:
        for p in paths:
            for rec in _iter_records(p):
                clean = _sanitize_prediction_record(rec)
                assert_gt_free_payload(clean, f"cache[{count}]")
                fout.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
    return count


def _iter_records(path: Path) -> Iterable[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            yield from obj
        elif isinstance(obj, dict):
            rows = obj.get("predictions") or obj.get("items") or obj.get("records")
            if isinstance(rows, list):
                yield from rows
            else:
                yield obj
        return
    for line in text.splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# ---------------------------------------------------------------------------
# Action Policy Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VergeCorrectionPolicy:
    """Risk-gated decision policy covering all 66 SonoEchoBench tasks."""

    # Regression
    min_adjust_threshold: float | None = None  # If None, uses per-head scale in HEAD_SPECS
    abstain_threshold: float = 0.75
    # Binary probability calibration & safe 0<->1 flipping
    min_prob_adjust: float = 0.03
    flip_risk_threshold: float = 0.55
    flip_margin: float = 0.10
    # Multiclass severity
    multiclass_flip_confidence: float = 0.60
    multiclass_emit_corrected_abnormal_prob: bool = True
    # Spatial quality gating (EchoNet-LVH landmarks / EchoNet-Dynamic segmentation)
    spatial_entropy_threshold: float = 0.65
    spatial_dispersion_threshold: float = 0.65
    # Cross-check suggestions
    enable_crosscheck_recommendations: bool = True


# ---------------------------------------------------------------------------
# VergeCorrectionHook (Implements `sonoharness.v2.correction.ToolCorrectionHook`)
# ---------------------------------------------------------------------------
LivePredictorFn = Callable[[dict[str, Any], dict[str, dict[str, Any]], str], dict[str, Any] | None]


class VergeCorrectionHook:
    """Heatmap-driven VERGE correction hook for `sonoharness.v2.VerificationHarnessV2`."""

    def __init__(
        self,
        *,
        name: str = "verge_heatmap_corrector_v1",
        model_version: str | None = None,
        cache_path: str | Path | Iterable[str | Path] | None = None,
        cache_records: Iterable[dict[str, Any]] | None = None,
        live_predictor: LivePredictorFn | None = None,
        policy: VergeCorrectionPolicy | None = None,
        strict_gt_free_cache: bool = False,
    ):
        self.name = name
        self.model_version = model_version or name
        self.live_predictor = live_predictor
        self.policy = policy or VergeCorrectionPolicy()
        # O(1) lookup tables:
        #   typed:     (entity_key, norm_model, norm_head, task_type) -> sanitized record
        #   primary:   (entity_key, norm_model, norm_head)            -> sanitized record
        #   fallback:  (entity_key, norm_head)                        -> sanitized record
        self._typed_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._index: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._fallback_index: dict[tuple[str, str], dict[str, Any]] = {}
        self._record_count: int = 0
        self.stats: dict[str, int] = {
            "calls": 0,
            "cache_hits": 0,
            "live_hits": 0,
            "unsupported_no_op": 0,
            "adjust_value": 0,
            "recommend_crosscheck": 0,
            "flag_uncertain": 0,
            "no_op": 0,
        }

        if cache_path is not None:
            paths = [Path(cache_path)] if isinstance(cache_path, (str, Path)) else [Path(p) for p in cache_path]
            for p in paths:
                self._ingest_records(_iter_records(p), strict_gt_free=strict_gt_free_cache)
        if cache_records is not None:
            self._ingest_records(cache_records, strict_gt_free=strict_gt_free_cache)

    def _ingest_records(self, records: Iterable[dict[str, Any]], *, strict_gt_free: bool = False) -> None:
        gran_rank = {"single": 1, "subset": 2, "full_study": 3}
        for raw in records:
            if strict_gt_free:
                assert_gt_free_payload(raw, "cache_record")
            clean = _sanitize_prediction_record(raw)
            keys = _extract_key_from_record(clean)
            head = _norm_head_name(clean.get("native_head") or clean.get("head") or clean.get("task"))
            model = _norm_model_name(clean.get("model") or clean.get("source_model") or clean.get("tool"))
            if not keys or not head:
                continue
            self._record_count += 1
            new_rank = gran_rank.get(str(clean.get("gran_level") or "").lower(), 2)
            rec_ttype = str(clean.get("task_type") or "").strip().lower()
            for ek in keys:
                if rec_ttype:
                    k4 = (ek, model, head, rec_ttype)
                    prev4 = self._typed_index.get(k4)
                    prev4_rank = gran_rank.get(str(prev4.get("gran_level") or "").lower(), 2) if prev4 else -1
                    if prev4 is None or new_rank >= prev4_rank:
                        self._typed_index[k4] = clean
                k3 = (ek, model, head)
                prev = self._index.get(k3)
                prev_rank = gran_rank.get(str(prev.get("gran_level") or "").lower(), 2) if prev else -1
                if prev is None or new_rank >= prev_rank:
                    self._index[k3] = clean
                k2 = (ek, head)
                prev2 = self._fallback_index.get(k2)
                prev2_rank = gran_rank.get(str(prev2.get("gran_level") or "").lower(), 2) if prev2 else -1
                if prev2 is None or new_rank >= prev2_rank:
                    self._fallback_index[k2] = clean

    @property
    def cache_size(self) -> int:
        return self._record_count

    def lookup_cache(self, evidence: dict[str, Any], *, task_type: str | None = None) -> dict[str, Any] | None:
        """O(1) precomputed prediction lookup (<0.01 ms)."""
        if not self._index and not self._typed_index:
            return None
        head = _norm_head_name(evidence.get("native_head") or evidence.get("concept"))
        model = _norm_model_name(evidence.get("source_model"))
        tt = str(task_type or "").strip().lower()
        if tt == "spatial_regression":
            tt = "regression"
        for ek in _extract_keys_from_evidence(evidence):
            if tt:
                hit_t = self._typed_index.get((ek, model, head, tt))
                if hit_t is not None:
                    return hit_t
            hit = self._index.get((ek, model, head))
            if hit is not None:
                return hit
            hit2 = self._fallback_index.get((ek, head))
            if hit2 is not None:
                return hit2
        return None

    def _find_crosscheck(
        self,
        head: str,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Select first unacquired cross-check partner from `CROSS_CHECK_MAP` when study-scoped."""
        if not self.policy.enable_crosscheck_recommendations:
            return None
        has_study = bool((evidence.get("provenance") or {}).get("study_id"))
        if not has_study:
            return None
        candidates = CROSS_CHECK_MAP.get(head) or []
        if not candidates:
            return None
        acquired: set[str] = set()
        for rec in store.values():
            if rec.get("concept"):
                acquired.add(str(rec["concept"]))
            if rec.get("native_head"):
                acquired.add(str(rec["native_head"]))
        for cc in candidates:
            if not any(c in acquired for c in cc.get("concepts", [])):
                return {
                    "tool": "predict_echo",
                    "model": cc["model"],
                    "concepts": list(cc["concepts"]),
                    "note": cc.get("note", ""),
                }
        return None

    def _compose_reason(self, pred: dict[str, Any], default_msg: str) -> str:
        parts: list[str] = []
        base = str(pred.get("reason") or pred.get("visual_diagnosis") or "").strip()
        if base:
            parts.append(base)
        else:
            parts.append(default_msg)
        pdiff = _safe_float(pred.get("proto_diff_score"))
        if pdiff is not None and "proto_diff" not in " ".join(parts).lower():
            parts.append(f"proto_diff={pdiff:+.2f}")
        risk = _safe_float(pred.get("error_risk"))
        if risk is not None and "risk=" not in " ".join(parts).lower():
            parts.append(f"risk={risk:.2f}")
        return "; ".join(parts)[:280]

    def _record_decision(self, dec: Any) -> Any:
        self.stats[dec.action] = self.stats.get(dec.action, 0) + 1
        return dec

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> Any:
        """Inspect newly acquired GT-free evidence and emit a normalized `CorrectionDecision`."""
        self.stats["calls"] += 1

        # 1. Hard GT-isolation guard (ALWAYS enforced first)
        assert_gt_free_payload(evidence, "evidence")

        # 2. Unsupported `U_*` task safety guard -> ALWAYS `no_op` (100% abstention safety!)
        if detect_unsupported_concepts(question):
            self.stats["unsupported_no_op"] += 1
            return self._record_decision(
                make_correction_decision(action="no_op", model_version=self.model_version)
            )

        # 3. Resolve head & task type first so typed cache lookup disambiguates shared heads (e.g. AORoot reg vs bin)
        head = _norm_head_name(evidence.get("native_head") or evidence.get("concept"))
        spec = HEAD_SPECS.get(head, {})
        htype = spec.get("type")
        if htype is None:
            # Infer type cleanly from evidence payload shape if unknown head
            val = evidence.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                htype = "regression"
            elif isinstance(val, dict) and "probabilities" in val and len(val["probabilities"]) > 2:
                htype = "multiclass"
            elif isinstance(val, dict) and ("abnormal_prob" in val or "score" in val):
                htype = "binary"
            else:
                htype = "spatial_qc"

        pred = self.lookup_cache(evidence, task_type=htype)
        if pred is not None:
            self.stats["cache_hits"] += 1
        elif self.live_predictor is not None:
            live_out = self.live_predictor(evidence, store, question)
            if isinstance(live_out, dict):
                pred = _sanitize_prediction_record(live_out)
                self.stats["live_hits"] += 1

        # Spatial QC can also flag based on evidence provenance even if cache lacks an entry
        if pred is None:
            if htype == "spatial_qc":
                return self._record_decision(self._handle_spatial_qc(head, evidence, {}))
            return self._record_decision(
                make_correction_decision(action="no_op", model_version=self.model_version)
            )

        ver = str(pred.get("model_version") or self.model_version)

        # Explicit no_op hint
        if str(pred.get("action_hint") or "").strip().lower() == "no_op":
            return self._record_decision(make_correction_decision(action="no_op", model_version=ver))

        if htype in {"regression", "spatial_regression"}:
            return self._record_decision(self._handle_regression(head, spec, evidence, store, pred, ver))
        if htype == "binary":
            return self._record_decision(self._handle_binary(head, evidence, store, pred, ver))
        if htype == "multiclass":
            return self._record_decision(self._handle_multiclass(head, spec, evidence, store, pred, ver))
        if htype == "spatial_qc":
            return self._record_decision(self._handle_spatial_qc(head, evidence, pred, ver))

        return self._record_decision(make_correction_decision(action="no_op", model_version=ver))

    # --- Per-Task-Family Action Policies ---

    def _handle_regression(
        self,
        head: str,
        spec: dict[str, Any],
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        pred: dict[str, Any],
        ver: str,
    ) -> Any:
        raw_val = _safe_float(evidence.get("value"))
        if raw_val is None:
            return make_correction_decision(action="no_op", model_version=ver)

        pred_err = _safe_float(pred.get("predicted_error"))
        corr_val = _safe_float(pred.get("corrected_value"))
        delta_hint = _safe_float(pred.get("delta_y"))

        if corr_val is None:
            if delta_hint is not None:
                corr_val = raw_val + delta_hint
            elif pred_err is not None:
                # Convention: predicted_error = raw - true  =>  corrected = raw - predicted_error
                corr_val = raw_val - pred_err
        if corr_val is None or not math.isfinite(corr_val):
            return make_correction_decision(action="no_op", model_version=ver)

        bounds = spec.get("bounds")
        if bounds is not None:
            corr_val = _clamp(corr_val, float(bounds[0]), float(bounds[1]))

        delta_y = corr_val - raw_val
        if pred_err is None:
            pred_err = raw_val - corr_val

        error_risk = _safe_float(pred.get("error_risk"))
        if error_risk is None:
            error_risk = 0.0
        error_risk = _clamp(error_risk, 0.0, 1.0)

        min_adj = (
            float(self.policy.min_adjust_threshold)
            if self.policy.min_adjust_threshold is not None
            else float(spec.get("min_adjust", 0.05))
        )

        # High error risk -> abstain from blind edit; recommend cross-check or flag uncertain
        if error_risk >= self.policy.abstain_threshold or str(pred.get("action_hint") or "").lower() in {"flag_uncertain", "recommend_crosscheck"}:
            reason = self._compose_reason(pred, f"high predicted error risk on {head}")
            cc = self._find_crosscheck(head, evidence, store)
            if cc is not None and str(pred.get("action_hint") or "").lower() != "flag_uncertain":
                return make_correction_decision(
                    action="recommend_crosscheck",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    suggested_tool=cc,
                    reason=reason,
                )
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pred_err, 4),
                reason=reason,
            )

        if abs(delta_y) >= min_adj:
            reason = self._compose_reason(pred, f"heatmap-guided residual adjustment on {head} ({delta_y:+.3f})")
            return make_correction_decision(
                action="adjust_value",
                model_version=ver,
                predicted_error=round(pred_err, 4),
                corrected_value=round(corr_val, 4),
                reason=reason,
            )

        return make_correction_decision(action="no_op", model_version=ver)

    def _handle_binary(
        self,
        head: str,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        pred: dict[str, Any],
        ver: str,
    ) -> Any:
        val = evidence.get("value")
        p_raw: float | None = None
        if isinstance(val, dict):
            p_raw = _safe_float(val.get("abnormal_prob"))
            if p_raw is None:
                p_raw = _safe_float(val.get("score"))
        else:
            p_raw = _safe_float(val)
        if p_raw is None:
            return make_correction_decision(action="no_op", model_version=ver)
        p_raw = _clamp(p_raw, 0.0, 1.0)

        p_corr = _safe_float(pred.get("corrected_value"))
        if p_corr is None:
            cprobs = pred.get("corrected_probs") or pred.get("class_probs")
            if isinstance(cprobs, (list, tuple)) and len(cprobs) == 2:
                p_corr = _safe_float(cprobs[1])
            elif isinstance(cprobs, dict):
                for k in ("positive", "abnormal", "yes", "1", "true"):
                    if k in cprobs:
                        p_corr = _safe_float(cprobs[k])
                        break
        if p_corr is None:
            pe = _safe_float(pred.get("predicted_error"))
            if pe is not None:
                p_corr = p_raw - pe
        if p_corr is None:
            return make_correction_decision(action="no_op", model_version=ver)

        p_corr = _clamp(p_corr, 0.0, 1.0)
        pred_err = _safe_float(pred.get("predicted_error"))
        if pred_err is None:
            pred_err = p_raw - p_corr

        error_risk = _safe_float(pred.get("error_risk"))
        if error_risk is None:
            error_risk = abs(p_corr - p_raw)
        error_risk = _clamp(error_risk, 0.0, 1.0)

        crosses_flip = (p_raw >= 0.5) != (p_corr >= 0.5)
        margin = abs(p_corr - 0.5)

        if crosses_flip:
            # Strict risk + margin gate to prevent net-negative 0<->1 flips
            if error_risk >= self.policy.flip_risk_threshold and margin >= self.policy.flip_margin:
                direction = "0->1" if p_corr >= 0.5 else "1->0"
                reason = self._compose_reason(
                    pred,
                    f"risk-gated binary flip ({direction}) on {head}: p={p_raw:.3f}->{p_corr:.3f}",
                )
                return make_correction_decision(
                    action="adjust_value",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    corrected_value=round(p_corr, 4),
                    reason=reason,
                )
            # Marginal flip withheld -> cross-check or flag uncertain
            reason = self._compose_reason(
                pred,
                f"marginal binary flip withheld on {head} (p={p_raw:.3f}->{p_corr:.3f}, margin={margin:.2f})",
            )
            cc = self._find_crosscheck(head, evidence, store)
            if cc is not None:
                return make_correction_decision(
                    action="recommend_crosscheck",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    suggested_tool=cc,
                    reason=reason,
                )
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pred_err, 4),
                reason=reason,
            )

        # Same side of 0.5: high risk triggers cross-check/flag; moderate shift emits calibrated prob
        if error_risk >= self.policy.abstain_threshold:
            reason = self._compose_reason(pred, f"high uncertainty on binary {head} (p_corr={p_corr:.3f})")
            cc = self._find_crosscheck(head, evidence, store)
            if cc is not None:
                return make_correction_decision(
                    action="recommend_crosscheck",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    corrected_value=round(p_corr, 4),
                    suggested_tool=cc,
                    reason=reason,
                )
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pred_err, 4),
                corrected_value=round(p_corr, 4),
                reason=reason,
            )

        if abs(p_corr - p_raw) >= self.policy.min_prob_adjust:
            reason = self._compose_reason(pred, f"calibrated probability on {head}: p={p_raw:.3f}->{p_corr:.3f}")
            return make_correction_decision(
                action="adjust_value",
                model_version=ver,
                predicted_error=round(pred_err, 4),
                corrected_value=round(p_corr, 4),
                reason=reason,
            )

        return make_correction_decision(action="no_op", model_version=ver)

    def _handle_multiclass(
        self,
        head: str,
        spec: dict[str, Any],
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        pred: dict[str, Any],
        ver: str,
    ) -> Any:
        val = evidence.get("value")
        classes: list[str] = list(spec.get("classes") or [])
        norm_idx = int(spec.get("normal_index", len(classes) - 1)) if classes else -1

        raw_top_class = val.get("top_class") if isinstance(val, dict) else None
        raw_p_abn = _safe_float(val.get("abnormal_prob")) if isinstance(val, dict) else _safe_float(val)

        # Parse corrected class probabilities (dict or list)
        raw_cprobs = pred.get("corrected_probs") or pred.get("class_probs")
        prob_map: dict[str, float] = {}
        if isinstance(raw_cprobs, dict) and raw_cprobs:
            for k, v in raw_cprobs.items():
                fv = _safe_float(v)
                if fv is not None:
                    prob_map[str(k)] = max(0.0, fv)
        elif isinstance(raw_cprobs, (list, tuple)) and classes and len(raw_cprobs) == len(classes):
            # train_nn.py multiclass records emit canonical ordinal [normal/none, mild, mod-sev];
            # reorder cleanly into HEAD_SPECS native class order via norm_idx!
            if str(pred.get("task_type") or "").lower() == "multiclass" and len(classes) == 3 and 0 <= norm_idx < 3:
                non_norm = [c for i, c in enumerate(classes) if i != norm_idx]
                ordered_cls = [classes[norm_idx], non_norm[0], non_norm[1]]
                for c, v in zip(ordered_cls, raw_cprobs):
                    fv = _safe_float(v)
                    if fv is not None:
                        prob_map[c] = max(0.0, fv)
            else:
                for c, v in zip(classes, raw_cprobs):
                    fv = _safe_float(v)
                    if fv is not None:
                        prob_map[c] = max(0.0, fv)

        if prob_map:
            total = sum(prob_map.values())
            if total > 0:
                prob_map = {k: v / total for k, v in prob_map.items()}
            corr_top_class, corr_top_prob = max(prob_map.items(), key=lambda kv: kv[1])
            if classes and 0 <= norm_idx < len(classes) and classes[norm_idx] in prob_map:
                p_abn = _clamp(1.0 - prob_map[classes[norm_idx]], 0.0, 1.0)
            else:
                p_abn = _safe_float(pred.get("corrected_value"))
                p_abn = _clamp(p_abn, 0.0, 1.0) if p_abn is not None else None
        else:
            corr_top_class = pred.get("predicted_class")
            p_abn = _safe_float(pred.get("corrected_value"))
            if p_abn is not None:
                p_abn = _clamp(p_abn, 0.0, 1.0)
            corr_top_prob = _safe_float(pred.get("error_risk")) or 0.0

        error_risk = _safe_float(pred.get("error_risk"))
        error_risk = _clamp(error_risk, 0.0, 1.0) if error_risk is not None else 0.0
        pred_err = _safe_float(pred.get("predicted_error"))
        if pred_err is None and raw_p_abn is not None and p_abn is not None:
            pred_err = raw_p_abn - p_abn

        prob_str = ""
        if prob_map:
            ordered_items = [(c, prob_map[c]) for c in classes if c in prob_map] if classes else list(prob_map.items())
            prob_str = "probs=[" + ", ".join(f"{c}:{p:.2f}" for c, p in ordered_items) + "]"

        class_flipped = bool(corr_top_class and raw_top_class and str(corr_top_class) != str(raw_top_class))
        emit_scalar = (
            round(p_abn, 4)
            if (p_abn is not None and (isinstance(val, (int, float)) or self.policy.multiclass_emit_corrected_abnormal_prob))
            else None
        )

        # High-confidence multiclass flip -> recommend_crosscheck or flag_uncertain with 3-class probs in reason
        if class_flipped and corr_top_prob >= self.policy.multiclass_flip_confidence:
            base_msg = f"multiclass flip {raw_top_class}->{corr_top_class} ({prob_str})" if prob_str else f"multiclass flip {raw_top_class}->{corr_top_class}"
            reason = self._compose_reason(pred, base_msg)
            if prob_str and prob_str not in reason:
                reason = f"{reason}; {prob_str}"[:280]
            cc = self._find_crosscheck(head, evidence, store)
            if cc is not None:
                return make_correction_decision(
                    action="recommend_crosscheck",
                    model_version=ver,
                    predicted_error=round(pred_err, 4) if pred_err is not None else None,
                    corrected_value=emit_scalar,
                    suggested_tool=cc,
                    reason=reason,
                )
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pred_err, 4) if pred_err is not None else None,
                corrected_value=emit_scalar,
                reason=reason,
            )

        # High risk without flip -> cross-check or flag uncertain
        if error_risk >= self.policy.abstain_threshold:
            base_msg = f"high uncertainty on {head} ({prob_str})" if prob_str else f"high uncertainty on {head}"
            reason = self._compose_reason(pred, base_msg)
            if prob_str and prob_str not in reason:
                reason = f"{reason}; {prob_str}"[:280]
            cc = self._find_crosscheck(head, evidence, store)
            if cc is not None:
                return make_correction_decision(
                    action="recommend_crosscheck",
                    model_version=ver,
                    predicted_error=round(pred_err, 4) if pred_err is not None else None,
                    corrected_value=emit_scalar,
                    suggested_tool=cc,
                    reason=reason,
                )
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pred_err, 4) if pred_err is not None else None,
                corrected_value=emit_scalar,
                reason=reason,
            )

        # If evidence value itself is scalar (e.g. abnormal probability proxy) and shifted meaningfully
        if isinstance(val, (int, float)) and p_abn is not None and abs(p_abn - float(val)) >= self.policy.min_prob_adjust:
            reason = self._compose_reason(pred, f"calibrated abnormal_prob on {head} ({prob_str})")
            return make_correction_decision(
                action="adjust_value",
                model_version=ver,
                predicted_error=round(pred_err, 4) if pred_err is not None else None,
                corrected_value=round(p_abn, 4),
                reason=reason,
            )

        return make_correction_decision(action="no_op", model_version=ver)

    def _handle_spatial_qc(
        self,
        head: str,
        evidence: dict[str, Any],
        pred: dict[str, Any],
        ver: str | None = None,
    ) -> Any:
        ver = ver or self.model_version
        entropy = _safe_float(pred.get("heatmap_entropy"))
        dispersion = _safe_float(pred.get("heatmap_dispersion"))
        error_risk = _safe_float(pred.get("error_risk"))
        val = evidence.get("value") if isinstance(evidence.get("value"), dict) else {}
        prov = evidence.get("provenance") if isinstance(evidence.get("provenance"), dict) else {}

        triggers: list[str] = []
        if entropy is not None and entropy >= self.policy.spatial_entropy_threshold:
            triggers.append(f"heatmap_entropy={entropy:.2f}>={self.policy.spatial_entropy_threshold:.2f}")
        if dispersion is not None and dispersion >= self.policy.spatial_dispersion_threshold:
            triggers.append(f"heatmap_dispersion={dispersion:.2f}>={self.policy.spatial_dispersion_threshold:.2f}")
        if error_risk is not None and error_risk >= self.policy.abstain_threshold:
            triggers.append(f"error_risk={error_risk:.2f}>={self.policy.abstain_threshold:.2f}")
        if str(pred.get("action_hint") or "").lower() == "flag_uncertain":
            triggers.append("corrector flagged spatial uncertainty")
        # Built-in spatial geometry provenance checks (strictly GT-free!)
        if head == "plax_landmarks" and isinstance(val.get("valid_points"), int) and val["valid_points"] < 4:
            triggers.append(f"incomplete landmarks ({val['valid_points']}/4 valid)")
        if head in {"lv_mask", "lv_segmentation"} and prov.get("boundary_contact") is True:
            triggers.append("LV mask contacts frame boundary")

        if triggers:
            default_msg = f"spatial QC flagged {head}: " + ", ".join(triggers)
            reason = self._compose_reason(pred, default_msg)
            pe = _safe_float(pred.get("predicted_error"))
            return make_correction_decision(
                action="flag_uncertain",
                model_version=ver,
                predicted_error=round(pe, 4) if pe is not None else None,
                reason=reason,
            )

        return make_correction_decision(action="no_op", model_version=ver)
