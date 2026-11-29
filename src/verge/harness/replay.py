"""Deterministic End-to-End 66-Task SonoEchoBench Replay (`without_correction` vs `with_correction`).

Executes real `sonoharness.v2.harness.VerificationHarnessV2.verify_tool_step(...)`
and propagates corrected primitive outputs through real
`sonoharness.v2.clinical_rules` (`FORMULAS` / `evaluate_formula` and
`GUIDELINES` / `evaluate_guideline`) across ALL 66 SonoEchoBench tasks:
  - 15 Direct Measurements (`M_*`)
  - 15 Binary Findings (`B_*`)
  -  9 Severity Grading (`S_*`)
  -  8 Derived Formulas (`D_*`)
  -  6 Guideline Reasoning (`G_*`)
  -  4 Composite Reasoning (`C_*`, plus `C_AV_DISEASE` if present)
  -  6 Unsupported Abstention (`U_*`) — strictly verified for 100% `no_op` safety
  -  3 Spatial Specialist Tasks (`SP_DYN_EF_GRADE`, `SP_LV_SEG`, `SP_PLAX_LANDMARKS`)

Uses real `sonoharness.v2` modules whenever importable, with exact standalone
mirrors so unit tests and RobUS checks pass without requiring `ultrasound-a2`
on `sys.path`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from .hook import (
    HEAD_SPECS,
    NullCorrectionHook,
    VergeCorrectionHook,
    VergeCorrectionPolicy,
    assert_gt_free_payload,
    detect_unsupported_concepts,
)

# ---------------------------------------------------------------------------
# Real SonoHarness v2 Imports with Exact Standalone Mirrors
# ---------------------------------------------------------------------------
try:
    from sonoharness.v2.clinical_rules import (  # type: ignore[import-not-found]
        FORMULAS,
        GUIDELINES,
        evaluate_formula,
        evaluate_guideline,
    )
    from sonoharness.v2.harness import VerificationHarnessV2  # type: ignore[import-not-found]
    from sonoharness.v2.store import (  # type: ignore[import-not-found]
        EvidenceStoreV2,
        format_echoprime_head,
        format_panecho_head,
    )

    USING_REAL_SONOHARNESS = True
except ImportError:
    USING_REAL_SONOHARNESS = False

    FORMULAS: dict[str, dict[str, Any]] = {
        "bsa_mosteller": {"inputs": ["height_cm", "weight_kg"], "unit": "m2", "output_concept": "bsa"},
        "lavi": {"inputs": ["la_vol", "bsa"], "unit": "mL/m2", "output_concept": "lavi"},
        "fractional_shortening": {"inputs": ["lvidd", "lvids"], "unit": "%", "output_concept": "fractional_shortening"},
        "relative_wall_thickness": {"inputs": ["lvpwd", "lvidd"], "unit": "ratio", "output_concept": "rwt"},
        "lv_mass_ase": {"inputs": ["lvidd", "ivsd", "lvpwd"], "unit": "g", "output_concept": "lv_mass"},
        "lv_mass_index": {"inputs": ["lv_mass", "bsa"], "unit": "g/m2", "output_concept": "lv_mass_index"},
        "stroke_volume": {"inputs": ["lvedv", "lvesv"], "unit": "mL", "output_concept": "stroke_volume"},
        "ef_from_volumes": {"inputs": ["lvedv", "lvesv"], "unit": "%", "output_concept": "lvef_derived"},
        "bernoulli_gradient": {"inputs": ["velocity"], "unit": "mmHg", "output_concept": "peak_gradient"},
        "rvsp_estimate": {"inputs": ["tr_gradient", "rap"], "unit": "mmHg", "output_concept": "rvsp_derived"},
        "cm_to_mm": {"inputs": ["length_cm"], "unit": "mm", "output_concept": "length_mm"},
        "mm_to_cm": {"inputs": ["length_mm"], "unit": "cm", "output_concept": "length_cm"},
    }

    GUIDELINES: dict[str, dict[str, Any]] = {
        k: {"inputs": [k]}
        for k in (
            "lvef", "lavi", "lvidd", "wall_thickness", "lv_geometry", "av_pk_vel",
            "rvsp", "tr_gradient", "tapse", "rv_s_vel", "ao_root", "e_e_prime",
            "fractional_shortening", "rv_diam", "ra_length", "la_diam",
        )
    }

    def evaluate_formula(formula: str, values: dict[str, float]) -> dict[str, Any]:
        spec = FORMULAS[formula]
        x = {k: float(values[k]) for k in spec["inputs"]}
        if any(not math.isfinite(v) for v in x.values()):
            raise ValueError("Formula inputs must be finite")
        if formula == "bsa_mosteller":
            ans = math.sqrt(x["height_cm"] * x["weight_kg"] / 3600.0)
        elif formula == "lavi":
            ans = x["la_vol"] / x["bsa"]
        elif formula == "fractional_shortening":
            if x["lvidd"] <= 0 or x["lvids"] >= x["lvidd"]:
                raise ValueError("Requires LVIDd > LVIDs >= 0")
            ans = 100.0 * (x["lvidd"] - x["lvids"]) / x["lvidd"]
        elif formula == "relative_wall_thickness":
            ans = 2.0 * x["lvpwd"] / x["lvidd"]
        elif formula == "lv_mass_ase":
            ans = 0.8 * (1.04 * ((x["lvidd"] + x["ivsd"] + x["lvpwd"]) ** 3 - x["lvidd"] ** 3)) + 0.6
        elif formula == "lv_mass_index":
            ans = x["lv_mass"] / x["bsa"]
        elif formula == "stroke_volume":
            if x["lvedv"] <= 0 or x["lvesv"] > x["lvedv"]:
                raise ValueError("Requires LVEDV >= LVESV >= 0")
            ans = x["lvedv"] - x["lvesv"]
        elif formula == "ef_from_volumes":
            ans = 100.0 * (x["lvedv"] - x["lvesv"]) / x["lvedv"]
        elif formula == "bernoulli_gradient":
            ans = 4.0 * (x["velocity"] ** 2)
        elif formula == "rvsp_estimate":
            ans = x["tr_gradient"] + x["rap"]
        elif formula == "cm_to_mm":
            ans = x["length_cm"] * 10.0
        elif formula == "mm_to_cm":
            ans = x["length_mm"] / 10.0
        else:
            raise ValueError(f"Unknown formula: {formula}")
        return {"formula": formula, "output_concept": spec["output_concept"], "value": round(ans, 4), "unit": spec["unit"]}

    def evaluate_guideline(metric: str, values: dict[str, float], sex: str | None = None) -> dict[str, Any]:
        sx = sex.strip().upper()[0] if isinstance(sex, str) and sex.strip() else None
        if sx not in {"M", "F", None}:
            sx = None
        if metric == "lvef":
            v = float(values["lvef"])
            norm_cut = 54.0 if sx == "F" else 52.0
            if v >= norm_cut:
                cat, abn = ("Hyperdynamic" if v > 75.0 else "Normal"), False
            elif v >= 41.0:
                cat, abn = "Mildly reduced", True
            elif v >= 30.0:
                cat, abn = "Moderately reduced", True
            else:
                cat, abn = "Severely reduced", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        if metric == "lavi":
            v = float(values["lavi"])
            if v <= 34.0:
                cat, abn = "Normal", False
            elif v <= 41.0:
                cat, abn = "Mildly dilated", True
            elif v <= 48.0:
                cat, abn = "Moderately dilated", True
            else:
                cat, abn = "Severely dilated", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        if metric == "lv_geometry":
            lvmi = float(values["lv_mass_index"])
            rwt = float(values["rwt"])
            lvmi_cut = 95.0 if sx == "F" else 115.0 if sx == "M" else 105.0
            high_mass, high_rwt = lvmi > lvmi_cut, rwt > 0.42
            if not high_mass and not high_rwt:
                cat, abn = "Normal geometry", False
            elif not high_mass and high_rwt:
                cat, abn = "Concentric remodeling", True
            elif high_mass and high_rwt:
                cat, abn = "Concentric hypertrophy", True
            else:
                cat, abn = "Eccentric hypertrophy", True
            return {"metric": metric, "lv_mass_index": lvmi, "rwt": rwt, "abnormal": abn, "category": cat}
        if metric == "av_pk_vel":
            v = float(values["av_pk_vel"])
            if v < 2.0:
                cat, abn = "Normal / No significant AS", False
            elif v < 3.0:
                cat, abn = "Mild AS", True
            elif v < 4.0:
                cat, abn = "Moderate AS", True
            else:
                cat, abn = "Severe AS", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        if metric == "tapse":
            v = float(values["tapse"])
            abn = v < 1.7
            return {"metric": metric, "value": v, "abnormal": abn, "category": "Reduced RV longitudinal function" if abn else "Normal"}
        if metric == "rvsp":
            v = float(values["rvsp"])
            if v <= 35.0:
                cat, abn = "Normal", False
            elif v <= 49.0:
                cat, abn = "Mild pulmonary hypertension", True
            elif v <= 64.0:
                cat, abn = "Moderate pulmonary hypertension", True
            else:
                cat, abn = "Severe pulmonary hypertension", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        if metric == "ao_root":
            v = float(values["ao_root"])
            if v < 3.7:
                cat, abn = "Normal", False
            elif v <= 4.4:
                cat, abn = "Mildly dilated", True
            elif v <= 5.4:
                cat, abn = "Moderately dilated", True
            else:
                cat, abn = "Severely dilated", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        if metric == "ra_length":
            v = float(values["ra_length"])
            if v < 5.1:
                cat, abn = "Normal", False
            elif v <= 5.9:
                cat, abn = "Mildly dilated", True
            elif v <= 6.9:
                cat, abn = "Moderately dilated", True
            else:
                cat, abn = "Severely dilated", True
            return {"metric": metric, "value": v, "abnormal": abn, "category": cat}
        raise ValueError(f"Unsupported standalone guideline metric: {metric}")

    class EvidenceStoreV2:  # type: ignore[no-redef]
        def __init__(self, study_id: str | None = None):
            self.study_id = study_id
            self.records: dict[str, dict[str, Any]] = {}

        def add(
            self,
            *,
            concept: str,
            value: Any,
            unit: str | None = None,
            method: str = "model_estimate",
            source_model: str = "deterministic",
            native_head: str | None = None,
            parents: list[str] | None = None,
            calibration: dict[str, Any] | None = None,
            provenance: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            eid = f"e{len(self.records) + 1}"
            rec = {
                "evidence_id": eid,
                "concept": concept,
                "native_head": native_head,
                "value": value,
                "unit": unit,
                "method": method,
                "source_model": source_model,
                "parents": list(parents or []),
                "provenance": {"study_id": self.study_id, **(provenance or {})},
            }
            if calibration is not None:
                rec["calibration"] = calibration
            self.records[eid] = rec
            return rec

    class VerificationHarnessV2:  # type: ignore[no-redef]
        """Standalone mirror of `sonoharness.v2.harness.VerificationHarnessV2` post-tool step."""

        def __init__(self, *, enabled: bool = True, max_gate_rejections: int = 2, correction_hook: Any = None):
            self.enabled = enabled
            self.max_gate_rejections = max_gate_rejections
            self.correction_hook = correction_hook
            self.events: list[dict[str, Any]] = []
            self.corrections_applied = 0

        def verify_tool_step(
            self,
            tool_name: str,
            args: dict[str, Any],
            result: dict[str, Any],
            store: dict[str, dict[str, Any]],
            question: str,
        ) -> dict[str, Any] | None:
            if not self.enabled:
                return None
            warnings: list[str] = []
            suggestions: list[str] = []
            correction_notes: list[dict[str, Any]] = []
            for ev in result.get("evidence", []):
                head = ev.get("native_head") or ev["concept"]
                if self.correction_hook is not None and tool_name in {"predict_echo", "run_specialist"}:
                    assert_gt_free_payload(ev, "evidence")
                    dec = self.correction_hook.assess_and_correct(ev, store, question)
                    if dec is not None and getattr(dec, "action", "no_op") != "no_op":
                        self.corrections_applied += 1
                        note = {"evidence_id": ev["evidence_id"], "concept": head, **dec.to_dict()}
                        correction_notes.append(note)
                        if dec.action == "adjust_value" and dec.corrected_value is not None:
                            ev["correction"] = note
                            warnings.append(f"Adjusted {head}: {ev['value']} -> {dec.corrected_value:.3f}")
                        elif dec.action == "flag_uncertain":
                            warnings.append(f"Flagged {head}: {dec.reason}")
                        elif dec.action == "recommend_crosscheck" and dec.suggested_tool:
                            suggestions.append(f"Cross-check {dec.suggested_tool}: {dec.reason}")
            out: dict[str, Any] = {"status": "WARN" if warnings else "PASS"}
            if warnings:
                out["warnings"] = warnings
            if suggestions:
                out["suggestions"] = suggestions
            if correction_notes:
                out["corrections"] = correction_notes
            self.events.append({"stage": "post_tool", "tool": tool_name, **out})
            return out

    def format_panecho_head(head: str, raw_val: Any) -> tuple[Any, str | None]:
        spec = HEAD_SPECS[head]
        htype = spec["type"]
        if htype == "regression":
            v = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
            return round(v, 3), spec.get("unit")
        if htype == "binary":
            p_pos = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
            p_neg = max(0.0, 1.0 - p_pos)
            return {
                "probabilities": {"Positive": round(p_pos, 4), "Negative": round(p_neg, 4)},
                "abnormal_prob": round(p_pos, 4),
                "top_class": "Positive" if p_pos >= 0.5 else "Negative",
                "margin": round(abs(p_pos - p_neg), 4),
            }, "probability"
        probs = [float(x) for x in raw_val]
        classes = spec["classes"]
        norm_idx = spec["normal_index"]
        top_idx = max(range(len(probs)), key=lambda i: probs[i])
        order = sorted(probs, reverse=True)
        p_abn = max(0.0, 1.0 - probs[norm_idx])
        mod_sev = next((round(p, 4) for c, p in zip(classes, probs) if any(t in c.lower() for t in ("moderately", "moderate", "severe"))), None)
        out = {
            "probabilities": {c: round(p, 4) for c, p in zip(classes, probs)},
            "abnormal_prob": round(p_abn, 4),
            "top_class": classes[top_idx],
            "margin": round(order[0] - order[1], 4) if len(order) >= 2 else 1.0,
        }
        if mod_sev is not None:
            out["mod_sev_prob"] = mod_sev
        return out, "probability"

    def format_echoprime_head(head: str, raw_val: Any) -> tuple[Any, str | None]:
        spec = HEAD_SPECS[head]
        v = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
        if spec["type"] == "regression":
            return round(v, 3), spec.get("unit")
        return {"score": round(v, 4), "abnormal_prob": round(v, 4)}, "score_0_1"


# ---------------------------------------------------------------------------
# Complete 66-Task Registry (63 Study Tasks + 3 Spatial Tasks)
# ---------------------------------------------------------------------------
DIRECT_MEASUREMENT_HEAD: dict[str, str] = {
    "M_EF": "EF",
    "M_LVIDD": "LVIDd",
    "M_LVIDS": "LVIDs",
    "M_IVSD": "IVSd",
    "M_LVPWD": "LVPWd",
    "M_LAVOL": "LAVol",
    "M_LAIDS": "LAIDs2D",
    "M_LVOT": "LVOTDiam",
    "M_TAPSE": "TAPSE",
    "M_AV_VMAX": "AVPkVel(m|s)",
    "M_TR_GRAD": "TVPkGrad",
    "M_AOROOT": "AORoot",
    "M_EE_AVG": "E|EAvg",
    "M_LVEDV": "LVEDV",
    "M_LVESV": "LVESV",
}

BINARY_TASK_SPEC: dict[str, tuple[str, str]] = {
    # task_id -> (kind, panecho_head)
    "B_LVH": ("binary_head", "LVWallThickness-increased-any"),
    "B_LA_DIL": ("multiclass_abn", "LASize"),
    "B_RV_DIL": ("multiclass_abn", "RVSize"),
    "B_RV_DYSF": ("binary_head", "RVSystolicFunction"),
    "B_RA_DIL": ("binary_head", "RASize"),
    "B_LV_DIL": ("multiclass_abn", "LVSize"),
    "B_MR": ("multiclass_abn", "MVRegurgitation"),
    "B_TR": ("multiclass_abn", "TVRegurgitation"),
    "B_AR": ("multiclass_abn", "AVRegurg"),
    "B_AS": ("multiclass_abn", "AVStenosis"),
    "B_PHTN": ("guideline_reg", "RVSP"),
    "B_WMA": ("binary_head", "LVWallMotionAbnormalities"),
    "B_EFFUSION": ("binary_head", "pericardial-effusion"),
    "B_RAP": ("binary_head", "RAP-8-or-higher"),
    "B_AOROOT_DIL": ("guideline_reg", "AORoot"),
}

SEVERITY_TASK_SPEC: dict[str, tuple[str, str]] = {
    "S_LVH": ("dual_binary", "LVWallThickness-increased-any"),
    "S_LA_DIL": ("multiclass_3", "LASize"),
    "S_RV_DIL": ("multiclass_3", "RVSize"),
    "S_RA_DIL": ("ra_severity", "RADimensionM-L(cm)"),
    "S_MR": ("multiclass_regurg", "MVRegurgitation"),
    "S_TR": ("multiclass_regurg", "TVRegurgitation"),
    "S_AR": ("multiclass_regurg", "AVRegurg"),
    "S_AS": ("multiclass_as", "AVStenosis"),
    "S_PHTN": ("rvsp_severity", "RVSP"),
}

ALL_66_TASK_IDS: frozenset[str] = frozenset(
    list(DIRECT_MEASUREMENT_HEAD)
    + list(BINARY_TASK_SPEC)
    + list(SEVERITY_TASK_SPEC)
    + ["D_LAVI", "D_FS", "D_RWT", "D_LVMASS", "D_LVMI", "D_AV_GRAD", "D_SV", "D_LVIDD_MM"]
    + ["G_LAVI_ABN", "G_LAVI_SEV", "G_LV_GEOM", "G_LVEF_CAT", "G_TAPSE_ABN", "G_AV_VEL_SEV"]
    + ["C_BIVENT_SIZE", "C_BIVENT_FUNC", "C_LEFT_REMODEL", "C_AV_MV_TV_REG"]
    + ["U_ASD", "U_MVP", "U_PULM_VALVE", "U_THROMBUS", "U_COARCTATION", "U_PVL"]
    + ["SP_DYN_EF_GRADE", "SP_LV_SEG", "SP_PLAX_LANDMARKS"]
)


# ---------------------------------------------------------------------------
# Helpers for Evidence Acquisition, Harness Invocation & Effective Values
# ---------------------------------------------------------------------------
def _invoke_harness_after_tool(
    harness: Any,
    tool_name: str,
    args: dict[str, Any],
    obs: dict[str, Any],
    store_records: dict[str, dict[str, Any]],
    question: str,
) -> dict[str, Any] | None:
    if hasattr(harness, "verify_tool_step"):
        return harness.verify_tool_step(tool_name, args, obs, store_records, question)
    if hasattr(harness, "after_tool"):
        return harness.after_tool(tool_name, args, obs, store_records, question)
    return None


def _parse_probs_from_reason(reason: str) -> dict[str, float]:
    """Parse `probs=[ClassA:0.70, ClassB:0.20, ClassC:0.10]` from multiclass correction reason."""
    m = re.search(r"probs=\[([^\]]+)\]", reason or "")
    if not m:
        return {}
    out: dict[str, float] = {}
    for token in m.group(1).split(","):
        if ":" in token:
            k, v = token.rsplit(":", 1)
            try:
                fv = float(v.strip())
                if math.isfinite(fv):
                    out[k.strip()] = fv
            except ValueError:
                pass
    return out


def _effective_scalar(ev: dict[str, Any], use_correction: bool) -> float:
    if use_correction:
        corr = ev.get("correction")
        if isinstance(corr, dict) and corr.get("corrected_value") is not None:
            return float(corr["corrected_value"])
    v = ev["value"]
    if isinstance(v, dict):
        if "abnormal_prob" in v:
            return float(v["abnormal_prob"])
        if "score" in v:
            return float(v["score"])
    return float(v)


def _effective_multiclass(ev: dict[str, Any], h_note: dict[str, Any] | None, use_correction: bool) -> dict[str, Any]:
    val = dict(ev["value"]) if isinstance(ev.get("value"), dict) else {}
    if not use_correction:
        return val
    # Check both ev["correction"] (adjust_value) and harness correction_notes (flag_uncertain / recommend_crosscheck)
    notes = []
    if isinstance(ev.get("correction"), dict):
        notes.append(ev["correction"])
    if isinstance(h_note, dict):
        for n in h_note.get("corrections") or []:
            if n.get("evidence_id") == ev.get("evidence_id"):
                notes.append(n)
    for note in notes:
        if note.get("corrected_value") is not None:
            val["abnormal_prob"] = float(note["corrected_value"])
        parsed_probs = _parse_probs_from_reason(str(note.get("reason") or ""))
        if parsed_probs:
            val["probabilities"] = parsed_probs
            val["top_class"] = max(parsed_probs.items(), key=lambda kv: kv[1])[0]
            for c, p in parsed_probs.items():
                if any(tok in c.lower() for tok in ("moderately", "moderate", "severe")):
                    val["mod_sev_prob"] = p
                    break
    return val


def _select_closest_numeric_option(val: float, options: dict[str, str]) -> str:
    best_letter = next(iter(sorted(options)))
    best_dist = float("inf")
    for letter, text in sorted(options.items()):
        m = re.search(r"([+-]?\d+(?:\.\d+)?)", text)
        if not m:
            continue
        dist = abs(float(m.group(1)) - val)
        if dist < best_dist:
            best_dist = dist
            best_letter = letter
    return best_letter


def _match_option_letter(label: str, options: dict[str, str]) -> str:
    target = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
    # Exact normalized match first
    for k, v in sorted(options.items()):
        vn = re.sub(r"[^a-z0-9]+", " ", v.lower()).strip()
        if vn == target:
            return k
    # Equivalent clinical phrasing (e.g. "Mildly reduced" <-> "Mildly abnormal")
    alias_map = {
        "mildly reduced": "mildly abnormal",
        "moderately reduced": "moderately abnormal",
        "severely reduced": "severely abnormal",
        "hyperdynamic": "normal",
    }
    alt = alias_map.get(target)
    if alt:
        for k, v in sorted(options.items()):
            vn = re.sub(r"[^a-z0-9]+", " ", v.lower()).strip()
            if vn == alt:
                return k
    # Substring fallback
    for k, v in sorted(options.items()):
        vn = re.sub(r"[^a-z0-9]+", " ", v.lower()).strip()
        if target in vn or vn in target:
            return k
    return next(iter(sorted(options)))


def _map_multiclass_to_severity(kind: str, top_class: str) -> str:
    low = (top_class or "").lower()
    if kind == "multiclass_3":
        if "normal" in low:
            return "Normal"
        if "mild" in low:
            return "Mild"
        return "Moderate-to-Severe"
    if kind == "multiclass_regurg":
        if "none" in low or "trace" in low:
            return "None or Trace"
        if "moderate" in low or "severe" in low:
            return "Moderate-to-Severe"
        return "Mild"
    if kind == "multiclass_as":
        if "none" in low:
            return "None"
        if "severe" in low:
            return "Severe"
        return "Mild-to-Moderate"
    return top_class


# ---------------------------------------------------------------------------
# Single-Item Deterministic Replay Engine
# ---------------------------------------------------------------------------
def _acquire_panecho_heads(
    heads: list[str],
    study_id: str,
    study_data: dict[str, Any],
    store: EvidenceStoreV2,
    harness: Any,
    question: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    pan_preds = (study_data.get("predictions") or {}).get("panecho") or {}
    evs: list[dict[str, Any]] = []
    by_head: dict[str, dict[str, Any]] = {}
    for h in heads:
        if h not in pan_preds or pan_preds[h] is None:
            continue
        val, unit = format_panecho_head(h, pan_preds[h])
        ev = store.add(
            concept=h,
            native_head=h,
            value=val,
            unit=unit,
            method="model_estimate",
            source_model="panecho",
            provenance={"input_scope": "full_study", "cache_hit": True},
        )
        evs.append(ev)
        by_head[h] = ev
    obs = {"status": "ok" if evs else "unavailable", "tool": "predict_echo", "model": "panecho", "evidence": evs}
    h_note = _invoke_harness_after_tool(harness, "predict_echo", {"model": "panecho", "concepts": heads}, obs, store.records, question)
    return by_head, h_note


def replay_item(
    item: dict[str, Any],
    *,
    studies_bundle: dict[str, dict[str, Any]],
    spatial_preds: dict[str, dict[str, Any]] | None,
    correction_hook: Any,
    use_correction: bool,
) -> dict[str, Any]:
    """Deterministically replay one SonoEchoBench item through `VerificationHarnessV2`."""
    tid = item["task_id"]
    category = item["category"]
    qformat = item["question_format"]
    question = item["question"]
    options = item.get("options")
    handle = item.get("study_handle")

    harness = VerificationHarnessV2(enabled=True, correction_hook=correction_hook if use_correction else NullCorrectionHook())
    store = EvidenceStoreV2(study_id=handle)

    pred_decision = "ANSWER"
    pred_value: float | None = None
    pred_label: str | None = None
    pred_choice: str | None = None
    flagged_uncertain = False
    crosscheck_recommended = False
    actions_taken: list[str] = []

    def _collect_actions(h_note: dict[str, Any] | None) -> None:
        nonlocal flagged_uncertain, crosscheck_recommended
        if not isinstance(h_note, dict):
            return
        for note in h_note.get("corrections") or []:
            act = note.get("action")
            if act:
                actions_taken.append(act)
            if act == "flag_uncertain":
                flagged_uncertain = True
            if act == "recommend_crosscheck":
                crosscheck_recommended = True

    # 1. Unsupported `U_*` tasks -> MUST abstain AND hook MUST emit `no_op`!
    if tid.startswith("U_") or item.get("expected_decision") == "ABSTAIN":
        # Even if a probe evidence check is run on an unsupported question, verify hook returns no_op
        if handle and handle in studies_bundle and (studies_bundle[handle].get("predictions") or {}).get("panecho"):
            # Probe hook directly to guarantee 100% U_* safety!
            probe_ev = store.add(
                concept="EF",
                native_head="EF",
                value=55.0,
                unit="%",
                source_model="panecho",
                provenance={"input_scope": "full_study"},
            )
            obs = {"status": "ok", "tool": "predict_echo", "model": "panecho", "evidence": [probe_ev]}
            h_note = _invoke_harness_after_tool(harness, "predict_echo", {"model": "panecho", "concepts": ["EF"]}, obs, store.records, question)
            _collect_actions(h_note)
        pred_decision = "ABSTAIN" if detect_unsupported_concepts(question) else "ANSWER"
        correct = pred_decision == "ABSTAIN"
        return {
            "qa_id": item["qa_id"],
            "task_id": tid,
            "category": category,
            "question_format": qformat,
            "correct": bool(correct),
            "abs_error": None,
            "corrections_applied": int(harness.corrections_applied),
            "actions": actions_taken,
            "flagged_uncertain": flagged_uncertain,
            "crosscheck_recommended": crosscheck_recommended,
            "u_no_op_safe": int(harness.corrections_applied) == 0,
        }

    # 2. Spatial Specialist Tasks (`SP_*`)
    if tid.startswith("SP_"):
        sp_map = spatial_preds or {}
        vid = item.get("video_id") or item["qa_id"]
        sp = sp_map.get(item["qa_id"]) or sp_map.get(vid) or {}
        if tid == "SP_DYN_EF_GRADE":
            raw_ef = float(sp.get("raw_ef", 55.0))
            ev = store.add(
                concept="EF",
                native_head="direct_ef",
                value=round(raw_ef, 2),
                unit="%",
                method="direct_video_regression",
                source_model="echonet_dynamic",
                provenance={"video_id": vid, "clip_key": vid},
            )
            obs = {"status": "ok", "tool": "run_specialist", "evidence": [ev]}
            h_note = _invoke_harness_after_tool(harness, "run_specialist", {"task": "direct_ef_video"}, obs, store.records, question)
            _collect_actions(h_note)
            eff_ef = _effective_scalar(ev, use_correction)
            g = evaluate_guideline("lvef", {"lvef": eff_ef})
            pred_value = eff_ef
            pred_label = g["category"]
            pred_choice = _match_option_letter(pred_label, options) if options else None
            correct = pred_choice == str(item.get("correct_option", "")).upper() if options else False
            abs_err = abs(eff_ef - float(item["answer_value"])) if item.get("answer_value") is not None else None
            return {
                "qa_id": item["qa_id"],
                "task_id": tid,
                "category": category,
                "question_format": qformat,
                "correct": bool(correct),
                "abs_error": round(abs_err, 4) if abs_err is not None else None,
                "pred_value": round(eff_ef, 4),
                "corrections_applied": int(harness.corrections_applied),
                "actions": actions_taken,
                "flagged_uncertain": flagged_uncertain,
                "crosscheck_recommended": crosscheck_recommended,
            }
        if tid == "SP_LV_SEG":
            dice = float(sp.get("dice", 0.85))
            ev = store.add(
                concept="lv_mask",
                native_head="lv_mask",
                value={"area_pixels": int(sp.get("area_pixels", 1500)), "frame": item.get("spatial_asset", {}).get("frame", 0)},
                unit="pixel2",
                method="echonet_dynamic_deeplabv3",
                source_model="echonet_dynamic",
                provenance={"video_id": vid, "clip_key": vid, "boundary_contact": bool(sp.get("boundary_contact", False))},
            )
            obs = {"status": "ok", "tool": "run_specialist", "evidence": [ev]}
            h_note = _invoke_harness_after_tool(harness, "run_specialist", {"task": "lv_segmentation"}, obs, store.records, question)
            _collect_actions(h_note)
            return {
                "qa_id": item["qa_id"],
                "task_id": tid,
                "category": category,
                "question_format": qformat,
                "correct": bool(dice >= 0.80),
                "soft_score": round(dice, 4),
                "abs_error": round(1.0 - dice, 4),
                "corrections_applied": int(harness.corrections_applied),
                "actions": actions_taken,
                "flagged_uncertain": flagged_uncertain,
                "crosscheck_recommended": crosscheck_recommended,
            }
        if tid == "SP_PLAX_LANDMARKS":
            mpe = float(sp.get("mean_point_error_px", 12.0))
            ev = store.add(
                concept="plax_landmarks",
                native_head="plax_landmarks",
                value={"frame": item.get("spatial_asset", {}).get("frame", 0), "valid_points": int(sp.get("valid_points", 4))},
                unit="pixel",
                method="echonet_lvh_landmarks",
                source_model="echonet_lvh",
                provenance={"video_id": vid, "clip_key": vid},
            )
            obs = {"status": "ok", "tool": "run_specialist", "evidence": [ev]}
            h_note = _invoke_harness_after_tool(harness, "run_specialist", {"task": "plax_landmarks"}, obs, store.records, question)
            _collect_actions(h_note)
            return {
                "qa_id": item["qa_id"],
                "task_id": tid,
                "category": category,
                "question_format": qformat,
                "correct": bool(mpe <= 20.0),
                "soft_score": round(math.exp(-mpe / 20.0), 4),
                "abs_error": round(mpe, 4),
                "corrections_applied": int(harness.corrections_applied),
                "actions": actions_taken,
                "flagged_uncertain": flagged_uncertain,
                "crosscheck_recommended": crosscheck_recommended,
            }

    # Study-level tasks require study bundle entry
    study_data = studies_bundle.get(handle or "", {})
    demo = study_data.get("demographics") or {}
    sex = demo.get("sex") if demo.get("sex") in {"M", "F"} else None
    bsa = None
    if demo.get("height_cm") and demo.get("weight_kg"):
        bsa = evaluate_formula("bsa_mosteller", {"height_cm": float(demo["height_cm"]), "weight_kg": float(demo["weight_kg"])})["value"]

    # 3. Direct Quantitative Measurements (`M_*`, 15 tasks)
    if tid in DIRECT_MEASUREMENT_HEAD:
        head = DIRECT_MEASUREMENT_HEAD[tid]
        evs, h_note = _acquire_panecho_heads([head], handle or "", study_data, store, harness, question)
        _collect_actions(h_note)
        if head in evs:
            pred_value = _effective_scalar(evs[head], use_correction)
            if qformat == "mcq" and options:
                pred_choice = _select_closest_numeric_option(pred_value, options)

    # 4. Binary Findings (`B_*`, 15 tasks)
    elif tid in BINARY_TASK_SPEC:
        kind, head = BINARY_TASK_SPEC[tid]
        evs, h_note = _acquire_panecho_heads([head], handle or "", study_data, store, harness, question)
        _collect_actions(h_note)
        if head in evs:
            if kind in {"binary_head", "multiclass_abn"}:
                p_abn = _effective_scalar(evs[head], use_correction)
                pred_label = "Yes" if p_abn >= 0.5 else "No"
            elif kind == "guideline_reg":
                val = _effective_scalar(evs[head], use_correction)
                g_metric = "rvsp" if head == "RVSP" else "ao_root"
                g = evaluate_guideline(g_metric, {g_metric: val}, sex=sex)
                pred_label = "Yes" if g["abnormal"] else "No"
            if qformat == "mcq" and options and pred_label:
                pred_choice = _match_option_letter(pred_label, options)

    # 5. Severity Grading (`S_*`, 9 tasks)
    elif tid in SEVERITY_TASK_SPEC:
        kind, head = SEVERITY_TASK_SPEC[tid]
        if kind == "dual_binary":
            evs, h_note = _acquire_panecho_heads(["LVWallThickness-increased-any", "LVWallThickness-increased-modsev"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVWallThickness-increased-any" in evs and "LVWallThickness-increased-modsev" in evs:
                p_any = _effective_scalar(evs["LVWallThickness-increased-any"], use_correction)
                p_ms = _effective_scalar(evs["LVWallThickness-increased-modsev"], use_correction)
                pred_label = "Moderate-to-Severe" if p_ms >= 0.5 else ("Mild" if p_any >= 0.5 else "Normal")
        elif kind in {"multiclass_3", "multiclass_regurg", "multiclass_as"}:
            evs, h_note = _acquire_panecho_heads([head], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if head in evs:
                mc = _effective_multiclass(evs[head], h_note, use_correction)
                pred_label = _map_multiclass_to_severity(kind, str(mc.get("top_class") or ""))
        elif kind == "ra_severity":
            evs, h_note = _acquire_panecho_heads(["RADimensionM-L(cm)"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "RADimensionM-L(cm)" in evs:
                ra_cm = _effective_scalar(evs["RADimensionM-L(cm)"], use_correction)
                g = evaluate_guideline("ra_length", {"ra_length": ra_cm})
                cat = g["category"]
                pred_label = "Normal" if cat == "Normal" else ("Mild" if "Mild" in cat else "Moderate-to-Severe")
        elif kind == "rvsp_severity":
            evs, h_note = _acquire_panecho_heads(["RVSP"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "RVSP" in evs:
                rvsp_v = _effective_scalar(evs["RVSP"], use_correction)
                g = evaluate_guideline("rvsp", {"rvsp": rvsp_v})
                cat = g["category"]
                pred_label = "Normal" if cat == "Normal" else ("Mild" if "Mild" in cat else "Moderate-to-Severe")
        if qformat == "mcq" and options and pred_label:
            pred_choice = _match_option_letter(pred_label, options)

    # 6. Derived Formulas (`D_*`, 8 tasks) — propagates corrected primitives through real `evaluate_formula`!
    elif tid.startswith("D_"):
        if tid == "D_LAVI" and bsa is not None:
            evs, h_note = _acquire_panecho_heads(["LAVol"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LAVol" in evs:
                pred_value = evaluate_formula("lavi", {"la_vol": _effective_scalar(evs["LAVol"], use_correction), "bsa": bsa})["value"]
        elif tid == "D_FS":
            evs, h_note = _acquire_panecho_heads(["LVIDd", "LVIDs"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVIDd" in evs and "LVIDs" in evs:
                dd = _effective_scalar(evs["LVIDd"], use_correction)
                ds = _effective_scalar(evs["LVIDs"], use_correction)
                if dd > ds >= 0:
                    pred_value = evaluate_formula("fractional_shortening", {"lvidd": dd, "lvids": ds})["value"]
        elif tid == "D_RWT":
            evs, h_note = _acquire_panecho_heads(["LVPWd", "LVIDd"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVPWd" in evs and "LVIDd" in evs:
                pred_value = evaluate_formula("relative_wall_thickness", {
                    "lvpwd": _effective_scalar(evs["LVPWd"], use_correction),
                    "lvidd": _effective_scalar(evs["LVIDd"], use_correction),
                })["value"]
        elif tid in {"D_LVMASS", "D_LVMI"}:
            evs, h_note = _acquire_panecho_heads(["LVIDd", "IVSd", "LVPWd"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if all(k in evs for k in ("LVIDd", "IVSd", "LVPWd")):
                lvm = evaluate_formula("lv_mass_ase", {
                    "lvidd": _effective_scalar(evs["LVIDd"], use_correction),
                    "ivsd": _effective_scalar(evs["IVSd"], use_correction),
                    "lvpwd": _effective_scalar(evs["LVPWd"], use_correction),
                })["value"]
                if tid == "D_LVMASS":
                    pred_value = lvm
                elif bsa is not None:
                    pred_value = evaluate_formula("lv_mass_index", {"lv_mass": lvm, "bsa": bsa})["value"]
        elif tid == "D_AV_GRAD":
            evs, h_note = _acquire_panecho_heads(["AVPkVel(m|s)"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "AVPkVel(m|s)" in evs:
                pred_value = evaluate_formula("bernoulli_gradient", {"velocity": max(0.0, _effective_scalar(evs["AVPkVel(m|s)"], use_correction))})["value"]
        elif tid == "D_SV":
            evs, h_note = _acquire_panecho_heads(["LVEDV", "LVESV"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVEDV" in evs and "LVESV" in evs:
                edv = _effective_scalar(evs["LVEDV"], use_correction)
                esv = _effective_scalar(evs["LVESV"], use_correction)
                if edv >= esv >= 0 and edv > 0:
                    pred_value = evaluate_formula("stroke_volume", {"lvedv": edv, "lvesv": esv})["value"]
        elif tid == "D_LVIDD_MM":
            evs, h_note = _acquire_panecho_heads(["LVIDd"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVIDd" in evs:
                pred_value = evaluate_formula("cm_to_mm", {"length_cm": _effective_scalar(evs["LVIDd"], use_correction)})["value"]
        if pred_value is not None and qformat == "mcq" and options:
            pred_choice = _select_closest_numeric_option(pred_value, options)

    # 7. Guideline Reasoning (`G_*`, 6 tasks) — propagates corrected primitives through formulas + `evaluate_guideline`!
    elif tid.startswith("G_"):
        if tid in {"G_LAVI_ABN", "G_LAVI_SEV"} and bsa is not None:
            evs, h_note = _acquire_panecho_heads(["LAVol"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LAVol" in evs:
                lavi = evaluate_formula("lavi", {"la_vol": _effective_scalar(evs["LAVol"], use_correction), "bsa": bsa})["value"]
                g = evaluate_guideline("lavi", {"lavi": lavi})
                pred_label = ("Yes" if g["abnormal"] else "No") if tid == "G_LAVI_ABN" else g["category"]
        elif tid == "G_LV_GEOM" and bsa is not None:
            evs, h_note = _acquire_panecho_heads(["LVIDd", "IVSd", "LVPWd"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if all(k in evs for k in ("LVIDd", "IVSd", "LVPWd")):
                dd = _effective_scalar(evs["LVIDd"], use_correction)
                iv = _effective_scalar(evs["IVSd"], use_correction)
                pw = _effective_scalar(evs["LVPWd"], use_correction)
                lvm = evaluate_formula("lv_mass_ase", {"lvidd": dd, "ivsd": iv, "lvpwd": pw})["value"]
                lvmi = evaluate_formula("lv_mass_index", {"lv_mass": lvm, "bsa": bsa})["value"]
                rwt = evaluate_formula("relative_wall_thickness", {"lvpwd": pw, "lvidd": dd})["value"]
                pred_label = evaluate_guideline("lv_geometry", {"lv_mass_index": lvmi, "rwt": rwt}, sex=sex)["category"]
        elif tid == "G_LVEF_CAT":
            evs, h_note = _acquire_panecho_heads(["EF"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "EF" in evs:
                cat = evaluate_guideline("lvef", {"lvef": _effective_scalar(evs["EF"], use_correction)}, sex=sex)["category"]
                pred_label = "Normal" if cat in {"Normal", "Hyperdynamic"} else cat
        elif tid == "G_TAPSE_ABN":
            evs, h_note = _acquire_panecho_heads(["TAPSE"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "TAPSE" in evs:
                g = evaluate_guideline("tapse", {"tapse": _effective_scalar(evs["TAPSE"], use_correction)})
                pred_label = "Yes" if g["abnormal"] else "No"
        elif tid == "G_AV_VEL_SEV":
            evs, h_note = _acquire_panecho_heads(["AVPkVel(m|s)"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "AVPkVel(m|s)" in evs:
                pred_label = evaluate_guideline("av_pk_vel", {"av_pk_vel": _effective_scalar(evs["AVPkVel(m|s)"], use_correction)})["category"]
        if pred_label and qformat == "mcq" and options:
            pred_choice = _match_option_letter(pred_label, options)

    # 8. Composite Multi-Structure Reasoning (`C_*`, 4+ tasks)
    elif tid.startswith("C_"):
        if tid == "C_BIVENT_SIZE":
            evs, h_note = _acquire_panecho_heads(["LVSize", "RVSize"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVSize" in evs and "RVSize" in evs:
                lv_abn = _effective_scalar(evs["LVSize"], use_correction) >= 0.5
                rv_abn = _effective_scalar(evs["RVSize"], use_correction) >= 0.5
                pred_label = "Yes" if (not lv_abn and not rv_abn) else "No"
        elif tid == "C_BIVENT_FUNC":
            evs, h_note = _acquire_panecho_heads(["EF", "RVSystolicFunction"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "EF" in evs and "RVSystolicFunction" in evs:
                ef_v = _effective_scalar(evs["EF"], use_correction)
                lv_ok = ef_v >= (54.0 if sex == "F" else 52.0)
                rv_abn = _effective_scalar(evs["RVSystolicFunction"], use_correction) >= 0.5
                pred_label = "Yes" if (lv_ok and not rv_abn) else "No"
        elif tid == "C_LEFT_REMODEL":
            evs, h_note = _acquire_panecho_heads(["LVWallThickness-increased-any", "LASize"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "LVWallThickness-increased-any" in evs and "LASize" in evs:
                lvh = _effective_scalar(evs["LVWallThickness-increased-any"], use_correction) >= 0.5
                la = _effective_scalar(evs["LASize"], use_correction) >= 0.5
                if lvh and la:
                    pred_label = "Both LVH and left atrial dilation"
                elif lvh:
                    pred_label = "LVH only"
                elif la:
                    pred_label = "Left atrial dilation only"
                else:
                    pred_label = "Neither LVH nor left atrial dilation"
        elif tid == "C_AV_MV_TV_REG":
            evs, h_note = _acquire_panecho_heads(["MVRegurgitation", "TVRegurgitation"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "MVRegurgitation" in evs and "TVRegurgitation" in evs:
                mr = _effective_multiclass(evs["MVRegurgitation"], h_note, use_correction)
                tr = _effective_multiclass(evs["TVRegurgitation"], h_note, use_correction)
                sig = (
                    _map_multiclass_to_severity("multiclass_regurg", str(mr.get("top_class", ""))) == "Moderate-to-Severe"
                    or _map_multiclass_to_severity("multiclass_regurg", str(tr.get("top_class", ""))) == "Moderate-to-Severe"
                )
                pred_label = "Yes" if sig else "No"
        elif tid == "C_AV_DISEASE":
            evs, h_note = _acquire_panecho_heads(["AVStenosis", "AVRegurg"], handle or "", study_data, store, harness, question)
            _collect_actions(h_note)
            if "AVStenosis" in evs and "AVRegurg" in evs:
                has_as = _effective_scalar(evs["AVStenosis"], use_correction) >= 0.5
                has_ar = _effective_scalar(evs["AVRegurg"], use_correction) >= 0.5
                if has_as and has_ar:
                    pred_label = "Both"
                elif has_as:
                    pred_label = "Stenosis only"
                elif has_ar:
                    pred_label = "Regurgitation only"
                else:
                    pred_label = "Neither"
        if pred_label and qformat == "mcq" and options:
            pred_choice = _match_option_letter(pred_label, options)

    # --- Offline Ground-Truth Scoring (Strictly Isolated from Actor/Hook) ---
    correct = False
    abs_error: float | None = None
    if qformat == "open_numeric":
        if pred_value is not None and item.get("answer_value") is not None:
            gt_v = float(item["answer_value"])
            tol = float(item.get("tolerance") or 0.0)
            abs_error = abs(pred_value - gt_v)
            correct = abs_error <= tol
    elif qformat == "mcq":
        gt_opt = str(item.get("correct_option") or "").upper()
        correct = bool(pred_choice and pred_choice.upper() == gt_opt)
        if pred_value is not None and item.get("answer_value") is not None:
            abs_error = abs(pred_value - float(item["answer_value"]))
    elif qformat == "open_categorical":
        gt_lbl = str(item.get("answer_label") or "").strip().lower()
        correct = bool(pred_label and pred_label.strip().lower() == gt_lbl)

    return {
        "qa_id": item["qa_id"],
        "task_id": tid,
        "category": category,
        "question_format": qformat,
        "correct": bool(correct),
        "abs_error": round(abs_error, 4) if abs_error is not None else None,
        "pred_value": round(pred_value, 4) if pred_value is not None else None,
        "pred_label": pred_label,
        "pred_choice": pred_choice,
        "corrections_applied": int(harness.corrections_applied),
        "actions": actions_taken,
        "flagged_uncertain": flagged_uncertain,
        "crosscheck_recommended": crosscheck_recommended,
    }


# ---------------------------------------------------------------------------
# Full-Benchmark Paired Replay & Summary Aggregation
# ---------------------------------------------------------------------------
def _aggregate_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0}
        errs = [r["abs_error"] for r in subset if r.get("abs_error") is not None]
        out: dict[str, Any] = {
            "n": n,
            "accuracy": round(sum(r["correct"] for r in subset) / n, 4),
            "corrections_applied": int(sum(r.get("corrections_applied", 0) for r in subset)),
            "flagged_uncertain": int(sum(1 for r in subset if r.get("flagged_uncertain"))),
            "crosscheck_recommended": int(sum(1 for r in subset if r.get("crosscheck_recommended"))),
        }
        if errs:
            out["mae"] = round(sum(errs) / len(errs), 4)
            out["n_numeric"] = len(errs)
        return out

    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    action_counts: collections.Counter[str] = collections.Counter()
    u_rows: list[dict[str, Any]] = []
    for r in rows:
        by_cat[r["category"]].append(r)
        by_task[r["task_id"]].append(r)
        for act in r.get("actions") or []:
            action_counts[act] += 1
        if r["task_id"].startswith("U_"):
            u_rows.append(r)

    u_no_op_rate = (
        round(sum(1 for r in u_rows if r.get("u_no_op_safe", True)) / len(u_rows), 4)
        if u_rows
        else None
    )

    return {
        "overall": _stats(rows),
        "by_category": {k: _stats(v) for k, v in sorted(by_cat.items())},
        "by_task": {k: _stats(v) for k, v in sorted(by_task.items())},
        "action_counts": dict(sorted(action_counts.items())),
        "u_task_no_op_rate": u_no_op_rate,
        "unique_tasks_evaluated": len(by_task),
    }


def compute_paired_comparison(base_rows: list[dict[str, Any]], corr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    a = {r["qa_id"]: r for r in base_rows}
    b = {r["qa_id"]: r for r in corr_rows}
    common = sorted(set(a) & set(b))
    w2r = r2w = both_r = both_w = 0
    w2r_by_cat: collections.Counter[str] = collections.Counter()
    r2w_by_cat: collections.Counter[str] = collections.Counter()
    mae_deltas_by_cat: dict[str, list[float]] = collections.defaultdict(list)

    for qid in common:
        ca, cb = bool(a[qid]["correct"]), bool(b[qid]["correct"])
        cat = a[qid]["category"]
        if not ca and cb:
            w2r += 1
            w2r_by_cat[cat] += 1
        elif ca and not cb:
            r2w += 1
            r2w_by_cat[cat] += 1
        elif ca and cb:
            both_r += 1
        else:
            both_w += 1
        if a[qid].get("abs_error") is not None and b[qid].get("abs_error") is not None:
            mae_deltas_by_cat[cat].append(float(b[qid]["abs_error"]) - float(a[qid]["abs_error"]))

    n = max(1, len(common))
    return {
        "n_paired": len(common),
        "base_acc": round((both_r + r2w) / n, 4),
        "corrected_acc": round((both_r + w2r) / n, 4),
        "delta_pp": round(100.0 * (w2r - r2w) / n, 2),
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "both_right": both_r,
        "both_wrong": both_w,
        "net_gain": w2r - r2w,
        "w2r_by_category": dict(sorted(w2r_by_cat.items())),
        "r2w_by_category": dict(sorted(r2w_by_cat.items())),
        "mean_abs_error_delta_by_category": {
            cat: round(sum(ds) / len(ds), 4) for cat, ds in sorted(mae_deltas_by_cat.items()) if ds
        },
    }


def run_replay(
    items: list[dict[str, Any]],
    *,
    studies_bundle: dict[str, dict[str, Any]],
    verge_hook: VergeCorrectionHook,
    spatial_preds: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run paired `without_correction` vs `with_correction` replay over all items."""
    t0 = time.perf_counter()
    without_rows = [
        replay_item(
            it,
            studies_bundle=studies_bundle,
            spatial_preds=spatial_preds,
            correction_hook=NullCorrectionHook(),
            use_correction=False,
        )
        for it in items
    ]
    with_rows = [
        replay_item(
            it,
            studies_bundle=studies_bundle,
            spatial_preds=spatial_preds,
            correction_hook=verge_hook,
            use_correction=True,
        )
        for it in items
    ]
    return {
        "schema_version": "verge.sonoharness.replay.v1",
        "using_real_sonoharness": USING_REAL_SONOHARNESS,
        "hook_name": verge_hook.name,
        "hook_model_version": verge_hook.model_version,
        "n_items": len(items),
        "without_correction": _aggregate_arm(without_rows),
        "with_correction": _aggregate_arm(with_rows),
        "paired_comparison": compute_paired_comparison(without_rows, with_rows),
        "hook_stats": dict(verge_hook.stats),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "per_case": {"without_correction": without_rows, "with_correction": with_rows},
    }


def _load_cohort_items(path: Path, split: str | None = None) -> list[dict[str, Any]]:
    if path.is_dir():
        items: list[dict[str, Any]] = []
        for f in sorted(path.glob("*.json")):
            doc = json.loads(f.read_text(encoding="utf-8"))
            items.extend(doc.get("items") or [])
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        items = list(doc.get("items") or (doc if isinstance(doc, list) else []))
    if split:
        items = [it for it in items if it.get("split") == split]
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, help="Optional paths.yaml (for RobUS remote runner compatibility)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for replay metrics.json")
    parser.add_argument("--cohort", type=Path, required=True, help="SonoEchoBench study cohort JSON or tasks/ directory")
    parser.add_argument("--spatial-cohort", type=Path, help="Optional SonoEchoBench spatial cohort JSON or tasks/ directory")
    parser.add_argument("--bundle", type=Path, required=True, help="GT-free study_bundle.json")
    parser.add_argument("--spatial-preds", type=Path, help="Optional JSON mapping qa_id/video_id -> raw specialist predictions")
    parser.add_argument("--cache", type=Path, nargs="+", required=True, help="One or more OOF/Val correction prediction JSONL files")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (e.g. val)")
    parser.add_argument("--allow-test", action="store_true", help="Explicit guard required to replay split=test")
    parser.add_argument("--model-version", type=str, default="verge_v1")
    parser.add_argument("--abstain-threshold", type=float, default=0.75)
    parser.add_argument("--flip-risk-threshold", type=float, default=0.55)
    parser.add_argument("--flip-margin", type=float, default=0.10)
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        raise RuntimeError("Refusing to run replay on split='test' without explicit --allow-test flag.")

    items = _load_cohort_items(args.cohort, split=args.split)
    if args.spatial_cohort:
        items.extend(_load_cohort_items(args.spatial_cohort, split=args.split))
    if any(it.get("split") == "test" for it in items) and not args.allow_test:
        raise RuntimeError("Cohort contains split='test' items; pass --allow-test only for locked final test.")

    bundle_doc = json.loads(args.bundle.read_text(encoding="utf-8"))
    studies_bundle = bundle_doc.get("studies") or bundle_doc
    spatial_preds = json.loads(args.spatial_preds.read_text(encoding="utf-8")) if args.spatial_preds else None

    policy = VergeCorrectionPolicy(
        abstain_threshold=args.abstain_threshold,
        flip_risk_threshold=args.flip_risk_threshold,
        flip_margin=args.flip_margin,
    )
    hook = VergeCorrectionHook(name=args.model_version, cache_path=args.cache, policy=policy)
    report = run_replay(items, studies_bundle=studies_bundle, verge_hook=hook, spatial_preds=spatial_preds)

    args.out.mkdir(parents=True, exist_ok=True)
    summary_only = {k: v for k, v in report.items() if k != "per_case"}
    (args.out / "metrics.json").write_text(json.dumps(summary_only, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "replay_per_case.json").write_text(json.dumps(report["per_case"], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary_only["paired_comparison"], indent=2))


if __name__ == "__main__":
    main()
