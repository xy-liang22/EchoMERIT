"""Plugin Tool: `calculate` — deterministic clinical formula & unit conversion engine.

In Study/Spatial imaging mode (`ctx.study_id is not None`), inputs MUST come strictly from
already-acquired `evidence_ids`. In Text-Only mode (`ctx.study_id is None` and no spatial asset),
explicit numeric values stated in the user question may be passed via `inputs` (verified against
numbers present in the question text so the model cannot fabricate measurements).
"""

from __future__ import annotations

import math
import re
from typing import Any

from .base import BaseTool, ToolContext
from .clinical_rules import FORMULAS, evaluate_formula

_SLOT_ALIASES: dict[str, set[str]] = {
    "height_cm": {"height_cm"},
    "weight_kg": {"weight_kg"},
    "la_vol": {"LAVol", "la_vol", "la_volume"},
    "bsa": {"bsa", "body_surface_area"},
    "lvidd": {"LVIDd", "lvidd", "lvedd"},
    "lvids": {"LVIDs", "lvids", "lvesd"},
    "ivsd": {"IVSd", "ivsd", "septal_thickness"},
    "lvpwd": {"LVPWd", "lvpwd", "inf_lat_thickness"},
    "lv_mass": {"lv_mass"},
    "lvedv": {"LVEDV", "lvedv", "biplane_lvedv"},
    "lvesv": {"LVESV", "lvesv", "biplane_lvesv"},
    "velocity": {"AVPkVel(m|s)", "av_pk_vel", "av_vmax", "tr_velocity", "velocity"},
    "tr_gradient": {"TVPkGrad", "tr_gradient", "tr_mmhg", "peak_gradient"},
    "rap": {"rap", "rap_mmhg"},
    "length_cm": {"LVIDd", "LVIDs", "IVSd", "LVPWd", "LAIDs2D", "LVOTDiam", "RVIDd", "TAPSE", "AORoot", "RADimensionM-L(cm)", "length_cm"},
    "length_mm": {"length_mm"},
    "stroke_volume": {"stroke_volume", "LVSV", "sv"},
    "heart_rate": {"heart_rate", "resting_hr", "hr"},
    "cardiac_output": {"cardiac_output", "co"},
    "lvot_diam": {"LVOTDiam", "lvot_diam"},
    "lvot_vti": {"lvot_vti"},
    "av_vti": {"av_vti"},
    "mv_e_cm_s": {"mv_e_cm_s", "mv_peak_e"},
    "sept_e_prime_cm_s": {"sept_e_prime_cm_s", "sept_e_prime"},
    "lat_e_prime_cm_s": {"lat_e_prime_cm_s", "lat_e_prime"},
}


def _extract_question_numbers(question: str) -> list[float]:
    nums = []
    for m in re.findall(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)", question or ""):
        try:
            v = float(m)
            if math.isfinite(v):
                nums.append(v)
        except ValueError:
            pass
    return nums


def _value_grounded_in_question(val: float, question: str, store_records: dict[str, dict[str, Any]] | None = None) -> bool:
    """Allow values stated in the question OR already computed in the Episode EvidenceStore."""
    if store_records:
        for rec in store_records.values():
            rv = rec.get("value")
            if isinstance(rv, (int, float)) and math.isfinite(float(rv)):
                if abs(val - float(rv)) <= max(0.05, abs(float(rv)) * 0.01):
                    return True
    qnums = _extract_question_numbers(question)
    if not qnums:
        return True
    for qv in qnums:
        for scale in (1.0, 10.0, 0.1, 100.0, 0.01):
            if abs(val - qv * scale) <= max(0.05, abs(qv * scale) * 0.01):
                return True
    if val in {3.0, 5.0, 8.0, 10.0, 15.0} and re.search(r"\bivc\b|\brap\b|right atrial pressure", question, re.I):
        return True
    return False


def map_formula_inputs(formula: str, records: list[dict[str, Any]]) -> dict[str, float]:
    """Map acquired Evidence records by concept/head to formula input slots."""
    needed = FORMULAS[formula]["inputs"]
    mapped: dict[str, float] = {}
    used: set[str] = set()
    for slot in needed:
        allowed = _SLOT_ALIASES.get(slot, {slot})
        for rec in records:
            eid = rec["evidence_id"]
            if eid in used:
                continue
            names = {rec["concept"], rec.get("native_head") or ""}
            if names & allowed and isinstance(rec.get("value"), (int, float)):
                mapped[slot] = float(rec["value"])
                used.add(eid)
                break
    if len(needed) == 1 and needed[0] not in mapped and len(records) == 1:
        rec = records[0]
        if isinstance(rec.get("value"), (int, float)):
            if needed[0] == "length_cm" and rec.get("unit") == "cm":
                mapped["length_cm"] = float(rec["value"])
            elif needed[0] == "length_mm" and rec.get("unit") == "mm":
                mapped["length_mm"] = float(rec["value"])
    return mapped


class CalculateTool(BaseTool):
    name = "calculate"
    requires_study = False
    requires_spatial = False

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        is_text_only = (ctx.study_id is None) and (not ctx.spatial_assets)
        if not is_text_only:
            # Preserve exact image-mode schema (bit-for-bit identical to verified Val 210!)
            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": (
                        "Deterministically compute a derived clinical formula or unit conversion from ALREADY-ACQUIRED Evidence IDs. "
                        "Supported formulas: bsa_mosteller (height_cm, weight_kg), lavi (LAVol, bsa), "
                        "fractional_shortening (LVIDd, LVIDs), relative_wall_thickness (LVPWd, LVIDd), "
                        "lv_mass_ase (LVIDd, IVSd, LVPWd), lv_mass_index (lv_mass, bsa), "
                        "stroke_volume (LVEDV, LVESV), ef_from_volumes (LVEDV, LVESV), "
                        "bernoulli_gradient (velocity m/s), rvsp_estimate (tr_gradient, rap), cm_to_mm, mm_to_cm."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "formula": {"type": "string", "enum": sorted(FORMULAS.keys())},
                            "evidence_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "maxItems": 4,
                                "description": "Acquired evidence IDs supplying the formula inputs (e.g. ['e1', 'e2']).",
                            },
                        },
                        "required": ["formula", "evidence_ids"],
                        "additionalProperties": False,
                    },
                },
            }

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Deterministically compute a clinical echocardiography formula from numeric values stated in the question "
                    "(`inputs` object) and/or previously computed `evidence_ids`. "
                    "Formulas & input keys: bsa_mosteller(height_cm, weight_kg), lavi(la_vol, bsa), "
                    "fractional_shortening(lvidd, lvids), relative_wall_thickness(lvpwd, lvidd), "
                    "lv_mass_ase(lvidd, ivsd, lvpwd), lv_mass_index(lv_mass, bsa), "
                    "stroke_volume(lvedv, lvesv), ef_from_volumes(lvedv, lvesv), "
                    "bernoulli_gradient(velocity), rvsp_estimate(tr_gradient, rap), "
                    "cardiac_output(stroke_volume, heart_rate), cardiac_index(cardiac_output, bsa), "
                    "continuity_ava(lvot_diam, lvot_vti, av_vti), avg_e_e_prime(mv_e_cm_s, sept_e_prime_cm_s, lat_e_prime_cm_s), "
                    "cm_to_mm(length_cm), mm_to_cm(length_mm)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "formula": {"type": "string", "enum": sorted(FORMULAS.keys())},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional previously computed evidence IDs (e.g. ['e1']).",
                        },
                        "inputs": {
                            "type": "object",
                            "description": "Explicit numeric values quoted directly from the text question, keyed by formula slot name.",
                            "additionalProperties": {"type": "number"},
                        },
                    },
                    "required": ["formula"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        formula = args.get("formula")
        eids = list(args.get("evidence_ids") or [])
        raw_inputs = args.get("inputs")
        is_text_only = (ctx.study_id is None) and (not ctx.spatial_assets)

        if raw_inputs is not None and not is_text_only:
            raise ValueError("Raw `inputs` are forbidden on imaging studies; acquire evidence via predict_echo/inspect_study and pass `evidence_ids`.")

        recs = [ctx.store.get(eid) for eid in eids]
        val_map = map_formula_inputs(formula, recs)

        if is_text_only and isinstance(raw_inputs, dict):
            q_text = str(ctx.extra.get("question") or "")
            needed = set(FORMULAS[formula]["inputs"])
            for k, v in raw_inputs.items():
                if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError(f"Non-numeric input for '{k}': {v}")
                fv = float(v)
                if q_text and not _value_grounded_in_question(fv, q_text, ctx.store.records):
                    raise ValueError(f"Input {k}={fv} does not appear in the clinical question or computed evidence.")
                # Normalize alias key to required slot name
                slot = k if k in needed else next((s for s in needed if k in _SLOT_ALIASES.get(s, {s})), k)
                val_map[slot] = fv

        res = evaluate_formula(formula, val_map)
        ev = ctx.store.add(
            concept=res["output_concept"],
            value=res["value"],
            unit=res["unit"],
            method="deterministic_formula",
            source_model=f"formula:{formula}",
            parents=eids,
            provenance={"formula": formula, "inputs": val_map, "text_only_inputs": bool(is_text_only and raw_inputs)},
        )
        return {"status": "ok", "evidence": [ev]}
