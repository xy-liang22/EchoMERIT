"""Plugin Tool: `check_guideline` — deterministic published ASE/EACVI threshold engine.

In Study/Spatial imaging mode (`ctx.study_id is not None`), inputs MUST come strictly from
already-acquired `evidence_ids`. In Text-Only mode (`ctx.study_id is None` and no spatial asset),
explicit measurements stated in the text question may also be supplied via `inputs` (verified
against numbers/sex present in the user question).
"""

from __future__ import annotations

import math
from typing import Any

from .base import BaseTool, ToolContext
from .calculate import _value_grounded_in_question
from .clinical_rules import GUIDELINES, evaluate_guideline


def map_guideline_inputs(metric: str, records: list[dict[str, Any]]) -> tuple[dict[str, float], str | None]:
    """Map acquired Evidence records to guideline input slots + optional sex."""
    sex = None
    vals: dict[str, float] = {}
    for rec in records:
        c = rec["concept"]
        h = rec.get("native_head") or ""
        v = rec.get("value")
        if c == "sex" and isinstance(v, str):
            sex = v
            continue
        if not isinstance(v, (int, float)):
            continue
        fv = float(v)
        if metric in {"lvef", "hf_phenotype"} and ({c, h} & {"EF", "ejection_fraction", "lvef", "lvef_derived", "direct_ef"}):
            vals["lvef"] = fv
        elif metric == "lavi" and ({c, h} & {"lavi"}):
            vals["lavi"] = fv
        elif metric == "lvidd" and ({c, h} & {"LVIDd", "lvidd", "lvedd"}):
            vals["lvidd"] = fv
        elif metric == "wall_thickness" and ({c, h} & {"IVSd", "LVPWd", "ivsd", "lvpwd"}):
            vals["wall_cm"] = max(vals.get("wall_cm", 0.0), fv)
        elif metric == "lv_geometry":
            if c == "lv_mass_index":
                vals["lv_mass_index"] = fv
            elif c == "rwt":
                vals["rwt"] = fv
        elif metric == "av_pk_vel" and ({c, h} & {"AVPkVel(m|s)", "av_pk_vel"}):
            vals["av_pk_vel"] = fv
        elif metric == "rvsp" and ({c, h} & {"RVSP", "pulmonary_artery_pressure_continuous", "rvsp", "rvsp_derived"}):
            vals["rvsp"] = fv
        elif metric == "tr_gradient" and ({c, h} & {"TVPkGrad", "tr_gradient", "peak_gradient"}):
            vals["tr_gradient"] = fv
        elif metric == "tapse" and ({c, h} & {"TAPSE", "tapse"}):
            vals["tapse"] = fv
        elif metric == "rv_s_vel" and ({c, h} & {"RVSVel", "rv_s_vel"}):
            vals["rv_s_vel"] = fv
        elif metric == "ao_root" and ({c, h} & {"AORoot", "ao_root", "sinus_diam"}):
            vals["ao_root"] = fv
        elif metric == "e_e_prime" and ({c, h} & {"E|EAvg", "e_e_prime"}):
            vals["e_e_prime"] = fv
        elif metric == "fractional_shortening" and ({c, h} & {"fractional_shortening", "fs"}):
            vals["fs"] = fv
        elif metric == "rv_diam" and ({c, h} & {"RVIDd", "rv_diam"}):
            vals["rv_diam"] = fv
        elif metric == "ra_length" and ({c, h} & {"RADimensionM-L(cm)", "ra_length"}):
            vals["ra_length"] = fv
        elif metric == "la_diam" and ({c, h} & {"LAIDs2D", "la_dimen", "la_diam"}):
            vals["la_diam"] = fv
        elif metric == "diastolic_ase2016":
            if c in {"e_e_prime", "E|EAvg"}:
                vals["e_e_prime"] = fv
            elif c == "lavi":
                vals["lavi"] = fv
        elif metric == "as_hemodynamic":
            if c in {"av_pk_vel", "AVPkVel(m|s)"}:
                vals["av_pk_vel"] = fv
            elif c in {"av_mean_grad"}:
                vals["av_mean_grad"] = fv
            elif c in {"ava"}:
                vals["ava"] = fv

    # Strict concept typing: never blindly substitute an unrelated numeric evidence record
    # (e.g., passing EF=55% into av_pk_vel MUST raise a missing-compatible-evidence error).
    return vals, sex


class CheckGuidelineTool(BaseTool):
    name = "check_guideline"
    requires_study = False
    requires_spatial = False

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        is_text_only = (ctx.study_id is None) and (not ctx.spatial_assets)
        if not is_text_only:
            # Preserve exact image-mode schema (bit-for-bit identical to verified Val 210!)
            image_metrics = sorted(k for k in GUIDELINES if k not in {"diastolic_ase2016", "as_hemodynamic", "hf_phenotype"})
            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": (
                        "Deterministically apply published ASE/EACVI reference ranges to QUANTITATIVE NUMERIC measurements ONLY. "
                        "Supported numeric metrics: lvef, lavi, lvidd, wall_thickness, lv_geometry (requires lv_mass_index + rwt + optional sex), "
                        "av_pk_vel, rvsp, tr_gradient, tapse, rv_s_vel, ao_root, e_e_prime, fractional_shortening, rv_diam, ra_length, la_diam. "
                        "Do NOT call check_guideline on classification heads (AVRegurg, MVRegurgitation, TVRegurgitation, LASize, LVSize, RVSize, RASize, "
                        "RVSystolicFunction, LVSystolicFunction, LVWallMotionAbnormalities, AVStenosis, pericardial-effusion) — those are already graded directly by predict_echo."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "metric": {"type": "string", "enum": image_metrics},
                            "evidence_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "maxItems": 4,
                                "description": "Acquired numeric evidence ID(s) and optional sex evidence ID.",
                            },
                        },
                        "required": ["metric", "evidence_ids"],
                        "additionalProperties": False,
                    },
                },
            }

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Deterministically apply published ASE/EACVI/ACC clinical guidelines to quantitative values from "
                    "`evidence_ids` and/or explicit text `inputs` (plus optional `sex`: 'M'|'F'). "
                    "Metrics: lvef, hf_phenotype, lavi, lvidd, wall_thickness(wall_cm), lv_geometry(lv_mass_index, rwt), "
                    "diastolic_ase2016(e_e_prime, sept_e_prime_cm_s, lat_e_prime_cm_s, tr_velocity, lavi), "
                    "as_hemodynamic(av_pk_vel, av_mean_grad, ava), av_pk_vel, rvsp, tr_gradient, tapse, rv_s_vel, "
                    "ao_root, e_e_prime, fractional_shortening(fs), rv_diam, ra_length, la_diam."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string", "enum": sorted(GUIDELINES.keys())},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional previously computed evidence IDs.",
                        },
                        "inputs": {
                            "type": "object",
                            "description": "Explicit numeric values (and optional sex: 'M'|'F') quoted from the clinical question.",
                        },
                    },
                    "required": ["metric"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        metric = args.get("metric")
        if metric not in GUIDELINES:
            return {
                "status": "error",
                "error": (
                    f"Metric '{metric}' is not a quantitative guideline metric. "
                    f"Valid quantitative metrics: {sorted(GUIDELINES.keys())}. "
                    "Classification heads from predict_echo (regurgitation, chamber size, systolic function, wall motion, effusion) "
                    "are ALREADY graded directly — do NOT call check_guideline on them; provide your final Answer from the predict_echo evidence."
                ),
            }
        is_text_only = (ctx.study_id is None) and (not ctx.spatial_assets)
        raw_inputs = args.get("inputs")
        if raw_inputs is not None and not is_text_only:
            raise ValueError("Raw `inputs` are forbidden on imaging studies; pass acquired `evidence_ids`.")

        eids = list(args.get("evidence_ids") or [])
        recs = [ctx.store.get(eid) for eid in eids]
        val_map, sex = map_guideline_inputs(metric, recs)

        if is_text_only and isinstance(raw_inputs, dict):
            q_text = str(ctx.extra.get("question") or "")
            key_aliases = {
                "ef": "lvef",
                "lvmi": "lv_mass_index",
                "relative_wall_thickness": "rwt",
                "sept_e_prime": "sept_e_prime_cm_s",
                "septal_e_prime": "sept_e_prime_cm_s",
                "septal_e_prime_cm_s": "sept_e_prime_cm_s",
                "lat_e_prime": "lat_e_prime_cm_s",
                "lateral_e_prime": "lat_e_prime_cm_s",
                "lateral_e_prime_cm_s": "lat_e_prime_cm_s",
                "avg_e_e_prime": "e_e_prime",
                "e_e": "e_e_prime",
                "tr_vel": "tr_velocity",
                "tr_peak_velocity": "tr_velocity",
                "av_vmax": "av_pk_vel",
                "vmax": "av_pk_vel",
                "mean_grad": "av_mean_grad",
                "mean_gradient": "av_mean_grad",
                "aortic_valve_area": "ava",
                "fs_pct": "fs",
                "fractional_shortening": "fs",
                "ivsd": "wall_cm",
                "lvpwd": "wall_cm",
                "sinus_diam": "ao_root",
            }
            for k, v in raw_inputs.items():
                if k.lower() in {"sex", "gender"} and isinstance(v, str):
                    sex = v
                    continue
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    fv = float(v)
                    if q_text and not _value_grounded_in_question(fv, q_text, ctx.store.records):
                        raise ValueError(f"Input {k}={fv} does not appear in the clinical question or computed evidence.")
                    nk = key_aliases.get(k.lower(), k)
                    val_map[nk] = fv

        req = GUIDELINES[metric]["inputs"]
        if len(val_map) < len(req):
            missing = [k for k in req if k not in val_map]
            raise ValueError(
                f"check_guideline('{metric}') missing compatible evidence for {missing}. "
                + ("Note: LAVI requires computed 'lavi' (mL/m2), not raw 'LAVol' (mL)." if metric == "lavi" else "")
            )

        res = evaluate_guideline(metric, val_map, sex=sex)
        ev = ctx.store.add(
            concept=f"guideline:{metric}",
            value=res,
            unit=res.get("unit"),
            method="ase_eacvi_guideline",
            source_model="guideline_engine",
            parents=eids,
            provenance={"citation": res["citation"], "text_only_inputs": bool(is_text_only and raw_inputs)},
        )
        return {"status": "ok", "evidence": [ev]}
