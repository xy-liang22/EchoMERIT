"""Plugin Tool: `predict_echo` — study-level echocardiography foundation model inference."""

from __future__ import annotations

from typing import Any

from ..core.study_backend import format_echoprime_head, format_panecho_head
from .base import BaseTool, ToolContext
from .catalog import resolve_concept


class PredictEchoTool(BaseTool):
    name = "predict_echo"
    requires_study = True
    requires_spatial = False

    def __init__(self, allowed_models: list[str] | None = None, **options: Any) -> None:
        super().__init__(allowed_models=allowed_models, **options)
        self.allowed_models = list(allowed_models) if allowed_models else ["panecho", "echoprime"]

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Run a study-level echocardiography foundation model to obtain typed measurements or classification outputs. "
                    "Use model='panecho' (40 heads: EF, LVIDd, LVIDs, IVSd, LVPWd, LAVol, LAIDs2D, LVOTDiam, LVEDV, LVESV, LVSV, "
                    "RVIDd, TAPSE, RVSVel, RADimensionM-L(cm), AVPkVel(m|s), TVPkGrad, RVSP, AORoot, E|EAvg, GLS, "
                    "LVSize, LASize, RVSize, RASize, LVSystolicFunction, RVSystolicFunction, LVDiastolicFunction, "
                    "LVWallThickness-increased-any, LVWallThickness-increased-modsev, LVWallMotionAbnormalities, "
                    "AVStenosis, AVRegurg, MVRegurgitation, MVStenosis, TVRegurgitation, pericardial-effusion, "
                    "AVStructure, LVOT20mmHg, RAP-8-or-higher) "
                    "or model='echoprime' (21 retrieval phenotypes including mitral_annular_calcification, dilated_ivc, "
                    "tavr, pacemaker, impella, mitraclip, tricuspid_stenosis, ejection_fraction, "
                    "pulmonary_artery_pressure_continuous, left_atrium_dilation, right_ventricle_dilation, "
                    "rv_systolic_function_depressed, mitral_regurgitation, aortic_stenosis, aortic_regurgitation, "
                    "tricuspid_valve_regurgitation, pericardial_effusion, aortic_root_dilation, bicuspid_aov_morphology)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string", "enum": self.allowed_models},
                        "concepts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 8,
                            "description": "List of requested head names or standard aliases.",
                        },
                    },
                    "required": ["model", "concepts"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        if not ctx.backend or not ctx.study_id:
            raise ValueError("No study handle attached to this episode")
        model = args.get("model")
        concepts = args.get("concepts")
        if model not in self.allowed_models:
            raise ValueError(f"model must be one of {self.allowed_models}")
        if not isinstance(concepts, list) or not concepts:
            raise ValueError("concepts must be a nonempty list of strings")

        resolved: list[str] = []
        unsupported: list[str] = []
        for c in concepts:
            h = resolve_concept(model, str(c))
            if h is None:
                unsupported.append(str(c))
            elif h not in resolved:
                resolved.append(h)

        if not resolved:
            return {
                "status": "unsupported",
                "error": f"Model '{model}' does not have heads for {unsupported}. Use list_capabilities(query) to find supported heads or abstain if unsupported.",
            }

        pred, cost = ctx.backend.get_predictions(ctx.study_id, model)
        if pred is None:
            return {
                "status": "unavailable",
                "error": f"No predictions available for model '{model}' on this study.",
            }

        inv = ctx.backend.get_inventory(ctx.study_id)
        input_scope = inv.get("input_scope", "full_study")
        evs = []
        for head in resolved:
            if head not in pred or pred[head] is None:
                continue
            val, unit = format_panecho_head(head, pred[head]) if model == "panecho" else format_echoprime_head(head, pred[head])
            cal = ctx.memory.calibrate_evidence(model, head, val, input_scope=input_scope) if ctx.memory else None
            prov: dict[str, Any] = {"input_scope": input_scope, "cache_hit": cost.get("cache_hit", True)}
            if inv.get("study_key"):
                prov["study_key"] = inv["study_key"]
            if inv.get("clip_key"):
                prov["clip_key"] = inv["clip_key"]
            if inv.get("video_id"):
                prov["video_id"] = inv["video_id"]
            evs.append(
                ctx.store.add(
                    concept=head,
                    native_head=head,
                    value=val,
                    unit=unit,
                    method="model_estimate" if model == "panecho" else "retrieval_aggregation",
                    source_model="panecho" if model == "panecho" else "echoprime_corrected",
                    calibration=cal,
                    provenance=prov,
                )
            )
        out: dict[str, Any] = {
            "status": "ok" if evs else "failed",
            "model": model,
            "evidence": evs,
            "cache_hit": cost.get("cache_hit", True),
            "gpu_seconds": cost.get("gpu_seconds", 0.0),
        }
        if unsupported:
            out["unsupported_requested"] = unsupported
        return out
