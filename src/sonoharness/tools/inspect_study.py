"""Plugin Tool: `inspect_study` — study imaging inventory & DICOM header demographics."""

from __future__ import annotations

from typing import Any

from .base import BaseTool, ToolContext


class InspectStudyTool(BaseTool):
    name = "inspect_study"
    requires_study = True
    requires_spatial = False

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Inspect study imaging inventory and optionally retrieve consistent DICOM patient demographics "
                    "(height_cm, weight_kg, sex) needed for BSA, LAVI, LV mass index, or sex-specific guidelines."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "include_demographics": {
                            "type": "boolean",
                            "description": "Set true to retrieve DICOM height_cm, weight_kg, and sex.",
                        },
                    },
                    "required": ["include_demographics"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        if not ctx.backend or not ctx.study_id:
            raise ValueError("No study handle attached to this episode")
        inv = ctx.backend.get_inventory(ctx.study_id)
        out: dict[str, Any] = {"status": "ok", "study_inventory": inv, "evidence": []}
        if args.get("include_demographics"):
            demo = ctx.backend.get_demographics(ctx.study_id)
            evs = []
            if demo.get("height_cm") is not None:
                evs.append(ctx.store.add(concept="height_cm", value=round(float(demo["height_cm"]), 2), unit="cm", method="dicom_header", source_model="dicom_metadata"))
            if demo.get("weight_kg") is not None:
                evs.append(ctx.store.add(concept="weight_kg", value=round(float(demo["weight_kg"]), 2), unit="kg", method="dicom_header", source_model="dicom_metadata"))
            if demo.get("sex") in {"M", "F"}:
                evs.append(ctx.store.add(concept="sex", value=demo["sex"], unit=None, method="dicom_header", source_model="dicom_metadata"))
            out["evidence"] = evs
            if not evs:
                out["demographics_note"] = "No consistent DICOM height/weight/sex metadata available for this study."
        return out
