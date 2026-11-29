"""Plugin Tool: `list_capabilities` — patient-independent capability discovery."""

from __future__ import annotations

from typing import Any

from .base import BaseTool, ToolContext
from .catalog import lookup_capabilities


class ListCapabilitiesTool(BaseTool):
    name = "list_capabilities"
    requires_study = False
    requires_spatial = False

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Search supported echocardiography concepts, exact PanEcho/EchoPrime head names, "
                    "clinical formulas, and ASE/EACVI guidelines — or check whether a concept is unsupported."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Clinical concept, measurement, valve, chamber, or disease name (e.g. 'LAVI', 'MAC', 'aortic stenosis', 'ASD').",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        res = lookup_capabilities(args.get("query", ""))
        return {"status": "ok", "data": res}
