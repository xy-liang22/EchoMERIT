"""Pluggable Tool Registry and standalone echocardiography tools."""

from .base import BaseTool, ToolContext, ToolRegistry
from .calculate import CalculateTool
from .catalog import (
    CAPABILITY_CATALOG,
    CROSS_CHECK_MAP,
    ECHOPRIME_HEADS,
    PANECHO_HEADS,
    UNSUPPORTED_CONCEPTS,
    detect_unsupported_concepts,
    lookup_capabilities,
    resolve_concept,
)
from .check_guideline import CheckGuidelineTool
from .clinical_rules import FORMULAS, GUIDELINES, evaluate_formula, evaluate_guideline
from .inspect_study import InspectStudyTool
from .list_capabilities import ListCapabilitiesTool
from .predict_echo import PredictEchoTool
from .run_specialist import RunSpecialistTool

BUILTIN_TOOL_CLASSES: dict[str, type[BaseTool]] = {
    "list_capabilities": ListCapabilitiesTool,
    "inspect_study": InspectStudyTool,
    "predict_echo": PredictEchoTool,
    "calculate": CalculateTool,
    "check_guideline": CheckGuidelineTool,
    "run_specialist": RunSpecialistTool,
}


def build_default_registry(config=None) -> ToolRegistry:
    """Build a ToolRegistry from optional YAML/JSON config, tool list, or all 6 defaults."""
    return ToolRegistry.from_config(config, builtin_factories=BUILTIN_TOOL_CLASSES)


__all__ = [
    "BUILTIN_TOOL_CLASSES",
    "BaseTool",
    "CAPABILITY_CATALOG",
    "CROSS_CHECK_MAP",
    "CalculateTool",
    "CheckGuidelineTool",
    "ECHOPRIME_HEADS",
    "FORMULAS",
    "GUIDELINES",
    "InspectStudyTool",
    "ListCapabilitiesTool",
    "PANECHO_HEADS",
    "PredictEchoTool",
    "RunSpecialistTool",
    "ToolContext",
    "ToolRegistry",
    "UNSUPPORTED_CONCEPTS",
    "build_default_registry",
    "detect_unsupported_concepts",
    "evaluate_formula",
    "evaluate_guideline",
    "lookup_capabilities",
    "resolve_concept",
]
