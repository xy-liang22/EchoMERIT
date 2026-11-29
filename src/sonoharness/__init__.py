"""SonoHarness: Knowledge-Guided, Verification-Harnessed Clinical Echocardiography Agent.

Clean top-level package layout:
- `sonoharness.core`: Multi-turn Coordinator (`run_episode`), LLM planners, `EvidenceStore`, GT guard, `StudyCacheBackend`
- `sonoharness.tools`: Config-driven `ToolRegistry` + 6 standalone plugin tools + capability catalog & ASE/EACVI rules
- `sonoharness.memory`: Strictly Train-only Hybrid Memory (`SonoMemory`: ToolMem + H-EPM + ExpeL)
- `sonoharness.harness`: Deterministic `VerificationHarness` + optional VERGE-compatible `ToolCorrectionHook`
- `sonoharness.eval`: Strictly offline independent evaluator (never imported by actor runtime)
- `sonoharness.models`: Frozen visual foundation & spatial specialist model adapters
- `sonoharness.imaging`: DICOM I/O, pixel calibration, cardiac phase detection, versioned cache
"""

from .core import (
    EvidenceStore,
    FixtureProvider,
    LocalQwenPlanner,
    StudyCacheBackend,
    install_runtime_guard,
    run_episode,
    validate_cache,
)
from .harness import (
    CorrectionDecision,
    NullCorrectionHook,
    ToolCorrectionHook,
    VerificationHarness,
    compute_harness_grpo_reward,
)
from .memory import SonoMemory
from .tools import (
    BaseTool,
    FORMULAS,
    GUIDELINES,
    ToolContext,
    ToolRegistry,
    build_default_registry,
    evaluate_formula,
    evaluate_guideline,
)

__all__ = [
    "BaseTool",
    "CorrectionDecision",
    "EvidenceStore",
    "FORMULAS",
    "FixtureProvider",
    "GUIDELINES",
    "LocalQwenPlanner",
    "NullCorrectionHook",
    "SonoMemory",
    "StudyCacheBackend",
    "ToolContext",
    "ToolCorrectionHook",
    "ToolRegistry",
    "VerificationHarness",
    "build_default_registry",
    "compute_harness_grpo_reward",
    "evaluate_formula",
    "evaluate_guideline",
    "install_runtime_guard",
    "run_episode",
    "validate_cache",
]
