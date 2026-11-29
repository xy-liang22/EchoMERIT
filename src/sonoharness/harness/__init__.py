"""Deterministic Verification Harness and optional Correction Hook plugin."""

from .correction import CorrectionDecision, NullCorrectionHook, ToolCorrectionHook, assert_gt_free_payload
from .verge_adapter import VergeCacheCorrectionHook, build_correction_hook
from .verifier import (
    VerificationHarness,
    VerificationHarnessV2,
    compute_harness_grpo_reward,
    compute_harness_grpo_reward_v2,
    compute_harness_grpo_reward_v3,
    compute_harness_grpo_group_rewards_v3_cf,
    parse_final_response,
)

__all__ = [
    "CorrectionDecision",
    "NullCorrectionHook",
    "ToolCorrectionHook",
    "VergeCacheCorrectionHook",
    "VerificationHarness",
    "VerificationHarnessV2",
    "assert_gt_free_payload",
    "build_correction_hook",
    "compute_harness_grpo_reward",
    "compute_harness_grpo_reward_v2",
    "compute_harness_grpo_reward_v3",
    "compute_harness_grpo_group_rewards_v3_cf",
    "parse_final_response",
]
