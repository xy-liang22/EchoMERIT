"""Patient-free demonstration of the real EchoMERIT tool loop; no GPU or network."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.core import FixtureProvider, StudyCacheBackend, run_episode
from sonoharness.tools import ToolContext, build_default_registry
from sonoharness.eval.scorer import evaluate_episode


def run_demo():
    # All values and predictions below are synthetic. No patient is represented.
    bundle = {
        "actor_safe": True,
        "schema_version": "sonoharness.v2.study_bundle",
        "studies": {
            "SYNTHETIC_STUDY": {
                "inventory": {"video_count": 1, "object_count": 1, "input_scope": "full_study"},
                "demographics": {"status": "ok", "height_cm": 180.0, "weight_kg": 80.0, "sex": "M"},
                "predictions": {"panecho": {"LAVol": 90.0}},
            }
        },
    }

    def call(name, arguments):
        return {"role": "assistant", "tool_calls": [{"name": name, "arguments": arguments}]}

    responses = [
        call("predict_echo", {"model": "panecho", "concepts": ["LAVol"]}),
        call("inspect_study", {"include_demographics": True}),
        call("calculate", {"formula": "bsa_mosteller", "evidence_ids": ["e2", "e3"]}),
        call("calculate", {"formula": "lavi", "evidence_ids": ["e1", "e5"]}),
        call("check_guideline", {"metric": "lavi", "evidence_ids": ["e6"]}),
        {"role": "assistant", "content": "Answer: 45.0 mL/m2 [e6] [e7]"},
    ]
    with tempfile.TemporaryDirectory(prefix="echomerit-synthetic-") as directory:
        bundle_path = Path(directory) / "bundle.json"
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
        context = ToolContext(study_id="SYNTHETIC_STUDY", backend=StudyCacheBackend(fast_bundle_path=bundle_path))
        episode = run_episode(
            episode_id="synthetic_lavi",
            question="What is the left atrial volume index (LAVI) in mL/m2?",
            planner=FixtureProvider(responses), registry=build_default_registry(), ctx=context,
            tools_enabled=True, harness_enabled=True, memory_enabled=False,
        )
    reference = {
        "qa_id": "synthetic_lavi", "task_id": "D_LAVI", "category": "derived_formula",
        "question_format": "open_numeric", "expected_decision": "ANSWER",
        "answer_value": 45.0, "answer_unit": "mL/m2", "tolerance": 0.01,
    }
    score = evaluate_episode(episode, reference)
    if not score["strict_correct"]:
        raise RuntimeError("Synthetic LAVI demonstration failed")
    return {
        "synthetic": True, "final": episode["final"],
        "tool_calls": episode["metrics"]["tool_calls"],
        "strict_correct": score["strict_correct"],
        "evidence": episode["evidence"],
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
