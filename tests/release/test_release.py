"""Release-specific regressions: combined package, real tool loop, portable configuration."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_synthetic_real_tool_loop():
    spec = importlib.util.spec_from_file_location("synthetic_demo", ROOT / "examples/synthetic_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_demo()
    assert result["strict_correct"]
    assert result["final"]["decision"] == "ANSWER"
    assert result["tool_calls"] == 5


def test_configurable_attr_corr_environment(tmp_path):
    from verge.common import load_paths
    cfg = {key: str(tmp_path) for key in ["data_root", "processed_root", "results_root", "pretrained_root", "cache_root"]}
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert load_paths(path) == cfg


def test_self_hosted_api_example_defaults_to_no_clinical_authorization():
    from sonoharness.core.planner import APIConfig
    cfg = APIConfig.read(ROOT / "configs/api.example.json")
    assert not cfg.clinical_data_allowed
    assert cfg.base_url in cfg.approved_base_urls
    assert cfg.api_key_env == "ECHOMERIT_API_KEY"


def test_release_preserves_source_provenance():
    manifest = json.loads((ROOT / "docs/SOURCE_MANIFEST.json").read_text())
    assert {row["source"] for row in manifest["files"]} >= {"ultrasound-a2", "ultrasound-verge", "manuscript"}
    assert all(len(row["source_sha256"]) == 64 for row in manifest["files"])


def test_attr_corr_hook_uses_combined_runtime_protocol():
    from sonoharness.harness import CorrectionDecision, VerificationHarness
    from verge.harness.hook import VergeCorrectionHook

    evidence = {
        "evidence_id": "e1", "concept": "EF", "native_head": "EF",
        "value": 55.0, "unit": "%", "source_model": "panecho",
        "provenance": {"study_id": "synthetic_hook"},
    }
    hook = VergeCorrectionHook(cache_records=[{
        "study_key": "synthetic_hook", "model": "panecho", "native_head": "EF",
        "predicted_error": 5.5, "corrected_value": 49.5, "error_risk": 0.3,
    }])
    decision = hook.assess_and_correct(evidence, {"e1": evidence}, "What is the LVEF?")
    assert isinstance(decision, CorrectionDecision)
    harness = VerificationHarness(enabled=True, correction_hook=hook)
    harness.verify_tool_step(
        "predict_echo", {"model": "panecho", "concepts": ["EF"]},
        {"status": "ok", "evidence": [evidence]}, {"e1": evidence}, "What is the LVEF?",
    )
    assert evidence["raw_value"] == 55.0
    assert evidence["value"] == 49.5


def test_source_and_examples_are_not_excluded_by_gitignore():
    import subprocess

    candidates = []
    for directory in ["src", "scripts", "tests", "configs", "examples"]:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".sh"}:
                candidates.append(str(path.relative_to(ROOT)))
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"], cwd=ROOT,
        input="\n".join(candidates) + "\n", capture_output=True, text=True,
    )
    assert result.returncode in {0, 1}, result.stderr
    assert not result.stdout.strip(), "Release sources hidden by ignore rules:\n" + result.stdout
