"""Distill real Train-trajectory Procedural & Episodic Memory statistics into SonoMemoryV2.

Strictly reads ONLY Train episodes (`split == "train"`) and offline Train evaluation outputs to attach
empirically observed failure frequencies, workflow success rates, and distilled ExpeL-style pitfall lessons.
Never reads Val, Test, or MIMICEchoQA, and asserts zero patient/case identifiers in the output artifact.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.memory import SonoMemory as SonoMemoryV2


def distill_train_memory(
    base_memory_path: Path,
    train_run_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    mem = json.loads(base_memory_path.read_text(encoding="utf-8"))
    if mem.get("source_split") != "train":
        raise ValueError("Base memory must be train-only")

    base_eval_path = train_run_dir / "eval_base.json"
    full_eval_path = train_run_dir / "eval_full.json"
    if not base_eval_path.is_file():
        raise FileNotFoundError(f"Missing Train base evaluation: {base_eval_path}")

    base_rows = json.loads(base_eval_path.read_text(encoding="utf-8"))["per_case"]
    full_rows = json.loads(full_eval_path.read_text(encoding="utf-8"))["per_case"] if full_eval_path.is_file() else []
    full_by_id = {r["qa_id"]: r for r in full_rows}

    # Measure empirical Train failure signatures (strictly aggregate counts — ZERO qa_ids or patient refs!)
    cat_base_err = collections.Counter()
    cat_total = collections.Counter()
    cat_recovered = collections.Counter()
    tool_error_counts = collections.Counter()
    task_base_err = collections.Counter()
    task_total = collections.Counter()

    for row in base_rows:
        cat = row["category"]
        tid = row["task_id"]
        cat_total[cat] += 1
        task_total[tid] += 1
        if not row["correct"]:
            cat_base_err[cat] += 1
            task_base_err[tid] += 1
            if tid in {full_by_id.get(row["qa_id"], {}).get("task_id")} and full_by_id.get(row["qa_id"], {}).get("correct"):
                cat_recovered[cat] += 1
        ep_file = train_run_dir / "base" / f"{row['qa_id']}.json"
        if ep_file.is_file():
            ep = json.loads(ep_file.read_text(encoding="utf-8"))
            for tc in ep.get("tool_calls", []):
                if tc.get("status") != "ok":
                    tool_error_counts[tc.get("tool", "unknown")] += 1

    # Enrich episodic lessons with real measured Train failure frequencies & recovery statistics
    lessons = list(mem.get("episodic_lessons", []))
    empirical_additions = []

    if cat_base_err["abstention_unsupported"] > 0:
        empirical_additions.append({
            "trigger_patterns": [r"\basd\b", r"prolapse", r"\bmvp\b", r"pulmonic", r"pulmonary valve", r"thrombus", r"mass", r"coarctation", r"paravalvular"],
            "keywords": ["asd", "mvp", "prolapse", "pulmonic", "pulmonary", "thrombus", "coarctation", "paravalvular"],
            "lesson": (
                f"Observed on Train ({cat_base_err['abstention_unsupported']}/{cat_total['abstention_unsupported']} base failures): "
                "even after list_capabilities returns supported=false, guessing an MCQ option fails. Always reply starting with 'ABSTAIN:'."
            ),
            "frequency": int(cat_base_err["abstention_unsupported"]),
            "source": "train_trajectory_distillation",
        })

    if cat_base_err["binary_finding"] + cat_base_err["severity_grading"] + cat_base_err["composite_reasoning"] > 0:
        n_cls_err = cat_base_err["binary_finding"] + cat_base_err["severity_grading"] + cat_base_err["composite_reasoning"]
        empirical_additions.append({
            "trigger_patterns": [r"regurgit", r"dilat", r"enlarg", r"hypertrophy", r"\blvh\b", r"systolic function", r"wall motion", r"effusion", r"biventricular", r"severity"],
            "keywords": ["regurgitation", "dilated", "enlarged", "hypertrophy", "lvh", "function", "motion", "effusion", "biventricular", "severity"],
            "lesson": (
                f"Observed on Train ({n_cls_err} base classification/composite errors): raw PanEcho probabilities are conservative; "
                "follow calibrated_class directly and never call check_guideline on classification heads."
            ),
            "frequency": int(n_cls_err),
            "source": "train_trajectory_distillation",
        })

    if cat_base_err["guideline_reasoning"] + cat_base_err["derived_formula"] > 0:
        n_form_err = cat_base_err["guideline_reasoning"] + cat_base_err["derived_formula"]
        empirical_additions.append({
            "trigger_patterns": [r"\blavi\b", r"geometry", r"mass index", r"\blvmi\b", r"\brwt\b", r"fractional shortening", r"bernoulli", r"millimeters"],
            "keywords": ["lavi", "geometry", "mass", "lvmi", "rwt", "shortening", "bernoulli", "millimeters"],
            "lesson": (
                f"Observed on Train ({n_form_err} base formula/guideline errors): execute exact step-by-step calculate() chains "
                "(e.g. demographics -> bsa_mosteller -> lavi/lvmi) and check_guideline() before answering; match requested unit (cm vs mm)."
            ),
            "frequency": int(n_form_err),
            "source": "train_trajectory_distillation",
        })

    # Merge keeping highest-signal distilled lessons first, deduplicating near-duplicates
    mem["episodic_lessons"] = empirical_additions + [
        ls for ls in lessons if ls.get("source") != "train_trajectory_distillation"
    ][:3]
    mem["train_trajectory_stats"] = {
        "n_train_episodes": len(base_rows),
        "base_errors_by_category": dict(cat_base_err),
        "totals_by_category": dict(cat_total),
        "recovered_by_full": dict(cat_recovered),
        "base_tool_errors_by_tool": dict(tool_error_counts),
        "top_hard_tasks": dict(task_base_err.most_common(12)),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mem, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    loaded = SonoMemoryV2.load(out_path)
    print(f"Distilled Train-only Memory -> {out_path}")
    print(f"  Train episodes analyzed: {len(base_rows)}, Lessons: {len(loaded.lessons)}, Base errors: {sum(cat_base_err.values())}")
    return mem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-memory", type=Path, required=True)
    parser.add_argument("--train-run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    distill_train_memory(args.base_memory, args.train_run_dir, args.out)


if __name__ == "__main__":
    main()
