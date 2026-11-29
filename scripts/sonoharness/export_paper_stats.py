#!/usr/bin/env python3
"""Programmatic Paper Results & Statistical Test Exporter for SonoHarness + VERGE.

Reads immutable RobUS episode/evaluation JSONs directly (zero hand-copying) and computes:
  - Overall Answer Accuracy, Strict Concept-Grounded Accuracy, Citation Grounding, Concept Grounding
  - Missing-episode completeness check (n_missing)
  - Per-category, per-format (MCQ vs Open-Ended), and Seen / Unseen-Answerable / Unseen-Abstention breakdowns
  - Exact two-sided McNemar p-values on paired cohorts
  - Patient-clustered bootstrap 95% confidence intervals (B=5000, deterministic seed)
  - Optional exposure-stratified breakdown on Test242 (Full vs Strictly Unexposed subset)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sonoharness.eval.scorer import ALL_HELD_OUT_TASKS, aggregate_evaluations, evaluate_episode, make_missing_episode_eval


def exact_mcnemar_p(w2r: int, r2w: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (w2r, r2w)."""
    n = w2r + r2w
    if n == 0:
        return 1.0
    k = min(w2r, r2w)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def patient_cluster_bootstrap_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]] | None,
    qid_to_patient: dict[str, str],
    *,
    metric_key: str = "strict_correct",
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """Patient-clustered bootstrap 95% CI for accuracy (or paired delta B - A if rows_b provided)."""
    by_pat_a: dict[str, list[int]] = collections.defaultdict(list)
    by_pat_b: dict[str, list[int]] = collections.defaultdict(list)
    map_b = {r["qa_id"]: r for r in rows_b} if rows_b is not None else None
    for ra in rows_a:
        qid = ra["qa_id"]
        if map_b is not None and qid not in map_b:
            continue
        pat = qid_to_patient.get(qid, qid)
        by_pat_a[pat].append(1 if ra.get(metric_key) else 0)
        if map_b is not None:
            by_pat_b[pat].append(1 if map_b[qid].get(metric_key) else 0)

    pats = sorted(by_pat_a.keys())
    if not pats:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals: list[float] = []
    n_p = len(pats)
    for _ in range(n_boot):
        s_a, s_b, tot = 0, 0, 0
        for _ in range(n_p):
            p = pats[rng.randrange(n_p)]
            la = by_pat_a[p]
            s_a += sum(la)
            tot += len(la)
            if map_b is not None:
                s_b += sum(by_pat_b[p])
        if tot == 0:
            continue
        if map_b is not None:
            vals.append((s_b - s_a) / tot)
        else:
            vals.append(s_a / tot)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return (round(lo * 100.0, 2), round(hi * 100.0, 2))


def score_arm_dir(
    arm_dir: Path,
    cohort_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-evaluate every item in `cohort_items` against saved episode JSONs using current scorer."""
    rows: list[dict[str, Any]] = []
    for ref in sorted(cohort_items, key=lambda x: x["qa_id"]):
        ep_path = arm_dir / f"{ref['qa_id']}.json"
        if not ep_path.is_file():
            rows.append(make_missing_episode_eval(ref))
            continue
        ep = json.loads(ep_path.read_text(encoding="utf-8"))
        rows.append(evaluate_episode(ep, ref))
    summary = aggregate_evaluations(rows)

    # Split Unseen into Answerable vs Abstention to avoid Simpson's paradox
    unseen_ans = [r for r in rows if r["task_id"] in ALL_HELD_OUT_TASKS and r["detail"].get("expected_decision") == "ANSWER"]
    unseen_abs = [r for r in rows if r["task_id"] in ALL_HELD_OUT_TASKS and r["detail"].get("expected_decision") == "ABSTAIN"]
    summary["unseen_split"] = {
        "answerable": {
            "n": len(unseen_ans),
            "acc": round(sum(r["correct"] for r in unseen_ans) / max(1, len(unseen_ans)), 4),
            "strict_acc": round(sum(r["strict_correct"] for r in unseen_ans) / max(1, len(unseen_ans)), 4),
        },
        "abstention": {
            "n": len(unseen_abs),
            "acc": round(sum(r["correct"] for r in unseen_abs) / max(1, len(unseen_abs)), 4),
            "strict_acc": round(sum(r["strict_correct"] for r in unseen_abs) / max(1, len(unseen_abs)), 4),
        },
    }
    return rows, summary


def paired_comparison(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    qid_to_patient: dict[str, str],
    *,
    metric_key: str = "strict_correct",
    n_boot: int = 5000,
) -> dict[str, Any]:
    map_a = {r["qa_id"]: r for r in rows_a}
    map_b = {r["qa_id"]: r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    w2r = sum(1 for q in common if (not map_a[q][metric_key]) and map_b[q][metric_key])
    r2w = sum(1 for q in common if map_a[q][metric_key] and (not map_b[q][metric_key]))
    acc_a = sum(1 for q in common if map_a[q][metric_key]) / max(1, len(common))
    acc_b = sum(1 for q in common if map_b[q][metric_key]) / max(1, len(common))
    p_val = exact_mcnemar_p(w2r, r2w)
    ci_lo, ci_hi = patient_cluster_bootstrap_ci(rows_a, rows_b, qid_to_patient, metric_key=metric_key, n_boot=n_boot)
    return {
        "n_paired": len(common),
        "metric": metric_key,
        "base_pct": round(acc_a * 100.0, 2),
        "new_pct": round(acc_b * 100.0, 2),
        "delta_pp": round((acc_b - acc_a) * 100.0, 2),
        "w2r": w2r,
        "r2w": r2w,
        "net": w2r - r2w,
        "mcnemar_p": round(p_val, 6),
        "bootstrap_95ci_pp": [ci_lo, ci_hi],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs of label=path_to_arm_dir")
    parser.add_argument("--pairs", nargs="*", default=[], help="Paired comparisons labelA:labelB")
    parser.add_argument("--metric", choices=["strict_correct", "correct"], default="strict_correct")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    items = cohort["items"]
    qid_to_pat = {
        it["qa_id"]: str(it.get("patient_ref") or it.get("parent_study_handle") or it.get("study_handle") or it["qa_id"])
        for it in items
    }

    all_rows: dict[str, list[dict[str, Any]]] = {}
    all_summaries: dict[str, dict[str, Any]] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise ValueError(f"Expected label=path, got {spec!r}")
        label, p_str = spec.split("=", 1)
        rows, summ = score_arm_dir(Path(p_str), items)
        ci_lo, ci_hi = patient_cluster_bootstrap_ci(rows, None, qid_to_pat, metric_key=args.metric, n_boot=args.n_boot)
        summ["overall"][f"{args.metric}_95ci_pct"] = [ci_lo, ci_hi]
        all_rows[label] = rows
        all_summaries[label] = summ
        o = summ["overall"]
        ua = summ["unseen_split"]["answerable"]
        print(
            f"{label:32s} | N={o['n']:3d} (miss={o['n_missing']}) | Ans={o['accuracy']*100:5.2f}% | "
            f"Strict={o['strict_accuracy']*100:5.2f}% (95%CI [{ci_lo:5.2f}, {ci_hi:5.2f}]) | "
            f"ConcG={o['concept_grounded_rate']*100:5.1f}% | UnseenAns={ua['strict_acc']*100:5.1f}%({ua['n']}) | "
            f"Calls={o['mean_tool_calls']:.2f} Inv={o['mean_invalid_calls']:.2f}"
        )

    pair_out: dict[str, Any] = {}
    if args.pairs:
        print("\n--- Paired McNemar & Patient-Cluster Bootstrap 95% CI ---")
    for pspec in args.pairs:
        la, lb = pspec.split(":", 1)
        res = paired_comparison(all_rows[la], all_rows[lb], qid_to_pat, metric_key=args.metric, n_boot=args.n_boot)
        pair_out[f"{la}_vs_{lb}"] = res
        print(
            f"  {la} -> {lb}: {res['base_pct']:.2f}% -> {res['new_pct']:.2f}% ({res['delta_pp']:+.2f}pp, "
            f"95%CI [{res['bootstrap_95ci_pp'][0]:+.2f}, {res['bootstrap_95ci_pp'][1]:+.2f}]) | "
            f"W->R={res['w2r']}, R->W={res['r2w']} | McNemar p={res['mcnemar_p']:.5f}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"cohort": str(args.cohort), "summaries": all_summaries, "paired": pair_out}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
