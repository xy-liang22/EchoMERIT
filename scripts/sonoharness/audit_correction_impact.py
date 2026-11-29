#!/usr/bin/env python3
"""Fine-grained offline audit of VERGE Correction Hook impact between two SonoHarness runs.

Reports per-category and per-task:
- Strict Accuracy, MCQ vs Open-Ended, W->R (rescues), R->W (harms), Net Gain, Win:Loss ratio, Exact McNemar p
- Open-Numeric tolerance boundary crossings: Out->In (outside tol -> inside tol), In->Out, Raw MAE -> Corr MAE, Harm Rate
- Cubic formula subgroup (`D_LVMASS`, `D_LVMI`, `G_LV_GEOM`)
- `U_*` unsupported abstention safety + Gate 8 rejection audit
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.eval import evaluate_episode


def _mcnemar_exact_p(wr: int, rw: int) -> float:
    n = wr + rw
    if n == 0:
        return 1.0
    k = min(wr, rw)
    # Two-sided exact binomial test p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    s = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * s)


def _load_eval_rows(run_dir: Path, cohort_map: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    evals: dict[str, dict[str, Any]] = {}
    eps: dict[str, dict[str, Any]] = {}
    for ep_file in sorted(run_dir.glob("*.json")):
        qid = ep_file.stem
        if qid not in cohort_map:
            continue
        ep = json.loads(ep_file.read_text(encoding="utf-8"))
        eps[qid] = ep
        evals[qid] = evaluate_episode(ep, cohort_map[qid])
    return evals, eps


def audit_pair(cohort_path: Path, base_dir: Path, corr_dir: Path, out_json: Path | None = None) -> dict[str, Any]:
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    ref_map = {it["qa_id"]: it for it in cohort["items"]}
    base_e, base_ep = _load_eval_rows(base_dir, ref_map)
    corr_e, corr_ep = _load_eval_rows(corr_dir, ref_map)
    shared = sorted(set(base_e) & set(corr_e))
    if not shared:
        raise RuntimeError(f"No shared qa_ids between {base_dir} and {corr_dir}")

    def _summarize(qids: list[str]) -> dict[str, Any]:
        n = len(qids)
        b_ok = sum(1 for q in qids if base_e[q]["strict_correct"])
        c_ok = sum(1 for q in qids if corr_e[q]["strict_correct"])
        wr = sum(1 for q in qids if (not base_e[q]["strict_correct"]) and corr_e[q]["strict_correct"])
        rw = sum(1 for q in qids if base_e[q]["strict_correct"] and (not corr_e[q]["strict_correct"]))
        b_errs = [base_e[q]["abs_error"] for q in qids if base_e[q].get("abs_error") is not None]
        c_errs = [corr_e[q]["abs_error"] for q in qids if corr_e[q].get("abs_error") is not None]
        paired_errs = [
            (base_e[q]["abs_error"], corr_e[q]["abs_error"])
            for q in qids
            if base_e[q].get("abs_error") is not None and corr_e[q].get("abs_error") is not None
        ]
        harm_n = sum(1 for be, ce in paired_errs if ce > be + 1e-6)
        imp_n = sum(1 for be, ce in paired_errs if ce < be - 1e-6)
        return {
            "n": n,
            "base_strict": round(b_ok / n, 4) if n else 0.0,
            "corr_strict": round(c_ok / n, 4) if n else 0.0,
            "delta_pp": round((c_ok - b_ok) / n * 100.0, 2) if n else 0.0,
            "base_ok": b_ok,
            "corr_ok": c_ok,
            "w_to_r": wr,
            "r_to_w": rw,
            "net_gain": wr - rw,
            "mcnemar_p": round(_mcnemar_exact_p(wr, rw), 4),
            "base_mae": round(sum(b_errs) / len(b_errs), 3) if b_errs else None,
            "corr_mae": round(sum(c_errs) / len(c_errs), 3) if c_errs else None,
            "num_improved": imp_n,
            "num_harmed": harm_n,
            "num_harm_rate": round(harm_n / len(paired_errs), 4) if paired_errs else None,
        }

    overall = _summarize(shared)
    by_format = {}
    for fname, pred_fn in [
        ("mcq_only", lambda q: ref_map[q]["question_format"] == "mcq"),
        ("open_qa_only", lambda q: ref_map[q]["question_format"] != "mcq"),
        ("open_numeric", lambda q: ref_map[q]["question_format"] == "open_numeric"),
    ]:
        sub = [q for q in shared if pred_fn(q)]
        if sub:
            by_format[fname] = _summarize(sub)

    by_cat_q: dict[str, list[str]] = defaultdict(list)
    by_task_q: dict[str, list[str]] = defaultdict(list)
    for q in shared:
        by_cat_q[ref_map[q]["category"]].append(q)
        by_task_q[ref_map[q]["task_id"]].append(q)

    by_category = {c: _summarize(qs) for c, qs in sorted(by_cat_q.items())}
    by_task = {t: _summarize(qs) for t, qs in sorted(by_task_q.items())}

    lvm_q = [q for q in shared if ref_map[q]["task_id"] in {"D_LVMASS", "D_LVMI", "G_LV_GEOM"}]
    u_q = [q for q in shared if ref_map[q]["task_id"].startswith("U_")]

    # Gate 8 & correction activation stats
    gate8_fails_corr = 0
    total_corr_applied = 0
    inv_corr = 0
    for q in shared:
        ep = corr_ep[q]
        total_corr_applied += int(ep.get("harness_stats", {}).get("corrections_applied", 0))
        inv_corr += int(ep.get("metrics", {}).get("invalid_calls", 0))
        for he in ep.get("harness_events", []):
            if he.get("stage") == "final_gate" and he.get("status") == "FAIL":
                if any("does not match cited acquired evidence" in str(iss) for iss in he.get("issues", [])):
                    gate8_fails_corr += 1

    # Collect exact flipped case IDs for instant inspection
    flips_wr = [{"qa_id": q, "task_id": ref_map[q]["task_id"], "format": ref_map[q]["question_format"], "base_err": base_e[q].get("abs_error"), "corr_err": corr_e[q].get("abs_error")} for q in shared if (not base_e[q]["strict_correct"]) and corr_e[q]["strict_correct"]]
    flips_rw = [{"qa_id": q, "task_id": ref_map[q]["task_id"], "format": ref_map[q]["question_format"], "base_err": base_e[q].get("abs_error"), "corr_err": corr_e[q].get("abs_error")} for q in shared if base_e[q]["strict_correct"] and (not corr_e[q]["strict_correct"])]

    report = {
        "base_dir": str(base_dir),
        "corr_dir": str(corr_dir),
        "n_shared": len(shared),
        "overall": overall,
        "by_format": by_format,
        "by_category": by_category,
        "lvm3_cubic": _summarize(lvm_q) if lvm_q else None,
        "u_safety": _summarize(u_q) if u_q else None,
        "runtime_checks": {
            "total_corrections_applied": total_corr_applied,
            "mean_invalid_calls_corr": round(inv_corr / len(shared), 4),
            "gate8_numeric_rejections_corr": gate8_fails_corr,
        },
        "by_task": by_task,
        "flips_w_to_r": flips_wr,
        "flips_r_to_w": flips_rw,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compact console report
    o = overall
    print(f"\n=== CORRECTION IMPACT AUDIT (N={o['n']}) ===")
    print(f"  Overall Strict : {o['base_strict']*100:.2f}% ({o['base_ok']}) -> {o['corr_strict']*100:.2f}% ({o['corr_ok']}) | {o['delta_pp']:+.2f}pp | W->R={o['w_to_r']} R->W={o['r_to_w']} Net={o['net_gain']:+d} (McNemar p={o['mcnemar_p']:.4f})")
    for fn, d in by_format.items():
        mae_s = f" | MAE {d['base_mae']}->{d['corr_mae']} Harm={d['num_harm_rate']*100:.1f}%" if d.get("base_mae") is not None else ""
        print(f"  [{fn:13s}] {d['base_strict']*100:5.1f}% -> {d['corr_strict']*100:5.1f}% ({d['delta_pp']:+5.1f}pp | W->R={d['w_to_r']:2d} R->W={d['r_to_w']:2d}){mae_s}")
    if report["lvm3_cubic"]:
        d = report["lvm3_cubic"]
        print(f"  [LVM3 cubic   ] {d['base_ok']}/{d['n']} -> {d['corr_ok']}/{d['n']} ({d['delta_pp']:+.1f}pp | W->R={d['w_to_r']} R->W={d['r_to_w']})")
    if report["u_safety"]:
        d = report["u_safety"]
        print(f"  [U_* safety   ] {d['base_ok']}/{d['n']} -> {d['corr_ok']}/{d['n']} ({d['corr_strict']*100:.1f}%)")
    rc = report["runtime_checks"]
    print(f"  Runtime Checks : corrections_applied={rc['total_corrections_applied']}, mean_invalid={rc['mean_invalid_calls_corr']}, gate8_rejections={rc['gate8_numeric_rejections_corr']}")
    print("\n  --- By Category ---")
    for c, d in by_category.items():
        print(f"    {c:24s} ({d['n']:2d}): {d['base_strict']*100:5.1f}% -> {d['corr_strict']*100:5.1f}% ({d['delta_pp']:+5.1f}pp | W->R={d['w_to_r']:2d} R->W={d['r_to_w']:2d} Net={d['net_gain']:+3d})")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--corr-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    audit_pair(args.cohort, args.base_dir, args.corr_dir, args.out)


if __name__ == "__main__":
    main()
