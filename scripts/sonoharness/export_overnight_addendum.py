#!/usr/bin/env python3
"""Overnight Addendum Privacy-Safe Stats Aggregator & Ledger Generator (EchoMERIT / SonoHarness).

Reads ONLY immutable RobUS episode directories under `stage4_blind_test_v1/`, `phase_r2_grpo_v5/`,
`val_zeroshot_full210_v1/`, and `overnight_addendum_v1/`, NEVER modifies any existing snapshot in
`stage4_stats_snapshot/` or `val_stats_snapshot/`, writes per-task privacy-checked JSONs into
`--out-dir` (default: `overnight_addendum/`), and renders `OVERNIGHT_ADDENDUM_LEDGER.md`.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/sonoharness"))

from export_paper_stats import exact_mcnemar_p, paired_comparison, patient_cluster_bootstrap_ci, score_arm_dir

FORBIDDEN_PRIVACY_RE = re.compile(r"\b(patient_ref|subject_id|per_case|study_handle|dicom_path|hadm_id)\b")


def _assert_privacy_clean(text: str, label: str) -> None:
    m = FORBIDDEN_PRIVACY_RE.search(text)
    if m:
        raise RuntimeError(f"PRIVACY VIOLATION in {label}: forbidden token '{m.group(0)}' detected!")


def _write_clean_json(path: Path, obj: Any) -> None:
    txt = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _assert_privacy_clean(txt, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8")


def _gpu_manifest() -> dict[str, Any]:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else raw,
            "gpu_memory_total": parts[1] if len(parts) > 1 else "",
            "driver_version": parts[2] if len(parts) > 2 else "",
        }
    except Exception:
        return {"gpu_name": "unknown"}


def _subset_metrics(rows: list[dict[str, Any]], qid_to_pat: dict[str, str]) -> dict[str, Any]:
    ans_rows = [r for r in rows if (r.get("detail") or {}).get("expected_decision") == "ANSWER"]
    abs_rows = [r for r in rows if (r.get("detail") or {}).get("expected_decision") == "ABSTAIN"]
    false_abs = sum(1 for r in ans_rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
    true_abs = sum(1 for r in abs_rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
    out: dict[str, Any] = {
        "answerable": {
            "n": len(ans_rows),
            "ans_acc_pct": round(100.0 * sum(1 for r in ans_rows if r["correct"]) / max(1, len(ans_rows)), 2),
            "strict_acc_pct": round(100.0 * sum(1 for r in ans_rows if r["strict_correct"]) / max(1, len(ans_rows)), 2),
            "false_abstain_n": false_abs,
            "false_abstain_pct": round(100.0 * false_abs / max(1, len(ans_rows)), 2),
        },
        "abstention_u": {
            "n": len(abs_rows),
            "true_abstain_n": true_abs,
            "true_abstain_pct": round(100.0 * true_abs / max(1, len(abs_rows)), 2),
        },
    }
    if ans_rows:
        lo, hi = patient_cluster_bootstrap_ci(ans_rows, None, qid_to_pat, metric_key="strict_correct", n_boot=5000)
        out["answerable"]["strict_correct_95ci_pct"] = [lo, hi]
    return out


def _eval_arm_set(
    cohort_path: Path,
    arm_dirs: dict[str, Path],
    pairs: list[tuple[str, str]],
    *,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    items = cohort["items"]
    qid_to_pat = {
        it["qa_id"]: str(it.get("patient_ref") or it.get("parent_study_handle") or it.get("study_handle") or it["qa_id"])
        for it in items
    }
    all_rows: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    status_by_arm: dict[str, str] = {}

    for label, pdir in arm_dirs.items():
        if not pdir.is_dir():
            status_by_arm[label] = "MISSING_DIR"
            continue
        rows, summ = score_arm_dir(pdir, items)
        n_miss = int(summ["overall"].get("n_missing", 0))
        lo, hi = patient_cluster_bootstrap_ci(rows, None, qid_to_pat, metric_key="strict_correct", n_boot=5000)
        summ["overall"]["strict_correct_95ci_pct"] = [lo, hi]
        summ["decision_split"] = _subset_metrics(rows, qid_to_pat)
        # Extra LLM verifier stats if present
        ver_calls, ver_rejs, ver_secs = [], [], []
        for ref in items:
            ep_p = pdir / f"{ref['qa_id']}.json"
            if ep_p.is_file():
                m = (json.loads(ep_p.read_text(encoding="utf-8")).get("metrics") or {})
                if "verifier_calls" in m:
                    ver_calls.append(float(m.get("verifier_calls", 0)))
                    ver_rejs.append(float(m.get("verifier_rejections", 0)))
                    ver_secs.append(float(m.get("verifier_seconds", 0.0)))
        if ver_calls:
            summ["llm_verifier_stats"] = {
                "mean_verifier_calls": round(float(np.mean(ver_calls)), 3),
                "mean_verifier_rejections": round(float(np.mean(ver_rejs)), 3),
                "mean_verifier_seconds": round(float(np.mean(ver_secs)), 3),
            }
        all_rows[label] = rows
        summaries[label] = summ
        status_by_arm[label] = "DONE" if n_miss == 0 else f"PARTIAL(miss={n_miss})"

    paired: dict[str, Any] = {}
    for la, lb in pairs:
        if la in all_rows and lb in all_rows:
            paired[f"{la}_vs_{lb}"] = paired_comparison(
                all_rows[la], all_rows[lb], qid_to_pat, metric_key="strict_correct", n_boot=5000
            )
            # Also paired comparison on Answerable subset
            ans_a = [r for r in all_rows[la] if (r.get("detail") or {}).get("expected_decision") == "ANSWER"]
            ans_b = [r for r in all_rows[lb] if (r.get("detail") or {}).get("expected_decision") == "ANSWER"]
            if ans_a and len(ans_a) < len(all_rows[la]):
                paired[f"{la}_vs_{lb}__answerable"] = paired_comparison(
                    ans_a, ans_b, qid_to_pat, metric_key="strict_correct", n_boot=5000
                )

    return {
        "cohort_name": cohort_path.name,
        "n_expected": len(items),
        "manifest": manifest,
        "arm_status": status_by_arm,
        "summaries": summaries,
        "paired": paired,
    }


def _mimicechoqa_decomp(cohort_path: Path, arm_dirs: dict[str, Path]) -> dict[str, Any]:
    from sonoharness.tools.catalog import detect_unsupported_concepts

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    items = cohort["items"]
    uncov_ids = set()
    uncov_by_cat: dict[str, int] = collections.Counter()
    peric_ids = set()
    for it in items:
        if detect_unsupported_concepts(it["question"]):
            uncov_ids.add(it["qa_id"])
            uncov_by_cat[str(it.get("category") or "other")] += 1
        if str(it.get("category") or "").lower() == "pericardium":
            peric_ids.add(it["qa_id"])
    cov_ids = {it["qa_id"] for it in items} - uncov_ids

    out_arms: dict[str, Any] = {}
    for label, pdir in arm_dirs.items():
        if not pdir.is_dir():
            continue
        rows, _ = score_arm_dir(pdir, items)
        by_q = {r["qa_id"]: r for r in rows}
        tot_abs = sum(1 for r in rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
        answered = [r for r in rows if (r.get("detail") or {}).get("actual_decision") != "ABSTAIN"]
        cov_rows = [by_q[q] for q in cov_ids]
        cov_abs = sum(1 for r in cov_rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
        cov_ans = [r for r in cov_rows if (r.get("detail") or {}).get("actual_decision") != "ABSTAIN"]
        uncov_rows = [by_q[q] for q in uncov_ids]
        uncov_abs = sum(1 for r in uncov_rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
        peric_rows = [by_q[q] for q in peric_ids]
        peric_abs = sum(1 for r in peric_rows if (r.get("detail") or {}).get("actual_decision") == "ABSTAIN")
        out_arms[label] = {
            "overall_acc_pct": round(100.0 * sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 2),
            "overall_strict_pct": round(100.0 * sum(1 for r in rows if r["strict_correct"]) / max(1, len(rows)), 2),
            "total_abstained": tot_abs,
            "answered_count": len(answered),
            "answered_acc_pct": round(100.0 * sum(1 for r in answered if r["correct"]) / max(1, len(answered)), 2),
            "covered_n": len(cov_rows),
            "covered_acc_pct": round(100.0 * sum(1 for r in cov_rows if r["correct"]) / max(1, len(cov_rows)), 2),
            "covered_abstained": cov_abs,
            "covered_answered_acc_pct": round(100.0 * sum(1 for r in cov_ans if r["correct"]) / max(1, len(cov_ans)), 2),
            "uncovered_n": len(uncov_rows),
            "uncovered_abstain_rate_pct": round(100.0 * uncov_abs / max(1, len(uncov_rows)), 2),
            "pericardium_n": len(peric_rows),
            "pericardium_acc_pct": round(100.0 * sum(1 for r in peric_rows if r["correct"]) / max(1, len(peric_rows)), 2),
            "pericardium_abstained": peric_abs,
        }
    return {
        "schema_version": "sonoharness.mimicechoqa_decomp.v1",
        "total_cases": len(items),
        "uncovered_concept_cases": len(uncov_ids),
        "covered_concept_cases": len(cov_ids),
        "uncovered_by_category": dict(sorted(uncov_by_cat.items())),
        "arms": out_arms,
    }


def _fmt_arm_row(label: str, doc: dict[str, Any]) -> str:
    s = doc["summaries"].get(label)
    if not s:
        return f"| `{label}` | — | — | — | — | — | — | `{doc['arm_status'].get(label, 'PENDING')}` |"
    o = s["overall"]
    ci = o.get("strict_correct_95ci_pct", [0.0, 0.0])
    ds = s.get("decision_split", {})
    ans_sub = ds.get("answerable", {})
    u_sub = ds.get("abstention_u", {})
    u_str = f"{u_sub.get('true_abstain_pct', 0.0):.1f}% ({u_sub.get('true_abstain_n', 0)}/{u_sub.get('n', 0)})" if u_sub.get("n", 0) > 0 else "—"
    ans_str = f"{ans_sub.get('strict_acc_pct', 0.0):.2f}% ({ans_sub.get('n', 0)})" if ans_sub.get("n", 0) > 0 else "—"
    st = doc["arm_status"].get(label, "DONE")
    return (
        f"| `{label}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | "
        f"`[{ci[0]:.2f}, {ci[1]:.2f}]` | `{ans_str}` | `{u_str}` | "
        f"`{o['concept_grounded_rate']*100:.1f}%` | `{o['mean_tool_calls']:.2f} / {o['mean_invalid_calls']:.2f}` | `{st}` |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()

    DATA = args.data_root
    DS = DATA / "processed/a2/datasets/sonoechobench_v1"
    S4 = DATA / "results/a2/SONOHARNESS-V2/stage4_blind_test_v1"
    VAL_ZS = DATA / "results/a2/SONOHARNESS-V2/val_zeroshot_full210_v1"
    GRPO_V5 = DATA / "results/a2/SONOHARNESS-V2/phase_r2_grpo_v5"
    ADD = DATA / "results/a2/SONOHARNESS-V2/overnight_addendum_v1"
    FINETUNED = DATA / "models/finetuned/a2/overnight_paw_ctrl_v1"

    gpu = _gpu_manifest()
    now_cst = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M CST")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    task_status: dict[str, str] = {}
    md_lines: list[str] = [
        "# EchoMERIT / SonoHarness — 通宵补充实验实时总账（Overnight Addendum Ledger）",
        "",
        f"> **最后刷新时间**：`{now_cst}` | **硬件 SKU**：`{gpu.get('gpu_name')} ({gpu.get('gpu_memory_total')}, Driver {gpu.get('driver_version')})`",
        "> **安全与完整性保证**：原有 `stage4_stats_snapshot/` 与 `val_stats_snapshot/` 100% 保持原样未修改；本总账及 `docs/sonoharness/overnight_addendum/*.json` 均通过零患者字段隐私校验。",
        "",
    ]

    # ---------- B0: Uncached E2E Timing ----------
    b0_src = ADD / "b0_h4_uncached_e2e_timing.json"
    if b0_src.is_file():
        b0_doc = json.loads(b0_src.read_text(encoding="utf-8"))
        _write_clean_json(args.out_dir / "h4_uncached_e2e_timing.json", b0_doc)
        task_status["B0"] = f"DONE (N={b0_doc.get('n_studies', 0)} studies)"
        e2e = b0_doc.get("true_uncached_e2e_first_question_s", {})
        dec = b0_doc.get("dicom_decode_s", {})
        pan = b0_doc.get("panecho_extract_s", {})
        ep = b0_doc.get("echoprime_extract_s", {})
        vg = b0_doc.get("verge_5fold_all_called_heads_ms", {})
        llm = b0_doc.get("llm_agent_planning_s", {})
        md_lines.extend([
            "## B0. 硬件 SKU 与 5 例未见 10-Clip Study 真实无缓存端到端首问时延",
            "",
            "| 阶段 | Mean ± SD | Median | P90 | 备注 |",
            "|---|---:|---:|---:|---|",
            f"| DICOM 多帧解码 (10 clips) | `{dec.get('mean',0):.2f} ± {dec.get('std',0):.2f} s` | `{dec.get('median',0):.2f} s` | `{dec.get('p90',0):.2f} s` | 无预缓存真读盘 |",
            f"| PanEcho 40 头 + 归因提取 | `{pan.get('mean',0):.2f} ± {pan.get('std',0):.2f} s` | `{pan.get('median',0):.2f} s` | `{pan.get('p90',0):.2f} s` | 全 10 clips |",
            f"| EchoPrime 21 表型 + 检索 | `{ep.get('mean',0):.2f} ± {ep.get('std',0):.2f} s` | `{ep.get('median',0):.2f} s` | `{ep.get('p90',0):.2f} s` | 全 10 clips |",
            f"| 5-Fold ZeroRGB-Attr (全需调用头) | `{vg.get('mean',0):.2f} ± {vg.get('std',0):.2f} ms` | `{vg.get('median',0):.2f} ms` | `{vg.get('p90',0):.2f} ms` | 平均调用 `{b0_doc.get('mean_verge_heads_called',0)}` 头，占 E2E `{b0_doc.get('verge_share_of_e2e_pct',0):.3f}%` |",
            f"| Qwen3-8B (`F7 upd20`) 现场规划 | `{llm.get('mean',0):.2f} ± {llm.get('std',0):.2f} s` | `{llm.get('median',0):.2f} s` | `{llm.get('p90',0):.2f} s` | 单进程同卡串联 |",
            f"| **真实无缓存端到端首问总耗时** | **`{e2e.get('mean',0):.2f} ± {e2e.get('std',0):.2f} s`** | **`{e2e.get('median',0):.2f} s`** | **`{e2e.get('p90',0):.2f} s`** | `precache_used=False` |",
            "",
        ])
    else:
        task_status["B0"] = "PENDING"

    # ---------- A1: DeepSeek External MIMICEchoQA 622 ----------
    a1_arms = {
        "deepseek_base": ADD / "mimicechoqa_622/deepseek_noverge/base",
        "deepseek_full_none": ADD / "mimicechoqa_622/deepseek_noverge/full",
        "deepseek_full_verge": ADD / "mimicechoqa_622/deepseek_verge/full",
    }
    if any(p.is_dir() for p in a1_arms.values()):
        a1_doc = _eval_arm_set(
            DS / "external_mimicechoqa/mimicechoqa_cohort_622.json",
            a1_arms,
            [
                ("deepseek_base", "deepseek_full_none"),
                ("deepseek_full_none", "deepseek_full_verge"),
                ("deepseek_base", "deepseek_full_verge"),
            ],
            manifest={"model": "deepseek-v4.1-flash", "benchmark": "mimicechoqa_622", "gpu": gpu},
        )
        a1_dec = _mimicechoqa_decomp(DS / "external_mimicechoqa/mimicechoqa_cohort_622.json", a1_arms)
        _write_clean_json(args.out_dir / "a1_deepseek_mimicechoqa_622.json", a1_doc)
        _write_clean_json(args.out_dir / "a1_deepseek_mimicechoqa_decomposition.json", a1_dec)
        all_done = all(v == "DONE" for v in a1_doc["arm_status"].values())
        task_status["A1"] = "DONE (miss=0)" if all_done else f"PARTIAL ({a1_doc['arm_status']})"
        md_lines.extend([
            "## A1. `DeepSeek-V4.1-Flash` — External `MIMICEchoQA (622)` 三臂",
            "",
            "| Arm | `Ans / Strict` | 95% CI | 覆盖 568 | 未覆盖 54 安全拒答 | `Pericardium` (82) | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
        ])
        for k in ["deepseek_base", "deepseek_full_none", "deepseek_full_verge"]:
            s = a1_doc["summaries"].get(k)
            dc = a1_dec["arms"].get(k, {})
            if s:
                o = s["overall"]
                ci = o["strict_correct_95ci_pct"]
                md_lines.append(
                    f"| `{k}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | `[{ci[0]:.2f}, {ci[1]:.2f}]` | "
                    f"`{dc.get('covered_acc_pct',0):.2f}%` | `{dc.get('uncovered_abstain_rate_pct',0):.1f}%` | "
                    f"`{dc.get('pericardium_acc_pct',0):.1f}% ({dc.get('pericardium_abstained',0)} abs)` | "
                    f"`{o['mean_tool_calls']:.2f} / {o['mean_invalid_calls']:.2f}` | `{a1_doc['arm_status'][k]}` |"
                )
        for pk, pv in a1_doc["paired"].items():
            if "__answerable" not in pk:
                md_lines.append(f"- `{pk}`: `{pv['base_pct']:.2f}% -> {pv['new_pct']:.2f}% ({pv['delta_pp']:+.2f}pp, W->R={pv['w2r']}, R->W={pv['r2w']}, p={pv['mcnemar_p']:.5f})`")
        md_lines.append("")
    else:
        task_status["A1"] = "PENDING"

    # ---------- A2: DeepSeek Single-Video Test v2 (140) ----------
    a2_arms = {
        "deepseek_base": ADD / "sv_test140/deepseek_noverge/base",
        "deepseek_full_none": ADD / "sv_test140/deepseek_noverge/full",
        "deepseek_full_verge": ADD / "sv_test140/deepseek_verge/full",
    }
    if any(p.is_dir() for p in a2_arms.values()):
        a2_doc = _eval_arm_set(
            DS / "single_video_v2/cohorts/sv_test_v2.json",
            a2_arms,
            [
                ("deepseek_base", "deepseek_full_none"),
                ("deepseek_full_none", "deepseek_full_verge"),
                ("deepseek_base", "deepseek_full_verge"),
            ],
            manifest={"model": "deepseek-v4.1-flash", "benchmark": "sv_test_v2_140", "gpu": gpu},
        )
        _write_clean_json(args.out_dir / "a2_deepseek_sv_test140.json", a2_doc)
        all_done = all(v == "DONE" for v in a2_doc["arm_status"].values())
        task_status["A2"] = "DONE (miss=0)" if all_done else f"PARTIAL ({a2_doc['arm_status']})"
        md_lines.extend([
            "## A2. `DeepSeek-V4.1-Flash` — `Single-Video Test v2 (140)` 三臂",
            "",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable` | `U_* (20)` 拒答 | `ConcG` | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
            *[_fmt_arm_row(k, a2_doc) for k in ["deepseek_base", "deepseek_full_none", "deepseek_full_verge"]],
        ])
        for pk, pv in a2_doc["paired"].items():
            if "__answerable" not in pk:
                md_lines.append(f"- `{pk}`: `{pv['base_pct']:.2f}% -> {pv['new_pct']:.2f}% ({pv['delta_pp']:+.2f}pp, W->R={pv['w2r']}, R->W={pv['r2w']}, p={pv['mcnemar_p']:.5f})`")
        md_lines.append("")
    else:
        task_status["A2"] = "PENDING"

    # ---------- A3: DeepSeek Text Test v2 (500) ----------
    a3_arms = {
        "deepseek_base": ADD / "text_test500/deepseek_noverge/base",
        "deepseek_full": ADD / "text_test500/deepseek_noverge/full",
    }
    if any(p.is_dir() for p in a3_arms.values()):
        a3_doc = _eval_arm_set(
            DS / "text_reasoning_v2/cohorts/text_test_v2.json",
            a3_arms,
            [("deepseek_base", "deepseek_full")],
            manifest={"model": "deepseek-v4.1-flash", "benchmark": "text_test_v2_500", "gpu": gpu},
        )
        _write_clean_json(args.out_dir / "a3_deepseek_text_test500.json", a3_doc)
        all_done = all(v == "DONE" for v in a3_doc["arm_status"].values())
        task_status["A3"] = "DONE (miss=0)" if all_done else f"PARTIAL ({a3_doc['arm_status']})"
        md_lines.extend([
            "## A3. `DeepSeek-V4.1-Flash` — `Text Test v2 (500)` 双臂",
            "",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable (450)` | `U_* (50)` 拒答 | `ConcG` | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
            *[_fmt_arm_row(k, a3_doc) for k in ["deepseek_base", "deepseek_full"]],
        ])
        for pk, pv in a3_doc["paired"].items():
            md_lines.append(f"- `{pk}`: `{pv['base_pct']:.2f}% -> {pv['new_pct']:.2f}% ({pv['delta_pp']:+.2f}pp, W->R={pv['w2r']}, R->W={pv['r2w']}, p={pv['mcnemar_p']:.5f})`")
        md_lines.append("")
    else:
        task_status["A3"] = "PENDING"

    # ---------- A4: Frontier Spatial Test v2 (45) ----------
    a4_arms = {
        "qwen38_base": ADD / "spatial_test45/qwen38_noverge/base",
        "qwen38_full_none": ADD / "spatial_test45/qwen38_noverge/full",
        "qwen38_full_dyn3d": ADD / "spatial_test45/qwen38_dyn3d/full",
        "deepseek_base": ADD / "spatial_test45/deepseek_noverge/base",
        "deepseek_full_none": ADD / "spatial_test45/deepseek_noverge/full",
        "deepseek_full_dyn3d": ADD / "spatial_test45/deepseek_dyn3d/full",
    }
    if any(p.is_dir() for p in a4_arms.values()):
        a4_doc = _eval_arm_set(
            DS / "spatial_v2/cohorts/spatial_test_v2.json",
            a4_arms,
            [
                ("qwen38_base", "qwen38_full_none"),
                ("qwen38_full_none", "qwen38_full_dyn3d"),
                ("qwen38_base", "qwen38_full_dyn3d"),
                ("deepseek_base", "deepseek_full_none"),
                ("deepseek_full_none", "deepseek_full_dyn3d"),
                ("deepseek_base", "deepseek_full_dyn3d"),
            ],
            manifest={"models": ["qwen3.8-flash-next-q2_0", "deepseek-v4.1-flash"], "benchmark": "spatial_test_v2_45", "gpu": gpu},
        )
        _write_clean_json(args.out_dir / "a4_frontier_spatial_test45.json", a4_doc)
        all_done = all(v == "DONE" for v in a4_doc["arm_status"].values())
        task_status["A4"] = "DONE (miss=0)" if all_done else f"PARTIAL ({a4_doc['arm_status']})"
        md_lines.extend([
            "## A4. `Qwen3.8` & `DeepSeek` — `Spatial Test v2 (45)` 三臂",
            "",
            "| Arm | `Ans / Strict` | 95% CI | LV Seg | PLAX | EF-15 | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
        ])
        for k in ["qwen38_base", "qwen38_full_none", "qwen38_full_dyn3d", "deepseek_base", "deepseek_full_none", "deepseek_full_dyn3d"]:
            s = a4_doc["summaries"].get(k)
            if s:
                o = s["overall"]
                ci = o["strict_correct_95ci_pct"]
                bc = s.get("by_category", {})
                bt = s.get("by_task", {})
                seg = (bc.get("spatial_segmentation") or bt.get("SP_LV_SEG") or {}).get("strict_accuracy", 0.0) * 100
                plax = (bc.get("spatial_landmarks") or bt.get("SP_PLAX_LANDMARKS") or {}).get("strict_accuracy", 0.0) * 100
                ef = (bc.get("spatial_video_ef") or bt.get("SP_DYN_EF_GRADE") or {}).get("strict_accuracy", 0.0) * 100
                md_lines.append(
                    f"| `{k}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | `[{ci[0]:.2f}, {ci[1]:.2f}]` | "
                    f"`{seg:.1f}%` | `{plax:.1f}%` | `{ef:.1f}%` | `{o['mean_tool_calls']:.2f} / {o['mean_invalid_calls']:.2f}` | `{a4_doc['arm_status'][k]}` |"
                )
        md_lines.append("")
    else:
        task_status["A4"] = "PENDING"

    # ---------- B1: Memory Sublayer Split Ablation ----------
    b1_test_arms = {
        "zs_base": S4 / "study_test242/zs_5tier_none/base",
        "zs_mem_cal_only": ADD / "b1_mem_sublayer/study_test242/mem_cal_only",
        "zs_mem_playbook_only": ADD / "b1_mem_sublayer/study_test242/mem_playbook_only",
        "zs_memory_full": S4 / "study_test242/zs_5tier_none/memory",
    }
    b1_val_arms = {
        "zs_base": VAL_ZS / "base",
        "zs_mem_cal_only": ADD / "b1_mem_sublayer/study_val210/mem_cal_only",
        "zs_mem_playbook_only": ADD / "b1_mem_sublayer/study_val210/mem_playbook_only",
        "zs_memory_full": VAL_ZS / "memory",
    }
    b1_pairs = [
        ("zs_base", "zs_mem_cal_only"),
        ("zs_base", "zs_mem_playbook_only"),
        ("zs_mem_cal_only", "zs_memory_full"),
        ("zs_mem_playbook_only", "zs_memory_full"),
        ("zs_mem_cal_only", "zs_mem_playbook_only"),
    ]
    if any((ADD / "b1_mem_sublayer" / d).is_dir() for d in ("study_test242/mem_cal_only", "study_test242/mem_playbook_only", "study_val210/mem_cal_only", "study_val210/mem_playbook_only")):
        b1_test = _eval_arm_set(DS / "cohorts/test_eval_v1.json", b1_test_arms, b1_pairs, manifest={"model": "Qwen3-8B-ZS", "split": "study_test242", "gpu": gpu})
        b1_val = _eval_arm_set(DS / "cohorts/val_eval_v1.json", b1_val_arms, b1_pairs, manifest={"model": "Qwen3-8B-ZS", "split": "study_val210", "gpu": gpu})
        b1_doc = {
            "schema_version": "sonoharness.b1.memory_sublayer.v1",
            "sublayer_definition": {
                "zs_mem_cal_only": "tool_calibration + single_video_calibration ONLY (zero prompt-card text)",
                "zs_mem_playbook_only": "authored prompt-card playbooks, pitfall lessons, & routing priors ONLY (zero fitted calibration statistics)",
                "zs_memory_full": "union of both sublayers (harness=False, attr_corr=False)",
            },
            "study_test242": b1_test,
            "study_val210": b1_val,
        }
        _write_clean_json(args.out_dir / "b1_memory_sublayer_ablation.json", b1_doc)
        new_st = [b1_test["arm_status"].get("zs_mem_cal_only"), b1_test["arm_status"].get("zs_mem_playbook_only"), b1_val["arm_status"].get("zs_mem_cal_only"), b1_val["arm_status"].get("zs_mem_playbook_only")]
        task_status["B1"] = "DONE (miss=0)" if all(x == "DONE" for x in new_st) else f"PARTIAL ({new_st})"
        md_lines.extend([
            "## B1. Memory 子层拆分消融（Qwen3-8B Zero-Shot，无 Harness / 无 Attr-Corr）",
            "",
            "### Study Test 242 (`Answerable=210`, `U_*=32`)",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable-210 Strict` | `U_* (32)` 拒答 | `ConcG` | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
            *[_fmt_arm_row(k, b1_test) for k in ["zs_base", "zs_mem_cal_only", "zs_mem_playbook_only", "zs_memory_full"]],
            "",
            "### Study Val 210 (`Answerable=180`, `U_*=30`)",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable-180 Strict` | `U_* (30)` 拒答 | `ConcG` | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
            *[_fmt_arm_row(k, b1_val) for k in ["zs_base", "zs_mem_cal_only", "zs_mem_playbook_only", "zs_memory_full"]],
            "",
        ])
        for split_lbl, sdoc in (("Test242", b1_test), ("Val210", b1_val)):
            for pk, pv in sdoc["paired"].items():
                if "__answerable" not in pk:
                    md_lines.append(f"- `[{split_lbl}] {pk}`: `{pv['base_pct']:.2f}% -> {pv['new_pct']:.2f}% ({pv['delta_pp']:+.2f}pp, W->R={pv['w2r']}, R->W={pv['r2w']}, p={pv['mcnemar_p']:.5f})`")
        md_lines.append("")
    else:
        task_status["B1"] = "PENDING"

    # ---------- B2: Table III Missing Text Val 250 + LLM-as-Verifier ----------
    b2_text_arms = {
        "f1_outcome_only": ADD / "b2_table3_textval/f1_outcome_only_text_v2/full",
        "f5_paw_on_e3_preexisting": GRPO_V5 / "f3_imgonly_final_text_v2/full",
        "f6_v51_mixed_only": ADD / "b2_table3_textval/f6_v51_text_v2/full",
        "f7_upd20_ref": GRPO_V5 / "v52_e3_v3cf_upd20_text_v2/full",
    }
    b2_ver_arms = {
        "zs_memory": S4 / "study_test242/zs_5tier_none/memory",
        "zs_mem_llm_verifier": ADD / "b2_llm_verifier/study_test242/mem_llm_verifier",
        "zs_full_det_harness": S4 / "study_test242/zs_5tier_none/full",
    }
    has_b2 = (ADD / "b2_table3_textval/f1_outcome_only_text_v2/full").is_dir() or (ADD / "b2_llm_verifier/study_test242/mem_llm_verifier").is_dir()
    if has_b2:
        b2_text = _eval_arm_set(
            DS / "text_reasoning_v2/cohorts/text_val_v2.json",
            b2_text_arms,
            [("f1_outcome_only", "f7_upd20_ref"), ("f5_paw_on_e3_preexisting", "f7_upd20_ref")],
            manifest={"benchmark": "text_val_v2_250", "gpu": gpu},
        )
        b2_ver = _eval_arm_set(
            DS / "cohorts/test_eval_v1.json",
            b2_ver_arms,
            [
                ("zs_memory", "zs_mem_llm_verifier"),
                ("zs_mem_llm_verifier", "zs_full_det_harness"),
                ("zs_memory", "zs_full_det_harness"),
            ],
            manifest={"model": "Qwen3-8B-ZS", "benchmark": "study_test242", "gpu": gpu},
        )
        b2_doc = {"text_val_250_table3": b2_text, "study_test242_llm_verifier": b2_ver}
        _write_clean_json(args.out_dir / "b2_table3_textval_and_llm_verifier.json", b2_doc)
        req_b2 = [b2_text["arm_status"].get("f1_outcome_only"), b2_text["arm_status"].get("f5_paw_on_e3_preexisting"), b2_ver["arm_status"].get("zs_mem_llm_verifier")]
        task_status["B2"] = "DONE (miss=0)" if all(x == "DONE" for x in req_b2) else f"PARTIAL ({req_b2})"
        md_lines.extend([
            "## B2. Table III `Text Val 250` 补全 & 同底座 `Qwen3-8B` LLM-as-Verifier 对照",
            "",
            "### B2.1 Table III `Text Val 250` 空位补齐",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable` | `U_*` 拒答 | `ConcG` | `Calls / Inv` | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---|",
            *[_fmt_arm_row(k, b2_text) for k in ["f1_outcome_only", "f5_paw_on_e3_preexisting", "f6_v51_mixed_only", "f7_upd20_ref"]],
            "",
            "### B2.2 `Study Test 242` — LLM-as-Verifier vs 确定性 Harness",
            "| Arm | `Ans / Strict` | 95% CI | `Answerable-210 Strict` | `U_* (32)` 拒答 | `ConcG` | `Calls / Inv` | 平均单题耗时 | 状态 |",
            "|---|---:|---|---:|---:|---:|---|---:|---|",
        ])
        for k in ["zs_memory", "zs_mem_llm_verifier", "zs_full_det_harness"]:
            s = b2_ver["summaries"].get(k)
            if s:
                o = s["overall"]
                ci = o["strict_correct_95ci_pct"]
                ds = s["decision_split"]
                md_lines.append(
                    f"| `{k}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | `[{ci[0]:.2f}, {ci[1]:.2f}]` | "
                    f"`{ds['answerable']['strict_acc_pct']:.2f}%` | `{ds['abstention_u']['true_abstain_pct']:.1f}% ({ds['abstention_u']['true_abstain_n']}/{ds['abstention_u']['n']})` | "
                    f"`{o['concept_grounded_rate']*100:.1f}%` | `{o['mean_tool_calls']:.2f} / {o['mean_invalid_calls']:.2f}` | `{o['mean_wall_s']:.2f} s` | `{b2_ver['arm_status'][k]}` |"
                )
        for pk, pv in b2_ver["paired"].items():
            if "__answerable" not in pk:
                md_lines.append(f"- `{pk}`: `{pv['base_pct']:.2f}% -> {pv['new_pct']:.2f}% ({pv['delta_pp']:+.2f}pp, W->R={pv['w2r']}, R->W={pv['r2w']}, p={pv['mcnemar_p']:.5f})`")
        md_lines.append("")
    else:
        task_status["B2"] = "PENDING"

    # ---------- B3: Direct VLM 16-frame + Coverage Prompt Sensitivity ----------
    b3_sv_arms = {
        "medgemma_4b_8f_std_ref": S4 / "direct_vlms/medgemma_4b_sv_test_v2/direct_vlm",
        "medgemma_4b_16f_std": ADD / "b3_vlm_16f/medgemma_4b_sv_16f_std/direct_vlm",
        "medgemma_4b_16f_cov": ADD / "b3_vlm_16f/medgemma_4b_sv_16f_cov/direct_vlm",
        "qwen3_vl_8b_8f_std_ref": S4 / "direct_vlms/qwen3_vl_8b_sv_test_v2/direct_vlm",
        "qwen3_vl_8b_16f_std": ADD / "b3_vlm_16f/qwen3_vl_8b_sv_16f_std/direct_vlm",
        "qwen3_vl_8b_16f_cov": ADD / "b3_vlm_16f/qwen3_vl_8b_sv_16f_cov/direct_vlm",
    }
    b3_study_arms = {
        "medgemma_4b_8f_std_ref": S4 / "direct_vlms/medgemma_4b_study_test242/direct_vlm",
        "medgemma_4b_16f_std": ADD / "b3_vlm_16f/medgemma_4b_study_16f_std/direct_vlm",
        "medgemma_4b_16f_cov": ADD / "b3_vlm_16f/medgemma_4b_study_16f_cov/direct_vlm",
        "qwen3_vl_8b_8f_std_ref": S4 / "direct_vlms/qwen3_vl_8b_study_test242/direct_vlm",
        "qwen3_vl_8b_16f_std": ADD / "b3_vlm_16f/qwen3_vl_8b_study_16f_std/direct_vlm",
        "qwen3_vl_8b_16f_cov": ADD / "b3_vlm_16f/qwen3_vl_8b_study_16f_cov/direct_vlm",
    }
    b3_pairs = [
        ("medgemma_4b_8f_std_ref", "medgemma_4b_16f_std"),
        ("medgemma_4b_16f_std", "medgemma_4b_16f_cov"),
        ("qwen3_vl_8b_8f_std_ref", "qwen3_vl_8b_16f_std"),
        ("qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov"),
    ]
    if (ADD / "b3_vlm_16f").is_dir():
        b3_sv = _eval_arm_set(DS / "single_video_v2/cohorts/sv_test_v2.json", b3_sv_arms, b3_pairs, manifest={"benchmark": "sv_test_v2_140", "frames": 16, "gpu": gpu})
        b3_study = _eval_arm_set(DS / "cohorts/test_eval_v1.json", b3_study_arms, b3_pairs, manifest={"benchmark": "study_test242", "frames": "16 (8 clips x 2f)", "gpu": gpu})
        b3_doc = {"sv_test140": b3_sv, "study_test242": b3_study}
        _write_clean_json(args.out_dir / "b3_direct_vlm_16f_coverage_sensitivity.json", b3_doc)
        sv_new = [b3_sv["arm_status"].get(k) for k in ("medgemma_4b_16f_std", "medgemma_4b_16f_cov", "qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov")]
        st_new = [b3_study["arm_status"].get(k) for k in ("medgemma_4b_16f_std", "medgemma_4b_16f_cov", "qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov")]
        if all(x == "DONE" for x in sv_new) and all(x == "DONE" for x in st_new):
            task_status["B3"] = "DONE (SV140 + Study242, miss=0)"
        elif all(x == "DONE" for x in sv_new):
            task_status["B3"] = f"DONE-SV140 / Study242={st_new}"
        else:
            task_status["B3"] = f"PARTIAL (SV={sv_new})"
        md_lines.extend([
            "## B3. Direct VLM 16 帧 & 完整能力边界提示敏感性对照",
            "",
            "### Single-Video Test 140 (`Answerable=120`, `U_*=20`)",
            "| Arm | `Ans / Strict` | `U_*` 真拒答 | `FalseAbs` 误拒率 | 状态 |",
            "|---|---:|---:|---:|---|",
        ])
        for k in ["medgemma_4b_8f_std_ref", "medgemma_4b_16f_std", "medgemma_4b_16f_cov", "qwen3_vl_8b_8f_std_ref", "qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov"]:
            s = b3_sv["summaries"].get(k)
            if s:
                o = s["overall"]
                ds = s["decision_split"]
                md_lines.append(
                    f"| `{k}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | "
                    f"`{ds['abstention_u']['true_abstain_pct']:.1f}% ({ds['abstention_u']['true_abstain_n']}/{ds['abstention_u']['n']})` | "
                    f"`{ds['answerable']['false_abstain_pct']:.1f}% ({ds['answerable']['false_abstain_n']}/{ds['answerable']['n']})` | `{b3_sv['arm_status'][k]}` |"
                )
        if any(b3_study["summaries"].get(k) for k in ("medgemma_4b_16f_std", "medgemma_4b_16f_cov", "qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov")):
            md_lines.extend([
                "",
                "### Study Test 242 (`Answerable=210`, `U_*=32`, 8 clips × 2 frames = 16 frames)",
                "| Arm | `Ans / Strict` | `U_*` 真拒答 | `FalseAbs` 误拒率 | 状态 |",
                "|---|---:|---:|---:|---|",
            ])
            for k in ["medgemma_4b_8f_std_ref", "medgemma_4b_16f_std", "medgemma_4b_16f_cov", "qwen3_vl_8b_8f_std_ref", "qwen3_vl_8b_16f_std", "qwen3_vl_8b_16f_cov"]:
                s = b3_study["summaries"].get(k)
                if s:
                    o = s["overall"]
                    ds = s["decision_split"]
                    md_lines.append(
                        f"| `{k}` | `{o['accuracy']*100:.2f} / {o['strict_accuracy']*100:.2f}%` | "
                        f"`{ds['abstention_u']['true_abstain_pct']:.1f}% ({ds['abstention_u']['true_abstain_n']}/{ds['abstention_u']['n']})` | "
                        f"`{ds['answerable']['false_abstain_pct']:.1f}% ({ds['answerable']['false_abstain_n']}/{ds['answerable']['n']})` | `{b3_study['arm_status'][k]}` |"
                    )
        md_lines.append("")
    else:
        task_status["B3"] = "PENDING"

    # ---------- B4: Strictly Controlled 3-Condition x 3-Seed PAW=0 RL Ablation ----------
    conds = ["ctrl_paw_on_nocf", "ctrl_paw_zero_nocf", "ctrl_paw_zero_cf"]
    seeds = [42, 43, 44]
    b4_val_dirs: dict[str, Path] = {}
    b4_test_dirs: dict[str, Path] = {}
    run_manifests: dict[str, Any] = {}

    for c in conds:
        for sd in seeds:
            tag = f"{c}_s{sd}"
            b4_val_dirs[tag] = ADD / f"b4_paw_ctrl/eval/{tag}_val210_verge/full"
            b4_test_dirs[tag] = ADD / f"b4_paw_ctrl/eval/{tag}_test242_verge/full"
            gs = FINETUNED / tag / "grpo_summary.json"
            if gs.is_file():
                gdoc = json.loads(gs.read_text(encoding="utf-8"))
                cfg_hash = hashlib.sha256(json.dumps(gdoc, sort_keys=True).encode("utf-8")).hexdigest()[:12]
                run_manifests[tag] = {**gdoc, "config_sha256_12": cfg_hash}

    if any(p.is_dir() for p in list(b4_val_dirs.values()) + list(b4_test_dirs.values())):
        b4_val_dirs["e3_sft_init_ref"] = DATA / "results/a2/SONOHARNESS-V2/phase_r2_sft_v5/sft_v5a_imgonly_study_m2_dist/full"
        b4_test_dirs["e3_sft_init_ref"] = S4 / "study_test242/e3_verge/full"
        b4_val = _eval_arm_set(DS / "cohorts/val_eval_v1.json", b4_val_dirs, [], manifest={"benchmark": "study_val210_verge", "gpu": gpu})
        b4_test = _eval_arm_set(DS / "cohorts/test_eval_v1.json", b4_test_dirs, [], manifest={"benchmark": "study_test242_verge", "gpu": gpu})

        agg_by_cond: dict[str, Any] = {}
        for c in conds:
            agg_by_cond[c] = {}
            for split_name, sdoc in (("study_val210", b4_val), ("study_test242", b4_test)):
                done_tags = [f"{c}_s{sd}" for sd in seeds if sdoc["arm_status"].get(f"{c}_s{sd}") == "DONE"]
                if not done_tags:
                    continue
                stricts = [sdoc["summaries"][t]["overall"]["strict_accuracy"] * 100.0 for t in done_tags]
                ans_stricts = [sdoc["summaries"][t]["decision_split"]["answerable"]["strict_acc_pct"] for t in done_tags]
                concg = [sdoc["summaries"][t]["overall"]["concept_grounded_rate"] * 100.0 for t in done_tags]
                invs = [sdoc["summaries"][t]["overall"]["mean_invalid_calls"] for t in done_tags]
                calls = [sdoc["summaries"][t]["overall"]["mean_tool_calls"] for t in done_tags]
                paws = [run_manifests[t].get("paw_violations_total", 0) for t in done_tags if t in run_manifests]
                agg_by_cond[c][split_name] = {
                    "n_seeds_done": len(done_tags),
                    "seeds_done": [int(t.rsplit("_s", 1)[1]) for t in done_tags],
                    "strict_acc_mean_pct": round(float(np.mean(stricts)), 2),
                    "strict_acc_std_pct": round(float(np.std(stricts, ddof=1 if len(stricts) > 1 else 0)), 2),
                    "answerable_strict_mean_pct": round(float(np.mean(ans_stricts)), 2),
                    "answerable_strict_std_pct": round(float(np.std(ans_stricts, ddof=1 if len(ans_stricts) > 1 else 0)), 2),
                    "concg_mean_pct": round(float(np.mean(concg)), 2),
                    "concg_std_pct": round(float(np.std(concg, ddof=1 if len(concg) > 1 else 0)), 2),
                    "inv_mean": round(float(np.mean(invs)), 4),
                    "inv_std": round(float(np.std(invs, ddof=1 if len(invs) > 1 else 0)), 4),
                    "calls_mean": round(float(np.mean(calls)), 3),
                    "paw_violations_mean": round(float(np.mean(paws)), 2) if paws else None,
                }

        b4_doc = {
            "schema_version": "sonoharness.b4.paw_controlled_3seed.v1",
            "locked_protocol": {
                "init_checkpoint": "E3 (sonoharness_v5a_sft_image_only)",
                "train_pool": "240 Study + 80 Single-Video (0% Text, Train-only, Seen-only)",
                "group_size": 6,
                "lr": 1.5e-6,
                "beta": 0.08,
                "temperature": 0.80,
                "adv_mode": "dr_grpo",
                "clip_eps": 0.2,
                "clip_eps_high": 0.28,
                "tool_turn_weight": 0.5,
                "ppo_epochs": 2,
                "curriculum_easy_to_hard": True,
                "replay_mixed": True,
                "target_updates": 20,
                "eval_checkpoint_rule": "Fixed upd20 (zero Test checkpoint selection)",
                "seeds": seeds,
                "gpu": gpu,
            },
            "condition_3seed_summary": agg_by_cond,
            "run_manifests": run_manifests,
            "study_val210": b4_val,
            "study_test242": b4_test,
        }
        _write_clean_json(args.out_dir / "paw_controlled_3seed_summary.json", b4_doc)
        n_done_pairs = sum(
            1
            for c in conds
            for sd in seeds
            if b4_val["arm_status"].get(f"{c}_s{sd}") == "DONE" and b4_test["arm_status"].get(f"{c}_s{sd}") == "DONE"
        )
        task_status["B4"] = "DONE (9/9 runs, miss=0)" if n_done_pairs == 9 else f"PARTIAL ({n_done_pairs}/9 runs done)"

        md_lines.extend([
            "## B4. 严格控变量、多 Seed（`42, 43, 44`）`PAW=0` RL 开关消融（固定 `upd20`, `+Attr-Corr`）",
            "",
            "### 3-Seed 汇总（`mean ± std`）",
            "| 条件 | 种子数 | Train `PAW>0` 次数 | **Study Val 210 Strict** | **Study Test 242 Strict** | **Test242 Answerable-210** | `ConcG` (Test) | `Inv` (Test) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for c in conds:
            vs = agg_by_cond.get(c, {}).get("study_val210")
            ts = agg_by_cond.get(c, {}).get("study_test242")
            if vs and ts:
                md_lines.append(
                    f"| `{c}` | `{ts['n_seeds_done']}/3` | `{ts.get('paw_violations_mean', '—')}` | "
                    f"`{vs['strict_acc_mean_pct']:.2f} ± {vs['strict_acc_std_pct']:.2f}%` | "
                    f"`{ts['strict_acc_mean_pct']:.2f} ± {ts['strict_acc_std_pct']:.2f}%` | "
                    f"`{ts['answerable_strict_mean_pct']:.2f} ± {ts['answerable_strict_std_pct']:.2f}%` | "
                    f"`{ts['concg_mean_pct']:.2f} ± {ts['concg_std_pct']:.2f}%` | "
                    f"`{ts['inv_mean']:.3f} ± {ts['inv_std']:.3f}` |"
                )
        md_lines.extend([
            "",
            "### 逐 Seed 明细（`Study Val 210` / `Study Test 242`）",
            "| Run | `PAW>0` 违规 | `Val 210 Strict` | `Test 242 Strict` | `Test242 Ans-210` | `Calls / Inv` (Test) |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for c in conds:
            for sd in seeds:
                tag = f"{c}_s{sd}"
                vs = b4_val["summaries"].get(tag)
                ts = b4_test["summaries"].get(tag)
                rm = run_manifests.get(tag, {})
                if vs or ts:
                    v_str = f"{vs['overall']['strict_accuracy']*100:.2f}%" if vs else "—"
                    t_str = f"{ts['overall']['strict_accuracy']*100:.2f}%" if ts else "—"
                    ta_str = f"{ts['decision_split']['answerable']['strict_acc_pct']:.2f}%" if ts else "—"
                    ci_str = f"{ts['overall']['mean_tool_calls']:.2f} / {ts['overall']['mean_invalid_calls']:.2f}" if ts else "—"
                    md_lines.append(f"| `{tag}` | `{rm.get('paw_violations_total', '—')}` | `{v_str}` | `{t_str}` | `{ta_str}` | `{ci_str}` |")
        md_lines.append("")
    else:
        task_status["B4"] = "PENDING"

    # Insert status summary table at the top
    status_tbl = [
        "## 总进度清单",
        "",
        "| 子任务 | 状态 |",
        "|---|---|",
    ]
    for tid in ["A1", "A2", "A3", "A4", "B0", "B1", "B2", "B3", "B4"]:
        status_tbl.append(f"| **{tid}** | `{task_status.get(tid, 'PENDING')}` |")
    status_tbl.append("")
    final_md = "\n".join(md_lines[:5] + status_tbl + md_lines[5:]) + "\n"
    _assert_privacy_clean(final_md, args.ledger.name)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    args.ledger.write_text(final_md, encoding="utf-8")
    print(f"Exported overnight addendum ledger -> {args.ledger}")
    print("Task status:", json.dumps(task_status, indent=2))


if __name__ == "__main__":
    main()
