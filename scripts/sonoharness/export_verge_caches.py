#!/usr/bin/env python3
"""Export 100% GT-free actor-safe VERGE correction caches (including 5-fold distribution & consensus).

Supports:
- 5-fold distribution aggregation (`m2_dist`: 5-fold Median regression, `ale+2*std_5fold` uncertainty,
  5/5 or >=4/5+risk>0.5 binary consensus, >=4/5 multiclass consensus; `m2_sign4`: adds >=4/5 sign consensus)
- Single pre-merged JSONL sanitization (`m0`, `m2`, `vlm`, `dyn3d`)
Strictly strips all ground-truth columns and runs `assert_gt_free_payload` on every output row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.harness.correction import assert_gt_free_payload
from sonoharness.harness.verge_adapter import ALLOWED_CACHE_FIELDS


def _sanitize_row(raw: dict[str, Any], *, model_version_override: str | None = None) -> dict[str, Any]:
    out = {k: raw[k] for k in ALLOWED_CACHE_FIELDS if k in raw and raw[k] is not None}
    # Map alternative VERGE prediction keys cleanly
    if "corrected_value" not in out and raw.get("corrected_pred") is not None:
        cp = raw["corrected_pred"]
        if isinstance(cp, (int, float)) and math.isfinite(float(cp)):
            out["corrected_value"] = round(float(cp), 4)
        elif isinstance(cp, list):
            out["corrected_probs"] = [round(float(x), 4) for x in cp]
    if "corrected_probs" not in out and isinstance(raw.get("gated_corrected_pred"), list):
        out["corrected_probs"] = [round(float(x), 4) for x in raw["gated_corrected_pred"]]
    if "corrected_value" not in out and isinstance(raw.get("gated_corrected_pred"), (int, float)):
        out["corrected_value"] = round(float(raw["gated_corrected_pred"]), 4)
    if "delta_y" not in out and isinstance(raw.get("delta"), (int, float)):
        out["delta_y"] = round(float(raw["delta"]), 4)
    if "predicted_error" not in out and isinstance(raw.get("raw_pred"), (int, float)) and "corrected_value" in out:
        out["predicted_error"] = round(float(raw["raw_pred"]) - float(out["corrected_value"]), 4)
    if model_version_override:
        out["model_version"] = model_version_override
    assert_gt_free_payload(out, "sanitized_row")
    return out


def export_sanitized(input_jsonl: Path, output_jsonl: Path, *, model_version: str | None = None) -> int:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for ln in fin:
            s = ln.strip()
            if not s:
                continue
            row = _sanitize_row(json.loads(s), model_version_override=model_version)
            fout.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n += 1
    return n


def export_5fold_distribution(
    fold_jsonls: list[Path],
    output_jsonl: Path,
    *,
    mode: str = "m2_dist",
    risk_tau_bin: float = 0.50,
    model_version: str = "verge_m2_dist_5fold",
) -> int:
    by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for p in fold_jsonls:
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                r = json.loads(s)
                sid = str(r["sample_id"])
                if sid not in by_sid:
                    order.append(sid)
                by_sid[sid].append(r)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with output_jsonl.open("w", encoding="utf-8") as fout:
        for sid in order:
            rows = by_sid[sid]
            r0 = rows[0]
            out: dict[str, Any] = {
                k: r0[k]
                for k in ("study_key", "clip_key", "gran_level", "tool", "native_head", "task_id", "task_type")
                if k in r0 and r0[k] is not None
            }
            out["model_version"] = model_version
            tt = str(r0["task_type"])
            risk = float(np.mean([float(r.get("error_risk", 0.0)) for r in rows]))
            ale = float(np.mean([float(r.get("uncertainty", 0.0)) for r in rows]))
            risk_tau = float(r0.get("risk_gate_tau") or 0.0)
            out["error_risk"] = round(risk, 4)
            out["uncertainty"] = round(ale, 4)

            if tt == "regression":
                raw_v = float(r0["raw_pred"])
                ps = np.array([float(r["corrected_pred"]) for r in rows], dtype=float)
                std_5 = float(ps.std())
                ds = ps - raw_v
                sign_agr = float(max((ds > 0).sum(), (ds < 0).sum()) / len(rows))
                med_v = float(np.median(ps))
                if mode == "m2_dist_gated" and risk_tau > 0.0 and risk < risk_tau:
                    final_v = raw_v
                elif mode == "m2_sign4" and sign_agr < 0.79:
                    final_v = raw_v
                else:
                    final_v = med_v
                out["corrected_value"] = round(final_v, 4)
                out["delta_y"] = round(final_v - raw_v, 4)
                out["predicted_error"] = round(raw_v - final_v, 4)
                out["ensemble_std"] = round(std_5, 4)
                out["combined_uncertainty"] = round(ale + 2.0 * std_5, 4)
                out["sign_agreement"] = round(sign_agr, 4)
                out["fold_agreement"] = round(sign_agr, 4)
            elif tt == "binary":
                raw_p = float(r0["raw_pred"])
                raw_c = int(raw_p >= 0.5)
                ps = np.array([float(r["corrected_pred"]) for r in rows], dtype=float)
                p_med = float(np.median(ps))
                p_mean = float(ps.mean())
                med_c = int(p_med >= 0.5)
                votes = sum(int((p >= 0.5) == med_c) for p in ps)
                agr = float(votes / len(rows))
                if mode == "m2_dist_gated":
                    p_final = raw_p if (risk_tau > 0.0 and risk < risk_tau) else p_mean
                elif mode != "m2_dist_cal" and med_c != raw_c and not (votes == len(rows) or (votes >= max(1, len(rows) - 1) and risk > risk_tau_bin)):
                    p_final = raw_p
                else:
                    p_final = p_med
                out["corrected_value"] = round(p_final, 4)
                out["delta_y"] = round(p_final - raw_p, 4)
                out["predicted_error"] = round(raw_p - p_final, 4)
                out["corrected_probs"] = [round(1.0 - p_final, 4), round(p_final, 4)]
                out["predicted_class"] = int(p_final >= 0.5)
                out["ensemble_std"] = round(float(ps.std()), 4)
                out["fold_agreement"] = round(agr, 4)
            elif tt == "multiclass":
                raw_p = np.asarray(r0["raw_pred"], dtype=float)
                raw_c = int(np.argmax(raw_p))
                ps = np.asarray([r["corrected_pred"] for r in rows], dtype=float)
                p_mean = ps.mean(axis=0)
                p_mean = np.clip(p_mean, 1e-6, 1.0)
                p_mean = p_mean / float(p_mean.sum())
                mean_c = int(np.argmax(p_mean))
                votes = sum(int(int(np.argmax(p)) == mean_c) for p in ps)
                agr = float(votes / len(rows))
                if mode == "m2_dist_gated":
                    p_final = raw_p if (risk_tau > 0.0 and risk < risk_tau) else p_mean
                elif mode != "m2_dist_cal" and mean_c != raw_c and votes < max(1, len(rows) - 1):
                    p_final = raw_p
                else:
                    p_final = p_mean
                out["corrected_probs"] = [round(float(x), 4) for x in p_final]
                out["predicted_class"] = int(np.argmax(p_final))
                out["corrected_value"] = round(float(1.0 - p_final[0]), 4)
                out["ensemble_std"] = round(float(ps.std(axis=0).mean()), 4)
                out["fold_agreement"] = round(agr, 4)

            assert_gt_free_payload(out, f"dist_row[{n}]")
            fout.write(json.dumps(out, ensure_ascii=False, allow_nan=False) + "\n")
            n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanitize")
    p_san.add_argument("--input", type=Path, required=True)
    p_san.add_argument("--output", type=Path, required=True)
    p_san.add_argument("--model-version", default=None)

    p_dist = sub.add_parser("dist5fold")
    p_dist.add_argument("--inputs", type=Path, nargs="+", required=True)
    p_dist.add_argument("--output", type=Path, required=True)
    p_dist.add_argument("--mode", default="m2_dist", choices=["m2_dist", "m2_dist_cal", "m2_dist_gated", "m2_sign4"])
    p_dist.add_argument("--model-version", default="verge_m2_dist_5fold")

    args = p.parse_args()
    if args.cmd == "sanitize":
        n = export_sanitized(args.input, args.output, model_version=args.model_version)
        print(f"Exported {n} sanitized GT-free records -> {args.output}")
    else:
        n = export_5fold_distribution(args.inputs, args.output, mode=args.mode, model_version=args.model_version)
        print(f"Exported {n} 5-fold {args.mode} GT-free records -> {args.output}")


if __name__ == "__main__":
    main()
