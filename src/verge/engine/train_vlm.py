"""Layer 4 — VLM & Video-LLM Zero-Shot & LoRA-SFT Training / Evaluation CLI.

Supports 3-way parallel Day-3 experiments comparing:
  - Models: `qwen3_vl_8b`, `qwen3_vl_32b_fp8`, `medgemma_4b`, `llava_video_7b`
  - Visual prompts: `overlay_grid` (I2), `proto_diff_pair` (I4), `multi_frame_video` (8-frame video)
  - Modes: `zero_shot`, `lora_train`, `lora_eval`

Saves `metrics.json` and `predictions_<split>.jsonl` in the exact unified schema
consumed by `VergeCorrectionHook` (`src/verge/harness/hook.py`) and aligned with
`train_nn.py`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..common import load_paths
from ..harness.hook import HEAD_SPECS
from ..metrics import classification as cls_metrics
from ..metrics import regression as reg_metrics
from ..metrics import selective as sel_metrics
from ..models.vlm import (
    VISUAL_MODES,
    VLM_REGISTRY,
    UnifiedVLMCorrector,
    build_vlm_prompt,
    parse_vlm_output,
    probe_vlm_compatibility,
    render_visual_prompt,
)


# ---------------------------------------------------------------------------
# Cache Loading & Stratified Sampling (Patient-Safe, Zero Split Leakage)
# ---------------------------------------------------------------------------
def load_manifest_rows(
    manifest_path: Path,
    *,
    split: str | None = None,
    tasks: set[str] | None = None,
    tools: set[str] | None = None,
) -> list[dict[str, Any]]:
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if manifest_path.suffix.lower() == ".json":
        obj = json.loads(text)
        rows = list(obj.get("items") or obj.get("samples") or (obj if isinstance(obj, list) else []))
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]

    out: list[dict[str, Any]] = []
    for r in rows:
        if split and str(r.get("split", "")).lower() != split.lower():
            continue
        head = str(r.get("native_head") or r.get("head") or r.get("task") or "")
        tid = str(r.get("task_id") or "")
        if tasks and head not in tasks and tid not in tasks:
            continue
        tool = str(r.get("tool") or r.get("model") or r.get("source_model") or "")
        if tools and tool not in tools:
            continue
        # Skip rare rows with missing/NaN raw tool prediction (e.g., 18/14,907 EchoPrime NaN crops)
        raw_chk = r.get("raw_value")
        if raw_chk is None:
            raw_chk = r.get("raw_pred")
        if raw_chk is None:
            raw_chk = r.get("study_raw_pred")
        if raw_chk is None:
            continue
        if isinstance(raw_chk, (int, float)) and not math.isfinite(float(raw_chk)):
            continue
        out.append(r)
    return out


def stratified_cap(rows: list[dict[str, Any]], max_samples: int | None, seed: int = 20261122) -> list[dict[str, Any]]:
    """Deterministically select up to `max_samples` rows balanced round-robin across tasks."""
    if max_samples is None or max_samples <= 0 or len(rows) <= max_samples:
        return list(rows)
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        t_ident = r.get("task_id") or r.get("native_head") or r.get("head") or r.get("task", "unk")
        key = f"{r.get('tool') or r.get('model', 'tool')}:{t_ident}:{r.get('task_type', '')}"
        by_task[key].append(r)
    for k in by_task:
        rng.shuffle(by_task[k])
    keys = sorted(by_task)
    idx = {k: 0 for k in keys}
    picked: list[dict[str, Any]] = []
    while len(picked) < max_samples:
        progressed = False
        for k in keys:
            if len(picked) >= max_samples:
                break
            if idx[k] < len(by_task[k]):
                picked.append(by_task[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return picked


def hydrate_sample(
    row: dict[str, Any],
    *,
    cache_root: Path | None = None,
    prototypes: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Load compressed `.npz` arrays from either direct `npz_path` or `heatmap_cache_v1` layout.

    Supports both direct single-file `.npz` rows and Subagent A/B's shared
    `heatmap_cache_v1` manifest schema (`frames/{clip_key}.npz` +
    `maps/{tool}/{clip_key}.npz` indexed by `head_names`, `clip_keys`,
    `video_weights`, `raw_pred`, `target_value`, `target_class`, `patient_key`).
    """
    sample = dict(row)
    tool = str(sample.get("tool") or sample.get("model") or sample.get("source_model") or "panecho")
    head = str(sample.get("native_head") or sample.get("head") or sample.get("task") or "")
    sample.setdefault("model", tool)
    sample.setdefault("native_head", head)

    # Normalize raw_value / y_true aliases from shared heatmap_cache_v1 manifests
    ttype_hint = str(sample.get("task_type") or HEAD_SPECS.get(head, {}).get("type") or "regression")
    raw_src = sample.get("raw_pred")
    if raw_src is None:
        raw_src = sample.get("study_raw_pred")
    if "raw_value" not in sample and raw_src is not None:
        if ttype_hint == "binary":
            from ..models.dataset import _parse_raw_prob_binary
            sample["raw_value"] = float(_parse_raw_prob_binary(raw_src, native_head=head))
        elif ttype_hint == "multiclass":
            from ..models.dataset import _parse_raw_prob_multiclass
            ord_cls = ["Normal", "Mild", "Moderate|Severe"]
            sample.setdefault("class_names", ord_cls)
            probs3 = _parse_raw_prob_multiclass(raw_src, tool=tool, native_head=head)
            sample["raw_probs"] = [round(float(x), 4) for x in probs3.tolist()]
            sample["raw_value"] = float(1.0 - float(probs3[0]))
            sample.setdefault("raw_class", ord_cls[int(np.argmax(probs3))])
        else:
            rp = raw_src
            if isinstance(rp, (list, tuple)) and rp:
                sample["raw_value"] = float(rp[0])
            else:
                sample["raw_value"] = float(rp)
    if "y_true" not in sample:
        if sample.get("target_class") is not None:
            tc = sample["target_class"]
            if ttype_hint == "multiclass" and isinstance(tc, (int, np.integer)):
                ord_cls = list(sample.get("class_names") or ["Normal", "Mild", "Moderate|Severe"])
                sample.setdefault("class_names", ord_cls)
                sample["y_true"] = ord_cls[int(tc)] if 0 <= int(tc) < len(ord_cls) else str(tc)
            else:
                sample["y_true"] = tc
        elif sample.get("target_value") is not None:
            sample["y_true"] = sample["target_value"]
    if "patient_id" not in sample and sample.get("patient_key") is not None:
        sample["patient_id"] = sample["patient_key"]

    # Mode A: Direct single .npz path
    npz_ref = row.get("npz_path") or row.get("heatmap_path") or row.get("cache_file")
    if "frames_u8" not in sample and npz_ref:
        p = Path(npz_ref)
        if not p.is_absolute() and cache_root is not None:
            p = cache_root / p
        with np.load(p, allow_pickle=False) as z:
            sample["frames_u8"] = z["frames_u8"]
            if "pixel_maps_u8" in z:
                sample["pixel_maps_u8"] = z["pixel_maps_u8"]
            elif "pixel_maps" in z:
                sample["pixel_maps_u8"] = z["pixel_maps"]
            if "frame_weights" in z:
                sample["frame_weights"] = z["frame_weights"]
            if "proto_diff_map" in z:
                sample["proto_diff_map"] = z["proto_diff_map"]
            if "video_weights" in z and "video_weights" not in sample:
                sample["video_weights"] = z["video_weights"].tolist()

    # Mode B: Shared `heatmap_cache_v1` layout (`frames/{clip_key}.npz` + `maps/{tool}/{clip_key}.npz`)
    if "frames_u8" not in sample and cache_root is not None:
        clips = list(sample.get("clip_keys") or [])
        if not clips and sample.get("clip_key"):
            clips = [str(sample["clip_key"])]
        if clips:
            vw = sample.get("video_weights")
            if isinstance(vw, (list, tuple)) and len(vw) == len(clips):
                best_idx = int(np.argmax(np.asarray(vw, dtype=np.float32)))
            else:
                best_idx = 0
            primary_clip = str(clips[best_idx])
            sample.setdefault("clip_key", primary_clip)
            f_path = cache_root / "frames" / f"{primary_clip}.npz"
            m_path = cache_root / "maps" / tool / f"{primary_clip}.npz"
            if f_path.is_file():
                with np.load(f_path, allow_pickle=False) as fz:
                    sample["frames_u8"] = fz["frames_u8"]
            if m_path.is_file():
                with np.load(m_path, allow_pickle=False) as mz:
                    hnames = [str(h) for h in np.asarray(mz["head_names"]).tolist()] if "head_names" in mz else []
                    h_idx = hnames.index(head) if head in hnames else 0
                    pm = mz["pixel_maps_u8"]
                    sample["pixel_maps_u8"] = pm[h_idx] if pm.ndim == 4 else pm
                    if "frame_weights" in mz:
                        fw = mz["frame_weights"]
                        sample["frame_weights"] = fw[h_idx].astype(np.float32) if fw.ndim == 2 else fw.astype(np.float32)
                    if "view_probs" in mz and "view_probs" not in sample:
                        vp = mz["view_probs"].astype(np.float32).reshape(-1)
                        if vp.size > 0 and float(vp.sum()) > 0:
                            sample["view_probs"] = vp.tolist()

    if prototypes and "proto_diff_map" not in sample and "prototype_map" not in sample:
        for key in (f"{tool}::{head}", f"{tool}:{head}", head):
            if key in prototypes:
                sample["prototype_map"] = prototypes[key]
                break
    return sample


def load_prototypes(path: Path | None, *, tool: str | None = None) -> dict[str, np.ndarray]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        if "head_names" in z.files and ("mean_pixel_map" in z.files or "spatial_mean_pixel_map" in z.files):
            hnames = [str(h) for h in np.asarray(z["head_names"]).tolist()]
            arr = z["mean_pixel_map"] if "mean_pixel_map" in z.files else z["spatial_mean_pixel_map"]
            for i, h in enumerate(hnames):
                out[h] = np.asarray(arr[i], dtype=np.float32)
                if tool:
                    out[f"{tool}::{h}"] = out[h]
                    out[f"{tool}:{h}"] = out[h]
        else:
            for k in z.files:
                out[k] = np.asarray(z[k], dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# Unified Metrics Evaluation (Regression + Binary + Multiclass + Net Flips)
# ---------------------------------------------------------------------------
def evaluate_vlm_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute unified raw vs corrected metrics across regression, binary, and multiclass tasks."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    parse_ok_rate = round(sum(1 for r in records if r.get("parse_ok")) / n, 4)
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        t_ident = r.get("task_id") or r.get("native_head", "unk")
        by_task[f"{r.get('model', 'tool')}:{t_ident}:{r.get('task_type', 'regression')}"].append(r)

    task_summaries: dict[str, Any] = {}
    reg_raw_errs: list[float] = []
    reg_corr_errs: list[float] = []
    bin_w2r = bin_r2w = 0

    for tkey, rows in sorted(by_task.items()):
        ttype = str(rows[0].get("task_type") or "regression")
        labeled = [r for r in rows if r.get("y_true") is not None]
        tsum: dict[str, Any] = {
            "n": len(rows),
            "n_labeled": len(labeled),
            "task_type": ttype,
            "parse_ok_rate": round(sum(1 for r in rows if r.get("parse_ok")) / len(rows), 4),
        }
        if not labeled:
            task_summaries[tkey] = tsum
            continue

        if ttype in {"regression", "spatial_regression"}:
            y_true = np.asarray([float(r["y_true"]) for r in labeled], dtype=float)
            y_raw = np.asarray([float(r["raw_value"]) for r in labeled], dtype=float)
            y_corr = np.asarray([float(r["corrected_value"]) for r in labeled], dtype=float)
            risk = np.asarray([float(r.get("error_risk", 0.5)) for r in labeled], dtype=float)
            raw_m = reg_metrics(y_true, y_raw)
            corr_m = reg_metrics(y_true, y_corr)
            raw_abs = np.abs(y_raw - y_true)
            corr_abs = np.abs(y_corr - y_true)
            reg_raw_errs.extend(raw_abs.tolist())
            reg_corr_errs.extend(corr_abs.tolist())
            tsum["raw"] = raw_m
            tsum["corrected"] = corr_m
            tsum["delta_mae"] = round(corr_m["mae"] - raw_m["mae"], 4)
            tsum["improvement_mae"] = round(raw_m["mae"] - corr_m["mae"], 4)
            tsum["improvement_rmse"] = round(raw_m["rmse"] - corr_m["rmse"], 4)
            tsum["harm_rate"] = round(float(np.mean(corr_abs > raw_abs + 1e-6)), 4)
            tsum["selective_raw_error"] = sel_metrics(raw_abs, risk)
            tsum["selective_corrected_error"] = sel_metrics(corr_abs, risk)
        elif ttype == "binary":
            y_true = np.asarray([1 if float(r["y_true"]) >= 0.5 else 0 for r in labeled], dtype=int)
            p_raw = np.clip(np.asarray([float(r["raw_value"]) for r in labeled], dtype=float), 0.0, 1.0)
            p_corr = np.clip(np.asarray([float(r["corrected_value"]) for r in labeled], dtype=float), 0.0, 1.0)
            tsum["raw"] = cls_metrics(y_true, p_raw)
            tsum["corrected"] = cls_metrics(y_true, p_corr)
            raw_ok = (p_raw >= 0.5) == (y_true == 1)
            corr_ok = (p_corr >= 0.5) == (y_true == 1)
            w2r = int((~raw_ok & corr_ok).sum())
            r2w = int((raw_ok & ~corr_ok).sum())
            bin_w2r += w2r
            bin_r2w += r2w
            tsum["flips"] = {"wrong_to_right": w2r, "right_to_wrong": r2w, "net_gain": w2r - r2w}
        else:
            # Multiclass accuracy on predicted_class vs y_true
            raw_acc = sum(1 for r in labeled if str(r.get("raw_class", "")).lower() == str(r["y_true"]).lower()) / len(labeled)
            corr_acc = sum(1 for r in labeled if str(r.get("predicted_class", "")).lower() == str(r["y_true"]).lower()) / len(labeled)
            tsum["raw_accuracy"] = round(raw_acc, 4)
            tsum["corrected_accuracy"] = round(corr_acc, 4)
            tsum["delta_accuracy"] = round(corr_acc - raw_acc, 4)

        task_summaries[tkey] = tsum

    overall: dict[str, Any] = {
        "n": n,
        "parse_ok_rate": parse_ok_rate,
        "n_tasks": len(task_summaries),
    }
    if reg_raw_errs:
        overall["regression_mean_raw_mae"] = round(float(np.mean(reg_raw_errs)), 4)
        overall["regression_mean_corrected_mae"] = round(float(np.mean(reg_corr_errs)), 4)
        overall["regression_delta_mae"] = round(float(np.mean(reg_corr_errs) - np.mean(reg_raw_errs)), 4)
    if bin_w2r or bin_r2w:
        overall["binary_flips"] = {"wrong_to_right": bin_w2r, "right_to_wrong": bin_r2w, "net_gain": bin_w2r - bin_r2w}

    return {"overall": overall, "by_task": task_summaries}


# ---------------------------------------------------------------------------
# Unified Pipeline Runner (Zero-Shot, LoRA-Train, LoRA-Eval, Dry-Run)
# ---------------------------------------------------------------------------
def _build_prediction_row(
    sample: dict[str, Any],
    parsed: dict[str, Any],
    *,
    vlm_key: str,
    visual_mode: str,
    mode: str,
    split: str,
) -> dict[str, Any]:
    head = str(sample.get("native_head") or sample.get("head") or sample.get("task") or "EF")
    spec = HEAD_SPECS.get(head, {})
    task_type = str(sample.get("task_type") or spec.get("type") or "regression")
    model_ver = f"verge:{vlm_key}:{visual_mode}:{mode}"

    row: dict[str, Any] = {
        "sample_id": sample.get("sample_id") or f"{sample.get('study_key', sample.get('clip_key', 's'))}:{head}",
        "study_key": sample.get("study_key") or sample.get("study_handle") or sample.get("study_id"),
        "clip_key": sample.get("clip_key") or sample.get("video_id"),
        "patient_id": sample.get("patient_id") or sample.get("patient_ref"),
        "split": sample.get("split") or split,
        "model": sample.get("model") or sample.get("source_model") or "panecho",
        "task_id": sample.get("task_id") or head,
        "native_head": head,
        "task_type": task_type,
        "raw_value": float(sample.get("raw_value", 0.0)),
        "raw_class": sample.get("raw_class"),
        "y_true": sample.get("y_true"),
        "predicted_error": parsed["predicted_error"],
        "corrected_value": parsed["corrected_value_or_prob"],
        "corrected_probs": parsed.get("class_probs"),
        "predicted_class": parsed.get("predicted_class"),
        "error_risk": parsed["error_risk"],
        "reason": parsed.get("visual_diagnosis") or "",
        "visual_diagnosis": parsed.get("visual_diagnosis") or "",
        "parse_ok": bool(parsed["parse_ok"]),
        "parse_mode": parsed["parse_mode"],
        "vlm": vlm_key,
        "visual_mode": visual_mode,
        "mode": mode,
        "model_version": model_ver,
    }
    return row


def run_vlm_pipeline(
    *,
    samples: list[dict[str, Any]],
    out_dir: Path,
    vlm_key: str,
    visual_mode: str,
    mode: str,
    split: str = "val",
    train_samples: list[dict[str, Any]] | None = None,
    paths_cfg: dict[str, Any] | None = None,
    model_path: Path | None = None,
    adapter_path: Path | None = None,
    cache_root: Path | None = None,
    prototypes: dict[str, np.ndarray] | None = None,
    epochs: int = 1,
    lr: float = 1e-4,
    grad_accum: int = 4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_new_tokens: int = 256,
    seed: int = 20261122,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute zero-shot, LoRA-SFT train, or LoRA eval and persist standardized artifacts."""
    if vlm_key not in VLM_REGISTRY:
        raise ValueError(f"Unsupported --vlm '{vlm_key}'")
    if visual_mode not in VISUAL_MODES:
        raise ValueError(f"Unsupported --visual-mode '{visual_mode}'")
    if mode not in {"zero_shot", "lora_train", "lora_eval"}:
        raise ValueError(f"Unsupported --mode '{mode}'")

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_losses: list[float] = []
    saved_adapter: Path | None = None

    corrector: UnifiedVLMCorrector | None = None
    if not dry_run:
        corrector = UnifiedVLMCorrector(
            vlm_key,
            model_path=model_path,
            paths_cfg=paths_cfg,
            adapter_path=adapter_path if mode == "lora_eval" else None,
        ).load()

        if mode == "lora_train":
            import torch

            torch.manual_seed(seed)
            peft_mod = corrector.setup_lora(r=lora_r, lora_alpha=lora_alpha, gradient_checkpointing=True)
            tr_rows = list(train_samples or [])
            if not tr_rows:
                raise ValueError("lora_train requires non-empty train_samples")
            optimizer = torch.optim.AdamW([p for p in peft_mod.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            peft_mod.train()
            rng = random.Random(seed)
            for ep in range(epochs):
                rng.shuffle(tr_rows)
                optimizer.zero_grad(set_to_none=True)
                for step, row in enumerate(tr_rows, 1):
                    sample = hydrate_sample(row, cache_root=cache_root, prototypes=prototypes)
                    loss = corrector.compute_sft_loss(sample, visual_mode) / max(1, grad_accum)
                    loss.backward()
                    train_losses.append(round(float(loss.item() * max(1, grad_accum)), 4))
                    if step % grad_accum == 0 or step == len(tr_rows):
                        torch.nn.utils.clip_grad_norm_([p for p in peft_mod.parameters() if p.requires_grad], 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    if step % 20 == 0 or step == len(tr_rows):
                        recent = float(np.mean(train_losses[-20:]))
                        print(f"[vlm lora_train ep={ep+1}/{epochs} step={step}/{len(tr_rows)}] recent_loss={recent:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)
            saved_adapter = corrector.save_lora(out_dir / "lora_adapter")
            peft_mod.eval()

    # Run evaluation / inference over `samples`
    pred_rows: list[dict[str, Any]] = []
    n_eval = len(samples)
    for idx_eval, row in enumerate(samples, 1):
        sample = hydrate_sample(row, cache_root=cache_root, prototypes=prototypes)
        if dry_run:
            # Exercise the REAL visual renderer, prompt builder, and JSON parser without GPU weights
            imgs = render_visual_prompt(sample, visual_mode)
            assert len(imgs) in {1, 2, 8}
            sys_p, usr_p = build_vlm_prompt(sample, visual_mode)
            assert sys_p and usr_p
            head = str(sample.get("native_head") or sample.get("head") or "EF")
            spec = HEAD_SPECS.get(head, {})
            ttype = str(sample.get("task_type") or spec.get("type") or "regression")
            raw_val = float(sample.get("raw_value", 0.0))
            if ttype in {"regression", "spatial_regression"}:
                mock_txt = json.dumps({
                    "predicted_error": 1.25,
                    "corrected_value_or_prob": round(raw_val - 1.25, 4),
                    "predicted_class": None,
                    "error_risk": 0.35,
                    "visual_diagnosis": f"dry_run rendered {len(imgs)} image(s) in {visual_mode}",
                })
            elif ttype == "binary":
                p_c = max(0.05, min(0.95, raw_val + 0.08))
                mock_txt = json.dumps({
                    "predicted_error": round(raw_val - p_c, 4),
                    "corrected_value_or_prob": round(p_c, 4),
                    "predicted_class": "positive" if p_c >= 0.5 else "negative",
                    "error_risk": 0.42,
                    "visual_diagnosis": f"dry_run rendered {len(imgs)} image(s) in {visual_mode}",
                })
            else:
                cls_names = list(sample.get("class_names") or spec.get("classes") or ["Mild", "Moderate|Severe", "Normal"])
                probs = {c: round(0.70 if i == 0 else 0.30 / max(1, len(cls_names) - 1), 4) for i, c in enumerate(cls_names)}
                mock_txt = json.dumps({
                    "predicted_error": 0.12,
                    "corrected_value_or_prob": 0.85,
                    "predicted_class": cls_names[0],
                    "class_probs": probs,
                    "error_risk": 0.45,
                    "visual_diagnosis": f"dry_run rendered {len(imgs)} image(s) in {visual_mode}",
                })
            parsed = parse_vlm_output(
                mock_txt,
                task_type=ttype,
                raw_prediction=raw_val,
                class_names=sample.get("class_names") or spec.get("classes"),
                value_bounds=spec.get("bounds"),
            )
        else:
            assert corrector is not None
            parsed = corrector.predict_one(sample, visual_mode=visual_mode, max_new_tokens=max_new_tokens)

        pred_rows.append(
            _build_prediction_row(sample, parsed, vlm_key=vlm_key, visual_mode=visual_mode, mode=mode, split=split)
        )
        if not dry_run and (idx_eval % 15 == 0 or idx_eval == n_eval):
            ok_cnt = sum(1 for r in pred_rows if r.get("parse_ok"))
            print(f"[vlm {mode} {idx_eval}/{n_eval}] parse_ok={ok_cnt}/{idx_eval} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    pred_path = out_dir / f"predictions_{split}.jsonl"
    with pred_path.open("w", encoding="utf-8") as fout:
        for pr in pred_rows:
            fout.write(json.dumps(pr, ensure_ascii=False, allow_nan=False) + "\n")

    eval_summary = evaluate_vlm_predictions(pred_rows)
    metrics_doc: dict[str, Any] = {
        "schema_version": "verge.vlm.eval.v1",
        "vlm": vlm_key,
        "visual_mode": visual_mode,
        "mode": mode,
        "split": split,
        "dry_run": dry_run,
        "predictions_path": str(pred_path),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        **eval_summary,
    }
    if train_losses:
        metrics_doc["train"] = {
            "steps": len(train_losses),
            "mean_loss": round(float(np.mean(train_losses)), 4),
            "final_loss": train_losses[-1],
            "adapter_path": str(saved_adapter) if saved_adapter else None,
        }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, help="Path to paths.yaml")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for metrics.json and predictions_*.jsonl")
    parser.add_argument("--vlm", choices=sorted(VLM_REGISTRY), default="qwen3_vl_8b")
    parser.add_argument("--visual-mode", choices=VISUAL_MODES, default="overlay_grid")
    parser.add_argument("--mode", choices=["zero_shot", "lora_train", "lora_eval"], default="zero_shot")
    parser.add_argument("--manifest", type=Path, help="Evaluation heatmap cache manifest JSON/JSONL")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Optional separate training manifest JSONL for lora_train")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Root directory for heatmap_cache_v1 (defaults to processed_root/verge/heatmap_cache_v1)")
    parser.add_argument("--prototypes", type=Path, default=None, help="Optional .npz containing low-error task prototype heatmaps")
    parser.add_argument("--split", type=str, default="val", help="Evaluation split (default: val)")
    parser.add_argument("--train-split", type=str, default="train", help="Training split when mode=lora_train")
    parser.add_argument("--allow-test", action="store_true", help="Required guard for final locked test split")
    parser.add_argument("--tasks", type=str, default=None, help="Optional comma-separated native_head filter")
    parser.add_argument("--tool", type=str, default=None, help="Optional comma-separated tool filter (e.g. echoprime,panecho)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe-only", action="store_true", help="Run metadata-only VLM compatibility probe and exit")
    args = parser.parse_args()

    paths_cfg = load_paths(args.paths) if args.paths else None

    if args.probe_only:
        args.out.mkdir(parents=True, exist_ok=True)
        compat = probe_vlm_compatibility(paths_cfg)
        (args.out / "metrics.json").write_text(json.dumps(compat, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(compat, indent=2))
        return

    if args.split.lower() == "test" and not args.allow_test:
        raise RuntimeError("Refusing to evaluate split='test' without explicit --allow-test flag.")
    if args.manifest is None:
        raise ValueError("--manifest is required unless --probe-only is set")

    task_set = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    tool_set = {t.strip() for t in args.tool.split(",") if t.strip()} if args.tool else None
    cache_dir = args.cache_dir
    if cache_dir is None and paths_cfg is not None:
        cache_dir = Path(paths_cfg["processed_root"]) / "verge/heatmap_cache_v1"
    if cache_dir is None:
        cache_dir = args.manifest.parent

    eval_rows = stratified_cap(
        load_manifest_rows(args.manifest, split=args.split, tasks=task_set, tools=tool_set),
        args.max_samples,
        seed=args.seed,
    )
    train_rows = None
    tr_manifest = args.train_manifest
    if tr_manifest is None and args.manifest.name.endswith("_val.jsonl"):
        cand_tr = args.manifest.with_name(args.manifest.name.replace("_val.jsonl", "_train.jsonl"))
        if cand_tr.is_file():
            tr_manifest = cand_tr
    if tr_manifest is None:
        tr_manifest = args.manifest
    if args.mode == "lora_train":
        train_rows = stratified_cap(
            load_manifest_rows(tr_manifest, split=args.train_split, tasks=task_set, tools=tool_set),
            args.max_train_samples or args.max_samples,
            seed=args.seed,
        )

    prototypes = load_prototypes(args.prototypes)
    if not prototypes and args.visual_mode == "proto_diff_pair":
        # Compute fold-safe low-error prototypes from training rows only (never eval split)
        proto_src_rows = train_rows if train_rows else load_manifest_rows(tr_manifest, split=args.train_split, tasks=task_set, tools=tool_set)
        if proto_src_rows:
            from ..models.dataset import compute_task_prototypes
            raw_protos = compute_task_prototypes(proto_src_rows[:2000], cache_dir)
            for (tl, hd), pdict in raw_protos.items():
                prototypes[f"{tl}::{hd}"] = pdict["spatial_mean_pixel_map"]
            print(f"[vlm prototypes] computed {len(prototypes)} train-only task prototype(s) from {tr_manifest.name}", flush=True)
    metrics = run_vlm_pipeline(
        samples=eval_rows,
        train_samples=train_rows,
        out_dir=args.out,
        vlm_key=args.vlm,
        visual_mode=args.visual_mode,
        mode=args.mode,
        split=args.split,
        paths_cfg=paths_cfg,
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        cache_root=cache_dir,
        prototypes=prototypes,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps(metrics["overall"], indent=2))


if __name__ == "__main__":
    main()
