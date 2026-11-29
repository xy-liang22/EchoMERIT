#!/usr/bin/env python3
"""Build GT-free dual-tool (PanEcho + EchoPrime + 5-Fold VERGE m2_dist_gated) assets for external MIMICEchoQA (622).

Single-pass shared deterministic `w0` 16-frame extraction:
1. Decodes each local MIMICEchoQA `.mp4` once and extracts deterministic `w0` 16 frames
   via `verge.heatmaps.cache.sample_cycle_windows(..., n_windows=1)[0]`.
2. Runs PanEcho (all 40 native heads + attribution maps) and EchoPrime (all 21 phenotypes
   via `EchoPrimeRetrieval(..., corrected=True)` + `w0` attribution maps) on the exact same `w0` window.
3. Saves compressed attribution maps (`maps/{panecho,echoprime}/<clip_key>.npz`), builds
   `mimicechoqa_bundle_v1.json` (100% compatible with `StudyCacheBackend`), offline evaluator
   `mimicechoqa_cohort_622.json`, and GT-free `actor_inputs_mimicechoqa_622.json`.
4. Runs all 5 frozen VERGE M2 folds (`DAY2-OOF-V1/oof_v1_joint_f0..f4`) on the 622 maps and
   exports `mimicechoqa_m2_dist_gated_actor_safe.jsonl` via `export_verge_caches.py dist5fold`
   (strictly GT-free, verified by `assert_gt_free_payload`).

Install EchoMERIT with the vision extras; both packages are supplied by this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.harness.correction import assert_gt_free_payload
from sonoharness.models.study import EchoPrimeRetrieval


def _sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _sha12(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def _decode_mp4_rgb(mp4_path: Path) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Zero frames decoded from {mp4_path}")
    return np.stack(frames, axis=0), fps


def _sample_w0_16(frames: np.ndarray, fps: float, sample_cycle_windows_fn: Any) -> np.ndarray:
    wins = sample_cycle_windows_fn(len(frames), fps, n_windows=1)
    win = wins[0]
    idxs = win.get("frame_indices")
    if idxs is None:
        s = int(win.get("start_frame", 0))
        e = int(win.get("end_frame", max(0, len(frames) - 1)))
        idxs = np.linspace(s, max(s, e), 16).round().astype(int)
    idxs = np.clip(np.asarray(idxs, dtype=int), 0, len(frames) - 1)
    if len(idxs) != 16:
        idxs = np.linspace(int(idxs[0]), int(idxs[-1]), 16).round().astype(int)
    return frames[idxs]


def _load_60task_schema(manifest_dir: Path) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Read exact `(native_head, task_id, task_type)` task definitions from existing VERGE test manifests."""
    pan_tasks: set[tuple[str, str, str]] = set()
    ep_tasks: set[tuple[str, str, str]] = set()
    for fn, dst in [("mimic_panecho_test.jsonl", pan_tasks), ("mimic_echoprime_test.jsonl", ep_tasks)]:
        p = manifest_dir / fn
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                dst.add((str(r["native_head"]), str(r["task_id"]), str(r["task_type"])))
    return sorted(pan_tasks), sorted(ep_tasks)


def _extract_panecho_all40(pan_model: Any, x_pan: torch.Tensor, task_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one inference-mode native forward pass on PanEcho to collect all 40 activated head outputs.

    Uses `pan_model(x_pan)` directly (not raw `torch.sigmoid` on logits) so PanEcho's native
    `1 - sigmoid(out)` inversion for the 7 inverted binary heads (`MVStenosis`, `AVStructure`,
    `RASize`, `RVSystolicFunction`, `LVWallThickness-increased-modsev`,
    `LVWallThickness-increased-any`, `pericardial-effusion`) is preserved identically to
    `study_bundle.json` and `PANECHO_HEADS`.
    """
    out: dict[str, Any] = {}
    with torch.inference_mode():
        raw_dict = pan_model(x_pan)
        for spec in task_specs:
            head = str(spec["name"])
            ttype = str(spec["type"])
            val = raw_dict[head]
            arr = val[0].detach().float().cpu().numpy()
            if ttype == "multi-class_classification":
                out[head] = [float(v) for v in arr.reshape(-1)]
            elif arr.size == 1:
                out[head] = float(arr.reshape(-1)[0])
            else:
                out[head] = [float(v) for v in arr.reshape(-1)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--verge-paths", type=Path, required=True)
    parser.add_argument("--verge-src", type=Path, default=ROOT / "src")
    parser.add_argument("--verge-oof-dir", type=Path, required=True)
    parser.add_argument("--verge-manifest-dir", type=Path, required=True)
    parser.add_argument("--out-bundle", type=Path, required=True)
    parser.add_argument("--out-cohort", type=Path, required=True)
    parser.add_argument("--out-actor-inputs", type=Path, required=True)
    parser.add_argument("--out-verge-cache", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.umask(0o077)
    sys.path.insert(0, str(args.verge_src))

    from verge.engine.train_nn import evaluate_frozen_checkpoints
    from verge.heatmaps.cache import panecho_ordinal_probs, sample_cycle_windows, save_maps_npz
    from verge.heatmaps.extractors import EchoPrimeExtractor, PanEchoExtractor
    from verge.tools.encoders import echoprime_clip_from_frames, load_echoprime, load_panecho, panecho_clip

    # Also import dist5fold helper from sibling script
    sys.path.insert(0, str(ROOT / "scripts/sonoharness"))
    from export_verge_caches import export_5fold_distribution

    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    vcfg = yaml.safe_load(args.verge_paths.read_text(encoding="utf-8"))
    eqa_json = Path(cfg["datasets"]["mimic_echoqa"])
    eqa_rows = json.loads(eqa_json.read_text(encoding="utf-8"))
    if args.limit > 0:
        eqa_rows = eqa_rows[: args.limit]
    mp4_root_01 = eqa_json.parent / "0.1"

    runtime_idx = json.loads(
        (Path(cfg["processed_root"]) / "a2/runtime_assets/a2_live_v4_fullkg_context/index.json").read_text(encoding="utf-8")
    )
    ep_retrieval = EchoPrimeRetrieval(runtime_idx["echoprime_assets"])

    pan_tasks, ep_tasks = _load_60task_schema(args.verge_manifest_dir)
    print(f"Loaded VERGE 60-task schema: {len(pan_tasks)} PanEcho + {len(ep_tasks)} EchoPrime", flush=True)

    # 1. Build offline cohort & GT-free actor inputs (100% deterministic)
    cohort_items: list[dict[str, Any]] = []
    actor_items: list[dict[str, Any]] = []
    video_jobs: list[dict[str, Any]] = []

    for idx, row in enumerate(eqa_rows):
        mid = str(row["messages_id"])
        qa_id = f"eqa_{idx:04d}_{mid[:8]}"
        v_rel = str(row["videos"][0])
        mp4_path = mp4_root_01 / v_rel.split("0.1/", 1)[-1]
        if not mp4_path.is_file():
            raise FileNotFoundError(f"Missing MIMICEchoQA mp4: {mp4_path}")
        parts = v_rel.split("files/", 1)[-1].split("/")
        pat_ref = parts[1] if len(parts) >= 2 else f"eqa_pat_{idx:04d}"
        study_raw = str(row.get("study") or f"eqa_s_{idx:04d}")
        study_handle = f"eqa_clip_{idx:04d}_{_sha12(v_rel)}"
        study_key = _sha16(study_handle)
        clip_key = f"mimic_{study_key}_{_sha12(v_rel)}_w0"
        view_name = str(row.get("view") or "Unknown")

        options: dict[str, str] = {}
        for opt_k in ("A", "B", "C", "D"):
            val = row.get(f"option_{opt_k}")
            if val is not None and str(val).strip():
                options[opt_k] = str(val).strip()

        q_text = str(row["question"]).strip()
        ans_letter = str(row["correct_option"]).strip().upper()

        cohort_items.append(
            {
                "qa_id": qa_id,
                "messages_id": mid,
                "task_id": "EXT_MIMICECHOQA",
                "category": str(row.get("structure") or "Unknown"),
                "question_format": "mcq",
                "study_handle": study_handle,
                "study_id_raw": study_raw,
                "patient_ref": pat_ref,
                "split": "test",
                "evaluation_group": "external_mimicechoqa",
                "view": view_name,
                "question": q_text,
                "options": options,
                "expected_decision": "ANSWER",
                "correct_option": ans_letter,
                "expected_answer": ans_letter,
                "answer_text": str(row.get("answer") or ""),
            }
        )
        actor_items.append(
            {
                "qa_id": qa_id,
                "study_handle": study_handle,
                "question": q_text,
                "options": options,
            }
        )
        video_jobs.append(
            {
                "idx": idx,
                "study_handle": study_handle,
                "study_key": study_key,
                "clip_key": clip_key,
                "patient_key": _sha16(pat_ref),
                "view": view_name,
                "mp4_path": str(mp4_path),
            }
        )

    args.out_cohort.parent.mkdir(parents=True, exist_ok=True)
    args.out_cohort.write_text(
        json.dumps(
            {
                "schema_version": "sonoharness.v2.external_mimicechoqa_cohort",
                "source": str(eqa_json),
                "count": len(cohort_items),
                "items": cohort_items,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    args.out_actor_inputs.parent.mkdir(parents=True, exist_ok=True)
    args.out_actor_inputs.write_text(
        json.dumps(
            {
                "schema_version": "sonoharness.v2.actor_inputs",
                "count": len(actor_items),
                "items": actor_items,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote cohort ({len(cohort_items)}) -> {args.out_cohort}", flush=True)
    print(f"Wrote GT-free actor inputs ({len(actor_items)}) -> {args.out_actor_inputs}", flush=True)

    # 2. Extract shared w0 PanEcho (40 heads) + EchoPrime (21 heads) + VERGE attribution maps
    cache_dir = args.work_dir / "heatmap_cache"
    pan_map_dir = cache_dir / "maps/panecho"
    ep_map_dir = cache_dir / "maps/echoprime"
    pan_map_dir.mkdir(parents=True, exist_ok=True)
    ep_map_dir.mkdir(parents=True, exist_ok=True)

    # Support resume via per-clip JSON cache
    clip_meta_dir = args.work_dir / "clip_preds"
    clip_meta_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    need_extract = [
        j
        for j in video_jobs
        if not (
            (clip_meta_dir / f"{j['clip_key']}.json").is_file()
            and (pan_map_dir / f"{j['clip_key']}.npz").is_file()
            and (ep_map_dir / f"{j['clip_key']}.npz").is_file()
        )
    ]
    print(f"MIMICEchoQA clips total={len(video_jobs)}, remaining to extract={len(need_extract)}", flush=True)

    if need_extract:
        pan_model, pan_meta = load_panecho(vcfg, dev)
        pan_ext = PanEchoExtractor(pan_model, pan_meta["task_specs"], device=dev)
        ep_bundle, _ = load_echoprime(vcfg, dev)
        ep_ext = EchoPrimeExtractor(ep_bundle, device=dev)

        t_start = time.perf_counter()
        for k_i, job in enumerate(need_extract, start=1):
            ck = job["clip_key"]
            frames, fps = _decode_mp4_rgb(Path(job["mp4_path"]))
            fr16 = _sample_w0_16(frames, fps, sample_cycle_windows)

            # PanEcho shared w0 extraction (maps + all 40 native heads)
            x_pan = panecho_clip(fr16).unsqueeze(0).to(dev)
            pan_res = pan_ext.extract(x_pan)
            pan_all40 = _extract_panecho_all40(pan_model, x_pan, pan_meta["task_specs"])
            save_maps_npz(pan_map_dir / f"{ck}.npz", pan_res)

            # EchoPrime shared w0 extraction (maps + 21 corrected retrieval phenotypes)
            x_ep = echoprime_clip_from_frames(fr16, zoom=0.1).unsqueeze(0).to(dev)
            ep_res = ep_ext.extract(x_ep)
            save_maps_npz(ep_map_dir / f"{ck}.npz", ep_res)

            vp_arr = np.asarray(ep_res["view_probs"], dtype=np.float32).reshape(-1)
            vp_onehot = np.zeros_like(vp_arr, dtype=np.float32)
            vp_onehot[int(np.argmax(vp_arr))] = 1.0
            ep_emb = np.concatenate(
                [
                    np.asarray(ep_res["clip_embed"], dtype=np.float32).reshape(-1),
                    vp_onehot,
                ]
            ).tolist()
            ep_all21_raw = ep_retrieval.predict([ep_emb], corrected=True)
            ep_all21: dict[str, float] = {}
            for hk, hv in ep_all21_raw.items():
                fv = float(hv)
                if np.isfinite(fv):
                    ep_all21[str(hk)] = round(fv, 6)

            # Extract exact w0 raw_preds for VERGE manifest alignment (filtering NaN padding)
            pan_verge_raw: dict[str, Any] = {}
            pan_heads_arr = list(pan_res["head_names"])
            for h_idx, h_name in enumerate(pan_heads_arr):
                rp = np.asarray(pan_res["raw_preds"][h_idx], dtype=np.float32).reshape(-1)
                vals = [float(x) for x in rp if np.isfinite(x)]
                if vals:
                    pan_verge_raw[str(h_name)] = vals

            ep_verge_raw: dict[str, float] = {}
            ep_heads_arr = list(ep_res["head_names"])
            for h_idx, h_name in enumerate(ep_heads_arr):
                rp = float(np.asarray(ep_res["raw_preds"][h_idx], dtype=np.float32).reshape(-1)[0])
                if np.isfinite(rp):
                    ep_verge_raw[str(h_name)] = rp
                    ep_all21[str(h_name)] = round(rp, 6)

            clip_doc = {
                "study_handle": job["study_handle"],
                "study_key": job["study_key"],
                "clip_key": ck,
                "patient_key": job["patient_key"],
                "view": job["view"],
                "panecho_all40": pan_all40,
                "echoprime_corrected": ep_all21,
                "pan_verge_raw": pan_verge_raw,
                "ep_verge_raw": ep_verge_raw,
            }
            (clip_meta_dir / f"{ck}.json").write_text(json.dumps(clip_doc, allow_nan=False), encoding="utf-8")

            if k_i % 25 == 0 or k_i == len(need_extract):
                dt = time.perf_counter() - t_start
                print(
                    f"  [extract] {k_i}/{len(need_extract)} clips | elapsed={dt:.1f}s ({dt / k_i:.2f}s/clip)",
                    flush=True,
                )

        del pan_ext, pan_model, ep_ext, ep_bundle
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Assemble `mimicechoqa_bundle_v1.json` + GT-free VERGE manifest rows
    studies_bundle: dict[str, Any] = {}
    verge_rows: list[dict[str, Any]] = []

    for job in video_jobs:
        ck = job["clip_key"]
        cd = json.loads((clip_meta_dir / f"{ck}.json").read_text(encoding="utf-8"))
        sh = cd["study_handle"]
        sk = cd["study_key"]
        pk = cd["patient_key"]
        vw = cd["view"]

        studies_bundle[sh] = {
            "inventory": {
                "input_scope": "single_video",
                "detected_view": vw,
                "view_confidence": 1.0,
                "study_key": sk,
                "object_count": 1,
                "video_count": 1,
                "panecho_compatible_videos": 1,
                "echoprime_compatible_videos": 1,
                "clip_key": ck,
                "w0_aligned": True,
            },
            "demographics": {},
            "predictions": {
                "panecho": cd["panecho_all40"],
                "echoprime_corrected": cd["echoprime_corrected"],
            },
        }

        pan_vr = cd["pan_verge_raw"]
        for head, tid, ttype in pan_tasks:
            if head not in pan_vr:
                continue
            vec = np.asarray(pan_vr[head], dtype=np.float32)
            if ttype == "multiclass":
                if len(vec) >= 3:
                    ord_p = [float(x) for x in panecho_ordinal_probs(vec, head)]
                else:
                    p_abn = float(np.clip(float(vec[0]), 1e-4, 1.0 - 1e-4))
                    ord_p = [round(1.0 - p_abn, 6), round(p_abn * 0.5, 6), round(p_abn * 0.5, 6)]
                raw_val: Any = ord_p
                t_val, t_cls = 0.0, 0
            elif ttype == "binary":
                if len(vec) >= 3:
                    ord_p = panecho_ordinal_probs(vec, head)
                    raw_val = float(1.0 - ord_p[0])
                else:
                    raw_val = float(vec[0])
                t_val, t_cls = 0.0, 0
            else:
                raw_val = float(vec[0])
                t_val, t_cls = 0.0, None

            verge_rows.append(
                {
                    "sample_id": f"panecho_{sk}_{tid}_single",
                    "track": "mimic_panecho",
                    "split": "test",
                    "patient_key": pk,
                    "study_key": sk,
                    "tool": "panecho",
                    "task_id": tid,
                    "native_head": head,
                    "task_type": ttype,
                    "target_value": t_val,
                    "target_class": t_cls,
                    "clip_keys": [ck],
                    "video_weights": [1.0],
                    "view_labels": [vw],
                    "study_raw_pred": raw_val,
                    "clip_raw_preds": [raw_val],
                    "gran_level": "single_video",
                }
            )

        ep_vr = cd["ep_verge_raw"]
        for head, tid, ttype in ep_tasks:
            if head not in ep_vr:
                continue
            raw_f = float(ep_vr[head])
            if ttype == "multiclass":
                p_abn = float(np.clip(raw_f, 1e-4, 1.0 - 1e-4))
                raw_val = [round(1.0 - p_abn, 6), round(p_abn * 0.5, 6), round(p_abn * 0.5, 6)]
                t_val, t_cls = 0.0, 0
            elif ttype == "binary":
                raw_val = float(np.clip(raw_f, 0.0, 1.0))
                t_val, t_cls = 0.0, 0
            else:
                raw_val = raw_f
                t_val, t_cls = 0.0, None

            verge_rows.append(
                {
                    "sample_id": f"echoprime_{sk}_{tid}_single",
                    "track": "mimic_echoprime",
                    "split": "test",
                    "patient_key": pk,
                    "study_key": sk,
                    "tool": "echoprime",
                    "task_id": tid,
                    "native_head": head,
                    "task_type": ttype,
                    "target_value": t_val,
                    "target_class": t_cls,
                    "clip_keys": [ck],
                    "video_weights": [1.0],
                    "view_labels": [vw],
                    "study_raw_pred": raw_val,
                    "clip_raw_preds": [raw_val],
                    "gran_level": "single_video",
                }
            )

    args.out_bundle.parent.mkdir(parents=True, exist_ok=True)
    args.out_bundle.write_text(
        json.dumps(
            {
                "schema_version": "sonoharness.v2.mimicechoqa_dual_tool_bundle",
                "actor_safe": True,
                "count": len(studies_bundle),
                "studies": studies_bundle,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote dual-tool MIMICEchoQA bundle ({len(studies_bundle)} clips) -> {args.out_bundle}", flush=True)
    print(f"Built {len(verge_rows)} GT-free VERGE single-video inference rows", flush=True)

    # 4. Run 5-fold frozen VERGE M2 inference -> export 100% GT-free `m2_dist_gated` cache
    fold_dirs = [
        args.verge_oof_dir / "20261123T051109Z_oof_v1_joint_f0",
        args.verge_oof_dir / "20261123T052721Z_oof_v1_joint_f1",
        args.verge_oof_dir / "20261123T054134Z_oof_v1_joint_f2",
        args.verge_oof_dir / "20261123T054154Z_oof_v1_joint_f3",
        args.verge_oof_dir / "20261123T054158Z_oof_v1_joint_f4",
    ]
    risk_json = args.verge_oof_dir / "20261123T084114Z_merged_60task_5fold_v1/metrics.json"
    pretrained_root = Path(vcfg["pretrained_root"])
    fold_pred_files: list[Path] = []

    for fi, fckpt in enumerate(fold_dirs):
        fout_dir = args.work_dir / f"verge_5fold/f{fi}"
        fpred = fout_dir / "predictions_test.jsonl"
        if not fpred.is_file() or fpred.stat().st_size == 0:
            print(f"--- Running 5-Fold VERGE M2 fold {fi} on {len(verge_rows)} MIMICEchoQA rows ---", flush=True)
            fout_dir.mkdir(parents=True, exist_ok=True)
            evaluate_frozen_checkpoints(
                [fckpt],
                verge_rows,
                cache_dir,
                fout_dir,
                split_label="test",
                device=dev,
                pretrained_root=pretrained_root,
                risk_gate_from=risk_json,
                batch_size=128,
                max_videos=1,
                num_workers=0,
                no_amp=False,
                preload_ram=True,
                bootstrap_n=10,
                seed=20261122,
            )
        fold_pred_files.append(fpred)

    n_exported = export_5fold_distribution(
        fold_pred_files,
        args.out_verge_cache,
        mode="m2_dist_gated",
        model_version="verge_m2_dist_gated_5fold",
    )
    # Extra paranoid check on first 100 rows
    with args.out_verge_cache.open("r", encoding="utf-8") as fh:
        for li, ln in enumerate(fh):
            if li >= 100:
                break
            assert_gt_free_payload(json.loads(ln), f"mimicechoqa_verge[{li}]")
    print(f"Exported {n_exported} GT-free VERGE m2_dist_gated records -> {args.out_verge_cache}", flush=True)


if __name__ == "__main__":
    main()
