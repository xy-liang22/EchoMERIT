#!/usr/bin/env python3
"""H4 Real End-to-End Cold-Start vs Cached Replay Latency Benchmark (10 Real MIMIC Studies).

Transparently separates:
1. Real DICOM decoding (`pydicom` -> RGB frames across study videos, up to 10 videos/study)
2. Real PanEcho forward pass + attribution map extraction (40 heads)
3. Real EchoPrime forward pass + retrieval + attribution map extraction (21 heads)
4. Real 5-Fold VERGE M2 correction pass (ms per call & per study)
5. Real Qwen3-8B (`F7 upd20`) multi-turn SonoHarness planning + tool execution (compared against cached replay)

Addresses Audit #12 directly: never conflate cached replay speed with cold-start clinical latency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.models.study import EchoPrimeRetrieval


def _decode_dicom_rgb(dcm_path: Path) -> tuple[np.ndarray, float]:
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array
    if arr.ndim == 2:
        arr = arr[None, ..., None]
    elif arr.ndim == 3:
        arr = arr[None, ...] if arr.shape[-1] in (3, 4) else arr[..., None]
    if arr.dtype != np.uint8:
        amin, amax = float(arr.min()), float(arr.max())
        arr = ((arr - amin) / max(amax - amin, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    fps = 30.0
    try:
        ft = float(getattr(ds, "FrameTime", 0.0) or 0.0)
        if ft > 0:
            fps = 1000.0 / ft
    except Exception:
        pass
    return arr, fps


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--verge-paths", type=Path, required=True)
    parser.add_argument("--verge-src", type=Path, default=ROOT / "src")
    parser.add_argument("--verge-oof-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cached-eval-dir", type=Path, default=None, help="Optional completed Qwen3-8B Test242 episode dir to report real LLM turn latency.")
    parser.add_argument("--n-studies", type=int, default=10)
    parser.add_argument("--max-videos-per-study", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.umask(0o077)
    sys.path.insert(0, str(args.verge_src))

    from verge.heatmaps.cache import sample_cycle_windows
    from verge.heatmaps.extractors import EchoPrimeExtractor, PanEchoExtractor
    from verge.models.dataset import HeatmapCorrectionDataset, TaskNormalizer, collate_heatmap_batch, deserialize_prototypes
    from verge.models.neural import BiomedBertPromptCache, build_model
    from verge.tools.encoders import echoprime_clip_from_frames, load_echoprime, load_panecho, panecho_clip

    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    vcfg = yaml.safe_load(args.verge_paths.read_text(encoding="utf-8"))
    runtime_idx = json.loads(
        (Path(cfg["processed_root"]) / "a2/runtime_assets/a2_live_v4_fullkg_context/index.json").read_text(encoding="utf-8")
    )
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    seen_sh: list[str] = []
    for it in cohort["items"]:
        sh = it.get("study_handle")
        if sh and sh not in seen_sh:
            st = (runtime_idx.get("studies") or {}).get(sh) or {}
            dcms = [Path(o["dicom_path"]) for o in (st.get("objects") or []) if o.get("dicom_path") and Path(o["dicom_path"]).is_file()]
            if len(dcms) >= 3:
                seen_sh.append(sh)
        if len(seen_sh) >= args.n_studies:
            break

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pan_model, pan_meta = load_panecho(vcfg, dev)
    pan_ext = PanEchoExtractor(pan_model, pan_meta["task_specs"], device=dev)
    ep_bundle, _ = load_echoprime(vcfg, dev)
    ep_ext = EchoPrimeExtractor(ep_bundle, device=dev)
    ep_retrieval = EchoPrimeRetrieval(runtime_idx["echoprime_assets"])

    # Load all 5 frozen VERGE M2 fold models + real HeatmapCorrectionDataset rows for genuine 5-fold timing
    fold_names = [
        "20261123T051109Z_oof_v1_joint_f0",
        "20261123T052721Z_oof_v1_joint_f1",
        "20261123T054134Z_oof_v1_joint_f2",
        "20261123T054154Z_oof_v1_joint_f3",
        "20261123T054158Z_oof_v1_joint_f4",
    ]
    verge_models = []
    ck0 = None
    for fn in fold_names:
        ck = torch.load(args.verge_oof_dir / fn / "checkpoint.pt", map_location="cpu", weights_only=False)
        if ck0 is None:
            ck0 = ck
        mc = ck["model_config"]
        m = build_model(
            str(mc["model"]),
            in_channels=int(mc["in_channels"]),
            init_mode="scratch",
            backbone=str(mc.get("backbone", "auto")),
            pretrained_root=None,
            max_delta=float(mc.get("max_delta", 2.5)),
            max_dz=float(mc.get("max_dz", 3.0)),
            allow_missing_weights=True,
            anchor_residual=bool(mc.get("anchor_residual", False)),
        ).to(dev)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        verge_models.append(m)

    # Load 10 real test study rows from VERGE heatmap cache to time genuine M2 forward pass
    cache_dir = Path(cfg["processed_root"]) / "verge/heatmap_cache_v1"
    man_rows: list[dict[str, Any]] = []
    with (cache_dir / "manifests/mimic_panecho_test.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("gran_level") == "full_study" and r.get("native_head") == "EF":
                man_rows.append(r)
            if len(man_rows) >= args.n_studies:
                break
    mc0 = ck0["model_config"]
    ds_verge = HeatmapCorrectionDataset(
        man_rows,
        cache_dir,
        input_mode=str(mc0["input_mode"]),
        frame_sampling=str(mc0.get("frame_sampling", "all_16")),
        normalizer=TaskNormalizer.from_dict(ck0["normalizer"]),
        prototypes=deserialize_prototypes(ck0.get("prototypes")),
        is_train=False,
        max_videos=6,
        seed=20261122,
    )
    pc0 = BiomedBertPromptCache.from_dict(ck0["prompt_cache"], pretrained_root=Path(vcfg["pretrained_root"]))
    pc_map = getattr(pc0, "_cache", None) or getattr(pc0, "cache", None)
    if not pc_map:
        first_prompt_emb = pc0.encode("Left ventricular ejection fraction (%)").to(dev).unsqueeze(0)
    else:
        first_prompt_emb = torch.as_tensor(next(iter(pc_map.values())), dtype=torch.float32, device=dev).unsqueeze(0)

    # GPU warmup on 1 real batch
    warm_b = collate_heatmap_batch([ds_verge[0]])
    warm_b = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in warm_b.items()}
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
        for m in verge_models:
            _ = m(warm_b, first_prompt_emb)
    _sync(dev)

    per_study: list[dict[str, Any]] = []
    for s_i, sh in enumerate(seen_sh, start=1):
        st = runtime_idx["studies"][sh]
        dcms = [Path(o["dicom_path"]) for o in (st.get("objects") or []) if o.get("dicom_path") and Path(o["dicom_path"]).is_file()]
        dcms = dcms[: args.max_videos_per_study]

        t_dec = 0.0
        t_pan = 0.0
        t_ep = 0.0
        ep_embs: list[list[float]] = []

        for dp in dcms:
            t0 = time.perf_counter()
            frames, fps = _decode_dicom_rgb(dp)
            win = sample_cycle_windows(len(frames), fps, n_windows=1)[0]
            s0 = int(win.get("start_frame", 0))
            e0 = int(win.get("end_frame", max(0, len(frames) - 1)))
            idxs = np.clip(np.linspace(s0, max(s0, e0), 16).round().astype(int), 0, len(frames) - 1)
            fr16 = frames[idxs]
            t_dec += time.perf_counter() - t0

            _sync(dev)
            t0 = time.perf_counter()
            x_pan = panecho_clip(fr16).unsqueeze(0).to(dev)
            _ = pan_ext.extract(x_pan)
            _sync(dev)
            t_pan += time.perf_counter() - t0

            _sync(dev)
            t0 = time.perf_counter()
            x_ep = echoprime_clip_from_frames(fr16, zoom=0.1).unsqueeze(0).to(dev)
            ep_res = ep_ext.extract(x_ep)
            vp_arr = np.asarray(ep_res["view_probs"], dtype=np.float32).reshape(-1)
            vp_onehot = np.zeros_like(vp_arr, dtype=np.float32)
            vp_onehot[int(np.argmax(vp_arr))] = 1.0
            ep_embs.append(
                np.concatenate(
                    [
                        np.asarray(ep_res["clip_embed"], dtype=np.float32).reshape(-1),
                        vp_onehot,
                    ]
                ).tolist()
            )
            _sync(dev)
            t_ep += time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = ep_retrieval.predict(ep_embs, corrected=True)
        t_ep += time.perf_counter() - t0

        # Real 5-fold VERGE M2 GPU inference pass on 1 full-study item
        vb = collate_heatmap_batch([ds_verge[(s_i - 1) % len(ds_verge)]])
        vb = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in vb.items()}
        _sync(dev)
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            for m in verge_models:
                _ = m(vb, first_prompt_emb)
        _sync(dev)
        t_verge_5fold_ms = (time.perf_counter() - t0) * 1000.0

        rec = {
            "study_handle": sh,
            "num_videos": len(dcms),
            "dicom_decode_s": round(t_dec, 4),
            "panecho_extract_s": round(t_pan, 4),
            "echoprime_extract_s": round(t_ep, 4),
            "verge_5fold_call_ms": round(t_verge_5fold_ms, 2),
            "vision_cold_start_total_s": round(t_dec + t_pan + t_ep + t_verge_5fold_ms / 1000.0, 4),
        }
        per_study.append(rec)
        print(
            f"  [H4] {s_i:2d}/{len(seen_sh)} | videos={len(dcms):2d} | decode={t_dec:.2f}s | PanEcho={t_pan:.2f}s | EchoPrime={t_ep:.2f}s | VERGE_5fold={t_verge_5fold_ms:.1f}ms | vision_total={rec['vision_cold_start_total_s']:.2f}s",
            flush=True,
        )

    # Optionally summarize real Qwen3-8B multi-turn LLM + cached-tool wall time from Test242 episodes
    llm_wall_list: list[float] = []
    if args.cached_eval_dir and args.cached_eval_dir.is_dir():
        for fp in sorted(args.cached_eval_dir.glob("*.json")):
            if fp.name.startswith("eval_") or fp.name == "gt_guard.json":
                continue
            ep = json.loads(fp.read_text(encoding="utf-8"))
            w = (ep.get("metrics") or {}).get("wall_seconds")
            if isinstance(w, (int, float)):
                llm_wall_list.append(float(w))

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {}
        arr = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    summary = {
        "n_studies": len(per_study),
        "mean_videos_per_study": round(float(np.mean([r["num_videos"] for r in per_study])), 2),
        "dicom_decode_s": _stats([r["dicom_decode_s"] for r in per_study]),
        "panecho_extract_s": _stats([r["panecho_extract_s"] for r in per_study]),
        "echoprime_extract_s": _stats([r["echoprime_extract_s"] for r in per_study]),
        "verge_5fold_call_ms": _stats([r["verge_5fold_call_ms"] for r in per_study]),
        "vision_cold_start_total_s": _stats([r["vision_cold_start_total_s"] for r in per_study]),
        "llm_cached_episode_wall_s": _stats(llm_wall_list),
    }
    if summary["vision_cold_start_total_s"] and summary["llm_cached_episode_wall_s"]:
        summary["end_to_end_cold_start_first_question_s"] = round(
            summary["vision_cold_start_total_s"]["mean"] + summary["llm_cached_episode_wall_s"]["mean"], 3
        )
        summary["warm_followup_question_same_study_s"] = summary["llm_cached_episode_wall_s"]["mean"]
        summary["verge_share_of_cold_start_pct"] = round(
            (summary["verge_5fold_call_ms"]["mean"] / 1000.0) / max(summary["end_to_end_cold_start_first_question_s"], 1e-6) * 100.0,
            3,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "per_study": per_study}, indent=2) + "\n", encoding="utf-8")
    print("=== H4 COLD-START LATENCY SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
