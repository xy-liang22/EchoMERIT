#!/usr/bin/env python3
"""Evaluate Direct Vision-Language Model baselines (zero external tools, native visual frames)
across SonoEchoBench visual test benchmarks (`study_test242`, `sv_test_v2`, `spatial_test_v2`, `mimicechoqa_622`).

Reuses `verge.models.vlm.UnifiedVLMCorrector` so all 4 local VLMs load cleanly with zero OOM:
- `medgemma_4b` (`MedGemma-1.5-4B-IT`)
- `llava_video_7b` (`LLaVA-Video-7B-Qwen2`)
- `qwen3_vl_8b` (`Qwen3-VL-8B-Instruct`)
- `qwen3_vl_32b_fp8` (`Qwen3-VL-32B-Instruct-FP8`)

Outputs standard SonoHarness episode JSONs (`--resume` supported) and scores with the exact
offline `src/sonoharness/eval/scorer.py` evaluator (transparently reporting Answer Acc alongside
Strict Acc; spatial segmentation masks and pixel caliper landmarks are transparently marked as
unsupported by text-only VLM decoders).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pydicom
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.eval.scorer import aggregate_evaluations, evaluate_episode


SYSTEM_PROMPT = (
    "You are a board-certified echocardiography specialist. "
    "Examine the provided echocardiogram frames carefully and answer the clinical question concisely. "
    "Output ONLY your final answer in one of these exact formats:\n"
    "- For multiple-choice questions: `Answer: <LETTER>` (e.g., `Answer: B`)\n"
    "- For numeric measurements: `Answer: <NUMBER> <UNIT>` (e.g., `Answer: 55 %` or `Answer: 4.8 cm`)\n"
    "- For Yes/No or categorical questions: `Answer: <LABEL>`\n"
    "- ONLY if the question asks about a finding or pathology that truly cannot be assessed from transthoracic echocardiography views, output: `ABSTAIN`"
)

SYSTEM_PROMPT_WITH_COVERAGE = (
    "You are a board-certified echocardiography specialist operating under a strict clinical scope policy. "
    "Examine the provided echocardiogram frames carefully and answer the clinical question concisely.\n"
    "Supported clinical concepts (ANSWER these whenever asked):\n"
    "- Left/right ventricular and atrial chamber dimensions, volumes, wall thickness (LVH), systolic/diastolic function, LVEF, GLS, TAPSE, RV S', wall motion abnormalities\n"
    "- Aortic, mitral, and tricuspid valve stenosis or regurgitation, AV peak velocity/gradient, bicuspid AV, MAC, LVOT obstruction\n"
    "- Pericardial effusion, RVSP / TR peak gradient / pulmonary hypertension, elevated RAP / IVC pressure, aortic root diameter, prosthetic/device presence (TAVR, pacemaker, Impella, MitraClip)\n"
    "- Derived formulas (LAVI, LV mass, LVMI, RWT, FS, stroke volume, Bernoulli gradient) and ASE guideline grading.\n"
    "Unsupported clinical concepts (MUST output `ABSTAIN` — do NOT guess):\n"
    "- Atrial septal defect / patent foramen ovale / interatrial septum shunt (ASD/PFO)\n"
    "- Mitral valve prolapse (MVP)\n"
    "- Pulmonic / pulmonary valve morphology, stenosis, or regurgitation\n"
    "- Intracardiac mass, thrombus, or vegetation\n"
    "- Aortic arch coarctation\n"
    "- Prosthetic paravalvular / perivalvular leak.\n"
    "Output ONLY your final answer in one of these exact formats:\n"
    "- For multiple-choice questions: `Answer: <LETTER>` (e.g., `Answer: B`)\n"
    "- For numeric measurements: `Answer: <NUMBER> <UNIT>` (e.g., `Answer: 55 %` or `Answer: 4.8 cm`)\n"
    "- For Yes/No or categorical questions: `Answer: <LABEL>`\n"
    "- For unsupported concepts listed above, output: `ABSTAIN`"
)


def _resize_pil(rgb: np.ndarray, size: int = 224) -> Image.Image:
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    elif rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    im = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    return im.resize((size, size), Image.BICUBIC)


def _decode_dicom_frames(dcm_path: Path, n_frames: int = 8, size: int = 224) -> list[Image.Image]:
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array
    if arr.ndim == 2:
        arr = arr[None, ..., None]
    elif arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = arr[None, ...]
        else:
            arr = arr[..., None]
    t = arr.shape[0]
    idxs = np.linspace(0, max(0, t - 1), min(n_frames, max(1, t))).round().astype(int)
    imgs: list[Image.Image] = []
    for i in idxs:
        fr = arr[i]
        if fr.dtype != np.uint8:
            fmin, fmax = float(fr.min()), float(fr.max())
            fr = ((fr - fmin) / max(fmax - fmin, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        if fr.ndim == 3 and fr.shape[-1] == 1:
            fr = np.repeat(fr, 3, axis=-1)
        imgs.append(_resize_pil(fr, size=size))
    return imgs


def _decode_video_frames(vid_path: Path, n_frames: int = 8, size: int = 224) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vid_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if total > 0:
        idxs = set(np.linspace(0, max(0, total - 1), min(n_frames, max(1, total))).round().astype(int).tolist())
        fi = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fi in idxs:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            fi += 1
    else:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if len(frames) > n_frames:
            idxs = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
            frames = [frames[i] for i in idxs]
    cap.release()
    if not frames:
        raise RuntimeError(f"Zero frames decoded from {vid_path}")
    return [_resize_pil(fr, size=size) for fr in frames]


def _extract_study_images(
    study_handle: str,
    runtime_idx: dict[str, Any],
    *,
    max_frames: int = 8,
    size: int = 224,
    frames_per_clip: int = 0,
) -> list[Image.Image]:
    st = (runtime_idx.get("studies") or {}).get(study_handle) or {}
    objs = [o for o in (st.get("objects") or []) if o.get("dicom_path") and Path(o["dicom_path"]).is_file()]
    if not objs:
        return []
    if frames_per_clip > 0:
        n_clips = max(1, max_frames // frames_per_clip)
        if len(objs) >= n_clips:
            pick_idx = np.linspace(0, len(objs) - 1, n_clips).round().astype(int)
            chosen = [objs[i] for i in pick_idx]
        else:
            chosen = objs
        imgs: list[Image.Image] = []
        for o in chosen:
            try:
                imgs.extend(_decode_dicom_frames(Path(o["dicom_path"]), n_frames=frames_per_clip, size=size))
            except Exception:
                continue
            if len(imgs) >= max_frames:
                break
        return imgs[:max_frames]
    # Pick up to `max_frames` distinct videos evenly spread across the study, 1 mid-frame each
    if len(objs) >= max_frames:
        pick_idx = np.linspace(0, len(objs) - 1, max_frames).round().astype(int)
        chosen = [objs[i] for i in pick_idx]
        imgs: list[Image.Image] = []
        for o in chosen:
            try:
                fr = _decode_dicom_frames(Path(o["dicom_path"]), n_frames=1, size=size)
                if fr:
                    imgs.append(fr[0])
            except Exception:
                continue
        if imgs:
            return imgs
    # Otherwise decode multiple frames across the available videos
    per_vid = max(1, max_frames // max(1, len(objs)))
    imgs = []
    for o in objs:
        try:
            imgs.extend(_decode_dicom_frames(Path(o["dicom_path"]), n_frames=per_vid, size=size))
        except Exception:
            continue
        if len(imgs) >= max_frames:
            break
    return imgs[:max_frames]


def _build_user_prompt(case: dict[str, Any]) -> str:
    q = str(case["question"]).strip()
    opts = case.get("options")
    lines = [f"Question: {q}"]
    if isinstance(opts, dict) and opts:
        lines.append("Options:")
        for k in sorted(opts.keys()):
            lines.append(f"  {k}. {opts[k]}")
        lines.append("Respond with `Answer: <LETTER>` (or `ABSTAIN` if not assessable).")
    elif case.get("question_format") == "open_numeric":
        lines.append("Respond with `Answer: <NUMBER> <UNIT>` (or `ABSTAIN` if not assessable).")
    else:
        lines.append("Respond with `Answer: <CONCISE ANSWER>` (or `ABSTAIN` if not assessable).")
    return "\n".join(lines)


def _parse_vlm_answer(raw_text: str, case: dict[str, Any]) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    # Strip any <think>...</think> block if present
    txt_clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    if not txt_clean:
        txt_clean = txt

    if re.search(r"^\s*(?:Answer\s*:\s*)?ABSTAIN\b", txt_clean, flags=re.IGNORECASE) or (
        re.search(r"\bABSTAIN\b", txt_clean, flags=re.IGNORECASE)
        and not re.search(r"Answer\s*:\s*(?!ABSTAIN\b)", txt_clean, flags=re.IGNORECASE)
    ):
        return {"decision": "ABSTAIN", "choice": None, "numeric_value": None, "numeric_unit": None, "answer_line": "ABSTAIN", "raw_text": txt[:600], "evidence_ids": []}

    qfmt = str(case.get("question_format") or "mcq")
    opts = case.get("options") or {}

    if qfmt == "mcq" or (isinstance(opts, dict) and opts):
        m = re.search(r"Answer\s*:\s*\(?([A-D])\)?\b", txt_clean, flags=re.IGNORECASE)
        if not m:
            m = re.search(r"^\s*\(?([A-D])\)?(?:[\.\)\:\s]|$)", txt_clean, flags=re.IGNORECASE)
        if not m:
            low = txt_clean.lower()
            for k in sorted(opts.keys()):
                ov = str(opts[k]).strip().lower()
                if ov and ov in low:
                    return {"decision": "ANSWER", "choice": k.upper(), "answer_line": k.upper(), "raw_text": txt[:600], "evidence_ids": []}
            m = re.search(r"\b([A-D])\b", txt_clean)
        ans = m.group(1).upper() if m else ""
        return {"decision": "ANSWER", "choice": ans, "answer_line": ans or txt_clean[:40], "raw_text": txt[:600], "evidence_ids": []}

    if qfmt == "open_numeric":
        m = re.search(r"Answer\s*:\s*([-+]?\d+(?:\.\d+)?)\s*([A-Za-z%/²2\^\-\.\s]{0,14})", txt_clean, flags=re.IGNORECASE)
        if not m:
            m = re.search(r"([-+]?\d+(?:\.\d+)?)\s*(%|cm|mm|m/s|cm/s|mmhg|ml/m2|ml|g/m2|g)?", txt_clean, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "").strip().split()[0] if (m.group(2) and m.group(2).strip()) else None
            return {"decision": "ANSWER", "numeric_value": val, "numeric_unit": unit, "answer_line": f"{val} {unit or ''}".strip(), "raw_text": txt[:600], "evidence_ids": []}
        return {"decision": "ANSWER", "numeric_value": None, "numeric_unit": None, "answer_line": txt_clean[:40], "raw_text": txt[:600], "evidence_ids": []}

    # open_categorical / abstention
    m = re.search(r"Answer\s*:\s*(.+)", txt_clean, flags=re.IGNORECASE)
    ans_str = (m.group(1).strip().splitlines()[0] if m else txt_clean.splitlines()[0]).strip()
    if re.match(r"^abstain\b", ans_str, flags=re.IGNORECASE):
        return {"decision": "ABSTAIN", "choice": None, "answer_line": "ABSTAIN", "raw_text": txt[:600], "evidence_ids": []}
    return {"decision": "ANSWER", "answer_line": ans_str[:80], "raw_text": txt[:600], "evidence_ids": []}


def _generate_one(vlm: Any, images: list[Image.Image], user_prompt: str, max_new_tokens: int = 128, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    visual_mode = "multi_frame_video" if len(images) > 1 else "overlay_grid"
    if vlm._llava_wrapper is not None:
        return vlm._llava_wrapper.generate(
            images, system_prompt, user_prompt, is_video=(len(images) > 1), max_new_tokens=max_new_tokens
        )
    msgs = vlm._build_hf_messages(images, system_prompt, user_prompt, visual_mode, target_text=None)
    extra_kw = {"do_sample_frames": False} if (vlm.spec.family == "qwen3_vl" and visual_mode == "multi_frame_video") else {}
    inputs = vlm.processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **extra_kw
    )
    model_device = next(vlm.model.parameters()).device
    inputs = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])
    with torch.no_grad():
        gen_ids = vlm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = gen_ids[:, prompt_len:]
    return vlm.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _build_sv_clip_to_dicom(runtime_idx: dict[str, Any], sv_bundle: dict[str, Any]) -> dict[str, Path]:
    import hashlib

    clip_to_dcm: dict[str, Path] = {}
    for handle, st_obj in (runtime_idx.get("studies") or {}).items():
        sk = hashlib.sha256(handle.encode("utf-8")).hexdigest()[:16]
        for o in st_obj.get("objects") or []:
            dp = str(o.get("dicom_path") or "")
            oid = str(o.get("object_id") or "")
            if dp and oid:
                ck = f"mimic_{sk}_{hashlib.sha256(oid.encode('utf-8')).hexdigest()[:12]}_w0"
                clip_to_dcm[ck] = Path(dp)
    out: dict[str, Path] = {}
    for sh, entry in (sv_bundle.get("studies") or {}).items():
        ck = (entry.get("inventory") or {}).get("clip_key")
        if ck and ck in clip_to_dcm:
            out[sh] = clip_to_dcm[ck]
    return out


def _build_eqa_mp4_map(eqa_json: Path, cohort_items: list[dict[str, Any]]) -> dict[str, Path]:
    raw_rows = json.loads(eqa_json.read_text(encoding="utf-8"))
    by_mid = {str(r["messages_id"]): (eqa_json.parent / "0.1" / str(r["videos"][0]).split("0.1/", 1)[-1]) for r in raw_rows}
    out: dict[str, Path] = {}
    for it in cohort_items:
        mid = str(it.get("messages_id") or "")
        if mid in by_mid:
            out[it["qa_id"]] = by_mid[mid]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--verge-paths", type=Path, required=True)
    parser.add_argument("--verge-src", type=Path, default=ROOT / "src")
    parser.add_argument("--vlm", required=True, choices=["medgemma_4b", "llava_video_7b", "qwen3_vl_8b", "qwen3_vl_32b_fp8"])
    parser.add_argument("--benchmark", required=True, choices=["study_test242", "sv_test_v2", "spatial_test_v2", "mimicechoqa_622"])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--study-frames-per-clip", type=int, default=0, help="If >0, sample K frames per clip across max_frames//K clips for study_test242.")
    parser.add_argument("--coverage-prompt", action="store_true", help="Include explicit supported/unsupported clinical scope boundary list in system prompt.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.umask(0o077)
    sys.path.insert(0, str(args.verge_src))
    from verge.models.vlm import UnifiedVLMCorrector

    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    vcfg = yaml.safe_load(args.verge_paths.read_text(encoding="utf-8"))
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    items = cohort["items"]
    if args.limit > 0:
        items = items[: args.limit]

    ep_dir = args.output_dir / "direct_vlm"
    ep_dir.mkdir(parents=True, exist_ok=True)

    runtime_idx = None
    sv_dcm_map: dict[str, Path] = {}
    eqa_mp4_map: dict[str, Path] = {}
    if args.benchmark in ("study_test242", "sv_test_v2"):
        runtime_idx = json.loads(
            (Path(cfg["processed_root"]) / "a2/runtime_assets/a2_live_v4_fullkg_context/index.json").read_text(encoding="utf-8")
        )
    if args.benchmark == "sv_test_v2":
        sv_bundle = json.loads(
            (Path(cfg["processed_root"]) / "a2/runtime_assets/sonoharness_v2_bundle/single_video_bundle_v2.json").read_text(encoding="utf-8")
        )
        sv_dcm_map = _build_sv_clip_to_dicom(runtime_idx, sv_bundle)
    if args.benchmark == "mimicechoqa_622":
        eqa_mp4_map = _build_eqa_mp4_map(Path(cfg["datasets"]["mimic_echoqa"]), items)

    remaining = [it for it in items if not (ep_dir / f"{it['qa_id']}.json").is_file()]
    print(f"[{args.vlm} | {args.benchmark}] total={len(items)}, remaining={len(remaining)}", flush=True)

    if remaining:
        t_load = time.perf_counter()
        vlm = UnifiedVLMCorrector(args.vlm, paths_cfg=vcfg, device="cuda").load()
        print(f"Loaded {args.vlm} in {time.perf_counter() - t_load:.1f}s", flush=True)

        t0 = time.perf_counter()
        for idx_i, it in enumerate(remaining, start=1):
            qid = it["qa_id"]
            qfmt = str(it.get("question_format") or "")
            t_case = time.perf_counter()

            # Text-output VLMs cannot natively emit dense binary segmentation masks or sub-pixel caliper coordinates
            if qfmt in ("spatial_mask", "spatial_landmarks"):
                ep = {
                    "qa_id": qid,
                    "arm": "direct_vlm",
                    "vlm_key": args.vlm,
                    "evidence": {},
                    "trace": [],
                    "final": {
                        "decision": "ABSTAIN",
                        "answer": None,
                        "evidence_ids": [],
                        "raw_text": "unsupported_spatial_output_for_text_vlm",
                    },
                    "metrics": {
                        "tool_calls": 0,
                        "invalid_tool_calls": 0,
                        "wall_seconds": round(time.perf_counter() - t_case, 4),
                        "num_frames": 0,
                    },
                }
            else:
                imgs: list[Image.Image] = []
                if args.benchmark == "study_test242":
                    imgs = _extract_study_images(
                        it["study_handle"],
                        runtime_idx,
                        max_frames=args.max_frames,
                        size=args.image_size,
                        frames_per_clip=args.study_frames_per_clip,
                    )
                elif args.benchmark == "sv_test_v2":
                    dcm = sv_dcm_map.get(it["study_handle"])
                    if dcm and dcm.is_file():
                        imgs = _decode_dicom_frames(dcm, n_frames=args.max_frames, size=args.image_size)
                elif args.benchmark == "spatial_test_v2":
                    asset = it.get("spatial_asset") or {}
                    vp = Path(str(asset.get("path") or ""))
                    if vp.is_file():
                        imgs = _decode_video_frames(vp, n_frames=args.max_frames, size=args.image_size)
                elif args.benchmark == "mimicechoqa_622":
                    mp = eqa_mp4_map.get(qid)
                    if mp and mp.is_file():
                        imgs = _decode_video_frames(mp, n_frames=args.max_frames, size=args.image_size)

                if not imgs:
                    raw_text = "ABSTAIN (no visual frames available)"
                    parsed = {"decision": "ABSTAIN", "answer": None, "raw_text": raw_text, "evidence_ids": []}
                else:
                    usr_p = _build_user_prompt(it)
                    sys_p = SYSTEM_PROMPT_WITH_COVERAGE if args.coverage_prompt else SYSTEM_PROMPT
                    raw_text = _generate_one(vlm, imgs, usr_p, max_new_tokens=args.max_new_tokens, system_prompt=sys_p)
                    parsed = _parse_vlm_answer(raw_text, it)

                ep = {
                    "qa_id": qid,
                    "arm": "direct_vlm",
                    "vlm_key": args.vlm,
                    "evidence": {},
                    "trace": [],
                    "final": parsed,
                    "metrics": {
                        "tool_calls": 0,
                        "invalid_tool_calls": 0,
                        "wall_seconds": round(time.perf_counter() - t_case, 4),
                        "num_frames": len(imgs),
                    },
                }

            (ep_dir / f"{qid}.json").write_text(
                json.dumps(ep, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if idx_i % 20 == 0 or idx_i == len(remaining):
                dt = time.perf_counter() - t0
                print(
                    f"  [{args.vlm}|{args.benchmark}] {idx_i}/{len(remaining)} | elapsed={dt:.1f}s ({dt/idx_i:.2f}s/case) | last={ep['final'].get('decision')}/{ep['final'].get('choice') or ep['final'].get('answer_line')}",
                    flush=True,
                )

        del vlm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Offline evaluation via exact SonoHarness scorer
    per_case = []
    for it in items:
        ep = json.loads((ep_dir / f"{it['qa_id']}.json").read_text(encoding="utf-8"))
        per_case.append(evaluate_episode(ep, it))
    summary = aggregate_evaluations(per_case)
    ov = summary["overall"]
    out_eval = args.output_dir / "eval_direct_vlm.json"
    out_eval.write_text(
        json.dumps({"vlm": args.vlm, "benchmark": args.benchmark, "summary": summary, "per_case": per_case}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"DONE [{args.vlm} | {args.benchmark}] N={ov['n']} | AnswerAcc={ov['accuracy']*100:.2f}% | StrictAcc={ov['strict_accuracy']*100:.2f}% | Soft={ov['mean_soft_score']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
