#!/usr/bin/env python3
"""Populate GT-free single-video EchoPrime predictions (`echoprime_corrected`) into an existing
`single_video_bundle_v2.json` WITHOUT modifying any PanEcho predictions, clip keys, or cohorts.

Sources (all 100% GT-free):
  1. Cached per-video 512-dim EchoPrime embeddings in `cache/a2/live_tools/v1/videos_echoprime/*.json`,
     decoded into all 21 phenotypes via native `EchoPrimeRetrieval.predict([emb], corrected=True)`.
  2. Optional VERGE `mimic_echoprime_{train,val,test}.jsonl` manifests (reads ONLY GT-free
     `clip_keys`, `native_head`, `clip_raw_preds` — NEVER reads targets) to align the 13
     VERGE-covered EchoPrime heads onto the exact deterministic `w0` tensor.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sonoharness.models.study import EchoPrimeRetrieval


def _study_key_16(study_handle: str) -> str:
    return hashlib.sha256(study_handle.encode("utf-8")).hexdigest()[:16]


def _clip_key_from_object_id(study_key: str, object_id: str) -> str:
    return f"mimic_{study_key}_{hashlib.sha256(object_id.encode('utf-8')).hexdigest()[:12]}_w0"


def _load_verge_ep_w0(manifest_paths: list[Path]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if rec.get("tool") != "echoprime":
                    continue
                head = str(rec.get("native_head") or "")
                cks = rec.get("clip_keys") or []
                raws = rec.get("clip_raw_preds") or []
                if not head or len(cks) != len(raws):
                    continue
                for ck, rv in zip(cks, raws):
                    ck_s = str(ck)
                    if ck_s.endswith("_w0") and isinstance(rv, (int, float)):
                        out[ck_s][head] = float(rv)
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--sv-bundle", type=Path, required=True)
    parser.add_argument("--verge-ep-manifests", type=Path, nargs="*", default=[])
    parser.add_argument("--backup", action="store_true", default=True)
    args = parser.parse_args()

    os.umask(0o077)
    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    croot = Path(cfg["cache_root"]) / "a2/live_tools/v1"
    runtime_idx = json.loads(
        (Path(cfg["processed_root"]) / "a2/runtime_assets/a2_live_v4_fullkg_context/index.json").read_text(encoding="utf-8")
    )

    if args.backup:
        bak = args.sv_bundle.with_suffix(".bak_panecho_only.json")
        if not bak.is_file():
            shutil.copy2(args.sv_bundle, bak)

    bundle = json.loads(args.sv_bundle.read_text(encoding="utf-8"))
    studies = bundle["studies"]

    # Map clip_key -> dicom_path from runtime index (GT-free)
    clip_to_dicom: dict[str, str] = {}
    for handle, st_obj in runtime_idx["studies"].items():
        sk = _study_key_16(handle)
        for o in st_obj.get("objects") or []:
            dp = str(o.get("dicom_path") or "")
            oid = str(o.get("object_id") or "")
            if dp and oid:
                clip_to_dicom[_clip_key_from_object_id(sk, oid)] = dp

    # Load cached per-video EchoPrime 512-dim embeddings keyed by dicom_path
    needed_dicoms = {
        clip_to_dicom[v["inventory"]["clip_key"]]
        for v in studies.values()
        if v.get("inventory", {}).get("clip_key") in clip_to_dicom
    }
    dicom_to_emb: dict[str, list[float]] = {}
    ep_cache_dir = croot / "videos_echoprime"
    if ep_cache_dir.is_dir():
        for ef in ep_cache_dir.glob("*.json"):
            if ef.stat().st_size == 0:
                continue
            d = json.loads(ef.read_text(encoding="utf-8"))
            dp = str((d.get("signature") or {}).get("input", {}).get("path") or "")
            if dp in needed_dicoms:
                emb = (d.get("payload") or {}).get("embedding")
                if isinstance(emb, list) and len(emb) >= 64:
                    dicom_to_emb[dp] = emb

    verge_w0 = _load_verge_ep_w0(list(args.verge_ep_manifests or []))
    print(
        f"Matched embeddings: {len(dicom_to_emb)}/{len(needed_dicoms)} needed DICOMs; "
        f"VERGE EchoPrime w0 clips: {len(verge_w0)}",
        flush=True,
    )

    retrieval = EchoPrimeRetrieval(runtime_idx["echoprime_assets"]) if dicom_to_emb else None
    n_from_emb = 0
    n_from_w0_only = 0
    n_w0_aligned = 0
    n_missing = 0

    for vhandle, entry in studies.items():
        inv = entry.setdefault("inventory", {})
        preds = entry.setdefault("predictions", {})
        ck = inv.get("clip_key")
        dp = clip_to_dicom.get(ck) if ck else None

        ep_pred: dict[str, float] = {}
        if dp and dp in dicom_to_emb and retrieval is not None:
            raw_out = retrieval.predict([dicom_to_emb[dp]], corrected=True)
            for k, val in raw_out.items():
                ep_pred[str(k)] = round(float(val), 6)
            n_from_emb += 1

        if ck and ck in verge_w0:
            if not ep_pred:
                n_from_w0_only += 1
            for hk, hv in verge_w0[ck].items():
                ep_pred[hk] = round(float(hv), 6)
            n_w0_aligned += 1

        if ep_pred:
            preds["echoprime_corrected"] = ep_pred
            inv["echoprime_compatible_videos"] = 1
        else:
            inv["echoprime_compatible_videos"] = 0
            n_missing += 1

    args.sv_bundle.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {
        "total_videos": len(studies),
        "populated_from_embedding_knn": n_from_emb,
        "populated_from_verge_w0_only": n_from_w0_only,
        "verge_w0_aligned": n_w0_aligned,
        "total_with_echoprime": n_from_emb + n_from_w0_only,
        "missing_echoprime": n_missing,
    }
    print("Populated single_video_bundle_v2 EchoPrime:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
