"""Offline builder for SonoEchoBench Single-Video Subset & Single-Video Val Proxy.

Uses ONLY locally cached p10 per-video PanEcho 40-head predictions and EchoPrime view
classifications (`cache/a2/live_tools/v1/{videos_panecho, views, videos_echoprime}`),
strictly inheriting `patient_split_v2` (0 leakage; MIMICEchoQA test patients untouched).

Mirrors MIMICEchoQA's single-video structure by pairing each clinical task with its
clinically appropriate canonical echo view (A4C, PLAX, PSAX, Subcostal, Apical Doppler),
enabling leakage-free Single-Video Val Proxy development and Single-Video Train augmentation.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sonoharness.tools.catalog import PANECHO_HEADS

# Clinically appropriate canonical view priority per task prefix / task ID
TASK_VIEW_PREFS: dict[str, list[str]] = {
    # Apical 4-chamber preferred (LV EF, chamber sizes, MR/TR, LAVI, WMA, RV function, composites)
    "M_EF": ["A4C", "A2C", "A3C", "Parasternal_Long"],
    "M_LAVOL": ["A4C", "A2C", "Parasternal_Long"],
    "M_LVEDV": ["A4C", "A2C"],
    "M_LVESV": ["A4C", "A2C"],
    "M_TAPSE": ["A4C", "Subcostal"],
    "M_EE_AVG": ["A4C", "Apical_Doppler"],
    "M_TR_GRAD": ["Apical_Doppler", "A4C", "Parasternal_Short"],
    "M_AV_VMAX": ["Apical_Doppler", "A5C", "Parasternal_Long", "Parasternal_Short"],
    # Parasternal long-axis preferred (LV dimensions, wall thickness, aortic root, LVOT, effusion)
    "M_LVIDD": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "M_LVIDS": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "M_IVSD": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "M_LVPWD": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "M_LAIDS": ["Parasternal_Long", "A4C"],
    "M_LVOT": ["Parasternal_Long", "A3C", "A5C"],
    "M_AOROOT": ["Parasternal_Long", "A3C", "Parasternal_Short"],
    # Binary / Severity / Derived / Guideline / Composite / Unsupported
    "B_EFFUSION": ["Parasternal_Long", "Subcostal", "A4C", "Parasternal_Short"],
    "B_LVH": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "S_LVH": ["Parasternal_Long", "Parasternal_Short", "A4C"],
    "B_AOROOT_DIL": ["Parasternal_Long", "A3C", "Parasternal_Short"],
    "B_RAP": ["Subcostal", "A4C", "Parasternal_Long"],
    "B_AS": ["Parasternal_Long", "Parasternal_Short", "A5C", "Apical_Doppler"],
    "S_AS": ["Parasternal_Long", "Parasternal_Short", "A5C", "Apical_Doppler"],
    "B_AR": ["Doppler_Parasternal_Long", "Parasternal_Long", "A5C", "A3C"],
    "S_AR": ["Doppler_Parasternal_Long", "Parasternal_Long", "A5C", "A3C"],
    "B_MR": ["A4C", "Parasternal_Long", "A2C", "A3C"],
    "S_MR": ["A4C", "Parasternal_Long", "A2C", "A3C"],
    "B_TR": ["A4C", "Parasternal_Short", "Subcostal"],
    "S_TR": ["A4C", "Parasternal_Short", "Subcostal"],
    "B_PHTN": ["Apical_Doppler", "A4C", "Parasternal_Short"],
    "S_PHTN": ["Apical_Doppler", "A4C", "Parasternal_Short"],
}
DEFAULT_VIEW_PREFS = ["A4C", "Parasternal_Long", "Parasternal_Short", "A2C", "Subcostal", "A3C"]


TASK_PRIMARY_HEAD: dict[str, str] = {
    "M_EF": "EF", "G_LVEF_CAT": "EF", "C_BIVENT_FUNC": "LVSystolicFunction",
    "M_LAVOL": "LAVol", "D_LAVI": "LAVol", "G_LAVI_ABN": "LAVol", "G_LAVI_SEV": "LAVol",
    "M_LVEDV": "LVEDV", "M_LVESV": "LVESV", "D_SV": "LVEDV",
    "M_TAPSE": "TAPSE", "G_TAPSE_ABN": "TAPSE",
    "M_EE_AVG": "E|EAvg",
    "M_TR_GRAD": "TVPkGrad", "B_PHTN": "TVPkGrad", "S_PHTN": "TVPkGrad",
    "M_AV_VMAX": "AVPkVel(m|s)", "D_AV_GRAD": "AVPkVel(m|s)", "G_AV_VEL_SEV": "AVPkVel(m|s)",
    "M_LVIDD": "LVIDd", "D_LVIDD_MM": "LVIDd", "D_FS": "LVIDd", "D_LVMASS": "LVIDd", "D_LVMI": "LVIDd", "G_LV_GEOM": "LVIDd",
    "M_LVIDS": "LVIDs",
    "M_IVSD": "IVSd", "M_LVPWD": "LVPWd", "D_RWT": "LVPWd",
    "M_LAIDS": "LAIDs2D", "M_LVOT": "LVOTDiam", "M_AOROOT": "AORoot", "B_AOROOT_DIL": "AORoot",
    "B_LVH": "LVWallThickness-increased-any", "S_LVH": "LVWallThickness-increased-modsev",
    "B_LA_DIL": "LASize", "S_LA_DIL": "LASize", "C_LEFT_REMODEL": "LASize",
    "B_RV_DIL": "RVSize", "S_RV_DIL": "RVSize", "C_BIVENT_SIZE": "LVSize",
    "B_RV_DYSF": "RVSystolicFunction", "B_RA_DIL": "RASize", "S_RA_DIL": "RASize",
    "B_LV_DIL": "LVSize", "B_WMA": "LVWallMotionAbnormalities", "B_EFFUSION": "pericardial-effusion",
    "B_MR": "MVRegurgitation", "S_MR": "MVRegurgitation", "C_AV_MV_TV_REG": "MVRegurgitation",
    "B_TR": "TVRegurgitation", "S_TR": "TVRegurgitation",
    "B_AR": "AVRegurg", "S_AR": "AVRegurg", "C_AV_DISEASE": "AVStenosis",
    "B_AS": "AVStenosis", "S_AS": "AVStenosis", "B_RAP": "RAP-8-or-higher",
}


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _study_key_16(study_handle: str) -> str:
    return hashlib.sha256(study_handle.encode("utf-8")).hexdigest()[:16]


def _clip_key_from_object_id(study_key: str, object_id: str) -> str:
    return f"mimic_{study_key}_{hashlib.sha256(object_id.encode('utf-8')).hexdigest()[:12]}_w0"


def _load_verge_sv_clip_index(
    manifest_paths: list[Path],
) -> tuple[
    dict[tuple[str, str], tuple[str, str]],
    dict[tuple[str, str], tuple[str, str]],
    dict[str, dict[str, Any]],
]:
    """Read GT-free unsupervised clip selection (`study_key`, `task_id`, `native_head`, `clip_keys`, `view_labels`,
    and deterministic w0 PanEcho `clip_raw_preds` for regression, native binary, and multiclass heads)
    from VERGE manifests (NEVER reads `target_value` / `target_class`)."""
    by_task: dict[tuple[str, str], tuple[str, str]] = {}
    by_head: dict[tuple[str, str], tuple[str, str]] = {}
    w0_preds: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                gran = rec.get("gran_level")
                sk = str(rec.get("study_key") or "")
                cks = rec.get("clip_keys") or []
                vws = rec.get("view_labels") or []
                raws = rec.get("clip_raw_preds") or []
                if not sk or not cks:
                    continue
                tid = str(rec.get("task_id") or "")
                head = str(rec.get("native_head") or "")
                tt = str(rec.get("task_type") or "")
                spec = PANECHO_HEADS.get(head) if head else None
                htype = spec.get("type") if spec else None

                # Preserve exact deterministic w0 PanEcho predictions across regression, native binary,
                # and multiclass heads so None vs M0 vs VERGE M2 compare apples-to-apples on the
                # identical 16-frame w0 window (0 frame-sampling mismatch).
                if spec is not None and raws and len(raws) == len(cks):
                    for raw_ck, rv in zip(cks, raws):
                        ck_str = str(raw_ck)
                        if not ck_str.endswith("_w0"):
                            continue
                        if htype == "regression" and tt == "regression" and isinstance(rv, (int, float)):
                            w0_preds[ck_str][head] = float(rv)
                        elif htype == "binary" and tt == "binary" and isinstance(rv, (int, float)):
                            w0_preds[ck_str][head] = float(rv)
                        elif (
                            htype == "multiclass"
                            and tt == "multiclass"
                            and isinstance(rv, list)
                            and len(rv) == len(spec["classes"])
                        ):
                            w0_preds[ck_str][head] = [float(x) for x in rv]

                if gran != "single_video":
                    continue
                ck = str(cks[0])
                # Canonical w0 key if window suffix is _w1
                if ck.endswith("_w1"):
                    ck = ck[:-3] + "_w0"
                vw = str(vws[0]) if vws else "A4C"
                if tid and (sk, tid) not in by_task:
                    by_task[(sk, tid)] = (ck, vw)
                if head and (sk, head) not in by_head:
                    by_head[(sk, head)] = (ck, vw)
    return by_task, by_head, dict(w0_preds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Existing sonoechobench_v1 directory")
    parser.add_argument("--study-bundle", type=Path, required=True, help="Existing GT-free study_bundle.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for single_video benchmark")
    parser.add_argument("--out-bundle", type=Path, required=True, help="Output GT-free single_video_bundle.json")
    parser.add_argument(
        "--verge-sv-manifests",
        type=Path,
        nargs="*",
        default=[],
        help="Optional VERGE single_video manifest JSONLs for exact PanEcho attention-weighted clip alignment (GT-free fields only).",
    )
    args = parser.parse_args()

    os.umask(0o077)
    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    croot = Path(cfg["cache_root"]) / "a2/live_tools/v1"
    runtime_idx = json.loads((Path(cfg["processed_root"]) / "a2/runtime_assets/a2_live_v4_fullkg_context/index.json").read_text())
    study_bundle = json.loads(args.study_bundle.read_text(encoding="utf-8"))

    # Map DICOM path -> (study_handle, object_id, study_key, clip_key) deterministically from runtime index
    bundle_keys = set(study_bundle["studies"].keys())
    real_to_handle: dict[str, str] = {}
    dicom_to_clip_meta: dict[str, tuple[str, str, str, str]] = {}
    for handle, st_obj in runtime_idx["studies"].items():
        if handle not in bundle_keys:
            continue
        objs = st_obj.get("objects") or []
        if not objs:
            continue
        sk = _study_key_16(handle)
        folder_sid = Path(objs[0]["dicom_path"]).parent.name
        real_to_handle[folder_sid] = handle
        for o in objs:
            dp = str(o.get("dicom_path") or "")
            oid = str(o.get("object_id") or "")
            if dp and oid:
                ck = _clip_key_from_object_id(sk, oid)
                dicom_to_clip_meta[dp] = (handle, oid, sk, ck)

    verge_by_task, verge_by_head, verge_w0_preds = _load_verge_sv_clip_index(list(args.verge_sv_manifests or []))
    if verge_by_task or verge_by_head:
        print(
            f"Loaded VERGE SV clip index: {len(verge_by_task)} (study,task), "
            f"{len(verge_by_head)} (study,head), {len(verge_w0_preds)} clips with full w0 head alignment"
        )

    # 1. Load cached view labels keyed by DICOM path
    path_to_view: dict[str, tuple[str, float]] = {}
    for vf in (croot / "views").glob("*.json"):
        if vf.stat().st_size == 0:
            continue
        d = json.loads(vf.read_text())
        p = d["signature"]["input"]["path"]
        pl = d["payload"]
        v = pl.get("view")
        probs = pl.get("probabilities") or [0.5]
        if v:
            path_to_view[p] = (str(v), float(max(probs)))

    for ef in (croot / "videos_echoprime").glob("*.json"):
        if ef.stat().st_size == 0:
            continue
        d = json.loads(ef.read_text())
        p = d["signature"]["input"]["path"]
        v = d["payload"].get("view")
        if isinstance(v, dict):
            v = v.get("view")
        if v and p not in path_to_view:
            path_to_view[p] = (str(v), 0.75)

    # 2. Load cached single-video PanEcho 40-head predictions with exact VERGE clip_key & parent_study_handle
    study_view_videos: dict[str, dict[str, list[tuple[float, str, str, str, dict[str, Any]]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    clip_key_to_entry: dict[str, tuple[str, str, float, str, str, dict[str, Any]]] = {}
    print(f"Mapped {len(real_to_handle)} folder studies -> study_bundle handles (bundle total={len(bundle_keys)})")

    n_matched_vids = 0
    for pf in (croot / "videos_panecho").glob("*.json"):
        if pf.stat().st_size == 0:
            continue
        d = json.loads(pf.read_text())
        p = d["signature"]["input"]["path"]
        pred = d["payload"].get("prediction")
        if not isinstance(pred, dict) or len(pred) < 20:
            continue
        meta = dicom_to_clip_meta.get(p)
        if meta is not None:
            shandle, oid, sk, ckey = meta
        else:
            folder_sid = Path(p).parent.name
            shandle = real_to_handle.get(folder_sid)
            if not shandle:
                continue
            sk = _study_key_16(shandle)
            ckey = ""
        view, conf = path_to_view.get(p, ("Unknown", 0.5))
        vhandle = "sv_" + _stable_hash(f"{shandle}|{Path(p).name}")[:14]
        if ckey:
            clip_key_to_entry[ckey] = (shandle, view, conf, vhandle, sk, pred)
        if view != "Unknown":
            study_view_videos[shandle][view].append((conf, vhandle, sk, ckey, pred))
            n_matched_vids += 1

    for sh in study_view_videos:
        for vw in study_view_videos[sh]:
            study_view_videos[sh][vw].sort(key=lambda x: -x[0])

    print(f"Loaded {n_matched_vids} single-video PanEcho predictions across {len(study_view_videos)} mapped studies ({len(clip_key_to_entry)} with exact clip_key)")

    # 3. Pair existing sonoechobench_v1 tasks with canonical single-view video per study
    sv_bundle_studies: dict[str, Any] = {}
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    view_usage = collections.Counter()
    verge_aligned_cnt = collections.Counter()

    for tfile in sorted((args.dataset_root / "tasks").glob("*.json")):
        tdoc = json.loads(tfile.read_text(encoding="utf-8"))
        for item in tdoc.get("items", []):
            sh = item.get("study_handle")
            split = item.get("split")
            if split not in by_split or sh not in study_view_videos:
                continue
            tid = item["task_id"]
            sk = _study_key_16(sh)

            # Prefer PanEcho's canonical unsupervised single-video clip from VERGE manifest when available
            chosen_entry = None
            hit_verge = verge_by_task.get((sk, tid))
            if hit_verge is None:
                p_head = TASK_PRIMARY_HEAD.get(tid)
                if p_head:
                    hit_verge = verge_by_head.get((sk, p_head))
            if hit_verge is not None and hit_verge[0] in clip_key_to_entry:
                e_sh, e_vw, e_conf, e_vh, e_sk, e_pred = clip_key_to_entry[hit_verge[0]]
                if e_sh == sh:
                    chosen_view = e_vw if e_vw != "Unknown" else hit_verge[1]
                    chosen_entry = (e_conf, e_vh, e_sk, hit_verge[0], e_pred)
                    verge_aligned_cnt[split] += 1

            if chosen_entry is None:
                prefs = TASK_VIEW_PREFS.get(tid, DEFAULT_VIEW_PREFS)
                avail = study_view_videos[sh]
                chosen_view = next((v for v in prefs if v in avail), None)
                if chosen_view is None:
                    chosen_view = next((v for v in DEFAULT_VIEW_PREFS if v in avail), next(iter(avail.keys())))
                chosen_entry = avail[chosen_view][0]

            conf, vhandle, sk, ckey, pred = chosen_entry
            view_usage[chosen_view] += 1

            if vhandle not in sv_bundle_studies:
                parent_demo = study_bundle["studies"][sh].get("demographics") or {}
                inv_obj: dict[str, Any] = {
                    "input_scope": "single_video",
                    "detected_view": chosen_view,
                    "view_confidence": round(conf, 3),
                    "study_key": sk,
                    "parent_study_handle": sh,
                    "object_count": 1,
                    "video_count": 1,
                    "panecho_compatible_videos": 1,
                    "echoprime_compatible_videos": 0,
                }
                if ckey:
                    inv_obj["clip_key"] = ckey
                pred_aligned = dict(pred)
                if ckey and ckey in verge_w0_preds:
                    for rh, rv in verge_w0_preds[ckey].items():
                        pred_aligned[rh] = rv
                    inv_obj["w0_aligned"] = True
                sv_bundle_studies[vhandle] = {
                    "inventory": inv_obj,
                    "demographics": parent_demo,
                    "predictions": {"panecho": pred_aligned},
                }

            sv_item = dict(item)
            sv_item["qa_id"] = _stable_hash(f"sv_v2|{item['qa_id']}|{vhandle}")
            sv_item["parent_study_handle"] = sh
            sv_item["study_handle"] = vhandle
            sv_item["clip_key"] = ckey or None
            sv_item["input_scope"] = "single_video"
            sv_item["detected_view"] = chosen_view
            sv_item["spatial_hint"] = f"Single-video echocardiogram clip (detected view: {chosen_view}, 1 cine loop)"
            by_split[split].append(sv_item)

    # 4. Build balanced, patient/study-diverse cohorts via round-robin across tasks per category
    # (diversifies parent_study_handle across tasks so 1-2 repeated clips never dominate small Val/Test cohorts!)
    def _sample_balanced(items: list[dict[str, Any]], per_cat: int) -> list[dict[str, Any]]:
        by_cat: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for it in items:
            by_cat.setdefault(it["category"], {}).setdefault(it["task_id"], []).append(it)
        study_use = collections.Counter()
        out = []
        for cat in sorted(by_cat):
            tmap = by_cat[cat]
            tids = sorted(tmap.keys())
            # Deterministically shuffle each task's candidates with a task-specific salt
            pools: dict[str, list[dict[str, Any]]] = {
                tid: sorted(
                    tmap[tid],
                    key=lambda x: _stable_hash(f"sv_div_v2|{tid}|{x.get('parent_study_handle')}|{x['qa_id']}"),
                )
                for tid in tids
            }
            picked = []
            while len(picked) < per_cat:
                added = False
                for tid in tids:
                    if not pools[tid]:
                        continue
                    # Pick candidate whose parent_study_handle has been used least so far
                    best_i = min(
                        range(len(pools[tid])),
                        key=lambda i: (study_use[pools[tid][i].get("parent_study_handle")], i),
                    )
                    chosen = pools[tid].pop(best_i)
                    study_use[chosen.get("parent_study_handle")] += 1
                    picked.append(chosen)
                    added = True
                    if len(picked) >= per_cat:
                        break
                if not added:
                    break
            out.extend(picked)
        return out

    sv_val = _sample_balanced(by_split["val"], per_cat=15)   # 105 cases (15 x 7 categories)
    sv_test = _sample_balanced(by_split["test"], per_cat=20) # 140 cases (frozen test)
    sv_train = _sample_balanced(by_split["train"], per_cat=100) # up to 700 balanced train cases

    _dump_json(args.out_dir / "cohorts/sv_train_pool_v2.json", {"schema_version": "sonoechobench.single_video.v2", "split": "train", "count": len(by_split["train"]), "items": by_split["train"]})
    _dump_json(args.out_dir / "cohorts/sv_train_v2.json", {"schema_version": "sonoechobench.single_video.v2", "split": "train", "count": len(sv_train), "items": sv_train})
    _dump_json(args.out_dir / "cohorts/sv_val_proxy_v2.json", {"schema_version": "sonoechobench.single_video.v2", "split": "val", "count": len(sv_val), "items": sv_val})
    _dump_json(args.out_dir / "cohorts/sv_test_v2.json", {"schema_version": "sonoechobench.single_video.v2", "split": "test", "count": len(sv_test), "items": sv_test})

    summary = {
        "schema_version": "sonoechobench.single_video.v2",
        "source_split_file": "patient_split_v2",
        "total_pool": {k: len(v) for k, v in by_split.items()},
        "verge_clip_aligned": dict(verge_aligned_cnt),
        "cohorts": {"sv_train_v2": len(sv_train), "sv_val_proxy_v2": len(sv_val), "sv_test_v2": len(sv_test)},
        "unique_single_videos_in_bundle": len(sv_bundle_studies),
        "view_usage": dict(view_usage.most_common()),
    }
    _dump_json(args.out_dir / "dataset_summary.json", summary)
    _dump_json(
        args.out_bundle,
        {
            "schema_version": "sonoharness.v2.study_bundle",
            "actor_safe": True,
            "contains_ground_truth": False,
            "input_scope": "single_video",
            "studies": sv_bundle_studies,
        },
    )
    print("Built Single-Video Bench v2:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
