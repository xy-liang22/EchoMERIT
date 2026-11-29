"""Build SonoEchoBench Spatial Subset (EchoNet-Dynamic LV Segmentation + EF Grading + EchoNet-LVH PLAX Landmarks).

Uses official EchoNet-Dynamic (`TRAIN`/`VAL`/`TEST`) and EchoNet-LVH (`train`/`val`/`test`) splits.
Stores canonical indented JSON task files (`indent=2`) and offline GT reference masks in
`processed/a2/datasets/sonoechobench_v1/spatial/`. Never commits patient/video media to Git.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.tools.clinical_rules import evaluate_guideline


def _stable_rank(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _make_shuffled_mcq(labels: list[str], correct_label: str, seed: str) -> tuple[dict[str, str], str]:
    """Deterministically shuffle option letters (A..D) to eliminate position bias."""
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12], 16))
    ordered = list(labels)
    rng.shuffle(ordered)
    letters = [chr(65 + i) for i in range(len(ordered))]
    opts = dict(zip(letters, ordered))
    ans = next(k for k, v in opts.items() if v == correct_label)
    return opts, ans


EF_GRADE_OPTIONS = ["Normal", "Mildly reduced", "Moderately reduced", "Severely reduced"]


def _normalize_ef_grade(raw_cat: str) -> str:
    """Map evaluate_guideline('lvef') categories cleanly onto the 4 ASE EF grade MCQ options."""
    if raw_cat == "Hyperdynamic":
        return "Normal"
    return raw_cat


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _polygon_mask(rows_xy: list[list[float]], h: int = 112, w: int = 112) -> Any:
    """Reconstruct official EchoNet-Dynamic binary LV cavity mask from VolumeTracings rows."""
    import cv2
    import numpy as np

    t = np.asarray(rows_xy, dtype=float)
    if len(t) < 3:
        return np.zeros((h, w), dtype=bool)
    # Skip first long-axis row; trace left border down and right border back up
    x = np.concatenate((t[1:, 0], np.flip(t[1:, 2])))
    y = np.concatenate((t[1:, 1], np.flip(t[1:, 3])))
    pts = np.stack([np.rint(x), np.rint(y)], axis=-1).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


SEG_TEMPLATES = [
    "Segment the left ventricular endocardial cavity on frame {frame} of this apical 4-chamber (A4C) echocardiogram video and report the LV mask area.",
    "Delineate the left ventricular cavity mask at frame {frame} of the provided A4C echo cine and report the segmented area in pixels.",
    "Run LV cavity segmentation on frame {frame} of this A4C ultrasound video and summarize the segmented mask.",
]

LANDMARK_TEMPLATES = [
    "Localize the four parasternal long-axis (PLAX) anatomical caliper landmarks (LVPW, LVID, IVS endpoints) on frame {frame} of this PLAX echocardiogram and report the caliper pixel distances.",
    "Identify the PLAX wall-thickness and cavity landmark coordinates at frame {frame} of this parasternal long-axis video.",
    "Detect the PLAX IVS, LVID, and LVPW landmark keypoints on frame {frame} and report their pixel geometry.",
]

DYN_EF_MCQ_TEMPLATES = [
    "Estimate the left ventricular ejection fraction (LVEF) from this A4C echocardiogram video and classify LV systolic function according to ASE guidelines.",
    "Using the provided A4C cine loop, determine the LVEF and select the corresponding ASE systolic function category.",
]


def build_spatial_bench(
    dynamic_root: Path,
    lvh_root: Path,
    out_root: Path,
    *,
    per_split_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    import numpy as np

    counts = per_split_counts or {"train": 40, "val": 15, "test": 15}
    gt_masks_dir = out_root / "gt_masks"
    gt_masks_dir.mkdir(parents=True, exist_ok=True)

    tasks_out: dict[str, list[dict[str, Any]]] = {
        "SP_LV_SEG": [],
        "SP_PLAX_LANDMARKS": [],
        "SP_DYN_EF_GRADE": [],
    }

    # --- 1. EchoNet-Dynamic: SP_LV_SEG + SP_DYN_EF_GRADE ---
    filelist_path = dynamic_root / "FileList.csv"
    if not filelist_path.is_file():
        filelist_path = dynamic_root / "Filelist.csv"
    with filelist_path.open(encoding="utf-8-sig", newline="") as fh:
        dyn_rows = list(csv.DictReader(fh))

    by_split_dyn: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in dyn_rows:
        sp = r["Split"].strip().lower()
        if sp in counts:
            vid_path = dynamic_root / "Videos" / (r["FileName"].removesuffix(".avi") + ".avi")
            if vid_path.is_file():
                by_split_dyn[sp].append(r)

    chosen_dyn_names: set[str] = set()
    selected_dyn: dict[str, list[dict[str, Any]]] = {}
    for sp, n_want in counts.items():
        pool = sorted(by_split_dyn[sp], key=lambda r: _stable_rank(f"dyn_v1:{sp}:{r['FileName']}"))
        # Grab extra candidates in case some lack VolumeTracings rows
        selected_dyn[sp] = pool[: n_want * 2]
        for r in selected_dyn[sp]:
            chosen_dyn_names.add(r["FileName"].removesuffix(".avi") + ".avi")

    traces: dict[str, dict[int, list[list[float]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    with (dynamic_root / "VolumeTracings.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["FileName"] in chosen_dyn_names:
                traces[row["FileName"]][int(float(row["Frame"]))].append(
                    [float(row[k]) for k in ("X1", "Y1", "X2", "Y2")]
                )

    for sp, n_want in counts.items():
        seg_n = 0
        seg_used_stems: set[str] = set()
        for r in selected_dyn[sp]:
            stem = r["FileName"].removesuffix(".avi")
            fname = stem + ".avi"
            vid_path = str((dynamic_root / "Videos" / fname).resolve())
            h, w = int(float(r["FrameHeight"])), int(float(r["FrameWidth"]))

            # SP_LV_SEG
            if seg_n < n_want and fname in traces and traces[fname]:
                frame = min(traces[fname].keys())
                mask = _polygon_mask(traces[fname][frame], h=h, w=w)
                if mask.sum() >= 50:
                    qa_id = f"SP_LV_SEG__{sp}_{seg_n:03d}"
                    mpath = gt_masks_dir / f"{qa_id}.npy"
                    np.save(mpath, mask)
                    q = SEG_TEMPLATES[seg_n % len(SEG_TEMPLATES)].format(frame=frame)
                    tasks_out["SP_LV_SEG"].append({
                        "qa_id": qa_id,
                        "task_id": "SP_LV_SEG",
                        "category": "spatial_segmentation",
                        "question_format": "spatial_mask",
                        "source_dataset": "echonet_dynamic",
                        "split": sp,
                        "video_id": stem,
                        "spatial_asset": {"path": vid_path, "view": "A4C", "frame": frame, "shape": [h, w]},
                        "spatial_hint": f"A4C cine video ({w}x{h}), target frame={frame}",
                        "question": q,
                        "expected_decision": "ANSWER",
                        "mask_path": str(mpath.resolve()),
                        "gt_area_pixels": int(mask.sum()),
                        "required_tools": ["run_specialist(lv_segmentation)"],
                    })
                    seg_used_stems.add(stem)
                    seg_n += 1

        # SP_DYN_EF_GRADE: Class-balanced sampling across all 4 ASE EF grades (Normal / Mildly / Moderately / Severely reduced)
        # using videos disjoint from SP_LV_SEG where possible, with shuffled option letters.
        ef_buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in EF_GRADE_OPTIONS}
        full_pool = sorted(by_split_dyn[sp], key=lambda r: _stable_rank(f"dyn_ef_v2:{sp}:{r['FileName']}"))
        # Prefer disjoint videos first, then fallback if any rare grade needs more
        ordered_pool = [r for r in full_pool if r["FileName"].removesuffix(".avi") not in seg_used_stems] + [
            r for r in full_pool if r["FileName"].removesuffix(".avi") in seg_used_stems
        ]
        for r in ordered_pool:
            ef_val = float(r["EF"])
            cat = _normalize_ef_grade(evaluate_guideline("lvef", {"lvef": ef_val})["category"])
            if cat in ef_buckets:
                ef_buckets[cat].append(r)

        ef_selected: list[tuple[str, dict[str, Any]]] = []
        seen_ef_stems: set[str] = set()
        # Round-robin across all 4 ASE grades so Train/Val/Test are strictly balanced
        idx_rr = 0
        while len(ef_selected) < n_want:
            added_any = False
            for cat in EF_GRADE_OPTIONS:
                bucket = ef_buckets[cat]
                while idx_rr < len(bucket) and bucket[idx_rr]["FileName"].removesuffix(".avi") in seen_ef_stems:
                    idx_rr += 1
                if idx_rr < len(bucket):
                    r = bucket[idx_rr]
                    seen_ef_stems.add(r["FileName"].removesuffix(".avi"))
                    ef_selected.append((cat, r))
                    added_any = True
                    if len(ef_selected) >= n_want:
                        break
            if not added_any:
                # Drain any remaining unused items from non-empty buckets
                for cat in EF_GRADE_OPTIONS:
                    for r in ef_buckets[cat]:
                        stem_r = r["FileName"].removesuffix(".avi")
                        if stem_r not in seen_ef_stems and len(ef_selected) < n_want:
                            seen_ef_stems.add(stem_r)
                            ef_selected.append((cat, r))
                break
            idx_rr += 1

        for ef_n, (cat, r) in enumerate(ef_selected):
            stem = r["FileName"].removesuffix(".avi")
            fname = stem + ".avi"
            vid_path = str((dynamic_root / "Videos" / fname).resolve())
            h, w = int(float(r["FrameHeight"])), int(float(r["FrameWidth"]))
            ef_val = float(r["EF"])
            qa_id = f"SP_DYN_EF_GRADE__{sp}_{ef_n:03d}"
            opts, correct_opt = _make_shuffled_mcq(EF_GRADE_OPTIONS, cat, f"dyn_ef_opt:{sp}:{stem}")
            q = DYN_EF_MCQ_TEMPLATES[ef_n % len(DYN_EF_MCQ_TEMPLATES)]
            tasks_out["SP_DYN_EF_GRADE"].append({
                "qa_id": qa_id,
                "task_id": "SP_DYN_EF_GRADE",
                "category": "spatial_video_ef",
                "question_format": "mcq",
                "source_dataset": "echonet_dynamic",
                "split": sp,
                "video_id": stem,
                "spatial_asset": {"path": vid_path, "view": "A4C", "frame": None, "shape": [h, w]},
                "spatial_hint": f"A4C cine video ({w}x{h})",
                "question": q,
                "expected_decision": "ANSWER",
                "options": opts,
                "correct_option": correct_opt,
                "answer_label": cat,
                "answer_value": round(ef_val, 2),
                "answer_unit": "%",
                "required_tools": ["run_specialist(direct_ef_video)", "check_guideline(lvef)"],
            })

    # --- 2. EchoNet-LVH: SP_PLAX_LANDMARKS ---
    lvh_videos = {p.stem: p for p in lvh_root.glob("Batch*/*.avi")}
    pair_map = {"LVPWd": [0, 1], "LVIDd": [1, 2], "LVIDs": [1, 2], "IVSd": [2, 3]}
    lvh_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    with (lvh_root / "MeasurementsList.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            sp = row["split"].strip().lower()
            stem = row["HashedFileName"].removesuffix(".avi")
            calc = row["Calc"].strip()
            if sp in counts and stem in lvh_videos and calc in pair_map:
                frame = int(float(row["Frame"]))
                lvh_groups[(sp, stem, frame)].append(row)

    # Prefer frames with >= 2 annotated calipers (e.g., IVSd + LVIDd + LVPWd)
    by_split_lvh: dict[str, list[tuple[str, int, list[dict[str, Any]]]]] = collections.defaultdict(list)
    for (sp, stem, frame), rows in lvh_groups.items():
        if len(rows) >= 2:
            by_split_lvh[sp].append((stem, frame, rows))

    for sp, n_want in counts.items():
        seen_vids: set[str] = set()
        cand = sorted(by_split_lvh[sp], key=lambda x: (-len(x[2]), _stable_rank(f"lvh_v1:{sp}:{x[0]}:{x[1]}")))
        lm_n = 0
        for stem, frame, rows in cand:
            if lm_n >= n_want:
                break
            if stem in seen_vids:
                continue
            seen_vids.add(stem)
            vid_path = str(lvh_videos[stem].resolve())
            w, h = int(float(rows[0]["Width"])), int(float(rows[0]["Height"]))
            gt_pts = [
                {
                    "calc": r["Calc"].strip(),
                    "indices": pair_map[r["Calc"].strip()],
                    "points": [[float(r["X1"]), float(r["Y1"])], [float(r["X2"]), float(r["Y2"])]],
                }
                for r in rows
            ]
            qa_id = f"SP_PLAX_LANDMARKS__{sp}_{lm_n:03d}"
            q = LANDMARK_TEMPLATES[lm_n % len(LANDMARK_TEMPLATES)].format(frame=frame)
            tasks_out["SP_PLAX_LANDMARKS"].append({
                "qa_id": qa_id,
                "task_id": "SP_PLAX_LANDMARKS",
                "category": "spatial_landmarks",
                "question_format": "spatial_landmarks",
                "source_dataset": "echonet_lvh",
                "split": sp,
                "video_id": stem,
                "spatial_asset": {"path": vid_path, "view": "Parasternal_Long", "frame": frame, "shape": [h, w]},
                "spatial_hint": f"PLAX cine video ({w}x{h}), target frame={frame}",
                "question": q,
                "expected_decision": "ANSWER",
                "gt_points": gt_pts,
                "required_tools": ["run_specialist(plax_landmarks)"],
            })
            lm_n += 1

    # Write canonical indented per-task JSONs + val/test cohorts
    for tid, items in tasks_out.items():
        _write_json(out_root / "tasks" / f"{tid}.json", {"schema_version": "sonoechobench.spatial.v2", "task_id": tid, "count": len(items), "items": items})

    all_items = [it for items in tasks_out.values() for it in items]
    for sp in ("train", "val", "test"):
        sp_items = [it for it in all_items if it["split"] == sp]
        _write_json(out_root / "cohorts" / f"spatial_{sp}_v2.json", {"schema_version": "sonoechobench.spatial.v2", "split": sp, "count": len(sp_items), "items": sp_items})

    ef_dist = {
        sp: dict(collections.Counter(it["answer_label"] for it in tasks_out["SP_DYN_EF_GRADE"] if it["split"] == sp))
        for sp in ("train", "val", "test")
    }
    ef_opt_dist = {
        sp: dict(collections.Counter(it["correct_option"] for it in tasks_out["SP_DYN_EF_GRADE"] if it["split"] == sp))
        for sp in ("train", "val", "test")
    }
    summary = {
        "schema_version": "sonoechobench.spatial.v2",
        "total_items": len(all_items),
        "by_task_and_split": {
            tid: dict(collections.Counter(it["split"] for it in items))
            for tid, items in tasks_out.items()
        },
        "ef_grade_class_balance": ef_dist,
        "ef_grade_option_balance": ef_opt_dist,
    }
    _write_json(out_root / "spatial_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic-root", type=Path, required=True)
    parser.add_argument("--lvh-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    build_spatial_bench(args.dynamic_root, args.lvh_root, args.out_root)


if __name__ == "__main__":
    main()
