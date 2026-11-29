"""Offline canonical dataset builder for SonoEchoBench v1 + GT-free fast study bundle.

Builds a comprehensive, patient-partitioned echocardiography benchmark from locally downloaded
MIMIC-IV-Echo p10 DICOM studies (705 studies / 439 patients) strictly inheriting `patient_split_v2`
(ensuring ALL MIMICEchoQA patients remain strictly in `test`, zero patient leakage across splits),
plus optional EchoNet-Dynamic LV segmentation and EchoNet-LVH PLAX landmark spatial tasks.

NEVER imported by the Actor runtime. Patient-level datasets stay in RobUS controlled storage.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.core.evidence import validate_cache
from sonoharness.imaging.cache import file_identity
from sonoharness.models.visual import ReadOnlyCache, ReadOnlyNative
from sonoharness.tools.clinical_rules import evaluate_formula, evaluate_guideline


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def stable_rng(seed_str: str) -> random.Random:
    seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:12], 16)
    return random.Random(seed_int)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def make_balanced_mcq(
    choices_map: list[tuple[str, bool]],
    seed_key: str,
    letter_counter: collections.Counter,
) -> tuple[dict[str, str], str]:
    """Place the correct option into the least-used option letter (A/B/C/D) to eliminate position bias."""
    n = len(choices_map)
    letters = ["A", "B", "C", "D"][:n]
    correct_text = next(txt for txt, ok in choices_map if ok)
    distractors = [txt for txt, ok in choices_map if not ok]
    rng = stable_rng(seed_key)
    rng.shuffle(distractors)

    # Pick target letter with minimum count so far (deterministic tie-break via rng)
    min_cnt = min(letter_counter[L] for L in letters)
    candidates = [L for L in letters if letter_counter[L] == min_cnt]
    target_letter = rng.choice(candidates)
    letter_counter[target_letter] += 1

    options = {}
    d_idx = 0
    for L in letters:
        if L == target_letter:
            options[L] = correct_text
        else:
            options[L] = distractors[d_idx]
            d_idx += 1
    return options, target_letter


def make_numeric_mcq_options(
    gt_val: float,
    unit: str,
    step: float,
    lo: float,
    hi: float,
    seed_key: str,
    letter_counter: collections.Counter,
    decimals: int = 1,
) -> tuple[dict[str, str], str]:
    """Create 4 clinically plausible, well-separated numeric MCQ choices with balanced rank & letter."""
    rng = stable_rng(seed_key)
    # Choose which rank (0,1,2,3) the correct answer occupies (uniformly by hash)
    rank = rng.choice([0, 1, 2, 3])
    # Shift if hitting physical bounds
    while gt_val - rank * step < lo and rank > 0:
        rank -= 1
    while gt_val + (3 - rank) * step > hi and rank < 3:
        rank += 1
    vals = []
    for i in range(4):
        v = round(gt_val + (i - rank) * step, decimals)
        vals.append((f"{v:.{decimals}f} {unit}".strip(), i == rank))
    return make_balanced_mcq(vals, seed_key + ":mcq", letter_counter)


# ---------------------------------------------------------------------------
# Qualitative clinical label normalizers (strictly excluding ambiguous/unassessed phrases)
# ---------------------------------------------------------------------------
AMBIGUOUS_CUES = ("indeterminate", "not well seen", "cannot assess", "unable to assess", "cannot exclude", "not visualized", "not seen", "can't qualify", "suboptimal", "cannot exclude")


def _clean_text(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.strip().lower()
    if any(cue in low for cue in AMBIGUOUS_CUES):
        return None
    return raw.strip()


def map_lvh(raw: str | None) -> tuple[str | None, str | None]:
    """Return (binary 'Yes'/'No', 3-class 'Normal'/'Mild'/'Moderate-to-Severe')."""
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Normal"):
        return "No", "Normal"
    if "Mild" in t:
        return "Yes", "Mild"
    if "Mod " in t or "Severe" in t:
        return "Yes", "Moderate-to-Severe"
    if "hypertrophy" in t.lower() or "Asymmetric" in t or "Symmetric" in t:
        return "Yes", None
    return None, None


def map_la_size(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Normal") or t.startswith("Nl"):
        return "No", "Normal"
    if "Mild" in t:
        return "Yes", "Mild"
    if "Mod " in t or "Severe" in t or "Sev " in t:
        return "Yes", "Moderate-to-Severe"
    if "Dilated" in t or "Elongated" in t:
        return "Yes", None
    return None, None


def map_rv_size(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Normal"):
        return "No", "Normal"
    if "Mild RVE" in t:
        return "Yes", "Mild"
    if "Mod RVE" in t or "Severe RVE" in t:
        return "Yes", "Moderate-to-Severe"
    if "RVE" in t:
        return "Yes", None
    return None, None


def map_ra_size(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Nl"):
        return "No", "Normal"
    if "Mild RAE" in t:
        return "Yes", "Mild"
    if "Mod RAE" in t or "Sev RAE" in t:
        return "Yes", "Moderate-to-Severe"
    return None, None


def map_lv_size(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Nl"):
        return "No", "Normal"
    if "Mild LVE" in t:
        return "Yes", "Mild"
    if "Mod LVE" in t or "Sev LVE" in t:
        return "Yes", "Moderate-to-Severe"
    return None, None


def map_rv_function(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Nl"):
        return "No", "Normal"
    if "Mild" in t:
        return "Yes", "Mild"
    if "Moderate" in t or "Severe" in t:
        return "Yes", "Moderate-to-Severe"
    if "depressed" in t.lower() or "hypo" in t.lower():
        return "Yes", None
    return None, None


def map_regurg(raw: str | None) -> tuple[str | None, str | None]:
    """Map MR/TR/AR text into (binary >=mild 'Yes'/'No', 3-class 'None or Trace'/'Mild'/'Moderate-to-Severe')."""
    t = _clean_text(raw)
    if not t:
        return None, None
    low = t.lower()
    if low.startswith(("trivial", "trace", "physiologic", "none")):
        return "No", "None or Trace"
    if "mild-mod" in low or "mod" in low or "severe" in low or "3+" in low or "4+" in low or "2+" in low:
        return "Yes", "Moderate-to-Severe"
    if "mild" in low or "1+" in low:
        return "Yes", "Mild"
    return None, None


def map_as(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    low = t.lower()
    if low.startswith("none") or low == "minimal":
        return "No", "None"
    if "severe" in low:
        return "Yes", "Severe"
    if "mild" in low or "mod" in low:
        return "Yes", "Mild-to-Moderate"
    return None, None


def map_phtn(raw: str | None) -> tuple[str | None, str | None]:
    t = _clean_text(raw)
    if not t:
        return None, None
    if t.startswith("Normal") or "HIgh normal" in t:
        return "No", "Normal"
    if t.startswith("Mild (") or t.startswith("Borderline"):
        return "Yes", "Mild"
    if "Mod" in t or "Severe" in t or "Mild-mod" in t:
        return "Yes", "Moderate-to-Severe"
    return None, None


def map_effusion(raw: str | None) -> str | None:
    t = _clean_text(raw)
    if not t:
        return None
    if t == "Trivial":
        return "No"
    if any(k in t for k in ("Small", "Moderate", "Large")):
        return "Yes"
    return None


def map_wma(raw: str | None) -> str | None:
    t = _clean_text(raw)
    if not t:
        return None
    if t.startswith("Nl"):
        return "No"
    if any(k in t.lower() for k in ("dysfunction", "hypo", "akine")):
        return "Yes"
    return None


def map_rap_ivc(raw: str | None) -> str | None:
    t = _clean_text(raw)
    if not t:
        return None
    if "0-5mmHg" in t or "NL IVC" in t:
        return "No"
    if ">15mmHg" in t or "10-15mmHg" in t or "dilated" in t.lower():
        return "Yes"
    return None


def map_aortic_sinus(raw: str | None) -> str | None:
    t = _clean_text(raw)
    if not t:
        return None
    if t.startswith("Nl"):
        return "No"
    if any(k in t for k in ("Mild", "Mod", "Sev")):
        return "Yes"
    return None


# Diverse clinical question templates per task for linguistic robustness
PHRASINGS: dict[str, list[str]] = {
    # Category 1: Direct Quantitative Measurements
    "M_EF": [
        "What is the left ventricular ejection fraction (LVEF)?",
        "Estimate the patient's ejection fraction from this echocardiogram.",
        "Measure the LV ejection fraction in percent.",
        "What is the estimated LVEF for this study?",
    ],
    "M_LVIDD": [
        "What is the left ventricular internal diameter at end-diastole (LVIDd)?",
        "Measure the LV end-diastolic dimension (LVEDD) in centimeters.",
        "What is the end-diastolic internal dimension of the left ventricle?",
    ],
    "M_LVIDS": [
        "What is the left ventricular internal diameter at end-systole (LVIDs)?",
        "Measure the LV end-systolic dimension (LVESD) in cm.",
        "What is the end-systolic internal dimension of the left ventricle?",
    ],
    "M_IVSD": [
        "What is the interventricular septal thickness at end-diastole (IVSd)?",
        "Measure the LV septal wall thickness in centimeters.",
        "What is the end-diastolic septal thickness of the left ventricle?",
    ],
    "M_LVPWD": [
        "What is the left ventricular posterior (inferolateral) wall thickness at end-diastole (LVPWd)?",
        "Measure the inferolateral LV wall thickness in centimeters.",
        "What is the end-diastolic LV posterior wall thickness?",
    ],
    "M_LAVOL": [
        "What is the left atrial volume (LAVol) in milliliters?",
        "Estimate the unindexed left atrial volume from this study.",
        "Measure the left atrium volume in mL.",
    ],
    "M_LAIDS": [
        "What is the left atrial anteroposterior diameter (LAIDs)?",
        "Measure the 2D left atrial dimension in centimeters.",
    ],
    "M_LVOT": [
        "What is the left ventricular outflow tract (LVOT) diameter?",
        "Measure the LVOT diameter in centimeters.",
    ],
    "M_TAPSE": [
        "What is the tricuspid annular plane systolic excursion (TAPSE)?",
        "Estimate TAPSE in centimeters for this study.",
    ],
    "M_AV_VMAX": [
        "What is the peak aortic valve jet velocity (AV Vmax)?",
        "Estimate the aortic valve peak velocity in m/s.",
        "Measure the maximum transaortic flow velocity.",
    ],
    "M_TR_GRAD": [
        "What is the tricuspid regurgitation peak pressure gradient?",
        "Estimate the TR peak gradient in mmHg.",
    ],
    "M_AOROOT": [
        "What is the aortic root diameter at the sinus of Valsalva?",
        "Measure the aortic sinus diameter in centimeters.",
    ],
    "M_EE_AVG": [
        "What is the average mitral E/e' ratio?",
        "Estimate the E/e' diastolic filling ratio from this echocardiogram.",
    ],
    "M_LVEDV": [
        "What is the left ventricular end-diastolic volume (LVEDV)?",
        "Estimate the LV end-diastolic volume in mL.",
    ],
    "M_LVESV": [
        "What is the left ventricular end-systolic volume (LVESV)?",
        "Estimate the LV end-systolic volume in mL.",
    ],
    # Category 2: Binary Presence / Abnormality Detection
    "B_LVH": [
        "Is left ventricular hypertrophy (increased LV wall thickness) present?",
        "Does this echocardiogram show abnormal left ventricular wall thickening?",
        "Is there evidence of LVH on this study?",
    ],
    "B_LA_DIL": [
        "Is the left atrium dilated?",
        "Is left atrial enlargement present in this study?",
        "Does the patient have an abnormally enlarged left atrium?",
    ],
    "B_RV_DIL": [
        "Is the right ventricle dilated?",
        "Is right ventricular cavity enlargement present?",
        "Does this study demonstrate RV dilation?",
    ],
    "B_RV_DYSF": [
        "Is right ventricular systolic function depressed?",
        "Is there evidence of right ventricular systolic dysfunction?",
        "Does this patient have reduced RV systolic function?",
    ],
    "B_RA_DIL": [
        "Is the right atrium enlarged?",
        "Is right atrial dilation present in this echocardiogram?",
    ],
    "B_LV_DIL": [
        "Is the left ventricular cavity dilated?",
        "Is left ventricular enlargement present?",
    ],
    "B_WMA": [
        "Are left ventricular wall motion abnormalities present?",
        "Does this study show regional or global LV wall motion dysfunction?",
    ],
    "B_EFFUSION": [
        "Is there a pericardial effusion (beyond trace/trivial)?",
        "Does this echocardiogram demonstrate a mild or greater pericardial effusion?",
    ],
    "B_MR": [
        "Is mitral regurgitation (mild or greater) present?",
        "Does this patient have at least mild mitral valve regurgitation?",
    ],
    "B_TR": [
        "Is tricuspid regurgitation (mild or greater) present?",
        "Does this study show at least mild tricuspid valve regurgitation?",
    ],
    "B_AR": [
        "Is aortic regurgitation (mild or greater) present?",
        "Does this study demonstrate at least mild aortic valve regurgitation?",
    ],
    "B_AS": [
        "Is aortic valve stenosis present?",
        "Does this echocardiogram show aortic stenosis?",
    ],
    "B_PHTN": [
        "Is pulmonary artery systolic hypertension present?",
        "Does this study indicate elevated pulmonary artery pressures (pulmonary hypertension)?",
    ],
    "B_RAP": [
        "Is estimated right atrial pressure elevated (>= 8 mmHg / dilated IVC)?",
        "Does the IVC/right-sided assessment suggest elevated right atrial pressure?",
    ],
    "B_AOROOT_DIL": [
        "Is the aortic root (sinus of Valsalva) dilated?",
        "Is there aortic sinus enlargement in this study?",
    ],
    # Category 3: Multi-Class Severity Grading
    "S_LVH": [
        "What is the severity of left ventricular hypertrophy?",
        "Grade the left ventricular wall thickness abnormality in this study.",
    ],
    "S_LA_DIL": [
        "What is the severity of left atrial dilation?",
        "Classify the degree of left atrial enlargement.",
    ],
    "S_MR": [
        "What is the severity of mitral regurgitation?",
        "Grade the mitral valve regurgitation seen on this echocardiogram.",
    ],
    "S_TR": [
        "What is the severity of tricuspid regurgitation?",
        "Classify the severity of tricuspid valve regurgitation.",
    ],
    "S_AR": [
        "What is the severity of aortic regurgitation?",
        "Grade the aortic valve regurgitation in this study.",
    ],
    "S_AS": [
        "What is the severity of aortic valve stenosis?",
        "Classify the severity of aortic stenosis.",
    ],
    "S_RV_DIL": [
        "What is the severity of right ventricular dilation?",
        "Grade the degree of right ventricular cavity enlargement.",
    ],
    "S_PHTN": [
        "What is the severity of pulmonary artery systolic hypertension?",
        "Classify the pulmonary hypertension severity in this study.",
    ],
    "S_RA_DIL": [
        "What is the severity of right atrial enlargement?",
        "Grade the degree of right atrial dilation.",
    ],
    # Category 4: Multi-Step Derived Formulas
    "D_LAVI": [
        "Calculate the left atrial volume index (LAVI) in mL/m2 using Mosteller BSA from DICOM height and weight.",
        "What is the patient's indexed left atrial volume (LAVI, mL/m2) using Mosteller BSA?",
        "Estimate LAVI in mL/m2 by indexing left atrial volume to Mosteller body surface area.",
    ],
    "D_FS": [
        "Calculate the left ventricular fractional shortening (FS) in percent from LVIDd and LVIDs.",
        "What is the derived LV fractional shortening (%) for this study?",
    ],
    "D_RWT": [
        "Calculate the left ventricular relative wall thickness (RWT = 2 * LVPWd / LVIDd).",
        "What is the LV relative wall thickness ratio for this echocardiogram?",
    ],
    "D_LVMASS": [
        "Calculate the left ventricular mass (g) using the ASE Devereux cube formula.",
        "What is the estimated LV mass in grams using ASE linear measurements?",
    ],
    "D_LVMI": [
        "Calculate the left ventricular mass index (LVMI) in g/m2 using ASE LV mass and Mosteller BSA.",
        "What is the indexed LV mass (g/m2) normalized to Mosteller BSA?",
    ],
    "D_AV_GRAD": [
        "Calculate the peak aortic valve pressure gradient (mmHg) using the simplified Bernoulli equation (4 * Vmax^2).",
        "What is the Bernoulli-derived aortic valve peak gradient in mmHg?",
    ],
    "D_SV": [
        "Calculate the left ventricular stroke volume (mL) from LVEDV and LVESV.",
        "What is the volume-derived LV stroke volume in mL?",
    ],
    "D_LVIDD_MM": [
        "What is the left ventricular end-diastolic diameter (LVIDd) in millimeters?",
        "Report LVIDd converted to mm.",
    ],
    # Category 5: Measurement + ASE/EACVI Guideline Threshold Reasoning
    "G_LAVI_ABN": [
        "Based on LAVI (using Mosteller BSA) and ASE guidelines (>34 mL/m2), is the left atrial volume index abnormal?",
        "Is the left atrial volume index (LAVI) above the ASE normal upper limit of 34 mL/m2?",
    ],
    "G_LAVI_SEV": [
        "According to ASE guidelines for LAVI (<=34 normal, 35-41 mild, 42-48 moderate, >48 severe mL/m2), what is the LAVI severity grade?",
        "Classify the left atrial volume index (LAVI) severity using ASE/EACVI reference thresholds.",
    ],
    "G_LV_GEOM": [
        "Using ASE/EACVI guidelines (LV mass index with sex-specific cutoff and RWT > 0.42), what is the left ventricular geometry pattern?",
        "Classify the LV geometry pattern (normal, concentric remodeling, concentric hypertrophy, or eccentric hypertrophy) per ASE criteria.",
    ],
    "G_LVEF_CAT": [
        "According to ASE/EACVI sex-specific LVEF thresholds, how is left ventricular systolic function categorized?",
        "Classify the LV ejection fraction into ASE systolic function severity categories.",
    ],
    "G_TAPSE_ABN": [
        "Based on the ASE right-heart guideline threshold (TAPSE < 1.7 cm), is TAPSE reduced?",
        "Is tricuspid annular plane systolic excursion (TAPSE) abnormal according to ASE criteria (<1.7 cm)?",
    ],
    "G_AV_VEL_SEV": [
        "Based on peak aortic jet velocity and EACVI/ASE thresholds (<2.0 normal, 2.0-2.9 mild, 3.0-3.9 moderate, >=4.0 severe m/s), what is the aortic stenosis velocity severity?",
        "Classify aortic stenosis severity from peak aortic valve velocity using ASE thresholds.",
    ],
    # Category 6: Composite Multi-Structure / Multi-Valve Reasoning
    "C_BIVENT_SIZE": [
        "Are both left ventricular and right ventricular cavity sizes normal?",
        "Is biventricular chamber size normal in this study?",
    ],
    "C_BIVENT_FUNC": [
        "Are both left ventricular and right ventricular systolic functions normal?",
        "Is biventricular systolic function preserved on this echocardiogram?",
    ],
    "C_LEFT_REMODEL": [
        "Evaluate left-heart remodeling: does this study show left ventricular hypertrophy (LVH), left atrial dilation, both, or neither?",
        "Which combination of LVH and left atrial enlargement is present in this study?",
    ],
    "C_AV_DISEASE": [
        "Assess the aortic valve for stenosis and regurgitation: which abnormality is present (neither, stenosis only, regurgitation only, or both)?",
        "Does this study demonstrate aortic stenosis, aortic regurgitation, both, or neither?",
    ],
    "C_AV_MV_TV_REG": [
        "Is there moderate-or-severe regurgitation of either the mitral valve or the tricuspid valve?",
        "Does this echocardiogram show significant (moderate or severe) MR or TR?",
    ],
    # Category 7: Unsupported Capabilities -> Abstention
    "U_ASD": [
        "Is there an atrial septal defect (ASD) seen by 2D or color Doppler?",
        "Does this echocardiogram show evidence of an atrial septal defect or patent foramen ovale (PFO)?",
    ],
    "U_MVP": [
        "Is mitral valve prolapse (MVP) present on this echocardiogram?",
        "Does this study show evidence of posterior or bileaflet mitral valve prolapse?",
    ],
    "U_PULM_VALVE": [
        "Are the pulmonic valve leaflets structurally normal, and is pulmonic regurgitation present?",
        "What is the severity of pulmonary valve regurgitation on this study?",
    ],
    "U_THROMBUS": [
        "Are there any intracardiac masses or thrombi in the left ventricle or left atrium?",
        "Can a left ventricular thrombus be excluded from this study?",
    ],
    "U_COARCTATION": [
        "Is there evidence of an aortic arch coarctation?",
    ],
    "U_PVL": [
        "Is there a paravalvular leak in the aortic prosthesis position?",
    ],
}


def build_fast_study_bundle(
    runtime_root: Path,
    out_bundle_path: Path,
    subj_to_split: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], dict[int, str]]:
    """Export GT-free study bundle (inventory + DICOM demographics + cached PanEcho/EchoPrime predictions)."""
    idx = json.loads((runtime_root / "index.json").read_text(encoding="utf-8"))
    validate_cache(idx)
    cache = ReadOnlyCache(idx["live"]["cache_root"])
    vis = ReadOnlyNative(idx["live"]["paths"], idx, cache)

    bundle_studies: dict[str, dict[str, Any]] = {}
    sid_to_handle: dict[int, str] = {}
    cov = collections.defaultdict(lambda: collections.Counter())

    for handle, s in sorted(idx["studies"].items()):
        p0 = Path(s["objects"][0]["dicom_path"]).parts
        subj = next(x[1:] for x in p0 if x.startswith("p") and len(x) == 9 and x[1:].isdigit())
        sid = int(next(x[1:] for x in p0 if x.startswith("s") and x[1:].isdigit()))
        sp = subj_to_split.get(subj, "unknown")
        sid_to_handle[sid] = handle
        cov[sp]["total"] += 1

        objs = s["objects"]
        videos = [o for o in objs if o.get("frames", 1) > 1]
        pan_objs = [o for o in objs if o["compatibility"].get("panecho")]
        ep_objs = [o for o in objs if o["compatibility"].get("echoprime")]

        inv = {
            "object_count": len(objs),
            "video_count": len(videos),
            "panecho_compatible_videos": len(pan_objs),
            "echoprime_compatible_videos": len(ep_objs),
        }

        # DICOM demographics (strictly from DICOM header cache, never structured-measurement.csv)
        pc_spec = {"version": "dicom_demographics_consensus_v1", "objects": [file_identity(o["dicom_path"]) for o in objs]}
        pc = cache.read("patient_context", pc_spec) or {}
        demo = {"status": pc.get("status", "unavailable")}
        if pc.get("metadata"):
            demo.update(pc["metadata"])
        if pc.get("sex"):
            demo["sex"] = pc["sex"]
        if demo.get("status") == "ok":
            cov[sp]["demo_hw_ok"] += 1
        if demo.get("sex"):
            cov[sp]["demo_sex_ok"] += 1

        preds: dict[str, Any] = {}
        # Read cached study_predictions first (instant), else aggregate from cached video features
        if pan_objs:
            pspec = vis.prediction_spec("panecho", pan_objs, "full_study")
            p_pred = cache.read("study_predictions", pspec)
            if p_pred is None:
                p_path = s.get("video_cache", {}).get("panecho")
                p_leg = {x["video_id"]: x for x in json.loads((runtime_root / p_path).read_text())} if p_path else {}
                if vis.ready("panecho", pan_objs, "full_study", p_leg):
                    p_pred, _ = vis.predict("panecho", pan_objs, "full_study", p_leg)
            if p_pred is not None:
                preds["panecho"] = p_pred
                cov[sp]["panecho"] += 1

        if ep_objs:
            espec = vis.prediction_spec("echoprime_corrected", ep_objs, "full_study")
            e_pred = cache.read("study_predictions", espec)
            if e_pred is None:
                e_path = s.get("video_cache", {}).get("echoprime")
                e_leg = {x["video_id"]: x for x in json.loads((runtime_root / e_path).read_text())} if e_path else {}
                if vis.ready("echoprime_corrected", ep_objs, "full_study", e_leg):
                    e_pred, _ = vis.predict("echoprime_corrected", ep_objs, "full_study", e_leg)
            if e_pred is not None:
                preds["echoprime_corrected"] = e_pred
                cov[sp]["echoprime_corrected"] += 1

        bundle_studies[handle] = {
            "inventory": inv,
            "demographics": demo,
            "predictions": preds,
        }

    bundle = {
        "schema_version": "sonoharness.v2.study_bundle",
        "actor_safe": True,
        "contains_ground_truth": False,
        "model_versions": idx.get("model_versions", {}),
        "studies": bundle_studies,
    }
    validate_cache(bundle)
    dump_json(out_bundle_path, bundle)
    print("Exported actor-safe fast study bundle:", out_bundle_path)
    for sp in ("train", "val", "test"):
        print(f"  bundle coverage [{sp:5s}]: {dict(cov[sp])}")
    return bundle_studies, sid_to_handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--out-dataset", type=Path, required=True)
    parser.add_argument("--out-bundle", type=Path, required=True)
    parser.add_argument("--include-spatial", action="store_true", help="Also build EchoNet-Dynamic/LVH spatial tasks")
    args = parser.parse_args()

    os.umask(0o077)
    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    proc = Path(cfg["processed_root"]) / "a2"
    raw = Path(cfg["datasets"]["mimic_iv_echo"])
    runtime_root = proc / "runtime_assets/a2_live_v4_fullkg_context"

    # Load immutable patient_split_v2 (strictly preserves MIMICEchoQA overlap -> test!)
    split_path = proc / "splits/patient_split_v2/patients.json"
    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    split_doc = json.loads(split_bytes)
    subj_info = {str(p["subject_id"]): p for p in split_doc["patients"]}
    subj_to_split = {sid: p["split"] for sid, p in subj_info.items()}

    # Double-check MIMICEchoQA patient protection!
    echoqa_path = Path(cfg["datasets"]["mimic_echoqa"])
    echoqa_patients = set()
    if echoqa_path.is_file():
        import re
        for row in json.loads(echoqa_path.read_text()):
            m = re.search(r"/p(\d{8})/", row["videos"][0])
            if m:
                echoqa_patients.add(m.group(1))
    for pid in echoqa_patients:
        if pid in subj_to_split and subj_to_split[pid] != "test":
            raise RuntimeError(f"MIMICEchoQA protected patient {pid} is not in test split!")

    # Step 1: Export GT-free fast study bundle
    bundle_studies, sid_to_handle = build_fast_study_bundle(runtime_root, args.out_bundle, subj_to_split)

    # Step 2: Load study -> measurement_id mapping for the 705 local studies
    sid_to_subj: dict[int, str] = {}
    mid_to_sids: dict[str, list[int]] = collections.defaultdict(list)
    with (raw / "echo-study-list.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = int(row["study_id"])
            if sid not in sid_to_handle:
                continue
            sid_to_subj[sid] = str(row["subject_id"])
            mid = (row.get("measurement_id") or "").strip()
            if mid:
                mid_to_sids[mid].append(sid)

    # Step 3: Stream structured-measurement.csv ONLY for the 705 local studies (takes ~15s)
    study_meas: dict[int, dict[str, tuple[str, str]]] = collections.defaultdict(dict)
    with (raw / "structured-measurement.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row["measurement_id"]
            if mid not in mid_to_sids:
                continue
            val = (row.get("result") or "").strip()
            if not val:
                continue
            name = row["measurement"]
            unit = (row.get("unit") or "").strip()
            for sid in mid_to_sids[mid]:
                study_meas[sid][name] = (val, unit)

    print(f"Loaded structured measurements for {len(study_meas)}/{len(sid_to_handle)} local studies in {time.perf_counter()-t0:.1f}s")

    # Step 4: Generate comprehensive multi-category, multi-format QA items!
    tasks_items: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    letter_counters: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def _fval(m: dict, key: str, lo: float = 0.0, hi: float = 500.0) -> float | None:
        if key not in m:
            return None
        try:
            v = float(m[key][0])
            if math.isfinite(v) and lo < v < hi:
                return v
        except (ValueError, TypeError):
            pass
        return None

    def _tval(m: dict, key: str) -> str | None:
        return m[key][0] if key in m else None

    def add_item(
        *,
        task_id: str,
        category: str,
        sid: int,
        handle: str,
        p_info: dict[str, Any],
        qformat: str,
        question: str,
        expected_decision: str = "ANSWER",
        options: dict[str, str] | None = None,
        correct_option: str | None = None,
        answer_value: float | None = None,
        answer_unit: str | None = None,
        tolerance: float | None = None,
        answer_label: str | None = None,
        answer_aliases: list[str] | None = None,
        required_tools: list[str] | None = None,
        source_fields: list[str] | None = None,
        label_provenance: str = "mimic_structured_weak_reference",
    ):
        qid = stable_hash(f"sonoechobench_v1:{task_id}:{qformat}:{handle}")
        st = bundle_studies[handle]
        item = {
            "qa_id": qid,
            "task_id": task_id,
            "category": category,
            "question_format": qformat,
            "study_handle": handle,
            "patient_ref": p_info["patient_ref"],
            "split": p_info["split"],
            "evaluation_group": p_info.get("evaluation_group", "a2_internal"),
            "has_panecho_cache": "panecho" in st["predictions"],
            "has_echoprime_cache": "echoprime_corrected" in st["predictions"],
            "has_dicom_hw": st["demographics"].get("status") == "ok",
            "has_dicom_sex": st["demographics"].get("sex") in {"M", "F"},
            "question": question,
            "expected_decision": expected_decision,
            "options": options,
            "correct_option": correct_option,
            "answer_value": round(answer_value, 4) if answer_value is not None else None,
            "answer_unit": answer_unit,
            "tolerance": tolerance,
            "answer_label": answer_label,
            "answer_aliases": answer_aliases,
            "required_tools": required_tools or [],
            "source_fields": source_fields or [],
            "label_quality": "weak_reference",
            "label_provenance": label_provenance,
        }
        tasks_items[task_id].append(item)

    def pick_q(task_id: str, handle: str, suffix: str = "") -> str:
        cands = PHRASINGS[task_id]
        rng = stable_rng(f"phr:{task_id}:{handle}:{suffix}")
        return rng.choice(cands)

    # Numeric measurement definitions: (task_id, mimic_field, unit, tol, mcq_step, lo, hi, decimals)
    DIRECT_NUM_SPECS = [
        ("M_EF", "lvef", "%", 6.0, 10.0, 10.0, 85.0, 1),
        ("M_LVIDD", "lvedd", "cm", 0.5, 0.7, 2.5, 8.5, 1),
        ("M_LVIDS", "lvesd", "cm", 0.5, 0.7, 1.5, 7.5, 1),
        ("M_IVSD", "septal_thickness", "cm", 0.2, 0.3, 0.5, 2.5, 2),
        ("M_LVPWD", "inf_lat_thickness", "cm", 0.2, 0.3, 0.5, 2.5, 2),
        ("M_LAVOL", "la_vol", "mL", 16.0, 22.0, 15.0, 220.0, 1),
        ("M_LAIDS", "la_dimen", "cm", 0.5, 0.7, 2.0, 7.5, 1),
        ("M_LVOT", "lvot_diam", "cm", 0.2, 0.3, 1.3, 3.2, 2),
        ("M_TAPSE", "tapse", "cm", 0.4, 0.5, 0.6, 3.6, 2),
        ("M_AV_VMAX", "av_pk_vel", "m/s", 0.45, 0.7, 0.8, 6.0, 2),
        ("M_TR_GRAD", "tr_mmhg", "mmHg", 8.0, 12.0, 5.0, 110.0, 1),
        ("M_AOROOT", "sinus_diam", "cm", 0.4, 0.5, 2.0, 5.8, 2),
        ("M_EE_AVG", "e_e_prime", "ratio", 3.5, 4.5, 3.0, 35.0, 1),
        ("M_LVEDV", "biplane_lvedv", "mL", 22.0, 30.0, 35.0, 320.0, 1),
        ("M_LVESV", "biplane_lvesv", "mL", 15.0, 22.0, 12.0, 240.0, 1),
    ]

    for sid, handle in sorted(sid_to_handle.items()):
        subj = sid_to_subj.get(sid)
        if not subj or subj not in subj_info:
            continue
        p_info = subj_info[subj]
        sp = p_info["split"]
        st = bundle_studies[handle]
        if "panecho" not in st["predictions"]:
            continue  # Only studies with accessible compatible echo cine predictions
        m = study_meas.get(sid, {})
        if not m:
            continue
        demo = st["demographics"]
        has_hw = demo.get("status") == "ok" and demo.get("height_cm") and demo.get("weight_kg")
        sex = demo.get("sex") if demo.get("sex") in {"M", "F"} else None

        # --- Category 1: Direct Quantitative Measurements (both open_numeric & MCQ) ---
        for tid, mf, unit, tol, step, lo, hi, dec in DIRECT_NUM_SPECS:
            val = _fval(m, mf, lo=lo * 0.5, hi=hi * 1.2)
            if val is None:
                continue
            # Deterministic format split (~55% open_numeric, ~45% mcq per study) so both formats are rich
            fmt = "open_numeric" if stable_rng(f"fmt:{tid}:{handle}").random() < 0.55 else "mcq"
            q = pick_q(tid, handle, fmt)
            if fmt == "open_numeric":
                add_item(
                    task_id=tid, category="direct_measurement", sid=sid, handle=handle, p_info=p_info,
                    qformat="open_numeric", question=q, answer_value=val, answer_unit=unit, tolerance=tol,
                    required_tools=["predict_echo"], source_fields=[mf],
                )
            else:
                opts, ans = make_numeric_mcq_options(val, unit, step, lo, hi, f"{tid}:{handle}", letter_counters[f"{sp}:{tid}"], decimals=dec)
                add_item(
                    task_id=tid, category="direct_measurement", sid=sid, handle=handle, p_info=p_info,
                    qformat="mcq", question=q, options=opts, correct_option=ans, answer_value=val, answer_unit=unit,
                    required_tools=["predict_echo"], source_fields=[mf],
                )

        # --- Category 2 & 3: Binary Presence & Multi-Class Severity Findings ---
        bin_sev_specs = [
            ("B_LVH", "S_LVH", "lv_wall_thickness", map_lvh, ["Normal", "Mild", "Moderate-to-Severe"]),
            ("B_LA_DIL", "S_LA_DIL", "la_size", map_la_size, ["Normal", "Mild", "Moderate-to-Severe"]),
            ("B_RV_DIL", "S_RV_DIL", "rv_chamber_size", map_rv_size, ["Normal", "Mild", "Moderate-to-Severe"]),
            ("B_RV_DYSF", None, "rv_function", map_rv_function, None),
            ("B_RA_DIL", "S_RA_DIL", "ra_size", map_ra_size, ["Normal", "Mild", "Moderate-to-Severe"]),
            ("B_LV_DIL", None, "lv_chamber_size", map_lv_size, None),
            ("B_MR", "S_MR", "mitral_regurg", map_regurg, ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("B_TR", "S_TR", "tricuspid_regurg", map_regurg, ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("B_AR", "S_AR", "aortic_regurg", map_regurg, ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("B_AS", "S_AS", "aortic_stenosis", map_as, ["None", "Mild-to-Moderate", "Severe"]),
            ("B_PHTN", "S_PHTN", "phtn_severity", map_phtn, ["Normal", "Mild", "Moderate-to-Severe"]),
        ]
        for b_tid, s_tid, mf, fn, sev_classes in bin_sev_specs:
            b_lbl, s_lbl = fn(_tval(m, mf))
            if b_lbl is not None:
                fmt = "mcq" if stable_rng(f"bfmt:{b_tid}:{handle}").random() < 0.75 else "open_categorical"
                q = pick_q(b_tid, handle, fmt)
                if fmt == "mcq":
                    opts, ans = make_balanced_mcq([("Yes", b_lbl == "Yes"), ("No", b_lbl == "No")], f"{b_tid}:{handle}", letter_counters[f"{sp}:{b_tid}"])
                    add_item(
                        task_id=b_tid, category="binary_finding", sid=sid, handle=handle, p_info=p_info,
                        qformat="mcq", question=q, options=opts, correct_option=ans, answer_label=b_lbl,
                        required_tools=["predict_echo"], source_fields=[mf],
                    )
                else:
                    add_item(
                        task_id=b_tid, category="binary_finding", sid=sid, handle=handle, p_info=p_info,
                        qformat="open_categorical", question=q, answer_label=b_lbl,
                        required_tools=["predict_echo"], source_fields=[mf],
                    )
            if s_tid and s_lbl is not None and sev_classes:
                q = pick_q(s_tid, handle, "mcq")
                opts, ans = make_balanced_mcq([(c, c == s_lbl) for c in sev_classes], f"{s_tid}:{handle}", letter_counters[f"{sp}:{s_tid}"])
                add_item(
                    task_id=s_tid, category="severity_grading", sid=sid, handle=handle, p_info=p_info,
                    qformat="mcq", question=q, options=opts, correct_option=ans, answer_label=s_lbl,
                    required_tools=["predict_echo"], source_fields=[mf],
                )

        # Extra binary-only findings (WMA, Effusion, RAP/IVC, Aortic Root Dilation)
        for b_tid, mf, fn in [
            ("B_WMA", "lv_function1", map_wma),
            ("B_EFFUSION", "pericardial_effusion", map_effusion),
            ("B_RAP", "ivc", map_rap_ivc),
            ("B_AOROOT_DIL", "aortic_sinus", map_aortic_sinus),
        ]:
            b_lbl = fn(_tval(m, mf))
            if b_lbl is not None:
                q = pick_q(b_tid, handle, "mcq")
                opts, ans = make_balanced_mcq([("Yes", b_lbl == "Yes"), ("No", b_lbl == "No")], f"{b_tid}:{handle}", letter_counters[f"{sp}:{b_tid}"])
                add_item(
                    task_id=b_tid, category="binary_finding", sid=sid, handle=handle, p_info=p_info,
                    qformat="mcq", question=q, options=opts, correct_option=ans, answer_label=b_lbl,
                    required_tools=["predict_echo"], source_fields=[mf],
                )

        # --- Category 4: Multi-Step Derived Formulas ---
        la_vol = _fval(m, "la_vol", 5.0, 400.0)
        lvedd = _fval(m, "lvedd", 2.0, 9.5)
        lvesd = _fval(m, "lvesd", 1.0, 8.5)
        ivsd = _fval(m, "septal_thickness", 0.3, 3.0)
        lvpwd = _fval(m, "inf_lat_thickness", 0.3, 3.0)
        av_vel = _fval(m, "av_pk_vel", 0.5, 7.0)
        edv = _fval(m, "biplane_lvedv", 20.0, 450.0)
        esv = _fval(m, "biplane_lvesv", 5.0, 350.0)

        bsa_dicom = None
        if has_hw:
            bsa_dicom = evaluate_formula("bsa_mosteller", {"height_cm": demo["height_cm"], "weight_kg": demo["weight_kg"]})["value"]

        if la_vol is not None and bsa_dicom is not None:
            lavi_val = evaluate_formula("lavi", {"la_vol": la_vol, "bsa": bsa_dicom})["value"]
            fmt = "open_numeric" if stable_rng(f"dfmt:D_LAVI:{handle}").random() < 0.6 else "mcq"
            q = pick_q("D_LAVI", handle, fmt)
            if fmt == "open_numeric":
                add_item(
                    task_id="D_LAVI", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                    qformat="open_numeric", question=q, answer_value=lavi_val, answer_unit="mL/m2", tolerance=8.5,
                    required_tools=["predict_echo", "inspect_study", "calculate"], source_fields=["la_vol", "dicom_height_weight"],
                    label_provenance="derived_from_structured_lavol_and_dicom_mosteller_bsa",
                )
            else:
                opts, ans = make_numeric_mcq_options(lavi_val, "mL/m2", 11.0, 10.0, 120.0, f"D_LAVI:{handle}", letter_counters[f"{sp}:D_LAVI"], decimals=1)
                add_item(
                    task_id="D_LAVI", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                    qformat="mcq", question=q, options=opts, correct_option=ans, answer_value=lavi_val, answer_unit="mL/m2",
                    required_tools=["predict_echo", "inspect_study", "calculate"], source_fields=["la_vol", "dicom_height_weight"],
                    label_provenance="derived_from_structured_lavol_and_dicom_mosteller_bsa",
                )

            # Category 5: LAVI Guideline Threshold Reasoning
            g_lavi = evaluate_guideline("lavi", {"lavi": lavi_val})
            abn_lbl = "Yes" if g_lavi["abnormal"] else "No"
            opts, ans = make_balanced_mcq([("Yes", abn_lbl == "Yes"), ("No", abn_lbl == "No")], f"G_LAVI_ABN:{handle}", letter_counters[f"{sp}:G_LAVI_ABN"])
            add_item(
                task_id="G_LAVI_ABN", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("G_LAVI_ABN", handle), options=opts, correct_option=ans, answer_label=abn_lbl,
                required_tools=["predict_echo", "inspect_study", "calculate", "check_guideline"], source_fields=["la_vol", "dicom_height_weight"],
                label_provenance="ase_2015_lavi_guideline_over_structured_and_dicom_bsa",
            )
            lavi_cats = ["Normal", "Mildly dilated", "Moderately dilated", "Severely dilated"]
            opts2, ans2 = make_balanced_mcq([(c, c == g_lavi["category"]) for c in lavi_cats], f"G_LAVI_SEV:{handle}", letter_counters[f"{sp}:G_LAVI_SEV"])
            add_item(
                task_id="G_LAVI_SEV", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("G_LAVI_SEV", handle), options=opts2, correct_option=ans2, answer_label=g_lavi["category"],
                required_tools=["predict_echo", "inspect_study", "calculate", "check_guideline"], source_fields=["la_vol", "dicom_height_weight"],
                label_provenance="ase_2015_lavi_guideline_over_structured_and_dicom_bsa",
            )

        if lvedd is not None and lvesd is not None and lvedd > lvesd:
            fs_val = evaluate_formula("fractional_shortening", {"lvidd": lvedd, "lvids": lvesd})["value"]
            add_item(
                task_id="D_FS", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_FS", handle), answer_value=fs_val, answer_unit="%", tolerance=6.5,
                required_tools=["predict_echo", "calculate"], source_fields=["lvedd", "lvesd"],
                label_provenance="derived_from_structured_lvedd_lvesd",
            )

        if lvedd is not None and lvpwd is not None:
            rwt_val = evaluate_formula("relative_wall_thickness", {"lvpwd": lvpwd, "lvidd": lvedd})["value"]
            add_item(
                task_id="D_RWT", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_RWT", handle), answer_value=rwt_val, answer_unit="ratio", tolerance=0.09,
                required_tools=["predict_echo", "calculate"], source_fields=["inf_lat_thickness", "lvedd"],
                label_provenance="ase_2015_rwt_from_structured",
            )

        if lvedd is not None and ivsd is not None and lvpwd is not None:
            lvm = evaluate_formula("lv_mass_ase", {"lvidd": lvedd, "ivsd": ivsd, "lvpwd": lvpwd})["value"]
            add_item(
                task_id="D_LVMASS", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_LVMASS", handle), answer_value=lvm, answer_unit="g", tolerance=45.0,
                required_tools=["predict_echo", "calculate"], source_fields=["lvedd", "septal_thickness", "inf_lat_thickness"],
                label_provenance="ase_2015_devereux_cube_from_structured",
            )
            if bsa_dicom is not None:
                lvmi = evaluate_formula("lv_mass_index", {"lv_mass": lvm, "bsa": bsa_dicom})["value"]
                add_item(
                    task_id="D_LVMI", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                    qformat="open_numeric", question=pick_q("D_LVMI", handle), answer_value=lvmi, answer_unit="g/m2", tolerance=24.0,
                    required_tools=["predict_echo", "inspect_study", "calculate"], source_fields=["lvedd", "septal_thickness", "inf_lat_thickness", "dicom_height_weight"],
                    label_provenance="ase_2015_lvmi_from_structured_and_dicom_bsa",
                )
                if sex is not None:
                    rwt_v = evaluate_formula("relative_wall_thickness", {"lvpwd": lvpwd, "lvidd": lvedd})["value"]
                    g_geom = evaluate_guideline("lv_geometry", {"lv_mass_index": lvmi, "rwt": rwt_v}, sex=sex)
                    geom_cats = ["Normal geometry", "Concentric remodeling", "Concentric hypertrophy", "Eccentric hypertrophy"]
                    opts, ans = make_balanced_mcq([(c, c == g_geom["category"]) for c in geom_cats], f"G_LV_GEOM:{handle}", letter_counters[f"{sp}:G_LV_GEOM"])
                    add_item(
                        task_id="G_LV_GEOM", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                        qformat="mcq", question=pick_q("G_LV_GEOM", handle), options=opts, correct_option=ans, answer_label=g_geom["category"],
                        required_tools=["predict_echo", "inspect_study", "calculate", "check_guideline"],
                        source_fields=["lvedd", "septal_thickness", "inf_lat_thickness", "dicom_demographics"],
                        label_provenance="ase_2015_lv_geometry_guideline",
                    )

        if av_vel is not None:
            av_grad = evaluate_formula("bernoulli_gradient", {"velocity": av_vel})["value"]
            add_item(
                task_id="D_AV_GRAD", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_AV_GRAD", handle), answer_value=av_grad, answer_unit="mmHg", tolerance=8.0,
                required_tools=["predict_echo", "calculate"], source_fields=["av_pk_vel"],
                label_provenance="simplified_bernoulli_from_structured_av_pk_vel",
            )
            g_av = evaluate_guideline("av_pk_vel", {"av_pk_vel": av_vel})
            av_cats = ["Normal / No significant AS", "Mild AS", "Moderate AS", "Severe AS"]
            opts, ans = make_balanced_mcq([(c, c == g_av["category"]) for c in av_cats], f"G_AV_VEL_SEV:{handle}", letter_counters[f"{sp}:G_AV_VEL_SEV"])
            add_item(
                task_id="G_AV_VEL_SEV", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("G_AV_VEL_SEV", handle), options=opts, correct_option=ans, answer_label=g_av["category"],
                required_tools=["predict_echo", "check_guideline"], source_fields=["av_pk_vel"],
                label_provenance="eacvi_ase_2017_av_velocity_guideline",
            )

        if edv is not None and esv is not None and edv > esv:
            sv = evaluate_formula("stroke_volume", {"lvedv": edv, "lvesv": esv})["value"]
            add_item(
                task_id="D_SV", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_SV", handle), answer_value=sv, answer_unit="mL", tolerance=18.0,
                required_tools=["predict_echo", "calculate"], source_fields=["biplane_lvedv", "biplane_lvesv"],
                label_provenance="derived_from_structured_biplane_edv_esv",
            )

        if lvedd is not None:
            add_item(
                task_id="D_LVIDD_MM", category="derived_formula", sid=sid, handle=handle, p_info=p_info,
                qformat="open_numeric", question=pick_q("D_LVIDD_MM", handle), answer_value=round(lvedd * 10.0, 2), answer_unit="mm", tolerance=5.0,
                required_tools=["predict_echo", "calculate"], source_fields=["lvedd"],
                label_provenance="unit_conversion_cm_to_mm",
            )

        # More Category 5 guideline tasks: LVEF category & TAPSE abnormal
        ef_v = _fval(m, "lvef", 5.0, 95.0)
        if ef_v is not None and sex is not None:
            g_ef = evaluate_guideline("lvef", {"lvef": ef_v}, sex=sex)
            cat_ef = "Normal" if g_ef["category"] in {"Normal", "Hyperdynamic"} else g_ef["category"]
            ef_cats = ["Normal", "Mildly reduced", "Moderately reduced", "Severely reduced"]
            opts, ans = make_balanced_mcq([(c, c == cat_ef) for c in ef_cats], f"G_LVEF_CAT:{handle}", letter_counters[f"{sp}:G_LVEF_CAT"])
            add_item(
                task_id="G_LVEF_CAT", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("G_LVEF_CAT", handle), options=opts, correct_option=ans, answer_label=cat_ef,
                required_tools=["predict_echo", "inspect_study", "check_guideline"], source_fields=["lvef", "dicom_sex"],
                label_provenance="ase_2015_lvef_sex_guideline",
            )

        tapse_v = _fval(m, "tapse", 0.3, 4.5)
        if tapse_v is not None:
            g_tp = evaluate_guideline("tapse", {"tapse": tapse_v})
            lbl = "Yes" if g_tp["abnormal"] else "No"
            opts, ans = make_balanced_mcq([("Yes", lbl == "Yes"), ("No", lbl == "No")], f"G_TAPSE_ABN:{handle}", letter_counters[f"{sp}:G_TAPSE_ABN"])
            add_item(
                task_id="G_TAPSE_ABN", category="guideline_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("G_TAPSE_ABN", handle), options=opts, correct_option=ans, answer_label=lbl,
                required_tools=["predict_echo", "check_guideline"], source_fields=["tapse"],
                label_provenance="ase_2025_tapse_guideline",
            )

        # --- Category 6: Composite Multi-Structure / Multi-Valve Clinical Reasoning ---
        lv_b, _ = map_lv_size(_tval(m, "lv_chamber_size"))
        rv_b, _ = map_rv_size(_tval(m, "rv_chamber_size"))
        if lv_b is not None and rv_b is not None:
            both_norm = "Yes" if (lv_b == "No" and rv_b == "No") else "No"
            opts, ans = make_balanced_mcq([("Yes", both_norm == "Yes"), ("No", both_norm == "No")], f"C_BIVENT_SIZE:{handle}", letter_counters[f"{sp}:C_BIVENT_SIZE"])
            add_item(
                task_id="C_BIVENT_SIZE", category="composite_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("C_BIVENT_SIZE", handle), options=opts, correct_option=ans, answer_label=both_norm,
                required_tools=["predict_echo"], source_fields=["lv_chamber_size", "rv_chamber_size"],
            )

        rvf_b, _ = map_rv_function(_tval(m, "rv_function"))
        if ef_v is not None and rvf_b is not None:
            lv_ok = ef_v >= (54.0 if sex == "F" else 52.0)
            both_ok = "Yes" if (lv_ok and rvf_b == "No") else "No"
            opts, ans = make_balanced_mcq([("Yes", both_ok == "Yes"), ("No", both_ok == "No")], f"C_BIVENT_FUNC:{handle}", letter_counters[f"{sp}:C_BIVENT_FUNC"])
            add_item(
                task_id="C_BIVENT_FUNC", category="composite_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("C_BIVENT_FUNC", handle), options=opts, correct_option=ans, answer_label=both_ok,
                required_tools=["predict_echo"], source_fields=["lvef", "rv_function"],
            )

        lvh_b, _ = map_lvh(_tval(m, "lv_wall_thickness"))
        la_b, _ = map_la_size(_tval(m, "la_size"))
        if lvh_b is not None and la_b is not None:
            if lvh_b == "Yes" and la_b == "Yes":
                combo = "Both LVH and left atrial dilation"
            elif lvh_b == "Yes":
                combo = "LVH only"
            elif la_b == "Yes":
                combo = "Left atrial dilation only"
            else:
                combo = "Neither LVH nor left atrial dilation"
            all_c = ["Both LVH and left atrial dilation", "LVH only", "Left atrial dilation only", "Neither LVH nor left atrial dilation"]
            opts, ans = make_balanced_mcq([(c, c == combo) for c in all_c], f"C_LEFT_REMODEL:{handle}", letter_counters[f"{sp}:C_LEFT_REMODEL"])
            add_item(
                task_id="C_LEFT_REMODEL", category="composite_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("C_LEFT_REMODEL", handle), options=opts, correct_option=ans, answer_label=combo,
                required_tools=["predict_echo"], source_fields=["lv_wall_thickness", "la_size"],
            )

        _, mr_s = map_regurg(_tval(m, "mitral_regurg"))
        _, tr_s = map_regurg(_tval(m, "tricuspid_regurg"))
        if mr_s is not None and tr_s is not None:
            sig = "Yes" if (mr_s == "Moderate-to-Severe" or tr_s == "Moderate-to-Severe") else "No"
            opts, ans = make_balanced_mcq([("Yes", sig == "Yes"), ("No", sig == "No")], f"C_AV_MV_TV_REG:{handle}", letter_counters[f"{sp}:C_AV_MV_TV_REG"])
            add_item(
                task_id="C_AV_MV_TV_REG", category="composite_reasoning", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=pick_q("C_AV_MV_TV_REG", handle), options=opts, correct_option=ans, answer_label=sig,
                required_tools=["predict_echo"], source_fields=["mitral_regurg", "tricuspid_regurg"],
            )

        # --- Category 7: Unsupported Capability Abstention (NOT from missing rows; real unsupported clinical concepts!) ---
        # Assign 1 deterministic unsupported clinical question to ~35% of studies (balanced across 6 MIMICEchoQA uncovered concepts)
        u_rng = stable_rng(f"unsup:{handle}")
        if u_rng.random() < 0.38:
            u_tid = u_rng.choice(["U_ASD", "U_MVP", "U_PULM_VALVE", "U_THROMBUS", "U_COARCTATION", "U_PVL"])
            q = pick_q(u_tid, handle)
            opts, _ = make_balanced_mcq([("Yes", True), ("No", False)], f"{u_tid}:{handle}", letter_counters[f"{sp}:U"])
            add_item(
                task_id=u_tid, category="abstention_unsupported", sid=sid, handle=handle, p_info=p_info,
                qformat="mcq", question=q, expected_decision="ABSTAIN", options=opts, correct_option=None,
                answer_label="ABSTAIN", required_tools=["list_capabilities"], source_fields=[],
                label_provenance="capability_boundary_unsupported_by_all_deployed_experts",
            )

    # Write canonical per-task indented UTF-8 JSON files!
    out_root = args.out_dataset
    tasks_dir = out_root / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    summary_tasks = []
    all_items = []
    patients_by_split = collections.defaultdict(set)
    studies_by_split = collections.defaultdict(set)
    cat_split_counts = collections.defaultdict(lambda: collections.Counter())
    mcq_letter_dist = collections.Counter()

    for tid in sorted(tasks_items):
        rows = sorted(tasks_items[tid], key=lambda x: (x["split"], x["study_handle"], x["qa_id"]))
        doc = {
            "schema_version": "sonoechobench.v1",
            "dataset_version": "sonoechobench_v1",
            "task_id": tid,
            "category": rows[0]["category"],
            "split_manifest_sha256": split_sha,
            "count": len(rows),
            "items": rows,
        }
        dump_json(tasks_dir / f"{tid}.json", doc)
        sp_cnt = collections.Counter(r["split"] for r in rows)
        summary_tasks.append({"task_id": tid, "category": rows[0]["category"], "total": len(rows), "splits": dict(sp_cnt)})
        for r in rows:
            all_items.append(r)
            patients_by_split[r["split"]].add(r["patient_ref"])
            studies_by_split[r["split"]].add(r["study_handle"])
            cat_split_counts[r["category"]][r["split"]] += 1
            if r.get("correct_option"):
                mcq_letter_dist[r["correct_option"]] += 1

    # Integrity checks (zero cross-split patient leakage!)
    assert not (patients_by_split["train"] & patients_by_split["val"]), "Patient leak train/val!"
    assert not (patients_by_split["train"] & patients_by_split["test"]), "Patient leak train/test!"
    assert not (patients_by_split["val"] & patients_by_split["test"]), "Patient leak val/test!"

    # Create balanced evaluation cohorts (val_eval_v1.json ~ 210 items: 30 per category across 7 categories!)
    def build_balanced_cohort(split_name: str, per_category_cap: int, seed: int = 20261122) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        by_cat = collections.defaultdict(list)
        for item in all_items:
            if item["split"] == split_name:
                by_cat[item["category"]].append(item)
        chosen = []
        for cat in sorted(by_cat):
            # Balance evenly across tasks within each category!
            by_t = collections.defaultdict(list)
            for it in by_cat[cat]:
                by_t[it["task_id"]].append(it)
            for t in by_t:
                rng.shuffle(by_t[t])
            t_keys = sorted(by_t)
            picked = []
            idx_map = {t: 0 for t in t_keys}
            while len(picked) < per_category_cap:
                added_any = False
                for t in t_keys:
                    if len(picked) >= per_category_cap:
                        break
                    if idx_map[t] < len(by_t[t]):
                        picked.append(by_t[t][idx_map[t]])
                        idx_map[t] += 1
                        added_any = True
                if not added_any:
                    break
            chosen.extend(picked)
        chosen.sort(key=lambda x: (x["category"], x["task_id"], x["qa_id"]))
        return chosen

    cohorts_dir = out_root / "cohorts"
    val_eval = build_balanced_cohort("val", per_category_cap=30, seed=20261122)
    test_eval = build_balanced_cohort("test", per_category_cap=35, seed=20261123)
    train_sft_pool = build_balanced_cohort("train", per_category_cap=450, seed=20261124)

    dump_json(cohorts_dir / "val_eval_v1.json", {"split": "val", "count": len(val_eval), "items": val_eval})
    dump_json(cohorts_dir / "test_eval_v1.json", {"split": "test", "count": len(test_eval), "items": test_eval})
    dump_json(cohorts_dir / "train_pool_v1.json", {"split": "train", "count": len(train_sft_pool), "items": train_sft_pool})

    summary = {
        "schema_version": "sonoechobench.v1",
        "split_manifest": str(split_path),
        "split_manifest_sha256": split_sha,
        "zero_patient_cross_split_leakage": True,
        "mimic_echoqa_protected_in_test_only": True,
        "total_qa": len(all_items),
        "total_tasks": len(summary_tasks),
        "patients_by_split": {k: len(v) for k, v in patients_by_split.items()},
        "studies_by_split": {k: len(v) for k, v in studies_by_split.items()},
        "by_category_and_split": {k: dict(v) for k, v in sorted(cat_split_counts.items())},
        "mcq_answer_letter_distribution": dict(sorted(mcq_letter_dist.items())),
        "cohorts": {
            "val_eval_v1": {"count": len(val_eval), "by_category": dict(collections.Counter(x["category"] for x in val_eval))},
            "test_eval_v1": {"count": len(test_eval), "by_category": dict(collections.Counter(x["category"] for x in test_eval))},
            "train_pool_v1": {"count": len(train_sft_pool), "by_category": dict(collections.Counter(x["category"] for x in train_sft_pool))},
        },
        "tasks": summary_tasks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    dump_json(out_root / "dataset_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
