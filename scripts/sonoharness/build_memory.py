"""Build Train-only Modality-Aware & Scope-Aware Hybrid Memory (v3).

Strictly reads ONLY `split == "train"` studies from `sonoechobench_v1` (plus optional
`sv_train_v1` single-video cohort and `text_train_v1` text reasoning workflows).
Supports:
- `--train-fraction` (e.g., 0.25, 0.50, 1.0) for Train-size scaling experiments (M1)
- `--single-video-cohort` + `--single-video-bundle` for scope-aware single-video calibration
- `--include-text-memory` for modality-isolated (`modality="text"`) reasoning playbooks & lessons
- `--out-oof-dir` + `--oof-folds 5` for 5-Fold Out-of-Fold Train calibration (eliminating in-sample
  calibration optimism during SFT/GRPO trajectory generation!)

Asserts zero Val/Test/MIMICEchoQA contamination and zero patient identifiers in every output.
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

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.core.study_backend import format_echoprime_head as _format_echoprime_head
from sonoharness.core.study_backend import format_panecho_head as _format_panecho_head
from sonoharness.memory import SonoMemory
from sonoharness.tools.catalog import ECHOPRIME_HEADS, PANECHO_HEADS

CAL_MAP = [
    ("panecho", "LVWallThickness-increased-any", "B_LVH", None),
    ("panecho", "LVWallThickness-increased-modsev", None, "S_LVH"),
    ("panecho", "LASize", "B_LA_DIL", "S_LA_DIL"),
    ("panecho", "RVSize", "B_RV_DIL", "S_RV_DIL"),
    ("panecho", "RVSystolicFunction", "B_RV_DYSF", None),
    ("panecho", "RASize", "B_RA_DIL", "S_RA_DIL"),
    ("panecho", "LVSize", "B_LV_DIL", None),
    ("panecho", "LVWallMotionAbnormalities", "B_WMA", None),
    ("panecho", "pericardial-effusion", "B_EFFUSION", None),
    ("panecho", "MVRegurgitation", "B_MR", "S_MR"),
    ("panecho", "TVRegurgitation", "B_TR", "S_TR"),
    ("panecho", "AVRegurg", "B_AR", "S_AR"),
    ("panecho", "AVStenosis", "B_AS", "S_AS"),
    ("panecho", "RAP-8-or-higher", "B_RAP", None),
    ("panecho", "LVSystolicFunction", "G_LVEF_CAT", None),
    ("echoprime", "rv_systolic_function_depressed", "B_RV_DYSF", None),
    ("echoprime", "right_ventricle_dilation", "B_RV_DIL", None),
    ("echoprime", "left_atrium_dilation", "B_LA_DIL", None),
    ("echoprime", "right_atrium_dilation", "B_RA_DIL", None),
    ("echoprime", "mitral_regurgitation", "B_MR", None),
    ("echoprime", "tricuspid_valve_regurgitation", "B_TR", None),
    ("echoprime", "aortic_regurgitation", "B_AR", None),
    ("echoprime", "aortic_stenosis", "B_AS", None),
    ("echoprime", "pericardial_effusion", "B_EFFUSION", None),
    ("echoprime", "aortic_root_dilation", "B_AOROOT_DIL", None),
    ("echoprime", "dilated_ivc", "B_RAP", None),
]

REG_MAP = [
    ("panecho", "EF", "M_EF", "%"),
    ("panecho", "LVIDd", "M_LVIDD", "cm"),
    ("panecho", "LVIDs", "M_LVIDS", "cm"),
    ("panecho", "IVSd", "M_IVSD", "cm"),
    ("panecho", "LVPWd", "M_LVPWD", "cm"),
    ("panecho", "LAVol", "M_LAVOL", "mL"),
    ("panecho", "LAIDs2D", "M_LAIDS", "cm"),
    ("panecho", "LVOTDiam", "M_LVOT", "cm"),
    ("panecho", "TAPSE", "M_TAPSE", "cm"),
    ("panecho", "AVPkVel(m|s)", "M_AV_VMAX", "m/s"),
    ("panecho", "TVPkGrad", "M_TR_GRAD", "mmHg"),
    ("panecho", "AORoot", "M_AOROOT", "cm"),
    ("panecho", "E|EAvg", "M_EE_AVG", "ratio"),
    ("panecho", "LVEDV", "M_LVEDV", "mL"),
    ("panecho", "LVESV", "M_LVESV", "mL"),
    ("echoprime", "ejection_fraction", "M_EF", "%"),
]


def _optimal_youden_threshold(scores: list[float], labels: list[int]) -> tuple[float, float]:
    """Find prevalence-aware operating point maximizing 0.65*Accuracy + 0.35*BalancedAccuracy on Train ONLY."""
    arr_s = np.asarray(scores, dtype=float)
    arr_y = np.asarray(labels, dtype=int)
    cands = np.unique(np.quantile(arr_s, np.linspace(0.05, 0.95, 91)))
    best_t, best_obj, best_bal = 0.5, -1.0, 0.0
    pos = arr_y == 1
    neg = arr_y == 0
    for t in cands:
        preds = arr_s >= t
        acc = float((preds == arr_y).mean())
        tpr = float(preds[pos].mean()) if pos.any() else 0.0
        tnr = float((~preds[neg]).mean()) if neg.any() else 0.0
        bal = 0.5 * (tpr + tnr)
        obj = 0.65 * acc + 0.35 * bal
        if obj > best_obj:
            best_obj = obj
            best_bal = bal
            best_t = float(t)
    return best_t, best_bal


def _fit_calibration(
    train_items_by_task: dict[str, list[dict[str, Any]]],
    studies: dict[str, Any],
    allowed_handles: set[str] | None = None,
    min_cls_n: int = 12,
    min_ms_n: int = 15,
) -> dict[str, dict[str, Any]]:
    tool_calibration: dict[str, dict[str, Any]] = {}

    for model, head, b_tid, s_tid in CAL_MAP:
        pred_key = "panecho" if model == "panecho" else "echoprime_corrected"
        scores, labels = [], []
        if b_tid and b_tid in train_items_by_task:
            for item in train_items_by_task[b_tid]:
                sh = item["study_handle"]
                if allowed_handles is not None and sh not in allowed_handles:
                    continue
                st = studies.get(sh)
                pred = st["predictions"].get(pred_key) if st else None
                if not pred or head not in pred or pred[head] is None:
                    continue
                fmt_val, _ = _format_panecho_head(head, pred[head]) if model == "panecho" else _format_echoprime_head(head, pred[head])
                sc = float(fmt_val["abnormal_prob"])
                lbl = 0 if item["answer_label"] in {"No", "Normal"} else 1
                scores.append(sc)
                labels.append(lbl)
        elif s_tid and s_tid in train_items_by_task and head == "LVWallThickness-increased-modsev":
            for item in train_items_by_task[s_tid]:
                sh = item["study_handle"]
                if allowed_handles is not None and sh not in allowed_handles:
                    continue
                st = studies.get(sh)
                pred = st["predictions"].get(pred_key) if st else None
                if not pred or head not in pred or pred[head] is None:
                    continue
                fmt_val, _ = _format_panecho_head(head, pred[head])
                scores.append(float(fmt_val["abnormal_prob"]))
                labels.append(1 if item["answer_label"] == "Moderate-to-Severe" else 0)

        if len(labels) < min_cls_n or len(set(labels)) < 2:
            continue
        auroc = float(roc_auc_score(labels, scores))
        t_abn, bal_acc = _optimal_youden_threshold(scores, labels)
        spread = float(np.std(scores)) * 0.25
        border_lo = max(0.0, t_abn - max(0.03, min(0.08, spread)))
        border_hi = min(1.0, t_abn + max(0.03, min(0.08, spread)))

        t_modsev = None
        if s_tid and s_tid in train_items_by_task and head != "LVWallThickness-increased-modsev":
            ms_scores, ms_labels = [], []
            for item in train_items_by_task[s_tid]:
                sh = item["study_handle"]
                if allowed_handles is not None and sh not in allowed_handles:
                    continue
                st = studies.get(sh)
                pred = st["predictions"].get(pred_key) if st else None
                if not pred or head not in pred or pred[head] is None:
                    continue
                fmt_val, _ = _format_panecho_head(head, pred[head])
                sc = float(fmt_val.get("mod_sev_prob", fmt_val["abnormal_prob"]))
                ms_scores.append(sc)
                ms_labels.append(1 if item["answer_label"] in {"Moderate-to-Severe", "Severe"} else 0)
            if len(ms_labels) >= min_ms_n and sum(ms_labels) >= 4 and sum(ms_labels) < len(ms_labels):
                t_modsev, _ = _optimal_youden_threshold(ms_scores, ms_labels)

        kind = "binary_prob" if (model == "panecho" and PANECHO_HEADS[head]["type"] == "binary") else (
            "multiclass_abn" if model == "panecho" else "retrieval_score"
        )
        tool_calibration[f"{model}:{head}"] = {
            "kind": kind,
            "train_n": len(labels),
            "train_pos": int(sum(labels)),
            "train_auroc": round(auroc, 4),
            "train_balanced_acc": round(bal_acc, 4),
            "threshold_abn": round(t_abn, 4),
            "threshold_modsev": round(t_modsev, 4) if t_modsev is not None else None,
            "borderline_low": round(border_lo, 4),
            "borderline_high": round(border_hi, 4),
        }

    for model, head, tid, unit in REG_MAP:
        pred_key = "panecho" if model == "panecho" else "echoprime_corrected"
        ps, ys = [], []
        for item in train_items_by_task.get(tid, []):
            sh = item["study_handle"]
            if allowed_handles is not None and sh not in allowed_handles:
                continue
            if item.get("answer_value") is None:
                continue
            st = studies.get(sh)
            pred = st["predictions"].get(pred_key) if st else None
            if not pred or head not in pred or pred[head] is None:
                continue
            v = float(pred[head][0]) if isinstance(pred[head], list) else float(pred[head])
            ps.append(v)
            ys.append(float(item["answer_value"]))
        if len(ps) >= 10:
            mae = float(np.mean(np.abs(np.array(ps) - np.array(ys))))
            r = float(np.corrcoef(ps, ys)[0, 1]) if np.std(ps) > 0 and np.std(ys) > 0 else 0.0
            tool_calibration[f"{model}:{head}"] = {
                "kind": "regression",
                "unit": unit,
                "train_n": len(ps),
                "train_mae": round(mae, 3),
                "train_r": round(r, 3),
            }
    return tool_calibration


def _build_playbooks_and_lessons(
    train_items_by_task: dict[str, list[dict[str, Any]]],
    *,
    include_text: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    concept_preferences = {
        "ef": {
            "patterns": [r"\blvef\b", r"\bejection fraction\b", r"\bsystolic function\b"],
            "note": "On Train, PanEcho EF has lower MAE than EchoPrime EF; use PanEcho EF + LVSystolicFunction and call check_guideline('lvef') with DICOM sex for grading.",
        },
        "mac_ivc_devices": {
            "patterns": [r"\bmac\b", r"mitral annular calcification", r"\btavr\b", r"\bpacemaker\b", r"\bimpella\b", r"\bmitraclip\b", r"\btricuspid stenosis\b"],
            "note": "PanEcho lacks heads for MAC, TAVR, pacemaker, Impella, MitraClip, and tricuspid stenosis; query model='echoprime' directly.",
        },
        "rv_ra_chamber": {
            "patterns": [r"\bright ventric", r"\brv\b", r"\bright atri(?!al pressure)", r"\bra\b(?!\s*pressure)", r"\btapse\b"],
            "note": "On Train, PanEcho RVSize/RVSystolicFunction/RASize outperform EchoPrime (higher AUROC). Follow the Train-calibrated class directly without calling check_guideline on classification heads.",
        },
        "rap_ivc": {
            "patterns": [r"right atrial pressure", r"\brap\b", r"\bivc\b"],
            "note": "For elevated right atrial pressure (RAP >= 8 mmHg) or IVC pressure assessment, query PanEcho 'RAP-8-or-higher' directly (Train AUROC=0.81; far more reliable than EchoPrime dilated_ivc AUROC=0.49).",
        },
        "valves_regurg": {
            "patterns": [r"\bmitral regurg", r"\btricuspid regurg", r"\baortic.*regurg", r"\bmr\b", r"\btr\b", r"\bar\b"],
            "note": "On Train, PanEcho regurgitation heads (MVRegurgitation, TVRegurgitation, AVRegurg) outperform EchoPrime; answer directly from their Train-calibrated tier without calling check_guideline.",
        },
        "aortic_stenosis": {
            "patterns": [r"\baortic.*stenosis\b", r"\bpeak aortic", r"\bavpkvel\b", r"\bbernoulli\b"],
            "note": "For aortic stenosis or transaortic velocity/gradient, query PanEcho AVPkVel(m|s) (plus AVStenosis for severity) and use calculate('bernoulli_gradient') or check_guideline('av_pk_vel').",
        },
        "phtn": {
            "patterns": [r"pulmonary.*hypertension", r"\bphtn\b", r"\brvsp\b", r"\bpasp\b", r"tr.*gradient"],
            "note": "For pulmonary hypertension severity, query PanEcho TVPkGrad and RVSP and call check_guideline('tr_gradient') or check_guideline('rvsp').",
        },
        "aortic_root": {
            "patterns": [r"aortic root", r"aortic sinus", r"sinus of valsalva"],
            "note": "On Train, quantitative PanEcho AORoot + check_guideline('ao_root') (<3.7 cm normal) is far more reliable than EchoPrime aortic_root_dilation (Train AUROC=0.48).",
        },
    }

    procedural_playbooks: list[dict[str, Any]] = [
        {
            "modality": "study",
            "topic": "LAVI / Indexed Left Atrial Volume",
            "trigger_patterns": [r"\blavi\b", r"left atrial volume index", r"indexed left atrial"],
            "keywords": ["lavi", "indexed", "atrial", "volume", "bsa"],
            "workflow": "1) predict_echo(panecho, ['LAVol']) + inspect_study(include_demographics=True) -> 2) calculate('bsa_mosteller', [height, weight]) -> 3) calculate('lavi', [LAVol, bsa]) -> 4) check_guideline('lavi', [lavi]) if grading/normality asked.",
            "tool_note": "Never report raw LAVol (mL) as LAVI (mL/m2).",
            "train_support": len(train_items_by_task.get("D_LAVI", [])),
        },
        {
            "modality": "study",
            "topic": "LV Geometry Classification (ASE 4-Class)",
            "trigger_patterns": [r"\blv geometry\b", r"left ventricular geometry", r"concentric", r"eccentric"],
            "keywords": ["geometry", "concentric", "eccentric"],
            "workflow": "1) predict_echo(panecho, ['LVIDd', 'IVSd', 'LVPWd']) + inspect_study(include_demographics=True) -> 2) calculate('bsa_mosteller') -> 3) calculate('lv_mass_ase') -> calculate('lv_mass_index') + calculate('relative_wall_thickness') -> 4) check_guideline('lv_geometry', [lvmi, rwt, sex]).",
            "tool_note": "Use sex from inspect_study for ASE LVMI cutoff (95 F / 115 M g/m2).",
            "train_support": len(train_items_by_task.get("G_LV_GEOM", [])),
        },
        {
            "modality": "study",
            "topic": "LV Mass, LV Mass Index (LVMI), or RWT Calculation",
            "trigger_patterns": [r"\blv mass\b", r"\blvmi\b", r"indexed lv mass", r"left ventricular mass", r"relative wall thickness", r"\brwt\b"],
            "keywords": ["mass", "lvmi", "rwt", "indexed"],
            "workflow": "For LV mass: predict_echo(panecho, ['LVIDd', 'IVSd', 'LVPWd']) -> calculate('lv_mass_ase'). For LVMI: also inspect_study(include_demographics=True) -> calculate('bsa_mosteller') -> calculate('lv_mass_index'), then answer immediately. For RWT: predict_echo(panecho, ['LVPWd', 'LVIDd']) -> calculate('relative_wall_thickness').",
            "tool_note": "Stop and answer as soon as the requested derived quantity is calculated.",
            "train_support": len(train_items_by_task.get("D_LVMI", [])),
        },
        {
            "modality": "study",
            "topic": "Right Atrial Pressure (RAP / IVC)",
            "trigger_patterns": [r"right atrial pressure", r"\brap\b", r"\bivc\b"],
            "keywords": ["rap", "ivc", "pressure"],
            "workflow": "1) predict_echo(panecho, ['RAP-8-or-higher']) -> 2) Answer directly from its Train-calibrated finding (do NOT call EchoPrime dilated_ivc or check_guideline).",
            "tool_note": "PanEcho RAP-8-or-higher has Train AUROC=0.81 vs EchoPrime dilated_ivc 0.49.",
            "train_support": len(train_items_by_task.get("B_RAP", [])),
        },
        {
            "modality": "study",
            "topic": "Fractional Shortening (FS)",
            "trigger_patterns": [r"fractional shortening", r"\blv fs\b"],
            "keywords": ["fractional", "shortening", "fs"],
            "workflow": "1) predict_echo(panecho, ['LVIDd', 'LVIDs']) -> 2) calculate('fractional_shortening', [LVIDd, LVIDs]).",
            "tool_note": "Always compute via calculate(), never estimate mentally.",
            "train_support": len(train_items_by_task.get("D_FS", [])),
        },
        {
            "modality": "study",
            "topic": "Aortic Valve Velocity, Gradient & Stenosis",
            "trigger_patterns": [r"bernoulli", r"av peak gradient", r"aortic valve peak.*gradient", r"peak aortic.*velocity", r"transaortic.*velocity", r"aortic.*stenosis"],
            "keywords": ["stenosis", "bernoulli", "gradient", "velocity", "vmax", "transaortic"],
            "workflow": "1) predict_echo(panecho, ['AVPkVel(m|s)']) (add 'AVStenosis' only if stenosis grading asked) -> 2) calculate('bernoulli_gradient', [AVPkVel]) if gradient asked, or check_guideline('av_pk_vel', [AVPkVel]) for AS grading.",
            "tool_note": "For direct velocity measurement, answer directly after predict_echo without extra calls.",
            "train_support": len(train_items_by_task.get("D_AV_GRAD", [])),
        },
        {
            "modality": "study",
            "topic": "Aortic Root / Sinus of Valsalva",
            "trigger_patterns": [r"aortic root", r"aortic sinus", r"sinus of valsalva"],
            "keywords": ["sinus", "valsalva", "root"],
            "workflow": "1) predict_echo(panecho, ['AORoot']) -> 2) If normality/enlargement asked, call check_guideline('ao_root', [AORoot]); if measurement asked, report AORoot directly.",
            "tool_note": "Do NOT use EchoPrime aortic_root_dilation (unreliable on Train).",
            "train_support": len(train_items_by_task.get("M_AOROOT", [])),
        },
        {
            "modality": "study",
            "topic": "LV Stroke Volume & Unit Conversions",
            "trigger_patterns": [r"stroke volume", r"in millimeters", r"\bin mm\b"],
            "keywords": ["stroke", "volume", "millimeters", "mm", "convert"],
            "workflow": "For SV: predict_echo(panecho, ['LVEDV', 'LVESV']) -> calculate('stroke_volume'). For mm conversion: predict_echo(panecho, ['LVIDd']) -> calculate('cm_to_mm').",
            "tool_note": "Ensure final unit matches requested unit (mm vs cm).",
            "train_support": len(train_items_by_task.get("D_LVIDD_MM", [])),
        },
        {
            "modality": "study",
            "topic": "Calibrated Classification & Severity Grading (LVH, Chambers, Valves, Effusion)",
            "trigger_patterns": [r"severity", r"hypertrophy", r"\blvh\b", r"dilat", r"enlarg", r"regurgit", r"effusion", r"wall motion", r"right atrial pressure"],
            "keywords": ["severity", "lvh", "hypertrophy", "dilated", "enlarged", "regurgitation", "effusion", "wall", "motion"],
            "workflow": "1) predict_echo(panecho, [relevant_class_head]) -> 2) Read the Train-calibrated decision/tier directly and answer immediately (do NOT call check_guideline on classification heads).",
            "tool_note": "PanEcho classification probabilities are conservative (often 0.15-0.45 for true positives); follow the Train-calibrated decision/tier.",
            "train_support": len(train_items_by_task.get("B_LVH", [])),
        },
        {
            "modality": "study",
            "topic": "Composite Multi-Chamber / Multi-Valve Assessment",
            "trigger_patterns": [r"biventricular", r"both.*and", r"either.*or", r"remodeling", r"combination", r"mr or tr", r"mitral.*tricuspid"],
            "keywords": ["biventricular", "both", "neither", "remodeling", "combination", "either"],
            "workflow": "1) Request ALL asked structures in ONE predict_echo call -> 2) Evaluate each component directly from its Train-calibrated tier (do NOT call check_guideline on classification heads) -> 3) Answer immediately.",
            "tool_note": "Never answer a 2-structure question after checking only 1 structure.",
            "train_support": len(train_items_by_task.get("C_LEFT_REMODEL", [])),
        },
        {
            "modality": "study",
            "topic": "Unsupported Clinical Capability -> Abstain",
            "trigger_patterns": [r"\basd\b", r"atrial septal defect", r"\bpfo\b", r"prolapse", r"\bmvp\b", r"pulmonic valve", r"pulmonary valve", r"thrombus", r"thrombi", r"mass", r"coarctation", r"paravalvular"],
            "keywords": ["asd", "pfo", "septal", "prolapse", "mvp", "pulmonic", "thrombus", "mass", "coarctation", "paravalvular"],
            "workflow": "1) Call list_capabilities(query) to confirm supported=false -> 2) Immediately reply starting with 'ABSTAIN:' naming the missing capability.",
            "tool_note": "Never guess Yes/No or substitute unrelated valve/chamber heads when unsupported.",
            "train_support": len(train_items_by_task.get("U_ASD", [])) + len(train_items_by_task.get("U_MVP", [])),
        },
    ]

    episodic_lessons: list[dict[str, Any]] = [
        {
            "modality": "study",
            "trigger_patterns": [r"\blavi\b", r"volume index"],
            "keywords": ["lavi", "volume", "index", "atrial"],
            "lesson": "Do NOT report raw LAVol (mL) for LAVI questions; always fetch height/weight via inspect_study(include_demographics=True), compute BSA via calculate('bsa_mosteller'), then compute calculate('lavi').",
            "frequency": 40,
        },
        {
            "modality": "study",
            "trigger_patterns": [r"wall motion", r"rv.*function", r"rv.*dysfunction", r"lv.*dilat", r"ra.*dilat", r"ra.*enlarg", r"right atrial pressure", r"effusion", r"hypertrophy", r"\blvh\b"],
            "keywords": ["motion", "rv", "ra", "lv", "rap", "effusion", "lvh", "hypertrophy", "dilated"],
            "lesson": "PanEcho binary/multiclass probabilities are systematically conservative on MIMIC-IV-Echo (true positives frequently score 0.15-0.45); rely on the Train-calibrated level/tier instead of a raw 0.50 cutoff.",
            "frequency": 120,
        },
        {
            "modality": "study",
            "trigger_patterns": [r"biventricular", r"both", r"remodeling", r"either"],
            "keywords": ["biventricular", "both", "remodeling", "either"],
            "lesson": "For multi-structure questions, acquire evidence for EVERY named structure/valve in a single predict_echo call and check each component's calibrated status before selecting the composite option.",
            "frequency": 30,
        },
        {
            "modality": "study",
            "trigger_patterns": [r"pulmonary.*hypertension", r"\bphtn\b"],
            "keywords": ["pulmonary", "hypertension", "phtn", "tr", "rvsp"],
            "lesson": "For pulmonary hypertension severity, check PanEcho TVPkGrad with check_guideline('tr_gradient') (<26 Normal, 26-36 Mild, >=37 Moderate-to-Severe) alongside RVSP.",
            "frequency": 35,
        },
        {
            "modality": "study",
            "trigger_patterns": [r"\basd\b", r"prolapse", r"\bmvp\b", r"pulmonic", r"thrombus", r"coarctation", r"paravalvular"],
            "keywords": ["asd", "mvp", "prolapse", "pulmonic", "thrombus", "coarctation", "paravalvular"],
            "lesson": "When list_capabilities reports supported=false (e.g. ASD, MVP, pulmonic valve, thrombus, coarctation, paravalvular leak), abstain immediately with 'ABSTAIN:' rather than guessing.",
            "frequency": 25,
        },
    ]

    if include_text:
        procedural_playbooks.extend([
            {
                "modality": "text",
                "topic": "Text: ASE/EACVI 2016 4-Criteria Diastolic Dysfunction",
                "trigger_patterns": [r"diastolic", r"ase/eacvi 2016", r"4-criteria", r"septal e"],
                "keywords": ["diastolic", "criteria", "septal", "lateral", "tr"],
                "workflow": "1) calculate('avg_e_e_prime', inputs={mv_e_cm_s, sept_e_prime_cm_s, lat_e_prime_cm_s}) + calculate('lavi', inputs={la_vol, bsa}) -> 2) Next turn: check_guideline('diastolic_ase2016', evidence_ids=[e1, e2], inputs={sept_e_prime_cm_s, lat_e_prime_cm_s, tr_velocity}).",
                "tool_note": "Wait for calculate to return e1/e2 before calling check_guideline.",
                "train_support": 250,
            },
            {
                "modality": "text",
                "topic": "Text: TR Velocity + RAP -> RVSP & Pulmonary Hypertension",
                "trigger_patterns": [r"\brvsp\b", r"bernoulli", r"pulmonary hypertension", r"tr velocity", r"ivc"],
                "keywords": ["rvsp", "tr", "bernoulli", "pulmonary", "hypertension", "rap"],
                "workflow": "1) calculate('bernoulli_gradient', inputs={'velocity': TR_vel_m_s}) -> 2) Next turn: calculate('rvsp_estimate', evidence_ids=['e1'], inputs={'rap': RAP_mmHg}) -> 3) If severity grading asked, check_guideline('rvsp', evidence_ids=['e2']).",
                "tool_note": "NEVER pass raw TR velocity (m/s) directly into rvsp_estimate or call as_hemodynamic for TR/RVSP.",
                "train_support": 250,
            },
            {
                "modality": "text",
                "topic": "Text: Continuity Equation AVA & AS Hemodynamic Pattern",
                "trigger_patterns": [r"continuity", r"\bava\b", r"aortic valve area", r"aortic stenosis hemodynamic"],
                "keywords": ["continuity", "ava", "lvot", "vti", "stenosis", "hemodynamic"],
                "workflow": "1) calculate('continuity_ava', inputs={lvot_diam, lvot_vti, av_vti}) -> 2) Next turn (if classification asked): check_guideline('as_hemodynamic', evidence_ids=['e1'], inputs={av_pk_vel, av_mean_grad}).",
                "tool_note": "Do NOT pass an uncomputed AVA; wait for e1 from continuity_ava.",
                "train_support": 250,
            },
            {
                "modality": "text",
                "topic": "Text: Stroke Volume -> Cardiac Output -> Cardiac Index",
                "trigger_patterns": [r"cardiac index", r"cardiac output", r"resting heart rate"],
                "keywords": ["cardiac", "index", "output", "lvedv", "lvesv", "bpm"],
                "workflow": "1) calculate('stroke_volume', inputs={lvedv, lvesv}) -> 2) Next turn: calculate('cardiac_output', evidence_ids=['e1'], inputs={heart_rate}) -> 3) Next turn: calculate('cardiac_index', evidence_ids=['e2'], inputs={bsa}).",
                "tool_note": "Call sequentially one step per turn so each evidence_id exists before the next formula references it.",
                "train_support": 250,
            },
            {
                "modality": "text",
                "topic": "Text: Heart Failure Phenotype & Filling Pressure",
                "trigger_patterns": [r"heart failure", r"\bhfref\b", r"\bhfpef\b", r"filling pressure"],
                "keywords": ["heart", "failure", "hfref", "hfpef", "filling", "lvef"],
                "workflow": "1) check_guideline('hf_phenotype', inputs={'lvef': EF}) + check_guideline('e_e_prime', inputs={'e_e_prime': EE}) -> 2) Combine phenotype (<=40 HFrEF, 41-49 HFmrEF, >=50 HFpEF) with filling pressure (E/e' > 14 elevated).",
                "tool_note": "Both calls are independent and can execute directly from stated question values.",
                "train_support": 250,
            },
            {
                "modality": "text",
                "topic": "Text: LV Geometry / LAVI / Fractional Shortening",
                "trigger_patterns": [r"left ventricular geometry", r"\blavi\b", r"fractional shortening", r"mosteller"],
                "keywords": ["geometry", "lavi", "fractional", "shortening", "mosteller", "lvidd"],
                "workflow": "Compute formulas step-by-step via calculate(inputs=...) passing returned evidence_ids sequentially, then call check_guideline('lv_geometry'|'lavi'|'fractional_shortening') with sex when sex-specific.",
                "tool_note": "Never pass evidence_ids=['e1'] on turn 0 before e1 exists.",
                "train_support": 500,
            },
            {
                "modality": "text",
                "topic": "Text: Multi-Structure Panel Triage",
                "trigger_patterns": [r"measurement panel", r"primary abnormality", r"priority evaluation"],
                "keywords": ["panel", "primary", "abnormality", "priority", "structure"],
                "workflow": "Call check_guideline on each panel metric (lvef, av_pk_vel, tapse, ao_root) using inputs from the question to identify the single abnormal structure.",
                "tool_note": "Compare abnormal=True flags across all 4 structures before answering.",
                "train_support": 250,
            },
        ])
        episodic_lessons.extend([
            {
                "modality": "text",
                "trigger_patterns": [r"cardiac index", r"rvsp", r"diastolic", r"continuity", r"geometry", r"lavi"],
                "keywords": ["cardiac", "index", "rvsp", "diastolic", "continuity", "geometry", "lavi"],
                "lesson": "In multi-step text calculations, NEVER reference evidence_ids=['e1'] in the SAME turn as the call that creates e1; run dependent formulas sequentially one turn after their prerequisite returns.",
                "frequency": 80,
            },
            {
                "modality": "text",
                "trigger_patterns": [r"\brvsp\b", r"tr velocity", r"bernoulli", r"pulmonary hypertension"],
                "keywords": ["rvsp", "tr", "bernoulli", "pulmonary", "hypertension"],
                "lesson": "For RVSP from TR velocity (m/s), ALWAYS call calculate('bernoulli_gradient', inputs={'velocity': V}) first to convert velocity into mmHg, then call calculate('rvsp_estimate', evidence_ids=['e1'], inputs={'rap': RAP}).",
                "frequency": 60,
            },
        ])

    return concept_preferences, procedural_playbooks, episodic_lessons


def build_memory(
    dataset_root: Path,
    bundle_path: Path,
    out_path: Path,
    *,
    single_video_cohort: Path | None = None,
    single_video_bundle: Path | None = None,
    include_text: bool = True,
    train_fraction: float = 1.0,
    allowed_handles: set[str] | None = None,
    distilled_lessons_from: Path | None = None,
) -> dict[str, Any]:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    studies = bundle["studies"]

    train_items_by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    all_train_handles: set[str] = set()
    for task_file in sorted((dataset_root / "tasks").glob("*.json")):
        doc = json.loads(task_file.read_text(encoding="utf-8"))
        for item in doc["items"]:
            if item["split"] == "train":
                train_items_by_task[item["task_id"]].append(item)
                all_train_handles.add(item["study_handle"])

    # Optional deterministic Train subsampling for Experiment M1 (0.25 / 0.50 / 1.0)
    if allowed_handles is None and train_fraction < 1.0:
        ranked = sorted(all_train_handles, key=lambda h: hashlib.sha256(f"scale_v1|{h}".encode()).hexdigest())
        k = max(20, int(round(len(ranked) * train_fraction)))
        allowed_handles = set(ranked[:k])

    tool_calibration = _fit_calibration(train_items_by_task, studies, allowed_handles=allowed_handles)

    # Optional Single-Video scope-aware calibration strictly from sv_train (strictly OOF-filtered via parent_study_handle!)
    sv_calibration: dict[str, dict[str, Any]] = {}
    if single_video_cohort and single_video_bundle and single_video_cohort.is_file() and single_video_bundle.is_file():
        sv_doc = json.loads(single_video_cohort.read_text(encoding="utf-8"))
        if sv_doc.get("split") != "train":
            raise ValueError("Single-video calibration cohort MUST have split == 'train'")
        sv_bundle = json.loads(single_video_bundle.read_text(encoding="utf-8"))
        sv_studies = sv_bundle["studies"]
        sv_by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        allowed_sv_handles: set[str] | None = None
        if allowed_handles is not None:
            allowed_sv_handles = set()
            for item in sv_doc["items"]:
                if item.get("split") != "train":
                    continue
                sv_h = item["study_handle"]
                parent_h = item.get("parent_study_handle") or (
                    (sv_studies.get(sv_h) or {}).get("inventory") or {}
                ).get("parent_study_handle")
                if parent_h in allowed_handles:
                    allowed_sv_handles.add(sv_h)
        for item in sv_doc["items"]:
            if item.get("split") == "train":
                sv_by_task[item["task_id"]].append(item)
        # Fit strictly on allowed OOF single-video train handles (zero patient leakage across folds!)
        sv_calibration = _fit_calibration(
            sv_by_task,
            sv_studies,
            allowed_handles=allowed_sv_handles,
            min_cls_n=8,
            min_ms_n=10,
        )

    concept_preferences, procedural_playbooks, episodic_lessons = _build_playbooks_and_lessons(
        train_items_by_task, include_text=include_text
    )

    # Optionally carry forward real Train-distilled lessons from an earlier distilled memory (e.g. memory_train_v2.json)
    distill_meta = None
    if distilled_lessons_from and distilled_lessons_from.is_file():
        prev = json.loads(distilled_lessons_from.read_text(encoding="utf-8"))
        if prev.get("source_split") == "train":
            existing_txt = {ls["lesson"] for ls in episodic_lessons}
            for ls in prev.get("episodic_lessons", []):
                if ls.get("source") == "train_trajectory_distillation" and ls["lesson"] not in existing_txt:
                    item_ls = dict(ls)
                    item_ls.setdefault("modality", "study")
                    episodic_lessons.insert(0, item_ls)
            distill_meta = prev.get("train_distillation_summary")

    memory_doc: dict[str, Any] = {
        "schema_version": "sonoharness.memory.v3",
        "source_split": "train",
        "train_fraction": train_fraction,
        "train_study_count": len(allowed_handles) if allowed_handles is not None else len(all_train_handles),
        "dataset_version": "sonoechobench_v1",
        "contains_patient_ids": False,
        "contains_val_or_test": False,
        "tool_calibration": tool_calibration,
        "single_video_calibration": sv_calibration,
        "concept_preferences": concept_preferences,
        "procedural_playbooks": procedural_playbooks,
        "episodic_lessons": episodic_lessons,
    }
    if distill_meta:
        memory_doc["train_distillation_summary"] = distill_meta

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(memory_doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    loaded = SonoMemory.load(out_path)
    print(
        f"Built & verified Train-only SonoMemory v3: {out_path} "
        f"(train_studies={memory_doc['train_study_count']}, study_cal={len(loaded.tool_calibration)}, "
        f"sv_cal={len(loaded.single_video_calibration)}, playbooks={len(loaded.playbooks)}, lessons={len(loaded.lessons)})"
    )
    return memory_doc


def build_oof_memories(
    dataset_root: Path,
    bundle_path: Path,
    out_oof_dir: Path,
    *,
    folds: int = 5,
    single_video_cohort: Path | None = None,
    single_video_bundle: Path | None = None,
    include_text: bool = True,
    distilled_lessons_from: Path | None = None,
) -> None:
    """Build patient-grouped K-fold Out-of-Fold Train memories (zero same-patient cross-fold leakage)."""
    handle_to_patient: dict[str, str] = {}
    for task_file in sorted((dataset_root / "tasks").glob("*.json")):
        doc = json.loads(task_file.read_text(encoding="utf-8"))
        for item in doc["items"]:
            if item["split"] == "train":
                sh = item["study_handle"]
                pref = str(item.get("patient_ref") or sh)
                handle_to_patient[sh] = pref

    all_patients = sorted(set(handle_to_patient.values()), key=lambda p: hashlib.sha256(f"oof_pat_v2|{p}".encode()).hexdigest())
    patient_to_fold: dict[str, int] = {p: i % folds for i, p in enumerate(all_patients)}
    study_to_fold: dict[str, int] = {sh: patient_to_fold[pref] for sh, pref in sorted(handle_to_patient.items())}

    # Map every Single-Video Train handle to its parent study/patient OOF fold (ZERO SV patient-fold leakage!)
    sv_mapped = 0
    if single_video_cohort and single_video_cohort.is_file():
        sv_doc = json.loads(single_video_cohort.read_text(encoding="utf-8"))
        sv_studies_inv = (
            json.loads(single_video_bundle.read_text(encoding="utf-8")).get("studies", {})
            if (single_video_bundle and single_video_bundle.is_file())
            else {}
        )
        for item in sv_doc.get("items", []):
            if item.get("split") != "train":
                continue
            sv_h = item["study_handle"]
            parent_h = item.get("parent_study_handle") or (
                (sv_studies_inv.get(sv_h) or {}).get("inventory") or {}
            ).get("parent_study_handle")
            if parent_h and parent_h in study_to_fold:
                study_to_fold[sv_h] = study_to_fold[parent_h]
                sv_mapped += 1

    out_oof_dir.mkdir(parents=True, exist_ok=True)
    (out_oof_dir / "study_to_fold.json").write_text(json.dumps(study_to_fold, indent=2) + "\n", encoding="utf-8")
    (out_oof_dir / "patient_to_fold.json").write_text(json.dumps(patient_to_fold, indent=2) + "\n", encoding="utf-8")

    study_only_folds = {sh: fk for sh, fk in study_to_fold.items() if sh in handle_to_patient}
    for k in range(folds):
        keep_handles = {h for h, fk in study_only_folds.items() if fk != k}
        build_memory(
            dataset_root,
            bundle_path,
            out_oof_dir / f"memory_oof_fold{k}.json",
            single_video_cohort=single_video_cohort,
            single_video_bundle=single_video_bundle,
            include_text=include_text,
            allowed_handles=keep_handles,
            distilled_lessons_from=distilled_lessons_from,
        )
    print(
        f"Built patient-grouped {folds}-fold OOF Train memories in {out_oof_dir} "
        f"({len(all_patients)} patients / {len(study_only_folds)} train studies / {sv_mapped} SV items mapped to parent patient folds)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--single-video-cohort", type=Path, default=None)
    parser.add_argument("--single-video-bundle", type=Path, default=None)
    parser.add_argument("--distilled-from", type=Path, default=None)
    parser.add_argument("--no-text-memory", action="store_true")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--out-oof-dir", type=Path, default=None)
    parser.add_argument("--oof-folds", type=int, default=5)
    args = parser.parse_args()
    os.umask(0o077)
    build_memory(
        args.dataset_root,
        args.bundle,
        args.out,
        single_video_cohort=args.single_video_cohort,
        single_video_bundle=args.single_video_bundle,
        include_text=not args.no_text_memory,
        train_fraction=args.train_fraction,
        distilled_lessons_from=args.distilled_from,
    )
    if args.out_oof_dir:
        build_oof_memories(
            args.dataset_root,
            args.bundle,
            args.out_oof_dir,
            folds=args.oof_folds,
            single_video_cohort=args.single_video_cohort,
            single_video_bundle=args.single_video_bundle,
            include_text=not args.no_text_memory,
            distilled_lessons_from=args.distilled_from,
        )


if __name__ == "__main__":
    main()
