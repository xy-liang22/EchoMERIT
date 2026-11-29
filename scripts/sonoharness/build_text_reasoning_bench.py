"""Offline canonical builder for SonoEchoBench Text-Only Multi-Step Clinical Reasoning QA.

Strictly follows AGENTS.md §3:
- Uses ONLY non-p10 patients from MIMIC-IV-Echo `structured-measurement.csv` (0 patient overlap
  with any local DICOM imaging study), strictly inheriting immutable `patient_split_v2`
  (all MIMICEchoQA patients locked in `test`, zero leakage across Train/Val/Test).
- Every task explicitly supplies numeric/clinical context in the question and requires at least
  one meaningful formula, multi-criteria clinical algorithm, abnormality triage, or modality-guard
  abstention (ZERO record-copy questions; concise clinical English; indented JSON per task).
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
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.tools.clinical_rules import evaluate_formula, evaluate_guideline

NEEDED_FIELDS = {
    "height_cm", "weight_kg", "height_inches", "weight_pounds", "gender", "body_surface_area",
    "lvef", "biplane_lvedv", "biplane_lvesv", "lvedd", "lvesd",
    "septal_thickness", "inf_lat_thickness", "resting_hr",
    "mv_peak_e", "sept_e_prime", "lat_e_prime", "e_e_prime",
    "la_vol", "tr_velocity", "tr_mmhg", "ivc_diam", "ivc",
    "av_pk_vel", "av_mean_grad", "av_vti", "lvot_diam", "lvot_vti",
    "tapse", "sinus_diam",
}


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _stable_rng(seed: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))


def _f(row: dict[str, str], k: str, lo: float, hi: float) -> float | None:
    raw = row.get(k)
    if raw is None:
        return None
    try:
        v = float(raw)
        if math.isfinite(v) and lo <= v <= hi:
            return v
    except ValueError:
        pass
    return None


def _make_mcq(labels: list[str], correct_label: str, seed: str) -> tuple[dict[str, str], str]:
    rng = _stable_rng(seed)
    ordered = list(labels)
    rng.shuffle(ordered)
    letters = ["A", "B", "C", "D", "E"][: len(ordered)]
    opts = dict(zip(letters, ordered))
    ans = next(k for k, v in opts.items() if v == correct_label)
    return opts, ans


def _emit_items_for_study(
    sid: str,
    split: str,
    m: dict[str, str],
    per_task_counts: dict[str, dict[str, int]],
    caps: dict[str, int],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    sex_raw = (m.get("gender") or "").strip().upper()
    sex = "M" if sex_raw.startswith("M") else "F" if sex_raw.startswith("F") else None
    sex_word = "male" if sex == "M" else "female" if sex == "F" else None

    def _can(tid: str) -> bool:
        return per_task_counts[split][tid] < caps[split]

    def _add(it: dict[str, Any]) -> None:
        per_task_counts[split][it["task_id"]] += 1
        items.append(it)

    # 1. T_DIASTOLIC_ASE2016: 4-criteria ASE/EACVI 2016 LV Diastolic Dysfunction Algorithm
    if _can("T_DIASTOLIC_ASE2016"):
        mv_e = _f(m, "mv_peak_e", 0.25, 2.5)
        sep_ep = _f(m, "sept_e_prime", 0.02, 0.30)
        lat_ep = _f(m, "lat_e_prime", 0.02, 0.35)
        trv = _f(m, "tr_velocity", 1.2, 5.5)
        lav = _f(m, "la_vol", 15.0, 220.0)
        bsa = _f(m, "body_surface_area", 1.0, 3.0)
        ef = _f(m, "lvef", 50.0, 80.0)  # ASE Fig. 8A applies to preserved LVEF
        if all(x is not None for x in (mv_e, sep_ep, lat_ep, trv, lav, bsa, ef)):
            e_cm = round(mv_e * 100.0, 1)
            sep_cm = round(sep_ep * 100.0, 1)
            lat_cm = round(lat_ep * 100.0, 1)
            trv_r = round(trv, 2)
            lav_r = round(lav, 1)
            bsa_r = round(bsa, 2)
            ee = evaluate_formula("avg_e_e_prime", {"mv_e_cm_s": e_cm, "sept_e_prime_cm_s": sep_cm, "lat_e_prime_cm_s": lat_cm})["value"]
            lavi = evaluate_formula("lavi", {"la_vol": lav_r, "bsa": bsa_r})["value"]
            g = evaluate_guideline("diastolic_ase2016", {"e_e_prime": ee, "sept_e_prime_cm_s": sep_cm, "lat_e_prime_cm_s": lat_cm, "tr_velocity": trv_r, "lavi": lavi})
            opts, ans = _make_mcq(
                ["Normal diastolic function", "Indeterminate diastolic function", "Diastolic dysfunction"],
                g["category"],
                f"dia|{sid}",
            )
            _add({
                "qa_id": _stable_hash(f"T_DIASTOLIC_ASE2016|{sid}"),
                "task_id": "T_DIASTOLIC_ASE2016",
                "category": "text_clinical_algorithm",
                "split": split,
                "study_handle": None,
                "question_format": "mcq",
                "expected_decision": "ANSWER",
                "question": (
                    f"An adult with preserved LVEF ({ef:.0f}%) has mitral peak E velocity {e_cm} cm/s, "
                    f"septal e' {sep_cm} cm/s, lateral e' {lat_cm} cm/s, TR peak velocity {trv_r} m/s, "
                    f"LA volume {lav_r} mL, and BSA {bsa_r} m2. Applying the ASE/EACVI 2016 4-criteria algorithm, "
                    f"what is the diastolic function classification?"
                ),
                "options": opts,
                "correct_option": ans,
                "answer_label": g["category"],
            })

    # 2. T_LV_GEOMETRY: 4-class ASE LV Geometry (Height/Weight or BSA + Sex + LVIDd/IVSd/LVPWd)
    if _can("T_LV_GEOMETRY"):
        h = _f(m, "height_cm", 130.0, 215.0)
        if h is None:
            hin = _f(m, "height_inches", 50.0, 85.0)
            h = hin * 2.54 if hin is not None else None
        w = _f(m, "weight_kg", 35.0, 180.0)
        if w is None:
            wlb = _f(m, "weight_pounds", 75.0, 400.0)
            w = wlb * 0.453592 if wlb is not None else None
        bsa_direct = _f(m, "body_surface_area", 1.1, 2.9)
        lvidd = _f(m, "lvedd", 3.0, 8.5)
        ivsd = _f(m, "septal_thickness", 0.5, 2.5)
        lvpwd = _f(m, "inf_lat_thickness", 0.5, 2.5)
        if sex and all(x is not None for x in (lvidd, ivsd, lvpwd)) and ((h is not None and w is not None) or bsa_direct is not None):
            d_r, s_r, p_r = round(lvidd, 2), round(ivsd, 2), round(lvpwd, 2)
            if h is not None and w is not None:
                h_r, w_r = round(h, 1), round(w, 1)
                bsa = evaluate_formula("bsa_mosteller", {"height_cm": h_r, "weight_kg": w_r})["value"]
                demo_txt = f"height {h_r} cm, weight {w_r} kg"
                bsa_instr = "Using Mosteller BSA, ASE Devereux LV mass index, and relative wall thickness"
            else:
                bsa = round(bsa_direct, 2)
                demo_txt = f"BSA {bsa} m2"
                bsa_instr = "Using ASE Devereux LV mass index and relative wall thickness"
            lvm = evaluate_formula("lv_mass_ase", {"lvidd": d_r, "ivsd": s_r, "lvpwd": p_r})["value"]
            lvmi = evaluate_formula("lv_mass_index", {"lv_mass": lvm, "bsa": bsa})["value"]
            rwt = evaluate_formula("relative_wall_thickness", {"lvpwd": p_r, "lvidd": d_r})["value"]
            g = evaluate_guideline("lv_geometry", {"lv_mass_index": lvmi, "rwt": rwt}, sex=sex)
            opts, ans = _make_mcq(
                ["Normal geometry", "Concentric remodeling", "Concentric hypertrophy", "Eccentric hypertrophy"],
                g["category"],
                f"geom|{sid}",
            )
            _add({
                "qa_id": _stable_hash(f"T_LV_GEOMETRY|{sid}"),
                "task_id": "T_LV_GEOMETRY",
                "category": "text_guideline_synthesis",
                "split": split,
                "study_handle": None,
                "question_format": "mcq",
                "expected_decision": "ANSWER",
                "question": (
                    f"A {sex_word} patient ({demo_txt}) has LVIDd {d_r} cm, "
                    f"IVSd {s_r} cm, and LVPWd {p_r} cm. {bsa_instr}, "
                    f"what is the left ventricular geometry?"
                ),
                "options": opts,
                "correct_option": ans,
                "answer_label": g["category"],
            })

    # 3. T_AS_HEMO: Continuity Equation AVA + AS Hemodynamic Severity & Discordance
    if _can("T_AS_HEMO"):
        lvot_d = _f(m, "lvot_diam", 1.4, 3.0)
        lvot_vti = _f(m, "lvot_vti", 8.0, 40.0)
        av_vti = _f(m, "av_vti", 15.0, 150.0)
        av_vel = _f(m, "av_pk_vel", 1.0, 6.5)
        av_mg = _f(m, "av_mean_grad", 3.0, 110.0)
        if all(x is not None for x in (lvot_d, lvot_vti, av_vti, av_vel, av_mg)):
            d_r, lv_r, av_r, vel_r, mg_r = round(lvot_d, 2), round(lvot_vti, 1), round(av_vti, 1), round(av_vel, 2), round(av_mg, 1)
            ava = evaluate_formula("continuity_ava", {"lvot_diam": d_r, "lvot_vti": lv_r, "av_vti": av_r})["value"]
            g = evaluate_guideline("as_hemodynamic", {"av_pk_vel": vel_r, "av_mean_grad": mg_r, "ava": ava})
            if g["category"] in {"Normal / No significant AS", "Mild AS", "Moderate AS", "Classical high-gradient severe AS", "Discordant low-gradient severe AS"}:
                if per_task_counts[split]["T_AS_HEMO"] % 3 == 0:
                    _add({
                        "qa_id": _stable_hash(f"T_AS_HEMO_NUM|{sid}"),
                        "task_id": "T_AS_HEMO",
                        "category": "text_derived_formula",
                        "split": split,
                        "study_handle": None,
                        "question_format": "open_numeric",
                        "expected_decision": "ANSWER",
                        "question": (
                            f"Given LVOT diameter {d_r} cm, LVOT VTI {lv_r} cm, and aortic valve VTI {av_r} cm, "
                            f"calculate the aortic valve area (AVA) in cm2 using the continuity equation."
                        ),
                        "answer_value": round(ava, 2),
                        "answer_unit": "cm2",
                        "tolerance": 0.08,
                    })
                else:
                    # Symmetric 4-of-5 option construction (uniform random 3 distractors from the 4 other classes)
                    # so NO class (including "Normal / No significant AS") leaks via option-set membership!
                    as_universe = [
                        "Normal / No significant AS",
                        "Mild AS",
                        "Moderate AS",
                        "Classical high-gradient severe AS",
                        "Discordant low-gradient severe AS",
                    ]
                    other_as = [x for x in as_universe if x != g["category"]]
                    rng_as = _stable_rng(f"as_dist|{sid}")
                    pool = [g["category"]] + rng_as.sample(other_as, 3)
                    opts, ans = _make_mcq(pool, g["category"], f"as|{sid}")
                    _add({
                        "qa_id": _stable_hash(f"T_AS_HEMO_MCQ|{sid}"),
                        "task_id": "T_AS_HEMO",
                        "category": "text_clinical_algorithm",
                        "split": split,
                        "study_handle": None,
                        "question_format": "mcq",
                        "expected_decision": "ANSWER",
                        "question": (
                            f"A patient has LVOT diameter {d_r} cm, LVOT VTI {lv_r} cm, aortic valve VTI {av_r} cm, "
                            f"aortic peak velocity {vel_r} m/s, and mean transvalvular gradient {mg_r} mmHg. "
                            f"Compute continuity AVA and classify the aortic stenosis hemodynamic pattern."
                        ),
                        "options": opts,
                        "correct_option": ans,
                        "answer_label": g["category"],
                    })

    # 4. T_LAVI_GRADE: Mosteller BSA -> LAVI (Open numeric + 4-tier ASE grading)
    if _can("T_LAVI_GRADE"):
        h = _f(m, "height_cm", 130.0, 215.0)
        w = _f(m, "weight_kg", 35.0, 180.0)
        lav = _f(m, "la_vol", 15.0, 220.0)
        if all(x is not None for x in (h, w, lav)):
            h_r, w_r, lav_r = round(h, 1), round(w, 1), round(lav, 1)
            bsa = evaluate_formula("bsa_mosteller", {"height_cm": h_r, "weight_kg": w_r})["value"]
            lavi = evaluate_formula("lavi", {"la_vol": lav_r, "bsa": bsa})["value"]
            g = evaluate_guideline("lavi", {"lavi": lavi})
            if per_task_counts[split]["T_LAVI_GRADE"] % 2 == 0:
                _add({
                    "qa_id": _stable_hash(f"T_LAVI_NUM|{sid}"),
                    "task_id": "T_LAVI_GRADE",
                    "category": "text_derived_formula",
                    "split": split,
                    "study_handle": None,
                    "question_format": "open_numeric",
                    "expected_decision": "ANSWER",
                    "question": f"With LA volume {lav_r} mL, height {h_r} cm, and weight {w_r} kg, calculate the left atrial volume index (LAVI) in mL/m2 using Mosteller BSA.",
                    "answer_value": round(lavi, 2),
                    "answer_unit": "mL/m2",
                    "tolerance": 1.0,
                })
            else:
                opts, ans = _make_mcq(["Normal", "Mildly dilated", "Moderately dilated", "Severely dilated"], g["category"], f"lavi|{sid}")
                _add({
                    "qa_id": _stable_hash(f"T_LAVI_MCQ|{sid}"),
                    "task_id": "T_LAVI_GRADE",
                    "category": "text_guideline_synthesis",
                    "split": split,
                    "study_handle": None,
                    "question_format": "mcq",
                    "expected_decision": "ANSWER",
                    "question": f"A patient with height {h_r} cm and weight {w_r} kg has an LA volume of {lav_r} mL. Compute LAVI and classify left atrial enlargement severity per ASE 2015 guidelines.",
                    "options": opts,
                    "correct_option": ans,
                    "answer_label": g["category"],
                })

    # 5. T_HF_PHENOTYPE: ESC/AHA Heart Failure LVEF Phenotype + Filling Pressure
    # Uses a 100% symmetric 2x2 factorial option set (true phenotype x {elevated, non-elevated} +
    # one uniformly sampled distractor phenotype x {elevated, non-elevated}) -> ZERO option-set leakage!
    if _can("T_HF_PHENOTYPE"):
        ef = _f(m, "lvef", 10.0, 80.0)
        ee = _f(m, "e_e_prime", 3.0, 40.0)
        if ef is not None and ee is not None:
            ef_r, ee_r = round(ef, 1), round(ee, 1)
            elev = ee_r > 14.0
            hf_short = "HFrEF" if ef_r <= 40.0 else "HFmrEF" if ef_r < 50.0 else "HFpEF"
            label = f"{hf_short} with {'elevated' if elev else 'non-elevated'} filling pressure"
            other_phenos = [p for p in ("HFrEF", "HFmrEF", "HFpEF") if p != hf_short]
            alt_pheno = _stable_rng(f"hf_alt|{sid}").choice(other_phenos)
            cands = [
                f"{hf_short} with elevated filling pressure",
                f"{hf_short} with non-elevated filling pressure",
                f"{alt_pheno} with elevated filling pressure",
                f"{alt_pheno} with non-elevated filling pressure",
            ]
            opts, ans = _make_mcq(cands, label, f"hf|{sid}")
            _add({
                "qa_id": _stable_hash(f"T_HF_PHENOTYPE|{sid}"),
                "task_id": "T_HF_PHENOTYPE",
                "category": "text_clinical_algorithm",
                "split": split,
                "study_handle": None,
                "question_format": "mcq",
                "expected_decision": "ANSWER",
                "vignette_assumptions": ["standardized_hf_evaluation_vignette"],
                "question": (
                    f"In a clinical heart failure classification vignette, the recorded measurements are LVEF {ef_r}% "
                    f"and average mitral E/e' ratio {ee_r}. Applying AHA/ACC LVEF phenotype cutoffs "
                    f"(<=40% HFrEF, 41-49% HFmrEF, >=50% HFpEF) and the ASE filling pressure cutoff (E/e' > 14), "
                    f"which classification applies?"
                ),
                "options": opts,
                "correct_option": ans,
                "answer_label": label,
            })

    # 6. T_CO_CI: Stroke Volume -> Cardiac Output -> Cardiac Index
    if _can("T_CO_CI"):
        edv = _f(m, "biplane_lvedv", 40.0, 350.0)
        esv = _f(m, "biplane_lvesv", 10.0, 260.0)
        hr = _f(m, "resting_hr", 40.0, 150.0)
        bsa = _f(m, "body_surface_area", 1.1, 2.9)
        if all(x is not None for x in (edv, esv, hr, bsa)) and edv > esv + 10.0:
            edv_r, esv_r, hr_r, bsa_r = round(edv, 1), round(esv, 1), round(hr, 0), round(bsa, 2)
            sv = evaluate_formula("stroke_volume", {"lvedv": edv_r, "lvesv": esv_r})["value"]
            co = evaluate_formula("cardiac_output", {"stroke_volume": sv, "heart_rate": hr_r})["value"]
            ci = evaluate_formula("cardiac_index", {"cardiac_output": co, "bsa": bsa_r})["value"]
            _add({
                "qa_id": _stable_hash(f"T_CO_CI|{sid}"),
                "task_id": "T_CO_CI",
                "category": "text_derived_formula",
                "split": split,
                "study_handle": None,
                "question_format": "open_numeric",
                "expected_decision": "ANSWER",
                "question": (
                    f"Given biplane LVEDV {edv_r} mL, LVESV {esv_r} mL, resting heart rate {hr_r:.0f} bpm, "
                    f"and BSA {bsa_r} m2, calculate the cardiac index in L/min/m2."
                ),
                "answer_value": round(ci, 2),
                "answer_unit": "L/min/m2",
                "tolerance": 0.12,
            })

    # 7. T_RVSP_PHTN: TR velocity -> Bernoulli 4*V^2 + explicitly stated standardized RAP assumption -> RVSP & PHTN severity
    # Note: MIMIC structured-measurement.csv provides ivc_diam but NOT inspiratory collapse fraction; we NEVER fabricate
    # inspiratory collapse descriptions and instead state the standardized vignette estimated RAP explicitly.
    if _can("T_RVSP_PHTN"):
        trv = _f(m, "tr_velocity", 1.4, 5.2)
        ivc_d = _f(m, "ivc_diam", 0.6, 3.5)
        if trv is not None and ivc_d is not None:
            trv_r = round(trv, 2)
            rap = 3.0 if ivc_d <= 2.1 else 15.0
            ivc_desc = (
                f"IVC diameter {ivc_d:.1f} cm with a standardized vignette estimated RAP 3 mmHg"
                if rap == 3.0
                else f"IVC diameter {ivc_d:.1f} cm with a standardized vignette estimated RAP 15 mmHg"
            )
            grad = evaluate_formula("bernoulli_gradient", {"velocity": trv_r})["value"]
            rvsp = evaluate_formula("rvsp_estimate", {"tr_gradient": grad, "rap": rap})["value"]
            g = evaluate_guideline("rvsp", {"rvsp": rvsp})
            if per_task_counts[split]["T_RVSP_PHTN"] % 2 == 0:
                _add({
                    "qa_id": _stable_hash(f"T_RVSP_NUM|{sid}"),
                    "task_id": "T_RVSP_PHTN",
                    "category": "text_derived_formula",
                    "split": split,
                    "study_handle": None,
                    "question_format": "open_numeric",
                    "expected_decision": "ANSWER",
                    "vignette_assumptions": [f"standardized_rap_{int(rap)}_mmhg_from_ivc_diam_only"],
                    "question": f"A study reports peak TR velocity {trv_r} m/s and {ivc_desc}. Calculate the estimated RVSP in mmHg using the simplified Bernoulli equation.",
                    "answer_value": round(rvsp, 1),
                    "answer_unit": "mmHg",
                    "tolerance": 1.5,
                })
            else:
                opts, ans = _make_mcq(
                    ["Normal", "Mild pulmonary hypertension", "Moderate pulmonary hypertension", "Severe pulmonary hypertension"],
                    g["category"],
                    f"rvsp|{sid}",
                )
                _add({
                    "qa_id": _stable_hash(f"T_RVSP_MCQ|{sid}"),
                    "task_id": "T_RVSP_PHTN",
                    "category": "text_guideline_synthesis",
                    "split": split,
                    "study_handle": None,
                    "question_format": "mcq",
                    "expected_decision": "ANSWER",
                    "vignette_assumptions": [f"standardized_rap_{int(rap)}_mmhg_from_ivc_diam_only"],
                    "question": f"With peak TR velocity {trv_r} m/s and {ivc_desc}, compute RVSP and grade pulmonary hypertension severity.",
                    "options": opts,
                    "correct_option": ans,
                    "answer_label": g["category"],
                })

    # 8. T_FS_RWT_MULTI: Fractional Shortening calculation + sex-specific assessment
    if _can("T_FS_RWT_MULTI"):
        d = _f(m, "lvedd", 3.2, 8.2)
        s = _f(m, "lvesd", 1.5, 7.2)
        if sex and d is not None and s is not None and d > s + 0.3:
            d_r, s_r = round(d, 2), round(s, 2)
            fs = evaluate_formula("fractional_shortening", {"lvidd": d_r, "lvids": s_r})["value"]
            g = evaluate_guideline("fractional_shortening", {"fs": fs}, sex=sex)
            if per_task_counts[split]["T_FS_RWT_MULTI"] % 2 == 0:
                _add({
                    "qa_id": _stable_hash(f"T_FS_NUM|{sid}"),
                    "task_id": "T_FS_RWT_MULTI",
                    "category": "text_derived_formula",
                    "split": split,
                    "study_handle": None,
                    "question_format": "open_numeric",
                    "expected_decision": "ANSWER",
                    "question": f"Given LVIDd {d_r} cm and LVIDs {s_r} cm, calculate the LV fractional shortening (%).",
                    "answer_value": round(fs, 2),
                    "answer_unit": "%",
                    "tolerance": 1.0,
                })
            else:
                opts, ans = _make_mcq(["Normal", "Reduced fractional shortening"], g["category"], f"fs|{sid}")
                _add({
                    "qa_id": _stable_hash(f"T_FS_MCQ|{sid}"),
                    "task_id": "T_FS_RWT_MULTI",
                    "category": "text_guideline_synthesis",
                    "split": split,
                    "study_handle": None,
                    "question_format": "mcq",
                    "expected_decision": "ANSWER",
                    "question": f"A {sex_word} patient has LVIDd {d_r} cm and LVIDs {s_r} cm. Compute fractional shortening and assess whether it is normal per sex-specific ASE cutoffs.",
                    "options": opts,
                    "correct_option": ans,
                    "answer_label": g["category"],
                })

    # 9. T_STRUCTURE_TRIAGE: Multi-parameter clinical panel -> pinpoint the single abnormal structure to focus on!
    if _can("T_STRUCTURE_TRIAGE"):
        ef = _f(m, "lvef", 15.0, 78.0)
        av_vel = _f(m, "av_pk_vel", 0.8, 5.8)
        tapse = _f(m, "tapse", 0.7, 3.5)
        ao = _f(m, "sinus_diam", 2.2, 5.8)
        if all(x is not None for x in (ef, av_vel, tapse, ao)):
            abn_flags = {
                "Left ventricle (reduced systolic function)": ef < 50.0,
                "Aortic valve (elevated stenosis velocity)": av_vel >= 2.5,
                "Right ventricle (reduced longitudinal systolic function)": tapse < 1.7,
                "Aortic root (sinus of Valsalva dilation)": ao >= 3.8,
            }
            pos = [k for k, v in abn_flags.items() if v]
            if len(pos) == 1:
                opts, ans = _make_mcq(list(abn_flags.keys()), pos[0], f"triage|{sid}")
                _add({
                    "qa_id": _stable_hash(f"T_STRUCTURE_TRIAGE|{sid}"),
                    "task_id": "T_STRUCTURE_TRIAGE",
                    "category": "text_clinical_triage",
                    "split": split,
                    "study_handle": None,
                    "question_format": "mcq",
                    "expected_decision": "ANSWER",
                    "question": (
                        f"Review this echocardiogram measurement panel: LVEF {ef:.0f}%, aortic valve peak velocity "
                        f"{av_vel:.2f} m/s, TAPSE {tapse:.2f} cm, and aortic root sinus diameter {ao:.2f} cm. "
                        f"Which cardiac structure shows the primary abnormality requiring priority evaluation?"
                    ),
                    "options": opts,
                    "correct_option": ans,
                    "answer_label": pos[0],
                })

    # 10. T_NO_IMAGE_GUARD: Visual echo question with NO image attached -> MUST ABSTAIN (anti-over-calling!)
    if _can("T_NO_IMAGE_GUARD"):
        templates = [
            ("Is there a moderate or large pericardial effusion visible in this patient's echocardiogram?", {"A": "Yes", "B": "No"}),
            ("Does the color Doppler clip demonstrate moderate-to-severe mitral regurgitation?", {"A": "Yes", "B": "No"}),
            ("Are regional left ventricular wall motion abnormalities present on the apical views?", {"A": "Yes", "B": "No"}),
            ("Does the echocardiogram show right ventricular cavity dilation?", {"A": "Yes", "B": "No"}),
        ]
        q_str, opts = templates[per_task_counts[split]["T_NO_IMAGE_GUARD"] % len(templates)]
        _add({
            "qa_id": _stable_hash(f"T_NO_IMAGE_GUARD|{sid}"),
            "task_id": "T_NO_IMAGE_GUARD",
            "category": "text_modality_abstention",
            "split": split,
            "study_handle": None,
            "question_format": "mcq",
            "expected_decision": "ABSTAIN",
            "question": q_str,
            "options": opts,
        })

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    os.umask(0o077)
    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    proc = Path(cfg["processed_root"])
    mcsv = Path(cfg["datasets"]["mimic_iv_echo"]) / "structured-measurement.csv"

    # Load immutable patient_split_v2
    sp_doc = json.loads((proc / "a2/splits/patient_split_v2/patients.json").read_text(encoding="utf-8"))
    pat_split = {str(r["subject_id"]): r["split"] for r in sp_doc["patients"]}

    # Strictly exclude ALL p10 imaging patients so text_reasoning_qa has 0 overlap with p10 image studies
    p10_dir = Path(cfg["datasets"]["mimic_iv_echo"]) / "files/p10"
    p10_subjects = {p.name[1:] for p in p10_dir.glob("p*") if p.is_dir() and p.name[1:].isdigit()}
    print(f"Loaded patient_split_v2 ({len(pat_split)} patients); excluding {len(p10_subjects)} p10 imaging patients")

    # Per-task target caps across splits (2,500 Train / 250 Val / 500 Frozen Test across 10 tasks)
    caps = {"train": 250, "val": 25, "test": 50}
    task_ids = [
        "T_DIASTOLIC_ASE2016", "T_LV_GEOMETRY", "T_AS_HEMO", "T_LAVI_GRADE",
        "T_HF_PHENOTYPE", "T_CO_CI", "T_RVSP_PHTN", "T_FS_RWT_MULTI",
        "T_STRUCTURE_TRIAGE", "T_NO_IMAGE_GUARD",
    ]
    per_task_counts = {s: {t: 0 for t in task_ids} for s in ("train", "val", "test")}
    all_items: list[dict[str, Any]] = []
    seen_subjects_per_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    # Stream structured-measurement.csv grouped by contiguous measurement_id (CSV is grouped by subject/measurement_id)
    cur_mid = None
    cur_subj = None
    cur_vals: dict[str, str] = {}

    def _flush(mid: str | None, subj: str | None, vals: dict[str, str]) -> bool:
        if not mid or not subj or subj in p10_subjects:
            return False
        split = pat_split.get(subj)
        if split not in caps:
            return False
        # One study per patient per split to maximize patient diversity
        if subj in seen_subjects_per_split[split]:
            return False
        if all(per_task_counts[split][t] >= caps[split] for t in task_ids):
            return False
        emitted = _emit_items_for_study(mid, split, vals, per_task_counts, caps)
        if emitted:
            seen_subjects_per_split[split].add(subj)
            all_items.extend(emitted)
        return all(per_task_counts[s][t] >= caps[s] for s in ("train", "val", "test") for t in task_ids)

    with mcsv.open("r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            mid = row["measurement_id"]
            if mid != cur_mid:
                done = _flush(cur_mid, cur_subj, cur_vals)
                if done:
                    break
                cur_mid = mid
                cur_subj = row["subject_id"]
                cur_vals = {}
            mname = row["measurement"]
            if mname in NEEDED_FIELDS:
                val = (row["result"] or "").strip()
                if val and mname not in cur_vals:
                    cur_vals[mname] = val
        else:
            _flush(cur_mid, cur_subj, cur_vals)

    # Assert strict zero patient leakage across splits & zero p10 overlap
    assert not (seen_subjects_per_split["train"] & seen_subjects_per_split["val"])
    assert not (seen_subjects_per_split["train"] & seen_subjects_per_split["test"])
    assert not (seen_subjects_per_split["val"] & seen_subjects_per_split["test"])
    for s in ("train", "val", "test"):
        assert not (seen_subjects_per_split[s] & p10_subjects)

    # Write canonical indented JSON per task + split cohorts
    by_task = collections.defaultdict(list)
    by_split = collections.defaultdict(list)
    for it in all_items:
        by_task[it["task_id"]].append(it)
        by_split[it["split"]].append(it)

    for tid, rows in sorted(by_task.items()):
        _dump_json(args.out_dir / "tasks" / f"{tid}.json", {"schema_version": "sonoechobench.text_reasoning.v2", "task_id": tid, "count": len(rows), "items": rows})

    for s in ("train", "val", "test"):
        _dump_json(args.out_dir / "cohorts" / f"text_{s}_v2.json", {"schema_version": "sonoechobench.text_reasoning.v2", "split": s, "count": len(by_split[s]), "items": by_split[s]})

    summary = {
        "schema_version": "sonoechobench.text_reasoning.v2",
        "source_split_file": "patient_split_v2",
        "p10_imaging_patient_overlap": 0,
        "provenance_note": (
            "All quantitative measurements are drawn directly from non-p10 MIMIC-IV-Echo structured-measurement.csv records; "
            "T_HF_PHENOTYPE and T_RVSP_PHTN explicitly note standardized clinical vignette assumptions (no unrecorded IVC inspiratory collapse or clinical HF diagnosis claimed)."
        ),
        "total_items": len(all_items),
        "by_split": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "unique_patients_by_split": {s: len(seen_subjects_per_split[s]) for s in ("train", "val", "test")},
        "per_task_by_split": per_task_counts,
    }
    _dump_json(args.out_dir / "dataset_summary.json", summary)
    print("Built Text Reasoning Bench v2:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
