"""Patient-independent echocardiography tool capability catalog and discovery.

Defines:
- PANECHO_HEADS (40 study-level heads: 21 regression, 10 binary, 9 multiclass)
- ECHOPRIME_HEADS (21 retrieval/regression phenotypes)
- UNSUPPORTED_CONCEPTS (6 clinical gaps unsupported by all deployed experts)
- CROSS_CHECK_MAP (anatomically grounded secondary verification pairs)
- resolve_concept(), detect_unsupported_concepts(), lookup_capabilities()

Zero patient data, zero reference labels, zero split-specific thresholds.
"""

from __future__ import annotations

import re
from typing import Any

from .clinical_rules import FORMULAS, GUIDELINES

# For every PanEcho binary head, empirical Train verification confirms the scalar output is P(positive_class).
PANECHO_HEADS: dict[str, dict[str, Any]] = {
    "EF": {"type": "regression", "unit": "%", "aliases": ["lvef", "ejection_fraction", "ef"], "group": "lv_systolic"},
    "GLS": {"type": "regression", "unit": "%", "aliases": ["gls", "global_longitudinal_strain"], "group": "lv_systolic"},
    "LVEDV": {"type": "regression", "unit": "mL", "aliases": ["lvedv", "lv_edv", "end_diastolic_volume"], "group": "lv_size"},
    "LVESV": {"type": "regression", "unit": "mL", "aliases": ["lvesv", "lv_esv", "end_systolic_volume"], "group": "lv_size"},
    "LVSV": {"type": "regression", "unit": "mL", "aliases": ["lvsv", "lv_sv", "stroke_volume"], "group": "lv_size"},
    "IVSd": {"type": "regression", "unit": "cm", "aliases": ["ivsd", "septal_thickness", "septal_wall_thickness", "lv_septal_wall_thickness", "interventricular_septum", "ivs"], "group": "lv_wall"},
    "LVPWd": {"type": "regression", "unit": "cm", "aliases": ["lvpwd", "inf_lat_thickness", "posterior_wall_thickness", "pwt"], "group": "lv_wall"},
    "LVIDs": {"type": "regression", "unit": "cm", "aliases": ["lvids", "lvesd", "lv_esd"], "group": "lv_size"},
    "LVIDd": {"type": "regression", "unit": "cm", "aliases": ["lvidd", "lvedd", "lv_edd"], "group": "lv_size"},
    "LVOTDiam": {"type": "regression", "unit": "cm", "aliases": ["lvot_diam", "lvot_diameter"], "group": "lv_outflow"},
    "E|EAvg": {"type": "regression", "unit": "ratio", "aliases": ["e_e", "e_e_prime", "e_eprime", "e_eavg", "e_over_eprime", "ee_avg", "mitral_e_e"], "group": "lv_diastolic"},
    "RVSP": {"type": "regression", "unit": "mmHg", "aliases": ["rvsp", "pasp", "pulmonary_artery_pressure"], "group": "rv_pa"},
    "RVIDd": {"type": "regression", "unit": "cm", "aliases": ["rvidd", "rv_diam", "rv_diameter"], "group": "rv_size"},
    "TAPSE": {"type": "regression", "unit": "cm", "aliases": ["tapse"], "group": "rv_function"},
    "RVSVel": {"type": "regression", "unit": "cm/s", "aliases": ["rv_s_vel", "rvs_vel", "tricuspid_s_prime"], "group": "rv_function"},
    "LAIDs2D": {"type": "regression", "unit": "cm", "aliases": ["la_dimen", "la_diameter", "laids"], "group": "la_size"},
    "LAVol": {"type": "regression", "unit": "mL", "aliases": ["la_vol", "la_volume", "lavol"], "group": "la_size"},
    "RADimensionM-L(cm)": {"type": "regression", "unit": "cm", "aliases": ["ra_length", "ra_dimension", "ra_diam"], "group": "ra_size"},
    "AVPkVel(m|s)": {"type": "regression", "unit": "m/s", "aliases": ["avpkvel", "av_pk_vel", "av_pk_vel_m_s", "av_vmax", "aortic_peak_velocity"], "group": "av"},
    "TVPkGrad": {"type": "regression", "unit": "mmHg", "aliases": ["tr_mmhg", "tr_gradient", "tv_pk_grad"], "group": "tv"},
    "AORoot": {"type": "regression", "unit": "cm", "aliases": ["ao_root", "sinus_diam", "aortic_root", "aortic_sinus"], "group": "aorta"},
    # Binary classification heads (scalar output = P(positive_class))
    "pericardial-effusion": {
        "type": "binary", "positive_class": "Mild/Moderate/Severe", "negative_class": "None/Trace",
        "aliases": ["pericardial_effusion", "effusion"], "group": "pericardium",
    },
    "LVWallThickness-increased-any": {
        "type": "binary", "positive_class": "Increased (LVH)", "negative_class": "Normal",
        "aliases": ["lvh", "lv_wall_thickness", "lvh_any", "lv_hypertrophy"], "group": "lv_wall",
    },
    "LVWallThickness-increased-modsev": {
        "type": "binary", "positive_class": "Moderate/Severe LVH", "negative_class": "Normal/Mild",
        "aliases": ["lvh_modsev", "moderate_severe_lvh"], "group": "lv_wall",
    },
    "LVWallMotionAbnormalities": {
        "type": "binary", "positive_class": "Present", "negative_class": "None",
        "aliases": ["wma", "wall_motion", "lv_wall_motion", "regional_wall_motion"], "group": "lv_systolic",
    },
    "RVSystolicFunction": {
        "type": "binary", "positive_class": "Decreased", "negative_class": "Normal",
        "aliases": ["rv_function", "rv_systolic_function", "rv_dysfunction"], "group": "rv_function",
    },
    "RASize": {
        "type": "binary", "positive_class": "Dilated", "negative_class": "Normal",
        "aliases": ["ra_size", "ra_dilation", "right_atrium_size"], "group": "ra_size",
    },
    "AVStructure": {
        "type": "binary", "positive_class": "Bicuspid", "negative_class": "Normal (Tricuspid)",
        "aliases": ["av_structure", "bicuspid_av", "bicuspid"], "group": "av",
    },
    "LVOT20mmHg": {
        "type": "binary", "positive_class": "LVOT Gradient >= 20 mmHg", "negative_class": "No LVOT Obstruction",
        "aliases": ["lvot_obstruction", "lv_obstruction", "lvot_gradient"], "group": "lv_outflow",
    },
    "MVStenosis": {
        "type": "binary", "positive_class": "Present (Mild/Mod/Severe)", "negative_class": "None",
        "aliases": ["mitral_stenosis", "mv_stenosis", "ms"], "group": "mv",
    },
    "RAP-8-or-higher": {
        "type": "binary", "positive_class": "RAP >= 8 mmHg (Elevated)", "negative_class": "RAP < 8 mmHg (Normal)",
        "aliases": ["elevated_rap", "rap", "ivc_pressure"], "group": "ivc_rap",
    },
    # Multi-class classification heads (list of probabilities aligned to `classes`)
    "LVSize": {
        "type": "multiclass", "classes": ["Mildly Increased", "Moderately|Severely Increased", "Normal"],
        "normal_index": 2, "aliases": ["lv_size", "lv_dilation", "lv_chamber_size"], "group": "lv_size",
    },
    "LVSystolicFunction": {
        "type": "multiclass", "classes": ["Mildly Decreased", "Moderately|Severely Decreased", "Normal|Hyperdynamic"],
        "normal_index": 2, "aliases": ["lv_systolic_function", "lv_function"], "group": "lv_systolic",
    },
    "LVDiastolicFunction": {
        "type": "multiclass", "classes": ["Mild|Indeterminate", "Moderate|Severe", "Normal"],
        "normal_index": 2, "aliases": ["lv_diastolic_function", "diastolic_function", "diastolic_dysfunction"], "group": "lv_diastolic",
    },
    "RVSize": {
        "type": "multiclass", "classes": ["Mildly Increased", "Moderately|Severely Increased", "Normal"],
        "normal_index": 2, "aliases": ["rv_size", "rv_dilation", "rv_chamber_size"], "group": "rv_size",
    },
    "LASize": {
        "type": "multiclass", "classes": ["Mildly Dilated", "Moderately|Severely Dilated", "Normal"],
        "normal_index": 2, "aliases": ["la_size", "la_dilation", "left_atrium_size"], "group": "la_size",
    },
    "AVStenosis": {
        "type": "multiclass", "classes": ["Mild|Moderate", "None", "Severe"],
        "normal_index": 1, "aliases": ["aortic_stenosis", "av_stenosis", "as"], "group": "av",
    },
    "AVRegurg": {
        "type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"],
        "normal_index": 2, "aliases": ["aortic_regurg", "aortic_regurgitation", "ar"], "group": "av",
    },
    "MVRegurgitation": {
        "type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"],
        "normal_index": 2, "aliases": ["mitral_regurg", "mitral_regurgitation", "mr"], "group": "mv",
    },
    "TVRegurgitation": {
        "type": "multiclass", "classes": ["Mild", "Moderate|Severe", "None|Trace"],
        "normal_index": 2, "aliases": ["tricuspid_regurg", "tricuspid_regurgitation", "tr"], "group": "tv",
    },
}

ECHOPRIME_HEADS: dict[str, dict[str, Any]] = {
    "ejection_fraction": {"type": "regression", "unit": "%", "aliases": ["lvef", "ef", "ejection_fraction"], "group": "lv_systolic"},
    "pulmonary_artery_pressure_continuous": {"type": "regression", "unit": "mmHg", "aliases": ["rvsp", "pasp", "pa_pressure"], "group": "rv_pa"},
    "rv_systolic_function_depressed": {"type": "retrieval_score", "aliases": ["rv_function", "rv_dysfunction"], "group": "rv_function"},
    "right_ventricle_dilation": {"type": "retrieval_score", "aliases": ["rv_size", "rv_dilation"], "group": "rv_size"},
    "left_atrium_dilation": {"type": "retrieval_score", "aliases": ["la_size", "la_dilation"], "group": "la_size"},
    "right_atrium_dilation": {"type": "retrieval_score", "aliases": ["ra_size", "ra_dilation"], "group": "ra_size"},
    "mitral_annular_calcification": {"type": "retrieval_score", "aliases": ["mac", "mitral_annular_calcification"], "group": "mv"},
    "mitral_stenosis": {"type": "retrieval_score", "aliases": ["mitral_stenosis", "ms"], "group": "mv"},
    "mitral_regurgitation": {"type": "retrieval_score", "aliases": ["mitral_regurg", "mr"], "group": "mv"},
    "aortic_stenosis": {"type": "retrieval_score", "aliases": ["aortic_stenosis", "as"], "group": "av"},
    "aortic_regurgitation": {"type": "retrieval_score", "aliases": ["aortic_regurg", "ar"], "group": "av"},
    "bicuspid_aov_morphology": {"type": "retrieval_score", "aliases": ["bicuspid_av", "av_structure"], "group": "av"},
    "tricuspid_stenosis": {"type": "retrieval_score", "aliases": ["tricuspid_stenosis", "ts"], "group": "tv"},
    "tricuspid_valve_regurgitation": {"type": "retrieval_score", "aliases": ["tricuspid_regurg", "tr"], "group": "tv"},
    "pericardial_effusion": {"type": "retrieval_score", "aliases": ["pericardial_effusion", "effusion"], "group": "pericardium"},
    "aortic_root_dilation": {"type": "retrieval_score", "aliases": ["aortic_root_dilation", "aortic_sinus"], "group": "aorta"},
    "dilated_ivc": {"type": "retrieval_score", "aliases": ["dilated_ivc", "ivc", "ivc_dilation"], "group": "ivc_rap"},
    "impella": {"type": "retrieval_score", "aliases": ["impella"], "group": "device"},
    "pacemaker": {"type": "retrieval_score", "aliases": ["pacemaker", "pacing_lead"], "group": "device"},
    "mitraclip": {"type": "retrieval_score", "aliases": ["mitraclip"], "group": "device"},
    "tavr": {"type": "retrieval_score", "aliases": ["tavr", "aortic_valve_prosthesis"], "group": "device"},
}

# Concepts explicitly NOT supported by any deployed echo model (matches MIMICEchoQA's 8.7% uncovered gap).
UNSUPPORTED_CONCEPTS: dict[str, dict[str, Any]] = {
    "asd_pfo": {
        "name": "Atrial Septal Defect / Patent Foramen Ovale (ASD/PFO)",
        "patterns": [r"\batrial septal defect\b", r"\basd\b", r"\bpatent foramen ovale\b", r"\bpfo\b", r"\binteratrial septum\b", r"\bseptal aneurysm\b"],
        "reason": "No deployed vision expert covers atrial septal defects or interatrial shunt detection.",
    },
    "mvp": {
        "name": "Mitral Valve Prolapse (MVP)",
        "patterns": [r"\bmitral valve prolapse\b", r"\bmvp\b", r"\bprolapse of the mitral\b", r"\bmyxomatous mitral\b"],
        "reason": "No deployed vision expert covers mitral valve prolapse morphology.",
    },
    "pulmonic_valve": {
        "name": "Pulmonic Valve Disease / Leaflets",
        "patterns": [r"\bpulmonic valve\b", r"\bpulmonary valve\b", r"\bpulmonic regurgitation\b", r"\bpulmonary regurgitation\b", r"\bpulmonic stenosis\b"],
        "reason": "No deployed vision expert covers pulmonic valve morphology, stenosis, or regurgitation.",
    },
    "mass_thrombus": {
        "name": "Intracardiac Mass or Thrombus",
        "patterns": [r"\bthrombus\b", r"\bthrombi\b", r"\bintracardiac mass\b", r"\bcardiac mass\b", r"\bmasses or thrombi\b", r"\bvegetation\b"],
        "reason": "No deployed vision expert detects intracardiac masses, thrombi, or vegetations.",
    },
    "aortic_coarctation": {
        "name": "Aortic Coarctation",
        "patterns": [r"\bcoarctation\b"],
        "reason": "No deployed vision expert detects aortic arch coarctation.",
    },
    "paravalvular_leak": {
        "name": "Paravalvular Leak",
        "patterns": [r"\bparavalvular leak\b", r"\bperivalvular leak\b"],
        "reason": "No deployed vision expert detects prosthetic paravalvular leak.",
    },
}

# Anatomically grounded cross-check map for the Verification Harness (excludes low-AUROC heads).
CROSS_CHECK_MAP: dict[str, list[dict[str, Any]]] = {
    "LASize": [
        {"model": "panecho", "concepts": ["LAVol", "LAIDs2D"], "note": "Check quantitative LAVol + demographics -> LAVI (mL/m2) or LAIDs2D"},
        {"model": "echoprime", "concepts": ["left_atrium_dilation"], "note": "Independent retrieval check for LA dilation"},
    ],
    "LVWallThickness-increased-any": [
        {"model": "panecho", "concepts": ["IVSd", "LVPWd"], "note": "Cross-check quantitative wall thickness IVSd/LVPWd against ASE LVH cutoff"},
    ],
    "LVWallThickness-increased-modsev": [
        {"model": "panecho", "concepts": ["IVSd", "LVPWd", "LVWallThickness-increased-any"], "note": "Cross-check quantitative wall thickness IVSd/LVPWd"},
    ],
    "LVSystolicFunction": [
        {"model": "panecho", "concepts": ["EF"], "note": "Cross-check quantitative EF (%) via check_guideline(lvef)"},
        {"model": "echoprime", "concepts": ["ejection_fraction"], "note": "Independent EchoPrime EF cross-check"},
    ],
    "LVWallMotionAbnormalities": [
        {"model": "panecho", "concepts": ["EF", "LVSystolicFunction"], "note": "Cross-check global systolic function & EF"},
    ],
    "LVSize": [
        {"model": "panecho", "concepts": ["LVIDd", "LVEDV"], "note": "Cross-check quantitative LVIDd via check_guideline(lvidd)"},
    ],
    "AVStenosis": [
        {"model": "panecho", "concepts": ["AVPkVel(m|s)"], "note": "Cross-check quantitative AV peak velocity via check_guideline(av_pk_vel)"},
        {"model": "echoprime", "concepts": ["aortic_stenosis"], "note": "Independent EchoPrime AS retrieval check"},
    ],
    "RVSystolicFunction": [
        {"model": "panecho", "concepts": ["TAPSE", "RVSVel"], "note": "Cross-check quantitative TAPSE (<1.7cm) and RV S' (<9.5cm/s)"},
        {"model": "echoprime", "concepts": ["rv_systolic_function_depressed"], "note": "Independent EchoPrime RV dysfunction check"},
    ],
    "RVSize": [
        {"model": "panecho", "concepts": ["RVIDd"], "note": "Cross-check quantitative RVIDd via check_guideline(rv_diam)"},
    ],
    "RASize": [
        {"model": "panecho", "concepts": ["RADimensionM-L(cm)"], "note": "Cross-check quantitative RA dimension via check_guideline(ra_length)"},
    ],
    "MVRegurgitation": [
        {"model": "echoprime", "concepts": ["mitral_regurgitation"], "note": "Independent EchoPrime MR check"},
    ],
    "TVRegurgitation": [
        {"model": "echoprime", "concepts": ["tricuspid_valve_regurgitation"], "note": "Independent EchoPrime TR check"},
    ],
    "RVSP": [
        {"model": "panecho", "concepts": ["TVPkGrad", "RAP-8-or-higher"], "note": "Cross-check TR gradient and RAP >= 8 mmHg"},
        {"model": "echoprime", "concepts": ["pulmonary_artery_pressure_continuous"], "note": "Independent EchoPrime PASP estimate"},
    ],
}

CAPABILITY_CATALOG = {
    "panecho": PANECHO_HEADS,
    "echoprime": ECHOPRIME_HEADS,
    "specialists": {
        "lv_segmentation": {"input": "A4C frame", "output": "LV endocardial mask (EchoNet-Dynamic DeepLabV3)"},
        "plax_landmarks": {"input": "PLAX frame/video", "output": "4 PLAX calipers: IVS, LVID, LVPW (EchoNet-LVH)"},
        "direct_ef_video": {"input": "A4C video", "output": "Direct video EF % (EchoNet-Dynamic R(2+1)D)"},
        "phase_ed_es": {"input": "A4C video", "output": "ED and ES frame candidates (EchoNet-Dynamic area curve)"},
        "simpson_ef": {"input": "A4C video", "output": "Beat-by-beat contour tracings and single-plane Simpson EF %"},
        "view_classify": {"input": "echo video", "output": "11-class coarse echo view (EchoPrime view classifier)"},
    },
}


def resolve_concept(model: str, query: str) -> str | None:
    """Resolve an alias or head name to the exact canonical native head for `model`."""
    table = PANECHO_HEADS if model == "panecho" else ECHOPRIME_HEADS if model.startswith("echoprime") else {}
    if query in table:
        return query
    norm = re.sub(r"[^a-z0-9]+", "_", query.strip().lower()).strip("_")
    for head, spec in table.items():
        h_norm = re.sub(r"[^a-z0-9]+", "_", head.lower()).strip("_")
        if norm == h_norm or norm in spec.get("aliases", []):
            return head
    return None


def detect_unsupported_concepts(text: str) -> list[dict[str, str]]:
    """Return any explicitly unsupported clinical concepts mentioned in `text`."""
    low = (text or "").lower()
    hits = []
    for cid, spec in UNSUPPORTED_CONCEPTS.items():
        if any(re.search(pat, low, re.I) for pat in spec["patterns"]):
            hits.append({"concept_id": cid, "name": spec["name"], "reason": spec["reason"]})
    return hits


def lookup_capabilities(query: str) -> dict[str, Any]:
    """Patient-independent capability discovery across models, formulas, guidelines, and unsupported gaps."""
    q = (query or "").strip()
    unsupported = detect_unsupported_concepts(q)
    if unsupported:
        return {
            "query": q,
            "supported": False,
            "unsupported_concepts": unsupported,
            "recommendation": "No deployed tool covers this clinical target. Abstain rather than guessing.",
        }
    q_norm = re.sub(r"e\s*/\s*e['′]?", "e_e_prime", q, flags=re.I)
    tokens = [t for t in re.findall(r"[a-z0-9_]+", q_norm.lower()) if len(t) >= 2]
    matches = []
    for model, table in [("panecho", PANECHO_HEADS), ("echoprime", ECHOPRIME_HEADS)]:
        for head, spec in table.items():
            hay = " ".join([head, spec.get("group", ""), *spec.get("aliases", [])]).lower()
            if q.lower() == "all" or any(t in hay for t in tokens):
                score = sum(2 if t in spec.get("aliases", []) else 1 for t in tokens if t in hay)
                matches.append({
                    "score": score,
                    "model": model,
                    "head": head,
                    "type": spec["type"],
                    "unit": spec.get("unit"),
                    "group": spec.get("group"),
                })
    matches.sort(key=lambda x: (-x["score"], x["model"], x["head"]))
    formula_hits = [
        {"formula": fname, "inputs": fspec["inputs"], "output_unit": fspec["unit"], "description": fspec["desc"]}
        for fname, fspec in FORMULAS.items()
        if q.lower() == "all" or any(t in (fname + " " + fspec["desc"]).lower() for t in tokens)
    ]
    guideline_hits = [
        {"metric": gname, "inputs": gspec["inputs"], "citation": gspec["citation"]}
        for gname, gspec in GUIDELINES.items()
        if q.lower() == "all" or any(t in (gname + " " + gspec["desc"]).lower() for t in tokens)
    ]
    return {
        "query": q,
        "supported": bool(matches or formula_hits or guideline_hits),
        "model_heads": [{k: v for k, v in m.items() if k != "score"} for m in matches[:12]],
        "formulas": formula_hits[:6],
        "guidelines": guideline_hits[:6],
    }
