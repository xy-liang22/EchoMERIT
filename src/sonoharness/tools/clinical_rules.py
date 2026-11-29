"""Deterministic echocardiography clinical formulas and published ASE/EACVI guideline engines.

Shared by both the offline benchmark builder and the runtime tools.
Contains 12 deterministic formulas (`FORMULAS` / `evaluate_formula`) and
16 published ASE/EACVI reference threshold engines (`GUIDELINES` / `evaluate_guideline`).
Zero patient data, zero reference labels, zero split-specific thresholds.
"""

from __future__ import annotations

import math
from typing import Any

# ---------------------------------------------------------------------------
# Deterministic Clinical Formulas (12)
# ---------------------------------------------------------------------------
FORMULAS: dict[str, dict[str, Any]] = {
    "bsa_mosteller": {
        "inputs": ["height_cm", "weight_kg"],
        "unit": "m2",
        "output_concept": "bsa",
        "desc": "Mosteller Body Surface Area: sqrt(height_cm * weight_kg / 3600)",
    },
    "lavi": {
        "inputs": ["la_vol", "bsa"],
        "unit": "mL/m2",
        "output_concept": "lavi",
        "desc": "Left Atrial Volume Index: LAVol (mL) / BSA (m2)",
    },
    "fractional_shortening": {
        "inputs": ["lvidd", "lvids"],
        "unit": "%",
        "output_concept": "fractional_shortening",
        "desc": "LV Fractional Shortening: 100 * (LVIDd - LVIDs) / LVIDd",
    },
    "relative_wall_thickness": {
        "inputs": ["lvpwd", "lvidd"],
        "unit": "ratio",
        "output_concept": "rwt",
        "desc": "Relative Wall Thickness (ASE 2015): 2 * LVPWd / LVIDd",
    },
    "lv_mass_ase": {
        "inputs": ["lvidd", "ivsd", "lvpwd"],
        "unit": "g",
        "output_concept": "lv_mass",
        "desc": "LV Mass (ASE Devereux Cube Formula): 0.8 * (1.04 * ((LVIDd+IVSd+LVPWd)^3 - LVIDd^3)) + 0.6",
    },
    "lv_mass_index": {
        "inputs": ["lv_mass", "bsa"],
        "unit": "g/m2",
        "output_concept": "lv_mass_index",
        "desc": "LV Mass Index: LV Mass (g) / BSA (m2)",
    },
    "stroke_volume": {
        "inputs": ["lvedv", "lvesv"],
        "unit": "mL",
        "output_concept": "stroke_volume",
        "desc": "LV Stroke Volume: LVEDV - LVESV",
    },
    "ef_from_volumes": {
        "inputs": ["lvedv", "lvesv"],
        "unit": "%",
        "output_concept": "lvef_derived",
        "desc": "Ejection Fraction from Volumes: 100 * (LVEDV - LVESV) / LVEDV",
    },
    "bernoulli_gradient": {
        "inputs": ["velocity"],
        "unit": "mmHg",
        "output_concept": "peak_gradient",
        "desc": "Simplified Bernoulli Peak Pressure Gradient: 4 * V^2 (m/s -> mmHg)",
    },
    "rvsp_estimate": {
        "inputs": ["tr_gradient", "rap"],
        "unit": "mmHg",
        "output_concept": "rvsp_derived",
        "desc": "Estimated RVSP / PASP: TR peak gradient + estimated RAP",
    },
    "cm_to_mm": {
        "inputs": ["length_cm"],
        "unit": "mm",
        "output_concept": "length_mm",
        "desc": "Convert centimeters to millimeters (value * 10)",
    },
    "mm_to_cm": {
        "inputs": ["length_mm"],
        "unit": "cm",
        "output_concept": "length_cm",
        "desc": "Convert millimeters to centimeters (value / 10)",
    },
    "cardiac_output": {
        "inputs": ["stroke_volume", "heart_rate"],
        "unit": "L/min",
        "output_concept": "cardiac_output",
        "desc": "Cardiac Output: Stroke Volume (mL) * Heart Rate (bpm) / 1000",
    },
    "cardiac_index": {
        "inputs": ["cardiac_output", "bsa"],
        "unit": "L/min/m2",
        "output_concept": "cardiac_index",
        "desc": "Cardiac Index: Cardiac Output (L/min) / BSA (m2)",
    },
    "continuity_ava": {
        "inputs": ["lvot_diam", "lvot_vti", "av_vti"],
        "unit": "cm2",
        "output_concept": "ava",
        "desc": "Aortic Valve Area by Continuity Equation: (pi * (LVOTd/2)^2 * LVOT_VTI) / AV_VTI",
    },
    "avg_e_e_prime": {
        "inputs": ["mv_e_cm_s", "sept_e_prime_cm_s", "lat_e_prime_cm_s"],
        "unit": "ratio",
        "output_concept": "e_e_prime",
        "desc": "Average Mitral E/e' Ratio: E (cm/s) / mean(septal e', lateral e' in cm/s)",
    },
}


def evaluate_formula(formula: str, values: dict[str, float]) -> dict[str, Any]:
    """Deterministically evaluate a clinical formula with strict domain & finiteness checks."""
    if formula not in FORMULAS:
        raise ValueError(f"Unknown formula '{formula}'. Available: {sorted(FORMULAS)}")
    spec = FORMULAS[formula]
    missing = [k for k in spec["inputs"] if k not in values or values[k] is None]
    if missing:
        raise ValueError(f"Formula '{formula}' missing required inputs: {missing}")
    x = {k: float(values[k]) for k in spec["inputs"]}
    if any(not math.isfinite(v) for v in x.values()):
        raise ValueError("Formula inputs must be finite numbers")

    if formula == "bsa_mosteller":
        if x["height_cm"] <= 0 or x["weight_kg"] <= 0:
            raise ValueError("Height and weight must be positive")
        ans = math.sqrt(x["height_cm"] * x["weight_kg"] / 3600.0)
    elif formula == "lavi":
        if x["la_vol"] < 0 or x["bsa"] <= 0:
            raise ValueError("LAVol must be nonnegative and BSA must be positive")
        ans = x["la_vol"] / x["bsa"]
    elif formula == "fractional_shortening":
        if x["lvidd"] <= 0 or x["lvids"] < 0 or x["lvids"] >= x["lvidd"]:
            raise ValueError("Requires LVIDd > LVIDs >= 0")
        ans = 100.0 * (x["lvidd"] - x["lvids"]) / x["lvidd"]
    elif formula == "relative_wall_thickness":
        if x["lvidd"] <= 0 or x["lvpwd"] <= 0:
            raise ValueError("LVPWd and LVIDd must be positive")
        ans = 2.0 * x["lvpwd"] / x["lvidd"]
    elif formula == "lv_mass_ase":
        if x["lvidd"] <= 0 or x["ivsd"] <= 0 or x["lvpwd"] <= 0:
            raise ValueError("LVIDd, IVSd, and LVPWd must be positive")
        ans = 0.8 * (1.04 * ((x["lvidd"] + x["ivsd"] + x["lvpwd"]) ** 3 - x["lvidd"] ** 3)) + 0.6
    elif formula == "lv_mass_index":
        if x["lv_mass"] <= 0 or x["bsa"] <= 0:
            raise ValueError("LV mass and BSA must be positive")
        ans = x["lv_mass"] / x["bsa"]
    elif formula == "stroke_volume":
        if x["lvedv"] <= 0 or x["lvesv"] < 0 or x["lvesv"] > x["lvedv"]:
            raise ValueError("Requires LVEDV >= LVESV >= 0 and LVEDV > 0")
        ans = x["lvedv"] - x["lvesv"]
    elif formula == "ef_from_volumes":
        if x["lvedv"] <= 0 or x["lvesv"] < 0 or x["lvesv"] > x["lvedv"]:
            raise ValueError("Requires LVEDV >= LVESV >= 0 and LVEDV > 0")
        ans = 100.0 * (x["lvedv"] - x["lvesv"]) / x["lvedv"]
    elif formula == "bernoulli_gradient":
        if x["velocity"] < 0:
            raise ValueError("Velocity must be nonnegative")
        ans = 4.0 * (x["velocity"] ** 2)
    elif formula == "rvsp_estimate":
        if x["tr_gradient"] < 0 or x["rap"] < 0:
            raise ValueError("TR gradient and RAP must be nonnegative")
        ans = x["tr_gradient"] + x["rap"]
    elif formula == "cm_to_mm":
        ans = x["length_cm"] * 10.0
    elif formula == "mm_to_cm":
        ans = x["length_mm"] / 10.0
    elif formula == "cardiac_output":
        if x["stroke_volume"] <= 0 or x["heart_rate"] <= 0:
            raise ValueError("Stroke volume and heart rate must be positive")
        ans = (x["stroke_volume"] * x["heart_rate"]) / 1000.0
    elif formula == "cardiac_index":
        if x["cardiac_output"] <= 0 or x["bsa"] <= 0:
            raise ValueError("Cardiac output and BSA must be positive")
        ans = x["cardiac_output"] / x["bsa"]
    elif formula == "continuity_ava":
        if x["lvot_diam"] <= 0 or x["lvot_vti"] <= 0 or x["av_vti"] <= 0:
            raise ValueError("LVOT diameter, LVOT VTI, and AV VTI must be positive")
        lvot_area = math.pi * ((x["lvot_diam"] / 2.0) ** 2)
        ans = (lvot_area * x["lvot_vti"]) / x["av_vti"]
    elif formula == "avg_e_e_prime":
        avg_ep = 0.5 * (x["sept_e_prime_cm_s"] + x["lat_e_prime_cm_s"])
        if x["mv_e_cm_s"] <= 0 or avg_ep <= 0:
            raise ValueError("Mitral E and e' velocities must be positive")
        ans = x["mv_e_cm_s"] / avg_ep
    else:
        raise ValueError(f"Unhandled formula: {formula}")

    if not math.isfinite(ans):
        raise ValueError("Formula produced non-finite value")
    return {
        "formula": formula,
        "output_concept": spec["output_concept"],
        "value": round(ans, 4),
        "unit": spec["unit"],
    }


# ---------------------------------------------------------------------------
# Published ASE/EACVI Clinical Reference Ranges & Severity Grading (16)
# ---------------------------------------------------------------------------
GUIDELINES: dict[str, dict[str, Any]] = {
    "lvef": {
        "inputs": ["lvef"],
        "desc": "LV systolic function grading from LVEF (%)",
        "citation": "Lang et al., ASE/EACVI 2015 Chamber Quantification, Table 4",
    },
    "lavi": {
        "inputs": ["lavi"],
        "desc": "LA enlargement grading from LAVI (mL/m2)",
        "citation": "Lang et al., ASE/EACVI 2015 Chamber Quantification, Table 14",
    },
    "lvidd": {
        "inputs": ["lvidd"],
        "desc": "LV cavity size grading from LVIDd (cm)",
        "citation": "Lang et al., ASE/EACVI 2015 Chamber Quantification, Table 4",
    },
    "wall_thickness": {
        "inputs": ["wall_cm"],
        "desc": "LV wall thickness / LVH severity grading from IVSd or LVPWd (cm)",
        "citation": "Lang et al., ASE/EACVI 2015 Chamber Quantification, Table 5",
    },
    "lv_geometry": {
        "inputs": ["lv_mass_index", "rwt"],
        "desc": "Four-class LV geometry (Normal, Concentric Remodeling, Concentric Hypertrophy, Eccentric Hypertrophy)",
        "citation": "Lang et al., ASE/EACVI 2015 Chamber Quantification, Fig. 6 & Table 5",
    },
    "av_pk_vel": {
        "inputs": ["av_pk_vel"],
        "desc": "Aortic stenosis severity grading from peak aortic jet velocity (m/s)",
        "citation": "Baumgartner et al., EACVI/ASE 2017 Valve Stenosis, Table 3",
    },
    "rvsp": {
        "inputs": ["rvsp"],
        "desc": "Pulmonary artery systolic pressure / pulmonary hypertension severity from RVSP (mmHg)",
        "citation": "Rudski et al. / Mukherjee et al., ASE Right Heart Guidelines (2010/2025)",
    },
    "tr_gradient": {
        "inputs": ["tr_gradient"],
        "desc": "Pulmonary hypertension severity tier from TR peak pressure gradient (mmHg)",
        "citation": "ASE Right Heart / MIMIC Echo Reporting Criteria (<26 Normal, 26-36 Mild, 37-60 Mod, >60 Severe)",
    },
    "tapse": {
        "inputs": ["tapse"],
        "desc": "RV longitudinal systolic function from TAPSE (cm)",
        "citation": "Mukherjee et al., ASE 2025 Right Heart Update, Table 1 (Normal >= 1.7 cm)",
    },
    "rv_s_vel": {
        "inputs": ["rv_s_vel"],
        "desc": "RV systolic velocity S' (cm/s)",
        "citation": "ASE Right Heart Guidelines (Normal >= 9.5 cm/s)",
    },
    "ao_root": {
        "inputs": ["ao_root"],
        "desc": "Aortic root (sinus of Valsalva) dilation from diameter (cm)",
        "citation": "Lang et al., ASE/EACVI 2015 Table 16 / MIMIC sinus cutoff (<3.7 cm normal)",
    },
    "e_e_prime": {
        "inputs": ["e_e_prime"],
        "desc": "LV filling pressure assessment from average E/e' ratio",
        "citation": "Nagueh et al., ASE/EACVI 2016/2025 Diastolic Function (<8 Normal, 8-14 Borderline, >14 Elevated)",
    },
    "fractional_shortening": {
        "inputs": ["fs"],
        "desc": "LV fractional shortening normality (%)",
        "citation": "ASE Chamber Quantification (Normal >= 25% M / >= 27% F)",
    },
    "rv_diam": {
        "inputs": ["rv_diam"],
        "desc": "RV basal diameter grading (cm)",
        "citation": "ASE Right Heart Guidelines (<4.2 cm Normal, 4.2-4.9 Mild, 5.0-5.9 Mod, >=6.0 Severe)",
    },
    "ra_length": {
        "inputs": ["ra_length"],
        "desc": "RA major-axis dimension grading (cm)",
        "citation": "ASE Chamber Quantification (<5.1 cm Normal, 5.1-5.9 Mild, 6.0-6.9 Mod, >=7.0 Severe)",
    },
    "la_diam": {
        "inputs": ["la_diam"],
        "desc": "LA anteroposterior diameter grading (cm)",
        "citation": "Lang et al., ASE/EACVI 2015 (Normal <= 4.0 cm M / <= 3.8 cm F)",
    },
    "diastolic_ase2016": {
        "inputs": ["e_e_prime", "sept_e_prime_cm_s", "lat_e_prime_cm_s", "tr_velocity", "lavi"],
        "desc": "ASE/EACVI 2016 4-criteria LV diastolic dysfunction algorithm (Normal vs Indeterminate vs Diastolic dysfunction)",
        "citation": "Nagueh et al., ASE/EACVI 2016 LV Diastolic Function, Fig. 8A",
    },
    "as_hemodynamic": {
        "inputs": ["av_pk_vel", "av_mean_grad", "ava"],
        "desc": "Aortic stenosis hemodynamic severity including Classical High-Gradient vs Discordant Low-Gradient Severe AS",
        "citation": "Baumgartner et al., EACVI/ASE 2017 Valve Stenosis, Tables 3 & 4",
    },
    "hf_phenotype": {
        "inputs": ["lvef"],
        "desc": "Heart failure LVEF phenotype (HFrEF <=40%, HFmrEF 41-49%, HFpEF/Preserved >=50%)",
        "citation": "Heidenreich et al., AHA/ACC/HFSA 2022 Heart Failure Guideline",
    },
}


def _borderline_dist(val: float, cutoffs: list[float], rel_band: float = 0.06, abs_band: float = 0.0) -> bool:
    for c in cutoffs:
        tol = max(abs(c) * rel_band, abs_band)
        if abs(val - c) <= tol:
            return True
    return False


def evaluate_guideline(metric: str, values: dict[str, float], sex: str | None = None) -> dict[str, Any]:
    """Deterministically apply ASE/EACVI guideline thresholds to acquired quantitative values."""
    if metric not in GUIDELINES:
        raise ValueError(f"Unknown guideline metric '{metric}'. Available: {sorted(GUIDELINES)}")
    sx = sex.strip().upper()[0] if isinstance(sex, str) and sex.strip() else None
    if sx not in {"M", "F", None}:
        sx = None
    cite = GUIDELINES[metric]["citation"]

    if metric == "lvef":
        v = float(values["lvef"])
        norm_cut = 54.0 if sx == "F" else 52.0
        if v >= norm_cut:
            cat, abn = ("Hyperdynamic" if v > 75.0 else "Normal"), False
        elif v >= 41.0:
            cat, abn = "Mildly reduced", True
        elif v >= 30.0:
            cat, abn = "Moderately reduced", True
        else:
            cat, abn = "Severely reduced", True
        border = _borderline_dist(v, [norm_cut, 41.0, 30.0], abs_band=3.0)
        return {"metric": metric, "value": v, "unit": "%", "sex_used": sx, "abnormal": abn, "category": cat,
                "normal_range": f">= {norm_cut}%", "borderline": border, "citation": cite}

    if metric == "lavi":
        v = float(values["lavi"])
        if v <= 34.0:
            cat, abn = "Normal", False
        elif v <= 41.0:
            cat, abn = "Mildly dilated", True
        elif v <= 48.0:
            cat, abn = "Moderately dilated", True
        else:
            cat, abn = "Severely dilated", True
        border = _borderline_dist(v, [34.0, 41.0, 48.0], abs_band=2.5)
        return {"metric": metric, "value": v, "unit": "mL/m2", "abnormal": abn, "category": cat,
                "normal_range": "<= 34 mL/m2", "borderline": border, "citation": cite}

    if metric == "lvidd":
        v = float(values["lvidd"])
        c_norm, c_mild, c_mod = (5.2, 5.6, 6.1) if sx == "F" else (5.8, 6.3, 6.8) if sx == "M" else (5.6, 6.0, 6.5)
        if v <= c_norm:
            cat, abn = "Normal", False
        elif v <= c_mild:
            cat, abn = "Mildly dilated", True
        elif v <= c_mod:
            cat, abn = "Moderately dilated", True
        else:
            cat, abn = "Severely dilated", True
        border = _borderline_dist(v, [c_norm, c_mild, c_mod], abs_band=0.2)
        return {"metric": metric, "value": v, "unit": "cm", "sex_used": sx, "abnormal": abn, "category": cat,
                "normal_range": f"<= {c_norm} cm", "borderline": border, "citation": cite}

    if metric == "wall_thickness":
        v = float(values["wall_cm"])
        c_norm = 1.0 if sx == "F" else 1.1
        if v < c_norm:
            cat, abn = "Normal", False
        elif v <= 1.35:
            cat, abn = "Mild LVH", True
        elif v <= 1.65:
            cat, abn = "Moderate LVH", True
        else:
            cat, abn = "Severe LVH", True
        border = _borderline_dist(v, [c_norm, 1.35, 1.65], abs_band=0.1)
        return {"metric": metric, "value": v, "unit": "cm", "sex_used": sx, "abnormal": abn, "category": cat,
                "normal_range": f"< {c_norm} cm", "borderline": border, "citation": cite}

    if metric == "lv_geometry":
        lvmi = float(values["lv_mass_index"])
        rwt = float(values["rwt"])
        lvmi_cut = 95.0 if sx == "F" else 115.0 if sx == "M" else 105.0
        high_mass = lvmi > lvmi_cut
        high_rwt = rwt > 0.42
        if not high_mass and not high_rwt:
            cat, abn = "Normal geometry", False
        elif not high_mass and high_rwt:
            cat, abn = "Concentric remodeling", True
        elif high_mass and high_rwt:
            cat, abn = "Concentric hypertrophy", True
        else:
            cat, abn = "Eccentric hypertrophy", True
        border = _borderline_dist(lvmi, [lvmi_cut], abs_band=8.0) or _borderline_dist(rwt, [0.42], abs_band=0.03)
        return {"metric": metric, "lv_mass_index": lvmi, "rwt": rwt, "sex_used": sx, "abnormal": abn,
                "category": cat, "cutoffs": {"lvmi_g_m2": lvmi_cut, "rwt": 0.42}, "borderline": border, "citation": cite}

    if metric == "av_pk_vel":
        v = float(values["av_pk_vel"])
        if v < 2.0:
            cat, abn = "Normal / No significant AS", False
        elif v < 3.0:
            cat, abn = "Mild AS", True
        elif v < 4.0:
            cat, abn = "Moderate AS", True
        else:
            cat, abn = "Severe AS", True
        border = _borderline_dist(v, [2.0, 3.0, 4.0], abs_band=0.2)
        return {"metric": metric, "value": v, "unit": "m/s", "abnormal": abn, "category": cat,
                "normal_range": "< 2.0 m/s", "borderline": border, "citation": cite}

    if metric == "rvsp":
        v = float(values["rvsp"])
        if v <= 35.0:
            cat, abn = "Normal", False
        elif v <= 49.0:
            cat, abn = "Mild pulmonary hypertension", True
        elif v <= 64.0:
            cat, abn = "Moderate pulmonary hypertension", True
        else:
            cat, abn = "Severe pulmonary hypertension", True
        border = _borderline_dist(v, [35.0, 49.0, 64.0], abs_band=3.5)
        return {"metric": metric, "value": v, "unit": "mmHg", "abnormal": abn, "category": cat,
                "normal_range": "<= 35 mmHg", "borderline": border, "citation": cite}

    if metric == "tr_gradient":
        v = float(values["tr_gradient"])
        if v < 26.0:
            cat, abn = "Normal", False
        elif v <= 36.0:
            cat, abn = "Mild", True
        elif v <= 60.0:
            cat, abn = "Moderate", True
        else:
            cat, abn = "Severe", True
        border = _borderline_dist(v, [26.0, 36.0, 60.0], abs_band=3.0)
        return {"metric": metric, "value": v, "unit": "mmHg", "abnormal": abn, "category": cat,
                "normal_range": "< 26 mmHg", "borderline": border, "citation": cite}

    if metric == "tapse":
        v = float(values["tapse"])
        abn = v < 1.7
        cat = "Reduced RV longitudinal function" if abn else "Normal"
        border = _borderline_dist(v, [1.7], abs_band=0.15)
        return {"metric": metric, "value": v, "unit": "cm", "abnormal": abn, "category": cat,
                "normal_range": ">= 1.7 cm", "borderline": border, "citation": cite}

    if metric == "rv_s_vel":
        v = float(values["rv_s_vel"])
        abn = v < 9.5
        cat = "Reduced RV systolic velocity" if abn else "Normal"
        border = _borderline_dist(v, [9.5], abs_band=0.8)
        return {"metric": metric, "value": v, "unit": "cm/s", "abnormal": abn, "category": cat,
                "normal_range": ">= 9.5 cm/s", "borderline": border, "citation": cite}

    if metric == "ao_root":
        v = float(values["ao_root"])
        c_norm = 3.7
        if v < c_norm:
            cat, abn = "Normal", False
        elif v <= 4.4:
            cat, abn = "Mildly dilated", True
        elif v <= 5.4:
            cat, abn = "Moderately dilated", True
        else:
            cat, abn = "Severely dilated", True
        border = _borderline_dist(v, [3.7, 4.4, 5.4], abs_band=0.15)
        return {"metric": metric, "value": v, "unit": "cm", "abnormal": abn, "category": cat,
                "normal_range": "< 3.7 cm", "borderline": border, "citation": cite}

    if metric == "e_e_prime":
        v = float(values["e_e_prime"])
        if v < 8.0:
            cat, abn = "Normal / non-elevated filling pressure", False
        elif v <= 14.0:
            cat, abn = "Non-elevated / indeterminate filling pressure (E/e' <= 14)", False
        else:
            cat, abn = "Elevated LV filling pressure (E/e' > 14)", True
        border = _borderline_dist(v, [8.0, 14.0], abs_band=1.2)
        return {"metric": metric, "value": v, "unit": "ratio", "abnormal": abn, "elevated_filling_pressure": v > 14.0,
                "category": cat, "normal_range": "<= 14 (elevated > 14)", "borderline": border, "citation": cite}

    if metric == "fractional_shortening":
        v = float(values["fs"])
        cut = 27.0 if sx == "F" else 25.0
        abn = v < cut
        cat = "Reduced fractional shortening" if abn else "Normal"
        border = _borderline_dist(v, [cut], abs_band=2.0)
        return {"metric": metric, "value": v, "unit": "%", "sex_used": sx, "abnormal": abn, "category": cat,
                "normal_range": f">= {cut}%", "borderline": border, "citation": cite}

    if metric == "rv_diam":
        v = float(values["rv_diam"])
        if v < 4.2:
            cat, abn = "Normal", False
        elif v <= 4.9:
            cat, abn = "Mildly dilated", True
        elif v <= 5.9:
            cat, abn = "Moderately dilated", True
        else:
            cat, abn = "Severely dilated", True
        border = _borderline_dist(v, [4.2, 4.9, 5.9], abs_band=0.2)
        return {"metric": metric, "value": v, "unit": "cm", "abnormal": abn, "category": cat,
                "normal_range": "< 4.2 cm", "borderline": border, "citation": cite}

    if metric == "ra_length":
        v = float(values["ra_length"])
        if v < 5.1:
            cat, abn = "Normal", False
        elif v <= 5.9:
            cat, abn = "Mildly dilated", True
        elif v <= 6.9:
            cat, abn = "Moderately dilated", True
        else:
            cat, abn = "Severely dilated", True
        border = _borderline_dist(v, [5.1, 5.9, 6.9], abs_band=0.25)
        return {"metric": metric, "value": v, "unit": "cm", "abnormal": abn, "category": cat,
                "normal_range": "< 5.1 cm", "borderline": border, "citation": cite}

    if metric == "la_diam":
        v = float(values["la_diam"])
        cut = 3.8 if sx == "F" else 4.0
        abn = v > cut
        cat = "Dilated" if abn else "Normal"
        border = _borderline_dist(v, [cut], abs_band=0.2)
        return {"metric": metric, "value": v, "unit": "cm", "sex_used": sx, "abnormal": abn, "category": cat,
                "normal_range": f"<= {cut} cm", "borderline": border, "citation": cite}

    if metric == "diastolic_ase2016":
        ee = float(values["e_e_prime"])
        sep = float(values["sept_e_prime_cm_s"])
        lat = float(values["lat_e_prime_cm_s"])
        trv = float(values["tr_velocity"])
        lavi = float(values["lavi"])
        c1 = ee > 14.0
        c2 = (sep < 7.0) or (lat < 10.0)
        c3 = trv > 2.8
        c4 = lavi > 34.0
        n_pos = int(c1) + int(c2) + int(c3) + int(c4)
        if n_pos < 2:
            cat, abn = "Normal diastolic function", False
        elif n_pos == 2:
            cat, abn = "Indeterminate diastolic function", True
        else:
            cat, abn = "Diastolic dysfunction", True
        return {
            "metric": metric,
            "positive_criteria": n_pos,
            "total_criteria": 4,
            "criteria": {
                "avg_e_e_prime_gt_14": c1,
                "low_e_prime_sept_lt7_or_lat_lt10": c2,
                "tr_velocity_gt_2_8": c3,
                "lavi_gt_34": c4,
            },
            "abnormal": abn,
            "category": cat,
            "borderline": n_pos == 2,
            "citation": cite,
        }

    if metric == "as_hemodynamic":
        vel = float(values["av_pk_vel"])
        mg = float(values["av_mean_grad"])
        ava = float(values["ava"])
        high_grad = (vel >= 4.0) or (mg >= 40.0)
        small_ava = ava <= 1.0
        if high_grad and small_ava:
            cat, abn = "Classical high-gradient severe AS", True
        elif (not high_grad) and small_ava:
            cat, abn = "Discordant low-gradient severe AS", True
        elif high_grad and (not small_ava):
            cat, abn = "High-gradient AS (verify high-flow state)", True
        elif (vel >= 3.0) or (mg >= 20.0) or (ava <= 1.5):
            cat, abn = "Moderate AS", True
        elif (vel >= 2.0) or (ava < 2.0):
            cat, abn = "Mild AS", True
        else:
            cat, abn = "Normal / No significant AS", False
        return {
            "metric": metric,
            "av_pk_vel": vel,
            "av_mean_grad": mg,
            "ava": ava,
            "abnormal": abn,
            "category": cat,
            "borderline": _borderline_dist(ava, [1.0, 1.5], abs_band=0.1) or _borderline_dist(vel, [3.0, 4.0], abs_band=0.2),
            "citation": cite,
        }

    if metric == "hf_phenotype":
        v = float(values["lvef"])
        if v <= 40.0:
            cat, abn = "HFrEF (reduced EF <= 40%)", True
        elif v < 50.0:
            cat, abn = "HFmrEF (mildly reduced EF 41-49%)", True
        else:
            cat, abn = "HFpEF / Preserved EF (>= 50%)", False
        return {
            "metric": metric,
            "value": v,
            "unit": "%",
            "abnormal": abn,
            "category": cat,
            "borderline": _borderline_dist(v, [40.0, 50.0], abs_band=2.0),
            "citation": cite,
        }

    raise ValueError(f"Unhandled guideline metric: {metric}")
