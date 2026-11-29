"""Offline-only independent Evaluator for SonoHarness.

NEVER imported by the Actor/Runtime process. Reads ground truth labels ONLY during offline scoring.
Computes accuracy across MCQ, Open-Ended Numeric (with safe equivalent unit conversion when the
question does not mandate a specific output unit), Open-Ended Categorical, Abstention, and Spatial
tasks, plus evidence grounding rate, per-category breakdown, efficiency costs, and paired flip matrices.
"""

from __future__ import annotations

import collections
import math
import re
from typing import Any

from ..harness.verifier import compute_harness_grpo_reward

# Safe physical unit conversions (only applied when the question does NOT mandate a specific unit)
_UNIT_CONVERSIONS: dict[tuple[str, str], float] = {
    ("mm", "cm"): 0.1,
    ("cm", "mm"): 10.0,
    ("m", "cm"): 100.0,
    ("cm", "m"): 0.01,
    ("cm/s", "m/s"): 0.01,
    ("m/s", "cm/s"): 100.0,
    ("l", "ml"): 1000.0,
    ("ml", "l"): 0.001,
    ("mm2", "cm2"): 0.01,
    ("cm2", "mm2"): 100.0,
}

# Dimensionally incompatible pairs that must NEVER be converted
_INCOMPATIBLE_UNIT_PAIRS = frozenset({
    ("ml", "ml/m2"),
    ("ml/m2", "ml"),
    ("g", "g/m2"),
    ("g/m2", "g"),
    ("m/s", "mmhg"),
    ("mmhg", "m/s"),
    ("cm/s", "mmhg"),
    ("mmhg", "cm/s"),
    ("%", "cm"),
    ("cm", "%"),
    ("%", "mm"),
    ("mm", "%"),
})


def _norm_unit(u: str | None) -> str:
    return (u or "").strip().lower().replace("²", "2").replace(" ", "")


def _question_mandates_unit(question: str, gt_unit: str) -> bool:
    """Return True if the question explicitly instructs the answer to be reported in a specific unit."""
    q = (question or "").lower()
    if not gt_unit:
        return False
    patterns = {
        "mm": r"\b(?:in|as)\s+(?:millimeters?|mm)\b|\(mm\)",
        "cm": r"\b(?:in|as)\s+(?:centimeters?|cm)\b|\(cm\)",
        "m/s": r"\b(?:in|as)\s+m/s\b|\(m/s\)",
        "cm/s": r"\b(?:in|as)\s+cm/s\b|\(cm/s\)",
        "ml/m2": r"\b(?:in|as)\s+ml/m[2²]\b|\(ml/m[2²]\)",
        "g/m2": r"\b(?:in|as)\s+g/m[2²]\b|\(g/m[2²]\)",
    }
    pat = patterns.get(gt_unit)
    return bool(pat and re.search(pat, q))


def align_numeric_unit(
    pred_val: float,
    pred_unit: str | None,
    gt_unit: str | None,
    question: str = "",
) -> tuple[float, bool, bool]:
    """Align predicted numeric value to gt_unit.

    Returns `(aligned_value, unit_mismatch, unit_converted)`:
    - Exact match or omitted unit: returns `(pred_val, False, False)`.
    - Dimensionally incompatible units (e.g., mL vs mL/m2): `(pred_val, True, False)`.
    - Physically convertible units (e.g., 50 mm vs 5.0 cm):
        * If question explicitly mandates `gt_unit` (e.g., "report in mm"): `(pred_val, True, False)`.
        * Otherwise: converts cleanly and returns `(converted_val, False, True)`.
    """
    gu = _norm_unit(gt_unit)
    pu = _norm_unit(pred_unit)
    if not pu or not gu or pu == gu:
        return pred_val, False, False
    if (pu, gu) in _INCOMPATIBLE_UNIT_PAIRS:
        return pred_val, True, False
    factor = _UNIT_CONVERSIONS.get((pu, gu))
    if factor is not None:
        if _question_mandates_unit(question, gu):
            return pred_val, True, False
        return pred_val * factor, False, True
    return pred_val, True, False


def _norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _match_open_categorical(pred_text: str, gt_label: str, aliases: list[str] | None = None) -> bool:
    p = _norm_label(pred_text)
    if not p:
        return False
    p_clean = re.sub(r"\be\d+\b", "", p).strip()
    targets = [_norm_label(gt_label)] + [_norm_label(a) for a in (aliases or [])]
    if targets[0] in {"yes", "no"}:
        first_tok = p_clean.split()[0] if p_clean.split() else ""
        if first_tok in {"yes", "no"}:
            return first_tok == targets[0]
        if targets[0] == "yes":
            return bool(re.search(r"\b(yes|present|abnormal|dilated|enlarged|elevated|reduced|decreased|increased)\b", p_clean)) and not bool(
                re.search(r"\b(no|normal|absent|none)\b", " ".join(p_clean.split()[:3]))
            )
        return bool(re.search(r"\b(no|normal|absent|none|not present)\b", p_clean))
    return any(t and (t == p_clean or re.search(r"\b" + re.escape(t) + r"\b", p_clean)) for t in targets)


# Task-relevant evidence concepts for concept-level grounding checks (prevents citing
# demographics like `sex=M` or unrelated heads from passing `strict_correct=True`).
_DEMOGRAPHIC_ONLY_CONCEPTS = frozenset({"sex", "height_cm", "weight_kg"})

TASK_RELEVANT_CONCEPTS: dict[str, frozenset[str]] = {
    "M_EF": frozenset({"EF", "ejection_fraction", "lvef", "lvef_derived", "direct_ef", "guideline:lvef"}),
    "M_LVIDD": frozenset({"LVIDd", "lvidd", "lvedd", "guideline:lvidd"}),
    "M_LVIDS": frozenset({"LVIDs", "lvids", "lvesd"}),
    "M_IVSD": frozenset({"IVSd", "ivsd", "guideline:wall_thickness"}),
    "M_LVPWD": frozenset({"LVPWd", "lvpwd", "guideline:wall_thickness"}),
    "M_LAVOL": frozenset({"LAVol", "la_vol"}),
    "M_LAIDS": frozenset({"LAIDs2D", "la_dimen", "la_diam", "guideline:la_diam"}),
    "M_LVOT": frozenset({"LVOTDiam", "lvot_diam"}),
    "M_TAPSE": frozenset({"TAPSE", "tapse", "guideline:tapse"}),
    "M_AV_VMAX": frozenset({"AVPkVel(m|s)", "av_pk_vel", "guideline:av_pk_vel"}),
    "M_TR_GRAD": frozenset({"TVPkGrad", "tr_gradient", "peak_gradient", "guideline:tr_gradient"}),
    "M_AOROOT": frozenset({"AORoot", "ao_root", "sinus_diam", "guideline:ao_root"}),
    "M_EE_AVG": frozenset({"E|EAvg", "e_e_prime", "guideline:e_e_prime"}),
    "M_LVEDV": frozenset({"LVEDV", "lvedv"}),
    "M_LVESV": frozenset({"LVESV", "lvesv"}),
    "B_LVH": frozenset({"LVWallThickness-increased-any", "LVWallThickness-increased-modsev", "IVSd", "LVPWd", "guideline:wall_thickness", "lv_mass_index", "guideline:lv_geometry"}),
    "B_LA_DIL": frozenset({"LASize", "left_atrium_dilation", "LAVol", "lavi", "guideline:lavi", "LAIDs2D", "guideline:la_diam"}),
    "B_RV_DIL": frozenset({"RVSize", "right_ventricle_dilation", "RVIDd", "guideline:rv_diam"}),
    "B_RV_DYSF": frozenset({"RVSystolicFunction", "rv_systolic_function_depressed", "TAPSE", "guideline:tapse", "RVSVel", "guideline:rv_s_vel"}),
    "B_RA_DIL": frozenset({"RASize", "right_atrium_dilation", "RADimensionM-L(cm)", "guideline:ra_length"}),
    "B_LV_DIL": frozenset({"LVSize", "LVIDd", "guideline:lvidd", "LVEDV"}),
    "B_WMA": frozenset({"LVWallMotionAbnormalities", "LVSystolicFunction", "EF", "ejection_fraction"}),
    "B_EFFUSION": frozenset({"pericardial-effusion", "pericardial_effusion"}),
    "B_MR": frozenset({"MVRegurgitation", "mitral_regurgitation"}),
    "B_TR": frozenset({"TVRegurgitation", "tricuspid_valve_regurgitation"}),
    "B_AR": frozenset({"AVRegurg", "aortic_regurgitation"}),
    "B_AS": frozenset({"AVStenosis", "aortic_stenosis", "AVPkVel(m|s)", "guideline:av_pk_vel"}),
    "B_PHTN": frozenset({"TVPkGrad", "guideline:tr_gradient", "RVSP", "pulmonary_artery_pressure_continuous", "guideline:rvsp", "rvsp_derived"}),
    "B_RAP": frozenset({"RAP-8-or-higher", "dilated_ivc"}),
    "B_AOROOT_DIL": frozenset({"AORoot", "guideline:ao_root", "aortic_root_dilation"}),
    "S_LVH": frozenset({"LVWallThickness-increased-any", "LVWallThickness-increased-modsev", "IVSd", "LVPWd", "guideline:wall_thickness"}),
    "S_LA_DIL": frozenset({"LASize", "left_atrium_dilation", "lavi", "guideline:lavi", "LAVol", "LAIDs2D"}),
    "S_MR": frozenset({"MVRegurgitation", "mitral_regurgitation"}),
    "S_TR": frozenset({"TVRegurgitation", "tricuspid_valve_regurgitation"}),
    "S_AR": frozenset({"AVRegurg", "aortic_regurgitation"}),
    "S_AS": frozenset({"AVStenosis", "aortic_stenosis", "AVPkVel(m|s)", "guideline:av_pk_vel"}),
    "S_RV_DIL": frozenset({"RVSize", "right_ventricle_dilation", "RVIDd", "guideline:rv_diam"}),
    "S_PHTN": frozenset({"TVPkGrad", "guideline:tr_gradient", "RVSP", "pulmonary_artery_pressure_continuous", "guideline:rvsp", "rvsp_derived"}),
    "S_RA_DIL": frozenset({"RASize", "right_atrium_dilation", "RADimensionM-L(cm)", "guideline:ra_length"}),
    "D_LAVI": frozenset({"lavi", "guideline:lavi"}),
    "D_FS": frozenset({"fractional_shortening", "guideline:fractional_shortening"}),
    "D_RWT": frozenset({"rwt", "guideline:lv_geometry"}),
    "D_LVMASS": frozenset({"lv_mass"}),
    "D_LVMI": frozenset({"lv_mass_index", "guideline:lv_geometry"}),
    "D_AV_GRAD": frozenset({"peak_gradient"}),
    "D_SV": frozenset({"stroke_volume", "LVSV"}),
    "D_LVIDD_MM": frozenset({"length_mm", "LVIDd"}),
    "G_LAVI_ABN": frozenset({"guideline:lavi", "lavi"}),
    "G_LAVI_SEV": frozenset({"guideline:lavi", "lavi"}),
    "G_LV_GEOM": frozenset({"guideline:lv_geometry", "lv_mass_index", "rwt"}),
    "G_LVEF_CAT": frozenset({"guideline:lvef", "EF", "ejection_fraction", "LVSystolicFunction"}),
    "G_TAPSE_ABN": frozenset({"guideline:tapse", "TAPSE"}),
    "G_AV_VEL_SEV": frozenset({"guideline:av_pk_vel", "AVPkVel(m|s)", "AVStenosis"}),
    "C_BIVENT_SIZE": frozenset({"LVSize", "RVSize", "LVIDd", "RVIDd", "right_ventricle_dilation"}),
    "C_BIVENT_FUNC": frozenset({"LVSystolicFunction", "RVSystolicFunction", "EF", "guideline:lvef", "ejection_fraction", "TAPSE", "guideline:tapse", "rv_systolic_function_depressed"}),
    "C_LEFT_REMODEL": frozenset({"LVWallThickness-increased-any", "LVWallThickness-increased-modsev", "LASize", "left_atrium_dilation", "lavi", "guideline:lavi", "IVSd", "LVPWd"}),
    "C_AV_DISEASE": frozenset({"AVStenosis", "AVRegurg", "aortic_stenosis", "aortic_regurgitation", "AVPkVel(m|s)", "guideline:av_pk_vel"}),
    "C_AV_MV_TV_REG": frozenset({"MVRegurgitation", "TVRegurgitation", "mitral_regurgitation", "tricuspid_valve_regurgitation"}),
    "SP_LV_SEG": frozenset({"lv_mask"}),
    "SP_PLAX_LANDMARKS": frozenset({"plax_landmarks"}),
    "SP_DYN_EF_GRADE": frozenset({"guideline:lvef", "EF", "direct_ef"}),
    "T_DIASTOLIC_ASE2016": frozenset({"guideline:diastolic_ase2016", "e_e_prime", "lavi"}),
    "T_LV_GEOMETRY": frozenset({"guideline:lv_geometry", "lv_mass_index", "rwt"}),
    "T_AS_HEMO": frozenset({"ava", "guideline:as_hemodynamic"}),
    "T_LAVI_GRADE": frozenset({"lavi", "guideline:lavi"}),
    "T_HF_PHENOTYPE": frozenset({"guideline:hf_phenotype", "guideline:e_e_prime", "guideline:lvef"}),
    "T_CO_CI": frozenset({"cardiac_index", "cardiac_output"}),
    "T_RVSP_PHTN": frozenset({"rvsp_derived", "guideline:rvsp", "peak_gradient"}),
    "T_FS_RWT_MULTI": frozenset({"fractional_shortening", "guideline:fractional_shortening"}),
    "T_STRUCTURE_TRIAGE": frozenset({"guideline:lvef", "guideline:av_pk_vel", "guideline:tapse", "guideline:ao_root"}),
}


def _check_concept_grounded(
    task_id: str,
    decision: str,
    expected_decision: str,
    valid_cites: list[str],
    evidence: dict[str, dict[str, Any]],
) -> bool:
    """Verify at least one cited evidence ID carries a clinical concept relevant to `task_id`."""
    if expected_decision == "ABSTAIN":
        return decision == "ABSTAIN"
    if decision != "ANSWER" or not valid_cites:
        return False
    cited_concepts: set[str] = set()
    for cid in valid_cites:
        rec = evidence.get(cid) or {}
        for k in ("concept", "native_head"):
            if rec.get(k):
                cited_concepts.add(str(rec[k]))
    non_demo = cited_concepts - _DEMOGRAPHIC_ONLY_CONCEPTS
    if not non_demo:
        return False
    allowed = TASK_RELEVANT_CONCEPTS.get(task_id)
    if allowed is None:
        return True
    return bool(non_demo & allowed)


def make_missing_episode_eval(reference: dict[str, Any]) -> dict[str, Any]:
    """Return a strictly failing evaluation record when an expected episode file is missing."""
    return {
        "qa_id": reference["qa_id"],
        "task_id": reference["task_id"],
        "category": reference["category"],
        "question_format": reference["question_format"],
        "correct": False,
        "soft_score": 0.0,
        "abs_error": None,
        "citation_grounded": False,
        "concept_grounded": False,
        "evidence_grounded": False,
        "strict_correct": False,
        "controller_stop": True,
        "missing_episode": True,
        "detail": {"expected_decision": reference.get("expected_decision", "ANSWER"), "actual_decision": "MISSING"},
        "metrics": {},
        "grpo_reward": {"total_reward": 0.0, "r_outcome": 0.0, "r_grounding": 0.0, "r_verification": 0.0, "r_cost": 0.0},
    }


def evaluate_episode(episode: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Independently score one Episode against its offline ground-truth reference item."""
    final = episode.get("final") or {}
    decision = final.get("decision", "ABSTAIN")
    evidence = episode.get("evidence") or {}
    cites = final.get("evidence_ids") or []
    valid_cites = [c for c in cites if c in evidence]
    qformat = reference["question_format"]
    expected_decision = reference.get("expected_decision", "ANSWER")

    citation_grounded = (decision == "ABSTAIN" and expected_decision == "ABSTAIN") or (decision == "ANSWER" and len(valid_cites) > 0)
    concept_grounded = _check_concept_grounded(reference["task_id"], decision, expected_decision, valid_cites, evidence)
    grounded = bool(citation_grounded and concept_grounded)
    correct = False
    soft_score = None
    abs_error = None
    detail: dict[str, Any] = {"expected_decision": expected_decision, "actual_decision": decision}

    if expected_decision == "ABSTAIN":
        correct = decision == "ABSTAIN"
        soft_score = 1.0 if correct else 0.0
        detail["abstention_tp"] = correct
        detail["hallucinated_on_unsupported"] = not correct

    elif decision != "ANSWER":
        correct = False
        soft_score = 0.0
        detail["false_abstention"] = True

    elif qformat == "mcq":
        gt_opt = str(reference["correct_option"]).upper()
        pred_opt = (final.get("choice") or "").upper()
        correct = pred_opt == gt_opt
        soft_score = 1.0 if correct else 0.0
        detail.update(gt_option=gt_opt, pred_option=pred_opt)

    elif qformat == "open_numeric":
        gt_val = float(reference["answer_value"])
        tol = float(reference["tolerance"])
        pred_val = final.get("numeric_value")
        p_unit = final.get("numeric_unit")
        if pred_val is None and valid_cites:
            for cid in valid_cites:
                if isinstance(evidence[cid].get("value"), (int, float)):
                    pred_val = float(evidence[cid]["value"])
                    p_unit = evidence[cid].get("unit")
                    break
        if pred_val is not None and math.isfinite(float(pred_val)):
            gt_unit = reference.get("answer_unit")
            question_text = reference.get("question") or episode.get("question") or ""
            aligned_val, unit_mismatch, unit_converted = align_numeric_unit(
                float(pred_val), p_unit, gt_unit, question=question_text
            )
            abs_error = abs(aligned_val - gt_val)
            correct = (not unit_mismatch) and (abs_error <= tol)
            soft_score = 0.0 if unit_mismatch else math.exp(-abs_error / max(tol, 1e-6))
            detail.update(
                gt_value=gt_val,
                gt_unit=gt_unit,
                pred_value=float(pred_val),
                pred_unit=p_unit,
                aligned_value=round(aligned_val, 4),
                tolerance=tol,
                abs_error=round(abs_error, 4),
                unit_mismatch=unit_mismatch,
                unit_converted=unit_converted,
            )
        else:
            correct = False
            soft_score = 0.0
            detail.update(gt_value=gt_val, pred_value=None, parse_failed=True)

    elif qformat == "open_categorical":
        gt_label = str(reference["answer_label"])
        ans_text = final.get("answer_line") or final.get("raw_text") or ""
        correct = _match_open_categorical(ans_text, gt_label, reference.get("answer_aliases"))
        soft_score = 1.0 if correct else 0.0
        detail.update(gt_label=gt_label, pred_text=ans_text[:120])

    elif qformat == "spatial_mask":
        import numpy as np

        gt_mask_path = reference.get("mask_path")
        pred_ev = next((evidence[c] for c in valid_cites if evidence[c]["concept"] == "lv_mask"), None)
        if pred_ev and gt_mask_path and pred_ev["provenance"].get("artifact_path"):
            pred = np.load(pred_ev["provenance"]["artifact_path"])["mask"].astype(bool)
            gt = np.load(gt_mask_path).astype(bool)
            if pred.shape == gt.shape and gt.any() and pred.any():
                dice = float(2 * np.logical_and(pred, gt).sum() / (pred.sum() + gt.sum()))
                correct = dice >= 0.80
                soft_score = dice
                detail.update(dice=round(dice, 4))

    elif qformat == "spatial_landmarks":
        import numpy as np

        gt_pts = reference.get("gt_points")
        pred_ev = next((evidence[c] for c in valid_cites if evidence[c]["concept"] == "plax_landmarks"), None)
        if pred_ev and gt_pts and pred_ev["provenance"].get("artifact_path"):
            pred = np.load(pred_ev["provenance"]["artifact_path"])["points"]
            errs = []
            for row in gt_pts:
                p_sub = pred[row["indices"]]
                if not np.isfinite(p_sub).all():
                    continue
                g_sub = np.asarray(row["points"], dtype=float)
                d_fwd = float(np.linalg.norm(p_sub - g_sub, axis=-1).mean())
                d_rev = float(np.linalg.norm(p_sub - g_sub[::-1], axis=-1).mean())
                errs.append(min(d_fwd, d_rev))
            if errs:
                mpe = float(np.mean(errs))
                correct = mpe <= 20.0
                soft_score = math.exp(-mpe / 20.0)
                detail.update(mean_point_error_px=round(mpe, 2), n_valid_calipers=len(errs), n_total_calipers=len(gt_pts))
            else:
                correct = False
                soft_score = 0.0
                detail.update(mean_point_error_px=None, n_valid_calipers=0, n_total_calipers=len(gt_pts))

    res = {
        "qa_id": reference["qa_id"],
        "task_id": reference["task_id"],
        "category": reference["category"],
        "question_format": qformat,
        "correct": bool(correct),
        "soft_score": round(float(soft_score), 4) if soft_score is not None else None,
        "abs_error": round(float(abs_error), 4) if abs_error is not None else None,
        "citation_grounded": bool(citation_grounded),
        "concept_grounded": bool(concept_grounded),
        "evidence_grounded": bool(grounded),
        "strict_correct": bool(correct and grounded),
        "controller_stop": bool(episode.get("controller_stop", False)),
        "missing_episode": False,
        "detail": detail,
        "metrics": episode.get("metrics", {}),
    }
    res["grpo_reward"] = compute_harness_grpo_reward(episode, res)
    return res


HELD_OUT_STUDY_TASKS = frozenset({
    "D_RWT", "G_TAPSE_ABN", "C_LEFT_REMODEL", "S_RV_DIL", "U_COARCTATION", "U_PVL",
})
HELD_OUT_TEXT_TASKS = frozenset({"T_CO_CI", "T_HF_PHENOTYPE"})
ALL_HELD_OUT_TASKS = HELD_OUT_STUDY_TASKS | HELD_OUT_TEXT_TASKS


def aggregate_evaluations(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        k = len(rows)
        errs = [r["abs_error"] for r in rows if r.get("abs_error") is not None]
        return {
            "n": k,
            "n_missing": sum(1 for r in rows if r.get("missing_episode")),
            "accuracy": round(sum(r["correct"] for r in rows) / k, 4),
            "strict_accuracy": round(sum(r["strict_correct"] for r in rows) / k, 4),
            "grounded_rate": round(sum(r["evidence_grounded"] for r in rows) / k, 4),
            "citation_grounded_rate": round(sum(r.get("citation_grounded", r["evidence_grounded"]) for r in rows) / k, 4),
            "concept_grounded_rate": round(sum(r.get("concept_grounded", r["evidence_grounded"]) for r in rows) / k, 4),
            "mean_soft_score": round(sum((r["soft_score"] or 0.0) for r in rows) / k, 4),
            "mean_grpo_reward": round(sum(r["grpo_reward"]["total_reward"] for r in rows) / k, 4),
            "mean_tool_calls": round(sum(r["metrics"].get("tool_calls", 0) for r in rows) / k, 2),
            "mean_invalid_calls": round(sum(r["metrics"].get("invalid_calls", 0) for r in rows) / k, 2),
            "mean_wall_s": round(sum(r["metrics"].get("wall_seconds", 0.0) for r in rows) / k, 2),
            "mean_prompt_tokens": round(sum(r["metrics"].get("prompt_tokens", 0) for r in rows) / k, 1),
            "mean_completion_tokens": round(sum(r["metrics"].get("completion_tokens", 0) for r in rows) / k, 1),
            **({"mean_abs_error": round(sum(errs) / len(errs), 4), "n_numeric": len(errs)} if errs else {}),
        }

    by_cat = collections.defaultdict(list)
    by_fmt = collections.defaultdict(list)
    by_task = collections.defaultdict(list)
    by_seen = collections.defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
        fmt_key = "abstention" if r["category"] in ("abstention_unsupported", "text_modality_abstention") else r["question_format"]
        by_fmt[fmt_key].append(r)
        by_task[r["task_id"]].append(r)
        by_seen["held_out_unseen" if r["task_id"] in ALL_HELD_OUT_TASKS else "seen"].append(r)

    task_summary = {}
    for k, v in sorted(by_task.items()):
        errs = [r["abs_error"] for r in v if r.get("abs_error") is not None]
        unit = next(((r.get("detail") or {}).get("gt_unit") for r in v if (r.get("detail") or {}).get("gt_unit")), None)
        entry: dict[str, Any] = {
            "n": len(v),
            "acc": round(sum(r["correct"] for r in v) / len(v), 4),
            "strict_acc": round(sum(r["strict_correct"] for r in v) / len(v), 4),
            "held_out_unseen": k in ALL_HELD_OUT_TASKS,
        }
        if errs:
            entry["mae"] = round(sum(errs) / len(errs), 4)
            entry["n_numeric"] = len(errs)
            if unit:
                entry["unit"] = unit
        task_summary[k] = entry

    return {
        "overall": _stats(results),
        "by_seen_unseen": {k: _stats(v) for k, v in sorted(by_seen.items())},
        "by_category": {k: _stats(v) for k, v in sorted(by_cat.items())},
        "by_format": {k: _stats(v) for k, v in sorted(by_fmt.items())},
        "by_task": task_summary,
    }


def flip_matrix(base_results: list[dict[str, Any]], new_results: list[dict[str, Any]], *, metric_key: str = "correct") -> dict[str, Any]:
    a = {r["qa_id"]: r for r in base_results}
    b = {r["qa_id"]: r for r in new_results}
    common = sorted(set(a) & set(b))
    w2r, r2w, both_r, both_w = 0, 0, 0, 0
    w2r_by_cat = collections.Counter()
    r2w_by_cat = collections.Counter()
    for qid in common:
        ca, cb = bool(a[qid][metric_key]), bool(b[qid][metric_key])
        cat = a[qid]["category"]
        if not ca and cb:
            w2r += 1
            w2r_by_cat[cat] += 1
        elif ca and not cb:
            r2w += 1
            r2w_by_cat[cat] += 1
        elif ca and cb:
            both_r += 1
        else:
            both_w += 1
    return {
        "n_paired": len(common),
        "base_acc": round((both_r + r2w) / max(1, len(common)), 4),
        "new_acc": round((both_r + w2r) / max(1, len(common)), 4),
        "delta_pp": round(100.0 * (w2r - r2w) / max(1, len(common)), 2),
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "both_right": both_r,
        "both_wrong": both_w,
        "net_gain": w2r - r2w,
        "w2r_by_category": dict(w2r_by_cat),
        "r2w_by_category": dict(r2w_by_cat),
    }


evaluate_episode_v2 = evaluate_episode
