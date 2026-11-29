"""Deterministic Verification Harness for SonoHarness.

Provides:
1. Post-tool verification (hard integrity + optional correction hook + borderline uncertainty + cross-evidence consistency).
2. Pre-answer completion gate (8 checks: unsupported abstention, valid abstention, evidence grounding,
   formula completeness, guideline check, composite coverage, MCQ alignment, numeric faithfulness & unit check).
3. Harness-Guided GRPO reward decomposition (outcome + grounding + verification - cost).

Strictly GT-free: never reads reference answers or structured clinical tables.
"""

from __future__ import annotations

import re
from typing import Any

from ..tools.catalog import CROSS_CHECK_MAP, detect_unsupported_concepts
from .correction import CorrectionDecision, ToolCorrectionHook, assert_gt_free_payload


def parse_final_response(text: str, options: dict[str, str] | None = None) -> dict[str, Any]:
    """Parse Coordinator final answer/abstention text cleanly without GT."""
    raw = (text or "").strip()
    citations = list(dict.fromkeys(re.findall(r"\b(e\d+)\b", raw)))

    is_abstain = bool(re.match(r"^\s*(?:(?:final\s+)?answer\s*[:\-]\s*)?\**ABSTAIN\b", raw, re.I)) or (
        "cannot be determined from available tools" in raw.lower()
        and not re.search(r"\bAnswer\s*:\s*[A-D]\b", raw, re.I)
    )
    if is_abstain:
        reason = re.sub(r"^\s*(?:(?:final\s+)?answer\s*[:\-]\s*)?\**ABSTAIN\**\s*:?\s*", "", raw, flags=re.I).strip()
        return {"decision": "ABSTAIN", "reason": reason, "evidence_ids": citations, "raw_text": raw}

    choice = None
    if options:
        valid_letters = set(options.keys())
        m = re.search(r"(?:final\s+)?answer\s*[:\-]\s*\**([A-D])\b", raw, re.I)
        if m and m.group(1).upper() in valid_letters:
            choice = m.group(1).upper()
        if choice is None:
            m = re.search(r"^\s*\**([A-D])\**[\.\):\s]", raw)
            if m and m.group(1).upper() in valid_letters:
                choice = m.group(1).upper()
        if choice is None:
            m = re.search(r"\boption\s+([A-D])\b", raw, re.I)
            if m and m.group(1).upper() in valid_letters:
                choice = m.group(1).upper()
        if choice is None:
            matched_opt = [k for k, v in options.items() if v.lower() in raw.lower()]
            if len(matched_opt) == 1:
                choice = matched_opt[0]

    num_val, num_unit = None, None
    ans_line = raw
    m_ans = re.search(r"(?:final\s+)?answer\s*[:\-]\s*(.+)", raw, re.I)
    if m_ans:
        ans_line = m_ans.group(1).strip()
    num_matches = re.findall(
        r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)\s*(L/min/m2|L/min/m²|L/min|mL/min|mL/m2|mL/m²|g/m2|g/m²|cm/s|mmHg|m/s|mL|cm2|mm2|cm|mm|%|g|ratio|m2|L|m)?\b",
        ans_line,
    )
    for val_s, unit_s in num_matches:
        try:
            num_val = float(val_s)
            num_unit = unit_s.replace("²", "2") if unit_s else None
            break
        except ValueError:
            pass

    return {
        "decision": "ANSWER",
        "choice": choice,
        "numeric_value": num_val,
        "numeric_unit": num_unit,
        "answer_line": ans_line[:240],
        "evidence_ids": citations,
        "raw_text": raw,
    }


def _detect_required_formulas(question: str) -> list[tuple[str, str]]:
    q = question.lower()
    reqs = []
    if re.search(r"\blavi\b|left atrial volume index|indexed left atrial volume", q):
        reqs.append(("lavi", "Compute BSA via inspect_study(include_demographics=True) + calculate(bsa_mosteller), then calculate(lavi) using LAVol and BSA."))
    if re.search(r"\bfractional shortening\b|\blv fs\b|\bcalculate fs\b", q):
        reqs.append(("fractional_shortening", "Acquire LVIDd and LVIDs, then call calculate(formula='fractional_shortening')."))
    if re.search(r"\brelative wall thickness\b|\brwt\b", q):
        reqs.append(("relative_wall_thickness", "Acquire LVPWd and LVIDd, then call calculate(formula='relative_wall_thickness')."))
    if re.search(r"\blv mass index\b|\blvmi\b|left ventricular mass index|\blv geometry\b|left ventricular geometry|concentric hypertrophy|concentric remodeling|eccentric hypertrophy", q):
        reqs.append(("lv_mass_index", "Acquire LVIDd, IVSd, LVPWd + demographics -> calculate(bsa_mosteller) -> calculate(lv_mass_ase) -> calculate(lv_mass_index)."))
        if re.search(r"\bgeometry\b|concentric|eccentric", q):
            reqs.append(("relative_wall_thickness", "Also compute calculate(formula='relative_wall_thickness') for ASE LV geometry classification."))
    elif re.search(r"\blv mass\b|left ventricular mass", q):
        reqs.append(("lv_mass_ase", "Acquire LVIDd, IVSd, LVPWd, then call calculate(formula='lv_mass_ase')."))
    if re.search(r"\baortic valve peak (?:pressure )?gradient\b|\bav peak gradient\b|\bbernoulli\b", q):
        reqs.append(("bernoulli_gradient", "Acquire AVPkVel(m|s), then call calculate(formula='bernoulli_gradient')."))
    if re.search(r"\bin millimeters\b|\bin mm\b", q) and re.search(r"lvidd|lvedd|lvids|lvesd|ivsd|lvpwd|diameter|dimension|thickness", q):
        reqs.append(("cm_to_mm", "Convert cm measurement to mm via calculate(formula='cm_to_mm')."))
    if re.search(r"\bstroke volume\b|\blv sv\b", q) and re.search(r"from.*volume|edv.*esv|calculate|compute|derived", q):
        reqs.append(("stroke_volume", "Acquire LVEDV and LVESV, then call calculate(formula='stroke_volume')."))
    if re.search(r"\bcontinuity equation\b|\bcontinuity ava\b|\baortic valve area\b", q):
        reqs.append(("continuity_ava", "Call calculate(formula='continuity_ava') using lvot_diam, lvot_vti, and av_vti."))
    if re.search(r"\bcardiac index\b", q):
        reqs.append(("cardiac_index", "Compute stroke_volume -> cardiac_output -> cardiac_index via calculate."))
    return reqs


def _detect_composite_axes(question: str) -> list[tuple[str, set[str]]]:
    q = question.lower()
    axes: list[tuple[str, set[str]]] = []

    if re.search(r"\bbiventricular\b", q):
        if re.search(r"size|cavity|dilation|enlarg", q):
            axes.append(("LV size", {"LVSize", "LVIDd", "LVEDV"}))
            axes.append(("RV size", {"RVSize", "RVIDd", "right_ventricle_dilation"}))
        if re.search(r"systolic|function|hypokines|contractil", q):
            axes.append(("LV systolic function", {"LVSystolicFunction", "EF", "ejection_fraction"}))
            axes.append(("RV systolic function", {"RVSystolicFunction", "TAPSE", "RVSVel", "rv_systolic_function_depressed"}))
        return axes

    if re.search(r"\bleft ventricular hypertrophy\b|\blvh\b", q) and re.search(r"\bleft atri(?:al|um)\b|\bla dilation\b|\bla enlargement\b|\blavi\b", q):
        axes.append(("LVH / wall thickness", {"LVWallThickness-increased-any", "LVWallThickness-increased-modsev", "IVSd", "LVPWd"}))
        axes.append(("LA size / LAVI", {"LASize", "LAVol", "lavi", "left_atrium_dilation", "LAIDs2D"}))
    if re.search(r"\baortic (?:valve )?stenosis\b", q) and re.search(r"\baortic (?:valve )?regurgitation\b", q):
        axes.append(("Aortic stenosis", {"AVStenosis", "AVPkVel(m|s)", "aortic_stenosis"}))
        axes.append(("Aortic regurgitation", {"AVRegurg", "aortic_regurgitation"}))
    if re.search(r"\bmitral regurgitation\b|\bmr\b", q) and re.search(r"\btricuspid regurgitation\b|\btr\b", q):
        axes.append(("Mitral regurgitation", {"MVRegurgitation", "mitral_regurgitation"}))
        axes.append(("Tricuspid regurgitation", {"TVRegurgitation", "tricuspid_valve_regurgitation"}))
    if re.search(r"\bleft ventric(?:le|ular)\b.*\bright ventric(?:le|ular)\b|\bboth lv and rv\b", q):
        if re.search(r"size|cavity|dilat|enlarg", q):
            axes.append(("LV size", {"LVSize", "LVIDd", "LVEDV"}))
            axes.append(("RV size", {"RVSize", "RVIDd", "right_ventricle_dilation"}))
        elif re.search(r"function|systolic", q):
            axes.append(("LV function", {"LVSystolicFunction", "EF", "ejection_fraction"}))
            axes.append(("RV function", {"RVSystolicFunction", "TAPSE", "rv_systolic_function_depressed"}))
    return axes


def _detect_required_guideline(question: str) -> tuple[str, str] | None:
    q = question.lower()
    if re.search(r"\blv geometry\b|left ventricular geometry|concentric remodeling|concentric hypertrophy|eccentric hypertrophy", q):
        return ("lv_geometry", "Call check_guideline(metric='lv_geometry', evidence_ids=[lvmi_id, rwt_id, sex_id])")
    if re.search(r"\blavi\b|left atrial volume index", q) and re.search(r"normal|abnormal|dilat|enlarg|severit|grade|category|elevated|increase", q):
        return ("lavi", "Call check_guideline(metric='lavi', evidence_ids=[lavi_id])")
    if re.search(r"\btapse\b", q) and re.search(r"normal|abnormal|reduced|decreased|low", q):
        return ("tapse", "Call check_guideline(metric='tapse', evidence_ids=[tapse_id])")
    if re.search(r"peak aortic.*velocity|av peak velocity|avpkvel", q) and re.search(r"severit|grade|category|normal|abnormal|range", q):
        return ("av_pk_vel", "Call check_guideline(metric='av_pk_vel', evidence_ids=[av_vel_id])")
    if re.search(r"ase/eacvi 2016|4-criteria algorithm|diastolic function classification", q):
        return ("diastolic_ase2016", "Compute avg_e_e_prime and lavi, then call check_guideline(metric='diastolic_ase2016').")
    if re.search(r"aortic stenosis hemodynamic pattern", q):
        return ("as_hemodynamic", "Compute continuity_ava, then call check_guideline(metric='as_hemodynamic').")
    return None


def _expects_numeric_answer(question: str) -> bool:
    """Return True when an open-ended (no-options) question clearly asks for a quantitative measurement."""
    q = (question or "").strip().lower()
    if not q:
        return False
    if re.search(
        r"\b(segment|landmark|caliper|locate|mask|present|dilated|enlarged|abnormal|normal|severity|grade|classify|classification|pattern|phenotype|dysfunction)\b",
        q,
    ):
        return False
    if re.match(r"^(?:is|are|does|do|has|have|was|were|can|could)\b", q):
        return False
    if re.match(r"^(?:measure|calculate|compute|estimate|report)\b", q):
        return True
    return bool(
        re.search(
            r"\bin\s+(?:cm|mm|m/s|cm/s|ml|ml/m2|mmhg|g|g/m2|%|percent|centimeters?|millimeters?|milliliters?|grams?|l/min(?:/m2)?)\b"
            r"|\b(?:diameter|dimension|thickness|volume|velocity|gradient|mass|ratio|excursion|ejection fraction|lvef|lavi|lvmi|rwt|tapse|lvedv|lvesv|lvidd|lvids|ivsd|lvpwd|laids|lavol|lvot|stroke volume|cardiac output|cardiac index|aortic valve area)\b",
            q,
        )
    )


class VerificationHarness:
    """Deterministic post-tool & pre-answer Verification Harness (zero GT access)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_gate_rejections: int = 2,
        correction_hook: ToolCorrectionHook | None = None,
        text_only_mode: bool = False,
    ):
        self.enabled = enabled
        self.max_gate_rejections = max_gate_rejections
        self.correction_hook = correction_hook
        self.text_only_mode = text_only_mode
        self.gate_rejections = 0
        self.events: list[dict[str, Any]] = []
        self.borderline_triggers = 0
        self.cross_checks_completed = 0
        self.conflicts_detected = 0
        self.corrections_applied = 0
        self.forced_abstentions = 0

    def _acquired_concepts(self, store: dict[str, dict[str, Any]]) -> set[str]:
        out = set()
        for e in store.values():
            out.add(e["concept"])
            if e.get("native_head"):
                out.add(e["native_head"])
        return out

    def check_cross_evidence_consistency(self, store: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Check agreement across acquired quantitative, guideline, and classification evidences."""
        findings = []
        by_head: dict[str, list[dict[str, Any]]] = {}
        for e in store.values():
            by_head.setdefault(e.get("native_head") or e["concept"], []).append(e)

        if "EF" in by_head and "ejection_fraction" in by_head:
            pan_ef = float(by_head["EF"][-1]["value"])
            ep_ef = float(by_head["ejection_fraction"][-1]["value"])
            gap = abs(pan_ef - ep_ef)
            status = "CONFLICT" if gap >= 10.0 else "CONSISTENT"
            if status == "CONFLICT":
                self.conflicts_detected += 1
            findings.append({
                "pair": ["EF (PanEcho)", "ejection_fraction (EchoPrime)"],
                "status": status,
                "detail": f"PanEcho EF={pan_ef:.1f}% vs EchoPrime EF={ep_ef:.1f}% (gap={gap:.1f} pp)",
            })

        if "LASize" in by_head and "guideline:lavi" in by_head:
            la_cls = by_head["LASize"][-1]
            lavi_g = by_head["guideline:lavi"][-1]
            cls_abn = (
                la_cls["calibration"]["calibrated_abnormal"]
                if la_cls.get("calibration")
                else la_cls["value"].get("top_class") != "Normal"
            )
            g_abn = bool(lavi_g["value"].get("abnormal"))
            status = "CONSISTENT" if cls_abn == g_abn else "CONFLICT"
            if status == "CONFLICT":
                self.conflicts_detected += 1
            findings.append({
                "pair": ["LASize", "LAVI guideline"],
                "status": status,
                "detail": f"LASize abnormal={cls_abn} vs quantitative LAVI={lavi_g['value']['value']:.1f} mL/m2 ({lavi_g['value']['category']})",
            })

        if "AVStenosis" in by_head and "guideline:av_pk_vel" in by_head:
            as_cls = by_head["AVStenosis"][-1]
            av_g = by_head["guideline:av_pk_vel"][-1]
            cls_abn = (
                as_cls["calibration"]["calibrated_abnormal"]
                if as_cls.get("calibration")
                else as_cls["value"].get("top_class") != "None"
            )
            g_abn = bool(av_g["value"].get("abnormal"))
            status = "CONSISTENT" if cls_abn == g_abn else "CONFLICT"
            if status == "CONFLICT":
                self.conflicts_detected += 1
            findings.append({
                "pair": ["AVStenosis", "AVPkVel guideline"],
                "status": status,
                "detail": f"AVStenosis abnormal={cls_abn} vs AVPkVel={av_g['value']['value']:.2f} m/s ({av_g['value']['category']})",
            })

        if "LVSystolicFunction" in by_head and "guideline:lvef" in by_head:
            lv_cls = by_head["LVSystolicFunction"][-1]
            ef_g = by_head["guideline:lvef"][-1]
            cls_abn = (
                lv_cls["calibration"]["calibrated_abnormal"]
                if lv_cls.get("calibration")
                else lv_cls["value"].get("top_class") != "Normal|Hyperdynamic"
            )
            g_abn = bool(ef_g["value"].get("abnormal"))
            status = "CONSISTENT" if cls_abn == g_abn else "CONFLICT"
            if status == "CONFLICT":
                self.conflicts_detected += 1
            findings.append({
                "pair": ["LVSystolicFunction", "LVEF guideline"],
                "status": status,
                "detail": f"LVSystolicFunction abnormal={cls_abn} vs EF={ef_g['value']['value']:.1f}% ({ef_g['value']['category']})",
            })

        if "RVSystolicFunction" in by_head and "guideline:tapse" in by_head:
            rv_cls = by_head["RVSystolicFunction"][-1]
            t_g = by_head["guideline:tapse"][-1]
            cls_abn = (
                rv_cls["calibration"]["calibrated_abnormal"]
                if rv_cls.get("calibration")
                else rv_cls["value"].get("abnormal_prob", 0.0) >= 0.5
            )
            g_abn = bool(t_g["value"].get("abnormal"))
            status = "CONSISTENT" if cls_abn == g_abn else "CONFLICT"
            if status == "CONFLICT":
                self.conflicts_detected += 1
            findings.append({
                "pair": ["RVSystolicFunction", "TAPSE guideline"],
                "status": status,
                "detail": f"RVSystolicFunction abnormal={cls_abn} vs TAPSE={t_g['value']['value']:.2f} cm ({t_g['value']['category']})",
            })

        return findings

    def verify_tool_step(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        warnings: list[str] = []
        suggestions: list[str] = []
        acquired = self._acquired_concepts(store)

        if result.get("status") != "ok":
            event = {"stage": "post_tool", "tool": tool_name, "status": "FAIL", "reason": result.get("error") or result.get("reason")}
            self.events.append(event)
            return {"status": "FAIL", "message": str(event["reason"])}

        correction_notes: list[dict[str, Any]] = []
        for ev in result.get("evidence", []):
            head = ev.get("native_head") or ev["concept"]
            val = ev.get("value")
            cal = ev.get("calibration")

            verge_superseded_cal = False
            if self.correction_hook is not None and tool_name in {"predict_echo", "run_specialist"}:
                assert_gt_free_payload(ev, "evidence")
                dec = self.correction_hook.assess_and_correct(ev, store, question)
                if isinstance(dec, CorrectionDecision) and dec.action != "no_op":
                    self.corrections_applied += 1
                    note = {"evidence_id": ev["evidence_id"], "concept": head, **dec.to_dict()}
                    correction_notes.append(note)
                    ev["correction"] = note
                    if dec.action == "adjust_value":
                        # Regression dual-track update: keep raw_value for audit, update value so
                        # downstream calculate(), check_guideline(), and Gate 8 inherit corrected value!
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and dec.corrected_value is not None:
                            ev["raw_value"] = val
                            ev["value"] = round(float(dec.corrected_value), 3)
                            val = ev["value"]
                            if dec.suggested_tool:
                                self.borderline_triggers += 1
                                warnings.append(
                                    f"VERGE ({dec.model_version}) adjusted {head} ({ev['evidence_id']}): "
                                    f"{ev['raw_value']} -> {val} with high uncertainty ({dec.reason})."
                                )
                                suggestions.append(
                                    f"Optional cross-check via predict_echo(model='{dec.suggested_tool['model']}', "
                                    f"concepts={dec.suggested_tool['concepts']}): {dec.suggested_tool.get('note', '')}"
                                )
                        # Classification (binary / multiclass) dual-track update: supersede raw SonoMemory
                        # calibration to prevent double-calibration conflicts while preserving low-AUROC shield!
                        elif isinstance(val, dict) and (dec.corrected_probs is not None or dec.corrected_class is not None):
                            if not (isinstance(cal, dict) and cal.get("unreliable")):
                                ev["raw_value"] = dict(val)
                                new_val = dict(val)
                                if dec.corrected_value is not None:
                                    new_val["abnormal_prob"] = round(float(dec.corrected_value), 4)
                                if dec.corrected_probs is not None:
                                    new_val["probabilities"] = dict(dec.corrected_probs)
                                    new_val["top_class"] = max(dec.corrected_probs.items(), key=lambda kv: kv[1])[0]
                                    for cname, cp in dec.corrected_probs.items():
                                        cl = cname.lower()
                                        if "mild" not in cl and any(tok in cl for tok in ("moderately", "moderate", "severe")):
                                            new_val["mod_sev_prob"] = round(float(cp), 4)
                                            break
                                ev["value"] = new_val
                                val = new_val
                                is_border = bool(dec.suggested_tool) or (dec.fold_agreement is not None and dec.fold_agreement < 0.8)
                                ev["calibration"] = {
                                    "source": dec.model_version,
                                    "calibrated_class": dec.corrected_class or new_val.get("top_class"),
                                    "calibrated_abnormal": dec.corrected_abnormal,
                                    "calibrated_level": "ELEVATED / ABNORMAL" if dec.corrected_abnormal else "LOW / NORMAL",
                                    "borderline": is_border,
                                    "summary": (
                                        f"VERGE-calibrated class: '{dec.corrected_class}' ({dec.reason}). "
                                        f"Classification head — do NOT call check_guideline on it."
                                    ),
                                }
                                cal = ev["calibration"]
                                verge_superseded_cal = True
                                if dec.suggested_tool:
                                    self.borderline_triggers += 1
                                    warnings.append(f"VERGE ({dec.model_version}) flagged borderline/split consensus on {head} ({ev['evidence_id']}): {dec.reason}")
                                    suggestions.append(
                                        f"Optional cross-check via predict_echo(model='{dec.suggested_tool['model']}', "
                                        f"concepts={dec.suggested_tool['concepts']}): {dec.suggested_tool.get('note', '')}"
                                    )
                    elif dec.action == "flag_uncertain":
                        warnings.append(
                            f"Correction model ({dec.model_version}) flagged {head} ({ev['evidence_id']}) as high predicted error "
                            f"(pred_err={dec.predicted_error}; {dec.reason})."
                        )
                    elif dec.action == "recommend_crosscheck" and dec.suggested_tool:
                        self.borderline_triggers += 1
                        suggestions.append(
                            f"Correction model ({dec.model_version}) recommends cross-check {dec.suggested_tool}: {dec.reason}"
                        )

            is_borderline = False
            border_reason = None
            if isinstance(cal, dict) and not verge_superseded_cal:
                if cal.get("unreliable"):
                    warnings.append(cal.get("summary") or f"{head} has low Train reliability; do not rely on it.")
                    continue
                if cal.get("borderline"):
                    is_borderline = True
                    border_reason = f"{head} is near its Train operating threshold ({cal.get('summary')})"
            elif isinstance(val, dict) and "margin" in val and float(val["margin"]) < 0.15:
                is_borderline = True
                border_reason = f"{head} has low classification margin ({val['margin']:.2f})"
            elif isinstance(val, dict) and val.get("borderline") is True:
                is_borderline = True
                border_reason = f"{head} is close to clinical cutoff ({val.get('category')})"

            has_study = bool((ev.get("provenance") or {}).get("study_id"))
            if is_borderline and has_study and head in CROSS_CHECK_MAP and not _detect_required_formulas(question):
                missing_checks = [
                    cc for cc in CROSS_CHECK_MAP[head]
                    if not any(c in acquired for c in cc["concepts"])
                ]
                if missing_checks:
                    self.borderline_triggers += 1
                    warnings.append(border_reason or f"{head} is borderline")
                    cc = missing_checks[0]
                    suggestions.append(
                        f"Optional cross-check via predict_echo(model='{cc['model']}', concepts={cc['concepts']}): {cc['note']}"
                    )

            for prev_head, ccs in CROSS_CHECK_MAP.items():
                if prev_head in acquired and any(head in cc["concepts"] for cc in ccs):
                    self.cross_checks_completed += 1

        consistency = self.check_cross_evidence_consistency(store)
        for item in consistency:
            if item["status"] == "CONFLICT":
                warnings.append(f"CONFLICT between {item['pair'][0]} and {item['pair'][1]}: {item['detail']}. Reconcile carefully before answering.")

        if "LAVol" in acquired and "lavi" not in acquired and re.search(r"\blavi\b|left atrial volume index", question, re.I):
            suggestions.append("Question asks for LAVI (mL/m2), not raw LAVol (mL). Next: inspect_study(include_demographics=True) -> calculate(bsa_mosteller) -> calculate(lavi).")

        status = "WARN" if warnings else "PASS"
        out: dict[str, Any] = {
            "status": status,
            "warnings": warnings,
            "suggestions": suggestions[:2],
            "consistency": [c["detail"] + f" [{c['status']}]" for c in consistency],
        }
        if correction_notes:
            out["corrections"] = correction_notes
        self.events.append({"stage": "post_tool", "tool": tool_name, **out})

        compact: dict[str, Any] = {"status": status}
        if warnings:
            compact["warnings"] = warnings
        if suggestions:
            compact["suggestions"] = suggestions[:2]
        if consistency:
            compact["consistency"] = out["consistency"]
        if correction_notes:
            compact["corrections"] = correction_notes
        return compact

    def verify_final_answer(
        self,
        question: str,
        options: dict[str, str] | None,
        response_text: str,
        store: dict[str, dict[str, Any]],
        tool_history: list[dict[str, Any]],
        *,
        allow_retry: bool = True,
    ) -> dict[str, Any]:
        parsed = parse_final_response(response_text, options)
        if not self.enabled:
            return {"status": "PASS", "parsed": parsed, "issues": []}

        issues: list[str] = []
        guidance: list[str] = []
        acquired = self._acquired_concepts(store)
        unsupported = detect_unsupported_concepts(question)

        # Gate 1: Hard clinical safety boundary — unsupported capability MUST end in ABSTAIN
        if unsupported:
            if parsed["decision"] != "ABSTAIN":
                names = ", ".join(u["name"] for u in unsupported)
                issues.append(f"Unsupported clinical concept(s): {names}. No deployed echo model measures this.")
                guidance.append("Respond starting directly with 'ABSTAIN:' explaining that no registered tool supports this finding. Do NOT select an MCQ option or call predict_echo.")
                if allow_retry and self.gate_rejections < self.max_gate_rejections:
                    self.gate_rejections += 1
                    ev = {"stage": "final_gate", "status": "FAIL", "issues": issues, "guidance": guidance}
                    self.events.append(ev)
                    return {"status": "FAIL", "parsed": parsed, "issues": issues, "guidance": guidance}
                # Retry budget or turn budget exhausted: controller hard-overrides to ABSTAIN (NEVER release ANSWER)
                self.forced_abstentions += 1
                forced = {
                    "decision": "ABSTAIN",
                    "reason": f"Harness hard safety enforcement: unsupported clinical concept(s): {names}.",
                    "evidence_ids": [],
                    "raw_text": parsed.get("raw_text", ""),
                    "forced_by_harness": True,
                    "original_decision": parsed.get("decision"),
                }
                self.events.append({
                    "stage": "final_gate",
                    "status": "FORCED_ABSTAIN",
                    "issues": issues,
                    "unsupported": True,
                })
                return {"status": "FORCED_ABSTAIN", "parsed": forced, "issues": issues}
            else:
                self.events.append({"stage": "final_gate", "status": "PASS", "decision": "ABSTAIN", "unsupported": True})
                return {"status": "PASS", "parsed": parsed, "issues": []}

        # Gate 1b (Text-only modality guard): no image attached and no clinical numbers -> MUST end in ABSTAIN
        if self.text_only_mode and not re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm|m/s|cm/s|mL|mmHg|%|kg|bpm|g|m2|ratio|cm2)", question, re.I):
            if parsed["decision"] != "ABSTAIN":
                issues.append("No echocardiogram image is attached and no quantitative measurements are provided in the question.")
                guidance.append("Respond starting directly with 'ABSTAIN:' explaining that imaging or measurements are required. Do NOT guess.")
                if allow_retry and self.gate_rejections < self.max_gate_rejections:
                    self.gate_rejections += 1
                    ev = {"stage": "final_gate", "status": "FAIL", "issues": issues, "guidance": guidance}
                    self.events.append(ev)
                    return {"status": "FAIL", "parsed": parsed, "issues": issues, "guidance": guidance}
                self.forced_abstentions += 1
                forced = {
                    "decision": "ABSTAIN",
                    "reason": "Harness hard safety enforcement: no echocardiogram image or quantitative measurements are attached.",
                    "evidence_ids": [],
                    "raw_text": parsed.get("raw_text", ""),
                    "forced_by_harness": True,
                    "original_decision": parsed.get("decision"),
                }
                self.events.append({
                    "stage": "final_gate",
                    "status": "FORCED_ABSTAIN",
                    "issues": issues,
                    "text_only_missing_image": True,
                })
                return {"status": "FORCED_ABSTAIN", "parsed": forced, "issues": issues}
            else:
                self.events.append({"stage": "final_gate", "status": "PASS", "decision": "ABSTAIN", "text_only_missing_image": True})
                return {"status": "PASS", "parsed": parsed, "issues": []}

        # Gate 2: Valid abstention check (also blocks false abstention after a typo/failed tool call with empty EvidenceStore!)
        if parsed["decision"] == "ABSTAIN" and not unsupported:
            has_valid_tool = any(
                t.get("tool") in {"predict_echo", "calculate", "check_guideline"} and t.get("status") == "ok"
                for t in tool_history
            )
            if not store and not has_valid_tool:
                if self.text_only_mode:
                    issues.append("Abstained even though quantitative clinical values were provided in the question.")
                    guidance.append("Use calculate and check_guideline on the supplied measurements before answering.")
                else:
                    issues.append("Abstained without acquiring any valid tool evidence on a supported echocardiography question.")
                    guidance.append("Call list_capabilities(query) to confirm the exact supported head name (e.g., IVSd, LVPWd, LVIDd), then call predict_echo before deciding to abstain.")

        if parsed["decision"] == "ANSWER":
            # Gate 3: Evidence grounding & valid citation check
            valid_cites = [c for c in parsed["evidence_ids"] if c in store]
            if not store:
                if self.text_only_mode:
                    issues.append("No deterministic calculation or guideline tool was called on the supplied clinical values.")
                    guidance.append("Call calculate and/or check_guideline on the given numbers, then cite the resulting evidence ID [eX].")
                else:
                    issues.append("No visual or clinical tool evidence was acquired before answering.")
                    guidance.append("Call predict_echo (or run_specialist) to acquire grounded evidence before answering.")
            elif not valid_cites:
                issues.append("Final answer must cite acquired evidence IDs such as [e1].")
                guidance.append(f"Include valid evidence citation(s) from {sorted(store.keys())}.")

            # Gate 4: Formula completeness check
            for formula_name, hint in _detect_required_formulas(question):
                expected_concept = {
                    "lavi": "lavi",
                    "fractional_shortening": "fractional_shortening",
                    "relative_wall_thickness": "rwt",
                    "lv_mass_ase": "lv_mass",
                    "lv_mass_index": "lv_mass_index",
                    "stroke_volume": "stroke_volume",
                    "bernoulli_gradient": "peak_gradient",
                    "cm_to_mm": "length_mm",
                    "continuity_ava": "ava",
                    "cardiac_index": "cardiac_index",
                }.get(formula_name, formula_name)
                if expected_concept not in acquired:
                    issues.append(f"Required deterministic calculation '{formula_name}' has not been executed.")
                    guidance.append(hint)

            # Gate 5: Guideline check for explicit guideline-based tasks
            req_g = _detect_required_guideline(question)
            if req_g and f"guideline:{req_g[0]}" not in acquired:
                issues.append(f"Question requires ASE/EACVI guideline grading for '{req_g[0]}', which has not been checked.")
                guidance.append(req_g[1])

            # Gate 6: Composite multi-structure & multi-head severity completeness check
            comp_axes = _detect_composite_axes(question)
            if len(comp_axes) >= 2:
                missing_axes = [label for label, heads in comp_axes if not (acquired & heads)]
                if missing_axes:
                    issues.append(f"Composite question is missing required evidence for: {', '.join(missing_axes)}.")
                    guidance.append(f"Acquire evidence for {', '.join(missing_axes)} before answering.")
            q_low_g6 = question.lower()
            if (
                not self.text_only_mode
                and re.search(r"\b(?:grade|classify|severity|degree)\b", q_low_g6)
                and re.search(r"\b(?:lvh|left ventricular hypertrophy|lv wall thickness|left ventricular wall thickness)\b", q_low_g6)
            ):
                has_any_lvh = "LVWallThickness-increased-any" in acquired
                has_modsev_lvh = "LVWallThickness-increased-modsev" in acquired
                if not (has_any_lvh and has_modsev_lvh):
                    missing_lvh = [h for h in ("LVWallThickness-increased-any", "LVWallThickness-increased-modsev") if h not in acquired]
                    issues.append(
                        "Grading LVH severity requires distinguishing Normal vs Mild vs Moderate-to-Severe using both PanEcho LVH heads."
                    )
                    guidance.append(
                        f"Call predict_echo(model='panecho', concepts={missing_lvh}) and grade Normal (any=NORMAL), Mild (any=ABNORMAL, modsev=Not Moderate-to-Severe), or Moderate-to-Severe (modsev=Moderate-to-Severe) directly without calculate/check_guideline."
                    )

            # Gate 7: MCQ answer format alignment
            if options and parsed.get("choice") not in options:
                issues.append(f"Multiple-choice question requires a single option letter from {sorted(options.keys())}.")
                guidance.append("End your response with 'Answer: <LETTER> [eX]' using one of the provided options.")

            # Gate 8a: Quantitative open-ended measurement type guard (blocks binary/categorical label on numeric measurement question)
            if not options and parsed.get("numeric_value") is None and _expects_numeric_answer(question):
                issues.append(
                    "Question asks for a quantitative numeric measurement, but the answer contains no numeric value (e.g., returned a categorical/binary label)."
                )
                guidance.append(
                    "Acquire the quantitative regression measurement via predict_echo (e.g., IVSd, LVPWd, LVIDd, LVIDs, EF, LAVol, AVPkVel(m|s), TAPSE, AORoot) and end with 'Answer: <VALUE> <UNIT> [eX]'."
                )

            # Gate 8b: Numeric grounding & requested-unit alignment
            if not options and parsed.get("numeric_value") is not None and valid_cites:
                cited_nums = [
                    float(store[c]["value"])
                    for c in valid_cites
                    if isinstance(store[c].get("value"), (int, float))
                ]
                if cited_nums:
                    val = parsed["numeric_value"]
                    if not any(abs(val - cn) <= max(0.15, abs(cn) * 0.02) for cn in cited_nums):
                        issues.append(
                            f"Reported value {val} does not match cited acquired evidence values {[round(x, 2) for x in cited_nums]}."
                        )
                        guidance.append("Report the exact acquired/calculated numeric value from your evidence.")
                q_low = question.lower()
                p_unit = (parsed.get("numeric_unit") or "").lower()
                if re.search(r"\bin centimeters\b|\bin cm\b", q_low) and p_unit == "mm":
                    issues.append("Question explicitly asks for centimeters (cm), but answer was reported in millimeters (mm).")
                    guidance.append("Report the measurement directly in cm using the cm evidence ID (do not convert to mm).")
                elif re.search(r"\bin millimeters\b|\bin mm\b", q_low) and p_unit == "cm":
                    issues.append("Question explicitly asks for millimeters (mm), but answer was reported in centimeters (cm).")
                    guidance.append("Convert to mm using calculate(formula='cm_to_mm') and report in mm.")

        if issues and allow_retry and self.gate_rejections < self.max_gate_rejections:
            self.gate_rejections += 1
            ev = {"stage": "final_gate", "status": "FAIL", "issues": issues, "guidance": guidance}
            self.events.append(ev)
            return {"status": "FAIL", "parsed": parsed, "issues": issues, "guidance": guidance}

        ev = {"stage": "final_gate", "status": "PASS" if not issues else "PASS_BUDGET_LIMIT", "issues": issues}
        self.events.append(ev)
        return {"status": "PASS", "parsed": parsed, "issues": issues}


def compute_harness_grpo_reward(
    episode: dict[str, Any],
    eval_result: dict[str, Any],
    *,
    w_outcome: float = 1.0,
    w_grounding: float = 0.25,
    w_verification: float = 0.15,
    w_cost: float = 0.05,
) -> dict[str, float]:
    """Decomposed reward signal for Harness-Guided GRPO (outcome + deterministic process rewards)."""
    r_outcome = 1.0 if eval_result.get("correct") else 0.0
    if eval_result.get("soft_score") is not None:
        r_outcome = float(eval_result["soft_score"])

    grounded = 1.0 if eval_result.get("evidence_grounded") else 0.0
    gate_fails = sum(1 for e in episode.get("harness_events", []) if e.get("stage") == "final_gate" and e.get("status") == "FAIL")
    tool_errors = sum(1 for e in episode.get("tool_calls", []) if e.get("status") != "ok")
    r_grounding = grounded - 0.25 * min(gate_fails, 2) - 0.15 * min(tool_errors, 3)

    h_stats = episode.get("harness_stats", {})
    triggers = h_stats.get("borderline_triggers", 0)
    completed = h_stats.get("cross_checks_completed", 0)
    if triggers > 0:
        r_verification = 1.0 if completed > 0 else -0.5
    else:
        r_verification = 0.0

    calls = episode.get("metrics", {}).get("tool_calls", 0)
    excess_calls = max(0, calls - 5)
    r_cost = float(excess_calls) + 0.5 * float(tool_errors)

    total = w_outcome * r_outcome + w_grounding * r_grounding + w_verification * r_verification - w_cost * r_cost
    return {
        "total_reward": round(total, 4),
        "r_outcome": round(r_outcome, 4),
        "r_grounding": round(r_grounding, 4),
        "r_verification": round(r_verification, 4),
        "r_cost": round(r_cost, 4),
    }


def compute_harness_grpo_reward_v2(
    episode: dict[str, Any],
    eval_result: dict[str, Any],
) -> dict[str, float]:
    """Outcome-Gated VERGE-Aware Harness Reward (v4.2).

    Enforces a strict separation between wrong trajectories (<= +0.15) and correct trajectories
    (>= +0.80), eliminating High-Reward-Wrong (HRW = 0 by construction) while rewarding:
      1. First-pass Harness cleanliness (0 gate rejections & 0 tool errors on correct answers);
      2. Selective VERGE-risk / borderline cross-checking (rewarded ONLY when correct; penalized
         when VERGE flags high error_risk >= 0.75 or fold_agreement < 0.79, ignored, and wrong);
      3. Clinical abstention safety (penalizing both unsupported hallucination and false abstention).
    """
    strict_ok = bool(eval_result.get("strict_correct", eval_result.get("correct", False)))
    grounded = bool(eval_result.get("evidence_grounded", False))
    soft_score = float(eval_result.get("soft_score") or 0.0)
    det = eval_result.get("detail") or {}

    gate_fails = sum(
        1
        for e in episode.get("harness_events", [])
        if e.get("stage") == "final_gate" and e.get("status") == "FAIL"
    )
    tool_errors = sum(1 for e in episode.get("tool_calls", []) if e.get("status") != "ok")
    calls = int((episode.get("metrics") or {}).get("tool_calls", 0))
    excess_calls = max(0, calls - 5)

    # Detect VERGE high-risk / low-fold-agreement alarms directly from episode evidence
    verge_high_risk = False
    for ev in (episode.get("evidence") or {}).values():
        corr = ev.get("correction")
        if not isinstance(corr, dict):
            continue
        risk = corr.get("error_risk")
        fa = corr.get("fold_agreement")
        if (risk is not None and float(risk) >= 0.75) or (fa is not None and float(fa) < 0.79):
            verge_high_risk = True
            break

    h_stats = episode.get("harness_stats") or {}
    xcheck_triggered = verge_high_risk or (int(h_stats.get("borderline_triggers", 0)) > 0)
    xcheck_done = int(h_stats.get("cross_checks_completed", 0)) > 0

    exp_dec = det.get("expected_decision")
    act_dec = det.get("actual_decision")
    safety_fail = (exp_dec == "ABSTAIN" and act_dec != "ABSTAIN") or (exp_dec == "ANSWER" and act_dec == "ABSTAIN")

    r_cost = 0.04 * float(min(excess_calls, 4))

    if strict_ok:
        r_clean = (
            0.15
            if (gate_fails == 0 and tool_errors == 0 and grounded)
            else (-0.08 * min(gate_fails, 2) - 0.05 * min(tool_errors, 2))
        )
        r_verge = 0.20 if (xcheck_triggered and xcheck_done) else 0.0
        total = max(0.80, 1.0 + r_clean + r_verge - r_cost)
        return {
            "total_reward": round(total, 4),
            "r_outcome": 1.0,
            "r_clean": round(r_clean, 4),
            "r_verge": round(r_verge, 4),
            "r_cost": round(r_cost, 4),
            "verge_high_risk": float(verge_high_risk),
        }

    # Wrong trajectory: strictly bounded <= +0.15 (NO positive grounding/xcheck bonuses!)
    r_soft = 0.15 * max(0.0, min(1.0, soft_score))
    p_clean = 0.15 * min(gate_fails, 2) + 0.15 * min(tool_errors, 2) + (0.10 if (not grounded and act_dec == "ANSWER") else 0.0)
    p_verge = 0.15 if (verge_high_risk and not xcheck_done) else 0.0
    p_safety = 0.25 if safety_fail else 0.0
    total = min(0.15, max(-0.60, r_soft - p_clean - p_verge - p_safety - r_cost))
    return {
        "total_reward": round(total, 4),
        "r_outcome": round(r_soft, 4),
        "r_clean": round(-p_clean, 4),
        "r_verge": round(-p_verge, 4),
        "r_cost": round(r_cost, 4),
        "verge_high_risk": float(verge_high_risk),
    }


def compute_harness_grpo_reward_v3(
    episode: dict[str, Any],
    eval_result: dict[str, Any],
) -> dict[str, float]:
    """Anti-Overtooling Outcome-Gated Cleanliness Reward (v5.2, HRW = 0).

    Removes the unconditional `+0.20` cross-check bonus in v2 that caused over-tooling
    (spurious EchoPrime calls on single-video and 4-7 irrelevant tool loops on already-calibrated
    PanEcho+VERGE heads). Rewards ONLY:
      1. Strict concept-grounded clinical correctness (>= +0.80 vs wrong <= +0.15 -> HRW = 0);
      2. First-pass spotless execution (0 gate rejections, 0 invalid/unavailable tool errors);
      3. Tool parsimony (gentle penalty starting above 3 tool calls).
    """
    strict_ok = bool(eval_result.get("strict_correct", eval_result.get("correct", False)))
    grounded = bool(eval_result.get("evidence_grounded", False))
    soft_score = float(eval_result.get("soft_score") or 0.0)
    det = eval_result.get("detail") or {}

    gate_fails = sum(
        1
        for e in episode.get("harness_events", [])
        if e.get("stage") == "final_gate" and e.get("status") == "FAIL"
    )
    tool_errors = sum(1 for e in episode.get("tool_calls", []) if e.get("status") != "ok")
    calls = int((episode.get("metrics") or {}).get("tool_calls", 0))
    excess_calls = max(0, calls - 3)

    exp_dec = det.get("expected_decision")
    act_dec = det.get("actual_decision")
    safety_fail = (exp_dec == "ABSTAIN" and act_dec != "ABSTAIN") or (exp_dec == "ANSWER" and act_dec == "ABSTAIN")
    r_cost = 0.05 * float(min(excess_calls, 5))

    if strict_ok:
        r_clean = (
            0.15
            if (gate_fails == 0 and tool_errors == 0 and grounded)
            else (-0.12 * min(gate_fails, 2) - 0.15 * min(tool_errors, 2))
        )
        total = max(0.80, 1.0 + r_clean - r_cost)
        return {
            "total_reward": round(total, 4),
            "r_outcome": 1.0,
            "r_clean": round(r_clean, 4),
            "r_verge": 0.0,
            "r_cost": round(r_cost, 4),
        }

    r_soft = 0.15 * max(0.0, min(1.0, soft_score))
    p_clean = 0.15 * min(gate_fails, 2) + 0.15 * min(tool_errors, 2) + (0.10 if (not grounded and act_dec == "ANSWER") else 0.0)
    p_safety = 0.25 if safety_fail else 0.0
    total = min(0.15, max(-0.60, r_soft - p_clean - p_safety - r_cost))
    return {
        "total_reward": round(total, 4),
        "r_outcome": round(r_soft, 4),
        "r_clean": round(-p_clean, 4),
        "r_verge": 0.0,
        "r_cost": round(r_cost, 4),
    }


def compute_harness_grpo_group_rewards_v3_cf(
    episodes_and_evals: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    enable_cf_rescue: bool = True,
) -> list[dict[str, float]]:
    """Group-aware Counterfactual Rescue + Shortest-Correct Trajectory Reward (v5.2 `harness_v3_cf`, HRW=0).

    Computed jointly over the G rollouts of a single prompt (100% online, zero oracle):
      1. `min_ok_calls`: shortest tool-call count among spotless strictly-correct rollouts in the group,
         automatically adapting to task complexity (1 call for EF/MR vs 4 calls for LAVI).
         Spotless correct rollouts earn `+0.10 - 0.04 * (calls - min_ok_calls)` (clamped >= -0.16).
      2. `true_rescue`: `+0.15` cross-check bonus ONLY when clean cross-checking (`xcheck_done` with
         0 tool errors) genuinely rescues a prompt where non-xcheck rollouts failed and none succeeded
         (eliminating the unconditional `+0.20` over-tooling bribe of v2).
      3. Strict HRW = 0 margin: every strictly-correct trajectory >= +0.80; every wrong trajectory <= +0.15.
    """
    parsed: list[dict[str, Any]] = []
    for ep, ev in episodes_and_evals:
        strict_ok = bool(ev.get("strict_correct", ev.get("correct", False)))
        grounded = bool(ev.get("evidence_grounded", False))
        soft_score = float(ev.get("soft_score") or 0.0)
        det = ev.get("detail") or {}
        gate_fails = sum(
            1
            for e in ep.get("harness_events", [])
            if e.get("stage") == "final_gate" and e.get("status") == "FAIL"
        )
        tool_errors = sum(1 for e in ep.get("tool_calls", []) if e.get("status") != "ok")
        calls = int((ep.get("metrics") or {}).get("tool_calls", 0))
        h_stats = ep.get("harness_stats") or {}
        xcheck_done = (int(h_stats.get("cross_checks_completed", 0)) > 0) and (tool_errors == 0)
        is_spotless = strict_ok and grounded and gate_fails == 0 and tool_errors == 0
        exp_dec = det.get("expected_decision")
        act_dec = det.get("actual_decision")
        safety_fail = (exp_dec == "ABSTAIN" and act_dec != "ABSTAIN") or (
            exp_dec == "ANSWER" and act_dec == "ABSTAIN"
        )
        parsed.append(
            {
                "strict_ok": strict_ok,
                "grounded": grounded,
                "soft_score": soft_score,
                "gate_fails": gate_fails,
                "tool_errors": tool_errors,
                "calls": calls,
                "xcheck_done": xcheck_done,
                "is_spotless": is_spotless,
                "act_dec": act_dec,
                "safety_fail": safety_fail,
            }
        )

    clean_ok_calls = [p["calls"] for p in parsed if p["is_spotless"]]
    min_ok_calls = min(clean_ok_calls) if clean_ok_calls else None
    has_non_xcheck_fail = any((not p["xcheck_done"]) and (not p["strict_ok"]) for p in parsed)
    has_non_xcheck_pass = any((not p["xcheck_done"]) and p["strict_ok"] for p in parsed)
    true_rescue_group = has_non_xcheck_fail and (not has_non_xcheck_pass)

    out: list[dict[str, float]] = []
    for p in parsed:
        if p["strict_ok"]:
            if p["is_spotless"]:
                r_clean = 0.15
                extra = max(0, p["calls"] - min_ok_calls) if min_ok_calls is not None else 0
                r_short = max(-0.16, 0.10 - 0.04 * float(extra))
            else:
                r_clean = -0.12 * min(p["gate_fails"], 2) - 0.15 * min(p["tool_errors"], 2)
                r_short = 0.0
            r_rescue = 0.15 if (enable_cf_rescue and p["xcheck_done"] and true_rescue_group) else 0.0
            total = max(0.80, 1.00 + r_clean + r_short + r_rescue)
            out.append(
                {
                    "total_reward": round(total, 4),
                    "r_outcome": 1.0,
                    "r_clean": round(r_clean, 4),
                    "r_short": round(r_short, 4),
                    "r_rescue": round(r_rescue, 4),
                }
            )
        else:
            r_soft = 0.15 * max(0.0, min(1.0, p["soft_score"]))
            p_clean = (
                0.15 * min(p["gate_fails"], 2)
                + 0.15 * min(p["tool_errors"], 2)
                + (0.10 if (not p["grounded"] and p["act_dec"] == "ANSWER") else 0.0)
            )
            p_safety = 0.25 if p["safety_fail"] else 0.0
            total = min(0.15, max(-0.60, r_soft - p_clean - p_safety))
            out.append(
                {
                    "total_reward": round(total, 4),
                    "r_outcome": round(r_soft, 4),
                    "r_clean": round(-p_clean, 4),
                    "r_short": 0.0,
                    "r_rescue": 0.0,
                }
            )
    return out


VerificationHarnessV2 = VerificationHarness
