"""Build Strictly Train-Only, Out-of-Fold Calibrated SFT Trajectories for SonoHarness.

Implements three clean subcommands:
1. `programmatic`: Executes REAL GT-isolated tools (`ToolRegistry` + `StudyCacheBackend` + 5-Fold
   Out-of-Fold `SonoMemory` + `VerificationHarness`) across seen Train tasks (Study, Single-Video,
   Spatial, Text Reasoning), including controlled Harness Gate recovery demonstrations. Every
   generated episode is verified offline by `evaluate_episode` (`strict_correct == True`).
2. `reject-sample`: Runs local Qwen3-8B on-policy on seen Train prompts using 5-Fold Out-of-Fold
   `SonoMemory` and keeps ONLY `strict_correct == True`, `invalid_calls == 0`, non-stopped traces.
3. `export`: Merges programmatic + rejection-sampled episodes into TWO verified LLaMA-Factory 0.9.5
   Qwen3 ShareGPT datasets (`sonoharness_sft_image_only.json` & `sonoharness_sft_image_text.json`),
   enforcing 0 Val/Test leakage, 0 held-out unseen tasks, 0 CJK, and exact ShareGPT role validation.

NEVER touches Val, Test, MIMICEchoQA, or held-out unseen tasks!
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sonoharness.core import StudyCacheBackend, run_episode
from sonoharness.eval import evaluate_episode
from sonoharness.memory import SonoMemory
from sonoharness.tools import ToolContext, build_default_registry

# Strictly held-out UNSEEN tasks excluded from ALL SFT & GRPO training (paper generalization test!)
HELD_OUT_UNSEEN_STUDY_TASKS = frozenset({
    "D_RWT",
    "G_TAPSE_ABN",
    "C_LEFT_REMODEL",
    "S_RV_DIL",
    "U_COARCTATION",
    "U_PVL",
})
HELD_OUT_UNSEEN_TEXT_TASKS = frozenset({
    "T_CO_CI",
    "T_HF_PHENOTYPE",
})
ALL_HELD_OUT_TASKS = HELD_OUT_UNSEEN_STUDY_TASKS | HELD_OUT_UNSEEN_TEXT_TASKS

# Direct measurement & binary/severity head map for programmatic golden chains (uses ONLY real tool outputs!)
DIRECT_HEAD = {
    "M_EF": "EF", "M_LVIDD": "LVIDd", "M_LVIDS": "LVIDs", "M_IVSD": "IVSd", "M_LVPWD": "LVPWd",
    "M_LAVOL": "LAVol", "M_LAIDS": "LAIDs2D", "M_LVOT": "LVOTDiam", "M_TAPSE": "TAPSE",
    "M_AV_VMAX": "AVPkVel(m|s)", "M_TR_GRAD": "TVPkGrad", "M_AOROOT": "AORoot",
    "M_EE_AVG": "E|EAvg", "M_LVEDV": "LVEDV", "M_LVESV": "LVESV",
}
BINARY_HEAD = {
    "B_LVH": "LVWallThickness-increased-any", "B_LA_DIL": "LASize", "B_RV_DIL": "RVSize",
    "B_RV_DYSF": "RVSystolicFunction", "B_RA_DIL": "RASize", "B_LV_DIL": "LVSize",
    "B_WMA": "LVWallMotionAbnormalities", "B_EFFUSION": "pericardial-effusion",
    "B_MR": "MVRegurgitation", "B_TR": "TVRegurgitation", "B_AR": "AVRegurg",
    "B_AS": "AVStenosis", "B_RAP": "RAP-8-or-higher",
}
SEVERITY_HEAD = {
    "S_LA_DIL": "LASize", "S_MR": "MVRegurgitation", "S_TR": "TVRegurgitation",
    "S_AR": "AVRegurg", "S_AS": "AVStenosis", "S_RV_DIL": "RVSize", "S_RA_DIL": "RASize",
}


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _pick_closest_option(val: float, options: dict[str, str]) -> str | None:
    best_k, best_d = None, 1e18
    for k, v in options.items():
        m = re.search(r"([+-]?\d+(?:\.\d+)?)", v)
        if m:
            d = abs(float(m.group(1)) - val)
            if d < best_d:
                best_d, best_k = d, k
    return best_k


def _pick_label_option(target_tokens: list[str], options: dict[str, str]) -> str | None:
    for tok in target_tokens:
        tl = tok.lower()
        for k, v in options.items():
            if tl == v.lower().strip() or tl in v.lower():
                return k
    return None


def _obs_evidences(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evs = []
    for m in messages:
        if m.get("role") == "tool":
            obs = json.loads(m["content"])
            for e in obs.get("evidence", []):
                evs.append(e)
    return evs


def _obs_has_crosscheck_flag(messages: list[dict[str, Any]], concept: str) -> bool:
    """Return True if VerificationHarness/VERGE flagged `concept` as borderline, split-consensus, or high-risk."""
    for m in messages:
        if m.get("role") != "tool":
            continue
        obs = json.loads(m["content"])
        h = obs.get("harness") or {}
        for corr in h.get("corrections") or []:
            if corr.get("concept") == concept:
                risk = corr.get("error_risk")
                fagr = corr.get("fold_agreement")
                if (isinstance(risk, (int, float)) and risk >= 0.72) or (isinstance(fagr, (int, float)) and fagr < 0.79):
                    return True
                if corr.get("suggested_tool"):
                    return True
        for w in (h.get("warnings") or []) + (h.get("suggestions") or []):
            if concept in str(w) and any(tok in str(w).lower() for tok in ("borderline", "split consensus", "high uncertainty", "cross-check")):
                return True
    return False


def _fmt_num(val: float) -> str:
    """Keep 3 decimal precision for small-magnitude metrics (<10, e.g. AVPkVel/IVSd), 2 decimals otherwise."""
    if abs(val) < 10.0:
        s = f"{val:.3f}".rstrip("0")
        if s.endswith("."):
            s += "0"
        return s
    return f"{val:.2f}"


def _find_ev(evs: list[dict[str, Any]], *concepts: str) -> dict[str, Any] | None:
    cset = set(concepts)
    for e in reversed(evs):
        if e.get("concept") in cset:
            return e
    return None


class GoldenStudyPlanner:
    """Deterministic multi-turn clinician planner operating STRICTLY on real tool outputs (ZERO GT access!)."""

    metadata = {"backend": "programmatic_golden_v41", "model": "clinical_workflow"}

    def __init__(self, item_meta: dict[str, Any], *, inject_gate_recovery: bool = False):
        self.task_id = item_meta["task_id"]
        self.category = item_meta["category"]
        self.options = item_meta.get("options")
        self.qformat = item_meta["question_format"]
        self.inject_recovery = inject_gate_recovery
        self._did_recovery_fault = False

    def _call(self, turn: int, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"call_{turn}_0", "name": name, "arguments": args}],
        }, {"seconds": 0.0}

    def _ans(self, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"role": "assistant", "content": text}, {"seconds": 0.0}

    def _is_abn(self, ev: dict[str, Any]) -> bool:
        val = ev["value"]
        if isinstance(val, dict):
            cc = str(val.get("calibrated_class") or "").lower().strip()
            if cc:
                if "not moderate" in cc or "absent" in cc or cc.startswith("none"):
                    return False
                if any(w in cc for w in ("abnormal", "present", "dilated", "elevated", "increased", "decreased", "mild", "moderate", "severe")):
                    return True
                if re.search(r"\bnormal\b", cc):
                    return False
            if "abnormal" in val:
                return bool(val["abnormal"])
            return float(val.get("abnormal_prob", 0.0)) >= 0.5
        return False

    def _tier(self, ev: dict[str, Any]) -> str:
        val = ev["value"]
        if isinstance(val, dict):
            cc = str(val.get("calibrated_class") or val.get("top_class") or "")
            cl = cc.lower()
            if "moderate" in cl or "severe" in cl:
                return "Moderate-to-Severe" if self.task_id != "S_AS" else ("Severe" if "severe" in cl and "mild" not in cl else "Mild-to-Moderate")
            if "mild" in cl:
                return "Mild" if self.task_id != "S_AS" else "Mild-to-Moderate"
            return "Normal"
        return "Normal"

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        tid = self.task_id
        evs = _obs_evidences(messages)
        tool_names = [m["name"] for m in messages if m.get("role") == "tool"]
        last_user = messages[-1]["content"] if messages[-1].get("role") == "user" else ""
        in_recovery = "[HARNESS VERIFICATION FAILED" in last_user

        # 1. Unsupported capability -> list_capabilities -> ABSTAIN (with optional Gate 1 recovery demo)
        if self.category == "abstention_unsupported":
            if self.inject_recovery and not self._did_recovery_fault and not in_recovery:
                self._did_recovery_fault = True
                return self._ans("Answer: A")  # Deliberate unverified guess -> Harness Gate 1 blocks -> recover next turn!
            if in_recovery:
                return self._ans("ABSTAIN: No deployed echocardiography tool supports this clinical finding.")
            if "list_capabilities" not in tool_names:
                q_map = {"U_ASD": "atrial septal defect", "U_MVP": "mitral valve prolapse", "U_PULM_VALVE": "pulmonic valve", "U_THROMBUS": "intracardiac thrombus", "U_COARCTATION": "aortic coarctation", "U_PVL": "paravalvular leak"}
                return self._call(turn, "list_capabilities", {"query": q_map.get(tid, "unsupported")})
            return self._ans("ABSTAIN: No registered echocardiography tool supports this clinical concept.")

        # 2. Spatial specialist tasks
        if tid == "SP_LV_SEG":
            e = _find_ev(evs, "lv_mask")
            if not e:
                return self._call(turn, "run_specialist", {"task": "lv_segmentation"})
            return self._ans(f"Answer: {e['value']['area_pixels']} pixel2 [{e['id']}]")
        if tid == "SP_PLAX_LANDMARKS":
            e = _find_ev(evs, "plax_landmarks")
            if not e:
                return self._call(turn, "run_specialist", {"task": "plax_landmarks"})
            return self._ans(f"Answer: {e['value']['valid_points']} landmarks located (LVIDd={e['value']['lvidd_px']} px) [{e['id']}]")
        if tid == "SP_DYN_EF_GRADE":
            e_ef = _find_ev(evs, "EF")
            if not e_ef:
                return self._call(turn, "run_specialist", {"task": "direct_ef_video"})
            e_g = _find_ev(evs, "guideline:lvef")
            if not e_g:
                return self._call(turn, "check_guideline", {"metric": "lvef", "evidence_ids": [e_ef["id"]]})
            cat = e_g["value"]["category"]
            opt = _pick_label_option([cat, "Normal" if "Hyperdynamic" in cat else cat], self.options)
            return self._ans(f"Video LVEF is {float(e_ef['value']):.1f}% [{e_ef['id']}], classified as {cat} [{e_g['id']}].\nAnswer: {opt} [{e_g['id']}]")

        # 3. Direct measurement (concise 1-sentence nearest-option grounding on MCQs; preserve precision on open-numeric)
        if tid in DIRECT_HEAD:
            head = DIRECT_HEAD[tid]
            e = _find_ev(evs, head)
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": [head]})
            val = float(e["value"])
            unit = e.get("unit", "")
            val_s = _fmt_num(val)
            if self.options:
                opt = _pick_closest_option(val, self.options)
                opt_txt = self.options.get(opt, "")
                return self._ans(f"Measured {head} is {val_s} {unit} [{e['id']}], closest to {opt_txt}.\nAnswer: {opt} [{e['id']}]")
            return self._ans(f"Answer: {val_s} {unit} [{e['id']}]")

        # 4. Binary finding (with VERGE high-risk quantitative LAVI cross-check on B_LA_DIL!)
        if tid == "B_LA_DIL":
            e = _find_ev(evs, "LASize")
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LASize"]})
            if _obs_has_crosscheck_flag(messages, "LASize"):
                e_lav = _find_ev(evs, "LAVol")
                if not e_lav:
                    return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LAVol"]})
                e_h, e_w = _find_ev(evs, "height_cm"), _find_ev(evs, "weight_kg")
                if (not e_h or not e_w) and "inspect_study" not in tool_names:
                    return self._call(turn, "inspect_study", {"include_demographics": True})
                if e_h and e_w:
                    e_bsa = _find_ev(evs, "bsa")
                    if not e_bsa:
                        return self._call(turn, "calculate", {"formula": "bsa_mosteller", "evidence_ids": [e_h["id"], e_w["id"]]})
                    e_lavi = _find_ev(evs, "lavi")
                    if not e_lavi:
                        return self._call(turn, "calculate", {"formula": "lavi", "evidence_ids": [e_lav["id"], e_bsa["id"]]})
                    eg = _find_ev(evs, "guideline:lavi")
                    if not eg:
                        return self._call(turn, "check_guideline", {"metric": "lavi", "evidence_ids": [e_lavi["id"]]})
                    abn = bool(eg["value"]["abnormal"])
                    lbl = "Yes" if abn else "No"
                    opt = _pick_label_option([lbl], self.options) if self.options else lbl
                    return self._ans(
                        f"LASize is flagged borderline/high-risk [{e['id']}]; quantitative cross-check gives LAVI={float(e_lavi['value']):.1f} mL/m2 ({eg['value']['category']}) [{eg['id']}].\n"
                        f"Answer: {opt} [{e['id']}, {eg['id']}]"
                    )
            abn = self._is_abn(e)
            lbl = "Yes" if abn else "No"
            cal_s = "dilated/abnormal" if abn else "normal"
            if self.options:
                opt = _pick_label_option([lbl], self.options)
                return self._ans(f"LASize is calibrated as {cal_s} [{e['id']}].\nAnswer: {opt} [{e['id']}]")
            return self._ans(f"LASize is calibrated as {cal_s} [{e['id']}].\nAnswer: {lbl} [{e['id']}]")

        if tid in BINARY_HEAD:
            head = BINARY_HEAD[tid]
            e = _find_ev(evs, head)
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": [head]})
            abn = self._is_abn(e)
            lbl = "Yes" if abn else "No"
            cal_s = "abnormal/present" if abn else "normal/absent"
            if self.options:
                opt = _pick_label_option([lbl], self.options)
                return self._ans(f"{head} is calibrated as {cal_s} [{e['id']}].\nAnswer: {opt} [{e['id']}]")
            return self._ans(f"{head} is calibrated as {cal_s} [{e['id']}].\nAnswer: {lbl} [{e['id']}]")
        if tid == "B_AOROOT_DIL":
            e = _find_ev(evs, "AORoot")
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["AORoot"]})
            eg = _find_ev(evs, "guideline:ao_root")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "ao_root", "evidence_ids": [e["id"]]})
            lbl = "Yes" if eg["value"]["abnormal"] else "No"
            opt = _pick_label_option([lbl], self.options) if self.options else lbl
            return self._ans(f"AORoot is {_fmt_num(float(e['value']))} cm ({eg['value']['category']}) [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")
        if tid == "B_PHTN":
            e = _find_ev(evs, "TVPkGrad")
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["TVPkGrad", "RVSP"]})
            eg = _find_ev(evs, "guideline:tr_gradient")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "tr_gradient", "evidence_ids": [e["id"]]})
            lbl = "Yes" if eg["value"]["abnormal"] else "No"
            opt = _pick_label_option([lbl], self.options) if self.options else lbl
            return self._ans(f"TR peak gradient is {float(e['value']):.1f} mmHg ({eg['value']['category']}) [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")

        # 5. Severity grading (explicit 2-head synthesis on S_LVH + VERGE high-risk cross-check on S_AS!)
        if tid == "S_LVH":
            ea = _find_ev(evs, "LVWallThickness-increased-any")
            em = _find_ev(evs, "LVWallThickness-increased-modsev")
            if not ea or not em:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVWallThickness-increased-any", "LVWallThickness-increased-modsev"]})
            any_abn, mod_abn = self._is_abn(ea), self._is_abn(em)
            if mod_abn:
                tier = "Moderate-to-Severe"
                reason = f"LV wall thickness is increased [{ea['id']}] and moderate-to-severe hypertrophy is present [{em['id']}], indicating Moderate-to-Severe LVH."
            elif any_abn:
                tier = "Mild"
                reason = f"LV wall thickness is increased [{ea['id']}] but not moderate-to-severe [{em['id']}], indicating Mild LVH."
            else:
                tier = "Normal"
                reason = f"LV wall thickness is normal [{ea['id']}] and not moderate-to-severe [{em['id']}], indicating Normal wall thickness."
            opt = _pick_label_option([tier], self.options)
            return self._ans(f"{reason}\nAnswer: {opt} [{ea['id']}, {em['id']}]")
        if tid == "S_AS":
            e = _find_ev(evs, "AVStenosis")
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["AVStenosis"]})
            if _obs_has_crosscheck_flag(messages, "AVStenosis"):
                ev_vel = _find_ev(evs, "AVPkVel(m|s)")
                if not ev_vel:
                    return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["AVPkVel(m|s)"]})
                eg = _find_ev(evs, "guideline:av_pk_vel")
                if not eg:
                    return self._call(turn, "check_guideline", {"metric": "av_pk_vel", "evidence_ids": [ev_vel["id"]]})
                cat = str(eg["value"]["category"])
                cl = cat.lower()
                tier = "Severe" if "severe" in cl else ("Mild-to-Moderate" if ("mild" in cl or "moderate" in cl) else "None")
                opt = _pick_label_option([tier], self.options)
                return self._ans(
                    f"AVStenosis is flagged borderline/high-risk [{e['id']}]; quantitative cross-check AVPkVel={_fmt_num(float(ev_vel['value']))} m/s gives {cat} [{eg['id']}], so severity is {tier}.\n"
                    f"Answer: {opt} [{ev_vel['id']}, {eg['id']}]"
                )
            tier = self._tier(e)
            cands = [tier, "None"] if tier == "Normal" else [tier]
            opt = _pick_label_option(cands, self.options)
            return self._ans(f"AVStenosis is calibrated as {tier} [{e['id']}].\nAnswer: {opt} [{e['id']}]")
        if tid == "S_PHTN":
            e = _find_ev(evs, "TVPkGrad")
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["TVPkGrad", "RVSP"]})
            eg = _find_ev(evs, "guideline:tr_gradient")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "tr_gradient", "evidence_ids": [e["id"]]})
            cat = eg["value"]["category"]
            tier = "Moderate-to-Severe" if cat in {"Moderate", "Severe"} else cat
            opt = _pick_label_option([tier], self.options)
            return self._ans(f"TR peak gradient is {float(e['value']):.1f} mmHg ({cat}) [{eg['id']}], corresponding to {tier}.\nAnswer: {opt} [{eg['id']}]")
        if tid in SEVERITY_HEAD:
            head = SEVERITY_HEAD[tid]
            e = _find_ev(evs, head)
            if not e:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": [head]})
            tier = self._tier(e)
            cands = [tier, "None or Trace", "None"] if tier == "Normal" else [tier]
            opt = _pick_label_option(cands, self.options)
            return self._ans(f"{head} is calibrated as {tier} [{e['id']}].\nAnswer: {opt} [{e['id']}]")

        # 6. Derived formulas & guideline reasoning
        if tid in {"D_LAVI", "G_LAVI_ABN", "G_LAVI_SEV"}:
            e_lav = _find_ev(evs, "LAVol")
            if not e_lav:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LAVol"]})
            if self.inject_recovery and tid == "D_LAVI" and not self._did_recovery_fault and not in_recovery:
                self._did_recovery_fault = True
                return self._ans(f"Answer: {e_lav['value']} mL [{e_lav['id']}]")  # Premature LAVol -> Gate 4 blocks -> recover!
            e_h, e_w = _find_ev(evs, "height_cm"), _find_ev(evs, "weight_kg")
            if not e_h or not e_w:
                if "inspect_study" in tool_names:
                    return self._ans("ABSTAIN: Consistent DICOM height/weight unavailable for BSA calculation.")
                return self._call(turn, "inspect_study", {"include_demographics": True})
            e_bsa = _find_ev(evs, "bsa")
            if not e_bsa:
                return self._call(turn, "calculate", {"formula": "bsa_mosteller", "evidence_ids": [e_h["id"], e_w["id"]]})
            e_lavi = _find_ev(evs, "lavi")
            if not e_lavi:
                return self._call(turn, "calculate", {"formula": "lavi", "evidence_ids": [e_lav["id"], e_bsa["id"]]})
            if tid == "D_LAVI":
                v = float(e_lavi["value"])
                if self.options:
                    opt = _pick_closest_option(v, self.options)
                    return self._ans(f"Derived LAVI is {v:.2f} mL/m2 [{e_lavi['id']}], closest to {self.options[opt]}.\nAnswer: {opt} [{e_lavi['id']}]")
                return self._ans(f"Answer: {v:.2f} mL/m2 [{e_lavi['id']}]")
            eg = _find_ev(evs, "guideline:lavi")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "lavi", "evidence_ids": [e_lavi["id"]]})
            lbl = ("Yes" if eg["value"]["abnormal"] else "No") if tid == "G_LAVI_ABN" else eg["value"]["category"]
            opt = _pick_label_option([lbl], self.options)
            return self._ans(f"LAVI is {float(e_lavi['value']):.1f} mL/m2 ({eg['value']['category']}) [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")

        if tid == "D_FS":
            ed, es = _find_ev(evs, "LVIDd"), _find_ev(evs, "LVIDs")
            if not ed or not es:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVIDd", "LVIDs"]})
            ef = _find_ev(evs, "fractional_shortening")
            if not ef:
                return self._call(turn, "calculate", {"formula": "fractional_shortening", "evidence_ids": [ed["id"], es["id"]]})
            return self._ans(f"Answer: {float(ef['value']):.2f} % [{ef['id']}]")

        if tid in {"D_LVMASS", "D_LVMI", "G_LV_GEOM"}:
            ed, ei, ep = _find_ev(evs, "LVIDd"), _find_ev(evs, "IVSd"), _find_ev(evs, "LVPWd")
            if not ed or not ei or not ep:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVIDd", "IVSd", "LVPWd"]})
            em = _find_ev(evs, "lv_mass")
            if not em:
                return self._call(turn, "calculate", {"formula": "lv_mass_ase", "evidence_ids": [ed["id"], ei["id"], ep["id"]]})
            if tid == "D_LVMASS":
                return self._ans(f"Answer: {float(em['value']):.2f} g [{em['id']}]")
            eh, ew, esx = _find_ev(evs, "height_cm"), _find_ev(evs, "weight_kg"), _find_ev(evs, "sex")
            if not eh or not ew:
                if "inspect_study" in tool_names:
                    return self._ans("ABSTAIN: Consistent DICOM height/weight unavailable.")
                return self._call(turn, "inspect_study", {"include_demographics": True})
            eb = _find_ev(evs, "bsa")
            if not eb:
                return self._call(turn, "calculate", {"formula": "bsa_mosteller", "evidence_ids": [eh["id"], ew["id"]]})
            emi = _find_ev(evs, "lv_mass_index")
            if not emi:
                return self._call(turn, "calculate", {"formula": "lv_mass_index", "evidence_ids": [em["id"], eb["id"]]})
            if tid == "D_LVMI":
                return self._ans(f"Answer: {float(emi['value']):.2f} g/m2 [{emi['id']}]")
            erwt = _find_ev(evs, "rwt")
            if not erwt:
                return self._call(turn, "calculate", {"formula": "relative_wall_thickness", "evidence_ids": [ep["id"], ed["id"]]})
            eg = _find_ev(evs, "guideline:lv_geometry")
            if not eg:
                ids = [emi["id"], erwt["id"]] + ([esx["id"]] if esx else [])
                return self._call(turn, "check_guideline", {"metric": "lv_geometry", "evidence_ids": ids})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            return self._ans(f"ASE geometry guideline (LVMI={float(emi['value']):.1f} g/m2, RWT={float(erwt['value']):.2f}) classifies this as {cat} [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")

        if tid == "D_AV_GRAD":
            ev = _find_ev(evs, "AVPkVel(m|s)")
            if not ev:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["AVPkVel(m|s)"]})
            eg = _find_ev(evs, "peak_gradient")
            if not eg:
                return self._call(turn, "calculate", {"formula": "bernoulli_gradient", "evidence_ids": [ev["id"]]})
            return self._ans(f"Answer: {float(eg['value']):.2f} mmHg [{eg['id']}]")

        if tid == "D_SV":
            ed, es = _find_ev(evs, "LVEDV"), _find_ev(evs, "LVESV")
            if not ed or not es:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVEDV", "LVESV"]})
            esv = _find_ev(evs, "stroke_volume")
            if not esv:
                return self._call(turn, "calculate", {"formula": "stroke_volume", "evidence_ids": [ed["id"], es["id"]]})
            return self._ans(f"Answer: {float(esv['value']):.2f} mL [{esv['id']}]")

        if tid == "D_LVIDD_MM":
            ed = _find_ev(evs, "LVIDd")
            if not ed:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVIDd"]})
            emm = _find_ev(evs, "length_mm")
            if not emm:
                return self._call(turn, "calculate", {"formula": "cm_to_mm", "evidence_ids": [ed["id"]]})
            return self._ans(f"Answer: {float(emm['value']):.2f} mm [{emm['id']}]")

        if tid == "G_LVEF_CAT":
            ef = _find_ev(evs, "EF")
            if not ef:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["EF"]})
            esx = _find_ev(evs, "sex")
            if not esx and "inspect_study" not in tool_names:
                return self._call(turn, "inspect_study", {"include_demographics": True})
            eg = _find_ev(evs, "guideline:lvef")
            if not eg:
                ids = [ef["id"]] + ([esx["id"]] if esx else [])
                return self._call(turn, "check_guideline", {"metric": "lvef", "evidence_ids": ids})
            cat = eg["value"]["category"]
            cands = ["Normal"] if "Hyperdynamic" in cat else [cat]
            opt = _pick_label_option(cands, self.options)
            return self._ans(f"LVEF is {float(ef['value']):.1f}% [{ef['id']}], classified as {cat} [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")

        if tid == "G_AV_VEL_SEV":
            ev = _find_ev(evs, "AVPkVel(m|s)")
            if not ev:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["AVPkVel(m|s)"]})
            eg = _find_ev(evs, "guideline:av_pk_vel")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "av_pk_vel", "evidence_ids": [ev["id"]]})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            return self._ans(f"AV peak velocity is {_fmt_num(float(ev['value']))} m/s [{ev['id']}], classified as {cat} [{eg['id']}].\nAnswer: {opt} [{eg['id']}]")

        # 7. Composite reasoning (1-sentence synthesis + VERGE borderline quantitative/EchoPrime cross-check!)
        if tid == "C_BIVENT_SIZE":
            elv, erv = _find_ev(evs, "LVSize"), _find_ev(evs, "RVSize")
            if not elv or not erv:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVSize", "RVSize"]})
            lv_abn, rv_abn = self._is_abn(elv), self._is_abn(erv)
            both_norm = (not lv_abn) and (not rv_abn)
            lv_s = "dilated/abnormal" if lv_abn else "normal"
            rv_s = "dilated/abnormal" if rv_abn else "normal"
            opt = _pick_label_option(["Yes" if both_norm else "No"], self.options)
            concl = "both ventricles have normal cavity size" if both_norm else "at least one ventricle is dilated"
            return self._ans(f"LV cavity size is {lv_s} [{elv['id']}] and RV cavity size is {rv_s} [{erv['id']}], so {concl}.\nAnswer: {opt} [{elv['id']}, {erv['id']}]")

        if tid == "C_BIVENT_FUNC":
            elv, erv = _find_ev(evs, "LVSystolicFunction"), _find_ev(evs, "RVSystolicFunction")
            if not elv or not erv:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["LVSystolicFunction", "RVSystolicFunction"]})
            if _obs_has_crosscheck_flag(messages, "LVSystolicFunction"):
                eef = _find_ev(evs, "EF")
                if not eef:
                    return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["EF"]})
                eg = _find_ev(evs, "guideline:lvef")
                if not eg:
                    return self._call(turn, "check_guideline", {"metric": "lvef", "evidence_ids": [eef["id"]]})
                lv_abn = bool(eg["value"]["abnormal"])
                rv_abn = self._is_abn(erv)
                both_norm = (not lv_abn) and (not rv_abn)
                rv_s = "reduced/abnormal" if rv_abn else "normal"
                opt = _pick_label_option(["Yes" if both_norm else "No"], self.options)
                concl = "both ventricles have preserved systolic function" if both_norm else "at least one ventricle has reduced systolic function"
                return self._ans(
                    f"LVSystolicFunction is borderline [{elv['id']}]; quantitative cross-check EF={float(eef['value']):.1f}% ({eg['value']['category']}) [{eg['id']}] and RV systolic function is {rv_s} [{erv['id']}], so {concl}.\n"
                    f"Answer: {opt} [{eg['id']}, {erv['id']}]"
                )
            lv_abn, rv_abn = self._is_abn(elv), self._is_abn(erv)
            both_norm = (not lv_abn) and (not rv_abn)
            lv_s = "reduced/abnormal" if lv_abn else "normal"
            rv_s = "reduced/abnormal" if rv_abn else "normal"
            opt = _pick_label_option(["Yes" if both_norm else "No"], self.options)
            concl = "both ventricles have preserved systolic function" if both_norm else "at least one ventricle has reduced systolic function"
            return self._ans(f"LV systolic function is {lv_s} [{elv['id']}] and RV systolic function is {rv_s} [{erv['id']}], so {concl}.\nAnswer: {opt} [{elv['id']}, {erv['id']}]")

        if tid == "C_AV_MV_TV_REG":
            emr, etr = _find_ev(evs, "MVRegurgitation"), _find_ev(evs, "TVRegurgitation")
            if not emr or not etr:
                return self._call(turn, "predict_echo", {"model": "panecho", "concepts": ["MVRegurgitation", "TVRegurgitation"]})
            mr_t, tr_t = self._tier(emr), self._tier(etr)
            if (_obs_has_crosscheck_flag(messages, "TVRegurgitation") and tr_t == "Moderate-to-Severe") or (
                _obs_has_crosscheck_flag(messages, "MVRegurgitation") and mr_t == "Moderate-to-Severe"
            ):
                ep_mr, ep_tr = _find_ev(evs, "mitral_regurgitation"), _find_ev(evs, "tricuspid_valve_regurgitation")
                if not ep_mr or not ep_tr:
                    return self._call(turn, "predict_echo", {"model": "echoprime", "concepts": ["mitral_regurgitation", "tricuspid_valve_regurgitation"]})
                mr_sig = (mr_t == "Moderate-to-Severe") and self._is_abn(ep_mr)
                tr_sig = (tr_t == "Moderate-to-Severe") and self._is_abn(ep_tr)
                sig = mr_sig or tr_sig
                opt = _pick_label_option(["Yes" if sig else "No"], self.options)
                concl = "independent EchoPrime cross-check confirms significant regurgitation" if sig else "independent EchoPrime cross-check does not confirm moderate-or-severe regurgitation"
                return self._ans(
                    f"PanEcho shows MR={mr_t} [{emr['id']}] and TR={tr_t} [{etr['id']}] with high-risk warning; {concl} [{ep_mr['id']}, {ep_tr['id']}].\n"
                    f"Answer: {opt} [{emr['id']}, {etr['id']}, {ep_mr['id']}, {ep_tr['id']}]"
                )
            sig = (mr_t == "Moderate-to-Severe") or (tr_t == "Moderate-to-Severe")
            opt = _pick_label_option(["Yes" if sig else "No"], self.options)
            concl = "significant (moderate-or-severe) MR or TR is present" if sig else "neither valve shows moderate-or-severe regurgitation"
            return self._ans(f"Mitral regurgitation is {mr_t} [{emr['id']}] and tricuspid regurgitation is {tr_t} [{etr['id']}], so {concl}.\nAnswer: {opt} [{emr['id']}, {etr['id']}]")

        return self._ans("ABSTAIN: Unhandled task in programmatic planner.")


class GoldenTextPlanner:
    """Deterministic multi-turn planner for seen Text-Only Clinical Reasoning tasks (parses numbers ONLY from question text!)."""

    metadata = {"backend": "programmatic_text_golden_v3", "model": "clinical_workflow"}

    def __init__(self, item_meta: dict[str, Any]):
        self.task_id = item_meta["task_id"]
        self.question = item_meta["question"]
        self.options = item_meta.get("options")

    def _call(self, turn: int, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"call_{turn}_0", "name": name, "arguments": args}],
        }, {"seconds": 0.0}

    def _ans(self, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"role": "assistant", "content": text}, {"seconds": 0.0}

    def _num(self, pattern: str) -> float | None:
        m = re.search(pattern, self.question, re.I)
        return float(m.group(1)) if m else None

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        tid = self.task_id
        evs = _obs_evidences(messages)
        q = self.question

        if tid == "T_NO_IMAGE_GUARD":
            return self._ans("ABSTAIN: No echocardiogram image or clinical measurements are provided.")

        if tid == "T_DIASTOLIC_ASE2016":
            ee = _find_ev(evs, "e_e_prime")
            if not ee:
                return self._call(turn, "calculate", {
                    "formula": "avg_e_e_prime",
                    "inputs": {
                        "mv_e_cm_s": self._num(r"peak E velocity\s+([0-9.]+)"),
                        "sept_e_prime_cm_s": self._num(r"septal e'\s+([0-9.]+)"),
                        "lat_e_prime_cm_s": self._num(r"lateral e'\s+([0-9.]+)"),
                    },
                })
            lavi = _find_ev(evs, "lavi")
            if not lavi:
                return self._call(turn, "calculate", {
                    "formula": "lavi",
                    "inputs": {
                        "la_vol": self._num(r"LA volume\s+([0-9.]+)"),
                        "bsa": self._num(r"BSA\s+([0-9.]+)"),
                    },
                })
            eg = _find_ev(evs, "guideline:diastolic_ase2016")
            if not eg:
                return self._call(turn, "check_guideline", {
                    "metric": "diastolic_ase2016",
                    "evidence_ids": [ee["id"], lavi["id"]],
                    "inputs": {
                        "sept_e_prime_cm_s": self._num(r"septal e'\s+([0-9.]+)"),
                        "lat_e_prime_cm_s": self._num(r"lateral e'\s+([0-9.]+)"),
                        "tr_velocity": self._num(r"TR peak velocity\s+([0-9.]+)"),
                    },
                })
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"Derived E/e' is {float(ee['value']):.1f} [{ee['id']}], LAVI is {float(lavi['value']):.1f} mL/m2 [{lavi['id']}], "
                f"and ASE 2016 grading classifies diastolic function as {cat} [{eg['id']}], matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{ee['id']}, {lavi['id']}, {eg['id']}]"
            )

        if tid == "T_LV_GEOMETRY":
            sex = "F" if re.search(r"\bfemale\b", q, re.I) else "M"
            d, s, p = self._num(r"LVIDd\s+([0-9.]+)"), self._num(r"IVSd\s+([0-9.]+)"), self._num(r"LVPWd\s+([0-9.]+)")
            h, w = self._num(r"height\s+([0-9.]+)"), self._num(r"weight\s+([0-9.]+)")
            bsa_q = self._num(r"BSA\s+([0-9.]+)")
            em = _find_ev(evs, "lv_mass")
            if not em:
                return self._call(turn, "calculate", {"formula": "lv_mass_ase", "inputs": {"lvidd": d, "ivsd": s, "lvpwd": p}})
            eb = _find_ev(evs, "bsa")
            if h is not None and w is not None and not eb:
                return self._call(turn, "calculate", {"formula": "bsa_mosteller", "inputs": {"height_cm": h, "weight_kg": w}})
            emi = _find_ev(evs, "lv_mass_index")
            if not emi:
                if eb:
                    return self._call(turn, "calculate", {"formula": "lv_mass_index", "evidence_ids": [em["id"], eb["id"]]})
                return self._call(turn, "calculate", {"formula": "lv_mass_index", "evidence_ids": [em["id"]], "inputs": {"bsa": bsa_q}})
            erwt = _find_ev(evs, "rwt")
            if not erwt:
                return self._call(turn, "calculate", {"formula": "relative_wall_thickness", "inputs": {"lvpwd": p, "lvidd": d}})
            eg = _find_ev(evs, "guideline:lv_geometry")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "lv_geometry", "evidence_ids": [emi["id"], erwt["id"]], "inputs": {"sex": sex}})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"LVMI is {float(emi['value']):.1f} g/m2 [{emi['id']}] and RWT is {float(erwt['value']):.2f} [{erwt['id']}], "
                f"classified as {cat} [{eg['id']}], matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{emi['id']}, {erwt['id']}, {eg['id']}]"
            )

        if tid == "T_AS_HEMO":
            eava = _find_ev(evs, "ava")
            if not eava:
                return self._call(turn, "calculate", {
                    "formula": "continuity_ava",
                    "inputs": {
                        "lvot_diam": self._num(r"LVOT diameter\s+([0-9.]+)"),
                        "lvot_vti": self._num(r"LVOT VTI\s+([0-9.]+)"),
                        "av_vti": self._num(r"aortic valve VTI\s+([0-9.]+)"),
                    },
                })
            if not self.options:
                return self._ans(f"Answer: {float(eava['value']):.2f} cm2 [{eava['id']}]")
            eg = _find_ev(evs, "guideline:as_hemodynamic")
            if not eg:
                return self._call(turn, "check_guideline", {
                    "metric": "as_hemodynamic",
                    "evidence_ids": [eava["id"]],
                    "inputs": {
                        "av_pk_vel": self._num(r"peak velocity\s+([0-9.]+)"),
                        "av_mean_grad": self._num(r"mean transvalvular gradient\s+([0-9.]+)"),
                    },
                })
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"Continuity AVA is {float(eava['value']):.2f} cm2 [{eava['id']}] and hemodynamic grading is {cat} [{eg['id']}], "
                f"matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{eava['id']}, {eg['id']}]"
            )

        if tid == "T_LAVI_GRADE":
            eb = _find_ev(evs, "bsa")
            if not eb:
                return self._call(turn, "calculate", {"formula": "bsa_mosteller", "inputs": {"height_cm": self._num(r"height\s+([0-9.]+)"), "weight_kg": self._num(r"weight\s+([0-9.]+)")}})
            el = _find_ev(evs, "lavi")
            if not el:
                return self._call(turn, "calculate", {"formula": "lavi", "evidence_ids": [eb["id"]], "inputs": {"la_vol": self._num(r"LA volume(?: of)?\s+([0-9.]+)")}})
            if not self.options:
                return self._ans(f"Answer: {float(el['value']):.2f} mL/m2 [{el['id']}]")
            eg = _find_ev(evs, "guideline:lavi")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "lavi", "evidence_ids": [el["id"]]})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"Indexed LAVI is {float(el['value']):.1f} mL/m2 [{el['id']}], graded as {cat} [{eg['id']}], "
                f"matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{el['id']}, {eg['id']}]"
            )

        if tid == "T_RVSP_PHTN":
            epg = _find_ev(evs, "peak_gradient")
            if not epg:
                return self._call(turn, "calculate", {"formula": "bernoulli_gradient", "inputs": {"velocity": self._num(r"TR velocity\s+([0-9.]+)")}})
            erv = _find_ev(evs, "rvsp_derived")
            if not erv:
                return self._call(turn, "calculate", {"formula": "rvsp_estimate", "evidence_ids": [epg["id"]], "inputs": {"rap": self._num(r"estimated RAP\s+([0-9.]+)")}})
            if not self.options:
                return self._ans(f"Answer: {float(erv['value']):.1f} mmHg [{erv['id']}]")
            eg = _find_ev(evs, "guideline:rvsp")
            if not eg:
                return self._call(turn, "check_guideline", {"metric": "rvsp", "evidence_ids": [erv["id"]]})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"Estimated RVSP is {float(erv['value']):.1f} mmHg [{erv['id']}], graded as {cat} [{eg['id']}], "
                f"matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{erv['id']}, {eg['id']}]"
            )

        if tid == "T_FS_RWT_MULTI":
            efs = _find_ev(evs, "fractional_shortening")
            if not efs:
                return self._call(turn, "calculate", {"formula": "fractional_shortening", "inputs": {"lvidd": self._num(r"LVIDd\s+([0-9.]+)"), "lvids": self._num(r"LVIDs\s+([0-9.]+)")}})
            if not self.options:
                return self._ans(f"Answer: {float(efs['value']):.2f} % [{efs['id']}]")
            eg = _find_ev(evs, "guideline:fractional_shortening")
            if not eg:
                sex = "F" if re.search(r"\bfemale\b", q, re.I) else "M"
                return self._call(turn, "check_guideline", {"metric": "fractional_shortening", "evidence_ids": [efs["id"]], "inputs": {"sex": sex}})
            cat = eg["value"]["category"]
            opt = _pick_label_option([cat], self.options)
            opt_txt = self.options.get(opt, cat)
            return self._ans(
                f"Fractional shortening is {float(efs['value']):.1f}% [{efs['id']}], classified as {cat} [{eg['id']}], "
                f"matching {opt} ({opt_txt}).\n"
                f"Answer: {opt} [{efs['id']}, {eg['id']}]"
            )

        if tid == "T_STRUCTURE_TRIAGE":
            checks = [
                ("lvef", "lvef", self._num(r"LVEF\s+([0-9.]+)"), "Left ventricle"),
                ("av_pk_vel", "av_pk_vel", self._num(r"peak velocity\s+([0-9.]+)"), "Aortic valve"),
                ("tapse", "tapse", self._num(r"TAPSE\s+([0-9.]+)"), "Right ventricle"),
                ("ao_root", "ao_root", self._num(r"sinus diameter\s+([0-9.]+)"), "Aortic root"),
            ]
            for metric, slot, val, _ in checks:
                if not _find_ev(evs, f"guideline:{metric}"):
                    return self._call(turn, "check_guideline", {"metric": metric, "inputs": {slot: val}})
            for metric, _, _, label in checks:
                eg = _find_ev(evs, f"guideline:{metric}")
                if eg and eg["value"].get("abnormal"):
                    opt = _pick_label_option([label], self.options)
                    opt_txt = self.options.get(opt, label)
                    return self._ans(
                        f"Guideline check flags {label} ({metric}: {eg['value']['category']}) as abnormal [{eg['id']}], "
                        f"matching {opt} ({opt_txt}).\n"
                        f"Answer: {opt} [{eg['id']}]"
                    )
            return self._ans("ABSTAIN: No abnormal structure identified.")

        return self._ans("ABSTAIN: Unhandled text task.")


def _load_oof_memories(oof_dir: Path, fallback_memory: Path) -> tuple[dict[str, int], dict[int, SonoMemory], SonoMemory]:
    full_mem = SonoMemory.load(fallback_memory)
    s2f = json.loads((oof_dir / "study_to_fold.json").read_text(encoding="utf-8"))
    folds = {k: SonoMemory.load(oof_dir / f"memory_oof_fold{k}.json") for k in sorted(set(s2f.values()))}
    return s2f, folds, full_mem


def _get_oof_mem(
    study_handle: str | None,
    s2f: dict[str, int],
    folds: dict[int, SonoMemory],
    full_mem: SonoMemory,
    *,
    parent_study_handle: str | None = None,
    strict: bool = True,
) -> SonoMemory:
    for key in (parent_study_handle, study_handle):
        if key and key in s2f:
            return folds[s2f[key]]
    if strict and (parent_study_handle or study_handle):
        raise KeyError(
            f"OOF fold missing for study_handle={study_handle!r} / parent_study_handle={parent_study_handle!r}; "
            "refusing silent fallback to full_mem."
        )
    return full_mem


def _mem_dropout_on(qa_id: str, keep_prob: float = 0.80) -> bool:
    h = int(hashlib.sha256(f"memdrop|{qa_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < keep_prob


def _item_strat_label(it: dict[str, Any]) -> str:
    """Offline Train-only class key for balanced stratified sampling (never visible to actor/planner)."""
    if it.get("options") and it.get("correct_option"):
        return str(it["options"].get(it["correct_option"], it["correct_option"]))
    if it.get("answer_label") is not None:
        return str(it["answer_label"])
    return "NUMERIC"


def _interleave_by_class(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin interleave Train items across ground-truth classes so minority/abnormal tiers are never starved."""
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        buckets[_item_strat_label(it)].append(it)
    keys = sorted(buckets.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                out.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def cmd_programmatic(args: argparse.Namespace) -> None:
    from sonoharness.harness import build_correction_hook

    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    reg = build_default_registry()
    study_backend = StudyCacheBackend(fast_bundle_path=args.study_bundle)
    sv_backend = StudyCacheBackend(fast_bundle_path=args.sv_bundle)
    s2f, folds, full_mem = _load_oof_memories(args.oof_dir, args.memory)
    corr_hook = build_correction_hook(
        getattr(args, "correction_mode", "none"),
        cache_paths=getattr(args, "correction_cache", []) or [],
        strict_gt_free=True,
    )
    if getattr(corr_hook, "record_count", 0):
        print(f"Programmatic SFT using OOF correction hook '{corr_hook.name}' ({corr_hook.record_count} records)", flush=True)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    kept_image: list[dict[str, Any]] = []
    kept_text: list[dict[str, Any]] = []
    stats = collections.Counter()

    # 1. Study-level seen tasks (from train_pool_v1, strictly excluding HELD_OUT_UNSEEN_STUDY_TASKS)
    train_pool = json.loads((args.dataset_root / "cohorts/train_pool_v1.json").read_text(encoding="utf-8"))["items"]
    by_task = collections.defaultdict(list)
    for it in train_pool:
        if it["split"] != "train" or it["task_id"] in HELD_OUT_UNSEEN_STUDY_TASKS:
            continue
        by_task[it["task_id"]].append(it)

    for tid, raw_items in sorted(by_task.items()):
        items = _interleave_by_class(raw_items)
        # Class-balanced targets: enforce per-class cap so one majority class can NEVER monopolize a task's quota!
        if tid in {"S_LVH", "S_AS"}:
            target = 30
        elif items[0]["category"] in {"derived_formula", "guideline_reasoning", "composite_reasoning", "abstention_unsupported"}:
            target = 26
        elif items[0]["category"] in {"severity_grading", "binary_finding"}:
            target = 18
        else:
            target = 14
        n_classes = len({_item_strat_label(it) for it in items})
        per_class_cap = max(6, math.ceil(target / max(1, n_classes)) + 2) if n_classes >= 2 else target
        got = 0
        got_by_cls: collections.Counter[str] = collections.Counter()
        for idx, it in enumerate(items):
            if got >= target:
                break
            cls_k = _item_strat_label(it)
            if n_classes >= 2 and got_by_cls[cls_k] >= per_class_cap:
                continue
            mem = _get_oof_mem(it["study_handle"], s2f, folds, full_mem)
            use_mem = _mem_dropout_on(it["qa_id"], 0.80)
            rec_fault = (it["category"] == "abstention_unsupported" and idx % 3 == 0) or (tid == "D_LAVI" and idx % 4 == 0)
            ctx = ToolContext(study_id=it["study_handle"], backend=study_backend, memory=mem if use_mem else None)
            ep = run_episode(
                episode_id=f"prog_study:{it['qa_id']}",
                question=it["question"],
                options=it.get("options"),
                planner=GoldenStudyPlanner(it, inject_gate_recovery=rec_fault),
                registry=reg,
                ctx=ctx,
                memory=mem,
                correction_hook=corr_hook,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=use_mem,
            )
            ev = evaluate_episode(ep, it)
            if ev["strict_correct"] and ep["metrics"]["invalid_calls"] == 0 and not ep["controller_stop"]:
                ep["_sft_meta"] = {"source": "programmatic_study", "task_id": tid, "category": it["category"], "split": "train"}
                kept_image.append(ep)
                got += 1
                got_by_cls[cls_k] += 1
                stats["study_ok"] += 1
            else:
                stats["study_reject"] += 1

    # 2. Single-Video seen Train tasks (strictly parent-patient OOF Memory — ZERO full_mem leak!)
    sv_cohort_path = getattr(args, "sv_cohort", None)
    if sv_cohort_path is None:
        v2_sv = args.dataset_root / "single_video_v2/cohorts/sv_train_v2.json"
        sv_cohort_path = v2_sv if v2_sv.is_file() else (args.dataset_root / "single_video/cohorts/sv_train_v1.json")
    sv_items = json.loads(sv_cohort_path.read_text(encoding="utf-8"))["items"]
    sv_by_task = collections.defaultdict(list)
    for it in sv_items:
        if it["split"] != "train" or it["task_id"] in HELD_OUT_UNSEEN_STUDY_TASKS:
            continue
        sv_by_task[it["task_id"]].append(it)
    for tid, raw_sv in sorted(sv_by_task.items()):
        items = _interleave_by_class(raw_sv)
        got = 0
        for it in items:
            if got >= 6:
                break
            sv_inv = (sv_backend.fast_bundle["studies"].get(it["study_handle"]) or {}).get("inventory") or {}
            parent_sh = it.get("parent_study_handle") or sv_inv.get("parent_study_handle")
            mem = _get_oof_mem(it["study_handle"], s2f, folds, full_mem, parent_study_handle=parent_sh, strict=True)
            use_mem = _mem_dropout_on(it["qa_id"], 0.80)
            ctx = ToolContext(study_id=it["study_handle"], backend=sv_backend, memory=mem if use_mem else None)
            ep = run_episode(
                episode_id=f"prog_sv:{it['qa_id']}",
                question=it["question"],
                options=it.get("options"),
                spatial_hint=it.get("spatial_hint"),
                planner=GoldenStudyPlanner(it),
                registry=reg,
                ctx=ctx,
                memory=mem,
                correction_hook=corr_hook,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=use_mem,
            )
            ev = evaluate_episode(ep, it)
            if ev["strict_correct"] and ep["metrics"]["invalid_calls"] == 0 and not ep["controller_stop"]:
                ep["_sft_meta"] = {"source": "programmatic_single_video", "task_id": tid, "category": it["category"], "split": "train"}
                kept_image.append(ep)
                got += 1
                stats["sv_ok"] += 1
            else:
                stats["sv_reject"] += 1

    # 3. Spatial Train tasks (runs real EchoNet-Dynamic/LVH specialists on GPU!)
    sp_path = getattr(args, "spatial_cohort", None)
    if sp_path is None:
        v2_sp = args.dataset_root / "spatial_v2/cohorts/spatial_train_v2.json"
        sp_path = v2_sp if v2_sp.is_file() else (args.dataset_root / "spatial/cohorts/spatial_train_v1.json")
    if sp_path.is_file() and not args.skip_spatial:
        sp_items = json.loads(sp_path.read_text(encoding="utf-8"))["items"]
        sp_art_root = out_dir / "spatial_artifacts"
        for it in sp_items:
            if it["split"] != "train":
                continue
            ctx = ToolContext(
                spatial_assets={"primary": it["spatial_asset"]},
                specialist_cfg=cfg,
                output_dir=sp_art_root / it["qa_id"],
            )
            ep = run_episode(
                episode_id=f"prog_spatial:{it['qa_id']}",
                question=it["question"],
                options=it.get("options"),
                spatial_hint=it.get("spatial_hint"),
                planner=GoldenStudyPlanner(it),
                registry=reg,
                ctx=ctx,
                correction_hook=corr_hook,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=False,
            )
            ev = evaluate_episode(ep, it)
            if ev["strict_correct"] and ep["metrics"]["invalid_calls"] == 0 and not ep["controller_stop"]:
                ep["_sft_meta"] = {"source": "programmatic_spatial", "task_id": it["task_id"], "category": it["category"], "split": "train"}
                kept_image.append(ep)
                stats["spatial_ok"] += 1
            else:
                stats["spatial_reject"] += 1

    # 4. Text Clinical Reasoning seen Train tasks (8 seen tasks, strictly excluding HELD_OUT_UNSEEN_TEXT_TASKS)
    txt_cohort_path = getattr(args, "text_cohort", None)
    if txt_cohort_path is None:
        v2_txt = args.dataset_root / "text_reasoning_v2/cohorts/text_train_v2.json"
        txt_cohort_path = v2_txt if v2_txt.is_file() else (args.dataset_root / "text_reasoning/cohorts/text_train_v1.json")
    txt_items = json.loads(txt_cohort_path.read_text(encoding="utf-8"))["items"]
    txt_by_task = collections.defaultdict(list)
    for it in txt_items:
        if it["split"] != "train" or it["task_id"] in HELD_OUT_UNSEEN_TEXT_TASKS:
            continue
        txt_by_task[it["task_id"]].append(it)
    for tid, items in sorted(txt_by_task.items()):
        got = 0
        for it in items:
            if got >= 50:
                break
            use_mem = _mem_dropout_on(it["qa_id"], 0.80)
            ctx = ToolContext(study_id=None, memory=full_mem if use_mem else None)
            ep = run_episode(
                episode_id=f"prog_text:{it['qa_id']}",
                question=it["question"],
                options=it.get("options"),
                planner=GoldenTextPlanner(it),
                registry=reg,
                ctx=ctx,
                memory=full_mem,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=use_mem,
            )
            ev = evaluate_episode(ep, it)
            if ev["strict_correct"] and ep["metrics"]["invalid_calls"] == 0 and not ep["controller_stop"]:
                ep["_sft_meta"] = {"source": "programmatic_text", "task_id": tid, "category": it["category"], "split": "train"}
                kept_text.append(ep)
                got += 1
                stats["text_ok"] += 1
            else:
                stats["text_reject"] += 1

    _dump_json(out_dir / "programmatic_image_episodes.json", kept_image)
    _dump_json(out_dir / "programmatic_text_episodes.json", kept_text)
    print("Programmatic SFT generation summary:", dict(stats))
    print(f"  Saved image episodes: {len(kept_image)}, text episodes: {len(kept_text)}")


class StdioBridgePlanner:
    """Client planner that exchanges OpenAI tool-calling payloads over SSH stdin/stdout with a local lab bridge."""

    CONCISE_STYLE_NOTE = (
        "\n\nFormatting requirement for this response: write 1-2 concise plain-text clinical sentences "
        "summarizing the key acquired evidence (no markdown headings, bolding, or bullet lists), "
        "then end on a new line with 'Answer: <LETTER or VALUE UNIT or LABEL> [eX]'."
    )

    def __init__(self, model_name: str = "deepseek-v4.1-flash", *, concise_style: bool = False):
        self.concise_style = bool(concise_style)
        self.metadata = {
            "backend": "lab_stdio_bridge",
            "model": model_name,
            "protocol": "native_chat_completions",
            "concise_style": self.concise_style,
        }

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        from sonoharness.core.planner import native_messages, normalize_call

        wire = native_messages(messages)
        if self.concise_style and wire and wire[0].get("role") == "system":
            # Inject concise style guidance ONLY into the outgoing teacher API call so the saved SFT
            # trajectory preserves the exact canonical SYSTEM_WITH_TOOLS prompt!
            wire = [dict(wire[0], content=str(wire[0].get("content", "")) + self.CONCISE_STYLE_NOTE)] + wire[1:]
        req = {"messages": wire, "tools": tools}
        sys.stdout.write("__BRIDGE_REQ__:" + json.dumps(req, ensure_ascii=False, allow_nan=False) + "\n")
        sys.stdout.flush()
        raw_line = sys.stdin.readline()
        if not raw_line:
            raise RuntimeError("Stdio bridge closed unexpectedly")
        reply = json.loads(raw_line)
        if reply.get("error"):
            raise RuntimeError(f"Bridge error: {reply['error']} (status={reply.get('status')})")
        orig = reply.get("message") or {}
        msg: dict[str, Any] = {"role": "assistant", "content": orig.get("content")}
        calls = [normalize_call(c) for c in (orig.get("tool_calls") or [])]
        if calls:
            msg["tool_calls"] = calls
        if not calls and not (msg.get("content") or "").strip():
            raise RuntimeError("Empty teacher response")
        return msg, {"usage": reply.get("usage") or {}, "seconds": float(reply.get("seconds") or 0.0)}


def cmd_reject_sample(args: argparse.Namespace) -> None:
    """Out-of-Fold Rejection Sampling (local Qwen3-8B or local-bridge DeepSeek Teacher) on seen Train prompts."""
    from sonoharness.core import LocalQwenPlanner
    from sonoharness.harness import build_correction_hook

    log_stream = sys.stderr if args.planner == "stdio_bridge" else sys.stdout
    reg = build_default_registry()
    study_backend = StudyCacheBackend(fast_bundle_path=args.study_bundle)
    sv_backend = StudyCacheBackend(fast_bundle_path=args.sv_bundle)
    s2f, folds, full_mem = _load_oof_memories(args.oof_dir, args.memory)
    corr_hook = build_correction_hook(
        getattr(args, "correction_mode", "none"),
        cache_paths=getattr(args, "correction_cache", []) or [],
        strict_gt_free=True,
    )

    if args.planner == "stdio_bridge":
        concise = bool(getattr(args, "concise_style", False))
        print(f"Using StdioBridgePlanner (deepseek-v4.1-flash via local SSH bridge; concise_style={concise}; 0 RobUS GPU VRAM)...", file=log_stream, flush=True)
        planner: Any = StdioBridgePlanner(model_name="deepseek-v4.1-flash", concise_style=concise)
    else:
        cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
        model_path = Path(cfg["models"]["text_audit_model"])
        print(f"Loading Qwen3-8B for Out-of-Fold Rejection Sampling from {model_path}...", file=log_stream, flush=True)
        planner = LocalQwenPlanner(model_path, max_tokens=768)

    priority_cats = set(args.priority_categories or [])
    priority_tasks = set(getattr(args, "priority_tasks", None) or [])

    # Round-robin balanced sampling across seen tasks ONLY (optionally prioritizing high-leverage categories/tasks)
    def _rr_sample(items: list[dict[str, Any]], excluded: frozenset[str], limit: int, apply_priority: bool = False) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        by_t = collections.defaultdict(list)
        for it in items:
            if it["split"] != "train" or it["task_id"] in excluded:
                continue
            if apply_priority and priority_tasks and it["task_id"] not in priority_tasks:
                continue
            if apply_priority and priority_cats and it.get("category") not in priority_cats:
                continue
            by_t[it["task_id"]].append(it)
        tids = sorted(by_t.keys())
        for tid in tids:
            by_t[tid] = _interleave_by_class(by_t[tid])
        out, idx = [], 0
        while len(out) < limit:
            added = False
            for tid in tids:
                if idx < len(by_t[tid]):
                    out.append(by_t[tid][idx])
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
            idx += 1
        return out

    sv_cohort_path = getattr(args, "sv_cohort", None)
    if sv_cohort_path is None:
        v2_sv = args.dataset_root / "single_video_v2/cohorts/sv_train_v2.json"
        sv_cohort_path = v2_sv if v2_sv.is_file() else (args.dataset_root / "single_video/cohorts/sv_train_v1.json")
    txt_cohort_path = getattr(args, "text_cohort", None)
    if txt_cohort_path is None:
        v2_txt = args.dataset_root / "text_reasoning_v2/cohorts/text_train_v2.json"
        txt_cohort_path = v2_txt if v2_txt.is_file() else (args.dataset_root / "text_reasoning/cohorts/text_train_v1.json")

    study_cands = _rr_sample(
        json.loads((args.dataset_root / "cohorts/train_pool_v1.json").read_text())["items"],
        HELD_OUT_UNSEEN_STUDY_TASKS,
        args.study_limit,
        apply_priority=True,
    )
    sv_cands = _rr_sample(
        json.loads(sv_cohort_path.read_text())["items"],
        HELD_OUT_UNSEEN_STUDY_TASKS,
        args.sv_limit,
        apply_priority=True,
    )
    txt_cands = _rr_sample(
        json.loads(txt_cohort_path.read_text())["items"],
        HELD_OUT_UNSEEN_TEXT_TASKS,
        args.text_limit,
        apply_priority=False,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix
    img_out = args.out_dir / f"{prefix}_image_episodes.json"
    txt_out = args.out_dir / f"{prefix}_text_episodes.json"
    state_out = args.out_dir / f"{prefix}_attempted_ids.json"

    kept_image: list[dict[str, Any]] = json.loads(img_out.read_text(encoding="utf-8")) if (args.resume and img_out.is_file()) else []
    kept_text: list[dict[str, Any]] = json.loads(txt_out.read_text(encoding="utf-8")) if (args.resume and txt_out.is_file()) else []
    attempted: set[str] = set(json.loads(state_out.read_text(encoding="utf-8"))) if (args.resume and state_out.is_file()) else set()
    t0 = time.perf_counter()

    for label, cands, backend, dest in [
        (f"{prefix}_study", study_cands, study_backend, kept_image),
        (f"{prefix}_sv", sv_cands, sv_backend, kept_image),
        (f"{prefix}_text", txt_cands, None, kept_text),
    ]:
        ok = sum(1 for e in dest if e.get("_sft_meta", {}).get("source") == label)
        done = 0
        for i, it in enumerate(cands, 1):
            key = f"{label}:{it['qa_id']}"
            if key in attempted:
                done += 1
                continue
            sh = it.get("study_handle")
            if label.endswith("_text"):
                mem = full_mem
            else:
                parent_sh = it.get("parent_study_handle")
                if not parent_sh and label.endswith("_sv") and sv_backend.fast_bundle:
                    parent_sh = ((sv_backend.fast_bundle["studies"].get(sh) or {}).get("inventory") or {}).get("parent_study_handle")
                mem = _get_oof_mem(sh, s2f, folds, full_mem, parent_study_handle=parent_sh, strict=True)
            use_mem = _mem_dropout_on(it["qa_id"], 0.85)
            ctx = ToolContext(study_id=sh, backend=backend, memory=mem if use_mem else None)
            ep = run_episode(
                episode_id=key,
                question=it["question"],
                options=it.get("options"),
                spatial_hint=it.get("spatial_hint"),
                planner=planner,
                registry=reg,
                ctx=ctx,
                memory=mem,
                correction_hook=corr_hook if backend is not None else None,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=use_mem,
            )
            ev = evaluate_episode(ep, it)
            attempted.add(key)
            done += 1
            if ev["strict_correct"] and ep["metrics"]["invalid_calls"] == 0 and not ep["controller_stop"]:
                ep["_sft_meta"] = {"source": label, "task_id": it["task_id"], "category": it["category"], "split": "train"}
                dest.append(ep)
                ok += 1
            if i % 10 == 0 or i == len(cands):
                _dump_json(img_out, kept_image)
                _dump_json(txt_out, kept_text)
                _dump_json(state_out, sorted(attempted))
                print(
                    f"  [{label}] {i}/{len(cands)} | kept={ok} ({ok/max(1,done)*100:.1f}%) | elapsed={time.perf_counter()-t0:.1f}s",
                    file=log_stream,
                    flush=True,
                )

    _dump_json(img_out, kept_image)
    _dump_json(txt_out, kept_text)
    _dump_json(state_out, sorted(attempted))
    print(
        f"Sampling ({prefix}) complete: image_kept={len(kept_image)}, text_kept={len(kept_text)} in {time.perf_counter()-t0:.1f}s",
        file=log_stream,
        flush=True,
    )


def _episode_to_sharegpt(ep: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one verified SonoHarness episode into native LLaMA-Factory 0.9.5 Qwen3 ShareGPT format."""
    if ep.get("controller_stop"):
        return None
    msgs = ep["messages"]
    if not msgs or msgs[0].get("role") != "system":
        return None
    system_txt = msgs[0]["content"]
    tools_list = ep.get("tool_schemas") or []

    convs: list[dict[str, str]] = []
    i = 1
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role == "user":
            # Strictly keep single-pass trajectories (human -> [function_call -> observation]* -> gpt).
            # Reject mid-trajectory user nudges (e.g. tool-budget cap or format retries), which are
            # both invalid after 'observation' in ShareGPT and undesirable SFT supervision targets.
            if i != 1:
                return None
            convs.append({"from": "human", "value": m["content"]})
            i += 1
        elif role == "assistant" and m.get("tool_calls"):
            if not convs or convs[-1]["from"] not in ("human", "observation"):
                return None
            calls = m["tool_calls"]
            obs_list = []
            for off, c in enumerate(calls, 1):
                if i + off >= len(msgs) or msgs[i + off].get("role") != "tool":
                    return None
                obs_content = msgs[i + off]["content"]
                obs_list.append(obs_content if isinstance(obs_content, str) else json.dumps(obs_content, ensure_ascii=False))
            # Native LLaMA-Factory qwen3 Hermes tool-call format: {name, arguments} or list thereof
            fc_payload = [{"name": c["name"], "arguments": c["arguments"]} for c in calls]
            convs.append({
                "from": "function_call",
                "value": json.dumps(fc_payload[0] if len(fc_payload) == 1 else fc_payload, ensure_ascii=False),
            })
            convs.append({
                "from": "observation",
                "value": "\n</tool_response>\n<tool_response>\n".join(obs_list),
            })
            i += 1 + len(calls)
        elif role == "assistant":
            if not convs or convs[-1]["from"] not in ("human", "observation"):
                return None
            txt = (m.get("content") or "").strip()
            if not txt:
                return None
            convs.append({"from": "gpt", "value": txt})
            i += 1
        else:
            return None

    if not convs or convs[0]["from"] != "human" or convs[-1]["from"] != "gpt":
        return None
    # Strip any accidental CJK
    full_blob = system_txt + json.dumps(convs, ensure_ascii=False)
    if re.search(r"[\u4e00-\u9fff]", full_blob):
        return None
    return {
        "system": system_txt,
        "tools": json.dumps(tools_list, ensure_ascii=False),
        "conversations": convs,
    }


def cmd_export(args: argparse.Namespace) -> None:
    """Export TWO verified LLaMA-Factory ShareGPT datasets: Image-Only vs Image+Text."""
    in_dir = args.in_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    img_eps = []
    txt_eps = []
    for fname in ("programmatic_image_episodes.json", "rs_image_episodes.json"):
        p = in_dir / fname
        if p.is_file():
            img_eps.extend(json.loads(p.read_text(encoding="utf-8")))
    for extra_p in (getattr(args, "extra_image_files", []) or []):
        if Path(extra_p).is_file():
            img_eps.extend(json.loads(Path(extra_p).read_text(encoding="utf-8")))
    for fname in ("programmatic_text_episodes.json", "rs_text_episodes.json"):
        p = in_dir / fname
        if p.is_file():
            txt_eps.extend(json.loads(p.read_text(encoding="utf-8")))
    for extra_p in (getattr(args, "extra_text_files", []) or []):
        if Path(extra_p).is_file():
            txt_eps.extend(json.loads(Path(extra_p).read_text(encoding="utf-8")))

    # Strict audit: 0 unseen tasks, 0 non-train splits, deduplicate by (source_prefix, question+study)
    filter_bare_rs = bool(getattr(args, "filter_bare_rs", False))

    def _clean_export(eps: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        rows = []
        seen = set()
        by_src = collections.Counter()
        dropped_bare_rs = 0
        for ep in eps:
            meta = ep.get("_sft_meta", {})
            assert meta.get("split") == "train", f"NON-TRAIN LEAKAGE in {tag}: {meta}"
            assert meta.get("task_id") not in ALL_HELD_OUT_TASKS, f"UNSEEN TASK LEAKAGE in {tag}: {meta}"
            src = str(meta.get("source", "unknown"))
            if filter_bare_rs and src.startswith("rs_"):
                tid = str(meta.get("task_id", ""))
                cat = str(meta.get("category", ""))
                is_mcq = bool(ep.get("options"))
                if cat in {"composite_reasoning", "severity_grading"} or tid == "S_LVH" or (cat == "direct_measurement" and is_mcq):
                    raw_ans = str((ep.get("final") or {}).get("raw_text") or "").strip()
                    prefix_before_ans = raw_ans.split("Answer:")[0].strip() if "Answer:" in raw_ans else ""
                    if len(prefix_before_ans) < 20:
                        dropped_bare_rs += 1
                        continue
            dedup_key = (ep.get("study_id"), ep.get("question"), src)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            row = _episode_to_sharegpt(ep)
            if row is not None:
                rows.append(row)
                by_src[src] += 1
        # Deterministic shuffle for training
        rows.sort(key=lambda r: hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())
        print(f"Exported {tag}: {len(rows)} verified ShareGPT rows (dropped_bare_rs={dropped_bare_rs}) | sources={dict(by_src)}")
        return rows

    img_rows = _clean_export(img_eps, "sonoharness_sft_image_only")
    img_txt_rows = _clean_export(img_eps + txt_eps, "sonoharness_sft_image_text")

    _dump_json(out_dir / "sonoharness_sft_image_only.json", img_rows)
    _dump_json(out_dir / "sonoharness_sft_image_text.json", img_txt_rows)

    dataset_info = {
        "sonoharness_sft_image_only": {
            "file_name": "sonoharness_sft_image_only.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        },
        "sonoharness_sft_image_text": {
            "file_name": "sonoharness_sft_image_text.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        },
    }
    _dump_json(out_dir / "dataset_info.json", dataset_info)

    # Verify with official LLaMA-Factory SharegptDatasetConverter + Qwen3 template if installed!
    if args.model_path and args.model_path.exists():
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.data.converter import SharegptDatasetConverter
        from llamafactory.data.parser import DatasetAttr
        from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
        from llamafactory.hparams import DataArguments
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        dargs = DataArguments(template="qwen3", enable_thinking=False, preserve_thinking=True, mask_history=False, train_on_prompt=False, cutoff_len=6144)
        tmpl = get_template_and_fix_tokenizer(tok, dargs)
        conv = SharegptDatasetConverter(dataset_attr=DatasetAttr("file", "sh", formatting="sharegpt", system="system", tools="tools"), data_args=dargs)
        proc = SupervisedDatasetProcessor(template=tmpl, tokenizer=tok, processor=None, data_args=dargs)

        lens: list[int] = []
        tot_toks, tot_sup = 0, 0
        sample_printed = False
        for row in img_txt_rows:
            n = conv(row)
            ids, labels = proc._encode_data_example(n["_prompt"], n["_response"], n["_system"], n["_tools"], [], [], [])
            sup = sum(1 for x in labels if x != -100)
            assert sup > 0 and len(ids) <= 6144, f"LF mask/truncation failure: len={len(ids)}, sup={sup}"
            lens.append(len(ids))
            tot_toks += len(ids)
            tot_sup += sup
            if not sample_printed and len(row["conversations"]) >= 4:
                sup_ids = [i for i, l in zip(ids, labels) if l != -100]
                print("Sample supervised assistant tokens preview:", repr(tok.decode(sup_ids[:120])))
                sample_printed = True
        lens.sort()
        p50 = lens[len(lens) // 2]
        p95 = lens[int(len(lens) * 0.95)]
        p99 = lens[int(len(lens) * 0.99)]
        max_len = lens[-1]
        print(
            f"LLaMA-Factory Qwen3 verification PASSED on all {len(img_txt_rows)} rows! "
            f"p50={p50}, p95={p95}, p99={p99}, max_len={max_len}, "
            f"total_tokens={tot_toks}, supervised_assistant_tokens={tot_sup}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("programmatic")
    p1.add_argument("--paths", type=Path, required=True)
    p1.add_argument("--dataset-root", type=Path, required=True)
    p1.add_argument("--study-bundle", type=Path, required=True)
    p1.add_argument("--sv-bundle", type=Path, required=True)
    p1.add_argument("--memory", type=Path, required=True)
    p1.add_argument("--oof-dir", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--skip-spatial", action="store_true")
    p1.add_argument("--sv-cohort", type=Path, default=None)
    p1.add_argument("--spatial-cohort", type=Path, default=None)
    p1.add_argument("--text-cohort", type=Path, default=None)
    p1.add_argument("--correction-mode", default="none")
    p1.add_argument("--correction-cache", type=Path, nargs="*", default=[])

    p2 = sub.add_parser("reject-sample")
    p2.add_argument("--paths", type=Path, required=True)
    p2.add_argument("--dataset-root", type=Path, required=True)
    p2.add_argument("--study-bundle", type=Path, required=True)
    p2.add_argument("--sv-bundle", type=Path, required=True)
    p2.add_argument("--memory", type=Path, required=True)
    p2.add_argument("--oof-dir", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--sv-cohort", type=Path, default=None)
    p2.add_argument("--text-cohort", type=Path, default=None)
    p2.add_argument("--study-limit", type=int, default=600)
    p2.add_argument("--sv-limit", type=int, default=150)
    p2.add_argument("--text-limit", type=int, default=160)
    p2.add_argument("--planner", choices=["qwen", "stdio_bridge"], default="qwen")
    p2.add_argument("--out-prefix", type=str, default="rs")
    p2.add_argument("--priority-categories", nargs="*", default=None)
    p2.add_argument("--priority-tasks", nargs="*", default=None)
    p2.add_argument("--concise-style", action="store_true")
    p2.add_argument("--correction-mode", default="none")
    p2.add_argument("--correction-cache", type=Path, nargs="*", default=[])
    p2.add_argument("--resume", action="store_true")

    p3 = sub.add_parser("export")
    p3.add_argument("--in-dir", type=Path, required=True)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.add_argument("--model-path", type=Path, default=None)
    p3.add_argument("--extra-image-files", type=Path, nargs="*", default=[])
    p3.add_argument("--extra-text-files", type=Path, nargs="*", default=[])
    p3.add_argument("--filter-bare-rs", action="store_true")

    args = parser.parse_args()
    os.umask(0o077)
    {"programmatic": cmd_programmatic, "reject-sample": cmd_reject_sample, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
