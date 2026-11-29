"""Hybrid Procedural, Tool-Reliability/Calibration, and Episodic Memory (Train-only).

Inspired by ToolMem (tool capability/reliability memory), H-EPM (procedural tool workflows),
and ExpeL (episodic failure-recovery lessons). Strictly isolated from Val/Test and never stores
patient identifiers or case-level ground truth answers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _tokenize(text: str) -> set[str]:
    stop = {"the", "is", "are", "of", "in", "a", "an", "for", "to", "on", "this", "what", "which", "does", "there", "any", "study", "echo", "echocardiogram"}
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in stop}


class SonoMemory:
    """Read-only runtime view of Train-learned Tool Reliability, Procedural Playbooks, and Episodic Lessons."""

    def __init__(self, payload: dict[str, Any]):
        if payload.get("schema_version") not in {"sonoharness.memory.v2", "sonoharness.memory.v3"}:
            raise ValueError("Invalid memory schema version")
        if payload.get("source_split") != "train":
            raise ValueError("Memory MUST be constructed exclusively from the train split")
        self.payload = payload
        self.tool_calibration: dict[str, dict[str, Any]] = payload.get("tool_calibration", {})
        self.single_video_calibration: dict[str, dict[str, Any]] = payload.get("single_video_calibration", {})
        self.concept_preferences: dict[str, dict[str, Any]] = payload.get("concept_preferences", {})
        self.playbooks: list[dict[str, Any]] = payload.get("procedural_playbooks", [])
        self.lessons: list[dict[str, Any]] = payload.get("episodic_lessons", [])

    @classmethod
    def load(cls, path: str | Path) -> "SonoMemory":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        serialized = json.dumps(data)
        for forbidden in ("subject_id", "patient_ref", "structured_answer", "ground_truth"):
            if forbidden in serialized:
                raise ValueError(f"Forbidden key '{forbidden}' found in memory artifact")
        return cls(data)

    def retrieve_prompt_card(
        self,
        question: str,
        *,
        modality: str = "study",
        max_playbooks: int = 2,
        max_lessons: int = 2,
    ) -> dict[str, Any]:
        """Retrieve a compact, modality-aware Memory Card for the current clinical question."""
        q_low = question.lower()
        q_tok = _tokenize(question)
        allowed_mods = (
            {"text", "any"}
            if modality == "text"
            else {"single_video", "study", "any"}
            if modality == "single_video"
            else {"study", "any"}
        )

        scored_pb = []
        for pb in self.playbooks:
            pb_mod = pb.get("modality", "study")
            if pb_mod not in allowed_mods:
                continue
            score = 0.0
            for pat in pb.get("trigger_patterns", []):
                if re.search(pat, q_low, re.I):
                    score += 3.0
            kw = set(pb.get("keywords", []))
            if kw:
                score += 1.5 * len(q_tok & kw) / max(1, min(len(q_tok), len(kw)))
            if score > 0:
                if pb_mod == modality:
                    score += 0.5  # Slight preference for exact-modality playbook
                scored_pb.append((score, pb))
        scored_pb.sort(key=lambda x: (-x[0], -x[1].get("train_support", 0)))
        top_playbooks = [
            {
                "topic": pb["topic"],
                "recommended_workflow": pb["workflow"],
                "tool_note": pb.get("tool_note", ""),
                "train_support": pb.get("train_support", 0),
            }
            for _, pb in scored_pb[:max_playbooks]
        ]

        scored_lessons = []
        for lesson in self.lessons:
            ls_mod = lesson.get("modality", "study")
            if ls_mod not in allowed_mods:
                continue
            score = 0.0
            for pat in lesson.get("trigger_patterns", []):
                if re.search(pat, q_low, re.I):
                    score += 3.0
            kw = set(lesson.get("keywords", []))
            if kw:
                score += len(q_tok & kw)
            if score > 0:
                scored_lessons.append((score, lesson))
        scored_lessons.sort(key=lambda x: (-x[0], -x[1].get("frequency", 0)))
        top_lessons = [ls["lesson"] for _, ls in scored_lessons[:max_lessons]]

        pref_notes = []
        if modality != "text":
            for _, pref in self.concept_preferences.items():
                if any(re.search(pat, q_low, re.I) for pat in pref.get("patterns", [])):
                    pref_notes.append(pref["note"])

        return {
            "modality": modality,
            "playbooks": top_playbooks,
            "tool_reliability_notes": pref_notes[:2],
            "pitfall_lessons": top_lessons,
        }

    def format_prompt_block(self, card: dict[str, Any]) -> str:
        """Render the retrieved Memory Card concisely (<180 tokens) for the Coordinator."""
        lines = []
        if card.get("playbooks"):
            lines.append("Learned Procedural Workflows (from Train experience):")
            for pb in card["playbooks"]:
                note = f" | Note: {pb['tool_note']}" if pb.get("tool_note") else ""
                lines.append(f"- [{pb['topic']}] {pb['recommended_workflow']}{note}")
        if card.get("tool_reliability_notes"):
            lines.append("Tool Reliability Priors (from Train):")
            for note in card["tool_reliability_notes"]:
                lines.append(f"- {note}")
        if card.get("pitfall_lessons"):
            lines.append("Avoid Known Pitfalls:")
            for ls in card["pitfall_lessons"]:
                lines.append(f"- {ls}")
        return "\n".join(lines)

    def calibrate_evidence(
        self,
        model: str,
        head: str,
        raw_value: Any,
        *,
        input_scope: str = "full_study",
    ) -> dict[str, Any] | None:
        """Return Train-calibrated operating-point interpretation for a visual tool head."""
        key = f"{model}:{head}"
        prof = None
        if input_scope == "single_video" and key in self.single_video_calibration:
            prof = self.single_video_calibration[key]
        if prof is None:
            prof = self.tool_calibration.get(key)
        if not prof:
            return None
        kind = prof.get("kind")
        if kind in {"binary_prob", "retrieval_score", "multiclass_abn"}:
            score = None
            if isinstance(raw_value, dict):
                if "abnormal_prob" in raw_value:
                    score = float(raw_value["abnormal_prob"])
                elif "score" in raw_value:
                    score = float(raw_value["score"])
            elif isinstance(raw_value, (int, float)):
                score = float(raw_value)
            if score is None:
                return None

            t_abn = float(prof["threshold_abn"])
            t_low = float(prof.get("borderline_low", max(0.0, t_abn * 0.8)))
            t_high = float(prof.get("borderline_high", min(1.0, t_abn * 1.2)))
            t_modsev = prof.get("threshold_modsev")
            auroc = prof.get("train_auroc")
            n = prof.get("train_n")

            if auroc is not None and float(auroc) < 0.60:
                return {
                    "calibrated_level": "UNRELIABLE_HEAD",
                    "calibrated_abnormal": None,
                    "calibrated_tier": None,
                    "borderline": True,
                    "unreliable": True,
                    "train_auroc": round(float(auroc), 3),
                    "train_n": n,
                    "summary": (
                        f"LOW RELIABILITY on Train (AUROC={auroc:.2f}, n={n}): do NOT rely on {model}:{head}; "
                        f"use quantitative measurement or higher-AUROC PanEcho head instead."
                    ),
                }

            if head == "LVWallThickness-increased-modsev":
                is_ms = score >= t_abn
                if score < t_low:
                    level, borderline = "BELOW MOD-SEV LVH CUTOFF", False
                elif score <= t_high:
                    level, borderline = "BORDERLINE FOR MOD-SEV LVH", True
                else:
                    level, borderline = "MODERATE-TO-SEVERE LVH LIKELY", False
                cal_cls = (
                    "Moderate-to-Severe LVH"
                    if is_ms
                    else "Not Moderate-to-Severe (Normal or Mild — use LVWallThickness-increased-any to distinguish)"
                )
                summary = (
                    f"Train-calibrated class: '{cal_cls}' ({level}; modsev_prob={score:.3f} vs cutoff={t_abn:.3f}; "
                    f"Train AUROC={auroc:.2f}). Classification head — do NOT call check_guideline on it."
                )
                return {
                    "calibrated_level": level,
                    "calibrated_abnormal": is_ms,
                    "calibrated_class": cal_cls,
                    "calibrated_tier": "Moderate-to-Severe" if is_ms else "Not Moderate-to-Severe",
                    "borderline": borderline,
                    "train_threshold_abn": round(t_abn, 4),
                    "train_threshold_modsev": round(t_abn, 4),
                    "train_auroc": round(float(auroc), 3) if auroc is not None else None,
                    "train_n": n,
                    "summary": summary,
                }

            if score < t_low:
                level, borderline = "LOW / NORMAL", False
            elif score <= t_high:
                level, borderline = "BORDERLINE (near Train cutoff)", True
            else:
                level, borderline = "ELEVATED / ABNORMAL", False

            severity_hint = None
            if t_modsev is not None:
                p_ms = raw_value.get("mod_sev_prob") if isinstance(raw_value, dict) else None
                ms_val = float(p_ms) if p_ms is not None else score
                if head == "AVStenosis":
                    if score < t_abn:
                        severity_hint = "None"
                    elif ms_val >= float(t_modsev):
                        severity_hint = "Severe"
                    else:
                        severity_hint = "Mild-to-Moderate"
                elif score < t_abn:
                    severity_hint = "Normal / None-or-Trace"
                elif ms_val >= float(t_modsev):
                    severity_hint = "Moderate-to-Severe"
                else:
                    severity_hint = "Mild"

            if severity_hint:
                cal_cls = severity_hint
                p_ms_str = (
                    f", mod_sev_prob={raw_value['mod_sev_prob']:.3f} vs cutoff {float(t_modsev):.3f}"
                    if (isinstance(raw_value, dict) and "mod_sev_prob" in raw_value)
                    else ""
                )
                summary = (
                    f"Train-calibrated tier: '{severity_hint}' ({level}; abnormal_prob={score:.3f} vs cutoff {t_abn:.3f}{p_ms_str}; "
                    f"Train AUROC={auroc:.2f}). Classification head — do NOT call check_guideline on it."
                )
            else:
                cal_cls = "ABNORMAL (present)" if score >= t_abn else "NORMAL (absent)"
                summary = (
                    f"Train-calibrated finding: {cal_cls} ({level}; abnormal_prob={score:.3f} vs cutoff {t_abn:.3f}; "
                    f"Train AUROC={auroc:.2f}). Classification head — do NOT call check_guideline on it."
                )
            return {
                "calibrated_level": level,
                "calibrated_abnormal": score >= t_abn,
                "calibrated_class": cal_cls,
                "calibrated_tier": severity_hint,
                "borderline": borderline,
                "train_threshold_abn": round(t_abn, 4),
                "train_threshold_modsev": round(float(t_modsev), 4) if t_modsev is not None else None,
                "train_auroc": round(float(auroc), 3) if auroc is not None else None,
                "train_n": n,
                "summary": summary,
            }
        if kind == "regression":
            return {
                "train_mae": prof.get("train_mae"),
                "train_r": prof.get("train_r"),
                "train_n": prof.get("train_n"),
                "summary": f"Train reliability: MAE={prof.get('train_mae'):.2f} {prof.get('unit', '')} (r={prof.get('train_r'):.2f}, n={prof.get('train_n')})",
            }
        return None


SonoMemoryV2 = SonoMemory
