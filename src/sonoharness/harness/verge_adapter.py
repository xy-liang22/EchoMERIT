"""GT-free VERGE Correction Hook Adapter for SonoHarness VerificationHarness.

Supports pluggable correction modes on top of precomputed actor-safe JSONL caches
(`none`, `m0`, `m2`, `m2_dist`, `vlm`, `hybrid_vlm`):
- Strictly enforces `assert_gt_free_payload()` on every ingested record and input evidence.
- Strictly enforces 100% `no_op` on unsupported clinical concepts (`U_*`).
- Natively supports regression residual adjustment, binary probability calibration,
  3-class multiclass probability + tier calibration, and spatial QC / video EF correction.
- Supports 5-fold ensemble distribution metadata (`ensemble_std`, `fold_agreement`)
  to trigger cross-checks when folds disagree or predicted error risk is high.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from ..tools.catalog import CROSS_CHECK_MAP, ECHOPRIME_HEADS, PANECHO_HEADS, detect_unsupported_concepts
from .correction import CorrectionDecision, NullCorrectionHook, ToolCorrectionHook, assert_gt_free_payload

# Per-head physical bounds and minimum edit threshold (avoid noisy micro-edits)
REG_BOUNDS: dict[str, tuple[float, float, float]] = {
    # head: (min_adjust, lo, hi)
    "EF": (0.4, 5.0, 95.0),
    "ejection_fraction": (0.4, 5.0, 95.0),
    "direct_ef": (0.4, 5.0, 95.0),
    "GLS": (0.4, -35.0, 0.0),
    "LVEDV": (1.5, 20.0, 500.0),
    "LVESV": (1.5, 5.0, 400.0),
    "LVSV": (1.5, 10.0, 220.0),
    "IVSd": (0.02, 0.3, 3.2),
    "LVPWd": (0.02, 0.3, 3.2),
    "LVIDs": (0.04, 1.0, 8.5),
    "LVIDd": (0.04, 2.0, 9.5),
    "LVOTDiam": (0.02, 1.0, 3.5),
    "E|EAvg": (0.25, 2.0, 45.0),
    "RVSP": (0.8, 10.0, 130.0),
    "pulmonary_artery_pressure_continuous": (0.8, 10.0, 130.0),
    "RVIDd": (0.04, 1.5, 8.0),
    "TAPSE": (0.03, 0.4, 4.2),
    "RVSVel": (0.25, 2.0, 28.0),
    "LAIDs2D": (0.04, 1.5, 8.5),
    "LAVol": (1.2, 10.0, 350.0),
    "RADimensionM-L(cm)": (0.04, 2.0, 9.5),
    "AVPkVel(m|s)": (0.04, 0.5, 7.0),
    "TVPkGrad": (0.8, 2.0, 120.0),
    "AORoot": (0.03, 1.8, 6.5),
}

ALLOWED_CACHE_FIELDS = frozenset({
    "study_key",
    "study_handle",
    "study_id",
    "clip_key",
    "video_id",
    "sample_id",
    "gran_level",
    "tool",
    "model",
    "source_model",
    "native_head",
    "head",
    "task",
    "task_id",
    "task_type",
    "predicted_error",
    "delta_y",
    "corrected_value",
    "corrected_probs",
    "class_probs",
    "predicted_class",
    "error_risk",
    "uncertainty",
    "ensemble_std",
    "combined_uncertainty",
    "fold_agreement",
    "sign_agreement",
    "action_hint",
    "reason",
    "visual_diagnosis",
    "heatmap_entropy",
    "heatmap_dispersion",
    "proto_diff_score",
    "model_version",
})


def _norm_model(name: str | None) -> str:
    if not name:
        return ""
    low = str(name).strip().lower()
    if low.startswith("echoprime"):
        return "echoprime"
    if low.startswith("panecho"):
        return "panecho"
    if "dynamic" in low:
        return "echonet_dynamic"
    if "lvh" in low:
        return "echonet_lvh"
    return low


def _norm_head(head: str | None) -> str:
    if not head:
        return ""
    s = str(head).strip()
    low = s.lower()
    aliases = {
        "direct_ef": "EF",
        "direct_ef_video": "EF",
        "lv_segmentation": "lv_mask",
        "av_pk_vel": "AVPkVel(m|s)",
        "e_e_prime": "E|EAvg",
        "ra_length": "RADimensionM-L(cm)",
    }
    if low in aliases:
        return aliases[low]
    if s in PANECHO_HEADS or s in ECHOPRIME_HEADS or s in REG_BOUNDS:
        return s
    for table in (PANECHO_HEADS, ECHOPRIME_HEADS, REG_BOUNDS):
        for k in table:
            if k.lower() == low:
                return k
    return s


def _sfloat(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _study_hash_16(study_handle: str) -> str:
    return hashlib.sha256(study_handle.encode("utf-8")).hexdigest()[:16]


def _iter_jsonl_or_json(path: Path) -> Iterable[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        rows = obj if isinstance(obj, list) else (obj.get("predictions") or obj.get("items") or [obj])
        yield from rows
        return
    for ln in text.splitlines():
        s = ln.strip()
        if s:
            yield json.loads(s)


def _format_clinical_multiclass_label(head: str, native_class: str) -> str:
    """Map PanEcho native class text cleanly to concise clinical tier wording."""
    low = native_class.lower()
    if head == "AVStenosis":
        if "none" in low:
            return "None"
        if "severe" in low:
            return "Severe"
        return "Mild-to-Moderate"
    if head in {"MVRegurgitation", "TVRegurgitation", "AVRegurg"}:
        if "none" in low or "trace" in low:
            return "None or Trace"
        if "moderate" in low or "severe" in low:
            return "Moderate-to-Severe"
        return "Mild"
    if "normal" in low or "hyperdynamic" in low:
        return "Normal"
    if "moderate" in low or "severe" in low:
        return "Moderate-to-Severe"
    return "Mild"


def _infer_head_type(head: str, evidence: dict[str, Any]) -> str:
    if head in PANECHO_HEADS:
        return str(PANECHO_HEADS[head]["type"])
    if head in ECHOPRIME_HEADS:
        t = str(ECHOPRIME_HEADS[head]["type"])
        return "binary" if t == "retrieval_score" else t
    if head in {"direct_ef", "direct_ef_video"}:
        return "regression"
    if head in {"lv_mask", "lv_segmentation", "plax_landmarks"}:
        return "spatial_qc"
    val = evidence.get("value")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return "regression"
    if isinstance(val, dict) and isinstance(val.get("probabilities"), dict) and len(val["probabilities"]) > 2:
        return "multiclass"
    if isinstance(val, dict) and ("abnormal_prob" in val or "score" in val):
        return "binary"
    return "spatial_qc"


class VergeCacheCorrectionHook:
    """Pluggable actor-safe VERGE correction hook reading precomputed OOF / Val / Test JSONL caches."""

    def __init__(
        self,
        *,
        name: str = "verge_m2_dist",
        cache_paths: Iterable[str | Path] = (),
        cache_records: Iterable[dict[str, Any]] = (),
        vlm_cache_paths: Iterable[str | Path] = (),
        vlm_cache_records: Iterable[dict[str, Any]] = (),
        high_risk_threshold: float = 0.75,
        min_fold_agreement_for_crosscheck: float = 0.79,
        strict_gt_free: bool = True,
    ) -> None:
        self.name = name
        self.high_risk_threshold = float(high_risk_threshold)
        self.min_fold_agreement_for_crosscheck = float(min_fold_agreement_for_crosscheck)
        self._typed: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
        self._by_key_model_head_tt: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._by_key_model_head: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._vlm_index: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.record_count = 0
        self.vlm_record_count = 0
        self.stats: dict[str, int] = {
            "calls": 0,
            "hits": 0,
            "vlm_hits": 0,
            "unsupported_no_op": 0,
            "adjust_value": 0,
            "flag_uncertain": 0,
            "recommend_crosscheck": 0,
            "no_op": 0,
        }

        for p in cache_paths:
            self._ingest(_iter_jsonl_or_json(Path(p)), target="main", strict_gt_free=strict_gt_free)
        self._ingest(cache_records, target="main", strict_gt_free=strict_gt_free)

        for p in vlm_cache_paths:
            self._ingest(_iter_jsonl_or_json(Path(p)), target="vlm", strict_gt_free=strict_gt_free)
        self._ingest(vlm_cache_records, target="vlm", strict_gt_free=strict_gt_free)

    def _ingest(self, records: Iterable[dict[str, Any]], *, target: str, strict_gt_free: bool) -> None:
        gran_rank = {"single": 1, "single_video": 1, "subset": 2, "full_study": 3}
        for raw in records:
            if strict_gt_free:
                assert_gt_free_payload(raw, f"{target}_cache")
            clean = {k: raw[k] for k in ALLOWED_CACHE_FIELDS if k in raw and raw[k] is not None}
            keys: list[str] = []
            for f in ("study_key", "study_handle", "study_id", "clip_key", "video_id", "sample_id"):
                v = clean.get(f)
                if v is not None and str(v).strip():
                    sv = str(v).strip()
                    if sv not in keys:
                        keys.append(sv)
            head = _norm_head(clean.get("native_head") or clean.get("head") or clean.get("task"))
            model = _norm_model(clean.get("model") or clean.get("source_model") or clean.get("tool"))
            if not keys or not head:
                continue
            if target == "vlm":
                self.vlm_record_count += 1
                for ek in keys:
                    self._vlm_index[(ek, model, head)] = clean
                continue

            self.record_count += 1
            raw_gran = str(clean.get("gran_level") or "full_study").lower()
            gran = "single_video" if raw_gran in {"single", "single_video"} else raw_gran
            tt = str(clean.get("task_type") or "").strip().lower()
            if not tt:
                cp = clean.get("corrected_probs") or clean.get("class_probs")
                if isinstance(cp, list):
                    tt = "multiclass" if len(cp) >= 3 else ("binary" if len(cp) == 2 else "regression")
                elif isinstance(cp, dict):
                    tt = "multiclass" if len(cp) >= 3 else "binary"
                else:
                    tt = "regression"
            rank = gran_rank.get(gran, 2)
            for ek in keys:
                if tt:
                    self._typed[(ek, model, head, tt, gran)] = clean
                    prev = self._by_key_model_head_tt.get((ek, model, head, tt))
                    if prev is None or rank >= gran_rank.get(str(prev.get("gran_level") or "").lower(), 2):
                        self._by_key_model_head_tt[(ek, model, head, tt)] = clean
                prev2 = self._by_key_model_head.get((ek, model, head))
                if prev2 is None or rank >= gran_rank.get(str(prev2.get("gran_level") or "").lower(), 2):
                    self._by_key_model_head[(ek, model, head)] = clean

    def _extract_entity_keys(self, evidence: dict[str, Any]) -> list[str]:
        keys: list[str] = []
        prov = evidence.get("provenance") or {}
        scope = str(prov.get("input_scope") or "full_study").lower()
        is_single = scope in {"single", "single_video"}
        # For single_video scope, ONLY match exact clip/video identifiers (never fall back to study_key,
        # because a study has 30-80 clips and cross-clip substitution corrupts canonical-view predictions).
        fields = ("video_id", "clip_key", "artifact_path") if is_single else (
            "study_id", "study_handle", "study_key", "video_id", "clip_key", "artifact_path"
        )
        for cont in (prov, evidence):
            for f in fields:
                v = cont.get(f)
                if v is not None and str(v).strip():
                    sv = Path(str(v)).stem if f == "artifact_path" else str(v).strip()
                    if sv not in keys:
                        keys.append(sv)
                    if not is_single and f in ("study_id", "study_handle"):
                        if sv.startswith("sv:") and sv.count(":") >= 2:
                            parts = sv.split(":", 2)
                            for part in (parts[1], parts[2], _study_hash_16(parts[2])):
                                if part and part not in keys:
                                    keys.append(part)
                        elif len(sv) != 16:
                            hk = _study_hash_16(sv)
                            if hk not in keys:
                                keys.append(hk)
        return keys

    def _lookup(self, evidence: dict[str, Any], head: str, htype: str) -> dict[str, Any] | None:
        model = _norm_model(evidence.get("source_model"))
        scope = str((evidence.get("provenance") or {}).get("input_scope") or "full_study").lower()
        pref_gran = "single_video" if scope in {"single", "single_video"} else "full_study"
        tt = "binary" if htype == "retrieval_score" else htype
        for ek in self._extract_entity_keys(evidence):
            hit = self._typed.get((ek, model, head, tt, pref_gran))
            if hit is not None:
                return hit
            # Strictly prevent single_video episodes from falling back to full_study VERGE rows
            # (a full_study record may share a representative clip_key with one of its clips).
            if pref_gran == "single_video":
                continue
            hit2 = self._by_key_model_head_tt.get((ek, model, head, tt))
            if hit2 is not None:
                return hit2
            hit3 = self._by_key_model_head.get((ek, model, head))
            if hit3 is not None:
                return hit3
        return None

    def _lookup_vlm_reason(self, evidence: dict[str, Any], head: str) -> str | None:
        if not self._vlm_index:
            return None
        model = _norm_model(evidence.get("source_model"))
        for ek in self._extract_entity_keys(evidence):
            rec = self._vlm_index.get((ek, model, head))
            if rec:
                diag = str(rec.get("visual_diagnosis") or rec.get("reason") or "").strip()
                if diag:
                    self.stats["vlm_hits"] += 1
                    return diag[:180]
        return None

    def _suggest_crosscheck(self, head: str, evidence: dict[str, Any], store: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
        if not (evidence.get("provenance") or {}).get("study_id"):
            return None
        cands = CROSS_CHECK_MAP.get(head) or []
        acquired = {str(r.get("native_head") or r.get("concept") or "") for r in store.values()}
        for cc in cands:
            if not any(c in acquired for c in cc.get("concepts", [])):
                return {"tool": "predict_echo", "model": cc["model"], "concepts": list(cc["concepts"]), "note": cc.get("note", "")}
        return None

    def _rec(self, dec: CorrectionDecision) -> CorrectionDecision:
        self.stats[dec.action] = self.stats.get(dec.action, 0) + 1
        return dec

    def assess_and_correct(
        self,
        evidence: dict[str, Any],
        store: dict[str, dict[str, Any]],
        question: str,
    ) -> CorrectionDecision:
        self.stats["calls"] += 1
        assert_gt_free_payload(evidence, "evidence")

        # Hard U_* unsupported-concept safety guard (100% no_op)
        if detect_unsupported_concepts(question):
            self.stats["unsupported_no_op"] += 1
            return self._rec(CorrectionDecision(action="no_op", model_version=self.name))

        head = _norm_head(evidence.get("native_head") or evidence.get("concept"))
        htype = _infer_head_type(head, evidence)
        pred = self._lookup(evidence, head, htype)
        if pred is None:
            return self._rec(CorrectionDecision(action="no_op", model_version=self.name))

        self.stats["hits"] += 1
        ver = str(pred.get("model_version") or self.name)
        risk = _sfloat(pred.get("error_risk"))
        ens_std = _sfloat(pred.get("ensemble_std"))
        fold_agr = _sfloat(pred.get("fold_agreement"))
        is_high_risk = (risk is not None and risk >= self.high_risk_threshold) or (
            fold_agr is not None and fold_agr < self.min_fold_agreement_for_crosscheck
        )
        vlm_diag = self._lookup_vlm_reason(evidence, head) if is_high_risk else None
        cc = self._suggest_crosscheck(head, evidence, store) if is_high_risk else None

        # --- 1. REGRESSION ---
        if htype == "regression":
            raw_v = _sfloat(evidence.get("value"))
            if raw_v is None:
                return self._rec(CorrectionDecision(action="no_op", model_version=ver))
            corr_v = _sfloat(pred.get("corrected_value"))
            if corr_v is None:
                dy = _sfloat(pred.get("delta_y"))
                pe = _sfloat(pred.get("predicted_error"))
                corr_v = (raw_v + dy) if dy is not None else ((raw_v - pe) if pe is not None else None)
            if corr_v is None:
                return self._rec(CorrectionDecision(action="no_op", model_version=ver))
            min_adj, lo, hi = REG_BOUNDS.get(head, (0.05, -1e6, 1e6))
            corr_v = _clamp(corr_v, lo, hi)
            delta = corr_v - raw_v
            pred_err = _sfloat(pred.get("predicted_error"))
            if pred_err is None:
                pred_err = raw_v - corr_v

            parts = [f"VERGE residual adjustment ({delta:+.3f})"]
            if ens_std is not None:
                parts.append(f"5fold_std={ens_std:.3f}")
            if risk is not None:
                parts.append(f"risk={risk:.2f}")
            if vlm_diag:
                parts.append(f"VLM_diag={vlm_diag}")
            elif pred.get("visual_diagnosis"):
                parts.append(f"VLM_diag={str(pred['visual_diagnosis'])[:150]}")
            reason = "; ".join(parts)[:280]

            if abs(delta) >= min_adj:
                return self._rec(CorrectionDecision(
                    action="adjust_value",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    corrected_value=round(corr_v, 4),
                    error_risk=round(risk, 4) if risk is not None else None,
                    ensemble_std=round(ens_std, 4) if ens_std is not None else None,
                    fold_agreement=round(fold_agr, 4) if fold_agr is not None else None,
                    suggested_tool=cc,
                    reason=reason,
                ))
            if is_high_risk:
                return self._rec(CorrectionDecision(
                    action="recommend_crosscheck" if cc else "flag_uncertain",
                    model_version=ver,
                    predicted_error=round(pred_err, 4),
                    error_risk=round(risk, 4) if risk is not None else None,
                    ensemble_std=round(ens_std, 4) if ens_std is not None else None,
                    suggested_tool=cc,
                    reason=reason,
                ))
            return self._rec(CorrectionDecision(action="no_op", model_version=ver))

        # --- 2. BINARY / RETRIEVAL ---
        if htype in {"binary", "retrieval_score"}:
            val = evidence.get("value")
            p_raw = _sfloat(val.get("abnormal_prob") if isinstance(val, dict) else val)
            if p_raw is None and isinstance(val, dict):
                p_raw = _sfloat(val.get("score"))
            if p_raw is None:
                return self._rec(CorrectionDecision(action="no_op", model_version=ver))
            p_corr = _sfloat(pred.get("corrected_value"))
            if p_corr is None:
                cp = pred.get("corrected_probs")
                if isinstance(cp, list) and len(cp) == 2:
                    p_corr = _sfloat(cp[1])
            if p_corr is None:
                return self._rec(CorrectionDecision(action="no_op", model_version=ver))
            p_corr = _clamp(p_corr, 0.0, 1.0)
            is_abn = p_corr >= 0.5
            if head == "LVWallThickness-increased-modsev":
                cal_cls = (
                    "Moderate-to-Severe LVH"
                    if is_abn
                    else "Not Moderate-to-Severe (Normal or Mild — use LVWallThickness-increased-any to distinguish)"
                )
            elif head == "RASize":
                cal_cls = "Normal" if p_corr < 0.5 else ("Moderate-to-Severe" if p_corr >= 0.72 else "Mild")
            else:
                cal_cls = "ABNORMAL (present)" if is_abn else "NORMAL (absent)"

            parts = [f"VERGE 5-fold calibrated prob {p_raw:.3f}->{p_corr:.3f}"]
            if fold_agr is not None:
                parts.append(f"fold_agree={fold_agr:.2f}")
            if risk is not None:
                parts.append(f"risk={risk:.2f}")
            if vlm_diag:
                parts.append(f"VLM_diag={vlm_diag}")
            return self._rec(CorrectionDecision(
                action="adjust_value",
                model_version=ver,
                predicted_error=round(p_raw - p_corr, 4),
                corrected_value=round(p_corr, 4),
                corrected_probs={"Abnormal": round(p_corr, 4), "Normal": round(1.0 - p_corr, 4)},
                corrected_class=cal_cls,
                corrected_abnormal=is_abn,
                error_risk=round(risk, 4) if risk is not None else None,
                fold_agreement=round(fold_agr, 4) if fold_agr is not None else None,
                suggested_tool=cc,
                reason="; ".join(parts)[:280],
            ))

        # --- 3. MULTICLASS (3-CLASS) ---
        if htype == "multiclass":
            spec = PANECHO_HEADS.get(head) or {}
            classes: list[str] = list(spec.get("classes") or [])
            norm_idx = int(spec.get("normal_index", 2))
            raw_cp = pred.get("corrected_probs") or pred.get("class_probs")
            prob_map: dict[str, float] = {}
            if isinstance(raw_cp, dict):
                for k, v in raw_cp.items():
                    fv = _sfloat(v)
                    if fv is not None:
                        prob_map[str(k)] = max(0.0, fv)
            elif isinstance(raw_cp, list) and len(raw_cp) == 3 and len(classes) == 3:
                # VERGE train_nn canonical ordinal order is [normal/none, mild, mod-sev]
                non_norm = [c for i, c in enumerate(classes) if i != norm_idx]
                ordered_cls = [classes[norm_idx], non_norm[0], non_norm[1]]
                for cname, v in zip(ordered_cls, raw_cp):
                    fv = _sfloat(v)
                    if fv is not None:
                        prob_map[cname] = max(0.0, fv)
            if not prob_map:
                # Fallback for binary-only VLM records covering multiclass heads (e.g. B_LA_DIL on LASize)
                p_abn_fb = _sfloat(pred.get("corrected_value"))
                if p_abn_fb is not None:
                    p_abn_fb = _clamp(p_abn_fb, 0.0, 1.0)
                    is_abn_fb = p_abn_fb >= 0.5
                    cal_cls_fb = "ABNORMAL (present)" if is_abn_fb else "Normal / None-or-Trace"
                    val = evidence.get("value")
                    p_raw_abn = _sfloat(val.get("abnormal_prob") if isinstance(val, dict) else val) or 0.0
                    diag_s = str(pred.get("visual_diagnosis") or pred.get("reason") or f"p_abn={p_abn_fb:.3f}")
                    return self._rec(CorrectionDecision(
                        action="adjust_value",
                        model_version=ver,
                        predicted_error=round(p_raw_abn - p_abn_fb, 4),
                        corrected_value=round(p_abn_fb, 4),
                        corrected_class=cal_cls_fb,
                        corrected_abnormal=is_abn_fb,
                        error_risk=round(risk, 4) if risk is not None else None,
                        suggested_tool=cc,
                        reason=f"VERGE binary-level check on {head}: {diag_s}"[:280],
                    ))
                return self._rec(CorrectionDecision(action="no_op", model_version=ver))
            s_tot = sum(prob_map.values())
            if s_tot > 0:
                prob_map = {k: round(v / s_tot, 4) for k, v in prob_map.items()}
            top_native = max(prob_map.items(), key=lambda kv: kv[1])[0]
            cal_cls = _format_clinical_multiclass_label(head, top_native)
            p_norm = prob_map.get(classes[norm_idx], 0.0) if (classes and 0 <= norm_idx < len(classes)) else 0.0
            p_abn = _clamp(1.0 - p_norm, 0.0, 1.0)
            is_abn = top_native != classes[norm_idx] if (classes and 0 <= norm_idx < len(classes)) else (p_abn >= 0.5)
            val = evidence.get("value")
            p_raw_abn = _sfloat(val.get("abnormal_prob") if isinstance(val, dict) else val) or 0.0

            parts = [f"VERGE 5-fold calibrated tier='{cal_cls}' (p_abn={p_abn:.3f})"]
            if fold_agr is not None:
                parts.append(f"fold_agree={fold_agr:.2f}")
            if risk is not None:
                parts.append(f"risk={risk:.2f}")
            if vlm_diag:
                parts.append(f"VLM_diag={vlm_diag}")
            return self._rec(CorrectionDecision(
                action="adjust_value",
                model_version=ver,
                predicted_error=round(p_raw_abn - p_abn, 4),
                corrected_value=round(p_abn, 4),
                corrected_probs=prob_map,
                corrected_class=cal_cls,
                corrected_abnormal=is_abn,
                error_risk=round(risk, 4) if risk is not None else None,
                fold_agreement=round(fold_agr, 4) if fold_agr is not None else None,
                suggested_tool=cc,
                reason="; ".join(parts)[:280],
            ))

        return self._rec(CorrectionDecision(action="no_op", model_version=ver))


def build_correction_hook(
    mode: str,
    *,
    cache_paths: Iterable[str | Path] = (),
    vlm_cache_paths: Iterable[str | Path] = (),
    strict_gt_free: bool = True,
) -> ToolCorrectionHook:
    """Factory creating a standardized ToolCorrectionHook for all ablation modes."""
    m = (mode or "none").strip().lower()
    if m in {"none", "null", "off"}:
        return NullCorrectionHook()
    if m not in {"m0", "m2", "m2_dist", "m2_sign4", "vlm", "hybrid_vlm"}:
        raise ValueError(f"Unsupported correction mode: {mode!r}")
    paths = [Path(p) for p in cache_paths if p]
    if not paths:
        raise ValueError(f"Correction mode {mode!r} requires at least one --correction-cache path")
    vlm_paths = [Path(p) for p in vlm_cache_paths if p] if m == "hybrid_vlm" else []
    return VergeCacheCorrectionHook(
        name=f"verge_{m}",
        cache_paths=paths,
        vlm_cache_paths=vlm_paths,
        strict_gt_free=strict_gt_free,
    )
