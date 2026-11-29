"""GT-free Study Cache Backend and Visual Foundation Model Output Formatters.

Strictly GT-free: never reads structured clinical measurement tables or dataset answers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..tools.catalog import ECHOPRIME_HEADS, PANECHO_HEADS
from .evidence import validate_cache


def format_panecho_head(head: str, raw_val: Any) -> tuple[Any, str | None]:
    """Normalize PanEcho raw head output into an unambiguous typed value + unit."""
    spec = PANECHO_HEADS[head]
    htype = spec["type"]
    if htype == "regression":
        v = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
        return round(v, 3), spec.get("unit")
    if htype == "binary":
        p_pos = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
        p_neg = max(0.0, 1.0 - p_pos)
        pos_name = spec["positive_class"]
        neg_name = spec["negative_class"]
        top_class = pos_name if p_pos >= 0.5 else neg_name
        margin = abs(p_pos - p_neg)
        return {
            "probabilities": {pos_name: round(p_pos, 4), neg_name: round(p_neg, 4)},
            "abnormal_prob": round(p_pos, 4),
            "top_class": top_class,
            "margin": round(margin, 4),
        }, "probability"
    # multiclass
    probs = [float(x) for x in raw_val]
    classes = spec["classes"]
    norm_idx = spec["normal_index"]
    prob_map = {c: round(p, 4) for c, p in zip(classes, probs, strict=True)}
    order = sorted(probs, reverse=True)
    top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    p_abn = max(0.0, 1.0 - probs[norm_idx])
    mod_sev_prob = None
    for c, p in zip(classes, probs):
        cl = c.lower()
        if "mild" not in cl and any(tok in cl for tok in ("moderately", "moderate", "severe")):
            mod_sev_prob = round(p, 4)
            break
    out: dict[str, Any] = {
        "probabilities": prob_map,
        "abnormal_prob": round(p_abn, 4),
        "top_class": classes[top_idx],
        "margin": round(order[0] - order[1], 4) if len(order) >= 2 else 1.0,
    }
    if mod_sev_prob is not None:
        out["mod_sev_prob"] = mod_sev_prob
    return out, "probability"


def format_echoprime_head(head: str, raw_val: Any) -> tuple[Any, str | None]:
    """Normalize EchoPrime retrieval output into an unambiguous typed value + unit."""
    spec = ECHOPRIME_HEADS[head]
    v = float(raw_val[0]) if isinstance(raw_val, list) else float(raw_val)
    if spec["type"] == "regression":
        return round(v, 3), spec.get("unit")
    return {
        "score": round(v, 4),
        "abnormal_prob": round(v, 4),
        "note": "uncalibrated_retrieval_score_0_1",
    }, "score_0_1"


class StudyCacheBackend:
    """Fast GT-free provider of cached PanEcho, EchoPrime, and DICOM demographic predictions.

    Backed either by a pre-exported GT-free study bundle JSON (<1 ms reads for
    zero-shot / SFT / GRPO) or directly by a live visual runtime cache.
    """

    def __init__(
        self,
        *,
        fast_bundle_path: str | Path | None = None,
        runtime_root: str | Path | None = None,
        cache_only: bool = True,
    ):
        self.fast_bundle: dict[str, Any] | None = None
        self.runtime_root = Path(runtime_root).resolve() if runtime_root else None
        self.cache_only = cache_only
        self._index: dict[str, Any] | None = None
        self._visual = None
        self._cache = None

        if fast_bundle_path is not None:
            raw = json.loads(Path(fast_bundle_path).read_text(encoding="utf-8"))
            validate_cache(raw)
            if raw.get("actor_safe") is not True:
                raise ValueError("Fast study bundle must be marked actor_safe=True")
            self.fast_bundle = raw

    def _ensure_live(self) -> None:
        if self._index is not None:
            return
        if self.runtime_root is None:
            raise ValueError("Neither fast_bundle_path nor runtime_root was provided")
        self._index = json.loads((self.runtime_root / "index.json").read_text(encoding="utf-8"))
        validate_cache(self._index)
        if self._index.get("actor_safe") is not True:
            raise ValueError("Unapproved runtime bundle")
        from ..imaging.cache import VisualCache
        from ..models.visual import NativeVisualModels, ReadOnlyCache, ReadOnlyNative

        croot = self._index["live"]["cache_root"]
        if self.cache_only:
            self._cache = ReadOnlyCache(croot)
            self._visual = ReadOnlyNative(self._index["live"]["paths"], self._index, self._cache)
        else:
            self._cache = VisualCache(croot)
            self._visual = NativeVisualModels(self._index["live"]["paths"], self._index, self._cache)

    def get_inventory(self, study_id: str) -> dict[str, Any]:
        if self.fast_bundle is not None:
            st = self.fast_bundle["studies"].get(study_id)
            if st is None:
                raise ValueError(f"Unknown study_id: {study_id}")
            return dict(st["inventory"])
        self._ensure_live()
        st = self._index["studies"].get(study_id)
        if st is None:
            raise ValueError(f"Unknown study_id: {study_id}")
        objs = st["objects"]
        videos = [o for o in objs if o.get("frames", 1) > 1]
        return {
            "object_count": len(objs),
            "video_count": len(videos),
            "panecho_compatible_videos": sum(bool(o["compatibility"].get("panecho")) for o in videos),
            "echoprime_compatible_videos": sum(bool(o["compatibility"].get("echoprime")) for o in videos),
        }

    def get_demographics(self, study_id: str) -> dict[str, Any]:
        if self.fast_bundle is not None:
            st = self.fast_bundle["studies"].get(study_id)
            if st is None:
                raise ValueError(f"Unknown study_id: {study_id}")
            return dict(st.get("demographics") or {})
        self._ensure_live()
        from ..imaging.cache import file_identity
        from ..imaging.context import study_context

        st = self._index["studies"][study_id]
        spec = {
            "version": "dicom_demographics_consensus_v1",
            "objects": [file_identity(o["dicom_path"]) for o in st["objects"]],
        }
        ctx = self._cache.read("patient_context", spec)
        if ctx is None and not self.cache_only:
            ctx = study_context(st["objects"], self._cache)
        if ctx is None:
            return {"status": "unavailable"}
        out = {"status": ctx.get("status", "unverified")}
        if ctx.get("metadata"):
            out.update(ctx["metadata"])
        if ctx.get("sex"):
            out["sex"] = ctx["sex"]
        return out

    def get_predictions(self, study_id: str, model: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        norm_model = "echoprime_corrected" if model == "echoprime" else model
        if self.fast_bundle is not None:
            st = self.fast_bundle["studies"].get(study_id)
            if st is None:
                raise ValueError(f"Unknown study_id: {study_id}")
            pred = st.get("predictions", {}).get(norm_model)
            if pred is None:
                return None, {"cache_hit": False, "gpu_seconds": 0.0}
            return pred, {"cache_hit": True, "gpu_seconds": 0.0}
        self._ensure_live()
        st = self._index["studies"].get(study_id)
        if st is None:
            raise ValueError(f"Unknown study_id: {study_id}")
        family = "panecho" if norm_model == "panecho" else "echoprime"
        objs = [o for o in st["objects"] if o["compatibility"].get(family)]
        if not objs:
            return None, {"cache_hit": False, "gpu_seconds": 0.0}
        p = st.get("video_cache", {}).get(family)
        legacy = {x["video_id"]: x for x in json.loads((self.runtime_root / p).read_text())} if p else {}
        if self.cache_only and not self._visual.ready(norm_model, objs, "full_study", legacy):
            return None, {"cache_hit": False, "gpu_seconds": 0.0}
        pred, cost = self._visual.predict(norm_model, objs, "full_study", legacy)
        return pred, {"cache_hit": not bool(cost.get("new_videos")), "gpu_seconds": float(cost.get("gpu_seconds", 0.0))}
