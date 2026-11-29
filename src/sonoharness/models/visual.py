import math

"""Cache-first native PanEcho/EchoPrime pixel encoders and study aggregation."""

import io
import time
import warnings
from pathlib import Path

import numpy as np

try:
    from ..imaging.cache import file_identity
    from ..imaging.cache import signature as signature
except ImportError:
    from imaging.cache import file_identity
from .study import EchoPrimeRetrieval, aggregate_panecho

COARSE = [
    "A2C",
    "A3C",
    "A4C",
    "A5C",
    "Apical_Doppler",
    "Doppler_Parasternal_Long",
    "Doppler_Parasternal_Short",
    "Parasternal_Long",
    "Parasternal_Short",
    "SSN",
    "Subcostal",
]
_POOL = {}


def gpu_timer(fn):
    import torch

    torch.cuda.synchronize()
    t = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t


class NativeVisualModels:
    def __init__(self, config, index, cache):
        self.cfg = config
        self.index = index
        self.cache = cache

    def fingerprint(self, family):
        value = dict(self.index["live"]["model_fingerprints"][family])
        if family == "echoprime":
            value["view_classifier"] = self.index["live"]["model_fingerprints"]["view"]
        return value

    def video_spec(self, obj, family):
        spec = {
            "model": self.fingerprint(family),
            "input": file_identity(obj["dicom_path"]),
            "sampling": "four_random_16_seed_by_original_video_index"
            if family == "panecho"
            else "first_16_stride2_native_mask_crop",
            "seed": obj["sampling_index"],
            "preprocessing": "wp35_native_v1",
        }
        if family == "panecho" and self.index["live"].get("strict_panecho_sampling"):
            spec["sampling"] += "__validated_v2"
            spec["clip_starts"] = (
                np.random.RandomState(obj["sampling_index"])
                .randint(0, max(1, obj["frames"] - 15), size=4)
                .tolist()
            )
        return spec

    def _model(self, family):
        from .encoders import load_echoprime, load_panecho

        key = (family, self.cfg["pretrained_root"])
        if key not in _POOL:
            if family == "panecho":
                _POOL[key] = load_panecho(self.cfg, "cuda:0")[0]
            else:
                _POOL[key] = load_echoprime(self.cfg, "cuda:0", io.StringIO())[:3]
        return _POOL[key]

    def _clip(self, obj):
        import torch


        m, module, vendor = self._model("echoprime")
        # Native process_dicoms is used unchanged; temporary input directory is new.
        import tempfile

        directory = Path(tempfile.mkdtemp(prefix="echo_", dir=self.cache.root))
        target = directory / "input"
        # Only preprocessing; do not encode the video to classify its first frame.
        import contextlib
        from unittest.mock import patch

        import pydicom

        original = pydicom.dcmread

        def read(*a, **kw):
            ds = original(*a, **kw)
            ds.pixel_array_options(use_v2_backend=True)
            return ds

        target.mkdir()
        (target / "input.dcm").symlink_to(obj["dicom_path"])
        from .encoders import cwd

        log = io.StringIO()
        try:
            with (
                cwd(vendor),
                patch.object(pydicom, "dcmread", read),
                contextlib.redirect_stdout(log),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                x = m.process_dicoms(str(target))
            if "Error masking returned as is." in log.getvalue():
                raise ValueError("Native masking fallback")
            if (
                x.shape != (1, 3, 16, 224, 224)
                or not torch.isfinite(x).all()
                or x.std() < 1e-6
            ):
                raise ValueError("Invalid native clip")
            return x, m
        finally:
            (target / "input.dcm").unlink()
            target.rmdir()
            directory.rmdir()

    def view(self, obj, legacy=None):
        spec = self.video_spec(obj, "echoprime")
        value = self.cache.read("views", spec)
        if value is not None:
            return value, {"kind": "view_cache_hit", "gpu_seconds": 0, "new_videos": 0}
        # Import only a real probability vector under the explicitly pinned legacy version.
        if legacy and legacy.get("view_prob") is not None:
            value = {
                "view": legacy["view"],
                "probabilities": legacy["view_prob"],
                "source": "versioned_legacy_view_classifier",
                "version": self.fingerprint("echoprime"),
            }
            self.cache.write("views", spec, value)
            return value, {
                "kind": "legacy_view_cache_reuse",
                "gpu_seconds": 0,
                "new_videos": 0,
            }
        x, m = self._clip(obj)
        import torch

        with torch.inference_mode():
            logits, seconds = gpu_timer(
                lambda: m.view_classifier(x[:, :, 0].to(m.device))
            )
        prob = torch.softmax(logits.detach(), 1)[0].cpu().tolist()
        value = {
            "view": COARSE[int(np.argmax(prob))],
            "probabilities": prob,
            "source": "online_echoprime_view_classifier",
            "version": self.fingerprint("echoprime"),
        }
        self.cache.write("views", spec, value)
        return value, {
            "kind": "online_view_inference",
            "gpu_seconds": seconds,
            "new_videos": 1,
        }

    def video(self, obj, family, legacy=None):
        spec = self.video_spec(obj, family)
        value = self.cache.read("videos_" + family, spec)
        strict = family == "panecho" and self.index["live"].get(
            "strict_panecho_sampling"
        )
        if value is not None:
            if strict and value.get("clip_starts") != spec["clip_starts"]:
                raise ValueError("Strict sampling cache payload does not match its key")
            return value, {
                "kind": "video_feature_cache_hit",
                "gpu_seconds": 0,
                "new_videos": 0,
            }
        if strict:
            old_spec = {k: v for k, v in spec.items() if k != "clip_starts"}
            old_spec["sampling"] = "four_random_16_seed_by_original_video_index"
            old_live = self.cache.read("videos_panecho", old_spec)
            # Import an old realization only when all four actual starts match.
            legacy = next(
                (
                    row
                    for row in [old_live, legacy]
                    if row and row.get("clip_starts") == spec["clip_starts"]
                ),
                None,
            )
        # Legacy caches use the pinned native pixel transformations/weights, never GT.
        if legacy and self.index["live"].get("allow_legacy_feature_import", True):
            valid = (
                family == "echoprime" and len(legacy.get("embedding", [])) == 523
            ) or (family == "panecho" and len(legacy.get("clip_starts") or []) == 4)
            if valid:
                self.cache.write("videos_" + family, spec, legacy)
                return legacy, {
                    "kind": "legacy_video_feature_reuse",
                    "gpu_seconds": 0,
                    "new_videos": 0,
                }
        import torch

        if family == "panecho":
            from .encoders import clean, iter_pixels, panecho_clip

            model = self._model("panecho")
            rng = np.random.RandomState(obj["sampling_index"])
            n = obj["frames"]
            starts = rng.randint(0, max(1, n - 15), size=4).tolist()
            wanted = sorted({min(i, n - 1) for s in starts for i in range(s, s + 16)})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                decoded = dict(
                    zip(
                        wanted,
                        iter_pixels(obj["dicom_path"], indices=wanted, raw=False),
                    )
                )
            outputs = []
            seconds = 0
            for start in starts:
                x = (
                    panecho_clip(
                        [decoded[min(i, n - 1)] for i in range(start, start + 16)]
                    )
                    .unsqueeze(0)
                    .to("cuda:0")
                )
                with torch.inference_mode():
                    y, dt = gpu_timer(lambda: model(x))
                seconds += dt
                outputs.append({k: v[0].detach().cpu().numpy() for k, v in y.items()})
            prediction = {
                k: np.mean([y[k] for y in outputs], axis=0) for k in outputs[0]
            }
            value = {
                "video_id": obj["object_id"],
                "prediction": clean(
                    {
                        k: float(v[0]) if v.size == 1 else v
                        for k, v in prediction.items()
                    }
                ),
                "clip_starts": starts,
            }
        else:
            x, m = self._clip(obj)
            with torch.inference_mode():
                encoded, seconds = gpu_timer(lambda: m.encode_study(x.to(m.device)))
            value = {
                "video_id": obj["object_id"],
                "embedding": encoded[0].detach().cpu().tolist(),
                "view": COARSE[int(encoded[0, 512:].argmax())],
            }
        self.cache.write("videos_" + family, spec, value)
        return value, {
            "kind": "online_video_inference",
            "gpu_seconds": seconds,
            "new_videos": 1,
        }

    def predict(self, model, objects, scope, legacy):
        family = "panecho" if model == "panecho" else "echoprime"
        spec = {
            "model": model,
            "video_specs": [self.video_spec(o, family) for o in objects],
            "aggregation": "native_mean_clip_video_v1"
            if family == "panecho"
            else "native_section_top50_" + model,
            "input_scope": scope,
        }
        prediction = self.cache.read("study_predictions", spec)
        if prediction is not None:
            return prediction, {
                "kind": "prediction_cache_hit",
                "gpu_seconds": 0,
                "new_videos": 0,
                "cache_key": self.cache.key("study_predictions", spec),
            }
        rows = []
        cost = {
            "kind": "video_feature_cache_reuse",
            "gpu_seconds": 0,
            "new_videos": 0,
            "reused_videos": 0,
        }
        for o in objects:
            row, c = self.video(o, family, legacy.get(o["object_id"]))
            rows.append(row)
            cost["gpu_seconds"] += c["gpu_seconds"]
            cost["new_videos"] += c["new_videos"]
            cost["reused_videos"] += not c["new_videos"]
        if family == "panecho":
            prediction = aggregate_panecho(rows)
        else:
            key = ("retrieval", self.cfg["pretrained_root"])
            if key not in _POOL:
                _POOL[key] = EchoPrimeRetrieval(self.index["echoprime_assets"])
            prediction = _POOL[key].predict(
                [r["embedding"] for r in rows], corrected=model.endswith("corrected")
            )
        from .encoders import clean

        prediction = clean(prediction)
        self.cache.write("study_predictions", spec, prediction)
        cost.update(
            kind="online_video_inference"
            if cost["new_videos"]
            else "video_feature_cache_reuse",
            cache_key=self.cache.key("study_predictions", spec),
        )
        return prediction, cost


from ..core.evidence import validate_cache
from ..imaging.cache import VisualCache


class CacheUnavailable(ValueError):
    pass


def clean_prediction(value):
    """Same nonfinite/list conversion as native encoders.clean, without imports."""
    if isinstance(value, dict):
        return {k: clean_prediction(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_prediction(v) for v in value]
    if hasattr(value, "tolist"):
        return clean_prediction(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class ReadOnlyCache(VisualCache):
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise ValueError("Existing cache directory required")

    def read(self, kind, spec):
        value = super().read(kind, spec)
        if value is not None:
            validate_cache(value)
        return value

    def write(self, *args, **kwargs):
        raise PermissionError("Cache writes and migration are disabled")


class ReadOnlyNative(NativeVisualModels):
    def _model(self, family):
        raise CacheUnavailable("Pixel encoding is disabled in read-only pilot")

    def _clip(self, obj):
        raise CacheUnavailable("Pixel decoding is disabled in read-only pilot")

    def view(self, obj, legacy=None):
        spec = self.video_spec(obj, "echoprime")
        value = self.cache.read("views", spec)
        if value is not None:
            return value, {"kind": "view_cache_hit", "gpu_seconds": 0, "new_videos": 0}
        if legacy and legacy.get("view_prob") is not None:
            return {
                "view": legacy["view"],
                "probabilities": legacy["view_prob"],
                "source": "versioned_legacy_view_classifier",
                "version": self.fingerprint("echoprime"),
            }, {
                "kind": "legacy_view_cache_reuse_readonly",
                "gpu_seconds": 0,
                "new_videos": 0,
            }
        raise CacheUnavailable("No matching existing view prediction")

    def video(self, obj, family, legacy=None):
        spec = self.video_spec(obj, family)
        value = self.cache.read("videos_" + family, spec)
        strict = family == "panecho" and self.index["live"].get(
            "strict_panecho_sampling"
        )
        if value is not None:
            if strict and value.get("clip_starts") != spec["clip_starts"]:
                raise CacheUnavailable("Strict sampling cache payload mismatch")
            return value, {
                "kind": "video_feature_cache_hit",
                "gpu_seconds": 0,
                "new_videos": 0,
            }
        if strict:
            old = {k: v for k, v in spec.items() if k != "clip_starts"}
            old["sampling"] = "four_random_16_seed_by_original_video_index"
            live = self.cache.read("videos_panecho", old)
            legacy = next(
                (
                    r
                    for r in [live, legacy]
                    if r and r.get("clip_starts") == spec["clip_starts"]
                ),
                None,
            )
        if legacy and self.index["live"].get("allow_legacy_feature_import", True):
            valid = (
                family == "echoprime" and len(legacy.get("embedding", [])) == 523
            ) or (family == "panecho" and len(legacy.get("clip_starts") or []) == 4)
            if valid:
                validate_cache(legacy)
                return legacy, {
                    "kind": "legacy_video_feature_reuse_readonly",
                    "gpu_seconds": 0,
                    "new_videos": 0,
                }
        raise CacheUnavailable("No matching existing video features")

    def prediction_spec(self, model, objects, scope):
        family = "panecho" if model == "panecho" else "echoprime"
        return {
            "model": model,
            "video_specs": [self.video_spec(o, family) for o in objects],
            "aggregation": "native_mean_clip_video_v1"
            if family == "panecho"
            else "native_section_top50_" + model,
            "input_scope": scope,
        }

    def ready(self, model, objects, scope, legacy):
        if not objects:
            return False
        try:
            if (
                self.cache.read(
                    "study_predictions", self.prediction_spec(model, objects, scope)
                )
                is None
            ):
                family = "panecho" if model == "panecho" else "echoprime"
                for obj in objects:
                    self.video(obj, family, legacy.get(obj["object_id"]))
            return True
        except (CacheUnavailable, ValueError):
            return False

    def predict(self, model, objects, scope, legacy):
        spec = self.prediction_spec(model, objects, scope)
        cached = self.cache.read("study_predictions", spec)
        if cached is not None:
            return cached, {
                "kind": "prediction_cache_hit",
                "gpu_seconds": 0,
                "new_videos": 0,
                "cache_key": self.cache.key("study_predictions", spec),
            }
        family = "panecho" if model == "panecho" else "echoprime"
        rows = [self.video(o, family, legacy.get(o["object_id"]))[0] for o in objects]
        if family == "panecho":
            result = aggregate_panecho(rows)
        else:
            if not hasattr(self, "_retrieval"):
                self._retrieval = EchoPrimeRetrieval(self.index["echoprime_assets"])
            result = self._retrieval.predict(
                [r["embedding"] for r in rows], corrected=model.endswith("corrected")
            )
        return clean_prediction(result), {
            "kind": "video_feature_cache_reuse_readonly",
            "gpu_seconds": 0,
            "new_videos": 0,
            "cache_key": self.cache.key("study_predictions", spec),
        }
