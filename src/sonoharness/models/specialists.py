"""Actual LVH, Dynamic and Doppler backends, with shared temporal/calibration evidence."""

import warnings
from pathlib import Path

import numpy as np

from ..imaging.cache import file_identity
from ..imaging.calibration import (
    doppler_point,
    lvh_transform,
    original_points,
    regions,
    space_measurement,
    spectral_regions,
)
from ..imaging.temporal import phase_candidates
from .encoders import clean, load_module
from .visual import gpu_timer

_POOL = {}


from ..imaging.dicom import frames


class Specialists:
    def __init__(self, cfg, cache):
        self.cfg = cfg
        self.cache = cache

    def _lvh(self):
        from unittest.mock import patch

        import torch
        import torchvision

        vendor = Path(self.cfg["cache_root"]) / "a2/wp37_vendor/lvh_8eb4bbd6aef6"
        if "lvh" not in _POOL:
            module = load_module("a2_lvh_model", vendor / "models.py")
            utils = load_module("a2_lvh_utils", vendor / "utils.py")
            orig = torchvision.models.segmentation.deeplabv3_resnet50
            with patch.object(
                torchvision.models.segmentation,
                "deeplabv3_resnet50",
                lambda *a, **kw: orig(*a, weights_backbone=None, **kw),
            ):
                model = module.PlaxModel()
            model.load_state_dict(
                torch.load(
                    Path(self.cfg["pretrained_root"])
                    / "a2/lvh/v1.0/hypertrophy_model.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            _POOL["lvh"] = (model.eval().cuda(), utils)
        return _POOL["lvh"]

    def lvh_points(self, images, transform):
        import torch

        model, native = self._lvh()
        batch = np.stack([native.crop_and_scale(frame[..., ::-1], res=(640, 480)) for frame in images])
        x = torch.from_numpy(batch.transpose(0, 3, 1, 2).copy()).float().div(255).cuda()
        with torch.inference_mode():
            logits, seconds = gpu_timer(lambda: model(x))
        maps = logits.cpu().numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            points = native.get_points_np(maps.transpose(0, 2, 3, 1))
        return original_points(points, transform), maps, seconds

    def lvh_sequence(self, obj):
        spec = {
            "input": file_identity(obj["dicom_path"]),
            "model": "lvh_8eb4bbd6aef6/hypertrophy_v1",
            "processing": "native_crop640x480_BGR_centroid0.3_inverse_v1",
        }
        cached = self.cache.read("lvh_sequence", spec)
        if cached is not None:
            return cached, {
                "gpu_seconds": 0,
                "new_videos": 0,
                "kind": "temporal_cache_hit",
            }
        a, fps, ds = frames(obj["dicom_path"])
        tr = lvh_transform(a.shape[1:])
        allpoints = []
        seconds = 0
        for i in range(0, len(a), 4):
            points, _, elapsed = self.lvh_points(a[i : i + 4], tr)
            allpoints.extend(points)
            seconds += elapsed
        pts = np.array(allpoints)
        length = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
        ph = phase_candidates(length, fps)
        result = clean(
            {
                "points": pts,
                "signal_LVID_pixels": length,
                "phase": ph,
                "transform": tr,
                "regions": regions(ds) if ds else [],
                "frames": len(a),
                "fps": fps,
                "channel_segments": {"LVPW": [0, 1], "LVID": [1, 2], "IVS": [2, 3]},
                "view": "Parasternal_Long",
                "clinical_validity": "unverified",
            }
        )
        self.cache.write("lvh_sequence", spec, result)
        return result, {
            "gpu_seconds": seconds,
            "new_videos": 1,
            "kind": "online_lvh_sequence",
        }

    def geometry(self, obj, measurement, frame_policy):
        names = {
            "LVIDd": ("LVID", "ED"),
            "LVIDs": ("LVID", "ES"),
            "IVSd": ("IVS", "ED"),
            "LVPWd": ("LVPW", "ED"),
            "plax_landmarks": (None, None),
        }
        if measurement not in names:
            return {
                "status": "unsupported",
                "reason": "Unsupported LVH measurement",
            }, {}
        seq, cost = self.lvh_sequence(obj)
        segment, phase = names[measurement]
        if isinstance(frame_policy, int):
            idx = frame_policy
            phase = "specified_frame_unverified"
        elif isinstance(frame_policy, str) and frame_policy.startswith("frame:"):
            idx = int(frame_policy.split(":")[1])
            phase = "specified_frame_unverified"
        elif frame_policy in [None, "auto", "cached_frame"]:
            opts = seq["phase"].get((phase or "ED") + "_candidates", [])
            if not opts:
                return {
                    "status": "failed",
                    "reason": "No reliable candidate phase",
                    "phase_analysis": seq["phase"],
                }, cost
            idx = opts[0]
        else:
            return {
                "status": "invalid_input",
                "reason": "Unsupported frame policy",
            }, cost
        if not 0 <= idx < seq["frames"]:
            return {"status": "invalid_input", "reason": "Frame outside video"}, cost
        pts = np.asarray(seq["points"][idx], dtype=float)
        required = pts if segment is None else pts[seq["channel_segments"][segment]]
        if not np.isfinite(required).all():
            return {"status": "failed", "reason": "Nonfinite native centroid"}, cost
        result = {
            "status": "unverified",
            "frame": idx,
            "phase": phase,
            "points_original": pts.tolist(),
            "coordinate_system": "original DICOM/AVI pixel centers",
            "transform": seq["transform"],
            "method": "native LVH heatmaps, thresholded centroids",
            "clinical_endpoint_validated": False,
            "model_version": "EchoNet-LVH:8eb4bbd6aef6/hypertrophy_v1",
        }
        if segment:
            pair = pts[seq["channel_segments"][segment]]
            result["pixel_length"] = float(np.linalg.norm(pair[1] - pair[0]))
            result["calibration"] = space_measurement(pair, seq["regions"])
        import cv2

        a, _, _ = frames(obj["dicom_path"])
        im = a[idx][..., ::-1].copy()
        for x, y in pts:
            if np.isfinite([x, y]).all():
                cv2.circle(im, (round(x), round(y)), 4, (0, 0, 255), -1)
        for left, right in zip(pts[:-1], pts[1:]):
            if not np.isfinite([left, right]).all():
                continue
            cv2.line(
                im,
                tuple(np.rint(left).astype(int)),
                tuple(np.rint(right).astype(int)),
                (0, 255, 0),
                2,
            )
        output = self.cache.root / "overlays"
        output.mkdir(exist_ok=True)
        path = output / (
            self.cache.key(
                "geometry",
                {"video": obj["object_id"], "frame": idx, "measurement": measurement},
            )
            + ".png"
        )
        if not path.exists():
            cv2.imwrite(str(path), im)
        result["overlay"] = str(path)
        return result, cost

    def dynamic_model(self, output):
        import torch
        import torchvision

        names = {"mask": "deeplabv3_resnet50_random.pt", "ef": "r2plus1d_18_32_2_pretrained.pt"}
        path = Path(self.cfg["pretrained_root"]) / "a2/dynamic/v1.0.0" / names[output]
        key = (output, path.resolve())
        if key not in _POOL:
            if output == "mask":
                model = torchvision.models.segmentation.deeplabv3_resnet50(
                    weights=None, weights_backbone=None, aux_loss=False
                )
                model.classifier[4] = torch.nn.Conv2d(256, 1, 1)
            else:
                model = torchvision.models.video.r2plus1d_18(weights=None)
                model.fc = torch.nn.Linear(model.fc.in_features, 1)
            # These configured official legacy weights carry NumPy checkpoint metadata.
            weights = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict({k.removeprefix("module."): v for k, v in weights.get("state_dict", weights).items()})
            _POOL[key] = model.eval().cuda()
        return _POOL[key]

    @staticmethod
    def dynamic_input(path):
        import cv2
        import torch

        a, fps, ds = frames(path)
        box = [0, 0, a.shape[2], a.shape[1]]
        if ds:
            rr = [r for r in regions(ds) if r["RegionSpatialFormat"] == 1]
            if len(rr) != 1:
                raise ValueError("No unique tissue crop for Dynamic transfer")
            r = rr[0]
            box = list(
                map(
                    int,
                    [
                        r["RegionLocationMinX0"],
                        r["RegionLocationMinY0"],
                        r["RegionLocationMaxX1"] + 1,
                        r["RegionLocationMaxY1"] + 1,
                    ],
                )
            )
        x0, y0, x1, y1 = box
        small = np.stack([cv2.resize(frame[y0:y1, x0:x1], (112, 112)) for frame in a])
        # Official external-test notebook estimates input-set mean/std. Here the set is one video.
        mean = small.astype(np.float32).mean((0, 1, 2))
        std = small.astype(np.float32).std((0, 1, 2))
        if np.any(std < 1):
            raise ValueError("Near-constant Dynamic input")
        x = torch.from_numpy(
            ((small.astype(np.float32) - mean) / std).transpose(0, 3, 1, 2)
        )
        return x, box, fps, mean, std, list(a.shape[1:3])

    @staticmethod
    def dynamic_mask(model, x):
        import torch

        with torch.inference_mode():
            logits, seconds = gpu_timer(lambda: model(x.cuda())["out"])
            return logits[:, 0].cpu().numpy(), seconds

    @staticmethod
    def dynamic_ef(model, x):
        import torch

        seconds, predictions = 0.0, []
        padded = torch.cat([x, torch.zeros(max(0, 64 - len(x)), 3, 112, 112)], 0)
        with torch.inference_mode():
            for start in range(max(1, len(padded) - 62)):
                clip = padded[start : start + 64 : 2].permute(1, 0, 2, 3).unsqueeze(0).cuda()
                value, elapsed = gpu_timer(lambda: model(clip))
                seconds += elapsed
                predictions.append(float(value[0, 0]))
        return predictions, seconds

    def dynamic(self, obj):
        spec = {
            "input": file_identity(obj["dicom_path"]),
            "model": "dynamic_v1.0.0",
            "processing": "DICOM_tissue_region112_crop_external_video_norm_v1",
            "native_EF": "32frames_period2_all_clips",
        }
        value = self.cache.read("dynamic", spec)
        if value is not None:
            return value, {
                "gpu_seconds": 0,
                "new_videos": 0,
                "kind": "temporal_cache_hit",
            }
        try:
            x, box, fps, mean, std, shape = self.dynamic_input(obj["dicom_path"])
        except ValueError as exc:
            return {"status": "failed", "reason": str(exc)}, {}
        seg = self.dynamic_model("mask")
        ef = self.dynamic_model("ef")
        masks = []
        seconds = 0
        for i in range(0, len(x), 32):
            logits, dt = self.dynamic_mask(seg, x[i : i + 32])
            seconds += dt
            masks.extend(logits > 0)
        pred, dt = self.dynamic_ef(ef, x)
        seconds += dt
        masks = np.array(masks)
        area = masks.sum((1, 2))
        ph = phase_candidates(area, fps)
        out = self.cache.root / "motion"
        out.mkdir(exist_ok=True)
        artifact = out / (self.cache.key("dynamic", spec) + ".npz")
        np.savez_compressed(artifact, masks=masks, area_pixels=area, crop=np.array(box))
        value = clean(
            {
                "status": "unverified",
                "model_version": "EchoNet-Dynamic:v1.0.0",
                "LV_area_pixels": area,
                "phase": ph,
                "native_video_EF_estimate": float(np.mean(pred)),
                "EF_method": "released r2plus1d_18 video regression, not area fractional change",
                "mask_artifact": str(artifact),
                "crop_original": box,
                "mask_size": [112, 112],
                "transfer_preprocessing": "tissue-region crop and per-video external normalization, MIMIC domain unvalidated",
                "normalization_mean": mean.tolist(),
                "normalization_std": std.tolist(),
                "view": "A4C",
            }
        )
        self.cache.write("dynamic", spec, value)
        return value, {
            "gpu_seconds": seconds,
            "new_videos": 1,
            "kind": "online_dynamic",
        }

    def doppler(self, obj, measurement):
        if measurement not in ["AV_Vmax", "av_pk_vel", "AV Vmax"]:
            return {
                "status": "unsupported",
                "reason": "Only AV Vmax peak model installed; no VTI tracing backend",
            }, {}
        import cv2
        import torch
        import torchvision

        spec = {
            "input": file_identity(obj["dicom_path"]),
            "model": "avvmax_1.0_e8cb4472",
            "processing": "RGB_ECGmask_crop_y0_native_peak_v2_site_required",
        }
        old = self.cache.read("doppler", spec)
        if old is not None:
            return old, {
                "gpu_seconds": 0,
                "new_videos": 0,
                "kind": "prediction_cache_hit",
            }
        a, _, ds = frames(obj["dicom_path"])
        rs = spectral_regions(regions(ds))
        if len(rs) != 1:
            return {
                "status": "unsupported",
                "reason": "No unique calibrated spectral region",
            }, {}
        r = rs[0]
        y0 = int(r["RegionLocationMinY0"])
        image = a[0].copy()
        image[(image[:, :, 1] > 200) & (image[:, :, 0] < 100)] = 0
        if "avvmax" not in _POOL:
            m = torchvision.models.segmentation.deeplabv3_resnet50(
                weights=None, weights_backbone=None, num_classes=1
            )
            sd = torch.load(
                Path(self.cfg["pretrained_root"])
                / "a2/measurements/1.0/avvmax_weights.ckpt",
                map_location="cpu",
                weights_only=True,
            )
            m.load_state_dict(
                {k.replace("m.", ""): v for k, v in sd.items()}, strict=True
            )
            _POOL["avvmax"] = m.eval().cuda()
        x = (
            torch.from_numpy(image[y0:].transpose(2, 0, 1).copy())
            .float()
            .div(255)
            .unsqueeze(0)
            .cuda()
        )
        with torch.inference_mode():
            heat, seconds = gpu_timer(lambda: torch.sigmoid(_POOL["avvmax"](x)["out"]))
        h = heat[0, 0].cpu().numpy()
        if not np.isfinite(h).all() or np.ptp(h) <= 1e-8:
            return {"status": "failed", "reason": "Invalid peak heatmap"}, {}
        yy, xx = np.unravel_index(h.argmax(), h.shape)
        point = [int(xx), int(yy) + y0]
        cal = doppler_point(point, r)
        # Site identification must come from reviewed image/context, never guessed from a generic spectrum.
        site_verified = obj.get("flow_site_review") == "AV"
        if not site_verified:
            cal = {k: v for k, v in cal.items() if k not in ["value", "signed_cm_s"]}
            cal["measurement_released"] = False
            cal["reason"] = "flow_site_unverified"
        result = clean(
            {
                "status": "unverified",
                "model_version": "EchoNet-Measurements:6f2a3e7/avvmax_1.0",
                "preprocess_transform": {
                    "crop_y0": y0,
                    "resize": None,
                    "frame_index": 0,
                },
                "peak_original": point,
                "calibration": cal,
                "AV_Vmax_m_s": cal.get("value")
                if cal.get("valid") and site_verified
                else None,
                "flow_site_verified": site_verified,
                "measurement_scope": "conditional AV-model peak, requires AV flow-site review",
                "waveform_tracing_available": False,
                "license_status": "unresolved; user-authorized private research trial",
            }
        )
        output = self.cache.root / "overlays"
        output.mkdir(exist_ok=True)
        path = output / (self.cache.key("doppler", spec) + ".png")
        overlay = image[..., ::-1].copy()
        cv2.circle(overlay, tuple(point), 5, (0, 0, 255), -1)
        if not path.exists():
            cv2.imwrite(str(path), overlay)
        result["overlay"] = str(path)
        self.cache.write("doppler", spec, result)
        return result, {
            "gpu_seconds": seconds,
            "new_videos": 1,
            "kind": "online_doppler_peak",
        }
