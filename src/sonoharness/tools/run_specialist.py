"""Plugin Tool: `run_specialist` — video/frame spatial echocardiography specialists.

Invokes frozen spatial vision specialists:
- `lv_segmentation`: EchoNet-Dynamic DeepLabV3 LV endocardial mask (A4C frame)
- `plax_landmarks`: EchoNet-LVH 4-point anatomical calipers (PLAX frame/video)
- `direct_ef_video`: EchoNet-Dynamic R(2+1)D video EF regression (A4C video)
- `phase_ed_es`: EchoNet-Dynamic LV area curve ED/ES frame candidates (A4C video)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from .base import BaseTool, ToolContext

DEFAULT_SPECIALIST_TASKS = ["lv_segmentation", "plax_landmarks", "direct_ef_video", "phase_ed_es"]


class RunSpecialistTool(BaseTool):
    name = "run_specialist"
    requires_study = False
    requires_spatial = True

    def __init__(self, allowed_tasks: list[str] | None = None, **options: Any) -> None:
        super().__init__(allowed_tasks=allowed_tasks, **options)
        self.allowed_tasks = list(allowed_tasks) if allowed_tasks else list(DEFAULT_SPECIALIST_TASKS)
        self._specialists = None

    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Run a frame/video spatial echocardiography specialist: "
                    "'lv_segmentation' (EchoNet-Dynamic LV mask on A4C frame), "
                    "'plax_landmarks' (EchoNet-LVH 4-point calipers on PLAX frame/video), "
                    "'direct_ef_video' (EchoNet-Dynamic A4C video EF), or "
                    "'phase_ed_es' (ED/ES phase candidates on A4C video)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "enum": self.allowed_tasks},
                        "frame": {"type": ["integer", "null"], "description": "Optional explicit frame index for frame-level tasks."},
                    },
                    "required": ["task"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        task = args.get("task")
        if task not in self.allowed_tasks:
            raise ValueError(f"Unsupported or disabled specialist task '{task}'. Allowed: {self.allowed_tasks}")

        asset = ctx.spatial_assets.get("primary")
        if not asset or not asset.get("path"):
            return {
                "status": "unsupported",
                "error": "No single-video/frame spatial asset attached to this episode.",
            }

        if self._specialists is None:
            from ..models.specialists import Specialists

            self._specialists = Specialists(ctx.specialist_cfg, None)

        import cv2
        import numpy as np

        from ..imaging.calibration import lvh_transform
        from ..imaging.dicom import frames as read_frames
        from ..imaging.temporal import phase_candidates

        path = asset["path"]
        frame_idx = args.get("frame") if args.get("frame") is not None else asset.get("frame")

        if task == "lv_segmentation":
            if frame_idx is None:
                raise ValueError("lv_segmentation requires a target frame index")
            x, box, fps, mean, std, shape = self._specialists.dynamic_input(path)
            model = self._specialists.dynamic_model("mask")
            logits, gpu_s = self._specialists.dynamic_mask(model, x[frame_idx : frame_idx + 1])
            x0, y0, x1, y1 = box
            mapped = cv2.resize(logits[0], (x1 - x0, y1 - y0))
            mask = np.zeros(shape, dtype=bool)
            mask[y0:y1, x0:x1] = mapped > 0
            art_path = None
            if ctx.output_dir:
                ctx.output_dir.mkdir(parents=True, exist_ok=True)
                art_path = str(ctx.output_dir / f"lv_mask_f{frame_idx}.npz")
                np.savez_compressed(art_path, mask=mask)
            ev = ctx.store.add(
                concept="lv_mask",
                value={"shape": list(shape), "area_pixels": int(mask.sum()), "mask_fraction": round(float(mask.mean()), 4), "frame": int(frame_idx)},
                unit="pixel2",
                method="echonet_dynamic_deeplabv3",
                source_model="echonet_dynamic",
                provenance={"artifact_path": art_path, "boundary_contact": bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())},
            )
            return {"status": "ok", "evidence": [ev], "gpu_seconds": gpu_s}

        if task == "plax_landmarks":
            vid, fps, _ = read_frames(path)
            tr = lvh_transform(vid.shape[1:])
            idx = int(frame_idx) if frame_idx is not None else 0
            pts, _, gpu_s = self._specialists.lvh_points(vid[idx : idx + 1], tr)
            p = pts[0]
            art_path = None
            if ctx.output_dir:
                ctx.output_dir.mkdir(parents=True, exist_ok=True)
                art_path = str(ctx.output_dir / f"plax_landmarks_f{idx}.npz")
                np.savez_compressed(art_path, points=p)

            def _finite_round(v: float, ndigits: int = 2) -> float | None:
                fv = float(v)
                return round(fv, ndigits) if math.isfinite(fv) else None

            pts_xy = [[_finite_round(x, 1), _finite_round(y, 1)] for x, y in p]
            n_valid = sum(1 for xy in pts_xy if xy[0] is not None and xy[1] is not None)
            ivsd_px = _finite_round(np.linalg.norm(p[3] - p[2]), 2) if np.isfinite(p[2:4]).all() else None
            lvidd_px = _finite_round(np.linalg.norm(p[2] - p[1]), 2) if np.isfinite(p[1:3]).all() else None
            lvpwd_px = _finite_round(np.linalg.norm(p[1] - p[0]), 2) if np.isfinite(p[0:2]).all() else None
            ev = ctx.store.add(
                concept="plax_landmarks",
                value={
                    "frame": idx,
                    "valid_points": n_valid,
                    "points_xy": pts_xy,
                    "ivsd_px": ivsd_px,
                    "lvidd_px": lvidd_px,
                    "lvpwd_px": lvpwd_px,
                },
                unit="pixel",
                method="echonet_lvh_landmarks",
                source_model="echonet_lvh",
                provenance={"artifact_path": art_path},
            )
            return {"status": "ok", "evidence": [ev], "gpu_seconds": gpu_s}

        if task == "direct_ef_video":
            x, box, fps, mean, std, shape = self._specialists.dynamic_input(path)
            model = self._specialists.dynamic_model("ef")
            t_g = time.perf_counter()
            values, _ = self._specialists.dynamic_ef(model, x)
            gpu_s = time.perf_counter() - t_g
            ev = ctx.store.add(
                concept="EF",
                native_head="direct_ef",
                value=round(float(np.mean(values)), 2),
                unit="%",
                method="direct_video_regression",
                source_model="echonet_dynamic",
                provenance={
                    "clip_dispersion_pp": round(float(np.std(values)), 2),
                    "video_id": Path(path).stem,
                    "input_scope": "single_video",
                },
            )
            return {"status": "ok", "evidence": [ev], "gpu_seconds": gpu_s}

        if task == "phase_ed_es":
            x, box, fps, mean, std, shape = self._specialists.dynamic_input(path)
            model = self._specialists.dynamic_model("mask")
            signal, gpu_s = [], 0.0
            for i in range(0, len(x), 32):
                logits, dt = self._specialists.dynamic_mask(model, x[i : i + 32])
                signal.extend((logits > 0).sum(axis=(1, 2)).tolist())
                gpu_s += dt
            ph = phase_candidates(signal, fps)
            ev = ctx.store.add(
                concept="cardiac_phase",
                value={"ed_candidates": ph.get("ED_candidates", []), "es_candidates": ph.get("ES_candidates", [])},
                unit="frame",
                method="dynamic_area_candidates",
                source_model="echonet_dynamic",
            )
            return {"status": "ok", "evidence": [ev], "gpu_seconds": gpu_s}

        raise ValueError(f"Unknown specialist task: {task}")
