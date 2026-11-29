"""Cardiac-cycle-preserving temporal windowing, compressed heatmap cache builder, and Day-1 visual pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from ..common import load_paths, write_json
from ..tools.echo import EchoModels, frames as decode_video_frames
from ..tools.encoders import (
    ECHOPRIME_COARSE_VIEWS,
    echoprime_clip_from_frames,
    iter_pixels,
    load_echoprime,
    load_panecho,
    panecho_clip,
)
from .extractors import (
    ECHOPRIME_ACTIVE_PHENOTYPES,
    PANECHO_ACTIVE_HEADS,
    PANECHO_MULTICLASS_NORMAL_IDX,
    SONOECHOBENCH_TASK_MAP,
    DynamicExtractor,
    EchoPrimeExtractor,
    LvhExtractor,
    PanEchoExtractor,
    dequantize_pixel_maps,
    panecho_video_attribution,
)
from .faithfulness import spatial_faithfulness, temporal_frame_deletion

SEVERITY_ORDINAL_MAP = {
    "None": 0,
    "None or Trace": 0,
    "Normal": 0,
    "Mild": 1,
    "Mild-to-Moderate": 1,
    "Moderate-to-Severe": 2,
    "Severe": 2,
}

# Maps PanEcho 3-class head indices to ordinal severity {0: normal/none, 1: mild, 2: mod-sev/severe}.
PANECHO_MULTICLASS_TO_ORDINAL = {
    "AVStenosis": (1, 2, 0),  # raw [Mild|Moderate, None, Severe] -> ordinal idx of [None, Mild|Mod, Severe] = [1, 0, 2]
}


def panecho_ordinal_probs(raw_pred_3: np.ndarray, head_name: str) -> np.ndarray:
    """Reorder a PanEcho 3-class probability vector into ordinal [normal/none, mild, mod-sev]."""
    p = np.asarray(raw_pred_3[:3], dtype=np.float32)
    if head_name == "AVStenosis":
        return np.array([p[1], p[0], p[2]], dtype=np.float32)
    return np.array([p[2], p[0], p[1]], dtype=np.float32)


def parse_sonoechobench_target(item: dict, task_type: str) -> tuple[float | None, int | None]:
    """Parse SonoEchoBench item ground truth into `(target_value, target_class)`."""
    if task_type == "regression":
        v = item.get("answer_value")
        return (float(v) if v is not None else None), None
    label = item.get("answer_label")
    if task_type == "binary":
        if label is None:
            return None, None
        cls = 1 if str(label).strip().lower() == "yes" else 0
        return float(cls), cls
    if task_type == "multiclass":
        if label is None:
            return None, None
        cls = SEVERITY_ORDINAL_MAP.get(str(label).strip())
        return (float(cls) if cls is not None else None), cls
    raise ValueError(f"Unsupported task_type: {task_type}")


def sample_cycle_windows(
    n_frames: int,
    fps: float | None,
    n_windows: int = 3,
    min_seconds: float = 1.2,
) -> list[dict]:
    """Sample cardiac-cycle-preserving temporal windows with distinct start phases and NO spatial crop.

    Every window spans at least `max(32, ceil(min_seconds * fps))` frames whenever the
    video length permits, and produces both 16-frame (PanEcho / EchoPrime / LVH) and
    32-frame (EchoNet-Dynamic) evenly spaced index sequences over the same cycle span.
    """
    n = int(n_frames)
    if n <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    fps_eff = float(fps) if (fps is not None and np.isfinite(fps) and float(fps) > 1.0) else 30.0
    target_span = max(32, int(math.ceil(float(min_seconds) * fps_eff)))
    span = min(n, target_span)
    max_start = max(0, n - span)

    if n_windows <= 1 or max_start == 0:
        starts = [0]
    else:
        raw_starts = np.linspace(0, max_start, int(n_windows))
        starts = sorted({int(round(s)) for s in raw_starts})

    windows = []
    for w_idx, start in enumerate(starts):
        end = min(n - 1, start + span - 1)
        idx16 = np.linspace(start, end, 16).round().astype(int).tolist()
        idx32 = np.linspace(start, end, 32).round().astype(int).tolist()
        windows.append(
            {
                "window_idx": w_idx,
                "start_frame": int(start),
                "end_frame": int(end),
                "span_frames": int(end - start + 1),
                "fps": float(fps_eff),
                "duration_s": float((end - start + 1) / fps_eff),
                "frame_indices_16": idx16,
                "frame_indices_32": idx32,
            }
        )
    return windows


def default_cache_dir(cfg: dict) -> Path:
    return Path(cfg["processed_root"]) / "verge/heatmap_cache_v1"


def _atomic_savez(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.tmp.{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def save_frames_npz(
    path: Path,
    frames_rgb: np.ndarray,
    *,
    fps: float,
    start_frame: int,
    end_frame: int,
    duration_s: float,
    orig_hw: tuple[int, int] | list[int],
) -> None:
    """Save compressed `(16, 112, 112, 3)` RGB uint8 clip preserving Color Doppler jets."""
    arr = np.asarray(frames_rgb)
    if arr.shape[0] != 16:
        idx = np.linspace(0, arr.shape[0] - 1, 16).round().astype(int)
        arr = arr[idx]
    resized = np.stack(
        [
            cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA)
            if f.shape[:2] != (112, 112)
            else f
            for f in arr
        ],
        axis=0,
    ).astype(np.uint8)
    _atomic_savez(
        path,
        frames_u8=resized,
        fps=np.float32(fps),
        start_frame=np.int32(start_frame),
        end_frame=np.int32(end_frame),
        duration_s=np.float32(duration_s),
        orig_hw=np.asarray(orig_hw, dtype=np.int32),
    )


def load_frames_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {
            "frames_u8": d["frames_u8"],
            "fps": float(d["fps"]),
            "start_frame": int(d["start_frame"]),
            "end_frame": int(d["end_frame"]),
            "duration_s": float(d["duration_s"]),
            "orig_hw": d["orig_hw"].astype(int).tolist(),
        }


def save_maps_npz(path: Path, extracted: dict) -> None:
    """Save compressed per-tool multi-head attribution bundle following cache schema v1."""
    _atomic_savez(
        path,
        head_names=np.asarray(extracted["head_names"], dtype=str),
        pixel_maps_u8=np.asarray(extracted["pixel_maps_u8"], dtype=np.uint8),
        pixel_scales=np.asarray(extracted["pixel_scales"], dtype=np.float16),
        frame_weights=np.asarray(extracted["frame_weights"], dtype=np.float16),
        raw_preds=np.asarray(extracted["raw_preds"], dtype=np.float32),
        raw_logits=np.asarray(extracted["raw_logits"], dtype=np.float32),
        clip_embed=np.asarray(extracted["clip_embed"], dtype=np.float16),
        view_probs=np.asarray(extracted["view_probs"], dtype=np.float16),
    )


def load_maps_npz(path: Path, dequantize: bool = False) -> dict:
    with np.load(path, allow_pickle=False) as d:
        out = {
            "head_names": d["head_names"].astype(str),
            "pixel_maps_u8": d["pixel_maps_u8"],
            "pixel_scales": d["pixel_scales"],
            "frame_weights": d["frame_weights"],
            "raw_preds": d["raw_preds"],
            "raw_logits": d["raw_logits"],
            "clip_embed": d["clip_embed"],
            "view_probs": d["view_probs"],
        }
    if dequantize:
        out["pixel_maps"] = dequantize_pixel_maps(out["pixel_maps_u8"], out["pixel_scales"])
    return out


def write_manifest_jsonl(path: Path, rows: list[dict], append: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def _clean_json_float(v):
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _decode_selected_dicom_frames(dicom_path: str | Path, indices: list[int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode only the needed frame indices from a multi-frame DICOM quickly."""
    wanted = sorted(set(int(i) for i in indices))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoded = dict(zip(wanted, iter_pixels(str(dicom_path), indices=wanted, raw=False), strict=True))
    arr_list = []
    for i in indices:
        fr = decoded[int(i)]
        if fr.ndim == 2:
            fr = np.repeat(fr[..., None], 3, axis=-1)
        arr_list.append(fr)
    arr = np.stack(arr_list, axis=0).astype(np.uint8)
    return arr, (int(arr.shape[1]), int(arr.shape[2]))


def _decode_avi_window(avi_path: str | Path, indices: list[int]) -> tuple[np.ndarray, float, tuple[int, int]]:
    vid, fps, _ = decode_video_frames(avi_path)
    idx = np.clip(np.asarray(indices, dtype=int), 0, len(vid) - 1)
    return vid[idx].astype(np.uint8), float(fps or 30.0), (int(vid.shape[1]), int(vid.shape[2]))


def _opaque_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:length]


# ---------------------------------------------------------------------------
# Visualization helpers (PNG contact sheets + animated GIFs)
# ---------------------------------------------------------------------------


def overlay_heatmap_rgb(
    frame_rgb_u8: np.ndarray,
    map_2d: np.ndarray,
    *,
    alpha_max: float = 0.62,
    colormap: int = cv2.COLORMAP_TURBO,
) -> np.ndarray:
    """Blend a 2D attribution map over an RGB frame with intensity-weighted Turbo colormap."""
    h, w = frame_rgb_u8.shape[:2]
    m = np.asarray(map_2d, dtype=np.float32)
    lo, hi = float(m.min()), float(m.max())
    norm = (m - lo) / (hi - lo) if hi > lo + 1e-12 else np.zeros_like(m)
    up = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0.0, 1.0)
    cmap_bgr = cv2.applyColorMap((up * 255.0).astype(np.uint8), colormap)
    cmap_rgb = cmap_bgr[..., ::-1].astype(np.float32)
    base = frame_rgb_u8.astype(np.float32)
    # Soft alpha proportional to local attribution keeps background anatomy crisp.
    a = (alpha_max * np.power(up, 0.75))[..., None]
    out = a * cmap_rgb + (1.0 - a) * base
    return np.clip(out, 0, 255).astype(np.uint8)


def _save_gif(frames_list: list[np.ndarray], out_path: Path, duration_ms: int = 125) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f.astype(np.uint8)) for f in frames_list]
    imgs[0].save(
        str(out_path),
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
    )


def _render_dynamic_case_artifacts(
    out_dir: Path,
    video_id: str,
    tier: str,
    gt_ef: float,
    frames_16: np.ndarray,
    window: dict,
    tool_outputs: dict,
    faith_by_tool: dict,
    ed_es_slots: dict[str, list[float]],
) -> dict:
    """Render 5-row PNG contact sheet + 4-panel animated GIF for EchoNet-Dynamic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{video_id}_{tier}_contact_sheet.png"
    gif_path = out_dir / f"{video_id}_{tier}_loop.gif"

    show_slots = [0, 2, 4, 6, 8, 10, 12, 14]
    tools_order = [("panecho", "PanEcho EF"), ("dynamic", "Dynamic R(2+1)D EF"), ("echoprime", "EchoPrime EF")]

    fig = plt.figure(figsize=(18, 11.5), dpi=150)
    gs = fig.add_gridspec(5, 8, height_ratios=[1, 1, 1, 1, 1.55], hspace=0.32, wspace=0.08)

    # Row 0: Original frames
    for c_i, slot in enumerate(show_slots):
        ax = fig.add_subplot(gs[0, c_i])
        ax.imshow(frames_16[slot])
        f_idx = window["frame_indices_16"][slot]
        phase_tag = ""
        for p_name, slots in ed_es_slots.items():
            if any(abs(s - slot) <= 0.75 for s in slots):
                phase_tag += f" [{p_name}]"
        ax.set_title(f"t={slot} (f{f_idx}){phase_tag}", fontsize=8)
        ax.axis("off")
        if c_i == 0:
            ax.set_ylabel("Original", fontsize=9)

    # Rows 1-3: Tool pixel heatmaps
    for r_i, (tkey, label) in enumerate(tools_order, start=1):
        res = tool_outputs[tkey]
        h_idx = 0 if tkey != "panecho" else list(res["head_names"]).index("EF")
        pmap = res["pixel_maps"][h_idx]
        pred_v = float(res["raw_preds"][h_idx, 0])
        err_v = pred_v - gt_ef
        for c_i, slot in enumerate(show_slots):
            ax = fig.add_subplot(gs[r_i, c_i])
            ov = overlay_heatmap_rgb(frames_16[slot], pmap[slot])
            ax.imshow(ov)
            ax.axis("off")
            if c_i == 0:
                ax.text(
                    -0.06,
                    0.5,
                    f"{label}\n{pred_v:.1f}% ({err_v:+.1f})",
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=8,
                    fontweight="bold",
                )

    # Row 4: nested 3-panel bottom grid with wide spacing so labels never overlap
    gs_bot = gs[4, :].subgridspec(1, 3, width_ratios=[1.2, 0.75, 1.2], wspace=0.35)
    ax_t = fig.add_subplot(gs_bot[0, 0])
    xs = np.arange(16)
    colors = {"panecho": "#1f77b4", "dynamic": "#d62728", "echoprime": "#2ca02c"}
    for tkey, label in tools_order:
        res = tool_outputs[tkey]
        h_idx = 0 if tkey != "panecho" else list(res["head_names"]).index("EF")
        fw = res["frame_weights"][h_idx].astype(np.float32)
        ax_t.plot(xs, fw, marker="o", ms=3, lw=1.8, label=label, color=colors[tkey])
    for s in ed_es_slots.get("ED", []):
        ax_t.axvline(s, color="navy", ls="--", alpha=0.65, lw=1.2, label="Expert ED")
    for s in ed_es_slots.get("ES", []):
        ax_t.axvline(s, color="crimson", ls=":", alpha=0.75, lw=1.4, label="Expert ES")
    handles, labels = ax_t.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax_t.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=2, loc="upper right")
    ax_t.set_title("Frame-Level Temporal Attribution vs Expert ED/ES", fontsize=9)
    ax_t.set_xlabel("Clip Frame Slot (0..15)", fontsize=8)
    ax_t.set_ylabel("Norm Weight", fontsize=8)
    ax_t.grid(alpha=0.25)

    # Row 4 mid: Predictions vs GT + EchoPrime View Probs
    ax_p = fig.add_subplot(gs_bot[0, 1])
    ep_vp = tool_outputs["echoprime"]["view_probs"].astype(np.float32)
    top_v = np.argsort(ep_vp)[-4:][::-1]
    v_labels = [ECHOPRIME_COARSE_VIEWS[i].replace("_", "\n") for i in top_v]
    ax_p.barh(range(len(top_v)), ep_vp[top_v], color="#4c78a8")
    ax_p.set_yticks(range(len(top_v)))
    ax_p.set_yticklabels(v_labels, fontsize=7.5)
    ax_p.invert_yaxis()
    ax_p.set_xlim(0, 1.05)
    ax_p.set_title(f"EchoPrime View Probs (GT EF={gt_ef:.1f}%)", fontsize=9)
    ax_p.set_xlabel("Probability", fontsize=8)
    ax_p.grid(axis="x", alpha=0.25)

    # Row 4 right: Spatial Deletion Faithfulness curves
    ax_f = fig.add_subplot(gs_bot[0, 2])
    for tkey, label in tools_order:
        ff = faith_by_tool[tkey]["spatial"]
        st = ff["steps"]
        ax_f.plot(
            [100 * s for s in st],
            ff["curves"]["deletion_attr"],
            marker="o",
            ms=3,
            lw=1.8,
            color=colors[tkey],
            label=f"{tkey} Attr (AUC={ff['deletion_auc']:.2f})",
        )
        ax_f.plot(
            [100 * s for s in st],
            ff["curves"]["deletion_random"],
            ls="--",
            lw=1.1,
            alpha=0.6,
            color=colors[tkey],
            label=f"{tkey} Rand ({ff['random_deletion_auc']:.2f})",
        )
    ax_f.set_title("Spatial Deletion Faithfulness |pred(masked)-orig|", fontsize=9)
    ax_f.set_xlabel("Top Masked Pixels (%)", fontsize=8)
    ax_f.set_ylabel("|Delta EF| (pp)", fontsize=8)
    ax_f.legend(fontsize=6.5, ncol=2, loc="upper left")
    ax_f.grid(alpha=0.25)

    fig.suptitle(
        f"EchoNet-Dynamic VAL [{tier.upper()}] | {video_id} | GT EF={gt_ef:.1f}% | "
        f"Frames [{window['start_frame']}..{window['end_frame']}] ({window['duration_s']:.2f}s @ {window['fps']:.0f}fps)",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    # Build 4-panel animated GIF (Original | PanEcho | Dynamic | EchoPrime)
    gif_frames = []
    panel_sz = 192
    for slot in range(16):
        orig_p = cv2.resize(frames_16[slot], (panel_sz, panel_sz), interpolation=cv2.INTER_CUBIC)
        panels = [("Orig", orig_p, None)]
        for tkey, title in [("panecho", "PanEcho"), ("dynamic", "Dynamic"), ("echoprime", "EchoPrime")]:
            res = tool_outputs[tkey]
            h_idx = 0 if tkey != "panecho" else list(res["head_names"]).index("EF")
            ov = overlay_heatmap_rgb(orig_p, res["pixel_maps"][h_idx][slot])
            fw_val = float(res["frame_weights"][h_idx][slot])
            panels.append((title, ov, fw_val))
        canvas = np.zeros((panel_sz + 34, panel_sz * 4, 3), dtype=np.uint8)
        for p_i, (name, im, fw_v) in enumerate(panels):
            x0 = p_i * panel_sz
            canvas[22 : 22 + panel_sz, x0 : x0 + panel_sz] = im
            txt = f"{name} t={slot}" if fw_v is None else f"{name} w={fw_v:.2f}"
            cv2.putText(canvas, txt, (x0 + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
            if fw_v is not None:
                bar_w = int(min(1.0, fw_v * 6.0) * (panel_sz - 12))
                cv2.rectangle(canvas, (x0 + 6, panel_sz + 25), (x0 + 6 + bar_w, panel_sz + 31), (40, 220, 120), -1)
        gif_frames.append(canvas)
    _save_gif(gif_frames, gif_path, duration_ms=125)
    return {"png": str(png_path), "gif": str(gif_path)}


def _render_mimic_case_artifacts(
    out_dir: Path,
    case_label: str,
    task_id: str,
    task_type: str,
    target_desc: str,
    frames_16: np.ndarray,
    pan_head: str,
    pan_res: dict,
    pan_video_attr: dict,
    pan_faith: dict,
    ep_pheno: str | None = None,
    ep_res: dict | None = None,
    ep_video_attr: dict | None = None,
    ep_faith: dict | None = None,
    video_views: list[str] | None = None,
) -> dict:
    """Render PHI-free private MIMIC contact sheet PNG + GIF (stored strictly on RobUS private/)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{case_label}_contact_sheet.png"
    gif_path = out_dir / f"{case_label}_loop.gif"

    has_ep = ep_res is not None and ep_pheno is not None
    n_rows = 4 if has_ep else 3
    show_slots = [0, 2, 4, 6, 8, 10, 12, 14]

    fig = plt.figure(figsize=(18, 9.5 if has_ep else 7.6), dpi=150)
    ratios = [1, 1, 1, 1.55] if has_ep else [1, 1, 1.55]
    gs = fig.add_gridspec(n_rows, 8, height_ratios=ratios, hspace=0.34, wspace=0.08)

    # Row 0: Original RGB (preserves Color Doppler jets)
    for c_i, slot in enumerate(show_slots):
        ax = fig.add_subplot(gs[0, c_i])
        ax.imshow(frames_16[slot])
        ax.set_title(f"t={slot}", fontsize=8)
        ax.axis("off")

    # Row 1: PanEcho Pixel LayerCAM
    pan_idx = list(pan_res["head_names"]).index(pan_head)
    pan_map = pan_res["pixel_maps"][pan_idx]
    for c_i, slot in enumerate(show_slots):
        ax = fig.add_subplot(gs[1, c_i])
        ax.imshow(overlay_heatmap_rgb(frames_16[slot], pan_map[slot]))
        ax.axis("off")
        if c_i == 0:
            ax.text(
                -0.06, 0.5, f"PanEcho\n{pan_head}", transform=ax.transAxes,
                va="center", ha="right", fontsize=8, fontweight="bold"
            )

    # Optional Row 2: EchoPrime Pixel LayerCAM
    if has_ep:
        ep_idx = list(ep_res["head_names"]).index(ep_pheno)
        ep_map = ep_res["pixel_maps"][ep_idx]
        for c_i, slot in enumerate(show_slots):
            ax = fig.add_subplot(gs[2, c_i])
            ax.imshow(overlay_heatmap_rgb(frames_16[slot], ep_map[slot]))
            ax.axis("off")
            if c_i == 0:
                ax.text(
                    -0.06, 0.5, f"EchoPrime\n{ep_pheno[:18]}", transform=ax.transAxes,
                    va="center", ha="right", fontsize=7.5, fontweight="bold"
                )

    bot = n_rows - 1
    gs_bot = gs[bot, :].subgridspec(1, 3, width_ratios=[0.95, 1.25, 1.25], wspace=0.35)
    # Bottom left: Temporal Frame Attribution
    ax_t = fig.add_subplot(gs_bot[0, 0])
    xs = np.arange(16)
    ax_t.plot(xs, pan_res["frame_weights"][pan_idx].astype(np.float32), "o-", ms=3, lw=1.7, label="PanEcho", color="#1f77b4")
    if has_ep:
        ax_t.plot(xs, ep_res["frame_weights"][ep_idx].astype(np.float32), "s-", ms=3, lw=1.7, label="EchoPrime", color="#2ca02c")
    ax_t.set_title("Frame Temporal Attention", fontsize=9)
    ax_t.set_xlabel("Frame Slot", fontsize=8)
    ax_t.legend(fontsize=7)
    ax_t.grid(alpha=0.25)

    # Bottom middle: Video-level attribution (LOVO + View label / MIL weights)
    ax_v = fig.add_subplot(gs_bot[0, 1])
    lovo = np.asarray(pan_video_attr["lovo_shifts"], dtype=np.float32)
    n_v = len(lovo)
    x_v = np.arange(n_v)
    v_names = [f"v{i}:{(video_views[i] if video_views and i < len(video_views) else 'unk')[:8]}" for i in range(n_v)]
    ax_v.bar(x_v - 0.18, lovo, width=0.36, label="PanEcho LOVO shift", color="#1f77b4")
    if has_ep and ep_video_attr is not None:
        ep_mil = np.asarray(ep_video_attr["video_mil_weights"], dtype=np.float32)
        ax_v2 = ax_v.twinx()
        ax_v2.bar(x_v + 0.18, ep_mil, width=0.36, alpha=0.65, label="EchoPrime MIL wt", color="#2ca02c")
        ax_v2.set_ylabel("MIL weight", fontsize=7.5, color="#2ca02c")
        ax_v2.set_ylim(0, 1.1)
    ax_v.set_xticks(x_v)
    ax_v.set_xticklabels(v_names, rotation=30, ha="right", fontsize=6.5)
    ax_v.axhline(0, color="black", lw=0.7)
    ax_v.set_title(f"Video-Level Attribution (n={n_v} study videos)", fontsize=9)
    ax_v.set_ylabel("LOVO shift", fontsize=8)
    ax_v.grid(axis="y", alpha=0.25)

    # Bottom right: Spatial Deletion Faithfulness
    ax_f = fig.add_subplot(gs_bot[0, 2])
    pf = pan_faith["spatial"]
    st = [100 * s for s in pf["steps"]]
    ax_f.plot(st, pf["curves"]["deletion_attr"], "o-", ms=3, lw=1.8, color="#1f77b4", label=f"Pan Attr ({pf['deletion_auc']:.3f})")
    ax_f.plot(st, pf["curves"]["deletion_random"], "--", lw=1.2, color="#1f77b4", alpha=0.6, label=f"Pan Rand ({pf['random_deletion_auc']:.3f})")
    ax_f.plot(st, pf["curves"]["deletion_shifted"], ":", lw=1.2, color="#1f77b4", alpha=0.7, label=f"Pan Shift ({pf['shifted_deletion_auc']:.3f})")
    if has_ep and ep_faith is not None:
        ef = ep_faith["spatial"]
        ax_f.plot(st, ef["curves"]["deletion_attr"], "s-", ms=3, lw=1.6, color="#2ca02c", label=f"EP Attr ({ef['deletion_auc']:.3f})")
        ax_f.plot(st, ef["curves"]["deletion_random"], "--", lw=1.1, color="#2ca02c", alpha=0.6, label=f"EP Rand ({ef['random_deletion_auc']:.3f})")
    ax_f.set_title("Spatial Deletion Faithfulness", fontsize=9)
    ax_f.set_xlabel("Top Masked Pixels (%)", fontsize=8)
    ax_f.legend(fontsize=6.5, ncol=2)
    ax_f.grid(alpha=0.25)

    fig.suptitle(
        f"MIMIC P10 PRIVATE PILOT | {case_label} | Task={task_id} ({task_type}) | {target_desc}",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    # Animated GIF
    gif_frames = []
    panel_sz = 192
    n_panels = 3 if has_ep else 2
    for slot in range(16):
        orig_p = cv2.resize(frames_16[slot], (panel_sz, panel_sz), interpolation=cv2.INTER_CUBIC)
        pan_ov = overlay_heatmap_rgb(orig_p, pan_map[slot])
        row_imgs = [("Orig", orig_p), (f"PanEcho:{pan_head[:10]}", pan_ov)]
        if has_ep:
            row_imgs.append((f"EP:{ep_pheno[:10]}", overlay_heatmap_rgb(orig_p, ep_map[slot])))
        canvas = np.zeros((panel_sz + 24, panel_sz * n_panels, 3), dtype=np.uint8)
        for p_i, (nm, im) in enumerate(row_imgs):
            x0 = p_i * panel_sz
            canvas[24:, x0 : x0 + panel_sz] = im
            cv2.putText(canvas, f"{nm} t={slot}", (x0 + 5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        gif_frames.append(canvas)
    _save_gif(gif_frames, gif_path, duration_ms=125)
    return {"png": str(png_path), "gif": str(gif_path)}


def _render_lvh_case_artifacts(
    out_dir: Path,
    video_id: str,
    frames_16_rgb: np.ndarray,
    lvh_res: dict,
    transform: dict,
    gt_points_info: list[dict],
    target_slot: int,
) -> dict:
    """Render EchoNet-LVH 4-landmark spatial heatmap contact sheet + animated GIF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{video_id}_plax_contact_sheet.png"
    gif_path = out_dir / f"{video_id}_plax_loop.gif"

    ch_colors = np.array([[255, 220, 40], [40, 230, 255], [255, 80, 220], [80, 255, 80]], dtype=np.float32)
    probs = lvh_res["full_probs"]  # (16, 4, 480, 640)
    centroids_640 = lvh_res["centroids_640x480"]  # (16, 4, 2)
    pred_orig = EchoModels.lvh_original_points(centroids_640, transform)

    def blend_lvh(frame_rgb, prob_4hw, pts_640):
        fr = EchoModels.lvh_crop_and_scale(frame_rgb, res=(640, 480)).astype(np.float32)
        p = np.clip(prob_4hw.transpose(1, 2, 0), 0.0, 1.0)  # (480, 640, 4)
        denom = np.maximum(p.sum(axis=-1, keepdims=True), 1e-6)
        col = ((p ** 2) @ ch_colors) / denom
        alpha = np.clip(1.0 - np.prod(1.0 - p, axis=-1, keepdims=True), 0.0, 0.85)
        out = np.clip(alpha * col + (1.0 - alpha) * fr, 0, 255).astype(np.uint8)
        for c_i in range(4):
            xy = pts_640[c_i]
            if np.isfinite(xy).all():
                cv2.circle(out, (int(round(xy[0])), int(round(xy[1]))), 6, tuple(int(v) for v in ch_colors[c_i]), -1)
        for a_i, b_i in ((0, 1), (1, 2), (2, 3)):
            if np.isfinite(pts_640[a_i]).all() and np.isfinite(pts_640[b_i]).all():
                cv2.line(
                    out,
                    (int(round(pts_640[a_i, 0])), int(round(pts_640[a_i, 1]))),
                    (int(round(pts_640[b_i, 0])), int(round(pts_640[b_i, 1]))),
                    (255, 255, 255),
                    2,
                )
        return out

    show_slots = sorted(set([0, 3, 6, target_slot, 10, 13, 15]))[:6]
    fig = plt.figure(figsize=(16, 7.5), dpi=150)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.2, 1.0], hspace=0.30, wspace=0.10)
    for i, slot in enumerate(show_slots):
        ax = fig.add_subplot(gs[0, i])
        im = blend_lvh(frames_16_rgb[slot], probs[slot], centroids_640[slot])
        ax.imshow(im)
        tag = " [GT FRAME]" if slot == target_slot else ""
        ax.set_title(f"slot={slot}{tag}", fontsize=8.5, fontweight="bold" if slot == target_slot else "normal")
        ax.axis("off")

    # Bottom left: Peak confidence per landmark across 16 frames
    ax_c = fig.add_subplot(gs[1, 0:3])
    xs = np.arange(16)
    names = ["LVPW_out", "LVID_post", "LVID_ant", "IVS_ant"]
    for c_i in range(4):
        ax_c.plot(xs, lvh_res["peak_conf_per_frame"][:, c_i], "o-", ms=3, lw=1.6, label=names[c_i])
    ax_c.axvline(target_slot, color="red", ls="--", lw=1.2, label="GT Frame")
    ax_c.set_ylim(0, 1.05)
    ax_c.set_title("Per-Frame Landmark Peak Confidence", fontsize=9)
    ax_c.set_xlabel("Frame Slot", fontsize=8)
    ax_c.legend(fontsize=7, ncol=2)
    ax_c.grid(alpha=0.25)

    # Bottom right: Spatial entropy + GT segment pixel error comparison
    ax_e = fig.add_subplot(gs[1, 3:6])
    for c_i in range(4):
        ax_e.plot(xs, lvh_res["entropy_per_frame"][:, c_i], "s--", ms=3, lw=1.4, label=f"{names[c_i]} ent")
    ax_e.axvline(target_slot, color="red", ls="--", lw=1.2)
    err_lines = []
    for g in gt_points_info:
        calc = g["calc"]
        i0, i1 = g["indices"]
        gt_len = float(np.linalg.norm(np.asarray(g["points"][1]) - np.asarray(g["points"][0])))
        pr_pts = pred_orig[target_slot, [i0, i1]]
        pr_len = float(np.linalg.norm(pr_pts[1] - pr_pts[0])) if np.isfinite(pr_pts).all() else float("nan")
        err_lines.append(f"{calc}: pred={pr_len:.1f}px vs gt={gt_len:.1f}px")
    ax_e.set_title("Spatial Entropy | " + " ; ".join(err_lines), fontsize=8)
    ax_e.set_xlabel("Frame Slot", fontsize=8)
    ax_e.legend(fontsize=7, ncol=2)
    ax_e.grid(alpha=0.25)

    fig.suptitle(f"EchoNet-LVH VAL PLAX | {video_id} | Native 4-Landmark Probability Heatmaps", fontsize=11, fontweight="bold")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    gif_frames = [
        cv2.resize(blend_lvh(frames_16_rgb[s], probs[s], centroids_640[s]), (320, 240), interpolation=cv2.INTER_AREA)
        for s in range(16)
    ]
    _save_gif(gif_frames, gif_path, duration_ms=140)
    return {"png": str(png_path), "gif": str(gif_path)}


# ---------------------------------------------------------------------------
# Day-1 Visual Validation & Faithfulness Pilot (`--mode pilot_overlays`)
# ---------------------------------------------------------------------------


def _classify_views_for_objects(bundle, objects: list[dict], device: torch.device) -> list[tuple[str, np.ndarray]]:
    """Return `(view_label, view_probs_11)` for each DICOM object (reusing index view if present)."""
    out = []
    for obj in objects:
        v = obj.get("view")
        if v in ECHOPRIME_COARSE_VIEWS:
            probs = np.zeros((len(ECHOPRIME_COARSE_VIEWS),), dtype=np.float32)
            probs[ECHOPRIME_COARSE_VIEWS.index(v)] = 1.0
            out.append((v, probs))
            continue
        fr_arr, _ = _decode_selected_dicom_frames(obj["dicom_path"], [0])
        clip_1 = echoprime_clip_from_frames(fr_arr, pad_to=None).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = bundle.view_classifier(clip_1[:, :, 0, :, :])[0]
            probs = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float32)
        out.append((ECHOPRIME_COARSE_VIEWS[int(np.argmax(probs))], probs))
    return out


def _select_study_videos(objects: list[dict], max_videos: int = 8) -> list[dict]:
    """Select compatible cine videos (`>=16` frames) evenly distributed across the study."""
    compat = [
        o
        for o in objects
        if (o.get("frames") or 0) >= 16
        and isinstance(o.get("compatibility"), dict)
        and o["compatibility"].get("panecho")
        and o["compatibility"].get("echoprime")
    ]
    if not compat:
        compat = [o for o in objects if (o.get("frames") or 0) >= 16]
    if len(compat) <= max_videos:
        return compat
    idx = np.linspace(0, len(compat) - 1, max_videos).round().astype(int)
    return [compat[int(i)] for i in sorted(set(idx))]


def _object_fps(obj: dict) -> float:
    meta = obj.get("metadata") or {}
    ft = meta.get("frame_time_ms")
    if ft and float(ft) > 0:
        return 1000.0 / float(ft)
    cr = meta.get("cine_rate")
    if cr and float(cr) > 0:
        return float(cr)
    return 30.0


def run_pilot_overlays(cfg: dict, out_dir: Path, device: str = "cuda") -> dict:
    """Execute Day-1 Visual Validation & Faithfulness Pilot across Dynamic, MIMIC P10, and LVH."""
    t_start = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    pub_dyn_dir = out_dir / "public/echonet_dynamic"
    pub_lvh_dir = out_dir / "public/echonet_lvh"
    priv_mimic_dir = out_dir / "private/mimic_p10"
    sample_cache_dir = out_dir / "private/pilot_cache_probe"
    for d in (pub_dyn_dir, pub_lvh_dir):
        d.mkdir(parents=True, exist_ok=True)
    for d in (priv_mimic_dir, sample_cache_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)

    print("[pilot] Loading PanEcho, EchoPrime, EchoNet-Dynamic, EchoNet-LVH...", flush=True)
    pan_model, pan_meta = load_panecho(cfg, dev)
    pan_ext = PanEchoExtractor(pan_model, pan_meta["task_specs"], device=dev)

    ep_bundle, _ = load_echoprime(cfg, dev)
    ep_ext = EchoPrimeExtractor(ep_bundle, device=dev)

    echo_models = EchoModels(cfg)
    dyn_model = echo_models.dynamic_model("ef")
    dyn_ext = DynamicExtractor(dyn_model, device=dev)

    lvh_model, _ = echo_models.lvh_model(device=dev)
    lvh_ext = LvhExtractor(lvh_model, device=dev)

    timings_ms = {"panecho_33heads": [], "echoprime_15phenos": [], "dynamic_ef": [], "lvh_4landmarks": []}
    disk_bytes = {"frames": [], "panecho": [], "echoprime": [], "dynamic": [], "lvh": []}

    # ------------------------------------------------------------------
    # PART A: EchoNet-Dynamic (Public VAL subset, 3 high-err + 3 low-err)
    # ------------------------------------------------------------------
    print("[pilot] Part A: EchoNet-Dynamic public VAL screening (40 videos)...", flush=True)
    dyn_root = Path(cfg["datasets"]["echonet_dynamic"])
    fl = pd.read_csv(dyn_root / "Filelist.csv")
    ev = pd.read_csv(dyn_root / "ed_es_events.csv")
    val_events_by_vid = defaultdict(list)
    for row in ev[ev["split"].str.lower() == "val"].itertuples(index=False):
        val_events_by_vid[str(row.video)].append((str(row.phase), int(row.frame_index)))

    val_df = fl[(fl["Split"] == "VAL") & (fl["NumberOfFrames"] >= 64)].copy()
    val_df = val_df[val_df["FileName"].isin(val_events_by_vid.keys())].reset_index(drop=True)
    rng = np.random.default_rng(20261122)
    pool_idx = sorted(rng.choice(len(val_df), size=min(40, len(val_df)), replace=False).tolist())

    screened = []
    for idx in pool_idx:
        row = val_df.iloc[idx]
        vid_id = str(row["FileName"])
        avi_path = dyn_root / "Videos" / f"{vid_id}.avi"
        if not avi_path.is_file():
            continue
        win = sample_cycle_windows(int(row["NumberOfFrames"]), float(row["FPS"]), n_windows=1, min_seconds=1.2)[0]
        full_vid, fps, _ = decode_video_frames(avi_path)
        fr32 = full_vid[win["frame_indices_32"]].astype(np.float32)
        m = full_vid.astype(np.float32).mean((0, 1, 2))
        s = np.maximum(full_vid.astype(np.float32).std((0, 1, 2)), 1.0)
        x_dyn = torch.from_numpy(((fr32 - m) / s).transpose(3, 0, 1, 2).copy()).unsqueeze(0).to(dev)
        pred_ef = dyn_ext.predict_scalar(x_dyn)
        gt_ef = float(row["EF"])
        screened.append({"video_id": vid_id, "avi": avi_path, "gt_ef": gt_ef, "dyn_pred": pred_ef, "abs_err": abs(pred_ef - gt_ef), "fps": float(fps or row["FPS"]), "n_frames": int(row["NumberOfFrames"])})

    screened.sort(key=lambda r: r["abs_err"])
    selected_dyn = [("low_err_" + str(i + 1), r) for i, r in enumerate(screened[:3])] + [
        ("high_err_" + str(i + 1), r) for i, r in enumerate(screened[-3:][::-1])
    ]

    dyn_records = []
    for tier, rec in selected_dyn:
        vid_id = rec["video_id"]
        gt_ef = rec["gt_ef"]
        full_vid, fps, _ = decode_video_frames(rec["avi"])
        orig_hw = [int(full_vid.shape[1]), int(full_vid.shape[2])]
        win = sample_cycle_windows(len(full_vid), fps, n_windows=1, min_seconds=1.2)[0]
        frames_16 = full_vid[win["frame_indices_16"]].astype(np.uint8)
        frames_32 = full_vid[win["frame_indices_32"]].astype(np.float32)

        x_pan = panecho_clip(frames_16).unsqueeze(0).to(dev)
        x_ep = echoprime_clip_from_frames(frames_16, zoom=0.0).unsqueeze(0).to(dev)
        m = full_vid.astype(np.float32).mean((0, 1, 2))
        s = np.maximum(full_vid.astype(np.float32).std((0, 1, 2)), 1.0)
        x_dyn = torch.from_numpy(((frames_32 - m) / s).transpose(3, 0, 1, 2).copy()).unsqueeze(0).to(dev)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pan_res = pan_ext.extract(x_pan)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timings_ms["panecho_33heads"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        ep_res = ep_ext.extract(x_ep)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timings_ms["echoprime_15phenos"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dyn_res = dyn_ext.extract(x_dyn)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timings_ms["dynamic_ef"].append((time.perf_counter() - t0) * 1000.0)

        # Probe compressed cache disk footprint
        fr_p = sample_cache_dir / f"frames_{vid_id}.npz"
        save_frames_npz(fr_p, frames_16, fps=win["fps"], start_frame=win["start_frame"], end_frame=win["end_frame"], duration_s=win["duration_s"], orig_hw=orig_hw)
        disk_bytes["frames"].append(fr_p.stat().st_size)
        for tk, tr in [("panecho", pan_res), ("echoprime", ep_res), ("dynamic", dyn_res)]:
            mp = sample_cache_dir / f"maps_{tk}_{vid_id}.npz"
            save_maps_npz(mp, tr)
            disk_bytes[tk].append(mp.stat().st_size)

        # Faithfulness for all 3 tools on EF
        pan_ef_idx = list(pan_res["head_names"]).index("EF")
        ep_ef_idx = list(ep_res["head_names"]).index("ejection_fraction")
        faith = {
            "panecho": {
                "spatial": spatial_faithfulness(lambda z: pan_ext.predict_scalar(z, "EF"), x_pan, pan_res["pixel_maps"][pan_ef_idx]),
                "temporal": temporal_frame_deletion(lambda z: pan_ext.predict_scalar(z, "EF"), x_pan, pan_res["frame_weights"][pan_ef_idx]),
            },
            "dynamic": {
                "spatial": spatial_faithfulness(dyn_ext.predict_scalar, x_dyn, dyn_res["pixel_maps"][0]),
                "temporal": temporal_frame_deletion(dyn_ext.predict_scalar, x_dyn, dyn_res["frame_weights"][0]),
            },
            "echoprime": {
                "spatial": spatial_faithfulness(lambda z: ep_ext.predict_scalar(z, "ejection_fraction", use_soft=True), x_ep, ep_res["pixel_maps"][ep_ef_idx]),
                "temporal": temporal_frame_deletion(lambda z: ep_ext.predict_scalar(z, "ejection_fraction", use_soft=True), x_ep, ep_res["frame_weights"][ep_ef_idx]),
            },
        }

        # Map expert ED/ES frame indices to 0..15 slot positions inside window
        ed_es_slots = {"ED": [], "ES": []}
        span_f = max(1, win["end_frame"] - win["start_frame"])
        for ph, f_i in val_events_by_vid[vid_id]:
            if win["start_frame"] <= f_i <= win["end_frame"] and ph in ed_es_slots:
                ed_es_slots[ph].append(15.0 * (f_i - win["start_frame"]) / span_f)

        art = _render_dynamic_case_artifacts(
            pub_dyn_dir, vid_id, tier, gt_ef, frames_16, win,
            {"panecho": pan_res, "dynamic": dyn_res, "echoprime": ep_res},
            faith, ed_es_slots,
        )
        dyn_records.append(
            {
                "video_id": vid_id,
                "tier": tier,
                "gt_ef": gt_ef,
                "panecho_ef": float(pan_res["raw_preds"][pan_ef_idx, 0]),
                "dynamic_ef": float(dyn_res["raw_preds"][0, 0]),
                "echoprime_ef": float(ep_res["raw_preds"][ep_ef_idx, 0]),
                "faithfulness": {
                    tk: {
                        "del_auc": faith[tk]["spatial"]["deletion_auc"],
                        "rand_del_auc": faith[tk]["spatial"]["random_deletion_auc"],
                        "smooth_rand_del_auc": faith[tk]["spatial"]["smooth_random_deletion_auc"],
                        "shift_del_auc": faith[tk]["spatial"]["shifted_deletion_auc"],
                        "ins_rec_auc": faith[tk]["spatial"]["insertion_recovery_auc"],
                        "rand_ins_rec_auc": faith[tk]["spatial"]["random_insertion_recovery_auc"],
                        "smooth_rand_ins_rec_auc": faith[tk]["spatial"]["smooth_random_insertion_recovery_auc"],
                        "temp_top_auc": faith[tk]["temporal"]["top_auc"],
                        "temp_bot_auc": faith[tk]["temporal"]["bottom_auc"],
                        "temp_rand_auc": faith[tk]["temporal"]["random_auc"],
                    }
                    for tk in ("panecho", "dynamic", "echoprime")
                },
                "artifacts": art,
            }
        )
        print(f"  [dynamic] {vid_id} ({tier}) GT={gt_ef:.1f} Pan={dyn_records[-1]['panecho_ef']:.1f} Dyn={dyn_records[-1]['dynamic_ef']:.1f} EP={dyn_records[-1]['echoprime_ef']:.1f}", flush=True)

    # ------------------------------------------------------------------
    # PART B: MIMIC P10 (VAL ONLY — 6 tasks × high/low error, private/)
    # ------------------------------------------------------------------
    print("[pilot] Part B: MIMIC P10 VAL screening across 6 tasks (PHI-free private/)...", flush=True)
    ra_index = json.loads(
        (Path(cfg["processed_root"]) / cfg["runtime_relative"] / "index.json").read_text()
    )
    studies_map = ra_index["studies"]
    tasks_dir = Path(cfg["processed_root"]) / "a2/datasets/sonoechobench_v1/tasks"
    pilot_tasks = ("M_EF", "M_LVIDD", "M_LAVOL", "B_LA_DIL", "B_WMA", "S_MR")

    # Cache per-study quick video inference across the pilot pool so overlapping studies aren't re-decoded
    study_quick_cache = {}
    mimic_records = []

    for task_id in pilot_tasks:
        spec = SONOECHOBENCH_TASK_MAP[task_id]
        pan_head = spec["panecho"]
        ep_pheno = spec["echoprime"]
        task_type = spec["task_type"]
        rel_views = spec["views"]

        task_json = json.loads((tasks_dir / f"{task_id}.json").read_text())
        val_items = [x for x in task_json["items"] if x["split"] == "val" and x["study_handle"] in studies_map]
        # Deduplicate by study_handle & cap screening pool to 10 studies for Day-1 pilot speed
        seen_sh = set()
        pool_items = []
        for it in val_items:
            sh = it["study_handle"]
            if sh in seen_sh:
                continue
            objs = _select_study_videos(studies_map[sh]["objects"], max_videos=6)
            if len(objs) < 2:
                continue
            seen_sh.add(sh)
            pool_items.append((it, objs))
            if len(pool_items) >= 10:
                break

        scored_studies = []
        for it, objs in pool_items:
            sh = it["study_handle"]
            t_val, t_cls = parse_sonoechobench_target(it, task_type)
            if t_val is None:
                continue
            if sh not in study_quick_cache:
                v_info = _classify_views_for_objects(ep_bundle, objs, dev)
                pan_clips_out = []
                ep_embs = []
                win_records = []
                for obj, (v_lbl, v_probs) in zip(objs, v_info):
                    fps = _object_fps(obj)
                    w = sample_cycle_windows(int(obj["frames"]), fps, n_windows=1, min_seconds=1.2)[0]
                    fr16, orig_hw = _decode_selected_dicom_frames(obj["dicom_path"], w["frame_indices_16"])
                    xp = panecho_clip(fr16).unsqueeze(0).to(dev)
                    xe = echoprime_clip_from_frames(fr16, zoom=0.1).unsqueeze(0).to(dev)
                    with torch.inference_mode():
                        p_out = pan_model(xp)
                        p_dict = {k: v[0].detach().cpu().numpy() for k, v in p_out.items()}
                        e_vec = ep_bundle.echo_encoder(xe)[0].detach().cpu().numpy()
                    one_hot = np.zeros((len(ECHOPRIME_COARSE_VIEWS),), dtype=np.float32)
                    one_hot[int(np.argmax(v_probs))] = 1.0
                    ep_embs.append(np.concatenate([e_vec, one_hot], axis=0))
                    pan_clips_out.append(p_dict)
                    win_records.append({"obj": obj, "window": w, "view": v_lbl, "view_probs": v_probs, "orig_hw": orig_hw})
                study_quick_cache[sh] = {
                    "pan_clips": pan_clips_out,
                    "ep_embs": np.stack(ep_embs, axis=0),
                    "windows": win_records,
                }
            sc = study_quick_cache[sh]
            # Compute study PanEcho prediction & error for this task
            clip_scalars = []
            for pd_i in sc["pan_clips"]:
                arr_v = np.asarray(pd_i[pan_head], dtype=np.float32).reshape(-1)
                if task_type == "regression":
                    clip_scalars.append(float(arr_v[0]))
                elif task_type == "binary":
                    if arr_v.size == 3:
                        n_idx = PANECHO_MULTICLASS_NORMAL_IDX.get(pan_head, 2)
                        clip_scalars.append(float(1.0 - arr_v[n_idx]))
                    else:
                        clip_scalars.append(float(arr_v[0]))
                else:  # multiclass
                    ord_p = panecho_ordinal_probs(arr_v, pan_head) if arr_v.size == 3 else np.array([1 - arr_v[0], arr_v[0], 0.0])
                    clip_scalars.append(ord_p)
            if task_type == "multiclass":
                mean_probs = np.mean(clip_scalars, axis=0)
                err = float(1.0 - mean_probs[int(t_cls)])
                scalar_for_lovo = [float(1.0 - p[0]) for p in clip_scalars]
                pred_summary = f"p=[{mean_probs[0]:.2f},{mean_probs[1]:.2f},{mean_probs[2]:.2f}]"
            else:
                study_pred = float(np.mean(clip_scalars))
                err = abs(study_pred - float(t_val))
                scalar_for_lovo = clip_scalars
                pred_summary = f"{study_pred:.2f}"
            scored_studies.append(
                {
                    "study_handle": sh,
                    "err": err,
                    "target_val": t_val,
                    "target_cls": t_cls,
                    "answer_label": it.get("answer_label"),
                    "scalar_for_lovo": scalar_for_lovo,
                    "pred_summary": pred_summary,
                }
            )

        if len(scored_studies) < 2:
            continue
        scored_studies.sort(key=lambda r: r["err"])
        picks = [("low_err", scored_studies[0]), ("high_err", scored_studies[-1])]

        for tier, rec in picks:
            sh = rec["study_handle"]
            sc = study_quick_cache[sh]
            views_list = [wr["view"] for wr in sc["windows"]]
            pan_vattr = panecho_video_attribution(rec["scalar_for_lovo"], view_labels=views_list, relevant_views=rel_views)

            # Choose primary video matching relevant view (break ties by largest |LOVO shift|)
            best_v = max(
                range(len(sc["windows"])),
                key=lambda i: (1 if views_list[i] in rel_views else 0, abs(pan_vattr["lovo_shifts"][i])),
            )
            wr = sc["windows"][best_v]
            fr16, _ = _decode_selected_dicom_frames(wr["obj"]["dicom_path"], wr["window"]["frame_indices_16"])
            x_pan = panecho_clip(fr16).unsqueeze(0).to(dev)
            pan_res = pan_ext.extract(x_pan)
            pan_h_idx = list(pan_res["head_names"]).index(pan_head)
            use_logit = task_type != "regression"
            pan_faith = {
                "spatial": spatial_faithfulness(
                    lambda z: pan_ext.predict_scalar(z, pan_head, use_logit=use_logit),
                    x_pan,
                    pan_res["pixel_maps"][pan_h_idx],
                ),
                "temporal": temporal_frame_deletion(
                    lambda z: pan_ext.predict_scalar(z, pan_head, use_logit=use_logit),
                    x_pan,
                    pan_res["frame_weights"][pan_h_idx],
                ),
            }

            ep_res = ep_vattr = ep_faith = None
            if ep_pheno is not None:
                x_ep = echoprime_clip_from_frames(fr16, zoom=0.1).unsqueeze(0).to(dev)
                ep_res = ep_ext.extract(x_ep)
                ep_p_idx = list(ep_res["head_names"]).index(ep_pheno)
                ep_vattr = ep_bundle.scorer.predict_study_lovo(sc["ep_embs"], phenotypes=(ep_pheno,))[ep_pheno]
                ep_faith = {
                    "spatial": spatial_faithfulness(
                        lambda z: ep_ext.predict_scalar(z, ep_pheno, use_soft=True),
                        x_ep,
                        ep_res["pixel_maps"][ep_p_idx],
                    ),
                    "temporal": temporal_frame_deletion(
                        lambda z: ep_ext.predict_scalar(z, ep_pheno, use_soft=True),
                        x_ep,
                        ep_res["frame_weights"][ep_p_idx],
                    ),
                }

            case_label = f"{task_id}_{tier}"
            gt_txt = f"GT={rec['answer_label'] if rec['answer_label'] is not None else round(rec['target_val'], 2)} | Pan={rec['pred_summary']} | err={rec['err']:.3f} | view={views_list[best_v]}"
            art = _render_mimic_case_artifacts(
                priv_mimic_dir,
                case_label,
                task_id,
                task_type,
                gt_txt,
                fr16,
                pan_head,
                pan_res,
                pan_vattr,
                pan_faith,
                ep_pheno=ep_pheno,
                ep_res=ep_res,
                ep_video_attr=ep_vattr,
                ep_faith=ep_faith,
                video_views=views_list,
            )
            mimic_rec = {
                "case_label": case_label,
                "task_id": task_id,
                "task_type": task_type,
                "tier": tier,
                "panecho_head": pan_head,
                "echoprime_phenotype": ep_pheno,
                "primary_view": views_list[best_v],
                "n_study_videos": len(views_list),
                "error": rec["err"],
                "panecho_faithfulness": {
                    "del_auc": pan_faith["spatial"]["deletion_auc"],
                    "rand_del_auc": pan_faith["spatial"]["random_deletion_auc"],
                    "smooth_rand_del_auc": pan_faith["spatial"]["smooth_random_deletion_auc"],
                    "shift_del_auc": pan_faith["spatial"]["shifted_deletion_auc"],
                    "ins_rec_auc": pan_faith["spatial"]["insertion_recovery_auc"],
                    "rand_ins_rec_auc": pan_faith["spatial"]["random_insertion_recovery_auc"],
                    "smooth_rand_ins_rec_auc": pan_faith["spatial"]["smooth_random_insertion_recovery_auc"],
                    "temp_top_auc": pan_faith["temporal"]["top_auc"],
                    "temp_bot_auc": pan_faith["temporal"]["bottom_auc"],
                    "temp_rand_auc": pan_faith["temporal"]["random_auc"],
                },
                "artifacts": art,
            }
            if ep_faith is not None:
                mimic_rec["echoprime_faithfulness"] = {
                    "del_auc": ep_faith["spatial"]["deletion_auc"],
                    "rand_del_auc": ep_faith["spatial"]["random_deletion_auc"],
                    "smooth_rand_del_auc": ep_faith["spatial"]["smooth_random_deletion_auc"],
                    "shift_del_auc": ep_faith["spatial"]["shifted_deletion_auc"],
                    "ins_rec_auc": ep_faith["spatial"]["insertion_recovery_auc"],
                    "rand_ins_rec_auc": ep_faith["spatial"]["random_insertion_recovery_auc"],
                    "smooth_rand_ins_rec_auc": ep_faith["spatial"]["smooth_random_insertion_recovery_auc"],
                    "temp_top_auc": ep_faith["temporal"]["top_auc"],
                    "temp_bot_auc": ep_faith["temporal"]["bottom_auc"],
                    "temp_rand_auc": ep_faith["temporal"]["random_auc"],
                }
            mimic_records.append(mimic_rec)
            print(f"  [mimic] {case_label} view={views_list[best_v]} err={rec['err']:.3f} pan_del={pan_faith['spatial']['deletion_auc']:.3f} vs rand={pan_faith['spatial']['random_deletion_auc']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART C: EchoNet-LVH (Public VAL subset, 2 PLAX examples)
    # ------------------------------------------------------------------
    print("[pilot] Part C: EchoNet-LVH public VAL PLAX examples (2 videos)...", flush=True)
    sp_lvh_path = Path(cfg["processed_root"]) / "a2/datasets/sonoechobench_v1/spatial/tasks/SP_PLAX_LANDMARKS.json"
    sp_lvh = json.loads(sp_lvh_path.read_text())
    lvh_val_items = [x for x in sp_lvh["items"] if x["split"] == "val"][:2]
    lvh_records = []
    for item in lvh_val_items:
        vid_id = str(item["video_id"])
        avi_path = Path(item["spatial_asset"]["path"])
        gt_frame = int(item["spatial_asset"]["frame"])
        full_vid, fps, _ = decode_video_frames(avi_path)
        n_f = len(full_vid)
        fps_eff = float(fps or 30.0)
        span = min(n_f, max(32, int(math.ceil(1.2 * fps_eff))))
        start = max(0, min(gt_frame - span // 2, n_f - span))
        end = min(n_f - 1, start + span - 1)
        idx16 = np.linspace(start, end, 16).round().astype(int).tolist()
        target_slot = int(np.argmin(np.abs(np.asarray(idx16) - gt_frame)))
        idx16[target_slot] = gt_frame  # Pin exact GT annotated frame to target_slot!
        fr16 = full_vid[idx16].astype(np.uint8)

        x_lvh, tr, _, orig_hw = EchoModels.lvh_input(fr16)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lvh_res = lvh_ext.extract(x_lvh)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timings_ms["lvh_4landmarks"].append((time.perf_counter() - t0) * 1000.0)

        mp = sample_cache_dir / f"maps_lvh_{vid_id}.npz"
        save_maps_npz(mp, lvh_res)
        disk_bytes["lvh"].append(mp.stat().st_size)

        art = _render_lvh_case_artifacts(
            pub_lvh_dir, vid_id, fr16, lvh_res, tr, item["gt_points"], target_slot
        )
        lvh_records.append(
            {
                "video_id": vid_id,
                "gt_frame": gt_frame,
                "target_slot": target_slot,
                "mean_peak_conf": float(lvh_res["peak_conf_per_frame"].mean()),
                "mean_entropy": float(lvh_res["entropy_per_frame"].mean()),
                "artifacts": art,
            }
        )
        print(f"  [lvh] {vid_id} mean_peak_conf={lvh_records[-1]['mean_peak_conf']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # Aggregate faithfulness summary & full-cache projections
    # ------------------------------------------------------------------
    def _agg_faith(rows: list[dict]) -> dict:
        if not rows:
            return {}
        keys = ("del_auc", "rand_del_auc", "smooth_rand_del_auc", "shift_del_auc", "ins_rec_auc", "rand_ins_rec_auc", "smooth_rand_ins_rec_auc", "temp_top_auc", "temp_bot_auc", "temp_rand_auc")
        out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        out["n_cases"] = len(rows)
        out["del_ratio_vs_random"] = float(out["del_auc"] / max(out["rand_del_auc"], 1e-8))
        out["del_ratio_vs_smooth_random"] = float(out["del_auc"] / max(out["smooth_rand_del_auc"], 1e-8))
        out["del_ratio_vs_shifted"] = float(out["del_auc"] / max(out["shift_del_auc"], 1e-8))
        out["temp_ratio_top_vs_bottom"] = float(out["temp_top_auc"] / max(out["temp_bot_auc"], 1e-8))
        out["temp_ratio_top_vs_random"] = float(out["temp_top_auc"] / max(out["temp_rand_auc"], 1e-8))
        return out

    faith_summary = {
        "echonet_dynamic_panecho_ef": _agg_faith([r["faithfulness"]["panecho"] for r in dyn_records]),
        "echonet_dynamic_r2plus1d_ef": _agg_faith([r["faithfulness"]["dynamic"] for r in dyn_records]),
        "echonet_dynamic_echoprime_ef": _agg_faith([r["faithfulness"]["echoprime"] for r in dyn_records]),
        "mimic_p10_panecho_6tasks": _agg_faith([r["panecho_faithfulness"] for r in mimic_records]),
        "mimic_p10_echoprime_3tasks": _agg_faith([r["echoprime_faithfulness"] for r in mimic_records if "echoprime_faithfulness" in r]),
    }

    mean_kb = {k: float(np.mean(v) / 1024.0) if v else 0.0 for k, v in disk_bytes.items()}
    mean_ms = {k: float(np.mean(v)) if v else 0.0 for k, v in timings_ms.items()}

    # Extrapolate full-cache size & runtime under <12 GB storage budget:
    # Dynamic (2 train cycle windows + 1 val = 16,218 clips), MIMIC (10 videos/study x 2 train / 1 val = 10,070 clips), LVH (11,657 clips)
    est_dyn_clips = 7465 * 2 + 1288  # 16,218 clips
    est_mimic_clips = 470 * 10 * 2 + 67 * 10  # 10,070 clips
    est_lvh_clips = 10490 + 1167  # 11,657 clips
    est_gb = (
        est_dyn_clips * (mean_kb["frames"] + mean_kb["dynamic"] + mean_kb["panecho"])
        + est_mimic_clips * (mean_kb["frames"] + mean_kb["panecho"] + mean_kb["echoprime"])
        + est_lvh_clips * (mean_kb["frames"] + mean_kb["lvh"])
    ) / (1024.0 * 1024.0)
    est_gpu_min = (
        est_dyn_clips * (mean_ms["dynamic_ef"] + mean_ms["panecho_33heads"])
        + est_mimic_clips * (mean_ms["panecho_33heads"] + mean_ms["echoprime_15phenos"])
        + est_lvh_clips * mean_ms["lvh_4landmarks"]
    ) / (1000.0 * 60.0)

    metrics = {
        "mode": "pilot_overlays",
        "phi_free": True,
        "test_split_touched": False,
        "wall_seconds": float(time.perf_counter() - t_start),
        "timings_ms_per_clip": mean_ms,
        "compressed_kb_per_clip": mean_kb,
        "full_cache_projection": {
            "est_dynamic_clips": est_dyn_clips,
            "est_mimic_clips": est_mimic_clips,
            "est_lvh_clips": est_lvh_clips,
            "est_total_gb": float(est_gb),
            "within_12gb_budget": bool(est_gb < 12.0),
            "est_gpu_compute_minutes_single_worker": float(est_gpu_min),
            "est_wall_minutes_3way_parallel": float(est_gpu_min / 3.0),
        },
        "faithfulness_summary": faith_summary,
        "dynamic_cases": dyn_records,
        "mimic_cases": mimic_records,
        "lvh_cases": lvh_records,
    }
    write_json(out_dir / "metrics.json", _sanitize_json(metrics))
    print(f"[pilot] DONE in {metrics['wall_seconds']:.1f}s | est full cache = {est_gb:.2f} GB", flush=True)
    return metrics


# ---------------------------------------------------------------------------
# Full Resumable Cache Builder (`--mode build_cache`)
# ---------------------------------------------------------------------------


def build_cache_dynamic(
    cfg: dict,
    cache_dir: Path,
    splits: tuple[str, ...],
    *,
    n_windows_train: int = 3,
    n_windows_eval: int = 1,
    also_panecho: bool = True,
    also_echoprime: bool = False,
    max_videos: int | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    device: str = "cuda",
) -> dict:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    dyn_root = Path(cfg["datasets"]["echonet_dynamic"])
    fl = pd.read_csv(dyn_root / "Filelist.csv")
    fl["split_low"] = fl["Split"].str.lower()

    echo_models = EchoModels(cfg)
    dyn_ext = DynamicExtractor(echo_models.dynamic_model("ef"), device=dev)
    pan_ext = None
    if also_panecho:
        pm, pmeta = load_panecho(cfg, dev)
        pan_ext = PanEchoExtractor(pm, pmeta["task_specs"], device=dev)
    ep_ext = None
    if also_echoprime:
        eb, _ = load_echoprime(cfg, dev)
        ep_ext = EchoPrimeExtractor(eb, device=dev)

    counts = {"clips_written": 0, "clips_skipped": 0, "manifest_rows": 0}
    for split in splits:
        sub = fl[fl["split_low"] == split].reset_index(drop=True)
        if max_videos is not None:
            sub = sub.iloc[:max_videos]
        sub = sub.iloc[shard_idx::num_shards]
        n_win = n_windows_train if split == "train" else n_windows_eval
        rows = []
        for row in sub.itertuples(index=False):
            vid_id = str(row.FileName)
            avi = dyn_root / "Videos" / f"{vid_id}.avi"
            if not avi.is_file():
                continue
            full_vid, fps, _ = decode_video_frames(avi)
            if len(full_vid) < 16:
                continue
            orig_hw = [int(full_vid.shape[1]), int(full_vid.shape[2])]
            mean_v = full_vid.astype(np.float32).mean((0, 1, 2))
            std_v = np.maximum(full_vid.astype(np.float32).std((0, 1, 2)), 1.0)
            windows = sample_cycle_windows(len(full_vid), fps, n_windows=n_win, min_seconds=1.2)
            for w in windows:
                clip_key = f"dyn_{vid_id}_w{w['window_idx']}"
                fr_path = cache_dir / "frames" / f"{clip_key}.npz"
                dyn_path = cache_dir / "maps/dynamic" / f"{clip_key}.npz"
                pan_path = cache_dir / "maps/panecho" / f"{clip_key}.npz"
                ep_path = cache_dir / "maps/echoprime" / f"{clip_key}.npz"

                frames_16 = full_vid[w["frame_indices_16"]].astype(np.uint8)
                if not fr_path.is_file():
                    save_frames_npz(
                        fr_path, frames_16, fps=w["fps"], start_frame=w["start_frame"],
                        end_frame=w["end_frame"], duration_s=w["duration_s"], orig_hw=orig_hw,
                    )

                if dyn_path.is_file() and dyn_path.stat().st_size > 0:
                    dyn_pred = float(load_maps_npz(dyn_path)["raw_preds"][0, 0])
                    counts["clips_skipped"] += 1
                else:
                    fr32 = full_vid[w["frame_indices_32"]].astype(np.float32)
                    x_dyn = torch.from_numpy(((fr32 - mean_v) / std_v).transpose(3, 0, 1, 2).copy()).unsqueeze(0).to(dev)
                    dyn_res = dyn_ext.extract(x_dyn)
                    save_maps_npz(dyn_path, dyn_res)
                    dyn_pred = float(dyn_res["raw_preds"][0, 0])
                    counts["clips_written"] += 1

                rows.append(
                    {
                        "sample_id": f"dynamic_{clip_key}_EF",
                        "track": "dynamic",
                        "split": split,
                        "patient_key": vid_id,
                        "study_key": vid_id,
                        "tool": "dynamic",
                        "task_id": "M_EF",
                        "native_head": "EF",
                        "task_type": "regression",
                        "target_value": float(row.EF),
                        "target_class": None,
                        "clip_keys": [clip_key],
                        "video_weights": [1.0],
                        "view_labels": ["A4C"],
                        "study_raw_pred": _clean_json_float(dyn_pred),
                        "clip_raw_preds": [_clean_json_float(dyn_pred)],
                        "gran_level": "single_video",
                    }
                )

                if pan_ext is not None:
                    if pan_path.is_file() and pan_path.stat().st_size > 0:
                        pm_loaded = load_maps_npz(pan_path)
                        ef_i = list(pm_loaded["head_names"]).index("EF")
                        pan_ef = float(pm_loaded["raw_preds"][ef_i, 0])
                    else:
                        x_pan = panecho_clip(frames_16).unsqueeze(0).to(dev)
                        pan_res = pan_ext.extract(x_pan)
                        save_maps_npz(pan_path, pan_res)
                        ef_i = list(pan_res["head_names"]).index("EF")
                        pan_ef = float(pan_res["raw_preds"][ef_i, 0])
                    rows.append(
                        {
                            "sample_id": f"panecho_{clip_key}_EF",
                            "track": "dynamic",
                            "split": split,
                            "patient_key": vid_id,
                            "study_key": vid_id,
                            "tool": "panecho",
                            "task_id": "M_EF",
                            "native_head": "EF",
                            "task_type": "regression",
                            "target_value": float(row.EF),
                            "target_class": None,
                            "clip_keys": [clip_key],
                            "video_weights": [1.0],
                            "view_labels": ["A4C"],
                            "study_raw_pred": _clean_json_float(pan_ef),
                            "clip_raw_preds": [_clean_json_float(pan_ef)],
                            "gran_level": "single_video",
                        }
                    )

                if ep_ext is not None:
                    if ep_path.is_file() and ep_path.stat().st_size > 0:
                        em_loaded = load_maps_npz(ep_path)
                        ef_i = list(em_loaded["head_names"]).index("ejection_fraction")
                        ep_ef = float(em_loaded["raw_preds"][ef_i, 0])
                    else:
                        x_ep = echoprime_clip_from_frames(frames_16, zoom=0.0).unsqueeze(0).to(dev)
                        ep_res = ep_ext.extract(x_ep)
                        save_maps_npz(ep_path, ep_res)
                        ef_i = list(ep_res["head_names"]).index("ejection_fraction")
                        ep_ef = float(ep_res["raw_preds"][ef_i, 0])
                    rows.append(
                        {
                            "sample_id": f"echoprime_{clip_key}_EF",
                            "track": "dynamic",
                            "split": split,
                            "patient_key": vid_id,
                            "study_key": vid_id,
                            "tool": "echoprime",
                            "task_id": "M_EF",
                            "native_head": "ejection_fraction",
                            "task_type": "regression",
                            "target_value": float(row.EF),
                            "target_class": None,
                            "clip_keys": [clip_key],
                            "video_weights": [1.0],
                            "view_labels": ["A4C"],
                            "study_raw_pred": _clean_json_float(ep_ef),
                            "clip_raw_preds": [_clean_json_float(ep_ef)],
                            "gran_level": "single_video",
                        }
                    )

        suffix = f"_s{shard_idx}of{num_shards}" if num_shards > 1 else ""
        write_manifest_jsonl(cache_dir / f"manifests/dynamic_{split}{suffix}.jsonl", rows)
        counts["manifest_rows"] += len(rows)
    return counts


def _lvh_physical_preds_cm(
    loaded_map: dict,
    *,
    width: float,
    height: float,
    cm_per_px: float,
) -> dict[str, float]:
    """Compute physical cm IVSd/LVPWd/LVIDd/LVIDs from cached LVH 4-landmark centroids & 16-frame maps."""
    rp = np.asarray(loaded_map["raw_preds"], dtype=np.float64)[:, 1:3]  # (4, 2) in 640x480
    if not np.isfinite(rp).all() or not np.isfinite(cm_per_px) or cm_per_px <= 0:
        return {}
    tr = EchoModels.lvh_transform([int(round(height)), int(round(width))])
    op = EchoModels.lvh_original_points(rp, tr)
    lvpwd = float(np.linalg.norm(op[1] - op[0]) * cm_per_px)
    lvid_mean = float(np.linalg.norm(op[2] - op[1]) * cm_per_px)
    ivsd = float(np.linalg.norm(op[3] - op[2]) * cm_per_px)

    # Use 16-frame landmark probability maps to resolve diastolic (LVIDd, p90) vs systolic (LVIDs, p10) LVID
    pm = dequantize_pixel_maps(loaded_map["pixel_maps_u8"], loaded_map["pixel_scales"])  # (4, 16, 14, 14)
    pm_t = np.where(pm > 0.2 * pm.max(axis=(-2, -1), keepdims=True), pm, 0.0)
    s = pm_t.sum(axis=(-2, -1)) + 1e-8
    yy, xx = np.mgrid[:14, :14]
    cx = (pm_t * xx[None, None]).sum(axis=(-2, -1)) / s * (640.0 / 14.0)
    cy = (pm_t * yy[None, None]).sum(axis=(-2, -1)) / s * (480.0 / 14.0)
    pts16 = EchoModels.lvh_original_points(np.stack([cx, cy], axis=-1), tr)  # (4, 16, 2)
    lvid16 = np.linalg.norm(pts16[2] - pts16[1], axis=-1) * cm_per_px
    mean16 = float(np.mean(lvid16))
    if np.isfinite(mean16) and mean16 > 1e-6:
        lvid16_cal = lvid16 * (lvid_mean / mean16)
        lvidd = float(np.percentile(lvid16_cal, 90))
        lvids = float(np.percentile(lvid16_cal, 10))
    else:
        lvidd = lvid_mean
        lvids = lvid_mean
    return {"IVSd": ivsd, "LVPWd": lvpwd, "LVIDd": lvidd, "LVIDs": lvids}


def build_cache_lvh(
    cfg: dict,
    cache_dir: Path,
    splits: tuple[str, ...],
    *,
    max_videos: int | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    device: str = "cuda",
) -> dict:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lvh_root = Path(cfg["datasets"]["echonet_lvh"])
    df = pd.read_csv(lvh_root / "MeasurementsList.csv")
    px_dist = np.hypot(df["X2"] - df["X1"], df["Y2"] - df["Y1"]).clip(lower=1e-6)
    df["cm_per_px"] = df["CalcValue"] / px_dist
    # Build filename -> path lookup across Batch1..Batch4
    avi_lookup = {p.stem: p for p in lvh_root.glob("Batch*/*.avi")}
    echo_models = EchoModels(cfg)
    lvh_model, _ = echo_models.lvh_model(device=dev)
    lvh_ext = LvhExtractor(lvh_model, device=dev)

    counts = {"clips_written": 0, "clips_skipped": 0, "manifest_rows": 0}
    for split in splits:
        sub = df[df["split"].str.lower() == split]
        vids = sorted(sub["HashedFileName"].unique().tolist())
        if max_videos is not None:
            vids = vids[:max_videos]
        vids = vids[shard_idx::num_shards]
        rows = []
        grouped = sub.groupby("HashedFileName")
        for vid_id in vids:
            avi = avi_lookup.get(vid_id)
            if avi is None:
                continue
            g = grouped.get_group(vid_id)
            gt_frame = int(g["Frame"].median())
            clip_key = f"lvh_{vid_id}_w0"
            fr_path = cache_dir / "frames" / f"{clip_key}.npz"
            map_path = cache_dir / "maps/lvh" / f"{clip_key}.npz"

            if map_path.is_file() and map_path.stat().st_size > 0 and fr_path.is_file():
                loaded = load_maps_npz(map_path)
                counts["clips_skipped"] += 1
            else:
                full_vid, fps, _ = decode_video_frames(avi)
                if len(full_vid) < 16:
                    continue
                orig_hw = [int(full_vid.shape[1]), int(full_vid.shape[2])]
                fps_eff = float(fps or g["FPS"].iloc[0] or 30.0)
                span = min(len(full_vid), max(32, int(math.ceil(1.2 * fps_eff))))
                start = max(0, min(gt_frame - span // 2, len(full_vid) - span))
                end = min(len(full_vid) - 1, start + span - 1)
                idx16 = np.linspace(start, end, 16).round().astype(int).tolist()
                slot = int(np.argmin(np.abs(np.asarray(idx16) - gt_frame)))
                idx16[slot] = max(0, min(len(full_vid) - 1, gt_frame))
                fr16 = full_vid[idx16].astype(np.uint8)
                save_frames_npz(
                    fr_path, fr16, fps=fps_eff, start_frame=start, end_frame=end,
                    duration_s=float((end - start + 1) / fps_eff), orig_hw=orig_hw,
                )
                x_lvh, _, _, _ = EchoModels.lvh_input(fr16)
                loaded = lvh_ext.extract(x_lvh)
                save_maps_npz(map_path, loaded)
                counts["clips_written"] += 1

            phys_preds = _lvh_physical_preds_cm(
                loaded,
                width=float(g["Width"].iloc[0]),
                height=float(g["Height"].iloc[0]),
                cm_per_px=float(g["cm_per_px"].median()),
            )
            if not phys_preds:
                continue

            calc_to_head = {
                "LVPWd": "landmark_0_LVPW_out",
                "LVIDd": "landmark_1_LVID_post",
                "LVIDs": "landmark_2_LVID_ant",
                "IVSd": "landmark_3_IVS_ant",
            }
            for calc_name in ("IVSd", "LVPWd", "LVIDd", "LVIDs"):
                sub_c = g[g["Calc"] == calc_name]
                if sub_c.empty:
                    continue
                val = float(sub_c["CalcValue"].mean())
                raw_cm = _clean_json_float(phys_preds.get(calc_name))
                if raw_cm is None:
                    continue
                rows.append(
                    {
                        "sample_id": f"lvh_{clip_key}_{calc_name}",
                        "track": "lvh",
                        "split": split,
                        "patient_key": vid_id,
                        "study_key": vid_id,
                        "tool": "lvh",
                        "task_id": f"M_{calc_name.upper()}",
                        "native_head": calc_to_head[calc_name],
                        "task_type": "regression",
                        "target_value": val,
                        "target_class": None,
                        "clip_keys": [clip_key],
                        "video_weights": [1.0],
                        "view_labels": ["Parasternal_Long"],
                        "study_raw_pred": raw_cm,
                        "clip_raw_preds": [raw_cm],
                        "gran_level": "single_video",
                    }
                )
        suffix = f"_s{shard_idx}of{num_shards}" if num_shards > 1 else ""
        write_manifest_jsonl(cache_dir / f"manifests/lvh_{split}{suffix}.jsonl", rows)
        counts["manifest_rows"] += len(rows)
    return counts


def build_cache_mimic(
    cfg: dict,
    cache_dir: Path,
    tool: str,
    splits: tuple[str, ...],
    *,
    max_videos_per_study: int = 12,
    n_windows_train: int = 2,
    n_windows_eval: int = 1,
    max_studies: int | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    device: str = "cuda",
) -> dict:
    """Resumable MIMIC P10 multi-granularity cache builder for `panecho` or `echoprime`."""
    assert tool in ("panecho", "echoprime")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ra_index = json.loads(
        (Path(cfg["processed_root"]) / cfg["runtime_relative"] / "index.json").read_text()
    )
    studies_map = ra_index["studies"]
    tasks_dir = Path(cfg["processed_root"]) / "a2/datasets/sonoechobench_v1/tasks"

    ep_bundle, _ = load_echoprime(cfg, dev)
    ep_ext = EchoPrimeExtractor(ep_bundle, device=dev) if tool == "echoprime" else None
    pan_ext = None
    if tool == "panecho":
        pm, pmeta = load_panecho(cfg, dev)
        pan_ext = PanEchoExtractor(pm, pmeta["task_specs"], device=dev)

    # Collect all study_handle -> task annotations per split
    study_tasks_by_split = {s: defaultdict(list) for s in splits}
    study_patient_ref = {}
    for task_id, tspec in SONOECHOBENCH_TASK_MAP.items():
        if tspec[tool] is None:
            continue
        p = tasks_dir / f"{task_id}.json"
        if not p.is_file():
            continue
        items = json.loads(p.read_text())["items"]
        seen_pair = set()
        for it in items:
            sp = it["split"]
            sh = it["study_handle"]
            if sp not in study_tasks_by_split or sh not in studies_map:
                continue
            if (sp, sh, task_id) in seen_pair:
                continue
            seen_pair.add((sp, sh, task_id))
            t_val, t_cls = parse_sonoechobench_target(it, tspec["task_type"])
            if t_val is None:
                continue
            study_patient_ref[sh] = it["patient_ref"]
            study_tasks_by_split[sp][sh].append(
                {
                    "task_id": task_id,
                    "native_head": tspec[tool],
                    "task_type": tspec["task_type"],
                    "views": tspec["views"],
                    "target_value": t_val,
                    "target_class": t_cls,
                }
            )

    counts = {"clips_written": 0, "clips_skipped": 0, "manifest_rows": 0}
    rng = np.random.default_rng(20261122 + shard_idx)

    for split in splits:
        study_handles = sorted(study_tasks_by_split[split].keys())
        if max_studies is not None:
            study_handles = study_handles[:max_studies]
        study_handles = study_handles[shard_idx::num_shards]
        n_win = n_windows_train if split == "train" else n_windows_eval
        rows = []

        for sh in study_handles:
            objs = _select_study_videos(studies_map[sh]["objects"], max_videos=max_videos_per_study)
            if not objs:
                continue
            v_info = _classify_views_for_objects(ep_bundle, objs, dev)
            study_key = _opaque_hash(sh, 16)
            patient_key = _opaque_hash(study_patient_ref[sh], 16)

            # Extract/load per-video clips grouped by window index (w0..w{k-1})
            per_video_by_win = defaultdict(list)
            for v_idx, (obj, (v_lbl, v_probs)) in enumerate(zip(objs, v_info)):
                fps = _object_fps(obj)
                windows = sample_cycle_windows(int(obj["frames"]), fps, n_windows=n_win, min_seconds=1.2)
                obj_key = _opaque_hash(obj["object_id"], 12)
                for w in windows:
                    clip_key = f"mimic_{study_key}_{obj_key}_w{w['window_idx']}"
                    fr_path = cache_dir / "frames" / f"{clip_key}.npz"
                    map_path = cache_dir / f"maps/{tool}" / f"{clip_key}.npz"

                    if map_path.is_file() and map_path.stat().st_size > 0 and fr_path.is_file():
                        loaded = load_maps_npz(map_path)
                        counts["clips_skipped"] += 1
                    else:
                        fr16, orig_hw = _decode_selected_dicom_frames(obj["dicom_path"], w["frame_indices_16"])
                        if not fr_path.is_file():
                            save_frames_npz(
                                fr_path, fr16, fps=w["fps"], start_frame=w["start_frame"],
                                end_frame=w["end_frame"], duration_s=w["duration_s"], orig_hw=orig_hw,
                            )
                        if tool == "panecho":
                            x = panecho_clip(fr16).unsqueeze(0).to(dev)
                            res = pan_ext.extract(x)
                            res["view_probs"] = v_probs.astype(np.float16)
                        else:
                            x = echoprime_clip_from_frames(fr16, zoom=0.1).unsqueeze(0).to(dev)
                            res = ep_ext.extract(x)
                        save_maps_npz(map_path, res)
                        loaded = res
                        counts["clips_written"] += 1

                    per_video_by_win[w["window_idx"]].append(
                        {
                            "clip_key": clip_key,
                            "view": v_lbl,
                            "view_probs": v_probs,
                            "head_names": list(loaded["head_names"]),
                            "raw_preds": loaded["raw_preds"],
                            "clip_embed": loaded["clip_embed"].astype(np.float32),
                        }
                    )

            per_video_w0 = per_video_by_win.get(0, [])
            if not per_video_w0:
                continue

            # Emit multi-granularity manifest rows (full_study, subset_videos, single_video)
            for tinfo in study_tasks_by_split[split][sh]:
                task_id = tinfo["task_id"]
                head = tinfo["native_head"]
                ttype = tinfo["task_type"]
                rel_views = tinfo["views"]

                def _clip_pred_value(vrec):
                    h_i = vrec["head_names"].index(head)
                    rp = vrec["raw_preds"][h_i]
                    if tool == "panecho" and ttype == "binary" and np.isfinite(rp[1]):
                        n_idx = PANECHO_MULTICLASS_NORMAL_IDX.get(head, 2)
                        return float(1.0 - rp[n_idx])
                    if tool == "panecho" and ttype == "multiclass" and np.isfinite(rp[1]):
                        return [float(x) for x in panecho_ordinal_probs(rp, head)]
                    return float(rp[0])

                def _study_pred_and_weights(sub_vids):
                    c_preds = [_clip_pred_value(v) for v in sub_vids]
                    v_lbls = [v["view"] for v in sub_vids]
                    if tool == "panecho":
                        if c_preds and isinstance(c_preds[0], list):
                            c_scalars = [float(1.0 - p[0]) for p in c_preds]
                            va = panecho_video_attribution(c_scalars, view_labels=v_lbls, relevant_views=rel_views)
                            mean_vec = np.mean(np.asarray(c_preds, dtype=np.float64), axis=0).tolist()
                            return [_clean_json_float(x) for x in mean_vec], va["video_weights"], c_preds, v_lbls
                        va = panecho_video_attribution(c_preds, view_labels=v_lbls, relevant_views=rel_views)
                        return _clean_json_float(va["study_pred"]), va["video_weights"], [_clean_json_float(x) for x in c_preds], v_lbls
                    ep_embs = []
                    for v in sub_vids:
                        oh = np.zeros((len(ECHOPRIME_COARSE_VIEWS),), dtype=np.float32)
                        oh[ECHOPRIME_COARSE_VIEWS.index(v["view"]) if v["view"] in ECHOPRIME_COARSE_VIEWS else 0] = 1.0
                        ep_embs.append(np.concatenate([v["clip_embed"], oh], axis=0))
                    lovo = ep_bundle.scorer.predict_study_lovo(np.stack(ep_embs, axis=0), phenotypes=(head,))[head]
                    w = np.asarray(lovo["video_mil_weights"], dtype=np.float64)
                    w = (w / w.sum()).tolist() if w.sum() > 0 else [1.0 / len(sub_vids)] * len(sub_vids)
                    return _clean_json_float(lovo["study_pred"]), w, [_clean_json_float(x) for x in c_preds], v_lbls

                for w_idx, pv_list in sorted(per_video_by_win.items()):
                    if not pv_list:
                        continue
                    w_sfx = "" if w_idx == 0 else f"_w{w_idx}"
                    # 1) full_study
                    s_pred, v_w, c_preds, v_lbls = _study_pred_and_weights(pv_list)
                    rows.append(
                        {
                            "sample_id": f"{tool}_{study_key}_{task_id}_full{w_sfx}",
                            "track": f"mimic_{tool}",
                            "split": split,
                            "patient_key": patient_key,
                            "study_key": study_key,
                            "tool": tool,
                            "task_id": task_id,
                            "native_head": head,
                            "task_type": ttype,
                            "target_value": _clean_json_float(tinfo["target_value"]),
                            "target_class": tinfo["target_class"],
                            "clip_keys": [v["clip_key"] for v in pv_list],
                            "video_weights": [float(x) for x in v_w],
                            "view_labels": v_lbls,
                            "study_raw_pred": s_pred,
                            "clip_raw_preds": c_preds,
                            "gran_level": "full_study",
                        }
                    )

                    # 2) single_video (best view-matched clip)
                    best_i = max(range(len(pv_list)), key=lambda i: (1 if pv_list[i]["view"] in rel_views else 0, v_w[i]))
                    sv = [pv_list[best_i]]
                    sp1, vw1, cp1, vl1 = _study_pred_and_weights(sv)
                    rows.append(
                        {
                            "sample_id": f"{tool}_{study_key}_{task_id}_single{w_sfx}",
                            "track": f"mimic_{tool}",
                            "split": split,
                            "patient_key": patient_key,
                            "study_key": study_key,
                            "tool": tool,
                            "task_id": task_id,
                            "native_head": head,
                            "task_type": ttype,
                            "target_value": _clean_json_float(tinfo["target_value"]),
                            "target_class": tinfo["target_class"],
                            "clip_keys": [sv[0]["clip_key"]],
                            "video_weights": [1.0],
                            "view_labels": vl1,
                            "study_raw_pred": sp1,
                            "clip_raw_preds": cp1,
                            "gran_level": "single_video",
                        }
                    )

                    # 3) subset_videos (w0 only to avoid redundant combinatorial blowup)
                    if w_idx == 0 and len(pv_list) >= 3:
                        k_sub = min(4, max(2, len(pv_list) // 2))
                        others = [i for i in range(len(pv_list)) if i != best_i]
                        chosen = [best_i] + rng.choice(others, size=min(k_sub - 1, len(others)), replace=False).tolist()
                        sub_vids = [pv_list[i] for i in sorted(chosen)]
                        sp_s, vw_s, cp_s, vl_s = _study_pred_and_weights(sub_vids)
                        rows.append(
                            {
                                "sample_id": f"{tool}_{study_key}_{task_id}_subset",
                                "track": f"mimic_{tool}",
                                "split": split,
                                "patient_key": patient_key,
                                "study_key": study_key,
                                "tool": tool,
                                "task_id": task_id,
                                "native_head": head,
                                "task_type": ttype,
                                "target_value": _clean_json_float(tinfo["target_value"]),
                                "target_class": tinfo["target_class"],
                                "clip_keys": [v["clip_key"] for v in sub_vids],
                                "video_weights": [float(x) for x in vw_s],
                                "view_labels": vl_s,
                                "study_raw_pred": sp_s,
                                "clip_raw_preds": cp_s,
                                "gran_level": "subset_videos",
                            }
                        )

        suffix = f"_s{shard_idx}of{num_shards}" if num_shards > 1 else ""
        write_manifest_jsonl(cache_dir / f"manifests/mimic_{tool}_{split}{suffix}.jsonl", rows)
        counts["manifest_rows"] += len(rows)
    return counts


def build_algo_ablation_cache(
    cfg: dict,
    cache_dir: Path,
    algo: str,
    splits: tuple[str, ...] = ("train", "val"),
    *,
    max_videos: int | None = 2000,
    device: str = "cuda",
) -> dict:
    """Build EchoNet-Dynamic alternative attribution algorithm cache (gradcam / signed_grad_act / input_grad)
    reusing already-decoded `frames/<clip_key>.npz` files (tool name = `dynamic_<algo>`)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    echo_models = EchoModels(cfg)
    dyn_ext = DynamicExtractor(echo_models.dynamic_model("ef"), device=dev)
    tool_tag = f"dynamic_{algo}"
    counts = {"clips_written": 0, "clips_skipped": 0, "manifest_rows": 0}
    for split in splits:
        src_manifest = cache_dir / f"manifests/dynamic_{split}.jsonl"
        if not src_manifest.is_file():
            raise FileNotFoundError(f"Missing merged dynamic manifest: {src_manifest}")
        src_rows = [json.loads(ln) for ln in src_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        dyn_rows = [r for r in src_rows if r.get("tool") == "dynamic"]
        if max_videos is not None and split == "train":
            # Deterministically keep first max_videos patients to preserve patient grouping
            seen_p = []
            seen_set = set()
            for r in dyn_rows:
                pk = r["patient_key"]
                if pk not in seen_set:
                    seen_set.add(pk)
                    seen_p.append(pk)
            keep_p = set(seen_p[:max_videos])
            dyn_rows = [r for r in dyn_rows if r["patient_key"] in keep_p]
        out_rows = []
        for r in dyn_rows:
            ck = r["clip_keys"][0]
            fr_path = cache_dir / "frames" / f"{ck}.npz"
            map_path = cache_dir / f"maps/{tool_tag}" / f"{ck}.npz"
            if not fr_path.is_file():
                continue
            if map_path.is_file() and map_path.stat().st_size > 0:
                counts["clips_skipped"] += 1
            else:
                fr = load_frames_npz(fr_path)["frames_u8"].astype(np.float32)  # (16, 112, 112, 3)
                # Interpolate 16 -> 32 frames along temporal axis to feed R(2+1)D-18 cleanly
                idx32 = np.linspace(0, 15, 32).round().astype(int)
                fr32 = fr[idx32]
                mean_v = fr32.mean((0, 1, 2))
                std_v = np.maximum(fr32.std((0, 1, 2)), 1.0)
                x_dyn = torch.from_numpy(((fr32 - mean_v) / std_v).transpose(3, 0, 1, 2).copy()).unsqueeze(0).to(dev)
                res = dyn_ext.extract(x_dyn, algo=algo)
                save_maps_npz(map_path, res)
                counts["clips_written"] += 1
            nr = dict(r)
            nr["sample_id"] = f"{tool_tag}_{ck}_EF"
            nr["track"] = tool_tag
            nr["tool"] = tool_tag
            out_rows.append(nr)
        write_manifest_jsonl(cache_dir / f"manifests/{tool_tag}_{split}.jsonl", out_rows)
        counts["manifest_rows"] += len(out_rows)
    return counts


def build_phase_seg_cache(
    cfg: dict,
    cache_dir: Path,
    splits: tuple[str, ...] = ("train", "val"),
    *,
    device: str = "cuda",
) -> dict:
    """Extract GT-free EchoNet-Dynamic DeepLabV3 16-frame LV segmentation masks & ED/ES phase curve
    onto `maps/phase_seg/<clip_key>.npz` for the `I5_proto_phase_seg` A4C ablation."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    echo_models = EchoModels(cfg)
    seg_model = echo_models.dynamic_model("mask").eval().to(dev)
    clip_keys = []
    seen = set()
    for split in splits:
        p = cache_dir / f"manifests/dynamic_{split}.jsonl"
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for ck in r.get("clip_keys", []):
                if ck not in seen:
                    seen.add(ck)
                    clip_keys.append(ck)
    counts = {"clips_written": 0, "clips_skipped": 0, "total_clips": len(clip_keys)}
    mean_t = torch.tensor([32.75, 32.75, 32.75], device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor([50.0, 50.0, 50.0], device=dev).view(1, 3, 1, 1)
    for ck in clip_keys:
        out_p = cache_dir / "maps/phase_seg" / f"{ck}.npz"
        fr_p = cache_dir / "frames" / f"{ck}.npz"
        if out_p.is_file() and out_p.stat().st_size > 0:
            counts["clips_skipped"] += 1
            continue
        if not fr_p.is_file():
            continue
        fr = load_frames_npz(fr_p)["frames_u8"].astype(np.float32)  # (16, 112, 112, 3)
        x = torch.from_numpy(fr.transpose(0, 3, 1, 2).copy()).to(dev)
        x = (x - mean_t) / std_t
        with torch.inference_mode():
            logits = seg_model(x)["out"]  # (16, 1, 112, 112)
            probs = torch.sigmoid(logits)
            mask_14 = F.interpolate(probs, size=(14, 14), mode="bilinear", align_corners=False)[:, 0]  # (16, 14, 14)
            areas = (probs[:, 0] > 0.5).float().mean(dim=(1, 2)).cpu().numpy().astype(np.float32)  # (16,)
        # Smooth cyclic phase signal: +1 at predicted ED (max LV area), -1 at predicted ES (min LV area)
        a_min, a_max = float(areas.min()), float(areas.max())
        if a_max - a_min > 1e-5:
            ed_es_sig = (2.0 * (areas - a_min) / (a_max - a_min) - 1.0).astype(np.float32)
        else:
            ed_es_sig = np.zeros((16,), dtype=np.float32)
        lv_u8 = np.clip(np.rint(mask_14.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        _atomic_savez(out_p, lv_mask_u8=lv_u8, lv_area_curve=areas, ed_es_signal=ed_es_sig)
        counts["clips_written"] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description="VERGE Heatmap Pilot & Compressed Cache Builder")
    p.add_argument("--paths", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["pilot_overlays", "build_cache", "algo_cache", "phase_seg_cache"], required=True)
    p.add_argument("--track", choices=["dynamic", "mimic_panecho", "mimic_echoprime", "lvh"], default="dynamic")
    p.add_argument("--algo", choices=["layercam", "gradcam", "signed_grad_act", "input_grad"], default="gradcam")
    p.add_argument("--splits", default="train,val")
    p.add_argument("--allow-test", action="store_true", help="Explicitly unlock sealed test split (Day 4 only)")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--n-windows-train", type=int, default=2)
    p.add_argument("--n-windows-eval", type=int, default=1)
    p.add_argument("--max-videos-per-study", type=int, default=10)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--also-echoprime", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    cfg = load_paths(a.paths)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.mode == "pilot_overlays":
        run_pilot_overlays(cfg, out_dir, device=a.device)
        return

    splits = tuple(s.strip().lower() for s in a.splits.split(",") if s.strip())
    if "test" in splits and not a.allow_test:
        raise ValueError("Refusing to cache sealed test split without --allow-test (Day 4 only).")

    cache_dir = Path(a.cache_dir) if a.cache_dir else default_cache_dir(cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if a.mode == "algo_cache":
        stats = build_algo_ablation_cache(
            cfg, cache_dir, a.algo, splits, max_videos=a.max_items, device=a.device
        )
    elif a.mode == "phase_seg_cache":
        stats = build_phase_seg_cache(cfg, cache_dir, splits, device=a.device)
    elif a.track == "dynamic":
        stats = build_cache_dynamic(
            cfg, cache_dir, splits,
            n_windows_train=a.n_windows_train,
            n_windows_eval=a.n_windows_eval,
            also_panecho=True,
            also_echoprime=a.also_echoprime,
            max_videos=a.max_items,
            shard_idx=a.shard_idx,
            num_shards=a.num_shards,
            device=a.device,
        )
    elif a.track == "lvh":
        stats = build_cache_lvh(
            cfg, cache_dir, splits,
            max_videos=a.max_items,
            shard_idx=a.shard_idx,
            num_shards=a.num_shards,
            device=a.device,
        )
    elif a.track in ("mimic_panecho", "mimic_echoprime"):
        tool = "panecho" if a.track == "mimic_panecho" else "echoprime"
        stats = build_cache_mimic(
            cfg, cache_dir, tool, splits,
            max_videos_per_study=a.max_videos_per_study,
            n_windows_train=min(a.n_windows_train, 2),
            n_windows_eval=a.n_windows_eval,
            max_studies=a.max_items,
            shard_idx=a.shard_idx,
            num_shards=a.num_shards,
            device=a.device,
        )
    else:
        raise ValueError(f"Unsupported track: {a.track}")

    write_json(
        out_dir / "metrics.json",
        {
            "mode": "build_cache",
            "track": a.track,
            "splits": list(splits),
            "cache_dir": str(cache_dir),
            "shard": [a.shard_idx, a.num_shards],
            "wall_seconds": float(time.perf_counter() - t0),
            **stats,
        },
    )


if __name__ == "__main__":
    main()
