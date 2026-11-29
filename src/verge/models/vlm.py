"""Layer 3 — VLM & Video-LLM Heatmap Correction Pipeline.

Provides:
1. Visual Prompt Renderer (`render_overlay_grid`, `render_proto_diff_pair`,
   `render_multi_frame_video`, `render_visual_prompt`) converting VERGE's
   compressed 3-level heatmap cache (`frames_u8`, `pixel_maps_u8`,
   `frame_weights`, optional `proto_diff_map`, optional `view_probs`) into
   crisp PIL images with zero matplotlib dependency.
2. Structured Prompt Builder (`build_vlm_prompt`, `format_target_json`) and
   Rock-Solid JSON/Regex Output Parser (`parse_vlm_output`) with strict
   finiteness, probability, and physiological range guards.
3. Unified 4-Model Loader & PEFT LoRA Wrapper (`UnifiedVLMCorrector`)
   supporting all 4 local models cleanly in `transformers 4.57.1`
   without requiring `qwen_vl_utils` or `einops`:
   - `qwen3_vl_8b` (`Qwen3-VL-8B-Instruct`)
   - `qwen3_vl_32b_fp8` (`Qwen3-VL-32B-Instruct-FP8`)
   - `medgemma_4b` (`medgemma-1.5-4b-it`)
   - `llava_video_7b` (`LLaVA-Video-7B-Qwen2` via pure-transformers
     `LlavaVideoQwenWrapper` loading all 765 local safetensors weights!)
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..harness.hook import HEAD_SPECS

# ---------------------------------------------------------------------------
# Model Registry (Configurable via paths.yaml / CLI; configurable local model locations)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VLMModelSpec:
    key: str
    family: str  # "qwen3_vl" | "medgemma" | "llava_video"
    default_rel_or_abs: str
    native_video: bool
    lora_supported: bool
    default_dtype: str = "bfloat16"


VLM_REGISTRY: dict[str, VLMModelSpec] = {
    "qwen3_vl_8b": VLMModelSpec(
        key="qwen3_vl_8b",
        family="qwen3_vl",
        default_rel_or_abs="vlm/Qwen3-VL-8B-Instruct",  # resolved via paths.yaml vlm_models / vlm_root / pretrained_root
        native_video=True,
        lora_supported=True,
    ),
    "qwen3_vl_32b_fp8": VLMModelSpec(
        key="qwen3_vl_32b_fp8",
        family="qwen3_vl",
        default_rel_or_abs="vlm/Qwen3-VL-32B-Instruct-FP8",
        native_video=True,
        lora_supported=False,  # Native FP8 block-quantized weights: zero-shot upper bound
    ),
    "medgemma_4b": VLMModelSpec(
        key="medgemma_4b",
        family="medgemma",
        default_rel_or_abs="vlm/medgemma-1.5-4b-it",  # relative to pretrained_root
        native_video=False,  # Gemma3Processor drops {"type":"video"}; uses 8x {"type":"image"}
        lora_supported=True,
    ),
    "llava_video_7b": VLMModelSpec(
        key="llava_video_7b",
        family="llava_video",
        default_rel_or_abs="vlm/LLaVA-Video-7B-Qwen2",
        native_video=True,
        lora_supported=True,
    ),
}

VISUAL_MODES: tuple[str, ...] = ("overlay_grid", "proto_diff_pair", "multi_frame_video")


def resolve_vlm_path(
    vlm_key: str,
    *,
    paths_cfg: dict[str, Any] | None = None,
    override_path: str | Path | None = None,
) -> Path:
    """Resolve local VLM weight path strictly from CLI override or paths.yaml (no hardcoded machine paths)."""
    if vlm_key not in VLM_REGISTRY:
        raise ValueError(f"Unknown VLM '{vlm_key}'. Expected one of {sorted(VLM_REGISTRY)}")
    if override_path is not None:
        return Path(override_path)
    cfg = paths_cfg or {}
    vlm_map = cfg.get("vlm_models") or {}
    if vlm_key in vlm_map and vlm_map[vlm_key]:
        return Path(vlm_map[vlm_key])
    spec = VLM_REGISTRY[vlm_key]
    cand = Path(spec.default_rel_or_abs)
    if cand.is_absolute():
        return cand
    vlm_root = cfg.get("vlm_root")
    if vlm_root and spec.default_rel_or_abs.startswith(".."):
        return Path(vlm_root) / cand.name
    pretrained = cfg.get("pretrained_root")
    if pretrained:
        return (Path(pretrained) / cand).resolve()
    return cand


# ---------------------------------------------------------------------------
# Visual Prompt Renderer (Pure NumPy + PIL, Zero Matplotlib)
# ---------------------------------------------------------------------------
def _to_rgb_u8(frames: np.ndarray) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T, H, W, 3), got {arr.shape}")
    if arr.dtype != np.uint8:
        maxv = float(np.nanmax(arr)) if arr.size else 1.0
        scale = 255.0 if maxv <= 1.5 else 1.0
        arr = np.clip(np.nan_to_num(arr, nan=0.0) * scale, 0.0, 255.0).astype(np.uint8)
    return arr


def _to_heat_f32(pixel_maps: np.ndarray) -> np.ndarray:
    arr = np.asarray(pixel_maps, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if arr.ndim == 2:
        arr = arr[None, ...]
    maxv = float(arr.max()) if arr.size else 0.0
    if maxv > 1.5:
        arr = arr / 255.0
    elif maxv > 0.0 and maxv < 1.0:
        arr = arr / maxv
    return np.clip(arr, 0.0, 1.0)


def _to_weights_f32(weights: np.ndarray | list[float] | None, t_len: int) -> np.ndarray:
    if weights is None:
        return np.full(t_len, 1.0 / max(1, t_len), dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32).reshape(-1)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    if len(w) != t_len:
        x_old = np.linspace(0.0, 1.0, max(1, len(w)))
        x_new = np.linspace(0.0, 1.0, t_len)
        w = np.interp(x_new, x_old, w).astype(np.float32)
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    return (w / s) if s > 1e-8 else np.full(t_len, 1.0 / max(1, t_len), dtype=np.float32)


def _resize_map(m: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(m.astype(np.float32))
    return np.asarray(im.resize((size, size), resample=Image.BILINEAR), dtype=np.float32)


def _resize_rgb(frame_u8: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(frame_u8)
    return np.asarray(im.resize((size, size), resample=Image.BILINEAR), dtype=np.uint8)


def _perceptual_heat_rgb(heat: np.ndarray) -> np.ndarray:
    """Fast inferno/hot-inspired RGB colormap for heat in [0, 1]."""
    h = np.clip(heat, 0.0, 1.0)
    r = np.clip(np.where(h < 0.35, h / 0.35 * 180.0, 180.0 + (h - 0.35) / 0.65 * 75.0), 0.0, 255.0)
    g = np.clip(np.where(h < 0.30, 0.0, np.where(h < 0.75, (h - 0.30) / 0.45 * 210.0, 210.0 + (h - 0.75) / 0.25 * 45.0)), 0.0, 255.0)
    b = np.clip(np.where(h < 0.25, h / 0.25 * 140.0, np.where(h < 0.55, (0.55 - h) / 0.30 * 140.0, (h - 0.55) / 0.45 * 90.0)), 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _overlay_frame(frame_u8: np.ndarray, heat_2d: np.ndarray, size: int, alpha_max: float = 0.58) -> np.ndarray:
    base = _resize_rgb(frame_u8, size).astype(np.float32)
    h = np.clip(_resize_map(heat_2d, size), 0.0, 1.0)
    cmap = _perceptual_heat_rgb(h)
    alpha = (alpha_max * np.power(h, 0.85))[..., None]
    blended = base * (1.0 - alpha) + cmap * alpha
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _proto_residual_tile(frame_u8: np.ndarray, diff_2d: np.ndarray, size: int) -> np.ndarray:
    """Render diverging Red (excess attention) / Blue (missing attention) over dimmed echo anatomy."""
    rgb = _resize_rgb(frame_u8, size).astype(np.float32)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 0.55
    base = np.stack([gray, gray, gray], axis=-1)

    d = np.clip(_resize_map(diff_2d, size), -1.0, 1.0)
    pos = np.clip(d, 0.0, 1.0)
    neg = np.clip(-d, 0.0, 1.0)
    mag = np.maximum(pos, neg)
    # Suppress tiny noise (<0.05) so meaningful excess/missing regions pop visually
    alpha = np.clip((mag - 0.04) / 0.96, 0.0, 1.0) * 0.82

    red_layer = np.zeros_like(base)
    red_layer[..., 0] = 255.0
    red_layer[..., 1] = 45.0
    red_layer[..., 2] = 35.0

    blue_layer = np.zeros_like(base)
    blue_layer[..., 0] = 35.0
    blue_layer[..., 1] = 120.0
    blue_layer[..., 2] = 255.0

    color = np.where((d >= 0.0)[..., None], red_layer, blue_layer)
    out = base * (1.0 - alpha[..., None]) + color * alpha[..., None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _sample_keyframe_indices(t_len: int, n_frames: int = 8) -> np.ndarray:
    if t_len <= 0:
        raise ValueError("Empty video sequence")
    return np.linspace(0, t_len - 1, n_frames).round().astype(int)


def _draw_temporal_and_view_bars(
    canvas: Image.Image,
    *,
    y_start: int,
    frame_weights: np.ndarray,
    selected_indices: np.ndarray,
    view_probs: dict[str, float] | list[float] | None = None,
    header_text: str = "",
) -> None:
    draw = ImageDraw.Draw(canvas)
    w_tot, _ = canvas.size
    pad = 12

    # --- Strip 1: Temporal Attention Bar ---
    t_len = len(frame_weights)
    peak_idx = int(np.argmax(frame_weights))
    draw.text((pad, y_start + 2), f"Temporal Attention (T={t_len}, peak=F{peak_idx:02d} w={frame_weights[peak_idx]:.2f}) {header_text}".strip(), fill=(235, 235, 235))
    bar_top = y_start + 18
    bar_h = 34
    bar_w = w_tot - 2 * pad
    draw.rectangle([pad, bar_top, pad + bar_w, bar_top + bar_h], fill=(24, 28, 36), outline=(80, 90, 105))
    w_max = max(float(frame_weights.max()), 1e-6)
    sel_set = set(int(i) for i in selected_indices.tolist())
    slot_w = bar_w / max(1, t_len)
    for t in range(t_len):
        frac = float(frame_weights[t]) / w_max
        bh = max(2, int(round(frac * (bar_h - 4))))
        x0 = int(pad + t * slot_w + 1)
        x1 = max(x0 + 2, int(pad + (t + 1) * slot_w - 1))
        y1 = bar_top + bar_h - 2
        y0 = y1 - bh
        if t == peak_idx:
            color = (255, 85, 65)
        elif t in sel_set:
            color = (250, 200, 55)
        else:
            color = (95, 145, 195)
        draw.rectangle([x0, y0, x1, y1], fill=color)

    # --- Strip 2: Video-Level View / Weight Bar ---
    v_y = bar_top + bar_h + 8
    v_bar_top = v_y + 16
    v_bar_h = 18
    if isinstance(view_probs, dict) and view_probs:
        items = sorted(((str(k), max(0.0, float(v))) for k, v in view_probs.items()), key=lambda kv: -kv[1])[:5]
        s = sum(v for _, v in items) or 1.0
        items = [(k, v / s) for k, v in items]
        summary = " | ".join(f"{k}:{v:.2f}" for k, v in items[:4])
        draw.text((pad, v_y), f"Video/View Focus: {summary}", fill=(220, 235, 250))
        draw.rectangle([pad, v_bar_top, pad + bar_w, v_bar_top + v_bar_h], fill=(24, 28, 36), outline=(80, 90, 105))
        palette = [(65, 175, 255), (80, 215, 145), (250, 190, 65), (235, 100, 125), (165, 130, 245)]
        cur_x = float(pad)
        for idx, (_, frac) in enumerate(items):
            seg_w = frac * bar_w
            x1 = min(pad + bar_w, int(round(cur_x + seg_w)))
            if x1 > int(round(cur_x)):
                draw.rectangle([int(round(cur_x)), v_bar_top + 1, x1, v_bar_top + v_bar_h - 1], fill=palette[idx % len(palette)])
            cur_x += seg_w
    elif isinstance(view_probs, (list, tuple, np.ndarray)) and len(view_probs) > 0:
        arr = _to_weights_f32(view_probs, len(view_probs))
        top_v = int(np.argmax(arr))
        draw.text((pad, v_y), f"Video MIL Weights (N={len(arr)}, top=V{top_v}:{arr[top_v]:.2f})", fill=(220, 235, 250))
        draw.rectangle([pad, v_bar_top, pad + bar_w, v_bar_top + v_bar_h], fill=(24, 28, 36), outline=(80, 90, 105))
        sw = bar_w / len(arr)
        vmax = max(float(arr.max()), 1e-6)
        for i, val in enumerate(arr):
            bh = max(2, int(round((float(val) / vmax) * (v_bar_h - 2))))
            x0 = int(pad + i * sw + 1)
            x1 = max(x0 + 2, int(pad + (i + 1) * sw - 1))
            draw.rectangle([x0, v_bar_top + v_bar_h - 1 - bh, x1, v_bar_top + v_bar_h - 1], fill=(75, 185, 245))
    else:
        ent = float(-(frame_weights * np.log(frame_weights + 1e-8)).sum() / max(math.log(max(t_len, 2)), 1e-6))
        draw.text((pad, v_y), f"Video Scope: single-clip | temporal_entropy={ent:.2f}", fill=(200, 210, 225))
        draw.rectangle([pad, v_bar_top, pad + bar_w, v_bar_top + v_bar_h], fill=(24, 28, 36), outline=(80, 90, 105))
        fill_w = int(round(max(0.0, min(1.0, 1.0 - ent)) * bar_w))
        draw.rectangle([pad + 1, v_bar_top + 1, pad + max(2, fill_w), v_bar_top + v_bar_h - 1], fill=(75, 185, 150))


def _resolve_proto_diff(
    pixel_maps_f32: np.ndarray,
    proto_diff_map: np.ndarray | None = None,
    prototype_map: np.ndarray | None = None,
) -> np.ndarray:
    if proto_diff_map is not None:
        arr = np.asarray(proto_diff_map, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        if arr.ndim == 2:
            arr = np.broadcast_to(arr[None, ...], pixel_maps_f32.shape).copy()
        max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
        if max_abs > 1.5:
            arr = arr / max_abs
        return np.clip(arr, -1.0, 1.0)
    if prototype_map is not None:
        proto = _to_heat_f32(np.asarray(prototype_map))
        if proto.shape[0] == 1 and pixel_maps_f32.shape[0] > 1:
            proto = np.broadcast_to(proto, pixel_maps_f32.shape)
        return np.clip(pixel_maps_f32 - proto, -1.0, 1.0)
    # Fallback self-centered deviation when prototype is absent
    mean_map = pixel_maps_f32.mean(axis=0, keepdims=True)
    return np.clip((pixel_maps_f32 - mean_map) * 2.0, -1.0, 1.0)


def render_overlay_grid(
    frames_u8: np.ndarray,
    pixel_maps_u8: np.ndarray,
    frame_weights: np.ndarray | list[float] | None = None,
    *,
    view_probs: dict[str, float] | list[float] | None = None,
    tile_size: int = 168,
    gap: int = 4,
    header_text: str = "",
) -> Image.Image:
    """Render 2x4 contact sheet (8 key overlaid frames + bottom temporal & video/view bars)."""
    frames = _to_rgb_u8(frames_u8)
    hmaps = _to_heat_f32(pixel_maps_u8)
    t_len = frames.shape[0]
    weights = _to_weights_f32(frame_weights, t_len)
    indices = _sample_keyframe_indices(t_len, 8)

    cols, rows = 4, 2
    grid_w = cols * tile_size + (cols + 1) * gap
    grid_h = rows * tile_size + (rows + 1) * gap
    footer_h = 104
    canvas = Image.new("RGB", (grid_w, grid_h + footer_h), color=(12, 14, 18))
    draw = ImageDraw.Draw(canvas)

    for pos, idx in enumerate(indices):
        r, c = divmod(pos, cols)
        x0 = gap + c * (tile_size + gap)
        y0 = gap + r * (tile_size + gap)
        tile = _overlay_frame(frames[idx], hmaps[min(idx, len(hmaps) - 1)], tile_size)
        canvas.paste(Image.fromarray(tile), (x0, y0))
        draw.rectangle([x0 + 2, y0 + 2, x0 + 92, y0 + 17], fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 4), f"F{idx:02d} w={weights[idx]:.2f}", fill=(255, 235, 120))

    _draw_temporal_and_view_bars(
        canvas,
        y_start=grid_h + 2,
        frame_weights=weights,
        selected_indices=indices,
        view_probs=view_probs,
        header_text=header_text,
    )
    return canvas


def render_proto_diff_pair(
    frames_u8: np.ndarray,
    pixel_maps_u8: np.ndarray,
    frame_weights: np.ndarray | list[float] | None = None,
    *,
    proto_diff_map: np.ndarray | None = None,
    prototype_map: np.ndarray | None = None,
    view_probs: dict[str, float] | list[float] | None = None,
    tile_size: int = 168,
    gap: int = 4,
) -> list[Image.Image]:
    """Render 2-image visual prompt: [Image 1 = overlay_grid, Image 2 = prototype_residual_grid]."""
    img1 = render_overlay_grid(
        frames_u8,
        pixel_maps_u8,
        frame_weights,
        view_probs=view_probs,
        tile_size=tile_size,
        gap=gap,
    )
    frames = _to_rgb_u8(frames_u8)
    hmaps = _to_heat_f32(pixel_maps_u8)
    diff = _resolve_proto_diff(hmaps, proto_diff_map=proto_diff_map, prototype_map=prototype_map)
    t_len = frames.shape[0]
    indices = _sample_keyframe_indices(t_len, 8)

    cols, rows = 4, 2
    grid_w = cols * tile_size + (cols + 1) * gap
    grid_h = rows * tile_size + (rows + 1) * gap
    footer_h = 68
    img2 = Image.new("RGB", (grid_w, grid_h + footer_h), color=(12, 14, 18))
    draw = ImageDraw.Draw(img2)

    for pos, idx in enumerate(indices):
        r, c = divmod(pos, cols)
        x0 = gap + c * (tile_size + gap)
        y0 = gap + r * (tile_size + gap)
        d2 = diff[min(idx, len(diff) - 1)]
        tile = _proto_residual_tile(frames[idx], d2, tile_size)
        img2.paste(Image.fromarray(tile), (x0, y0))
        pos_mean = float(np.maximum(d2, 0.0).mean())
        neg_mean = float(np.maximum(-d2, 0.0).mean())
        draw.rectangle([x0 + 2, y0 + 2, x0 + 116, y0 + 17], fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 4), f"F{idx:02d} +{pos_mean:.2f}/-{neg_mean:.2f}", fill=(240, 240, 240))

    # Diverging Blue <-> Red Legend Bar
    pad = 12
    ly = grid_h + 6
    g_pos = float(np.maximum(diff, 0.0).mean())
    g_neg = float(np.maximum(-diff, 0.0).mean())
    draw.text(
        (pad, ly),
        f"Prototype Residual (Blue=Missing vs Normal [-{g_neg:.2f}] | Red=Excess vs Normal [+{g_pos:.2f}])",
        fill=(235, 235, 235),
    )
    bar_y0, bar_y1 = ly + 18, ly + 36
    bar_w = grid_w - 2 * pad
    for x in range(bar_w):
        t = (x / max(1, bar_w - 1)) * 2.0 - 1.0  # -1 .. +1
        if t < 0:
            s = -t
            col = (int(45 * (1 - s) + 35 * s), int(45 * (1 - s) + 120 * s), int(45 * (1 - s) + 255 * s))
        else:
            s = t
            col = (int(45 * (1 - s) + 255 * s), int(45 * (1 - s) + 45 * s), int(45 * (1 - s) + 35 * s))
        draw.line([(pad + x, bar_y0), (pad + x, bar_y1)], fill=col)
    draw.rectangle([pad, bar_y0, pad + bar_w, bar_y1], outline=(120, 130, 145))
    draw.text((pad, bar_y1 + 3), "-1.0 Missing", fill=(120, 175, 255))
    draw.text((pad + bar_w // 2 - 28, bar_y1 + 3), "0.0 Normal", fill=(210, 210, 210))
    draw.text((pad + bar_w - 72, bar_y1 + 3), "+1.0 Excess", fill=(255, 120, 110))
    return [img1, img2]


def render_multi_frame_video(
    frames_u8: np.ndarray,
    pixel_maps_u8: np.ndarray,
    frame_weights: np.ndarray | list[float] | None = None,
    *,
    num_frames: int = 8,
    frame_size: int = 224,
) -> list[Image.Image]:
    """Render 8 full-frame `224x224` overlaid PIL RGB frames for native multi-frame / Video-LLM input."""
    frames = _to_rgb_u8(frames_u8)
    hmaps = _to_heat_f32(pixel_maps_u8)
    t_len = frames.shape[0]
    weights = _to_weights_f32(frame_weights, t_len)
    indices = _sample_keyframe_indices(t_len, num_frames)
    w_max = max(float(weights.max()), 1e-6)

    out_frames: list[Image.Image] = []
    for k, idx in enumerate(indices):
        tile = _overlay_frame(frames[idx], hmaps[min(idx, len(hmaps) - 1)], frame_size)
        im = Image.fromarray(tile)
        draw = ImageDraw.Draw(im)
        draw.rectangle([4, 4, 118, 19], fill=(0, 0, 0))
        draw.text((7, 6), f"T{k+1}/{num_frames} F{idx:02d} w={weights[idx]:.2f}", fill=(255, 235, 120))
        # Subtle bottom temporal weight bar
        frac = float(weights[idx]) / w_max
        bar_w = int(round(frac * (frame_size - 8)))
        draw.rectangle([4, frame_size - 8, frame_size - 4, frame_size - 3], fill=(20, 24, 30))
        draw.rectangle([4, frame_size - 8, 4 + max(2, bar_w), frame_size - 3], fill=(255, 195, 50))
        out_frames.append(im)
    return out_frames


def render_visual_prompt(sample: dict[str, Any], visual_mode: str = "overlay_grid") -> list[Image.Image]:
    """Unified visual prompt dispatcher supporting `overlay_grid`, `proto_diff_pair`, `multi_frame_video`."""
    if visual_mode not in VISUAL_MODES:
        raise ValueError(f"Unknown visual_mode '{visual_mode}'. Expected one of {VISUAL_MODES}")
    frames_u8 = sample["frames_u8"]
    pixel_maps_u8 = sample["pixel_maps_u8"]
    frame_weights = sample.get("frame_weights")
    view_probs = sample.get("view_probs") or sample.get("video_weights")
    if visual_mode == "overlay_grid":
        return [render_overlay_grid(frames_u8, pixel_maps_u8, frame_weights, view_probs=view_probs)]
    if visual_mode == "proto_diff_pair":
        return render_proto_diff_pair(
            frames_u8,
            pixel_maps_u8,
            frame_weights,
            proto_diff_map=sample.get("proto_diff_map"),
            prototype_map=sample.get("prototype_map"),
            view_probs=view_probs,
        )
    return render_multi_frame_video(frames_u8, pixel_maps_u8, frame_weights, num_frames=8, frame_size=224)


# ---------------------------------------------------------------------------
# Structured Prompt Builder & Rock-Solid Output Parser
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_VLM = (
    "You are an expert echocardiography AI error-auditor and calibration model. "
    "You inspect a frozen echocardiography expert tool's inference attribution heatmaps "
    "(spatial pixel focus, cardiac-phase temporal weights, and video/view weights) to "
    "predict the tool's measurement/classification error, output a corrected value or "
    "probability, and estimate error risk. Always respond with ONLY a single valid JSON "
    "object matching the requested schema—no markdown prose outside the JSON."
)


def _compute_heatmap_summary(sample: dict[str, Any]) -> str:
    parts: list[str] = []
    fw = sample.get("frame_weights")
    if fw is not None and len(fw) > 0:
        w = _to_weights_f32(fw, len(fw))
        pk = int(np.argmax(w))
        ent = float(-(w * np.log(w + 1e-8)).sum() / max(math.log(max(len(w), 2)), 1e-6))
        parts.append(f"peak_frame=F{pk:02d} (w={w[pk]:.2f}), temporal_entropy={ent:.2f}")
    pm = sample.get("pixel_maps_u8")
    if pm is not None:
        h = _to_heat_f32(pm)
        flat = h.reshape(h.shape[0], -1)
        p = flat / np.maximum(flat.sum(axis=-1, keepdims=True), 1e-8)
        sp_ent = float((-(p * np.log(p + 1e-8)).sum(axis=-1) / math.log(max(flat.shape[-1], 2))).mean())
        parts.append(f"spatial_entropy={sp_ent:.2f}")
    pd = sample.get("proto_diff_map")
    if pd is not None:
        arr = np.asarray(pd, dtype=np.float32)
        parts.append(f"proto_excess={float(np.maximum(arr, 0.0).mean()):+.2f}, proto_missing={float(np.maximum(-arr, 0.0).mean()):.2f}")
    return "; ".join(parts)


def build_vlm_prompt(sample: dict[str, Any], visual_mode: str = "overlay_grid") -> tuple[str, str]:
    """Construct `(system_prompt, user_prompt)` for regression, binary, or multiclass correction."""
    model_name = str(sample.get("model") or sample.get("source_model") or "panecho")
    head = str(sample.get("native_head") or sample.get("head") or sample.get("task") or "EF")
    spec = HEAD_SPECS.get(head, {})
    task_type = str(sample.get("task_type") or spec.get("type") or "regression")
    if task_type == "spatial_regression":
        task_type = "regression"
    unit = sample.get("unit") or spec.get("unit") or ""
    raw_val = sample.get("raw_value")
    class_names = sample.get("class_names") or spec.get("classes")

    visual_desc = {
        "overlay_grid": (
            "Image 1 is a 2x4 contact sheet of 8 cardiac-cycle ultrasound frames overlaid with the "
            "frozen tool's spatial pixel attention heatmap (bright yellow/red = high focus), plus "
            "bottom bars for temporal frame weights and video/view weights."
        ),
        "proto_diff_pair": (
            "Image 1 is a 2x4 contact sheet of 8 ultrasound frames with spatial attention overlay and "
            "temporal/view bars. Image 2 is the Task Prototype Residual Map showing how this patient's "
            "attention deviates from the low-error task prototype (RED = excess off-target attention, "
            "BLUE = missing expected anatomical attention)."
        ),
        "multi_frame_video": (
            "You are given 8 sequential 224x224 echocardiography frames spanning the cardiac cycle, "
            "each overlaid with the frozen tool's spatial attention heatmap and bottom temporal weight bar."
        ),
    }[visual_mode]

    h_summary = _compute_heatmap_summary(sample)
    lines = [
        f"Tool: {model_name} | Target Head: {head} | Task Type: {task_type}" + (f" ({unit})" if unit else ""),
        f"Visual Input: {visual_desc}",
    ]
    if h_summary:
        lines.append(f"Heatmap Telemetry (GT-free): {h_summary}")

    if task_type == "regression":
        lines.append(f"Raw Tool Prediction: {float(raw_val):.3f} {unit}".strip())
        lines.append(
            "Task: Estimate the tool's signed error (predicted_error = raw_prediction - true_value), "
            "the corrected measurement (corrected_value_or_prob = raw_prediction - predicted_error), "
            "and error_risk in [0, 1] (higher = more likely large error)."
        )
        schema_hint = (
            '{"predicted_error": <float>, "corrected_value_or_prob": <float>, '
            '"predicted_class": null, "error_risk": <float 0..1>, "visual_diagnosis": "<1-sentence cue>"}'
        )
    elif task_type == "binary":
        lines.append(f"Raw Tool Positive Probability: {float(raw_val):.4f}")
        lines.append(
            "Task: Calibrate/correct the positive probability (corrected_value_or_prob in [0, 1]), "
            "set predicted_error = raw_prob - corrected_prob, set predicted_class to 'positive' or 'negative', "
            "and estimate error_risk in [0, 1]."
        )
        schema_hint = (
            '{"predicted_error": <float>, "corrected_value_or_prob": <float 0..1>, '
            '"predicted_class": "positive"|"negative", "error_risk": <float 0..1>, "visual_diagnosis": "<1-sentence cue>"}'
        )
    else:
        cls_list = list(class_names or ["Mild", "Moderate|Severe", "Normal"])
        raw_probs = sample.get("raw_probs")
        lines.append(f"Classes: {cls_list}")
        if raw_probs is not None:
            lines.append(f"Raw Tool Class Probabilities: {raw_probs}")
        elif raw_val is not None:
            lines.append(f"Raw Tool Abnormal Probability: {float(raw_val):.4f}")
        lines.append(
            "Task: Predict the corrected abnormal probability (corrected_value_or_prob in [0, 1]), "
            "the most likely class (predicted_class from Classes), optional class_probs map summing to 1.0, "
            "and error_risk in [0, 1]."
        )
        schema_hint = (
            '{"predicted_error": <float>, "corrected_value_or_prob": <float 0..1>, '
            '"predicted_class": "<class from Classes>", "class_probs": {"<class>": <prob>}, '
            '"error_risk": <float 0..1>, "visual_diagnosis": "<1-sentence cue>"}'
        )

    lines.append(f"Return ONLY valid JSON matching: {schema_hint}")
    return SYSTEM_PROMPT_VLM, "\n".join(lines)


def format_target_json(sample: dict[str, Any]) -> str:
    """Build deterministic supervised target JSON for LoRA-SFT (Train split ONLY!)."""
    head = str(sample.get("native_head") or sample.get("head") or "EF")
    spec = HEAD_SPECS.get(head, {})
    task_type = str(sample.get("task_type") or spec.get("type") or "regression")
    if task_type == "spatial_regression":
        task_type = "regression"

    raw_val = float(sample["raw_value"])
    y_true = sample["y_true"]
    diag = str(sample.get("visual_diagnosis") or "Attention distribution evaluated against task anatomy.")

    if task_type == "regression":
        yt = float(y_true)
        err = raw_val - yt
        scale = float(spec.get("min_adjust", 1.0)) * 8.0
        risk = min(1.0, abs(err) / max(scale, 1e-6))
        payload = {
            "predicted_error": round(err, 3),
            "corrected_value_or_prob": round(yt, 3),
            "predicted_class": None,
            "error_risk": round(risk, 3),
            "visual_diagnosis": diag,
        }
    elif task_type == "binary":
        yt = 1.0 if float(y_true) >= 0.5 else 0.0
        # Softened calibration target avoids extreme overconfidence during LoRA-SFT
        p_tgt = 0.92 if yt >= 0.5 else 0.08
        err = raw_val - p_tgt
        risk = min(1.0, abs(raw_val - yt))
        payload = {
            "predicted_error": round(err, 4),
            "corrected_value_or_prob": round(p_tgt, 4),
            "predicted_class": "positive" if yt >= 0.5 else "negative",
            "error_risk": round(risk, 3),
            "visual_diagnosis": diag,
        }
    else:
        classes = list(sample.get("class_names") or spec.get("classes") or ["Mild", "Moderate|Severe", "Normal"])
        norm_idx = next(
            (i for i, c in enumerate(classes) if c.strip().lower() in {"normal", "none", "absent"}),
            int(spec.get("normal_index", len(classes) - 1)),
        )
        if norm_idx < 0 or norm_idx >= len(classes):
            norm_idx = len(classes) - 1
        if isinstance(y_true, int) and 0 <= y_true < len(classes):
            cls_idx = y_true
        else:
            cls_idx = next((i for i, c in enumerate(classes) if c.lower() == str(y_true).lower()), norm_idx)
        probs = {c: round(0.90 if i == cls_idx else 0.10 / max(1, len(classes) - 1), 4) for i, c in enumerate(classes)}
        p_abn = round(1.0 - probs[classes[norm_idx]], 4)
        payload = {
            "predicted_error": round(raw_val - p_abn, 4),
            "corrected_value_or_prob": p_abn,
            "predicted_class": classes[cls_idx],
            "class_probs": probs,
            "error_risk": round(abs(raw_val - (0.0 if cls_idx == norm_idx else 1.0)), 3),
            "visual_diagnosis": diag,
        }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I):
        candidates.append(m.group(1))
    # Outermost balanced {...} scan
    start = cleaned.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(cleaned[start : i + 1])
                    break
        else:
            candidates.append(cleaned[start:] + "}")

    for cand in candidates:
        # Remove trailing commas and disallow NaN/Infinity tokens
        fixed = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            obj = json.loads(fixed, parse_constant=lambda _: float("nan"))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _finite_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _regex_extract_fields(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    out: dict[str, Any] = {}
    num_pat = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    for key, aliases in [
        ("predicted_error", r"(?:predicted_error|pred_error|error)"),
        ("corrected_value_or_prob", r"(?:corrected_value_or_prob|corrected_value|corrected_prob|corrected)"),
        ("error_risk", r"(?:error_risk|risk|uncertainty)"),
    ]:
        m = re.search(rf'["\']?{aliases}["\']?\s*[:=]\s*{num_pat}', cleaned, flags=re.I)
        if m:
            fv = _finite_float(m.group(1))
            if fv is not None:
                out[key] = fv
    m_cls = re.search(r'["\']?predicted_class["\']?\s*[:=]\s*["\']([^"\'\n,}]+)["\']', cleaned, flags=re.I)
    if m_cls:
        out["predicted_class"] = m_cls.group(1).strip()
    m_diag = re.search(r'["\']?visual_diagnosis["\']?\s*[:=]\s*["\']([^"\'\n}]+)["\']', cleaned, flags=re.I)
    if m_diag:
        out["visual_diagnosis"] = m_diag.group(1).strip()
    return out


def parse_vlm_output(
    raw_text: str,
    *,
    task_type: str = "regression",
    raw_prediction: float = 0.0,
    class_names: list[str] | None = None,
    value_bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Rock-solid JSON + regex parser with strict finiteness and clinical range guards."""
    raw_pred = float(raw_prediction) if math.isfinite(float(raw_prediction)) else 0.0
    parsed = _extract_json_dict(raw_text)
    parse_mode = "json"
    if parsed is None:
        parsed = _regex_extract_fields(raw_text)
        parse_mode = "regex" if parsed else "fallback"

    pred_err = _finite_float(parsed.get("predicted_error"))
    corr_val = _finite_float(
        parsed.get("corrected_value_or_prob")
        if parsed.get("corrected_value_or_prob") is not None
        else parsed.get("corrected_value", parsed.get("corrected_prob"))
    )
    risk = _finite_float(parsed.get("error_risk"))
    pred_cls = parsed.get("predicted_class")
    diag = str(parsed.get("visual_diagnosis") or "").strip()[:240]
    raw_cprobs = parsed.get("class_probs") or parsed.get("corrected_probs")

    has_signal = any(x is not None for x in (pred_err, corr_val, pred_cls, raw_cprobs))
    parse_ok = bool(has_signal and parse_mode in {"json", "regex"})

    # Reconcile predicted_error <-> corrected_value_or_prob
    if corr_val is None and pred_err is not None:
        corr_val = raw_pred - pred_err
    elif pred_err is None and corr_val is not None:
        pred_err = raw_pred - corr_val
    elif corr_val is None and pred_err is None:
        corr_val = raw_pred
        pred_err = 0.0

    # Strict range guards by task type
    norm_cprobs: dict[str, float] | None = None
    if task_type in {"regression", "spatial_regression"}:
        if value_bounds is not None:
            corr_val = max(float(value_bounds[0]), min(float(value_bounds[1]), corr_val))
        pred_err = raw_pred - corr_val
        pred_cls = None
    elif task_type == "binary":
        corr_val = max(0.0, min(1.0, corr_val))
        pred_err = raw_pred - corr_val
        if isinstance(pred_cls, str) and pred_cls.strip():
            low = pred_cls.strip().lower()
            pred_cls = "positive" if low in {"positive", "yes", "1", "true", "abnormal", "present"} else "negative"
        else:
            pred_cls = "positive" if corr_val >= 0.5 else "negative"
    else:
        corr_val = max(0.0, min(1.0, corr_val))
        pred_err = raw_pred - corr_val
        if isinstance(raw_cprobs, dict) and raw_cprobs:
            clean_p = {str(k): max(0.0, _finite_float(v) or 0.0) for k, v in raw_cprobs.items()}
            tot = sum(clean_p.values())
            if tot > 0:
                norm_cprobs = {k: round(v / tot, 4) for k, v in clean_p.items()}
        if class_names and isinstance(pred_cls, str) and pred_cls.strip():
            low = pred_cls.strip().lower()
            matched = next((c for c in class_names if c.lower() == low or low in c.lower()), None)
            pred_cls = matched or pred_cls.strip()
        elif norm_cprobs:
            pred_cls = max(norm_cprobs.items(), key=lambda kv: kv[1])[0]

    if risk is None:
        risk = min(1.0, abs(pred_err)) if task_type in {"binary", "multiclass"} else 0.5
    risk = max(0.0, min(1.0, risk))

    return {
        "predicted_error": round(float(pred_err), 4),
        "corrected_value_or_prob": round(float(corr_val), 4),
        "predicted_class": pred_cls,
        "class_probs": norm_cprobs,
        "error_risk": round(float(risk), 4),
        "visual_diagnosis": diag,
        "parse_ok": parse_ok,
        "parse_mode": parse_mode if parse_ok else "fallback",
    }


# ---------------------------------------------------------------------------
# Pure-Transformers LLaVA-Video-7B-Qwen2 Wrapper (Zero `einops`/`llava` deps!)
# ---------------------------------------------------------------------------
class LlavaVideoQwenWrapper:
    """Exact pure-PyTorch/transformers loader for local `LLaVA-Video-7B-Qwen2`.

    Matches `LLaVA-NeXT`'s `LlavaQwenForCausalLM` architecture (`SigLIP-SO400M`
    26 encoder layers -> `MLP2x-GELU` -> 2x2 bilinear spatial pooling for video
    -> `image_newline` per grid row -> `Qwen2-7B` language model), loading all
    765 tensors directly from local safetensors shards with ZERO `einops` or
    `llava` package requirement and native `peft` LoRA support!
    """

    def __init__(self, model_dir: Path, *, device: str = "cuda", dtype_name: str = "bfloat16"):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors import safe_open
        from transformers import (
            AutoTokenizer,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipImageProcessor,
            SiglipVisionConfig,
            SiglipVisionModel,
        )

        self.torch = torch
        self.F = F
        self.model_dir = Path(model_dir)
        self.dtype = getattr(torch, dtype_name)
        self.device = torch.device(device)

        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.image_token_id = int(raw_cfg.get("image_token_index", 151646))
        self.spatial_pool_mode = str(raw_cfg.get("mm_spatial_pool_mode", "bilinear"))
        self.spatial_pool_stride = int(raw_cfg.get("mm_spatial_pool_stride") or 2)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.image_processor = SiglipImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)

        # Build exact sub-modules matching the 765 safetensors keys
        vis_cfg = SiglipVisionConfig(
            hidden_size=int(raw_cfg.get("mm_hidden_size", 1152)),
            intermediate_size=4304,
            num_hidden_layers=26,  # LLaVA-NeXT removes final layer 26 (select layer -2)
            num_attention_heads=16,
            image_size=384,
            patch_size=14,
            layer_norm_eps=1e-6,
        )
        llm_cfg = Qwen2Config(
            vocab_size=int(raw_cfg["vocab_size"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
            rms_norm_eps=float(raw_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw_cfg.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(raw_cfg.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(raw_cfg.get("tie_word_embeddings", False)),
        )

        self.vision_tower = SiglipVisionModel(vis_cfg)
        self.vision_tower.vision_model.head = nn.Identity()
        self.mm_projector = nn.Sequential(
            nn.Linear(vis_cfg.hidden_size, llm_cfg.hidden_size),
            nn.GELU(),
            nn.Linear(llm_cfg.hidden_size, llm_cfg.hidden_size),
        )
        self.image_newline = nn.Parameter(torch.zeros(llm_cfg.hidden_size))
        self.language_model = Qwen2ForCausalLM(llm_cfg)

        # Stream weights directly from local safetensors shards
        idx_doc = json.loads((self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx_doc["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(k)

        vis_sd, proj_sd, llm_sd = {}, {}, {}
        newline_t = None
        for shard, keys in by_shard.items():
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    if k == "model.image_newline":
                        newline_t = t
                    elif k.startswith("model.vision_tower.vision_tower."):
                        vis_sd[k[len("model.vision_tower.vision_tower."):]] = t
                    elif k.startswith("model.mm_projector."):
                        proj_sd[k[len("model.mm_projector."):]] = t
                    else:
                        llm_sd[k] = t

        self.vision_tower.load_state_dict(vis_sd, strict=False)
        self.mm_projector.load_state_dict(proj_sd, strict=True)
        if newline_t is not None:
            self.image_newline.data.copy_(newline_t)
        self.language_model.load_state_dict(llm_sd, strict=True)

        self.vision_tower.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.mm_projector.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.image_newline = nn.Parameter(self.image_newline.data.to(device=self.device, dtype=self.dtype), requires_grad=False)
        self.language_model.to(device=self.device, dtype=self.dtype)

    def encode_visual(self, images: list[Image.Image], *, is_video: bool) -> Any:
        torch, F = self.torch, self.F
        pv = self.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            vis_out = self.vision_tower(pv, output_hidden_states=True)
            feats = vis_out.hidden_states[-1]  # (N, 729, 1152), exact match to LLaVA-NeXT
            feats = self.mm_projector(feats)  # (N, 729, 3584)
            n_frames, n_tok, dim = feats.shape
            side = int(round(math.sqrt(n_tok)))
            if is_video and self.spatial_pool_stride > 1:
                grid = feats.view(n_frames, side, side, dim).permute(0, 3, 1, 2).contiguous()
                new_side = math.ceil(side / self.spatial_pool_stride)
                grid = F.interpolate(grid, size=(new_side, new_side), mode="bilinear")
                feats = grid.permute(0, 2, 3, 1).contiguous().view(n_frames, new_side * new_side, dim)
                side = new_side
            # add_token_per_grid: append image_newline to each spatial row
            grid_f = feats.view(n_frames, side, side, dim)
            nl = self.image_newline.view(1, 1, 1, dim).expand(n_frames, side, 1, dim)
            merged = torch.cat([grid_f, nl], dim=2).reshape(-1, dim)
            return merged  # (n_frames * side * (side + 1), 3584)

    def build_multimodal_embeds(
        self,
        images: list[Image.Image],
        system_prompt: str,
        user_prompt: str,
        *,
        is_video: bool,
        target_text: str | None = None,
    ) -> tuple[Any, Any, Any | None]:
        torch = self.torch
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<image>\n{user_prompt}"},
        ]
        prompt_str = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)

        if target_text is not None:
            full_msgs = msgs + [{"role": "assistant", "content": target_text}]
            full_str = self.tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            full_ids = self.tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)
            prompt_len = len(prompt_ids)
        else:
            full_ids = prompt_ids
            prompt_len = len(prompt_ids)

        embed_fn = self.language_model.get_input_embeddings()
        vis_embeds = self.encode_visual(images, is_video=is_video)
        img_pos = (full_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        if len(img_pos) == 0:
            txt_embeds = embed_fn(full_ids)
            combined = torch.cat([vis_embeds, txt_embeds], dim=0)
            vis_shift = vis_embeds.shape[0]
        else:
            p0 = int(img_pos[0].item())
            pre_e = embed_fn(full_ids[:p0])
            post_e = embed_fn(full_ids[p0 + 1 :])
            combined = torch.cat([pre_e, vis_embeds, post_e], dim=0)
            vis_shift = vis_embeds.shape[0] - 1

        inputs_embeds = combined.unsqueeze(0)
        attention_mask = torch.ones((1, combined.shape[0]), dtype=torch.long, device=self.device)

        labels = None
        if target_text is not None:
            labels = torch.full((1, combined.shape[0]), -100, dtype=torch.long, device=self.device)
            ans_start = prompt_len + vis_shift
            ans_ids = full_ids[prompt_len:]
            labels[0, ans_start : ans_start + len(ans_ids)] = ans_ids
        return inputs_embeds, attention_mask, labels

    def generate(
        self,
        images: list[Image.Image],
        system_prompt: str,
        user_prompt: str,
        *,
        is_video: bool,
        max_new_tokens: int = 256,
    ) -> str:
        torch = self.torch
        inputs_embeds, attention_mask, _ = self.build_multimodal_embeds(
            images, system_prompt, user_prompt, is_video=is_video, target_text=None
        )
        with torch.no_grad():
            gen_ids = self.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Unified 4-VLM Loader + PEFT LoRA Manager
# ---------------------------------------------------------------------------
class UnifiedVLMCorrector:
    """Unified zero-shot & LoRA-SFT wrapper across all 4 local VLMs."""

    def __init__(
        self,
        vlm_key: str,
        *,
        model_path: str | Path | None = None,
        paths_cfg: dict[str, Any] | None = None,
        device: str = "cuda",
        adapter_path: str | Path | None = None,
    ):
        if vlm_key not in VLM_REGISTRY:
            raise ValueError(f"Unknown VLM '{vlm_key}'. Expected one of {sorted(VLM_REGISTRY)}")
        self.vlm_key = vlm_key
        self.spec = VLM_REGISTRY[vlm_key]
        self.model_path = resolve_vlm_path(vlm_key, paths_cfg=paths_cfg, override_path=model_path)
        self.device = device
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.model: Any = None
        self.processor: Any = None
        self._llava_wrapper: LlavaVideoQwenWrapper | None = None

    def load(self) -> "UnifiedVLMCorrector":
        import torch
        from transformers import AutoProcessor

        if not self.model_path.exists():
            raise FileNotFoundError(f"Local VLM weights not found at {self.model_path}")

        if self.spec.family == "llava_video":
            self._llava_wrapper = LlavaVideoQwenWrapper(self.model_path, device=self.device, dtype_name=self.spec.default_dtype)
            if self.adapter_path:
                self.load_lora(self.adapter_path)
            return self

        self.processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        if self.spec.family == "qwen3_vl":
            from transformers import AutoConfig, Qwen3VLForConditionalGeneration

            kwargs: dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
            if self.vlm_key == "qwen3_vl_32b_fp8":
                # Upstream Qwen3-VL-32B-FP8 stores BF16 vision blocks (0 scale_inv tensors) while
                # config.json omits `modules_to_not_convert`; patch in-memory AutoConfig cleanly.
                cfg = AutoConfig.from_pretrained(str(self.model_path), local_files_only=True)
                qc = dict(getattr(cfg, "quantization_config", None) or {})
                ignored = list(qc.get("ignored_layers") or qc.get("modules_to_not_convert") or [])
                for extra in ("model.visual", "visual", "lm_head"):
                    if extra not in ignored:
                        ignored.append(extra)
                qc["modules_to_not_convert"] = ignored
                qc["ignored_layers"] = ignored
                cfg.quantization_config = qc
                kwargs["config"] = cfg
                kwargs["device_map"] = {"": 0}
                kwargs["dtype"] = "auto"
            else:
                kwargs["dtype"] = torch.bfloat16
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(str(self.model_path), **kwargs)
        elif self.spec.family == "medgemma":
            from transformers import Gemma3ForConditionalGeneration

            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            raise ValueError(f"Unsupported VLM family: {self.spec.family}")

        if self.adapter_path:
            self.load_lora(self.adapter_path)
        return self

    def setup_lora(
        self,
        *,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing: bool = True,
    ) -> Any:
        """Attach PEFT LoRA adapters (bf16, gradient checkpointing, frozen vision encoder)."""
        if not self.spec.lora_supported:
            raise RuntimeError(
                f"LoRA-SFT is disabled for '{self.vlm_key}' (native FP8 quantized checkpoint). "
                "Use mode='zero_shot' for Qwen3-VL-32B-FP8 or select qwen3_vl_8b / medgemma_4b / llava_video_7b."
            )
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        if self.spec.family == "llava_video":
            assert self._llava_wrapper is not None
            lm = self._llava_wrapper.language_model
            if gradient_checkpointing:
                lm.gradient_checkpointing_enable()
                lm.enable_input_require_grads()
            self._llava_wrapper.language_model = get_peft_model(lm, lora_cfg)
            return self._llava_wrapper.language_model

        assert self.model is not None
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
        self.model = get_peft_model(self.model, lora_cfg)
        return self.model

    def save_lora(self, out_dir: str | Path) -> Path:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        target = self._llava_wrapper.language_model if self._llava_wrapper is not None else self.model
        target.save_pretrained(str(out_p))
        return out_p

    def load_lora(self, adapter_dir: str | Path) -> None:
        from peft import PeftModel

        if self._llava_wrapper is not None:
            self._llava_wrapper.language_model = PeftModel.from_pretrained(
                self._llava_wrapper.language_model, str(adapter_dir)
            )
        else:
            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))

    def _build_hf_messages(
        self,
        images: list[Image.Image],
        system_prompt: str,
        user_prompt: str,
        visual_mode: str,
        target_text: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.spec.family == "qwen3_vl" and visual_mode == "multi_frame_video" and len(images) > 1:
            user_content: list[dict[str, Any]] = [
                {"type": "video", "video": images},
                {"type": "text", "text": user_prompt},
            ]
        else:
            # Works natively for Qwen3-VL (1/2/8 images) AND MedGemma (1/2/8 images; avoids Gemma3 video drop)
            user_content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": user_prompt}]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        if target_text is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
        return msgs

    def compute_sft_loss(self, sample: dict[str, Any], visual_mode: str) -> Any:
        """Compute supervised causal-LM loss masked to assistant JSON response tokens only."""
        import torch

        images = render_visual_prompt(sample, visual_mode)
        sys_p, usr_p = build_vlm_prompt(sample, visual_mode)
        tgt_json = format_target_json(sample)

        if self._llava_wrapper is not None:
            is_vid = visual_mode == "multi_frame_video" and len(images) > 1
            embeds, mask, labels = self._llava_wrapper.build_multimodal_embeds(
                images, sys_p, usr_p, is_video=is_vid, target_text=tgt_json
            )
            out = self._llava_wrapper.language_model(inputs_embeds=embeds, attention_mask=mask, labels=labels)
            return out.loss

        prompt_msgs = self._build_hf_messages(images, sys_p, usr_p, visual_mode, target_text=None)
        full_msgs = self._build_hf_messages(images, sys_p, usr_p, visual_mode, target_text=tgt_json)
        extra_kw = {"do_sample_frames": False} if (self.spec.family == "qwen3_vl" and visual_mode == "multi_frame_video") else {}

        p_in = self.processor.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **extra_kw
        )
        f_in = self.processor.apply_chat_template(
            full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt", **extra_kw
        )
        prompt_len = int(p_in["input_ids"].shape[1])
        model_device = next(self.model.parameters()).device
        batch = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in f_in.items()}
        labels = batch["input_ids"].clone()
        labels[:, :prompt_len] = -100
        out = self.model(**batch, labels=labels)
        return out.loss

    def predict_one(
        self,
        sample: dict[str, Any],
        *,
        visual_mode: str = "overlay_grid",
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Run single-sample zero-shot or LoRA inference and return strictly parsed prediction."""
        import torch

        images = render_visual_prompt(sample, visual_mode)
        sys_p, usr_p = build_vlm_prompt(sample, visual_mode)

        if self._llava_wrapper is not None:
            is_vid = visual_mode == "multi_frame_video" and len(images) > 1
            raw_text = self._llava_wrapper.generate(
                images, sys_p, usr_p, is_video=is_vid, max_new_tokens=max_new_tokens
            )
        else:
            msgs = self._build_hf_messages(images, sys_p, usr_p, visual_mode, target_text=None)
            extra_kw = {"do_sample_frames": False} if (self.spec.family == "qwen3_vl" and visual_mode == "multi_frame_video") else {}
            inputs = self.processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **extra_kw
            )
            model_device = next(self.model.parameters()).device
            inputs = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            new_tokens = gen_ids[:, prompt_len:]
            raw_text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

        head = str(sample.get("native_head") or sample.get("head") or "EF")
        spec = HEAD_SPECS.get(head, {})
        task_type = str(sample.get("task_type") or spec.get("type") or "regression")
        parsed = parse_vlm_output(
            raw_text,
            task_type=task_type,
            raw_prediction=float(sample.get("raw_value", 0.0)),
            class_names=sample.get("class_names") or spec.get("classes"),
            value_bounds=spec.get("bounds"),
        )
        parsed["raw_vlm_text"] = raw_text[:400]
        return parsed


def probe_vlm_compatibility(paths_cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Fast metadata-only compatibility probe for all 4 local VLMs (zero GPU memory)."""
    import importlib

    deps = {}
    for pkg in ("transformers", "peft", "accelerate", "qwen_vl_utils", "einops", "triton", "safetensors"):
        try:
            m = importlib.import_module(pkg)
            deps[pkg] = getattr(m, "__version__", "ok")
        except ImportError:
            deps[pkg] = None

    report: dict[str, dict[str, Any]] = {"_dependencies": deps}
    for key, spec in VLM_REGISTRY.items():
        p = resolve_vlm_path(key, paths_cfg=paths_cfg)
        info: dict[str, Any] = {
            "path": str(p),
            "exists": p.exists(),
            "family": spec.family,
            "native_video": spec.native_video,
            "lora_supported": spec.lora_supported,
            "ready": False,
            "notes": [],
        }
        cfg_path = p / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            info["model_type"] = cfg.get("model_type")
            info["architectures"] = cfg.get("architectures")
            info["quantization"] = (cfg.get("quantization_config") or {}).get("quant_method")
            if spec.family in {"qwen3_vl", "medgemma"}:
                try:
                    from transformers import AutoProcessor

                    proc = AutoProcessor.from_pretrained(str(p), local_files_only=True)
                    info["processor_class"] = type(proc).__name__
                    info["ready"] = True
                except Exception as exc:
                    info["notes"].append(f"AutoProcessor failed: {type(exc).__name__}: {exc}")
                if spec.family == "qwen3_vl" and deps.get("qwen_vl_utils") is None:
                    info["notes"].append("qwen_vl_utils not installed; handled natively via PIL + Qwen3VLProcessor(do_sample_frames=False)")
                if spec.family == "medgemma":
                    info["notes"].append("Gemma3Processor drops video blocks; multi_frame_video uses 8x image blocks")
            elif spec.family == "llava_video":
                has_idx = (p / "model.safetensors.index.json").is_file()
                has_pp = (p / "preprocessor_config.json").is_file()
                info["processor_class"] = "SiglipImageProcessor+Qwen2TokenizerFast (pure-transformers LlavaVideoQwenWrapper)"
                info["ready"] = bool(has_idx and has_pp and deps.get("safetensors"))
                if deps.get("einops") is None:
                    info["notes"].append("einops/llava not installed; handled via zero-dependency LlavaVideoQwenWrapper loading local safetensors")
        else:
            info["notes"].append("config.json missing")
        report[key] = info
    return report
