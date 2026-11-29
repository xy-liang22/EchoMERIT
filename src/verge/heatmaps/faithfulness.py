"""Attribution faithfulness benchmarks (Deletion/Insertion/Frame Deletion) & Task Prototypes."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SPATIAL_STEPS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)
TEMPORAL_KS = (1, 2, 4, 6)


def blurred_clip(x: torch.Tensor, kernel_size: int = 31) -> torch.Tensor:
    """Spatial box-blurred neutral baseline clip `(B, C, T, H, W)` preserving global intensity."""
    if x.ndim == 4:
        x = x.unsqueeze(0)
    b, c, t, h, w = x.shape
    pad = kernel_size // 2
    flat = x.transpose(1, 2).reshape(b * t, c, h, w)
    blur = F.avg_pool2d(flat, kernel_size, stride=1, padding=pad, count_include_pad=False)
    return blur.reshape(b, t, c, h, w).transpose(1, 2).contiguous()


def _trapz_norm(values: list[float] | np.ndarray, steps: tuple[float, ...]) -> float:
    vals = np.asarray(values, dtype=np.float64)
    xs = np.asarray(steps, dtype=np.float64)
    span = float(xs[-1] - xs[0])
    if span <= 0:
        return float(vals.mean())
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(vals, xs) / span)


def _spatial_mask_from_grid(
    grid_scores: np.ndarray,
    frac: float,
    target_thw: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Build binary mask `(1, 1, T, H, W)` selecting the top `frac` cells per frame."""
    t_map, h_map, w_map = grid_scores.shape
    n_cells = h_map * w_map
    k = int(round(frac * n_cells))
    mask_grid = np.zeros((t_map, n_cells), dtype=np.float32)
    if k > 0:
        flat = grid_scores.reshape(t_map, n_cells)
        for ti in range(t_map):
            order = np.argsort(flat[ti], kind="stable")
            mask_grid[ti, order[-k:]] = 1.0
    mask_t = torch.from_numpy(mask_grid.reshape(1, 1, t_map, h_map, w_map)).to(device)
    if (t_map, h_map, w_map) != target_thw:
        mask_t = F.interpolate(mask_t, size=target_thw, mode="nearest")
    return mask_t


def _shifted_roi_map(pixel_map: np.ndarray) -> np.ndarray:
    """Half-width cyclic spatial shift preserving exact map texture/autocorrelation."""
    h, w = pixel_map.shape[-2:]
    return np.roll(pixel_map, shift=(h // 2, w // 2), axis=(-2, -1))


def spatial_faithfulness(
    predict_fn,
    clip_tensor: torch.Tensor,
    pixel_map: np.ndarray,
    *,
    steps: tuple[float, ...] = SPATIAL_STEPS,
    n_random: int = 3,
    seed: int = 20261122,
    baseline: torch.Tensor | None = None,
) -> dict:
    """Compute Spatial Deletion AUC and Insertion AUC vs random-pixel and shifted-ROI controls.

    Deletion progressively replaces the top-p% attributed pixels with a spatially blurred
    baseline and measures `|pred(masked) - pred(orig)|` (higher AUC = more faithful).
    Insertion starts from the blurred baseline and reveals the top-p% attributed pixels,
    measuring both `|pred(inserted) - pred(orig)|` (lower = faster recovery) and normalized
    recovery score `1 - |pred(ins) - orig| / max(|pred(base) - orig|, 1e-4)` (higher = better).
    """
    x = clip_tensor if clip_tensor.ndim == 5 else clip_tensor.unsqueeze(0)
    device = x.device
    base = blurred_clip(x) if baseline is None else baseline.to(device)
    target_thw = tuple(int(v) for v in x.shape[-3:])
    pmap = np.asarray(pixel_map, dtype=np.float32)
    if pmap.ndim == 2:
        pmap = pmap[None]
    shifted = _shifted_roi_map(pmap)
    rng = np.random.default_rng(seed)
    rand_maps = [rng.random(pmap.shape, dtype=np.float32) for _ in range(n_random)]
    # Smoothness-matched random control (avoids high-frequency checkerboard artifacts on ViTs)
    smooth_rand_maps = [
        F.avg_pool2d(torch.from_numpy(rm).unsqueeze(1), kernel_size=3, stride=1, padding=1)
        .squeeze(1)
        .numpy()
        for rm in rand_maps
    ]

    orig = float(predict_fn(x))
    base_pred = float(predict_fn(base))
    base_gap = max(abs(base_pred - orig), 1e-4)

    def eval_curves(score_map: np.ndarray):
        del_deltas = []
        ins_dists = []
        ins_rec = []
        for frac in steps:
            if frac <= 0.0:
                del_deltas.append(0.0)
                ins_dists.append(abs(base_pred - orig))
                ins_rec.append(0.0)
                continue
            m = _spatial_mask_from_grid(score_map, frac, target_thw, device)
            x_del = x * (1.0 - m) + base * m
            d_del = abs(float(predict_fn(x_del)) - orig)
            del_deltas.append(d_del)

            x_ins = base * (1.0 - m) + x * m
            d_ins = abs(float(predict_fn(x_ins)) - orig)
            ins_dists.append(d_ins)
            ins_rec.append(float(np.clip(1.0 - d_ins / base_gap, 0.0, 1.0)))
        return del_deltas, ins_dists, ins_rec

    attr_del, attr_ins_d, attr_ins_r = eval_curves(pmap)
    shuf_del, shuf_ins_d, shuf_ins_r = eval_curves(shifted)

    rand_dels, rand_ins_ds, rand_ins_rs = [], [], []
    for rm in rand_maps:
        rd, rid, rir = eval_curves(rm)
        rand_dels.append(rd)
        rand_ins_ds.append(rid)
        rand_ins_rs.append(rir)
    rand_del = np.mean(rand_dels, axis=0).tolist()
    rand_ins_d = np.mean(rand_ins_ds, axis=0).tolist()
    rand_ins_r = np.mean(rand_ins_rs, axis=0).tolist()

    sr_dels, sr_ins_rs = [], []
    for srm in smooth_rand_maps:
        srd, _, srir = eval_curves(srm)
        sr_dels.append(srd)
        sr_ins_rs.append(srir)
    smooth_rand_del = np.mean(sr_dels, axis=0).tolist()
    smooth_rand_ins_r = np.mean(sr_ins_rs, axis=0).tolist()

    del_auc = _trapz_norm(attr_del, steps)
    rand_del_auc = _trapz_norm(rand_del, steps)
    smooth_rand_del_auc = _trapz_norm(smooth_rand_del, steps)
    shuf_del_auc = _trapz_norm(shuf_del, steps)

    ins_dist_auc = _trapz_norm(attr_ins_d, steps)
    rand_ins_dist_auc = _trapz_norm(rand_ins_d, steps)
    shuf_ins_dist_auc = _trapz_norm(shuf_ins_d, steps)

    ins_rec_auc = _trapz_norm(attr_ins_r, steps)
    rand_ins_rec_auc = _trapz_norm(rand_ins_r, steps)
    smooth_rand_ins_rec_auc = _trapz_norm(smooth_rand_ins_r, steps)
    shuf_ins_rec_auc = _trapz_norm(shuf_ins_r, steps)

    return {
        "steps": list(steps),
        "orig_pred": orig,
        "baseline_pred": base_pred,
        "deletion_auc": del_auc,
        "random_deletion_auc": rand_del_auc,
        "smooth_random_deletion_auc": smooth_rand_del_auc,
        "shifted_deletion_auc": shuf_del_auc,
        "deletion_ratio_vs_random": float(del_auc / max(rand_del_auc, 1e-8)),
        "deletion_ratio_vs_smooth_random": float(del_auc / max(smooth_rand_del_auc, 1e-8)),
        "deletion_ratio_vs_shifted": float(del_auc / max(shuf_del_auc, 1e-8)),
        "insertion_dist_auc": ins_dist_auc,
        "random_insertion_dist_auc": rand_ins_dist_auc,
        "shifted_insertion_dist_auc": shuf_ins_dist_auc,
        "insertion_recovery_auc": ins_rec_auc,
        "random_insertion_recovery_auc": rand_ins_rec_auc,
        "smooth_random_insertion_recovery_auc": smooth_rand_ins_rec_auc,
        "shifted_insertion_recovery_auc": shuf_ins_rec_auc,
        "curves": {
            "deletion_attr": attr_del,
            "deletion_random": rand_del,
            "deletion_smooth_random": smooth_rand_del,
            "deletion_shifted": shuf_del,
            "insertion_dist_attr": attr_ins_d,
            "insertion_dist_random": rand_ins_d,
            "insertion_dist_shifted": shuf_ins_d,
            "insertion_rec_attr": attr_ins_r,
            "insertion_rec_random": rand_ins_r,
            "insertion_rec_smooth_random": smooth_rand_ins_r,
            "insertion_rec_shifted": shuf_ins_r,
        },
    }


def temporal_frame_deletion(
    predict_fn,
    clip_tensor: torch.Tensor,
    frame_weights: np.ndarray,
    *,
    ks: tuple[int, ...] = TEMPORAL_KS,
    n_random: int = 3,
    seed: int = 20261122,
) -> dict:
    """Mask top-k high-weight frames vs bottom-k and random-k frames (replaced by temporal mean)."""
    x = clip_tensor if clip_tensor.ndim == 5 else clip_tensor.unsqueeze(0)
    t_clip = int(x.shape[2])
    fw = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
    if len(fw) != t_clip:
        fw_t = F.interpolate(
            torch.from_numpy(fw).view(1, 1, -1), size=t_clip, mode="linear", align_corners=False
        )[0, 0].numpy()
    else:
        fw_t = fw

    valid_ks = tuple(sorted({min(max(1, int(k)), t_clip - 1) for k in ks}))
    order = np.argsort(fw_t, kind="stable")
    mean_frame = x.mean(dim=2, keepdim=True)
    orig = float(predict_fn(x))
    rng = np.random.default_rng(seed)

    def mask_frames(indices):
        z = x.clone()
        z[:, :, list(indices), :, :] = mean_frame.expand(-1, -1, len(indices), -1, -1)
        return abs(float(predict_fn(z)) - orig)

    top_curve, bot_curve, rand_curve = [], [], []
    for k in valid_ks:
        top_curve.append(mask_frames(order[-k:]))
        bot_curve.append(mask_frames(order[:k]))
        r_vals = [mask_frames(rng.choice(t_clip, size=k, replace=False)) for _ in range(n_random)]
        rand_curve.append(float(np.mean(r_vals)))

    fracs = tuple(k / float(t_clip) for k in valid_ks)
    top_auc = _trapz_norm(top_curve, fracs) if len(valid_ks) > 1 else float(top_curve[0])
    bot_auc = _trapz_norm(bot_curve, fracs) if len(valid_ks) > 1 else float(bot_curve[0])
    rand_auc = _trapz_norm(rand_curve, fracs) if len(valid_ks) > 1 else float(rand_curve[0])
    return {
        "ks": list(valid_ks),
        "orig_pred": orig,
        "top_auc": top_auc,
        "bottom_auc": bot_auc,
        "random_auc": rand_auc,
        "top_vs_bottom_ratio": float(top_auc / max(bot_auc, 1e-8)),
        "top_vs_random_ratio": float(top_auc / max(rand_auc, 1e-8)),
        "curves": {"top": top_curve, "bottom": bot_curve, "random": rand_curve},
    }


def _normalize_map_unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    lo = float(m.min())
    hi = float(m.max())
    if hi > lo + 1e-12:
        return (m - lo) / (hi - lo)
    return np.zeros_like(m, dtype=np.float32)


def compute_task_prototypes(
    maps: np.ndarray,
    errors: np.ndarray,
    low_err_quantile: float = 0.5,
    *,
    frame_weights: np.ndarray | None = None,
    splits: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Compute low-error Train-only task prototype mean/std pixel & frame heatmaps.

    Raises ValueError if any non-`train` split sample is passed in `splits` to strictly
    prevent Val/Test leakage into Task Prototype Residual Heatmaps (Delta H = H - H_bar).
    """
    if splits is not None:
        bad = {str(s).lower() for s in splits} - {"train"}
        if bad:
            raise ValueError(
                f"Task prototypes MUST be computed strictly on train split; found {sorted(bad)}"
            )
    maps_arr = np.asarray(maps, dtype=np.float32)
    errs = np.asarray(errors, dtype=np.float64)
    if maps_arr.ndim != 4 or len(maps_arr) != len(errs):
        raise ValueError(
            f"Expected maps (N, T, H, W) and matching errors (N,), got {maps_arr.shape} vs {errs.shape}"
        )
    finite = np.isfinite(errs)
    if not finite.any():
        raise ValueError("No finite errors provided for compute_task_prototypes")

    thresh = float(np.quantile(errs[finite], low_err_quantile))
    sel = finite & (errs <= thresh)
    if int(sel.sum()) < 2:
        sel = finite

    norm_maps = np.stack([_normalize_map_unit(m) for m in maps_arr[sel]], axis=0)
    pixel_mean = norm_maps.mean(axis=0).astype(np.float32)
    pixel_std = norm_maps.std(axis=0).astype(np.float32)

    result = {
        "pixel_mean": pixel_mean,
        "pixel_std": pixel_std,
        "n_total": int(len(errs)),
        "n_selected": int(sel.sum()),
        "low_err_quantile": float(low_err_quantile),
        "error_threshold": thresh,
    }
    if frame_weights is not None:
        fw_arr = np.asarray(frame_weights, dtype=np.float32)
        if len(fw_arr) != len(errs):
            raise ValueError("frame_weights length must match errors length")
        result["frame_mean"] = fw_arr[sel].mean(axis=0).astype(np.float32)
        result["frame_std"] = fw_arr[sel].std(axis=0).astype(np.float32)
    return result


def compute_prototype_residual(
    pixel_map: np.ndarray,
    proto_mean: np.ndarray,
    proto_std: np.ndarray | None = None,
    eps: float = 0.05,
) -> np.ndarray:
    """Compute Task Prototype Residual Heatmap Delta H = norm(H) - H_bar (optionally z-scored)."""
    diff = _normalize_map_unit(pixel_map) - np.asarray(proto_mean, dtype=np.float32)
    if proto_std is not None:
        return (diff / (np.asarray(proto_std, dtype=np.float32) + eps)).astype(np.float32)
    return diff.astype(np.float32)
