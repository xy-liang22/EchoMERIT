"""Compressed heatmap dataset, input mode builders (I0-I4), fold-local prototypes, and patient-disjoint checks."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

INPUT_MODES = (
    'I0_no_heatmap',
    'I0_zero_heatmap',
    'I0_shuf_heatmap',
    'I1_heatmap_only',
    'I1_proto_only',
    'I1_shuf_only',
    'I2_overlay',
    'I3_decoupled',
    'I4_proto_diff',
    'I5_proto_phase_seg',
    'I5_shuf_phase_seg',
)

INPUT_MODE_CHANNELS = {
    'I0_no_heatmap': 3,
    'I0_zero_heatmap': 8,
    'I0_shuf_heatmap': 8,
    'I1_heatmap_only': 3,
    'I1_proto_only': 5,
    'I1_shuf_only': 3,
    'I2_overlay': 3,
    'I3_decoupled': 6,
    'I4_proto_diff': 8,
    'I5_proto_phase_seg': 10,
    'I5_shuf_phase_seg': 10,
}

HEATMAP_ONLY_MODES = frozenset({'I1_heatmap_only', 'I1_proto_only', 'I1_shuf_only'})
SHUFFLED_HEATMAP_MODES = frozenset({'I0_shuf_heatmap', 'I1_shuf_only', 'I5_shuf_phase_seg'})
PROTOTYPE_MODES = frozenset({'I1_proto_only', 'I4_proto_diff', 'I5_proto_phase_seg', 'I5_shuf_phase_seg', 'I0_shuf_heatmap'})

FRAME_SAMPLING_MODES = (
    'all_16',
    'uniform_8',
    'uniform_4',
    'topk_attn_8',
    'topk_attn_4',
    'top4_bot2',
    'peak_1',
    'temporal_pool_1',
)


def apply_frame_sampling(
    tensor: np.ndarray,
    fw_out: np.ndarray,
    fpd_out: np.ndarray,
    fw_rank_scores: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select or temporally collapse frames along axis 1 of `(C, T, H, W)` without altering cache files."""
    if mode == 'all_16':
        return tensor, fw_out, fpd_out
    if mode == 'temporal_pool_1':
        return (
            tensor.mean(axis=1, keepdims=True).astype(np.float32),
            np.array([float(fw_out.mean())], dtype=np.float32),
            np.array([float(fpd_out.mean())], dtype=np.float32),
        )
    t_len = int(tensor.shape[1])
    if mode == 'uniform_8':
        idx = np.linspace(0, t_len - 1, min(8, t_len)).round().astype(int).tolist()
    elif mode == 'uniform_4':
        idx = np.linspace(0, t_len - 1, min(4, t_len)).round().astype(int).tolist()
    elif mode == 'topk_attn_8':
        order = np.argsort(fw_rank_scores, kind='stable')
        idx = sorted(order[-min(8, t_len):].tolist())
    elif mode == 'topk_attn_4':
        order = np.argsort(fw_rank_scores, kind='stable')
        idx = sorted(order[-min(4, t_len):].tolist())
    elif mode == 'top4_bot2':
        order = np.argsort(fw_rank_scores, kind='stable')
        top4 = order[-min(4, t_len):].tolist()
        bot2 = [i for i in order[:min(2, t_len)].tolist() if i not in top4]
        idx = sorted(top4 + bot2)
    elif mode == 'peak_1':
        idx = [int(np.argmax(fw_rank_scores))]
    else:
        raise ValueError(f'Unknown frame_sampling mode {mode!r}; expected one of {FRAME_SAMPLING_MODES}')
    return tensor[:, idx].copy(), fw_out[idx].copy(), fpd_out[idx].copy()

TASK_TYPE_TO_ID = {'regression': 0, 'binary': 1, 'multiclass': 2}
ID_TO_TASK_TYPE = {0: 'regression', 1: 'binary', 2: 'multiclass'}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1, 1)

_TARGET_T = 16
_TARGET_HW = 112
_MAP_HW = 14


def turbo_colormap(x: np.ndarray) -> np.ndarray:
    """Fast vectorized Google Turbo colormap mapping values in [0, 1] -> RGB float32 in [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    x5 = x4 * x
    r = 0.13572138 + 4.61539260 * x - 42.66032258 * x2 + 132.13108234 * x3 - 152.94239396 * x4 + 59.28637943 * x5
    g = 0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3 + 4.27729857 * x4 + 2.82956604 * x5
    b = 0.10667330 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3 - 89.90310912 * x4 + 27.34824973 * x5
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def load_manifest_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a manifest JSONL file into a list of row dicts."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def assert_patient_disjoint(
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    label: str = 'train/val',
) -> None:
    """Strictly assert non-empty patient keys and zero patient overlap across splits."""
    train_pts: set[str] = set()
    for r in train_rows:
        pk = r.get('patient_key')
        if pk is None or str(pk).strip() == '':
            raise AssertionError(f'Missing patient_key in {label} train rows')
        train_pts.add(str(pk))
    val_pts: set[str] = set()
    for r in val_rows:
        pk = r.get('patient_key')
        if pk is None or str(pk).strip() == '':
            raise AssertionError(f'Missing patient_key in {label} val rows')
        val_pts.add(str(pk))
    overlap = train_pts & val_pts
    if overlap:
        sample = sorted(overlap)[:5]
        raise AssertionError(
            f'Patient leakage detected between {label}: {len(overlap)} overlapping patients (e.g. {sample})'
        )


def make_patient_group_folds(
    rows: Sequence[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 20261122,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Deterministic patient-grouped stratified folds on Train rows with strict disjointness checks."""
    if n_folds < 2:
        raise ValueError(f'n_folds must be >= 2, got {n_folds}')
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pk = r.get('patient_key')
        if pk is None or str(pk).strip() == '':
            raise AssertionError('Missing patient_key in fold construction')
        by_patient[str(pk)].append(r)

    unique_patients = sorted(by_patient.keys())
    if len(unique_patients) < n_folds:
        raise ValueError(f'Need at least {n_folds} unique patients for {n_folds}-fold CV, got {len(unique_patients)}')

    # Group patients by their primary stratum (track, sorted task_types) and greedily pack by row count
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for pk in unique_patients:
        p_rows = by_patient[pk]
        tracks = sorted({str(r.get('track', '')) for r in p_rows})
        ttypes = sorted({str(r.get('task_type', '')) for r in p_rows})
        strata[(','.join(tracks), ','.join(ttypes))].append(pk)

    fold_patients: list[list[str]] = [[] for _ in range(n_folds)]
    fold_row_counts = [0] * n_folds
    fold_pt_counts = [0] * n_folds

    for key in sorted(strata.keys()):
        pts = list(strata[key])
        perm = rng.permutation(len(pts))
        shuffled = [pts[int(i)] for i in perm]
        # Sort descending by sample count (with shuffled tie-breaking) for balanced fold sizes
        shuffled.sort(key=lambda pk: len(by_patient[pk]), reverse=True)
        for pk in shuffled:
            # Assign to fold minimizing (row_count, patient_count, fold_index)
            best_f = min(range(n_folds), key=lambda f: (fold_row_counts[f], fold_pt_counts[f], f))
            fold_patients[best_f].append(pk)
            fold_row_counts[best_f] += len(by_patient[pk])
            fold_pt_counts[best_f] += 1

    folds: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    for k in range(n_folds):
        val_set = set(fold_patients[k])
        fold_train = [r for r in rows if str(r['patient_key']) not in val_set]
        fold_val = [r for r in rows if str(r['patient_key']) in val_set]
        assert_patient_disjoint(fold_train, fold_val, label=f'cv_fold_{k}')
        folds.append((fold_train, fold_val))
    return folds


def _head_key(tool: str, native_head: str) -> tuple[str, str]:
    return (str(tool), str(native_head))


def _head_key_str(tool: str, native_head: str) -> str:
    return f'{tool}::{native_head}'


class TaskNormalizer:
    """Fold-local target normalization (y - mean_t) / std_t per (tool, native_head) for regression."""

    def __init__(self, stats: Mapping[str, Mapping[str, float]] | None = None):
        self.stats: dict[str, dict[str, float]] = {}
        if stats:
            for k, v in stats.items():
                self.stats[str(k)] = {
                    'mean': float(v['mean']),
                    'std': float(v['std']),
                    'n': int(v.get('n', 0)),
                }

    @classmethod
    def fit(cls, train_rows: Sequence[Mapping[str, Any]]) -> 'TaskNormalizer':
        grouped: dict[str, list[float]] = defaultdict(list)
        for r in train_rows:
            if r.get('task_type') != 'regression':
                continue
            val = r.get('target_value')
            if val is None or not np.isfinite(float(val)):
                continue
            grouped[_head_key_str(r['tool'], r['native_head'])].append(float(val))
        stats: dict[str, dict[str, float]] = {}
        for k, vals in grouped.items():
            arr = np.asarray(vals, dtype=np.float64)
            mean_t = float(arr.mean())
            std_t = float(arr.std()) if len(arr) >= 2 else 0.0
            if not np.isfinite(std_t) or std_t < 1e-4:
                std_t = max(abs(mean_t) * 0.1, 1.0)
            stats[k] = {'mean': mean_t, 'std': std_t, 'n': int(len(arr))}
        return cls(stats)

    def get(self, tool: str, native_head: str) -> tuple[float, float]:
        entry = self.stats.get(_head_key_str(tool, native_head))
        if entry is None:
            return 0.0, 1.0
        return float(entry['mean']), float(entry['std'])

    def normalize(self, tool: str, native_head: str, value: float) -> float:
        mean_t, std_t = self.get(tool, native_head)
        return float((float(value) - mean_t) / std_t)

    def denormalize_value(self, tool: str, native_head: str, val_z: float) -> float:
        mean_t, std_t = self.get(tool, native_head)
        return float(float(val_z) * std_t + mean_t)

    def denormalize_delta(self, tool: str, native_head: str, delta_z: float) -> float:
        _, std_t = self.get(tool, native_head)
        return float(float(delta_z) * std_t)

    def scale_sigma(self, tool: str, native_head: str, sigma_z: float) -> float:
        _, std_t = self.get(tool, native_head)
        return float(float(sigma_z) * std_t)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self.stats.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, float]]) -> 'TaskNormalizer':
        return cls(data)


def _normalize_frame_weights(fw: np.ndarray) -> np.ndarray:
    """Return finite, well-scaled frame weights of shape (16,) in [0, 1] and simplex-normalized form."""
    arr = np.asarray(fw, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) != _TARGET_T:
        t_src = torch.from_numpy(arr[None, None, :])
        arr = F.interpolate(t_src, size=_TARGET_T, mode='linear', align_corners=False).numpy().reshape(_TARGET_T)
    return arr


def _frame_weights_to_unit_channel(fw: np.ndarray) -> np.ndarray:
    """Scale (16,) frame weights to [0, 1] (or [-1, 1] if signed) for CNN spatial broadcast."""
    mx = float(np.max(np.abs(fw)))
    if mx > 1e-6:
        return (fw / mx).astype(np.float32)
    return np.zeros_like(fw, dtype=np.float32)


def _frame_weights_to_simplex(fw: np.ndarray) -> np.ndarray:
    pos = np.clip(fw, 0.0, None)
    s = float(pos.sum())
    if s > 1e-8:
        return (pos / s).astype(np.float32)
    return np.full(_TARGET_T, 1.0 / _TARGET_T, dtype=np.float32)


def _extract_head_from_map_npz(
    map_npz: Mapping[str, Any],
    native_head: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (pixel_map_01, pixel_scale_stats, frame_weights, raw_preds_3, raw_logits_3, view_probs_11)."""
    head_names = [str(h) for h in np.asarray(map_npz['head_names']).tolist()]
    try:
        idx = head_names.index(str(native_head))
    except ValueError as exc:
        raise KeyError(f'native_head {native_head!r} not found in map head_names {head_names[:10]}') from exc

    pm_u8 = np.asarray(map_npz['pixel_maps_u8'][idx], dtype=np.float32)
    pm_01 = np.clip(pm_u8 / 255.0, 0.0, 1.0)
    if pm_01.shape != (_TARGET_T, _MAP_HW, _MAP_HW):
        t_pm = torch.from_numpy(pm_01[None, None])
        pm_01 = F.interpolate(t_pm, size=(_TARGET_T, _MAP_HW, _MAP_HW), mode='trilinear', align_corners=False)[0, 0].numpy()

    scales = np.asarray(map_npz['pixel_scales'][idx], dtype=np.float32).reshape(-1)
    scales = np.nan_to_num(scales, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(scales[0]) if len(scales) >= 1 else 0.0
    hi = float(scales[1]) if len(scales) >= 2 else 1.0
    span = max(0.0, hi - lo)
    scale_stats = np.array([
        float(np.clip(lo, -10.0, 10.0)),
        float(np.clip(hi, -10.0, 10.0)),
        float(np.log1p(span)),
    ], dtype=np.float32)

    fw = _normalize_frame_weights(map_npz['frame_weights'][idx])

    rp = np.asarray(map_npz['raw_preds'][idx], dtype=np.float32).reshape(-1)
    rp = np.nan_to_num(rp, nan=0.0, posinf=0.0, neginf=0.0)
    rp3 = np.zeros(3, dtype=np.float32)
    rp3[:min(3, len(rp))] = rp[:3]

    rl = np.asarray(map_npz['raw_logits'][idx], dtype=np.float32).reshape(-1)
    rl = np.nan_to_num(rl, nan=0.0, posinf=0.0, neginf=0.0)
    rl3 = np.zeros(3, dtype=np.float32)
    rl3[:min(3, len(rl))] = rl[:3]

    vp = np.asarray(map_npz['view_probs'], dtype=np.float32).reshape(-1)
    vp = np.nan_to_num(vp, nan=0.0, posinf=0.0, neginf=0.0)
    vp11 = np.zeros(11, dtype=np.float32)
    vp11[:min(11, len(vp))] = vp[:11]

    return pm_01.astype(np.float32), scale_stats, fw, rp3, rl3, vp11


_PANECHO_MULTICLASS_HEADS = frozenset({
    'LVSize',
    'LVSystolicFunction',
    'LVDiastolicFunction',
    'RVSize',
    'LASize',
    'AVStenosis',
    'AVRegurg',
    'MVRegurgitation',
    'TVRegurgitation',
})


def _panecho_to_ordinal_3(rp3: np.ndarray, native_head: str) -> np.ndarray:
    """Reorder PanEcho native 3-class probs into canonical ordinal [none/normal, mild, mod-sev]."""
    p = np.clip(np.nan_to_num(np.asarray(rp3[:3], dtype=np.float64), nan=0.0), 1e-5, 1.0)
    if str(native_head) == 'AVStenosis':
        ord_p = np.array([p[1], p[0], p[2]], dtype=np.float64)
    else:
        ord_p = np.array([p[2], p[0], p[1]], dtype=np.float64)
    return (ord_p / max(float(ord_p.sum()), 1e-8)).astype(np.float32)


def _sigmoid_scalar(x: float) -> float:
    x_c = float(np.clip(x, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-x_c)))


def _parse_raw_prob_binary(val: Any, native_head: str = '') -> float:
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if len(arr) == 0:
            return 0.5
        if len(arr) == 2 and np.isfinite(arr).all() and abs(float(arr.sum()) - 1.0) < 0.05:
            p = float(arr[1])
        else:
            p = float(arr[0])
    else:
        p = float(val)
    if not np.isfinite(p):
        return 0.5
    # Continuous-backed binary heads in SonoEchoBench (e.g., B_PHTN->RVSP mmHg, B_AOROOT_DIL->AORoot cm)
    head_s = str(native_head)
    if head_s in ('RVSP', 'pulmonary_artery_pressure_continuous') and p > 1.5:
        p = _sigmoid_scalar((p - 35.0) / 8.0)
    elif head_s == 'AORoot' and p > 1.2:
        p = _sigmoid_scalar((p - 3.8) / 0.4)
    elif p > 1.0 + 1e-3 or p < -1e-3:
        p = _sigmoid_scalar(p)
    return float(np.clip(p, 1e-5, 1.0 - 1e-5))


def _parse_raw_prob_multiclass(
    val: Any,
    *,
    tool: str = '',
    native_head: str = '',
    clip_raw_preds_3: Sequence[np.ndarray] | None = None,
    video_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve canonical ordinal 3-class probs [none/normal, mild, mod-sev] from manifest or clip maps."""
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if len(arr) >= 3 and np.isfinite(arr[:3]).all():
            cand = np.clip(arr[:3], 1e-5, None)
            s = float(cand.sum())
            if s > 1e-8:
                return (cand / s).astype(np.float32)

    # Native 3-class PanEcho head stored in maps/panecho/<clip>.npz['raw_preds'] (manifest stores scalar 1-p_norm)
    if str(tool) == 'panecho' and str(native_head) in _PANECHO_MULTICLASS_HEADS and clip_raw_preds_3:
        valid_vecs = []
        valid_w = []
        for i, rp in enumerate(clip_raw_preds_3):
            arr = np.asarray(rp, dtype=np.float64).reshape(-1)
            if len(arr) >= 3 and np.isfinite(arr[:3]).all() and float(np.sum(np.abs(arr[:3]))) > 1e-6:
                valid_vecs.append(_panecho_to_ordinal_3(arr[:3], native_head))
                valid_w.append(float(video_weights[i]) if video_weights is not None else 1.0)
        if valid_vecs:
            w = np.asarray(valid_w, dtype=np.float64)
            w = w / max(float(w.sum()), 1e-8)
            avg = np.sum(np.stack(valid_vecs, axis=0) * w[:, None], axis=0)
            avg = np.clip(avg, 1e-5, None)
            return (avg / float(avg.sum())).astype(np.float32)

    # Scalar fallback (continuous-backed S_PHTN->RVSP, or binary-backed S_LVH/S_RA_DIL/EchoPrime)
    scalar = float(np.asarray(val, dtype=np.float64).reshape(-1)[0]) if val is not None else 0.5
    if not np.isfinite(scalar):
        return np.full(3, 1.0 / 3.0, dtype=np.float32)
    head_s = str(native_head)
    if head_s in ('RVSP', 'pulmonary_artery_pressure_continuous') and scalar > 1.5:
        p_abn = _sigmoid_scalar((scalar - 35.0) / 8.0)
        p_sev_given_abn = _sigmoid_scalar((scalar - 50.0) / 8.0)
        p0 = max(1e-4, 1.0 - p_abn)
        p2 = max(1e-4, p_abn * p_sev_given_abn)
        p1 = max(1e-4, p_abn - p2)
    else:
        p_abn = float(np.clip(scalar, 0.02, 0.98)) if (0.0 <= scalar <= 1.0) else _sigmoid_scalar(scalar)
        p0 = max(1e-4, 1.0 - p_abn)
        p2 = max(1e-4, p_abn * (0.5 * p_abn))
        p1 = max(1e-4, p_abn - p2)
    out = np.array([p0, p1, p2], dtype=np.float64)
    return (out / float(out.sum())).astype(np.float32)


def preload_cache_to_ram(
    rows: Sequence[Mapping[str, Any]],
    cache_dir: str | Path,
    *,
    load_frames: bool = True,
    max_workers: int = 8,
) -> tuple[dict[str, np.ndarray], dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Parallel-preload unique compressed `.npz` frames & maps into shared read-only RAM dicts."""
    cache_root = Path(cache_dir)
    unique_frames: set[str] = set()
    unique_maps: set[tuple[str, str]] = set()
    for r in rows:
        tool = str(r['tool'])
        for ck in (r.get('clip_keys') or []):
            ck_s = str(ck)
            if load_frames:
                unique_frames.add(ck_s)
            unique_maps.add((tool, ck_s))

    def _read_frame(ck: str) -> tuple[str, np.ndarray]:
        with np.load(cache_root / 'frames' / f'{ck}.npz', allow_pickle=False) as d:
            arr = np.asarray(d['frames_u8'], dtype=np.uint8)
        if arr.ndim == 3:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.shape != (_TARGET_T, _TARGET_HW, _TARGET_HW, 3):
            t = torch.from_numpy(arr.transpose(3, 0, 1, 2).astype(np.float32)).unsqueeze(0)
            t = F.interpolate(t, size=(_TARGET_T, _TARGET_HW, _TARGET_HW), mode='trilinear', align_corners=False)
            arr = np.clip(t[0].numpy().transpose(1, 2, 3, 0), 0, 255).astype(np.uint8)
        return ck, arr

    def _read_map(pair: tuple[str, str]) -> tuple[tuple[str, str], dict[str, np.ndarray]]:
        tool, ck = pair
        with np.load(cache_root / 'maps' / tool / f'{ck}.npz', allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        return pair, data

    frames_mem: dict[str, np.ndarray] = {}
    maps_mem: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    nw = max(1, int(max_workers))
    with ThreadPoolExecutor(max_workers=nw) as ex:
        if load_frames and unique_frames:
            for ck, arr in ex.map(_read_frame, sorted(unique_frames)):
                frames_mem[ck] = arr
        if unique_maps:
            for pair, data in ex.map(_read_map, sorted(unique_maps)):
                maps_mem[pair] = data
    return frames_mem, maps_mem


def compute_task_prototypes(
    train_rows: Sequence[Mapping[str, Any]],
    cache_dir: str | Path,
    *,
    low_error_quantile: float = 0.5,
    min_std: float = 0.05,
    preloaded_maps: Mapping[tuple[str, str], dict[str, np.ndarray]] | None = None,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Compute fold-local task heatmap prototypes strictly on Train fold rows ONLY.

    For each (tool, native_head):
      - mean_pixel_map (16, 14, 14), spatial_mean_pixel_map (14, 14), mean_frame_weights (16,)
        are averaged over the lower-error Train subset (accurate template).
      - std_pixel_map (14, 14) is computed over all Train samples of that head (floored by min_std).
    """
    cache_root = Path(cache_dir)
    by_head: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_head[_head_key(r['tool'], r['native_head'])].append(r)

    map_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def _load_map(tool: str, clip_key: str) -> dict[str, np.ndarray]:
        ck = (tool, clip_key)
        if preloaded_maps is not None and ck in preloaded_maps:
            return preloaded_maps[ck]
        if ck not in map_cache:
            with np.load(cache_root / 'maps' / tool / f'{clip_key}.npz', allow_pickle=False) as d:
                map_cache[ck] = {k: d[k] for k in d.files}
        return map_cache[ck]

    prototypes: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (tool, native_head), h_rows in by_head.items():
        # Determine low-error mask strictly from Train labels
        ttype = str(h_rows[0]['task_type'])
        is_low_err = np.ones(len(h_rows), dtype=bool)
        if ttype == 'regression':
            errs = []
            for r in h_rows:
                y = r.get('target_value')
                p = r.get('study_raw_pred')
                if y is not None and p is not None and np.isfinite(float(y)) and np.isfinite(float(p)):
                    errs.append(abs(float(y) - float(p)))
                else:
                    errs.append(np.inf)
            err_arr = np.asarray(errs, dtype=np.float64)
            finite = np.isfinite(err_arr)
            if finite.sum() >= 3:
                cut = float(np.quantile(err_arr[finite], low_error_quantile))
                cand = finite & (err_arr <= cut)
                if cand.sum() >= 1:
                    is_low_err = cand
        elif ttype == 'binary':
            ok = []
            for r in h_rows:
                y = r.get('target_class')
                p = r.get('study_raw_pred')
                if y is not None and p is not None:
                    ok.append(int(_parse_raw_prob_binary(p, native_head=native_head) >= 0.5) == int(y))
                else:
                    ok.append(False)
            ok_arr = np.asarray(ok, dtype=bool)
            if ok_arr.sum() >= 3:
                is_low_err = ok_arr
        elif ttype == 'multiclass':
            ok = []
            for r in h_rows:
                y = r.get('target_class')
                p = r.get('study_raw_pred')
                if y is not None and p is not None:
                    clip_rps = []
                    for ck in (r.get('clip_keys') or []):
                        _, _, _, rp3_c, _, _ = _extract_head_from_map_npz(_load_map(tool, str(ck)), native_head)
                        clip_rps.append(rp3_c)
                    probs3 = _parse_raw_prob_multiclass(
                        p, tool=tool, native_head=native_head, clip_raw_preds_3=clip_rps
                    )
                    ok.append(int(np.argmax(probs3)) == int(y))
                else:
                    ok.append(False)
            ok_arr = np.asarray(ok, dtype=bool)
            if ok_arr.sum() >= 3:
                is_low_err = ok_arr

        all_spatial: list[np.ndarray] = []
        low_pixel: list[np.ndarray] = []
        low_fw: list[np.ndarray] = []

        for r, low_flag in zip(h_rows, is_low_err):
            clips = list(r.get('clip_keys') or [])
            if not clips:
                continue
            for ck in clips:
                mp = _load_map(tool, str(ck))
                pm_01, _, fw, _, _, _ = _extract_head_from_map_npz(mp, native_head)
                fw_sim = _frame_weights_to_simplex(fw)
                all_spatial.append(pm_01.mean(axis=0))
                if low_flag:
                    low_pixel.append(pm_01)
                    low_fw.append(fw_sim)

        if not all_spatial:
            mean_pm = np.zeros((_TARGET_T, _MAP_HW, _MAP_HW), dtype=np.float32)
            spatial_mean = np.zeros((_MAP_HW, _MAP_HW), dtype=np.float32)
            std_pm = np.full((_MAP_HW, _MAP_HW), float(min_std), dtype=np.float32)
            mean_fw = np.full((_TARGET_T,), 1.0 / _TARGET_T, dtype=np.float32)
        else:
            all_sp_arr = np.stack(all_spatial, axis=0)
            std_pm = np.maximum(all_sp_arr.std(axis=0), float(min_std)).astype(np.float32)
            if low_pixel:
                mean_pm = np.stack(low_pixel, axis=0).mean(axis=0).astype(np.float32)
                mean_fw = np.stack(low_fw, axis=0).mean(axis=0).astype(np.float32)
            else:
                mean_pm = np.repeat(all_sp_arr.mean(axis=0)[None, :, :], _TARGET_T, axis=0).astype(np.float32)
                mean_fw = np.full((_TARGET_T,), 1.0 / _TARGET_T, dtype=np.float32)
            spatial_mean = mean_pm.mean(axis=0).astype(np.float32)

        prototypes[(tool, native_head)] = {
            'mean_pixel_map': mean_pm,
            'spatial_mean_pixel_map': spatial_mean,
            'std_pixel_map': std_pm,
            'mean_frame_weights': mean_fw,
        }
    return prototypes


def load_prototypes_npz(path: str | Path, tool: str, min_std: float = 0.05) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Load precomputed Subagent A prototype archive into the (tool, native_head) dict format."""
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    with np.load(Path(path), allow_pickle=False) as d:
        head_names = [str(h) for h in np.asarray(d['head_names']).tolist()]
        mean_pm_all = np.asarray(d['mean_pixel_map'], dtype=np.float32)
        spatial_all = (
            np.asarray(d['spatial_mean_pixel_map'], dtype=np.float32)
            if 'spatial_mean_pixel_map' in d.files
            else (mean_pm_all.mean(axis=1) if mean_pm_all.ndim == 4 else mean_pm_all)
        )
        std_all = np.asarray(d['std_pixel_map'], dtype=np.float32)
        fw_all = np.asarray(d['mean_frame_weights'], dtype=np.float32)
        for i, h in enumerate(head_names):
            m = mean_pm_all[i]
            sp = spatial_all[i] if spatial_all.ndim == 3 else m.mean(axis=0)
            st = np.maximum(std_all[i], float(min_std))
            # Handle uint8-scaled [0, 255] prototypes gracefully if ever encountered
            if float(np.max(sp)) > 1.5:
                m = m / 255.0
                sp = sp / 255.0
                st = np.maximum(st / 255.0, float(min_std))
            if m.ndim == 2:
                m = np.repeat(m[None, :, :], _TARGET_T, axis=0)
            out[(str(tool), h)] = {
                'mean_pixel_map': m.astype(np.float32),
                'spatial_mean_pixel_map': sp.astype(np.float32),
                'std_pixel_map': st.astype(np.float32),
                'mean_frame_weights': _frame_weights_to_simplex(_normalize_frame_weights(fw_all[i])),
            }
    return out


def save_prototypes_npz(
    path: str | Path,
    prototypes: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    tool: str,
) -> None:
    """Persist prototypes for a tool in the shared compressed .npz schema."""
    entries = [(h, v) for (t, h), v in sorted(prototypes.items()) if t == tool]
    if not entries:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        head_names=np.array([h for h, _ in entries]),
        mean_pixel_map=np.stack([v['mean_pixel_map'] for _, v in entries], axis=0).astype(np.float16),
        spatial_mean_pixel_map=np.stack([v['spatial_mean_pixel_map'] for _, v in entries], axis=0).astype(np.float16),
        std_pixel_map=np.stack([v['std_pixel_map'] for _, v in entries], axis=0).astype(np.float16),
        mean_frame_weights=np.stack([v['mean_frame_weights'] for _, v in entries], axis=0).astype(np.float16),
    )


def serialize_prototypes(prototypes: Mapping[tuple[str, str], Mapping[str, np.ndarray]] | None) -> dict[str, dict[str, Any]]:
    """Serialize prototypes to a checkpoint-safe dict of float16 arrays."""
    if not prototypes:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for (tool, head), v in prototypes.items():
        out[_head_key_str(tool, head)] = {
            'mean_pixel_map': np.asarray(v['mean_pixel_map'], dtype=np.float16),
            'spatial_mean_pixel_map': np.asarray(v['spatial_mean_pixel_map'], dtype=np.float16),
            'std_pixel_map': np.asarray(v['std_pixel_map'], dtype=np.float16),
            'mean_frame_weights': np.asarray(v['mean_frame_weights'], dtype=np.float16),
        }
    return out


def deserialize_prototypes(data: Mapping[str, Mapping[str, Any]] | None) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    if not data:
        return {}
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for k, v in data.items():
        tool, head = str(k).split('::', 1)
        out[(tool, head)] = {
            'mean_pixel_map': np.asarray(v['mean_pixel_map'], dtype=np.float32),
            'spatial_mean_pixel_map': np.asarray(v['spatial_mean_pixel_map'], dtype=np.float32),
            'std_pixel_map': np.asarray(v['std_pixel_map'], dtype=np.float32),
            'mean_frame_weights': np.asarray(v['mean_frame_weights'], dtype=np.float32),
        }
    return out


def build_prompt_text(row: Mapping[str, Any]) -> str:
    """Build canonical structured prompt for BiomedBERT task/tool conditioning."""
    views = row.get('view_labels') or []
    uniq_views = sorted({str(v).strip() for v in views if v is not None and str(v).strip()})
    views_str = ', '.join(uniq_views) if uniq_views else 'any'
    return (
        f"Tool: {row['tool']} | Task: {row['task_id']} ({row['native_head']}) | "
        f"Type: {row['task_type']} | Target views: {views_str}"
    )


def _upsample_map_14_to_112(arr: np.ndarray) -> np.ndarray:
    """Bilinearly upsample (T, 14, 14) -> (T, 112, 112) float32."""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(1)
    up = F.interpolate(t, size=(_TARGET_HW, _TARGET_HW), mode='bilinear', align_corners=False)
    return up.squeeze(1).numpy()


class _BoundedLRU:
    def __init__(self, maxsize: int = 256):
        self.maxsize = int(maxsize)
        self._store: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any:
        if self.maxsize <= 0 or key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: Any, value: Any) -> None:
        if self.maxsize <= 0:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)


class HeatmapCorrectionDataset(Dataset):
    """Dataset for heatmap-driven neural error correction supporting input modes I0-I4 and variable video counts."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        cache_dir: str | Path,
        *,
        input_mode: str = 'I4_proto_diff',
        frame_sampling: str = 'all_16',
        normalizer: TaskNormalizer | None = None,
        prototypes: Mapping[tuple[str, str], Mapping[str, np.ndarray]] | None = None,
        is_train: bool = False,
        max_videos: int = 6,
        overlay_alpha: float = 0.45,
        video_dropout_p: float = 0.15,
        seed: int = 20261122,
        ram_cache_size: int = 1024,
        skip_visual: bool = False,
        preloaded_frames: Mapping[str, np.ndarray] | None = None,
        preloaded_maps: Mapping[tuple[str, str], dict[str, np.ndarray]] | None = None,
    ):
        if input_mode not in INPUT_MODES:
            raise ValueError(f'Unknown input_mode {input_mode!r}; expected one of {INPUT_MODES}')
        if frame_sampling not in FRAME_SAMPLING_MODES:
            raise ValueError(f'Unknown frame_sampling {frame_sampling!r}; expected one of {FRAME_SAMPLING_MODES}')
        self.rows = list(rows)
        self.cache_dir = Path(cache_dir)
        self.input_mode = input_mode
        self.frame_sampling = frame_sampling
        self.in_channels = INPUT_MODE_CHANNELS[input_mode]
        self.normalizer = normalizer if normalizer is not None else TaskNormalizer()
        self.prototypes = dict(prototypes) if prototypes is not None else {}
        self.is_train = bool(is_train)
        self.max_videos = max(1, int(max_videos))
        self.overlay_alpha = float(overlay_alpha)
        self.video_dropout_p = float(video_dropout_p)
        self.seed = int(seed)
        self.skip_visual = bool(skip_visual)
        self._preloaded_frames = preloaded_frames
        self._preloaded_maps = preloaded_maps
        self._frame_cache = _BoundedLRU(ram_cache_size)
        self._map_cache = _BoundedLRU(max(ram_cache_size, 2048))
        self._shuf_donors = self._build_shuffle_donors() if input_mode in SHUFFLED_HEATMAP_MODES else None

    def _build_shuffle_donors(self) -> list[int]:
        """Deterministically assign each sample a different same-(tool, native_head) donor for causal control."""
        n = len(self.rows)
        donors = list(range(n))
        rng = np.random.default_rng(self.seed + 104729)
        by_head: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, r in enumerate(self.rows):
            by_head[_head_key(r['tool'], r['native_head'])].append(i)

        for _, idxs in sorted(by_head.items()):
            if len(idxs) >= 2:
                # Deterministic cyclic shift of a random permutation -> guaranteed derangement (never self)
                perm = [idxs[int(k)] for k in rng.permutation(len(idxs))]
                for pos, src_i in enumerate(perm):
                    donors[src_i] = perm[(pos + 1) % len(perm)]
            elif n >= 2:
                i = idxs[0]
                donors[i] = (i + 1) % n
            else:
                donors[idxs[0]] = -1  # Single-sample fallback: flip heatmap spatially & temporally
        return donors

    def __len__(self) -> int:
        return len(self.rows)

    def _load_frames(self, clip_key: str) -> np.ndarray:
        if self._preloaded_frames is not None and clip_key in self._preloaded_frames:
            return self._preloaded_frames[clip_key]
        cached = self._frame_cache.get(clip_key)
        if cached is not None:
            return cached
        path = self.cache_dir / 'frames' / f'{clip_key}.npz'
        with np.load(path, allow_pickle=False) as d:
            arr = np.asarray(d['frames_u8'], dtype=np.uint8)
        if arr.ndim == 3:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.shape != (_TARGET_T, _TARGET_HW, _TARGET_HW, 3):
            t = torch.from_numpy(arr.transpose(3, 0, 1, 2).astype(np.float32)).unsqueeze(0)
            t = F.interpolate(t, size=(_TARGET_T, _TARGET_HW, _TARGET_HW), mode='trilinear', align_corners=False)
            arr = np.clip(t[0].numpy().transpose(1, 2, 3, 0), 0, 255).astype(np.uint8)
        self._frame_cache.put(clip_key, arr)
        return arr

    def _load_map_file(self, tool: str, clip_key: str) -> dict[str, np.ndarray]:
        ck = (tool, clip_key)
        if self._preloaded_maps is not None and ck in self._preloaded_maps:
            return self._preloaded_maps[ck]
        cached = self._map_cache.get(ck)
        if cached is not None:
            return cached
        path = self.cache_dir / 'maps' / tool / f'{clip_key}.npz'
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        self._map_cache.put(ck, data)
        return data

    def _select_clips(self, row: Mapping[str, Any], rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
        clips = [str(c) for c in (row.get('clip_keys') or [])]
        if not clips:
            raise ValueError(f"Row {row.get('sample_id')} has empty clip_keys")
        raw_w = row.get('video_weights')
        if raw_w is not None and len(raw_w) == len(clips):
            weights = np.asarray(raw_w, dtype=np.float32)
            weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
            weights = np.clip(weights, 0.0, None)
        else:
            weights = np.ones(len(clips), dtype=np.float32)
        if float(weights.sum()) <= 1e-8:
            weights = np.ones(len(clips), dtype=np.float32)
        weights = weights / float(weights.sum())

        idxs = np.arange(len(clips))
        # Cap to max_videos
        if len(idxs) > self.max_videos:
            if self.is_train:
                # Always keep top-weight video plus random sample of remaining
                top_i = int(np.argmax(weights))
                rem = np.array([i for i in idxs if i != top_i])
                chosen_rem = rng.choice(rem, size=self.max_videos - 1, replace=False)
                idxs = np.sort(np.concatenate([[top_i], chosen_rem]))
            else:
                order = np.argsort(-weights, kind='stable')[:self.max_videos]
                idxs = np.sort(order)

        # Online train-only random video dropout (keep >= 1 video)
        if self.is_train and len(idxs) > 1 and self.video_dropout_p > 0.0:
            keep = rng.random(len(idxs)) >= self.video_dropout_p
            if not keep.any():
                keep[int(rng.integers(0, len(idxs)))] = True
            idxs = idxs[keep]

        sel_clips = [clips[int(i)] for i in idxs]
        sel_w = weights[idxs]
        sel_w = sel_w / max(float(sel_w.sum()), 1e-8)
        return sel_clips, sel_w.astype(np.float32)

    def _get_prototype(self, tool: str, native_head: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        proto = self.prototypes.get(_head_key(tool, native_head))
        if proto is None:
            return (
                np.zeros((_MAP_HW, _MAP_HW), dtype=np.float32),
                np.full((_MAP_HW, _MAP_HW), 0.25, dtype=np.float32),
                np.full((_TARGET_T,), 1.0 / _TARGET_T, dtype=np.float32),
            )
        return (
            np.asarray(proto['spatial_mean_pixel_map'], dtype=np.float32),
            np.maximum(np.asarray(proto['std_pixel_map'], dtype=np.float32), 0.05),
            np.asarray(proto['mean_frame_weights'], dtype=np.float32),
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        tool = str(row['tool'])
        task_id = str(row['task_id'])
        native_head = str(row['native_head'])
        task_type = str(row['task_type'])
        if task_type not in TASK_TYPE_TO_ID:
            raise ValueError(f'Unsupported task_type: {task_type}')

        # Per-call RNG for train augmentations (PyTorch worker seed varies cleanly across epochs/workers)
        if self.is_train:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        else:
            rng = np.random.default_rng(self.seed + index)

        sel_clips, vid_weights = self._select_clips(row, rng)
        proto_spatial, proto_std, proto_fw = self._get_prototype(tool, native_head)

        # Optional shuffled donor clips for I0_shuf_heatmap / I1_shuf_only
        donor_clips: list[str] | None = None
        donor_weights: np.ndarray | None = None
        donor_tool = tool
        donor_head = native_head
        flip_self_hmap = False
        if self.input_mode in SHUFFLED_HEATMAP_MODES:
            d_idx = self._shuf_donors[index]
            if d_idx >= 0:
                d_row = self.rows[d_idx]
                donor_tool = str(d_row['tool'])
                donor_head = str(d_row['native_head'])
                d_clips_all = [str(c) for c in (d_row.get('clip_keys') or [])]
                d_w_all = d_row.get('video_weights')
                if d_w_all is not None and len(d_w_all) == len(d_clips_all):
                    dw = np.clip(np.nan_to_num(np.asarray(d_w_all, dtype=np.float32)), 0.0, None)
                else:
                    dw = np.ones(len(d_clips_all), dtype=np.float32)
                dw = dw / max(float(dw.sum()), 1e-8)
                donor_clips = [d_clips_all[j % len(d_clips_all)] for j in range(len(sel_clips))]
                donor_weights = np.array([dw[j % len(dw)] for j in range(len(sel_clips))], dtype=np.float32)
                donor_weights = donor_weights / max(float(donor_weights.sum()), 1e-8)
            else:
                flip_self_hmap = True

        vid_tensors: list[np.ndarray] = []
        vp_list: list[np.ndarray] = []
        fw_list: list[np.ndarray] = []
        fpd_list: list[np.ndarray] = []
        rp_z_list: list[np.ndarray] = []
        rl_list: list[np.ndarray] = []
        scale_list: list[np.ndarray] = []

        norm_mean, norm_std = self.normalizer.get(tool, native_head) if task_type == 'regression' else (0.0, 1.0)

        for v_i, ck in enumerate(sel_clips):
            mp = self._load_map_file(tool, ck)
            pm_01, scale_stats, fw_raw, rp3, rl3, vp11 = _extract_head_from_map_npz(mp, native_head)
            vw_scalar = float(vid_weights[v_i])

            if self.skip_visual:
                tensor = np.zeros((self.in_channels, 1, 1, 1), dtype=np.float32)
                fw_out = np.zeros(1, dtype=np.float32)
                fpd_out = np.zeros(1, dtype=np.float32)
                scale_out = np.zeros(3, dtype=np.float32)
            else:
                need_rgb = self.input_mode not in HEATMAP_ONLY_MODES
                frames_u8 = self._load_frames(ck).copy() if need_rgb else np.zeros((_TARGET_T, _TARGET_HW, _TARGET_HW, 3), dtype=np.uint8)

                # Replace heatmap source if shuffled causal control
                if self.input_mode in SHUFFLED_HEATMAP_MODES:
                    if donor_clips is not None:
                        d_mp = self._load_map_file(donor_tool, donor_clips[v_i])
                        pm_01, scale_stats, fw_raw, _, _, _ = _extract_head_from_map_npz(d_mp, donor_head)
                        vw_scalar = float(donor_weights[v_i])
                    elif flip_self_hmap:
                        pm_01 = pm_01[::-1, ::-1, ::-1].copy()
                        fw_raw = fw_raw[::-1].copy()

                # Train-only lightweight augmentations
                shift = 0
                if self.is_train:
                    # 1. Cyclic temporal roll preserving cardiac phase order & exact frame-heatmap alignment
                    shift = int(rng.integers(0, _TARGET_T))
                    if shift > 0:
                        if need_rgb:
                            frames_u8 = np.roll(frames_u8, shift=shift, axis=0)
                        pm_01 = np.roll(pm_01, shift=shift, axis=0)
                        fw_raw = np.roll(fw_raw, shift=shift, axis=0)
                    # 2. Tiny intensity/contrast jitter on RGB frames ONLY (never corrupts heatmaps)
                    if need_rgb:
                        alpha_j = float(rng.uniform(0.92, 1.08))
                        beta_j = float(rng.uniform(-8.0, 8.0))
                        frames_f = np.clip(frames_u8.astype(np.float32) * alpha_j + beta_j, 0.0, 255.0)
                    else:
                        frames_f = frames_u8.astype(np.float32)
                else:
                    frames_f = frames_u8.astype(np.float32)

                if need_rgb:
                    rgb_01 = frames_f / 255.0  # (16, 112, 112, 3)
                    rgb_norm = (rgb_01.transpose(3, 0, 1, 2) - IMAGENET_MEAN) / IMAGENET_STD  # (3, 16, 112, 112)
                else:
                    rgb_01 = None
                    rgb_norm = None

                fw_simplex = _frame_weights_to_simplex(fw_raw)
                fw_unit = _frame_weights_to_unit_channel(fw_raw)
                fw_proto_diff = (fw_simplex - proto_fw).astype(np.float32)

                if self.input_mode == 'I0_no_heatmap':
                    tensor = rgb_norm.astype(np.float32)
                    fw_out = np.zeros(_TARGET_T, dtype=np.float32)
                    fpd_out = np.zeros(_TARGET_T, dtype=np.float32)
                    scale_out = np.zeros(3, dtype=np.float32)
                elif self.input_mode == 'I0_zero_heatmap':
                    zeros_5 = np.zeros((5, _TARGET_T, _TARGET_HW, _TARGET_HW), dtype=np.float32)
                    tensor = np.concatenate([rgb_norm, zeros_5], axis=0).astype(np.float32)
                    fw_out = np.zeros(_TARGET_T, dtype=np.float32)
                    fpd_out = np.zeros(_TARGET_T, dtype=np.float32)
                    scale_out = np.zeros(3, dtype=np.float32)
                elif self.input_mode in ('I1_heatmap_only', 'I1_shuf_only'):
                    pm_up = _upsample_map_14_to_112(pm_01)[None, ...]  # (1, 16, 112, 112)
                    temp_ch = np.broadcast_to(fw_unit[None, :, None, None], (1, _TARGET_T, _TARGET_HW, _TARGET_HW)).copy()
                    vw_ch = np.full((1, _TARGET_T, _TARGET_HW, _TARGET_HW), vw_scalar, dtype=np.float32)
                    tensor = np.concatenate([pm_up, temp_ch, vw_ch], axis=0).astype(np.float32)
                    fw_out = fw_simplex
                    fpd_out = np.zeros(_TARGET_T, dtype=np.float32)
                    scale_out = scale_stats
                elif self.input_mode == 'I1_proto_only':
                    pm_up = _upsample_map_14_to_112(pm_01)[None, ...]
                    temp_ch = np.broadcast_to(fw_unit[None, :, None, None], (1, _TARGET_T, _TARGET_HW, _TARGET_HW)).copy()
                    vw_ch = np.full((1, _TARGET_T, _TARGET_HW, _TARGET_HW), vw_scalar, dtype=np.float32)
                    proto_res_14 = (pm_01 - proto_spatial[None, :, :]).astype(np.float32)
                    proto_z_14 = (np.clip(proto_res_14 / proto_std[None, :, :], -4.0, 4.0) / 4.0).astype(np.float32)
                    proto_res_up = _upsample_map_14_to_112(proto_res_14)[None, ...]
                    proto_z_up = _upsample_map_14_to_112(proto_z_14)[None, ...]
                    tensor = np.concatenate([pm_up, temp_ch, vw_ch, proto_res_up, proto_z_up], axis=0).astype(np.float32)
                    fw_out = fw_simplex
                    fpd_out = fw_proto_diff
                    scale_out = scale_stats
                elif self.input_mode == 'I2_overlay':
                    pm_up = _upsample_map_14_to_112(pm_01)  # (16, 112, 112)
                    heat_rgb = turbo_colormap(pm_up)  # (16, 112, 112, 3)
                    blended = (1.0 - self.overlay_alpha) * rgb_01 + self.overlay_alpha * heat_rgb
                    tensor = ((blended.transpose(3, 0, 1, 2) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
                    fw_out = fw_simplex
                    fpd_out = np.zeros(_TARGET_T, dtype=np.float32)
                    scale_out = scale_stats
                elif self.input_mode == 'I3_decoupled':
                    pm_up = _upsample_map_14_to_112(pm_01)[None, ...]
                    temp_ch = np.broadcast_to(fw_unit[None, :, None, None], (1, _TARGET_T, _TARGET_HW, _TARGET_HW)).copy()
                    vw_ch = np.full((1, _TARGET_T, _TARGET_HW, _TARGET_HW), vw_scalar, dtype=np.float32)
                    tensor = np.concatenate([rgb_norm, pm_up, temp_ch, vw_ch], axis=0).astype(np.float32)
                    fw_out = fw_simplex
                    fpd_out = np.zeros(_TARGET_T, dtype=np.float32)
                    scale_out = scale_stats
                else:
                    # I4_proto_diff, I5_proto_phase_seg, or I0_shuf_heatmap
                    pm_up = _upsample_map_14_to_112(pm_01)[None, ...]
                    temp_ch = np.broadcast_to(fw_unit[None, :, None, None], (1, _TARGET_T, _TARGET_HW, _TARGET_HW)).copy()
                    vw_ch = np.full((1, _TARGET_T, _TARGET_HW, _TARGET_HW), vw_scalar, dtype=np.float32)
                    proto_res_14 = (pm_01 - proto_spatial[None, :, :]).astype(np.float32)
                    proto_z_14 = (np.clip(proto_res_14 / proto_std[None, :, :], -4.0, 4.0) / 4.0).astype(np.float32)
                    proto_res_up = _upsample_map_14_to_112(proto_res_14)[None, ...]
                    proto_z_up = _upsample_map_14_to_112(proto_z_14)[None, ...]
                    tensor = np.concatenate(
                        [rgb_norm, pm_up, temp_ch, vw_ch, proto_res_up, proto_z_up], axis=0
                    ).astype(np.float32)
                    if self.input_mode in ('I5_proto_phase_seg', 'I5_shuf_phase_seg'):
                        ps_path = self.cache_dir / 'maps/phase_seg' / f'{ck}.npz'
                        if ps_path.is_file():
                            with np.load(ps_path, allow_pickle=False) as ps:
                                lv_14 = ps['lv_mask_u8'].astype(np.float32) / 255.0  # (16, 14, 14)
                                phase_16 = ps['ed_es_signal'].astype(np.float32)  # (16,) in [-1, 1]
                            if self.is_train and shift > 0:
                                lv_14 = np.roll(lv_14, shift=shift, axis=0)
                                phase_16 = np.roll(phase_16, shift=shift, axis=0)
                            lv_up = _upsample_map_14_to_112(lv_14)[None, ...]
                            ph_ch = np.broadcast_to(phase_16[None, :, None, None], (1, _TARGET_T, _TARGET_HW, _TARGET_HW)).copy()
                        else:
                            lv_up = np.zeros((1, _TARGET_T, _TARGET_HW, _TARGET_HW), dtype=np.float32)
                            ph_ch = np.zeros((1, _TARGET_T, _TARGET_HW, _TARGET_HW), dtype=np.float32)
                        tensor = np.concatenate([tensor, lv_up, ph_ch], axis=0).astype(np.float32)
                    fw_out = fw_simplex
                    fpd_out = fw_proto_diff
                    scale_out = scale_stats

                tensor, fw_out, fpd_out = apply_frame_sampling(
                    tensor, fw_out, fpd_out, fw_simplex, self.frame_sampling
                )

            # Standardize per-clip raw prediction for regression so cross-tool scales are O(1)
            rp_z = rp3.copy()
            if task_type == 'regression':
                rp_z[0] = float(np.clip((rp3[0] - norm_mean) / norm_std, -10.0, 10.0))
                rp_z[1:] = 0.0
            else:
                rp_z = np.clip(rp3, -10.0, 10.0)
            rl_clean = np.clip(rl3, -15.0, 15.0)

            vid_tensors.append(tensor)
            vp_list.append(vp11)
            fw_list.append(fw_out)
            fpd_list.append(fpd_out)
            rp_z_list.append(rp_z)
            rl_list.append(rl_clean)
            scale_list.append(scale_out)

        # Study-level raw anchor locked to study_raw_pred so delta=0 -> exact no_op
        study_raw = row.get('study_raw_pred')
        study_raw_phys = np.zeros(3, dtype=np.float32)
        study_raw_anchor = np.zeros(3, dtype=np.float32)
        target_reg_z = 0.0
        target_reg_phys = 0.0
        target_cls = -100

        if task_type == 'regression':
            if study_raw is None or not np.isfinite(float(study_raw)):
                # Fallback to weighted mean of clip predictions
                c_raws = [float(x[0]) * norm_std + norm_mean for x in rp_z_list]
                raw_val = float(np.sum(np.asarray(c_raws) * vid_weights))
            else:
                raw_val = float(study_raw)
            raw_z = float((raw_val - norm_mean) / norm_std)
            study_raw_phys[0] = raw_val
            study_raw_anchor[0] = raw_z
            if row.get('target_value') is not None and np.isfinite(float(row['target_value'])):
                target_reg_phys = float(row['target_value'])
                target_reg_z = float((target_reg_phys - norm_mean) / norm_std)
        elif task_type == 'binary':
            if study_raw is None:
                p_raw = _parse_raw_prob_binary(
                    float(np.sum(np.asarray([x[0] for x in rp_z_list]) * vid_weights)),
                    native_head=native_head,
                )
            else:
                p_raw = _parse_raw_prob_binary(study_raw, native_head=native_head)
            z_raw = float(np.log(p_raw / (1.0 - p_raw)))
            study_raw_phys[0] = p_raw
            study_raw_anchor[0] = z_raw
            if row.get('target_class') is not None:
                target_cls = int(row['target_class'])
        else:
            p_raw = _parse_raw_prob_multiclass(
                study_raw,
                tool=tool,
                native_head=native_head,
                clip_raw_preds_3=rp_z_list,
                video_weights=vid_weights,
            )
            log_p = np.log(np.clip(p_raw, 1e-5, 1.0))
            z_raw = (log_p - float(log_p.mean())).astype(np.float32)
            study_raw_phys[:] = p_raw
            study_raw_anchor[:] = z_raw
            if row.get('target_class') is not None:
                target_cls = int(row['target_class'])

        return {
            'video_tensor': torch.from_numpy(np.stack(vid_tensors, axis=0)),  # (V, C, T, 112, 112)
            'video_weights': torch.from_numpy(vid_weights),  # (V,)
            'view_probs': torch.from_numpy(np.stack(vp_list, axis=0)),  # (V, 11)
            'frame_weights': torch.from_numpy(np.stack(fw_list, axis=0)),  # (V, 16)
            'frame_proto_diff': torch.from_numpy(np.stack(fpd_list, axis=0)),  # (V, 16)
            'clip_raw_z': torch.from_numpy(np.stack(rp_z_list, axis=0)),  # (V, 3)
            'clip_raw_logits': torch.from_numpy(np.stack(rl_list, axis=0)),  # (V, 3)
            'pixel_scale_stats': torch.from_numpy(np.stack(scale_list, axis=0)),  # (V, 3)
            'study_raw_anchor': torch.from_numpy(study_raw_anchor),  # (3,)
            'study_raw_phys': torch.from_numpy(study_raw_phys),  # (3,)
            'target_reg_z': torch.tensor(target_reg_z, dtype=torch.float32),
            'target_reg_phys': torch.tensor(target_reg_phys, dtype=torch.float32),
            'target_cls': torch.tensor(target_cls, dtype=torch.long),
            'task_type_id': torch.tensor(TASK_TYPE_TO_ID[task_type], dtype=torch.long),
            'norm_mean': torch.tensor(norm_mean, dtype=torch.float32),
            'norm_std': torch.tensor(norm_std, dtype=torch.float32),
            'prompt_text': build_prompt_text(row),
            'meta': {
                'sample_id': str(row['sample_id']),
                'track': str(row.get('track', '')),
                'split': str(row.get('split', '')),
                'patient_key': str(row['patient_key']),
                'study_key': str(row.get('study_key', '')),
                'tool': tool,
                'task_id': task_id,
                'native_head': native_head,
                'task_type': task_type,
                'gran_level': str(row.get('gran_level', 'single')),
                'clip_keys': sel_clips,
            },
        }


def collate_heatmap_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-video-count samples by padding V to V_max with a boolean video_mask."""
    bsz = len(batch)
    v_max = max(int(item['video_tensor'].shape[0]) for item in batch)
    c_in, t_len, h, w = batch[0]['video_tensor'].shape[1:]

    video_tensor = torch.zeros((bsz, v_max, c_in, t_len, h, w), dtype=torch.float32)
    video_mask = torch.zeros((bsz, v_max), dtype=torch.bool)
    video_weights = torch.zeros((bsz, v_max), dtype=torch.float32)
    view_probs = torch.zeros((bsz, v_max, 11), dtype=torch.float32)
    frame_weights = torch.zeros((bsz, v_max, t_len), dtype=torch.float32)
    frame_proto_diff = torch.zeros((bsz, v_max, t_len), dtype=torch.float32)
    clip_raw_z = torch.zeros((bsz, v_max, 3), dtype=torch.float32)
    clip_raw_logits = torch.zeros((bsz, v_max, 3), dtype=torch.float32)
    pixel_scale_stats = torch.zeros((bsz, v_max, 3), dtype=torch.float32)

    for i, item in enumerate(batch):
        v = int(item['video_tensor'].shape[0])
        video_tensor[i, :v] = item['video_tensor']
        video_mask[i, :v] = True
        video_weights[i, :v] = item['video_weights']
        view_probs[i, :v] = item['view_probs']
        frame_weights[i, :v] = item['frame_weights']
        frame_proto_diff[i, :v] = item['frame_proto_diff']
        clip_raw_z[i, :v] = item['clip_raw_z']
        clip_raw_logits[i, :v] = item['clip_raw_logits']
        pixel_scale_stats[i, :v] = item['pixel_scale_stats']

    return {
        'video_tensor': video_tensor,
        'video_mask': video_mask,
        'video_weights': video_weights,
        'view_probs': view_probs,
        'frame_weights': frame_weights,
        'frame_proto_diff': frame_proto_diff,
        'clip_raw_z': clip_raw_z,
        'clip_raw_logits': clip_raw_logits,
        'pixel_scale_stats': pixel_scale_stats,
        'study_raw_anchor': torch.stack([item['study_raw_anchor'] for item in batch], dim=0),
        'study_raw_phys': torch.stack([item['study_raw_phys'] for item in batch], dim=0),
        'target_reg_z': torch.stack([item['target_reg_z'] for item in batch], dim=0),
        'target_reg_phys': torch.stack([item['target_reg_phys'] for item in batch], dim=0),
        'target_cls': torch.stack([item['target_cls'] for item in batch], dim=0),
        'task_type_id': torch.stack([item['task_type_id'] for item in batch], dim=0),
        'norm_mean': torch.stack([item['norm_mean'] for item in batch], dim=0),
        'norm_std': torch.stack([item['norm_std'] for item in batch], dim=0),
        'prompt_text': [item['prompt_text'] for item in batch],
        'meta': [item['meta'] for item in batch],
    }
