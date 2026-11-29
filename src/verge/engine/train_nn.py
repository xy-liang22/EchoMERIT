"""Unified neural training, 5-fold patient-grouped OOF CV, fold merging, and evaluation CLI."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..common import load_paths, write_json
from ..metrics import (
    classification,
    classification_multiclass,
    net_flip_metrics,
    paired_value_bootstrap,
    regression,
    selective,
)
from ..models.dataset import (
    FRAME_SAMPLING_MODES,
    HEATMAP_ONLY_MODES,
    INPUT_MODES,
    INPUT_MODE_CHANNELS,
    PROTOTYPE_MODES,
    HeatmapCorrectionDataset,
    TaskNormalizer,
    assert_patient_disjoint,
    build_prompt_text,
    collate_heatmap_batch,
    compute_task_prototypes,
    deserialize_prototypes,
    load_manifest_jsonl,
    make_patient_group_folds,
    preload_cache_to_ram,
    serialize_prototypes,
)
from ..models.neural import (
    BACKBONE_NAMES,
    INIT_MODES,
    MODEL_NAMES,
    BiomedBertPromptCache,
    CorrectionLoss,
    build_model,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(_sanitize_json(row), allow_nan=False) + '\n')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=(device.type == 'cuda'))
        else:
            out[k] = v
    return out


def _filter_rows(
    rows: Sequence[dict[str, Any]],
    *,
    tool: str | None = None,
    task_id: str | None = None,
    native_head: str | None = None,
    gran_level: str | None = None,
) -> list[dict[str, Any]]:
    tool_set = {t.strip() for t in tool.split(',') if t.strip()} if tool else None
    task_set = {t.strip() for t in task_id.split(',') if t.strip()} if task_id else None
    head_set = {t.strip() for t in native_head.split(',') if t.strip()} if native_head else None
    gran_set = {t.strip() for t in gran_level.split(',') if t.strip()} if gran_level else None
    kept = []
    for r in rows:
        if tool_set and str(r.get('tool')) not in tool_set:
            continue
        if task_set and str(r.get('task_id')) not in task_set:
            continue
        if head_set and str(r.get('native_head')) not in head_set:
            continue
        if gran_set and str(r.get('gran_level', 'single')) not in gran_set:
            continue
        kept.append(r)
    return kept


def load_split_manifests(
    cache_dir: Path,
    *,
    tracks: str = 'auto',
    manifest_train: str | None = None,
    manifest_val: str | None = None,
    manifest_test: str | None = None,
    eval_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train, val, and (ONLY if eval_test=True) test manifests from cache_dir/manifests."""
    mdir = cache_dir / 'manifests'
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    if manifest_train:
        train_rows = load_manifest_jsonl(manifest_train)
        if manifest_val:
            val_rows = load_manifest_jsonl(manifest_val)
        if eval_test and manifest_test:
            test_rows = load_manifest_jsonl(manifest_test)
        return train_rows, val_rows, test_rows

    if tracks == 'auto':
        train_files = sorted(mdir.glob('*_train.jsonl'))
        track_list = [p.name[:-len('_train.jsonl')] for p in train_files]
    else:
        track_list = [t.strip() for t in tracks.split(',') if t.strip()]

    if not track_list:
        raise FileNotFoundError(f'No training manifests found in {mdir}')

    for tr in track_list:
        tr_p = mdir / f'{tr}_train.jsonl'
        va_p = mdir / f'{tr}_val.jsonl'
        if not tr_p.is_file():
            raise FileNotFoundError(f'Missing train manifest: {tr_p}')
        train_rows.extend(load_manifest_jsonl(tr_p))
        if va_p.is_file():
            val_rows.extend(load_manifest_jsonl(va_p))
        if eval_test:
            te_p = mdir / f'{tr}_test.jsonl'
            if te_p.is_file():
                test_rows.extend(load_manifest_jsonl(te_p))
    return train_rows, val_rows, test_rows


def _apply_risk_gate_row(row: Mapping[str, Any], tau_bin: float, tau_mc: float) -> tuple[Any, bool, float]:
    """Gate class decision flips by error_risk > tau while preserving probability calibration on non-flips."""
    ttype = row['task_type']
    if ttype == 'regression':
        return row['corrected_pred'], False, 0.0
    risk = float(row.get('error_risk', 0.0))
    if ttype == 'binary':
        p_raw = float(row['raw_pred'])
        p_corr = float(row['corrected_pred'])
        raw_cls = int(p_raw >= 0.5)
        corr_cls = int(p_corr >= 0.5)
        if corr_cls != raw_cls and risk <= tau_bin:
            return p_raw, True, float(tau_bin)
        return p_corr, False, float(tau_bin)
    # multiclass
    p_raw_m = [float(x) for x in row['raw_pred']]
    p_corr_m = [float(x) for x in row['corrected_pred']]
    if int(np.argmax(p_corr_m)) != int(np.argmax(p_raw_m)) and risk <= tau_mc:
        return p_raw_m, True, float(tau_mc)
    return p_corr_m, False, float(tau_mc)


def calibrate_risk_gate_thresholds(
    oof_rows: Sequence[Mapping[str, Any]],
    *,
    max_harm_flip_rate: float = 0.05,
) -> dict[str, float]:
    """Tune binary and multiclass risk-gate thresholds strictly on OOF Train predictions."""
    grid = [round(i * 0.05, 2) for i in range(21)]  # 0.00 .. 1.00
    taus = {'binary': 0.5, 'multiclass': 0.5}

    for ttype in ('binary', 'multiclass'):
        sub = [r for r in oof_rows if r['task_type'] == ttype and r.get('target_class') is not None]
        if not sub:
            continue
        y_true = np.array([int(r['target_class']) for r in sub], dtype=int)
        p_raw = np.array([r['raw_pred'] for r in sub], dtype=float)
        best_tau = 1.0
        best_score = (-10**9, -10**9, 1.0)
        for tau in grid:
            gated = []
            for r in sub:
                gp, _, _ = _apply_risk_gate_row(r, tau_bin=tau, tau_mc=tau)
                gated.append(gp)
            flips = net_flip_metrics(y_true, p_raw, np.array(gated, dtype=float))
            if flips['harm_flip_rate'] <= max_harm_flip_rate + 1e-12 and flips['net_flips'] > 0:
                score = (flips['net_flips'], -flips['harmed_flips'], tau)
                if score > best_score:
                    best_score = score
                    best_tau = tau
        taus[ttype] = float(best_tau)
    return taus


def apply_risk_gate_to_rows(rows: Sequence[dict[str, Any]], taus: Mapping[str, float]) -> list[dict[str, Any]]:
    tau_b = float(taus.get('binary', 0.5))
    tau_m = float(taus.get('multiclass', 0.5))
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        gp, gated_flag, tau_used = _apply_risk_gate_row(item, tau_bin=tau_b, tau_mc=tau_m)
        item['gated_corrected_pred'] = gp
        item['risk_gate_applied'] = bool(gated_flag)
        item['risk_gate_tau'] = float(tau_used)
        if item['task_type'] == 'binary':
            p_raw = float(item['raw_pred'])
            p_g = float(gp)
            item['corrected_value'] = p_g
            item['delta_y'] = float(p_g - p_raw)
            item['predicted_error'] = float(p_raw - p_g)
            item['corrected_probs'] = [float(1.0 - p_g), p_g]
            item['predicted_class'] = int(p_g >= 0.5)
        elif item['task_type'] == 'multiclass':
            gp_list = [float(x) for x in gp]
            item['corrected_probs'] = gp_list
            item['predicted_class'] = int(np.argmax(gp_list))
        out.append(item)
    return out


def evaluate_predictions(
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_n: int = 1000,
    seed: int = 20261122,
) -> dict[str, Any]:
    """Compute per-task and aggregate regression/binary/multiclass metrics with paired patient bootstrap CIs."""
    by_task: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (str(r['tool']), str(r['task_id']), str(r['native_head']), str(r['task_type']))
        by_task[key].append(r)

    per_task: dict[str, Any] = {}
    reg_dmae, reg_drmse, reg_mae_raw, reg_mae_corr, reg_harm, reg_aurc = [], [], [], [], [], []
    reg_improved_tasks = 0
    reg_total_tasks = 0

    bin_auroc_raw, bin_auroc_corr, bin_f1_raw, bin_f1_corr = [], [], [], []
    bin_ece_raw, bin_ece_corr, bin_brier_raw, bin_brier_corr = [], [], [], []
    bin_helped, bin_harmed, bin_net, bin_gated_net = 0, 0, 0, 0

    mc_auroc_raw, mc_auroc_corr, mc_f1_raw, mc_f1_corr = [], [], [], []
    mc_ece_raw, mc_ece_corr, mc_brier_raw, mc_brier_corr = [], [], [], []
    mc_net, mc_gated_net = 0, 0

    for (tool, task_id, native_head, ttype), t_rows in sorted(by_task.items()):
        tkey = f'{tool}::{task_id}::{native_head}'
        patients = [str(r['patient_key']) for r in t_rows]

        if ttype == 'regression':
            valid = [r for r in t_rows if r.get('target_value') is not None and np.isfinite(float(r['target_value']))]
            if not valid:
                continue
            y = np.array([float(r['target_value']) for r in valid], dtype=float)
            pr = np.array([float(r['raw_pred']) for r in valid], dtype=float)
            pc = np.array([float(r['corrected_pred']) for r in valid], dtype=float)
            sig = np.array([float(r.get('uncertainty', 1.0)) for r in valid], dtype=float)
            pts = [str(r['patient_key']) for r in valid]

            m_raw = regression(y, pr)
            m_corr = regression(y, pc)
            pb = paired_value_bootstrap(y, pr, pc, pts, seed=seed, n=bootstrap_n, task_type='regression')
            sel_raw = selective(np.abs(y - pr), sig)
            sel_corr = selective(np.abs(y - pc), sig)
            per_task[tkey] = {
                'tool': tool,
                'task_id': task_id,
                'native_head': native_head,
                'task_type': ttype,
                'n': int(len(valid)),
                'patients': int(len(set(pts))),
                'raw': m_raw,
                'corrected': m_corr,
                'paired_bootstrap': pb,
                'selective_raw_by_uncertainty': sel_raw,
                'selective_corr_by_uncertainty': sel_corr,
            }
            reg_total_tasks += 1
            if pb['delta_mae'] > 0:
                reg_improved_tasks += 1
            reg_mae_raw.append(pb['mae_raw'])
            reg_mae_corr.append(pb['mae_corr'])
            reg_dmae.append(pb['delta_mae'])
            reg_drmse.append(pb['delta_rmse'])
            reg_harm.append(pb['harm_rate'])
            reg_aurc.append(sel_corr['aurc'])

        elif ttype == 'binary':
            valid = [r for r in t_rows if r.get('target_class') is not None]
            if not valid:
                continue
            y = np.array([int(r['target_class']) for r in valid], dtype=int)
            pr = np.array([float(r['raw_pred']) for r in valid], dtype=float)
            pc = np.array([float(r['corrected_pred']) for r in valid], dtype=float)
            pg = np.array([float(r.get('gated_corrected_pred', r['corrected_pred'])) for r in valid], dtype=float)
            pts = [str(r['patient_key']) for r in valid]

            pb = paired_value_bootstrap(y, pr, pc, pts, seed=seed, n=bootstrap_n, task_type='binary')
            pb_g = paired_value_bootstrap(y, pr, pg, pts, seed=seed, n=bootstrap_n, task_type='binary')
            per_task[tkey] = {
                'tool': tool,
                'task_id': task_id,
                'native_head': native_head,
                'task_type': ttype,
                'n': int(len(valid)),
                'patients': int(len(set(pts))),
                'raw': pb['raw'],
                'corrected': pb['corr'],
                'gated': pb_g['corr'],
                'net_flip': pb['net_flip'],
                'gated_net_flip': pb_g['net_flip'],
                'paired_bootstrap': pb,
                'gated_paired_bootstrap': pb_g,
            }
            if pb['raw']['auroc'] is not None and pb['corr']['auroc'] is not None:
                bin_auroc_raw.append(pb['raw']['auroc'])
                bin_auroc_corr.append(pb['corr']['auroc'])
            bin_f1_raw.append(pb['net_flip']['f1_raw'])
            bin_f1_corr.append(pb['net_flip']['f1_corr'])
            bin_ece_raw.append(pb['raw']['ece_10_equal_width'])
            bin_ece_corr.append(pb['corr']['ece_10_equal_width'])
            bin_brier_raw.append(pb['raw']['brier'])
            bin_brier_corr.append(pb['corr']['brier'])
            bin_helped += pb['net_flip']['helped_flips']
            bin_harmed += pb['net_flip']['harmed_flips']
            bin_net += pb['net_flip']['net_flips']
            bin_gated_net += pb_g['net_flip']['net_flips']

        elif ttype == 'multiclass':
            valid = [r for r in t_rows if r.get('target_class') is not None]
            if not valid:
                continue
            y = np.array([int(r['target_class']) for r in valid], dtype=int)
            pr = np.array([r['raw_pred'] for r in valid], dtype=float)
            pc = np.array([r['corrected_pred'] for r in valid], dtype=float)
            pg = np.array([r.get('gated_corrected_pred', r['corrected_pred']) for r in valid], dtype=float)
            pts = [str(r['patient_key']) for r in valid]

            pb = paired_value_bootstrap(y, pr, pc, pts, seed=seed, n=bootstrap_n, task_type='multiclass')
            pb_g = paired_value_bootstrap(y, pr, pg, pts, seed=seed, n=bootstrap_n, task_type='multiclass')
            per_task[tkey] = {
                'tool': tool,
                'task_id': task_id,
                'native_head': native_head,
                'task_type': ttype,
                'n': int(len(valid)),
                'patients': int(len(set(pts))),
                'raw': pb['raw'],
                'corrected': pb['corr'],
                'gated': pb_g['corr'],
                'net_flip': pb['net_flip'],
                'gated_net_flip': pb_g['net_flip'],
                'paired_bootstrap': pb,
                'gated_paired_bootstrap': pb_g,
            }
            if pb['raw']['macro_auroc'] is not None and pb['corr']['macro_auroc'] is not None:
                mc_auroc_raw.append(pb['raw']['macro_auroc'])
                mc_auroc_corr.append(pb['corr']['macro_auroc'])
            mc_f1_raw.append(pb['raw']['macro_f1'])
            mc_f1_corr.append(pb['corr']['macro_f1'])
            mc_ece_raw.append(pb['raw']['ece_10_equal_width'])
            mc_ece_corr.append(pb['corr']['ece_10_equal_width'])
            mc_brier_raw.append(pb['raw']['brier'])
            mc_brier_corr.append(pb['corr']['brier'])
            mc_net += pb['net_flip']['net_flips']
            mc_gated_net += pb_g['net_flip']['net_flips']

    def _mean_or_none(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    aggregate = {
        'rows': int(len(rows)),
        'patients': int(len({str(r['patient_key']) for r in rows})),
        'regression': {
            'tasks': int(reg_total_tasks),
            'tasks_improved': int(reg_improved_tasks),
            'macro_mae_raw': _mean_or_none(reg_mae_raw),
            'macro_mae_corr': _mean_or_none(reg_mae_corr),
            'macro_delta_mae': _mean_or_none(reg_dmae),
            'macro_delta_rmse': _mean_or_none(reg_drmse),
            'macro_harm_rate': _mean_or_none(reg_harm),
            'macro_aurc_corr': _mean_or_none(reg_aurc),
        },
        'binary': {
            'tasks': int(len(bin_f1_raw)),
            'macro_auroc_raw': _mean_or_none(bin_auroc_raw),
            'macro_auroc_corr': _mean_or_none(bin_auroc_corr),
            'macro_f1_raw': _mean_or_none(bin_f1_raw),
            'macro_f1_corr': _mean_or_none(bin_f1_corr),
            'macro_ece_raw': _mean_or_none(bin_ece_raw),
            'macro_ece_corr': _mean_or_none(bin_ece_corr),
            'macro_brier_raw': _mean_or_none(bin_brier_raw),
            'macro_brier_corr': _mean_or_none(bin_brier_corr),
            'total_helped_flips': int(bin_helped),
            'total_harmed_flips': int(bin_harmed),
            'total_net_flips': int(bin_net),
            'gated_total_net_flips': int(bin_gated_net),
        },
        'multiclass': {
            'tasks': int(len(mc_f1_raw)),
            'macro_auroc_raw': _mean_or_none(mc_auroc_raw),
            'macro_auroc_corr': _mean_or_none(mc_auroc_corr),
            'macro_f1_raw': _mean_or_none(mc_f1_raw),
            'macro_f1_corr': _mean_or_none(mc_f1_corr),
            'macro_ece_raw': _mean_or_none(mc_ece_raw),
            'macro_ece_corr': _mean_or_none(mc_ece_corr),
            'macro_brier_raw': _mean_or_none(mc_brier_raw),
            'macro_brier_corr': _mean_or_none(mc_brier_corr),
            'total_net_flips': int(mc_net),
            'gated_total_net_flips': int(mc_gated_net),
        },
    }
    return {'aggregate': aggregate, 'per_task': per_task}


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    prompt_cache: BiomedBertPromptCache,
    *,
    device: torch.device,
    use_amp: bool,
    split_label: str,
    fold_idx: int,
    model_name: str,
    input_mode: str,
    init_mode: str,
    backbone_name: str,
    criterion: CorrectionLoss | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run inference over a DataLoader and emit VergeCorrectionHook-compatible prediction rows."""
    model.eval()
    rows_out: list[dict[str, Any]] = []
    total_loss = 0.0
    n_batches = 0
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if (use_amp and device.type == 'cuda')
        else nullcontext()
    )

    for raw_batch in loader:
        batch = _move_batch_to_device(raw_batch, device)
        task_emb = prompt_cache.encode_batch(raw_batch['prompt_text'], device=device)
        with amp_ctx:
            out = model(batch, task_cond_embed=task_emb)
            if criterion is not None:
                loss, _ = criterion(out, batch)
                total_loss += float(loss.detach().item())
                n_batches += 1

        # Move predictions to CPU float32
        delta_reg_z = out['delta_reg_z'].detach().cpu().float().numpy()
        log_sig = out['log_sigma_reg'].detach().cpu().float().numpy()
        corr_logit_bin = out['corr_logit_bin'].detach().cpu().float().numpy()
        risk_bin = torch.sigmoid(out['error_risk_logit_bin'].detach()).cpu().float().numpy()
        corr_probs_mc = torch.softmax(out['corr_logits_mc'].detach().float(), dim=-1).cpu().numpy()
        risk_mc = torch.sigmoid(out['error_risk_logit_mc'].detach()).cpu().float().numpy()
        vid_attn = out['video_attn'].detach().cpu().float().numpy()
        frm_attn = out['frame_attn'].detach().cpu().float().numpy() if out.get('frame_attn') is not None else None

        raw_phys = raw_batch['study_raw_phys'].numpy()
        norm_std = raw_batch['norm_std'].numpy()
        target_reg_phys = raw_batch['target_reg_phys'].numpy()
        target_cls = raw_batch['target_cls'].numpy()
        video_mask = raw_batch['video_mask'].numpy()

        for i, meta in enumerate(raw_batch['meta']):
            ttype = meta['task_type']
            n_v = int(video_mask[i].sum())
            va_list = [round(float(x), 5) for x in vid_attn[i, :n_v]]
            fa_peak = [int(np.argmax(frm_attn[i, v])) for v in range(n_v)] if frm_attn is not None else None
            model_ver = f'{model_name}:{input_mode}:{init_mode}:{backbone_name}'
            primary_clip = meta['clip_keys'][0] if meta['clip_keys'] else ''

            if ttype == 'regression':
                raw_v = float(raw_phys[i, 0])
                delta_phys = float(delta_reg_z[i] * norm_std[i])
                corr_v = float(raw_v + delta_phys)
                sig_z = float(np.exp(log_sig[i]))
                sig_phys = float(sig_z * norm_std[i])
                raw_out: Any = raw_v
                corr_out: Any = corr_v
                delta_out: Any = delta_phys
                uncertainty = sig_phys
                # Calibrated [0, 1] risk proxy for VergeCorrectionHook abstention gate (sigma_z=1.0 -> 0.40)
                err_risk = float(np.clip(sig_z / 2.5, 0.0, 1.0))
                hook_corr_val: float | None = corr_v
                hook_delta_y: float | None = delta_phys
                hook_pred_err: float | None = float(raw_v - corr_v)
                hook_corr_probs: list[float] | None = None
                hook_pred_cls: int | None = None
                tgt_val = float(target_reg_phys[i])
                tgt_cls = None
            elif ttype == 'binary':
                p_raw = float(raw_phys[i, 0])
                p_corr = float(1.0 / (1.0 + np.exp(-float(np.clip(corr_logit_bin[i], -30.0, 30.0)))))
                raw_out = p_raw
                corr_out = p_corr
                delta_out = float(p_corr - p_raw)
                uncertainty = float(risk_bin[i])
                err_risk = float(np.clip(risk_bin[i], 0.0, 1.0))
                hook_corr_val = p_corr
                hook_delta_y = float(p_corr - p_raw)
                hook_pred_err = float(p_raw - p_corr)
                hook_corr_probs = [float(1.0 - p_corr), float(p_corr)]
                hook_pred_cls = int(p_corr >= 0.5)
                tgt_val = None
                tgt_cls = int(target_cls[i]) if int(target_cls[i]) >= 0 else None
            else:
                p_raw_m = [float(x) for x in raw_phys[i]]
                p_corr_m = [float(x) for x in corr_probs_mc[i]]
                raw_out = p_raw_m
                corr_out = p_corr_m
                delta_out = [float(c - r) for r, c in zip(p_raw_m, p_corr_m)]
                uncertainty = float(risk_mc[i])
                err_risk = float(np.clip(risk_mc[i], 0.0, 1.0))
                hook_corr_val = None
                hook_delta_y = None
                hook_pred_err = None
                hook_corr_probs = p_corr_m
                hook_pred_cls = int(np.argmax(p_corr_m))
                tgt_val = None
                tgt_cls = int(target_cls[i]) if int(target_cls[i]) >= 0 else None

            rows_out.append({
                'sample_id': meta['sample_id'],
                'track': meta['track'],
                'split': split_label,
                'fold': int(fold_idx),
                'patient_key': meta['patient_key'],
                'study_key': meta['study_key'],
                'clip_key': primary_clip,
                'tool': meta['tool'],
                'source_model': meta['tool'],
                'model': meta['tool'],
                'corrector_model': model_name,
                'model_version': model_ver,
                'task_id': meta['task_id'],
                'task': meta['task_id'],
                'native_head': meta['native_head'],
                'task_type': ttype,
                'gran_level': meta['gran_level'],
                'clip_keys': meta['clip_keys'],
                'raw_pred': raw_out,
                'corrected_pred': corr_out,
                'delta': delta_out,
                'corrected_value': hook_corr_val,
                'delta_y': hook_delta_y,
                'predicted_error': hook_pred_err,
                'corrected_probs': hook_corr_probs,
                'predicted_class': hook_pred_cls,
                'uncertainty': uncertainty,
                'error_risk': err_risk,
                'gated_corrected_pred': corr_out,
                'risk_gate_tau': 0.5,
                'risk_gate_applied': False,
                'target_value': tgt_val,
                'target_class': tgt_cls,
                'input_mode': input_mode,
                'init': init_mode,
                'backbone': backbone_name,
                'video_attn': va_list,
                'frame_attn_peak': fa_peak,
            })

    mean_loss = float(total_loss / max(n_batches, 1)) if criterion is not None else 0.0
    return rows_out, mean_loss


def ensemble_predictions(fold_pred_lists: Sequence[Sequence[dict[str, Any]]], split_label: str) -> list[dict[str, Any]]:
    """Average predictions across CV fold models per sample_id."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for pred_list in fold_pred_lists:
        for row in pred_list:
            sid = str(row['sample_id'])
            if sid not in grouped:
                order.append(sid)
            grouped[sid].append(row)

    ensembled: list[dict[str, Any]] = []
    for sid in order:
        items = grouped[sid]
        base = dict(items[0])
        base['split'] = split_label
        base['fold'] = -1  # Ensemble across folds
        ttype = base['task_type']
        if ttype == 'multiclass':
            avg_p = np.mean([np.asarray(it['corrected_pred'], dtype=float) for it in items], axis=0)
            avg_p = np.clip(avg_p, 1e-6, 1.0)
            avg_p = avg_p / float(avg_p.sum())
            raw_p = np.asarray(base['raw_pred'], dtype=float)
            base['corrected_pred'] = [float(x) for x in avg_p]
            base['delta'] = [float(c - r) for r, c in zip(raw_p, avg_p)]
            base['corrected_probs'] = base['corrected_pred']
            base['predicted_class'] = int(np.argmax(avg_p))
        else:
            avg_c = float(np.mean([float(it['corrected_pred']) for it in items]))
            raw_v = float(base['raw_pred'])
            base['corrected_pred'] = avg_c
            base['delta'] = float(avg_c - raw_v)
            base['corrected_value'] = avg_c
            base['delta_y'] = float(avg_c - raw_v)
            base['predicted_error'] = float(raw_v - avg_c)
            if ttype == 'binary':
                base['corrected_probs'] = [float(1.0 - avg_c), avg_c]
                base['predicted_class'] = int(avg_c >= 0.5)
        base['uncertainty'] = float(np.mean([float(it['uncertainty']) for it in items]))
        base['error_risk'] = float(np.mean([float(it['error_risk']) for it in items]))
        base['gated_corrected_pred'] = base['corrected_pred']
        ensembled.append(base)
    return ensembled


def train_single_fold(
    *,
    fold_idx: int,
    fold_train_rows: list[dict[str, Any]],
    fold_val_rows: list[dict[str, Any]],
    ext_val_rows: list[dict[str, Any]],
    ext_test_rows: list[dict[str, Any]],
    cache_dir: Path,
    pretrained_root: Path | None,
    prompt_cache: BiomedBertPromptCache,
    args: argparse.Namespace,
    device: torch.device,
    fold_out_dir: Path,
    preloaded_frames: Mapping[str, np.ndarray] | None = None,
    preloaded_maps: Mapping[tuple[str, str], dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Train one fold strictly fitting normalizer & prototypes on fold_train_rows ONLY."""
    if fold_val_rows:
        assert_patient_disjoint(fold_train_rows, fold_val_rows, label=f'fold_{fold_idx}_train_vs_fold_val')
    if ext_val_rows:
        assert_patient_disjoint(fold_train_rows, ext_val_rows, label=f'fold_{fold_idx}_train_vs_val')
    if ext_test_rows:
        assert_patient_disjoint(fold_train_rows, ext_test_rows, label=f'fold_{fold_idx}_train_vs_test')

    seed_everything(args.seed + fold_idx * 997)

    # Fold-local target normalization & task prototypes (Train fold ONLY!)
    normalizer = TaskNormalizer.fit(fold_train_rows)
    prototypes = (
        compute_task_prototypes(fold_train_rows, cache_dir, preloaded_maps=preloaded_maps)
        if args.input_mode in PROTOTYPE_MODES
        else {}
    )

    frame_sampling = getattr(args, 'frame_sampling', 'all_16')
    skip_vis = (args.model == 'm0_mlp')
    train_ds = HeatmapCorrectionDataset(
        fold_train_rows,
        cache_dir,
        input_mode=args.input_mode,
        frame_sampling=frame_sampling,
        normalizer=normalizer,
        prototypes=prototypes,
        is_train=True,
        max_videos=args.max_videos,
        seed=args.seed + fold_idx * 997,
        skip_visual=skip_vis,
        preloaded_frames=preloaded_frames,
        preloaded_maps=preloaded_maps,
    )
    eval_split_rows = fold_val_rows if fold_val_rows else ext_val_rows
    select_ds = (
        HeatmapCorrectionDataset(
            eval_split_rows,
            cache_dir,
            input_mode=args.input_mode,
            frame_sampling=frame_sampling,
            normalizer=normalizer,
            prototypes=prototypes,
            is_train=False,
            max_videos=args.max_videos,
            seed=args.seed + fold_idx * 997 + 17,
            skip_visual=skip_vis,
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        if eval_split_rows
        else None
    )

    pin = device.type == 'cuda'
    persist = bool(args.num_workers > 0)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
        collate_fn=collate_heatmap_batch,
        drop_last=False,
    )
    select_loader = (
        DataLoader(
            select_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            collate_fn=collate_heatmap_batch,
        )
        if select_ds is not None
        else None
    )

    in_channels = INPUT_MODE_CHANNELS[args.input_mode]
    model = build_model(
        args.model,
        in_channels=in_channels,
        init_mode=args.init,
        backbone=args.backbone,
        pretrained_root=pretrained_root,
        max_delta=args.max_delta,
        max_dz=args.max_dz,
        allow_missing_weights=args.allow_missing_weights,
        anchor_residual=bool(getattr(args, 'anchor_residual', False)),
    ).to(device)

    criterion = CorrectionLoss(
        nll_weight=args.nll_weight,
        pairwise_weight=args.pairwise_weight,
        risk_weight=args.risk_weight,
        reg_l2_weight=args.reg_l2_weight,
    )

    optimizer = torch.optim.AdamW(
        model.parameter_groups(args.lr, backbone_lr_mult=args.backbone_lr_mult, weight_decay=args.weight_decay)
    )
    total_steps = max(1, args.epochs * max(1, len(train_loader)))
    warmup_steps = min(max(1, total_steps // 10), max(1, len(train_loader) * 2))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = (not args.no_amp) and (device.type == 'cuda')
    amp_ctx_factory = (
        (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16))
        if use_amp
        else nullcontext
    )

    best_val_loss = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    patience = int(getattr(args, 'patience', 0) or 0)
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, device)
            task_emb = prompt_cache.encode_batch(raw_batch['prompt_text'], device=device)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx_factory():
                out = model(batch, task_cond_embed=task_emb)
                loss, _ = criterion(out, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at fold {fold_idx} epoch {epoch}: {loss}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1

        train_loss = ep_loss / max(n_steps, 1)
        val_loss = train_loss
        if select_loader is not None:
            _, val_loss = predict_loader(
                model,
                select_loader,
                prompt_cache,
                device=device,
                use_amp=use_amp,
                split_label='select',
                fold_idx=fold_idx,
                model_name=args.model,
                input_mode=args.input_mode,
                init_mode=args.init,
                backbone_name=model.backbone_name,
                criterion=criterion,
            )
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
        print(
            f"[fold={fold_idx} ep={epoch}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} ({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                print(
                    f"[fold={fold_idx} early_stop] no val_loss improvement for {epochs_no_improve} epochs (best_ep={best_epoch}, best_val={best_val_loss:.4f})",
                    flush=True,
                )
                break

    model.load_state_dict(best_state)

    # Emit OOF Train predictions (on fold_val_rows)
    oof_preds: list[dict[str, Any]] = []
    if fold_val_rows:
        oof_ds = HeatmapCorrectionDataset(
            fold_val_rows,
            cache_dir,
            input_mode=args.input_mode,
            frame_sampling=frame_sampling,
            normalizer=normalizer,
            prototypes=prototypes,
            is_train=False,
            max_videos=args.max_videos,
            seed=args.seed + fold_idx * 997 + 101,
            skip_visual=skip_vis,
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        oof_loader = DataLoader(
            oof_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=pin, collate_fn=collate_heatmap_batch,
        )
        oof_preds, _ = predict_loader(
            model, oof_loader, prompt_cache, device=device, use_amp=use_amp,
            split_label='train_oof', fold_idx=fold_idx, model_name=args.model,
            input_mode=args.input_mode, init_mode=args.init, backbone_name=model.backbone_name,
        )

    # Emit external Val predictions
    val_preds: list[dict[str, Any]] = []
    if ext_val_rows:
        val_ds = HeatmapCorrectionDataset(
            ext_val_rows,
            cache_dir,
            input_mode=args.input_mode,
            frame_sampling=frame_sampling,
            normalizer=normalizer,
            prototypes=prototypes,
            is_train=False,
            max_videos=args.max_videos,
            seed=args.seed + fold_idx * 997 + 202,
            skip_visual=skip_vis,
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=pin, collate_fn=collate_heatmap_batch,
        )
        val_preds, _ = predict_loader(
            model, val_loader, prompt_cache, device=device, use_amp=use_amp,
            split_label='val', fold_idx=fold_idx, model_name=args.model,
            input_mode=args.input_mode, init_mode=args.init, backbone_name=model.backbone_name,
        )

    # Emit Test predictions ONLY when --eval-test is explicitly enabled
    test_preds: list[dict[str, Any]] = []
    if args.eval_test and ext_test_rows:
        test_ds = HeatmapCorrectionDataset(
            ext_test_rows,
            cache_dir,
            input_mode=args.input_mode,
            frame_sampling=frame_sampling,
            normalizer=normalizer,
            prototypes=prototypes,
            is_train=False,
            max_videos=args.max_videos,
            seed=args.seed + fold_idx * 997 + 303,
            skip_visual=skip_vis,
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=pin, collate_fn=collate_heatmap_batch,
        )
        test_preds, _ = predict_loader(
            model, test_loader, prompt_cache, device=device, use_amp=use_amp,
            split_label='test', fold_idx=fold_idx, model_name=args.model,
            input_mode=args.input_mode, init_mode=args.init, backbone_name=model.backbone_name,
        )

    taus = calibrate_risk_gate_thresholds(oof_preds) if oof_preds else {'binary': 0.5, 'multiclass': 0.5}
    oof_preds = apply_risk_gate_to_rows(oof_preds, taus)
    val_preds = apply_risk_gate_to_rows(val_preds, taus)
    test_preds = apply_risk_gate_to_rows(test_preds, taus)

    fold_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        'fold': int(fold_idx),
        'model_state_dict': {k: v.cpu() for k, v in best_state.items()},
        'model_config': {
            'model': args.model,
            'input_mode': args.input_mode,
            'frame_sampling': frame_sampling,
            'in_channels': in_channels,
            'init': args.init,
            'backbone': model.backbone_name,
            'init_source': model.init_source,
            'max_delta': args.max_delta,
            'max_dz': args.max_dz,
            'anchor_residual': bool(getattr(args, 'anchor_residual', False)),
        },
        'normalizer': normalizer.to_dict(),
        'prototypes': serialize_prototypes(prototypes),
        'prompt_cache': prompt_cache.to_dict(),
        'risk_gate_tau': taus,
        'best_epoch': int(best_epoch),
        'best_val_loss': float(best_val_loss),
    }
    torch.save(ckpt_payload, fold_out_dir / 'checkpoint.pt')

    return {
        'fold': int(fold_idx),
        'best_epoch': int(best_epoch),
        'best_val_loss': float(best_val_loss),
        'backbone': model.backbone_name,
        'init_source': model.init_source,
        'history': history,
        'risk_gate_tau': taus,
        'oof_preds': oof_preds,
        'val_preds': val_preds,
        'test_preds': test_preds,
    }


def evaluate_frozen_checkpoints(
    ckpt_specs: Sequence[Path],
    eval_rows: Sequence[dict[str, Any]],
    cache_dir: Path,
    out_dir: Path,
    *,
    split_label: str,
    device: torch.device,
    pretrained_root: Path | None = None,
    risk_gate_from: Path | None = None,
    batch_size: int = 32,
    max_videos: int = 6,
    num_workers: int = 0,
    no_amp: bool = False,
    preload_ram: bool = False,
    bootstrap_n: int = 1000,
    seed: int = 20261122,
) -> dict[str, Any]:
    """Evaluate 1 or more already-trained frozen checkpoints (ensemble if >1) without retraining."""
    if split_label == 'test' and not eval_rows:
        raise ValueError('No test rows found for frozen checkpoint evaluation')
    ckpt_paths: list[Path] = []
    for sp in ckpt_specs:
        if sp.is_file():
            ckpt_paths.append(sp)
        elif sp.is_dir():
            found = sorted(sp.glob('fold_*/checkpoint.pt'))
            if not found and (sp / 'checkpoint.pt').is_file():
                found = [sp / 'checkpoint.pt']
            if not found:
                raise FileNotFoundError(f'No checkpoint.pt found under {sp}')
            ckpt_paths.extend(found)
        else:
            raise FileNotFoundError(f'Checkpoint path not found: {sp}')

    # Inspect first checkpoint to know whether visual / RGB preload is needed
    first_ckpt = torch.load(ckpt_paths[0], map_location='cpu', weights_only=False)
    mc0 = first_ckpt['model_config']
    skip_vis = str(mc0['model']) in ('m0_mlp', 'm0_output_mlp')
    need_rgb = str(mc0['input_mode']) not in HEATMAP_ONLY_MODES
    preloaded_frames = None
    preloaded_maps = None
    if preload_ram and not skip_vis and eval_rows:
        preloaded_frames, preloaded_maps = preload_cache_to_ram(eval_rows, cache_dir, load_frames=need_rgb)

    use_amp = (not no_amp) and (device.type == 'cuda')
    pin = device.type == 'cuda'
    pred_lists: list[list[dict[str, Any]]] = []
    tau_bins: list[float] = []
    tau_mcs: list[float] = []

    for idx, cp in enumerate(ckpt_paths):
        ckpt = first_ckpt if idx == 0 else torch.load(cp, map_location='cpu', weights_only=False)
        mc = ckpt['model_config']
        fold_idx = int(ckpt.get('fold', idx))
        normalizer = TaskNormalizer.from_dict(ckpt['normalizer'])
        prototypes = deserialize_prototypes(ckpt.get('prototypes'))
        prompt_cache = BiomedBertPromptCache.from_dict(ckpt['prompt_cache'], pretrained_root=pretrained_root)
        # Ensure any unseen prompt strings (if any) are encoded cleanly
        all_prompts = sorted({build_prompt_text(r) for r in eval_rows})
        if all_prompts:
            prompt_cache.encode_batch(all_prompts, device=device)

        model = build_model(
            str(mc['model']),
            in_channels=int(mc['in_channels']),
            init_mode='scratch',
            backbone=str(mc.get('backbone', 'auto')),
            pretrained_root=None,
            max_delta=float(mc.get('max_delta', 2.5)),
            max_dz=float(mc.get('max_dz', 3.0)),
            allow_missing_weights=True,
            anchor_residual=bool(mc.get('anchor_residual', False)),
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        model.eval()

        ds = HeatmapCorrectionDataset(
            eval_rows,
            cache_dir,
            input_mode=str(mc['input_mode']),
            frame_sampling=str(mc.get('frame_sampling', 'all_16')),
            normalizer=normalizer,
            prototypes=prototypes,
            is_train=False,
            max_videos=max_videos,
            seed=seed + fold_idx * 997 + (303 if split_label == 'test' else 202),
            skip_visual=(str(mc['model']) in ('m0_mlp', 'm0_output_mlp')),
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=pin, collate_fn=collate_heatmap_batch,
        )
        preds, _ = predict_loader(
            model, loader, prompt_cache, device=device, use_amp=use_amp,
            split_label=split_label, fold_idx=fold_idx, model_name=str(mc['model']),
            input_mode=str(mc['input_mode']), init_mode=str(mc.get('init', 'scratch')),
            backbone_name=str(mc.get('backbone', model.backbone_name)),
        )
        pred_lists.append(preds)
        rt = ckpt.get('risk_gate_tau') or {}
        if 'binary' in rt:
            tau_bins.append(float(rt['binary']))
        if 'multiclass' in rt:
            tau_mcs.append(float(rt['multiclass']))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if risk_gate_from is not None and risk_gate_from.is_file():
        rg_doc = json.loads(risk_gate_from.read_text(encoding='utf-8'))
        taus = dict(rg_doc.get('risk_gate_tau') or {'binary': 0.5, 'multiclass': 0.5})
    else:
        taus = {
            'binary': float(np.mean(tau_bins)) if tau_bins else 0.5,
            'multiclass': float(np.mean(tau_mcs)) if tau_mcs else 0.5,
        }

    final_preds = ensemble_predictions(pred_lists, split_label) if len(pred_lists) > 1 else pred_lists[0]
    final_preds = apply_risk_gate_to_rows(final_preds, taus)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / f'predictions_{split_label}.jsonl', final_preds)
    eval_metrics = evaluate_predictions(final_preds, bootstrap_n=bootstrap_n, seed=seed)
    summary = {
        'mode': 'eval_frozen_checkpoints',
        'split': split_label,
        'n_checkpoints': int(len(ckpt_paths)),
        'frozen_checkpoints': [str(p) for p in ckpt_paths],
        'model_config': mc0,
        'risk_gate_tau': taus,
        'test_evaluations': int(len(final_preds)) if split_label == 'test' else 0,
        split_label: eval_metrics,
    }
    write_json(out_dir / 'metrics.json', _sanitize_json(summary))
    return summary


def merge_fold_directories(
    fold_dirs: Sequence[Path],
    out_dir: Path,
    *,
    eval_test: bool = False,
    bootstrap_n: int = 1000,
    seed: int = 20261122,
) -> dict[str, Any]:
    """Merge independently executed single-fold runs into combined OOF Train + ensembled Val (+ optional Test)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_oof: list[dict[str, Any]] = []
    val_lists: list[list[dict[str, Any]]] = []
    test_lists: list[list[dict[str, Any]]] = []
    seen_oof_ids: set[str] = set()
    fold_meta: list[dict[str, Any]] = []

    for fdir in fold_dirs:
        oof_p = fdir / 'predictions_oof_train.jsonl'
        val_p = fdir / 'predictions_val.jsonl'
        met_p = fdir / 'metrics.json'
        if oof_p.is_file():
            rows = read_jsonl(oof_p)
            for r in rows:
                sid = str(r['sample_id'])
                if sid in seen_oof_ids:
                    raise AssertionError(f'Duplicate OOF sample_id {sid} across merged fold dirs')
                seen_oof_ids.add(sid)
            all_oof.extend(rows)
        if val_p.is_file():
            val_lists.append(read_jsonl(val_p))
        if eval_test:
            test_p = fdir / 'predictions_test.jsonl'
            if test_p.is_file():
                test_lists.append(read_jsonl(test_p))
        if met_p.is_file():
            fold_meta.append(json.loads(met_p.read_text(encoding='utf-8')))

    if all_oof and val_lists:
        assert_patient_disjoint(all_oof, val_lists[0], label='merged_oof_vs_val')

    taus = calibrate_risk_gate_thresholds(all_oof) if all_oof else {'binary': 0.5, 'multiclass': 0.5}
    all_oof = apply_risk_gate_to_rows(all_oof, taus)
    ens_val = apply_risk_gate_to_rows(ensemble_predictions(val_lists, 'val'), taus) if val_lists else []
    ens_test = apply_risk_gate_to_rows(ensemble_predictions(test_lists, 'test'), taus) if (eval_test and test_lists) else []

    if all_oof:
        write_jsonl(out_dir / 'predictions_oof_train.jsonl', all_oof)
    if ens_val:
        write_jsonl(out_dir / 'predictions_val.jsonl', ens_val)
    if eval_test and ens_test:
        write_jsonl(out_dir / 'predictions_test.jsonl', ens_test)

    summary = {
        'mode': 'merged_cv_folds',
        'merged_dirs': [str(d) for d in fold_dirs],
        'n_folds': int(len(fold_dirs)),
        'risk_gate_tau': taus,
        'test_evaluations': int(len(ens_test)) if eval_test else 0,
        'oof_train': evaluate_predictions(all_oof, bootstrap_n=bootstrap_n, seed=seed) if all_oof else None,
        'val': evaluate_predictions(ens_val, bootstrap_n=bootstrap_n, seed=seed) if ens_val else None,
        'test': evaluate_predictions(ens_test, bootstrap_n=bootstrap_n, seed=seed) if (eval_test and ens_test) else None,
    }
    write_json(out_dir / 'metrics.json', _sanitize_json(summary))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='VERGE Heatmap-Driven Neural Correction Trainer')
    p.add_argument('--paths', default=None, help='Path to paths.yaml (required on RobUS)')
    p.add_argument('--out', required=True, help='Output directory for checkpoint, predictions, metrics.json')
    p.add_argument('--cache-dir', default=None, help='Heatmap cache directory (default: processed_root/verge/heatmap_cache_v1)')
    p.add_argument('--pretrained-root', default=None, help='Override pretrained_root (defaults to paths.yaml)')
    p.add_argument('--tracks', default='auto', help='Comma-separated track prefixes in cache_dir/manifests or "auto"')
    p.add_argument('--manifest-train', default=None)
    p.add_argument('--manifest-val', default=None)
    p.add_argument('--manifest-test', default=None)
    p.add_argument('--tool', default=None, help='Optional comma-separated tool filter')
    p.add_argument('--task-id', default=None, help='Optional comma-separated task_id filter')
    p.add_argument('--native-head', default=None, help='Optional comma-separated native_head filter')
    p.add_argument('--gran-level', default=None, help='Optional comma-separated gran_level filter')

    p.add_argument('--model', choices=MODEL_NAMES, default='m2_unified')
    p.add_argument('--backbone', choices=BACKBONE_NAMES, default='auto')
    p.add_argument('--input-mode', choices=INPUT_MODES, default='I4_proto_diff')
    p.add_argument('--frame-sampling', choices=FRAME_SAMPLING_MODES, default='all_16')
    p.add_argument('--init', choices=INIT_MODES, default='panecho')

    p.add_argument('--cv-folds', type=int, default=5, help='Patient-grouped CV folds on Train (0 or 1 = no CV)')
    p.add_argument('--fold', default='all', help='"all" or integer fold index 0..cv_folds-1')
    p.add_argument('--merge-fold-dirs', default=None, help='Comma-separated fold output dirs to merge into combined OOF+Val')
    p.add_argument('--eval-checkpoints', default=None, help='Comma-separated frozen checkpoint.pt or run dirs to evaluate without retraining')
    p.add_argument('--eval-split', choices=['val', 'test'], default='val', help='Target split for --eval-checkpoints (test requires --eval-test)')
    p.add_argument('--risk-gate-from', default=None, help='Optional merged metrics.json supplying frozen OOF risk_gate_tau')
    p.add_argument('--eval-test', action='store_true', default=False, help='Evaluate locked Test split (Day 4 only!)')

    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--patience', type=int, default=0, help='Early stopping patience in epochs (0 = disabled)')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--backbone-lr-mult', type=float, default=0.2)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--pairwise-weight', type=float, default=0.0)
    p.add_argument('--nll-weight', type=float, default=0.2)
    p.add_argument('--risk-weight', type=float, default=0.3)
    p.add_argument('--reg-l2-weight', type=float, default=1e-3)
    p.add_argument('--max-delta', type=float, default=2.5)
    p.add_argument('--max-dz', type=float, default=3.0)
    p.add_argument('--max-videos', type=int, default=6)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261122)
    p.add_argument('--bootstrap-n', type=int, default=1000)
    p.add_argument('--device', default='auto')
    p.add_argument('--no-amp', action='store_true', default=False)
    p.add_argument('--preload-ram', action='store_true', default=False, help='Parallel-preload unique .npz clips into shared RAM')
    p.add_argument('--anchor-residual', action='store_true', default=False, help='Add dedicated M0 output-anchor calibration skip branch to M2_Unified')
    p.add_argument('--allow-missing-weights', action='store_true', default=False)
    return p


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    start_t = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fold-merge utility mode
    if args.merge_fold_dirs:
        dirs = [Path(d.strip()) for d in args.merge_fold_dirs.split(',') if d.strip()]
        return merge_fold_directories(
            dirs,
            out_dir,
            eval_test=bool(args.eval_test),
            bootstrap_n=args.bootstrap_n,
            seed=args.seed,
        )

    cfg = load_paths(args.paths) if args.paths else None
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    elif cfg is not None:
        cache_dir = Path(cfg['processed_root']) / 'verge/heatmap_cache_v1'
    else:
        raise ValueError('Either --paths or --cache-dir must be provided')

    if args.pretrained_root is not None:
        pretrained_root = Path(args.pretrained_root) if str(args.pretrained_root) else None
    elif cfg is not None:
        pretrained_root = Path(cfg['pretrained_root'])
    else:
        pretrained_root = None

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    train_rows, val_rows, test_rows = load_split_manifests(
        cache_dir,
        tracks=args.tracks,
        manifest_train=args.manifest_train,
        manifest_val=args.manifest_val,
        manifest_test=args.manifest_test,
        eval_test=bool(args.eval_test),
    )
    train_rows = _filter_rows(
        train_rows, tool=args.tool, task_id=args.task_id, native_head=args.native_head, gran_level=args.gran_level
    )
    val_rows = _filter_rows(
        val_rows, tool=args.tool, task_id=args.task_id, native_head=args.native_head, gran_level=args.gran_level
    )
    if args.eval_test:
        test_rows = _filter_rows(
            test_rows, tool=args.tool, task_id=args.task_id, native_head=args.native_head, gran_level=args.gran_level
        )
    else:
        test_rows = []

    if args.eval_checkpoints:
        if args.eval_split == 'test' and not args.eval_test:
            raise RuntimeError('Refusing to run --eval-checkpoints on split=test without explicit --eval-test guard.')
        target_rows = test_rows if args.eval_split == 'test' else val_rows
        ckpt_specs = [Path(s.strip()) for s in args.eval_checkpoints.split(',') if s.strip()]
        rg_path = Path(args.risk_gate_from) if args.risk_gate_from else None
        return evaluate_frozen_checkpoints(
            ckpt_specs,
            target_rows,
            cache_dir,
            out_dir,
            split_label=args.eval_split,
            device=device,
            pretrained_root=pretrained_root,
            risk_gate_from=rg_path,
            batch_size=args.batch_size,
            max_videos=args.max_videos,
            num_workers=args.num_workers,
            no_amp=bool(args.no_amp),
            preload_ram=bool(args.preload_ram),
            bootstrap_n=args.bootstrap_n,
            seed=args.seed,
        )

    if not train_rows:
        raise ValueError('No training rows matched the configured manifests/filters')
    if val_rows:
        assert_patient_disjoint(train_rows, val_rows, label='manifest_train_vs_val')
    if args.eval_test and test_rows:
        assert_patient_disjoint(train_rows + val_rows, test_rows, label='manifest_dev_vs_test')

    # Precompute BiomedBERT embeddings once for all unique prompts (zero overhead during training!)
    prompt_cache = BiomedBertPromptCache(pretrained_root=pretrained_root)
    all_prompts = sorted({build_prompt_text(r) for r in (train_rows + val_rows + test_rows)})
    prompt_cache.precompute(all_prompts, device=device)

    preloaded_frames = None
    preloaded_maps = None
    if getattr(args, 'preload_ram', False):
        t_pre = time.perf_counter()
        need_frames = (args.model != 'm0_mlp') and (args.input_mode not in HEATMAP_ONLY_MODES)
        preloaded_frames, preloaded_maps = preload_cache_to_ram(
            train_rows + val_rows + test_rows,
            cache_dir,
            load_frames=need_frames,
            max_workers=8,
        )
        print(
            f"[preload_ram] frames={len(preloaded_frames)} maps={len(preloaded_maps)} ({time.perf_counter() - t_pre:.1f}s)",
            flush=True,
        )

    fold_results: list[dict[str, Any]] = []
    if args.cv_folds <= 1:
        res = train_single_fold(
            fold_idx=0,
            fold_train_rows=train_rows,
            fold_val_rows=[],
            ext_val_rows=val_rows,
            ext_test_rows=test_rows,
            cache_dir=cache_dir,
            pretrained_root=pretrained_root,
            prompt_cache=prompt_cache,
            args=args,
            device=device,
            fold_out_dir=out_dir,
            preloaded_frames=preloaded_frames,
            preloaded_maps=preloaded_maps,
        )
        fold_results.append(res)
        oof_rows: list[dict[str, Any]] = []
        val_final = res['val_preds']
        test_final = res['test_preds']
        taus = res['risk_gate_tau']
    else:
        folds = make_patient_group_folds(train_rows, n_folds=args.cv_folds, seed=args.seed)
        if args.fold == 'all':
            run_indices = list(range(args.cv_folds))
        else:
            fi = int(args.fold)
            if not (0 <= fi < args.cv_folds):
                raise ValueError(f'--fold must be "all" or in [0, {args.cv_folds - 1}], got {args.fold}')
            run_indices = [fi]

        for fi in run_indices:
            f_tr, f_va = folds[fi]
            f_dir = out_dir if len(run_indices) == 1 else (out_dir / f'fold_{fi}')
            res = train_single_fold(
                fold_idx=fi,
                fold_train_rows=f_tr,
                fold_val_rows=f_va,
                ext_val_rows=val_rows,
                ext_test_rows=test_rows,
                cache_dir=cache_dir,
                pretrained_root=pretrained_root,
                prompt_cache=prompt_cache,
                args=args,
                device=device,
                fold_out_dir=f_dir,
                preloaded_frames=preloaded_frames,
                preloaded_maps=preloaded_maps,
            )
            fold_results.append(res)

        oof_rows = [r for res in fold_results for r in res['oof_preds']]
        taus = calibrate_risk_gate_thresholds(oof_rows) if oof_rows else {'binary': 0.5, 'multiclass': 0.5}
        oof_rows = apply_risk_gate_to_rows(oof_rows, taus)

        if len(fold_results) == 1:
            val_final = apply_risk_gate_to_rows(fold_results[0]['val_preds'], taus)
            test_final = apply_risk_gate_to_rows(fold_results[0]['test_preds'], taus) if args.eval_test else []
        else:
            val_final = (
                apply_risk_gate_to_rows(ensemble_predictions([res['val_preds'] for res in fold_results], 'val'), taus)
                if val_rows
                else []
            )
            test_final = (
                apply_risk_gate_to_rows(ensemble_predictions([res['test_preds'] for res in fold_results], 'test'), taus)
                if (args.eval_test and test_rows)
                else []
            )
            # Also save top-level checkpoint pointer to best fold for convenience
            best_f = min(fold_results, key=lambda d: d['best_val_loss'])['fold']
            top_ckpt = torch.load(out_dir / f'fold_{best_f}' / 'checkpoint.pt', map_location='cpu', weights_only=False)
            top_ckpt['cv_ensemble_folds'] = [int(r['fold']) for r in fold_results]
            top_ckpt['best_fold'] = int(best_f)
            top_ckpt['risk_gate_tau'] = taus
            torch.save(top_ckpt, out_dir / 'checkpoint.pt')

    if oof_rows:
        write_jsonl(out_dir / 'predictions_oof_train.jsonl', oof_rows)
    if val_final:
        write_jsonl(out_dir / 'predictions_val.jsonl', val_final)
    if args.eval_test and test_final:
        write_jsonl(out_dir / 'predictions_test.jsonl', test_final)

    summary = {
        'config': {
            'model': args.model,
            'backbone': fold_results[0]['backbone'],
            'input_mode': args.input_mode,
            'frame_sampling': getattr(args, 'frame_sampling', 'all_16'),
            'in_channels': INPUT_MODE_CHANNELS[args.input_mode],
            'init': args.init,
            'init_source': fold_results[0]['init_source'],
            'prompt_encoder': prompt_cache.encoder_type,
            'cv_folds': int(args.cv_folds),
            'fold_arg': str(args.fold),
            'folds_executed': [int(r['fold']) for r in fold_results],
            'epochs': int(args.epochs),
            'batch_size': int(args.batch_size),
            'lr': float(args.lr),
            'backbone_lr_mult': float(args.backbone_lr_mult),
            'pairwise_weight': float(args.pairwise_weight),
            'nll_weight': float(args.nll_weight),
            'risk_weight': float(args.risk_weight),
            'max_delta': float(args.max_delta),
            'max_dz': float(args.max_dz),
            'seed': int(args.seed),
            'device': str(device),
            'amp_bf16': bool((not args.no_amp) and device.type == 'cuda'),
            'eval_test': bool(args.eval_test),
        },
        'dataset': {
            'train_rows': int(len(train_rows)),
            'train_patients': int(len({str(r['patient_key']) for r in train_rows})),
            'val_rows': int(len(val_rows)),
            'val_patients': int(len({str(r['patient_key']) for r in val_rows})),
            'test_rows': int(len(test_rows)) if args.eval_test else 0,
            'unique_prompts': int(len(all_prompts)),
        },
        'test_evaluations': int(len(test_final)) if args.eval_test else 0,
        'risk_gate_tau': taus,
        'folds': [
            {
                'fold': int(r['fold']),
                'best_epoch': int(r['best_epoch']),
                'best_val_loss': float(r['best_val_loss']),
                'final_train_loss': float(r['history'][-1]['train_loss']) if r['history'] else None,
            }
            for r in fold_results
        ],
        'oof_train': evaluate_predictions(oof_rows, bootstrap_n=args.bootstrap_n, seed=args.seed) if oof_rows else None,
        'val': evaluate_predictions(val_final, bootstrap_n=args.bootstrap_n, seed=args.seed) if val_final else None,
        'test': (
            evaluate_predictions(test_final, bootstrap_n=args.bootstrap_n, seed=args.seed)
            if (args.eval_test and test_final)
            else None
        ),
        'wall_seconds': float(time.perf_counter() - start_t),
    }
    write_json(out_dir / 'metrics.json', _sanitize_json(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_training(args)
    print(json.dumps({
        'model': summary.get('config', {}).get('model', summary.get('mode')),
        'input_mode': summary.get('config', {}).get('input_mode'),
        'init': summary.get('config', {}).get('init'),
        'test_evaluations': summary.get('test_evaluations', 0),
        'wall_seconds': summary.get('wall_seconds'),
    }, indent=2))


if __name__ == '__main__':
    main()
