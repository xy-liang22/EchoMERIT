"""Reliability metrics with tie-neutral risk curves and patient bootstrap."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def regression(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {'mae':float(mean_absolute_error(y,p)), 'rmse':float(np.sqrt(mean_squared_error(y,p))), 'r2':float(r2_score(y,p)) if len(y)>1 and np.std(y)>0 else None,
            'pearson':float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>1e-10 else None,
            'spearman':float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>1e-10 else None}


def risk_curve(error,risk):
    """Expected risk under uniform random ordering within each exact risk tie.

    This makes constant-risk AURC equal to full-coverage MAE, and prevents row
    order / outcome sorting from artificially improving an uninformative score.
    """
    error=np.asarray(error,dtype=float);risk=np.asarray(risk,dtype=float)
    assert len(error)==len(risk)>0 and np.isfinite(error).all() and np.isfinite(risk).all()
    order=np.argsort(risk,kind='stable');e=error[order];r=risk[order];expected=[];total=0.;n=0
    for value in np.unique(r):
        group=e[r==value];mean=group.mean()
        for j in range(1,len(group)+1):expected.append((total+j*mean)/(n+j))
        n+=len(group);total+=group.sum()
    return np.arange(1,len(e)+1)/len(e),np.asarray(expected)


def selective(error,risk):
    c,r=risk_curve(error,risk)
    return {'aurc':float(r.mean()),'full_coverage_mae':float(np.mean(error)),
            'risk_at_coverage':{str(x):float(r[max(0,int(np.ceil(x*len(r)))-1)]) for x in [.2,.5,.9]},
            'descriptive_coverage_at_risk_5':float(max(c[r<=5],default=0)),
            'coverage_at_risk_note':'descriptive validation curve, not a calibrated deployment threshold'}


def classification(y,p):
    y=np.asarray(y,dtype=int);p=np.clip(np.asarray(p),0,1);h=p>=.5
    pos=y==1;neg=~pos;ece=0.
    for i in range(10):
        mask=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)
        if mask.any():ece+=mask.mean()*abs(p[mask].mean()-y[mask].mean())
    return {'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            'auprc':float(average_precision_score(y,p)) if pos.any() else None,
            'prevalence':float(pos.mean()),'sensitivity':float(h[pos].mean()) if pos.any() else None,
            'specificity':float((~h[neg]).mean()) if neg.any() else None,
            'brier':float(brier_score_loss(y,p)),'ece_10_equal_width':float(ece),'decision_threshold':.5}


def paired_bootstrap(error,a,b,patients,seed=20261120,n=1000):
    patients=np.asarray(patients);unique=np.unique(patients);rng=np.random.default_rng(seed);diff=[]
    for _ in range(n):
        ix=np.concatenate([np.flatnonzero(patients==p) for p in rng.choice(unique,len(unique),replace=True)])
        diff.append(selective(np.asarray(error)[ix],np.asarray(a)[ix])['aurc']-selective(np.asarray(error)[ix],np.asarray(b)[ix])['aurc'])
    return {'delta_aurc':selective(error,a)['aurc']-selective(error,b)['aurc'],'ci95':np.percentile(diff,[2.5,97.5]).tolist(),'patients':len(unique),'replicates':n,'interpretation':'paired patient bootstrap on development validation; model selection optimism not corrected'}


def _normalize_multiclass_probs(probs):
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f'Expected 2D (N, C>=2) probability matrix, got shape {p.shape}')
    p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    p = np.clip(p, 0.0, 1.0)
    row_sums = p.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 1e-12, p / np.where(row_sums > 1e-12, row_sums, 1.0), 1.0 / p.shape[1])
    return safe


def _safe_float(val):
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _safe_ci95(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) < 2:
        return None
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [float(lo), float(hi)]


def _multiclass_macro_auroc(y, probs):
    present = np.unique(y)
    if len(present) < 2:
        return None
    c = probs.shape[1]
    if len(present) == c:
        return _safe_float(roc_auc_score(y, probs, multi_class='ovr', average='macro'))
    scores = []
    for cls in present:
        y_bin = (y == cls).astype(int)
        if len(np.unique(y_bin)) == 2:
            scores.append(float(roc_auc_score(y_bin, probs[:, int(cls)])))
    return _safe_float(np.mean(scores)) if scores else None


def _binary_ece_10(y, p):
    ece = 0.0
    for i in range(10):
        mask = (p >= i / 10.0) & (p < (i + 1) / 10.0 if i < 9 else p <= 1.0)
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def classification_multiclass(y, probs):
    """Evaluate multiclass predictions (accuracy, macro/weighted F1, OvR AUROC, Brier, confidence ECE)."""
    y = np.asarray(y, dtype=int)
    p = _normalize_multiclass_probs(probs)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError('Mismatched or empty multiclass arrays')
    n, c = p.shape
    pred = np.argmax(p, axis=1)
    conf = np.max(p, axis=1)
    correct = (pred == y).astype(float)

    ece = 0.0
    for i in range(10):
        mask = (conf >= i / 10.0) & (conf < (i + 1) / 10.0 if i < 9 else conf <= 1.0)
        if mask.any():
            ece += float(mask.mean()) * abs(float(conf[mask].mean()) - float(correct[mask].mean()))

    one_hot = np.zeros_like(p)
    valid = (y >= 0) & (y < c)
    if not valid.all():
        raise ValueError(f'Class labels outside [0, {c - 1}]')
    one_hot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    per_cls = f1_score(y, pred, labels=list(range(c)), average=None, zero_division=0)
    return {
        'n': int(n),
        'num_classes': int(c),
        'accuracy': float(correct.mean()),
        'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y, pred, average='weighted', zero_division=0)),
        'macro_auroc': _multiclass_macro_auroc(y, p),
        'brier': brier,
        'ece_10_equal_width': float(ece),
        'per_class_f1': {str(k): float(per_cls[k]) for k in range(c)},
        'class_counts': {str(k): int(np.sum(y == k)) for k in range(c)},
    }


def net_flip_metrics(y_true, p_raw, p_corr, thresh=0.5):
    """Measure helped vs harmed decision flips between raw and corrected classification outputs."""
    y = np.asarray(y_true, dtype=int)
    pr = np.asarray(p_raw, dtype=float)
    pc = np.asarray(p_corr, dtype=float)
    if len(y) == 0 or len(pr) != len(y) or len(pc) != len(y):
        raise ValueError('Mismatched or empty arrays in net_flip_metrics')

    is_multiclass = pr.ndim == 2 or pc.ndim == 2
    if is_multiclass:
        pr_m = _normalize_multiclass_probs(pr)
        pc_m = _normalize_multiclass_probs(pc)
        pred_raw = np.argmax(pr_m, axis=1)
        pred_corr = np.argmax(pc_m, axis=1)
    else:
        pr_b = np.clip(pr, 0.0, 1.0)
        pc_b = np.clip(pc, 0.0, 1.0)
        pred_raw = (pr_b >= float(thresh)).astype(int)
        pred_corr = (pc_b >= float(thresh)).astype(int)

    n = len(y)
    flipped = pred_raw != pred_corr
    raw_ok = pred_raw == y
    corr_ok = pred_corr == y
    helped = int(np.sum((~raw_ok) & corr_ok))
    harmed = int(np.sum(raw_ok & (~corr_ok)))
    neutral = int(np.sum((~raw_ok) & (~corr_ok) & flipped))
    n_flips = int(np.sum(flipped))
    out = {
        'n': int(n),
        'n_flips': n_flips,
        'flip_rate': float(n_flips / n),
        'helped_flips': helped,
        'harmed_flips': harmed,
        'neutral_flips': neutral,
        'net_flips': int(helped - harmed),
        'net_flip_rate': float((helped - harmed) / n),
        'flip_precision': float(helped / n_flips) if n_flips > 0 else None,
        'harm_flip_rate': float(harmed / n),
        'acc_raw': float(raw_ok.mean()),
        'acc_corr': float(corr_ok.mean()),
        'delta_acc': float(corr_ok.mean() - raw_ok.mean()),
        'threshold': None if is_multiclass else float(thresh),
    }
    if is_multiclass:
        f1_r = float(f1_score(y, pred_raw, average='macro', zero_division=0))
        f1_c = float(f1_score(y, pred_corr, average='macro', zero_division=0))
        out.update({'macro_f1_raw': f1_r, 'macro_f1_corr': f1_c, 'delta_macro_f1': float(f1_c - f1_r)})
    else:
        f1_r = float(f1_score(y, pred_raw, zero_division=0))
        f1_c = float(f1_score(y, pred_corr, zero_division=0))
        out.update({
            'pos_to_neg_flips': int(np.sum((pred_raw == 1) & (pred_corr == 0))),
            'neg_to_pos_flips': int(np.sum((pred_raw == 0) & (pred_corr == 1))),
            'f1_raw': f1_r,
            'f1_corr': f1_c,
            'delta_f1': float(f1_c - f1_r),
        })
    return out


def paired_value_bootstrap(
    y_true,
    p_raw,
    p_corr,
    patients,
    seed=20261120,
    n=1000,
    task_type=None,
    thresh=0.5,
    tolerance=1e-6,
):
    """Patient-cluster paired bootstrap for regression (MAE/RMSE/harm) or classification (AUROC/F1/ECE/NetFlip)."""
    patients = np.asarray(patients)
    pr_arr = np.asarray(p_raw, dtype=float)
    pc_arr = np.asarray(p_corr, dtype=float)
    if task_type is None:
        task_type = 'multiclass' if (pr_arr.ndim == 2 or pc_arr.ndim == 2) else 'regression'
    if task_type not in ('regression', 'binary', 'multiclass'):
        raise ValueError(f'Unsupported task_type: {task_type}')

    y_arr = np.asarray(y_true, dtype=float if task_type == 'regression' else int)
    if len(y_arr) == 0 or len(pr_arr) != len(y_arr) or len(pc_arr) != len(y_arr) or len(patients) != len(y_arr):
        raise ValueError('Mismatched or empty arrays in paired_value_bootstrap')

    unique = np.unique(patients)
    clusters = [np.flatnonzero(patients == p) for p in unique]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(n, len(clusters)))
    boot_indices = [np.concatenate([clusters[i] for i in row]) for row in draws]

    if task_type == 'regression':
        if not (np.isfinite(y_arr).all() and np.isfinite(pr_arr).all() and np.isfinite(pc_arr).all()):
            raise ValueError('Nonfinite values in regression paired_value_bootstrap')
        err_raw = np.abs(y_arr - pr_arr)
        err_corr = np.abs(y_arr - pc_arr)
        delta_err = err_raw - err_corr
        sq_raw = err_raw ** 2
        sq_corr = err_corr ** 2

        mae_raw = float(err_raw.mean())
        mae_corr = float(err_corr.mean())
        rmse_raw = float(np.sqrt(sq_raw.mean()))
        rmse_corr = float(np.sqrt(sq_corr.mean()))
        improved = int(np.sum(delta_err > tolerance))
        harmed = int(np.sum(delta_err < -tolerance))
        within = int(np.sum(np.abs(delta_err) <= tolerance))

        b_dmae, b_drmse, b_harm = [], [], []
        for ix in boot_indices:
            d = delta_err[ix]
            b_dmae.append(float(d.mean()))
            b_drmse.append(float(np.sqrt(sq_raw[ix].mean()) - np.sqrt(sq_corr[ix].mean())))
            b_harm.append(float(np.mean(d < -tolerance)))

        return {
            'task_type': 'regression',
            'rows': int(len(y_arr)),
            'patients': int(len(unique)),
            'replicates': int(n),
            'mae_raw': mae_raw,
            'mae_corr': mae_corr,
            'delta_mae': float(mae_raw - mae_corr),
            'delta_mae_ci95': _safe_ci95(b_dmae),
            'rmse_raw': rmse_raw,
            'rmse_corr': rmse_corr,
            'delta_rmse': float(rmse_raw - rmse_corr),
            'delta_rmse_ci95': _safe_ci95(b_drmse),
            'improved': improved,
            'harmed': harmed,
            'within_tolerance': within,
            'win_rate': float(improved / len(y_arr)),
            'harm_rate': float(harmed / len(y_arr)),
            'harm_rate_ci95': _safe_ci95(b_harm),
            'median_improvement': float(np.median(delta_err)),
            'max_benefit': float(delta_err.max()),
            'max_harm': float(max(0.0, (-delta_err).max())),
        }

    if task_type == 'binary':
        pr_b = np.clip(pr_arr, 0.0, 1.0)
        pc_b = np.clip(pc_arr, 0.0, 1.0)
        raw_m = classification(y_arr, pr_b)
        corr_m = classification(y_arr, pc_b)
        flips = net_flip_metrics(y_arr, pr_b, pc_b, thresh=thresh)
        raw_m['f1'] = flips['f1_raw']
        corr_m['f1'] = flips['f1_corr']

        b_dauroc, b_df1, b_dece, b_dbrier, b_nfr = [], [], [], [], []
        pred_raw = (pr_b >= float(thresh)).astype(int)
        pred_corr = (pc_b >= float(thresh)).astype(int)
        net_vec = ((pred_corr == y_arr).astype(float) - (pred_raw == y_arr).astype(float))
        for ix in boot_indices:
            yi = y_arr[ix]
            pri = pr_b[ix]
            pci = pc_b[ix]
            if len(np.unique(yi)) == 2:
                b_dauroc.append(float(roc_auc_score(yi, pci) - roc_auc_score(yi, pri)))
            b_df1.append(float(
                f1_score(yi, pred_corr[ix], zero_division=0) - f1_score(yi, pred_raw[ix], zero_division=0)
            ))
            b_dece.append(float(_binary_ece_10(yi, pri) - _binary_ece_10(yi, pci)))
            b_dbrier.append(float(brier_score_loss(yi, pri) - brier_score_loss(yi, pci)))
            b_nfr.append(float(net_vec[ix].mean()))

        d_auroc = (
            float(corr_m['auroc'] - raw_m['auroc'])
            if raw_m['auroc'] is not None and corr_m['auroc'] is not None
            else None
        )
        return {
            'task_type': 'binary',
            'rows': int(len(y_arr)),
            'patients': int(len(unique)),
            'replicates': int(n),
            'threshold': float(thresh),
            'raw': raw_m,
            'corr': corr_m,
            'net_flip': flips,
            'delta_auroc': d_auroc,
            'delta_auroc_ci95': _safe_ci95(b_dauroc),
            'delta_f1': float(flips['delta_f1']),
            'delta_f1_ci95': _safe_ci95(b_df1),
            'delta_ece': float(raw_m['ece_10_equal_width'] - corr_m['ece_10_equal_width']),
            'delta_ece_ci95': _safe_ci95(b_dece),
            'delta_brier': float(raw_m['brier'] - corr_m['brier']),
            'delta_brier_ci95': _safe_ci95(b_dbrier),
            'net_flip_rate': float(flips['net_flip_rate']),
            'net_flip_rate_ci95': _safe_ci95(b_nfr),
        }

    # Multiclass
    pr_m = _normalize_multiclass_probs(pr_arr)
    pc_m = _normalize_multiclass_probs(pc_arr)
    raw_m = classification_multiclass(y_arr, pr_m)
    corr_m = classification_multiclass(y_arr, pc_m)
    flips = net_flip_metrics(y_arr, pr_m, pc_m)
    pred_raw = np.argmax(pr_m, axis=1)
    pred_corr = np.argmax(pc_m, axis=1)
    net_vec = (pred_corr == y_arr).astype(float) - (pred_raw == y_arr).astype(float)

    b_dauroc, b_df1, b_dece, b_dbrier, b_nfr = [], [], [], [], []
    for ix in boot_indices:
        yi = y_arr[ix]
        pri = pr_m[ix]
        pci = pc_m[ix]
        rm = classification_multiclass(yi, pri)
        cm = classification_multiclass(yi, pci)
        if rm['macro_auroc'] is not None and cm['macro_auroc'] is not None:
            b_dauroc.append(float(cm['macro_auroc'] - rm['macro_auroc']))
        b_df1.append(float(cm['macro_f1'] - rm['macro_f1']))
        b_dece.append(float(rm['ece_10_equal_width'] - cm['ece_10_equal_width']))
        b_dbrier.append(float(rm['brier'] - cm['brier']))
        b_nfr.append(float(net_vec[ix].mean()))

    d_auroc = (
        float(corr_m['macro_auroc'] - raw_m['macro_auroc'])
        if raw_m['macro_auroc'] is not None and corr_m['macro_auroc'] is not None
        else None
    )
    return {
        'task_type': 'multiclass',
        'rows': int(len(y_arr)),
        'patients': int(len(unique)),
        'replicates': int(n),
        'raw': raw_m,
        'corr': corr_m,
        'net_flip': flips,
        'delta_auroc': d_auroc,
        'delta_auroc_ci95': _safe_ci95(b_dauroc),
        'delta_macro_f1': float(flips['delta_macro_f1']),
        'delta_macro_f1_ci95': _safe_ci95(b_df1),
        'delta_ece': float(raw_m['ece_10_equal_width'] - corr_m['ece_10_equal_width']),
        'delta_ece_ci95': _safe_ci95(b_dece),
        'delta_brier': float(raw_m['brier'] - corr_m['brier']),
        'delta_brier_ci95': _safe_ci95(b_dbrier),
        'net_flip_rate': float(flips['net_flip_rate']),
        'net_flip_rate_ci95': _safe_ci95(b_nfr),
    }
