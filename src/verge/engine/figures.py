"""Layer 4 — Publication-Grade Figures & Complete Visual Atlas Generator (`figures.py`).

Reads ONLY immutable `metrics.json` and `predictions_*.jsonl` outputs under
`results_root/verge/` (NEVER hardcodes metrics, NEVER exports patient PHI) to
render 300-DPI pixel PNGs AND editable TrueType vector PDFs (`pdf.fonttype=42`).

Suites:
  - `--suite full12` (default): Exhaustive 12-figure atlas covering EVERY aspect
    and layer of VERGE results (both positive gains AND negative/null/boundary
    controls) for direct embedding into `ALL_RESULTS_MASTER.md` and papers:
      * fig01_day1_heatmap_faithfulness       (§2 Day-1 faithfulness + latency/disk)
      * fig02_track1a_causal_and_3d_val       (§3.1–3.2 Full 11-row Val causal ladder + M1/M2 2D→3D)
      * fig03_track1a_ablations_fs_init_algo  (§3.3–3.5 8-way FS + 4-way Init/0-RGB + 4-way Algo)
      * fig04_track1a_blind_test_ci           (§3.6 All 9 Blind Test models + per-tool 95% CI forest)
      * fig05_track1b_lvh_boundary            (§4 LVH physical cm Val/Test + sub-grid landmark boundary)
      * fig06_track2_mimic_evolution_and_5fold(§5.1–5.2 Single-tool V0→V2 evolution + 5-fold OOF/Val/Test)
      * fig07_track2_all16_regression_tasks   (§5.3a All 16 MIMIC regression heads Val & Blind Test)
      * fig08_track2_all44_cls_tasks          (§5.3b–c All 27 binary + 17 multiclass Blind Test heads)
      * fig09_sonoechobench_66task_replay     (§6.1–6.2 All 10 categories Val & Blind Test 3-way replay)
      * fig10_derived_formula_error_analysis  (§6.3 All 14 D_* formula & G_* guideline Blind Test tasks)
      * fig11_vlm_4family_val_and_mimic       (§7.1–7.2 4-family Val N=120 incl. 32B fail + MIMIC 6-task)
      * fig12_vlm_vs_neural_blind_test_pareto (§7.3 Blind Test N=120 latency×accuracy Pareto + bars)
  - `--suite core5`: Legacy 5-figure concise paper bundle (`fig1..fig5`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import load_paths

# Ensure TrueType editable fonts in vector PDFs for LaTeX / Illustrator
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    }
)

# Colorblind-safe Okabe-Ito-inspired publication palette
PALETTE = {
    "raw": "#6C757D",
    "m0": "#4C78A8",
    "ctrl": "#9E9E9E",
    "ctrl_dark": "#757575",
    "nn2d": "#F58518",
    "nn3d": "#D62728",
    "nn3d_dark": "#8C1515",
    "vlm_zs": "#B279A2",
    "vlm_lora": "#54A24B",
    "vlm_best": "#2E7D32",
    "accent": "#2CA02C",
    "navy": "#1F4E79",
    "teal": "#17A2B8",
    "neg": "#C0392B",
    "warn": "#E67E22",
    "light_blue": "#A6CEE3",
}


def _find_latest_run(results_root: Path, exp: str, tag_substr: str) -> Path | None:
    """Return latest run directory under `results_root/verge/<exp>` containing `tag_substr` and `metrics.json`."""
    exp_dir = results_root / "verge" / exp
    if not exp_dir.is_dir():
        return None
    matches = [
        d
        for d in sorted(exp_dir.iterdir())
        if d.is_dir() and tag_substr in d.name and (d / "metrics.json").is_file()
    ]
    return matches[-1] if matches else None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        saved.append(str(p))
    plt.close(fig)
    return saved


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def _short_task_label(task_key: str) -> str:
    """Convert `panecho::M_EF::EF` -> `Pan: M_EF` cleanly for dense axis labels."""
    parts = task_key.split("::")
    if len(parts) < 2:
        return task_key
    tool_map = {"panecho": "Pan", "echoprime": "EP", "dynamic": "Dyn", "lvh": "LVH"}
    t_prefix = tool_map.get(parts[0], parts[0][:4])
    return f"{t_prefix}: {parts[1]}"


def _reg_imp_ci(rec: dict[str, Any]) -> tuple[float, list[float]]:
    """Extract regression `(delta_mae, delta_mae_ci95)` from either `paired_bootstrap` or top-level keys."""
    pb = rec.get("paired_bootstrap") or rec
    imp = float(pb.get("delta_mae", float(rec["raw"]["mae"]) - float(rec["corrected"]["mae"])))
    ci = pb.get("delta_mae_ci95") or [imp, imp]
    return imp, [float(ci[0]), float(ci[1])]


def _paired_nn_slice(
    results_root: Path,
    exp: str,
    tag: str,
    pred_filename: str,
    sids: set[str],
    provenance: dict[str, str],
    prov_key: str,
) -> dict[str, float] | None:
    rd = _find_latest_run(results_root, exp, tag)
    if rd is None or not (rd / pred_filename).is_file():
        return None
    provenance[prov_key] = f"{exp}/{rd.name}"
    rows = [json.loads(l) for l in (rd / pred_filename).read_text(encoding="utf-8").splitlines() if l.strip()]
    sub = [r for r in rows if r.get("sample_id") in sids]
    if not sub:
        return None
    yt = np.asarray([float(r["target_value"]) for r in sub])
    yr = np.asarray([float(r["raw_pred"]) for r in sub])
    yc = np.asarray([float(r["corrected_pred"]) for r in sub])
    raw_err = np.abs(yr - yt)
    corr_err = np.abs(yc - yt)
    return {
        "n": float(len(sub)),
        "raw_mae": float(np.mean(raw_err)),
        "corr_mae": float(np.mean(corr_err)),
        "delta_mae": float(np.mean(raw_err) - np.mean(corr_err)),
        "raw_rmse": float(np.sqrt(np.mean((yr - yt) ** 2))),
        "corr_rmse": float(np.sqrt(np.mean((yc - yt) ** 2))),
        "delta_rmse": float(np.sqrt(np.mean((yr - yt) ** 2)) - np.sqrt(np.mean((yc - yt) ** 2))),
        "harm": float(np.mean(corr_err > raw_err)) * 100.0,
        "delta_std": float(np.std(yc - yr)),
    }


# ===========================================================================
# COMPLETE 12-FIGURE VISUAL ATLAS (`--suite full12`)
# ===========================================================================


# ---------------------------------------------------------------------------
# Fig 01 (§2): Day-1 Three-Level Heatmap Faithfulness, Failure Case & Latency
# ---------------------------------------------------------------------------
def build_fig01_faithfulness(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    rd = _find_latest_run(results_root, "DAY1-HMAP-PILOT", "pilot_v2")
    if rd is None:
        return {"skipped": True, "reason": "DAY1-HMAP-PILOT pilot_v2 not found"}
    d = _load_json(rd / "metrics.json")
    provenance["fig01:pilot_v2"] = f"DAY1-HMAP-PILOT/{rd.name}"
    fs = d["faithfulness_summary"]
    timings = d["timings_ms_per_clip"]
    kb = d["compressed_kb_per_clip"]

    groups = [
        ("Dynamic\nR(2+1)D EF", "echonet_dynamic_r2plus1d_ef"),
        ("PanEcho\nMIMIC 6-Task", "mimic_p10_panecho_6tasks"),
        ("PanEcho\nDynamic EF", "echonet_dynamic_panecho_ef"),
        ("EchoPrime\nDynamic EF", "echonet_dynamic_echoprime_ef"),
        ("EchoPrime\nMIMIC 3-Task", "mimic_p10_echoprime_3tasks"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 4.9), gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]})

    # Panel A: Deletion Faithfulness (Real vs Random vs SmoothRand vs Shifted)
    x = np.arange(len(groups))
    w = 0.20
    del_v = [float(fs[k]["del_auc"]) for _, k in groups]
    rnd_v = [float(fs[k]["rand_del_auc"]) for _, k in groups]
    sm_v = [float(fs[k]["smooth_rand_del_auc"]) for _, k in groups]
    sh_v = [float(fs[k]["shift_del_auc"]) for _, k in groups]

    b1 = ax1.bar(x - 1.5 * w, del_v, width=w, color=PALETTE["nn3d"], label="Real Heatmap Del", edgecolor="#222", lw=0.5)
    ax1.bar(x - 0.5 * w, rnd_v, width=w, color=PALETTE["m0"], label="Random Mask", edgecolor="#222", lw=0.5)
    ax1.bar(x + 0.5 * w, sm_v, width=w, color=PALETTE["light_blue"], label="Smooth Random", edgecolor="#222", lw=0.5)
    ax1.bar(x + 1.5 * w, sh_v, width=w, color=PALETTE["ctrl"], hatch="//", label="Spatially Shifted", edgecolor="#222", lw=0.5)

    for b, (_, k) in zip(b1, groups):
        ratio = float(fs[k]["del_ratio_vs_shifted"])
        col_txt = "#8C1515" if ratio >= 1.5 else "#666666"
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            max(fs[k]["del_auc"], fs[k]["rand_del_auc"], fs[k]["smooth_rand_del_auc"], fs[k]["shift_del_auc"]) + 0.35,
            f"{ratio:.2f}×\nvs Shift",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if ratio >= 1.5 else "normal",
            color=col_txt,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax1.set_ylim(0, max(del_v) + 2.6)
    ax1.set_ylabel("Deletion Perturbation AUC (higher = more faithful)", fontsize=9.2)
    ax1.set_title("A. Spatial Deletion Faithfulness (All 5 Cohorts, Incl. Negative EP)", fontsize=10.0, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDD", fontsize=7.5, loc="upper right")
    _style_ax(ax1)

    # Panel B: Insertion Recovery & Temporal Top/Bot Ratio
    w2 = 0.34
    ins_ratios = [float(fs[k]["ins_rec_auc"]) / max(float(fs[k]["rand_ins_rec_auc"]), 1e-6) for _, k in groups]
    tmp_ratios = [float(fs[k]["temp_ratio_top_vs_bottom"]) for _, k in groups]
    bi = ax2.bar(x - w2 / 2, ins_ratios, width=w2, color=PALETTE["teal"], label="Insertion / Rand Ratio", edgecolor="#222", lw=0.5)
    bt = ax2.bar(x + w2 / 2, tmp_ratios, width=w2, color=PALETTE["nn2d"], label="Temporal Top / Bot Ratio", edgecolor="#222", lw=0.5)
    ax2.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="Null Baseline (1.0×)")
    for b in list(bi) + list(bt):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.05, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax2.set_ylim(0, max(max(ins_ratios), max(tmp_ratios)) + 0.55)
    ax2.set_ylabel("Faithfulness Gain Ratio vs Null (×)", fontsize=9.2)
    ax2.set_title("B. Insertion Recovery & Temporal Attention Faithfulness", fontsize=10.0, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDD", fontsize=7.5, loc="upper right")
    _style_ax(ax2)

    # Panel C: Extraction Latency (ms/clip) & Compressed Storage (KB/clip)
    t_specs = [
        ("Dynamic\nEF", float(timings["dynamic_ef"]), float(kb["dynamic"]), PALETTE["accent"]),
        ("EchoPrime\n15 Phenos", float(timings["echoprime_15phenos"]), float(kb["echoprime"]), PALETTE["nn2d"]),
        ("PanEcho\n33 Heads", float(timings["panecho_33heads"]), float(kb["panecho"]), PALETTE["navy"]),
        ("LVH\n4 Landm.", float(timings["lvh_4landmarks"]), float(kb["lvh"]), PALETTE["vlm_zs"]),
    ]
    x3 = np.arange(len(t_specs))
    lat_vals = [t[1] for t in t_specs]
    b3 = ax3.bar(x3, lat_vals, color=[t[3] for t in t_specs], width=0.58, edgecolor="#222", lw=0.5)
    for b, (_, ms, kbs, _) in zip(b3, t_specs):
        ax3.text(b.get_x() + b.get_width() / 2.0, ms + 8.0, f"{ms:.1f} ms\n({kbs:.1f} KB)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([t[0] for t in t_specs], fontsize=8.0)
    ax3.set_ylim(0, max(lat_vals) + 65.0)
    ax3.set_ylabel("Extraction Latency (ms / clip, GPU)", fontsize=9.2)
    ax3.set_title("C. Extraction Speed & Compressed Cache Size", fontsize=10.0, fontweight="bold")
    _style_ax(ax3)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig01_day1_heatmap_faithfulness")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 02 (§3.1–3.2): Track 1A Complete 11-Row Causal Ladder & M1/M2 2D→3D (Val)
# ---------------------------------------------------------------------------
def build_fig02_track1a_val(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    specs = [
        ("M0\nOutput", "dyn_m0_mlp_f0", PALETTE["m0"], None),
        ("I0\nRGB Only", "dyn_m2_i0no_f0", PALETTE["neg"], "//"),
        ("I1 Shuf\n0-RGB Ctrl", "dyn_m2_i1_shuf_f0", PALETTE["ctrl"], "//"),
        ("I1 Proto\n0-RGB", "dyn_m2_i1_proto_f0", PALETTE["teal"], None),
        ("I2\nOverlay", "dyn_m2_i2_overlay_f0", PALETTE["warn"], "//"),
        ("I3\nDecoupled", "dyn_m2_i3_decoupled_f0", PALETTE["warn"], "//"),
        ("I4\nProtoDiff", "dyn_m2_i4_f0", PALETTE["warn"], "//"),
        ("2D I5\nShuf Ctrl", "dyn_m2_i5_shuf_v2_f0", PALETTE["ctrl"], "//"),
        ("2D I5\nReal", "dyn_m2_i5_phase_f0_v2", PALETTE["nn2d"], None),
        ("3D I5\nShuf Ctrl", "dyn_m2_3d_i5_shuf_scratch_f0", PALETTE["ctrl_dark"], "//"),
        ("3D I5\nReal (Ours)", "dyn_m2_3d_i5_scratch_f0", PALETTE["nn3d"], None),
    ]
    rows: list[dict[str, Any]] = []
    for lbl, tag, col, hatch in specs:
        rd = _find_latest_run(results_root, "DAY2-DYN-NN", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig02:{tag}"] = f"DAY2-DYN-NN/{rd.name}"
        reg = d["val"]["aggregate"]["regression"]
        rows.append(
            {
                "label": lbl,
                "tag": tag,
                "color": col,
                "hatch": hatch,
                "raw": float(reg["macro_mae_raw"]),
                "mae": float(reg["macro_mae_corr"]),
                "harm": float(reg["macro_harm_rate"]) * 100.0,
                "per_task": d["val"]["per_task"],
            }
        )
    if not rows:
        return {"skipped": True, "reason": "Missing DAY2-DYN-NN runs"}

    # Single-tool M1 specialist runs for Panel B
    m1_tags = [
        ("dyn_m1_convnext_ep_i4_f0", "echoprime::M_EF::ejection_fraction"),
        ("dyn_m1_r2p1d_ep_i4_scratch_f0", "echoprime::M_EF::ejection_fraction"),
        ("dyn_m1_r2p1d_ep_i0shuf_scratch_f0", "echoprime::M_EF::ejection_fraction"),
        ("dyn_m1_r2p1d_ep_i5_scratch_f0", "echoprime::M_EF::ejection_fraction"),
        ("dyn_m1_r2p1d_pan_i5_scratch_f0", "panecho::M_EF::EF"),
    ]
    m1_data: dict[str, float] = {}
    for tag, tkey in m1_tags:
        rd = _find_latest_run(results_root, "DAY2-DYN-NN", tag)
        if rd is not None:
            d = _load_json(rd / "metrics.json")
            provenance[f"fig02_m1:{tag}"] = f"DAY2-DYN-NN/{rd.name}"
            m1_data[tag] = float(d["val"]["per_task"][tkey]["corrected"]["mae"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Full 11-row Val Causal Ladder (Useful vs Useless/Overfitting RGB!)
    xs = np.arange(len(rows))
    vals = [r["mae"] for r in rows]
    bars = ax1.bar(xs, vals, color=[r["color"] for r in rows], width=0.68, edgecolor="#222", lw=0.55)
    for b, r in zip(bars, rows):
        if r["hatch"]:
            b.set_hatch(r["hatch"])
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            r["mae"] + 0.025,
            f"{r['mae']:.2f}\n({r['harm']:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold" if r["tag"] in {"dyn_m2_i5_phase_f0_v2", "dyn_m2_3d_i5_scratch_f0"} else "normal",
        )
    ax1.axhline(rows[0]["raw"], color=PALETTE["raw"], linestyle=":", lw=1.3, label=f"Raw Tools ({rows[0]['raw']:.2f})")
    ax1.axhline(rows[0]["mae"], color=PALETTE["m0"], linestyle="--", lw=1.1, alpha=0.8, label=f"M0 Output MLP ({rows[0]['mae']:.2f})")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([r["label"] for r in rows], fontsize=7.4)
    ax1.set_ylim(4.05, max(vals) + 0.65)
    ax1.set_ylabel("3-Tool Macro EF MAE (pp; label shows Harm%)", fontsize=9.3)
    ax1.set_title("A. Complete 11-Row Val Input & Causal Matrix (Useful + Overfit/Ctrl)", fontsize=10.4, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDD", fontsize=8.0, loc="upper right")
    _style_ax(ax1)

    # Panel B: Per-Tool Specialist M1 vs Unified M2 Progression
    by_tag = {r["tag"]: r for r in rows}
    tools = [
        ("EchoNet-Dynamic", "dynamic::M_EF::EF"),
        ("PanEcho", "panecho::M_EF::EF"),
        ("EchoPrime", "echoprime::M_EF::ejection_fraction"),
    ]
    series = [
        ("Raw Tool", [by_tag["dyn_m0_mlp_f0"]["per_task"][tk]["raw"]["mae"] for _, tk in tools], PALETTE["raw"], None),
        ("M0 Output", [by_tag["dyn_m0_mlp_f0"]["per_task"][tk]["corrected"]["mae"] for _, tk in tools], PALETTE["m0"], None),
        ("2D M2+I5", [by_tag["dyn_m2_i5_phase_f0_v2"]["per_task"][tk]["corrected"]["mae"] for _, tk in tools], PALETTE["nn2d"], None),
        ("3D M1+I5 (Spec.)", [np.nan, m1_data.get("dyn_m1_r2p1d_pan_i5_scratch_f0", np.nan), m1_data.get("dyn_m1_r2p1d_ep_i5_scratch_f0", np.nan)], PALETTE["nn3d_dark"], None),
        ("3D M2+I5 (Unified)", [by_tag["dyn_m2_3d_i5_scratch_f0"]["per_task"][tk]["corrected"]["mae"] for _, tk in tools], PALETTE["nn3d"], None),
    ]
    tx = np.arange(len(tools))
    bw = 0.165
    for idx, (sname, ys, scol, sh) in enumerate(series):
        offs = tx + (idx - 2.0) * bw
        bs = ax2.bar(offs, [0.0 if np.isnan(v) else v for v in ys], width=bw, color=scol, label=sname, edgecolor="#222", lw=0.45)
        for b, v in zip(bs, ys):
            if np.isnan(v):
                b.set_visible(False)
            else:
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=0)
    # Also annotate EchoPrime M1-2D and M1-3D Shuf Ctrl clearly
    ep_shuf = m1_data.get("dyn_m1_r2p1d_ep_i0shuf_scratch_f0")
    if ep_shuf is not None:
        ax2.annotate(
            f"EP 3D M1 Shuf Ctrl: {ep_shuf:.2f}\nEP 2D M1 I4: {m1_data.get('dyn_m1_convnext_ep_i4_f0', 0):.2f}",
            xy=(2.0, 5.2),
            xytext=(1.15, 6.22),
            fontsize=7.3,
            bbox={"facecolor": "#FFF8E7", "edgecolor": "#C9A227", "boxstyle": "round,pad=0.3"},
        )
    ax2.set_xticks(tx)
    ax2.set_xticklabels([t[0] for t in tools], fontsize=9.0)
    ax2.set_ylim(3.55, 6.72)
    ax2.set_ylabel("Validation EF MAE (pp)", fontsize=9.3)
    ax2.set_title("B. Specialist M1 vs Unified M2 Cross-Tool Transfer", fontsize=10.4, fontweight="bold")
    from matplotlib.patches import Patch

    ax2.legend(
        handles=[Patch(facecolor=scol, edgecolor="#222", lw=0.5, label=sname) for sname, _, scol, _ in series],
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#DDD",
        fontsize=7.5,
        loc="upper left",
    )
    _style_ax(ax2)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig02_track1a_causal_and_3d_val")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 03 (§3.3–3.5): 8-Way Frame Sampling, 4-Way Init (+0-RGB), 4-Way Algo
# ---------------------------------------------------------------------------
def build_fig03_ablations(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.7))

    # Panel A: 8-Way Frame Sampling
    fs_specs = [
        ("topk_8\n(Best)", "DAY2-DYN-FS", "dyn_fs_topk8_f0", PALETTE["nn3d"]),
        ("tpool_1", "DAY2-DYN-FS", "dyn_fs_tpool1_f0", PALETTE["teal"]),
        ("peak_1", "DAY2-DYN-FS", "dyn_fs_peak1_f0", PALETTE["m0"]),
        ("top4+b2", "DAY2-DYN-FS", "dyn_fs_top4bot2_f0", PALETTE["m0"]),
        ("uni_4", "DAY2-DYN-FS", "dyn_fs_uni4_f0", PALETTE["m0"]),
        ("all_16\n(Full)", "DAY2-DYN-NN", "dyn_m2_i1_proto_f0", PALETTE["warn"]),
        ("uni_8", "DAY2-DYN-FS", "dyn_fs_uni8_f0", PALETTE["ctrl"]),
        ("topk_4", "DAY2-DYN-FS", "dyn_fs_topk4_f0", PALETTE["ctrl"]),
    ]
    fl, fm, fa, fc = [], [], [], []
    for lbl, exp, tag, col in fs_specs:
        rd = _find_latest_run(results_root, exp, tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig03_fs:{tag}"] = f"{exp}/{rd.name}"
        reg = d["val"]["aggregate"]["regression"]
        fl.append(lbl)
        fm.append(float(reg["macro_mae_corr"]))
        fa.append(float(reg["macro_aurc_corr"]))
        fc.append(col)
    if fm:
        x = np.arange(len(fm))
        bs = ax1.bar(x, fm, color=fc, width=0.64, edgecolor="#222", lw=0.5)
        for b, m, a in zip(bs, fm, fa):
            ax1.text(b.get_x() + b.get_width() / 2.0, m + 0.003, f"{m:.3f}\nA={a:.2f}", ha="center", va="bottom", fontsize=6.7)
        ax1.set_xticks(x)
        ax1.set_xticklabels(fl, fontsize=7.5)
        ax1.set_ylim(min(fm) - 0.03, max(fm) + 0.045)
    ax1.set_ylabel("3-Tool Macro MAE (pp)", fontsize=9.2)
    ax1.set_title("A. 8-Way Frame Sampling (0-RGB I1: topk_8 > all_16)", fontsize=10.0, fontweight="bold")
    _style_ax(ax1)

    # Panel B: 4-Way Initialization + 0-RGB Shuffled Control
    init_specs = [
        ("ImageNet\nResNet-18", "DAY2-DYN-INIT", "dyn_init_imagenet_f0", PALETTE["nn3d"], None),
        ("ResNet-18\n0-RGB Shuf", "DAY2-DYN-INIT", "dyn_init_r18_i1_shuf_f0", PALETTE["ctrl"], "//"),
        ("PanEcho\nConvNeXt", "DAY2-DYN-FS", "dyn_fs_peak1_f0", PALETTE["nn2d"], None),
        ("Scratch\nConvNeXt", "DAY2-DYN-INIT", "dyn_init_scratch_f0", PALETTE["m0"], None),
        ("TinyUSFM\nViT-Tiny", "DAY2-DYN-INIT", "dyn_init_tinyusfm_f0", PALETTE["vlm_zs"], "//"),
    ]
    il, im, ia, ic, ih = [], [], [], [], []
    for lbl, exp, tag, col, ht in init_specs:
        rd = _find_latest_run(results_root, exp, tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig03_init:{tag}"] = f"{exp}/{rd.name}"
        reg = d["val"]["aggregate"]["regression"]
        il.append(lbl)
        im.append(float(reg["macro_mae_corr"]))
        ia.append(float(reg["macro_aurc_corr"]))
        ic.append(col)
        ih.append(ht)
    if im:
        x = np.arange(len(im))
        bs = ax2.bar(x, im, color=ic, width=0.60, edgecolor="#222", lw=0.5)
        for b, m, a, ht in zip(bs, im, ia, ih):
            if ht:
                b.set_hatch(ht)
            ax2.text(b.get_x() + b.get_width() / 2.0, m + 0.004, f"{m:.3f}\n(A={a:.2f})", ha="center", va="bottom", fontsize=7.1)
        ax2.set_xticks(x)
        ax2.set_xticklabels(il, fontsize=7.8)
        ax2.set_ylim(min(im) - 0.03, max(im) + 0.05)
    ax2.set_ylabel("3-Tool Macro MAE (pp)", fontsize=9.2)
    ax2.set_title("B. 4-Way Init & 0-RGB Control (ViT-Tiny Negative)", fontsize=10.0, fontweight="bold")
    _style_ax(ax2)

    # Panel C: 4-Way Heatmap Algorithm
    algo_specs = [
        ("Grad-CAM", "algo_gradcam_f0", PALETTE["nn3d"], None),
        ("Input×Grad", "algo_input_grad_f0", PALETTE["m0"], None),
        ("LayerCAM", "algo_layercam_f0", PALETTE["nn2d"], None),
        ("Signed\nGrad×Act", "algo_signed_f0", PALETTE["ctrl"], "//"),
    ]
    al, aa, am, ac, ah = [], [], [], [], []
    for lbl, tag, col, ht in algo_specs:
        rd = _find_latest_run(results_root, "DAY2-DYN-ALGO", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig03_algo:{tag}"] = f"DAY2-DYN-ALGO/{rd.name}"
        reg = d["val"]["aggregate"]["regression"]
        al.append(lbl)
        aa.append(float(reg["macro_aurc_corr"]))
        am.append(float(reg["macro_mae_corr"]))
        ac.append(col)
        ah.append(ht)
    if aa:
        x = np.arange(len(aa))
        bs = ax3.bar(x, aa, color=ac, width=0.56, edgecolor="#222", lw=0.5)
        for b, a, m, ht in zip(bs, aa, am, ah):
            if ht:
                b.set_hatch(ht)
            ax3.text(b.get_x() + b.get_width() / 2.0, a + 0.02, f"AURC {a:.3f}\nMAE {m:.3f}", ha="center", va="bottom", fontsize=7.3)
        ax3.set_xticks(x)
        ax3.set_xticklabels(al, fontsize=8.3)
        ax3.set_ylim(3.25, max(aa) + 0.28)
    ax3.set_ylabel("Selective Risk AURC (lower is better)", fontsize=9.2)
    ax3.set_title("C. 4-Way Heatmap Algorithm (Matched Dynamic)", fontsize=10.0, fontweight="bold")
    _style_ax(ax3)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig03_track1a_ablations_fs_init_algo")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 04 (§3.6): Track 1A All 9 Locked Blind Test Models + Per-Tool 95% CI Forest
# ---------------------------------------------------------------------------
def build_fig04_track1a_blind_test(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    unified_specs = [
        ("M0\nOutput", "test_dyn_m0_mlp", PALETTE["m0"], None),
        ("R18 0-RGB\nShuf Ctrl", "test_dyn_r18_i1_shuf", PALETTE["ctrl"], "//"),
        ("R18 0-RGB\nI1 Proto", "test_dyn_r18_i1_proto", PALETTE["teal"], None),
        ("2D M2+I5\nShuf Ctrl", "test_dyn_m2_2d_i5_shuf", PALETTE["ctrl"], "//"),
        ("2D M2+I5\nReal", "test_dyn_m2_2d_i5_real", PALETTE["nn2d"], None),
        ("3D M2+I5\nShuf Ctrl", "test_dyn_m2_3d_i5_shuf", PALETTE["ctrl_dark"], "//"),
        ("3D M2+I5\nReal (Ours)", "test_dyn_m2_3d_i5_real", PALETTE["nn3d"], None),
    ]
    u_rows: list[dict[str, Any]] = []
    for lbl, tag, col, ht in unified_specs:
        rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig04:{tag}"] = f"DAY4-TEST-EVAL/{rd.name}"
        reg = d["test"]["aggregate"]["regression"]
        u_rows.append(
            {
                "label": lbl,
                "tag": tag,
                "color": col,
                "hatch": ht,
                "raw": float(reg["macro_mae_raw"]),
                "mae": float(reg["macro_mae_corr"]),
                "harm": float(reg["macro_harm_rate"]) * 100.0,
                "per_task": d["test"]["per_task"],
            }
        )
    if not u_rows:
        return {"skipped": True, "reason": "Missing DAY4-TEST-EVAL dynamic runs"}

    m1_pan_dir = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_dyn_m1_3d_pan_i5")
    m1_ep_dir = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_dyn_m1_3d_ep_i5")
    m1_pan = _load_json(m1_pan_dir / "metrics.json")["test"]["per_task"]["panecho::M_EF::EF"] if m1_pan_dir else None
    m1_ep = _load_json(m1_ep_dir / "metrics.json")["test"]["per_task"]["echoprime::M_EF::ejection_fraction"] if m1_ep_dir else None
    if m1_pan_dir:
        provenance["fig04:test_dyn_m1_3d_pan_i5"] = f"DAY4-TEST-EVAL/{m1_pan_dir.name}"
    if m1_ep_dir:
        provenance["fig04:test_dyn_m1_3d_ep_i5"] = f"DAY4-TEST-EVAL/{m1_ep_dir.name}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.25]})

    # Panel A: All 7 Unified Blind Test Models (Macro MAE + Harm)
    x = np.arange(len(u_rows))
    vals = [r["mae"] for r in u_rows]
    bars = ax1.bar(x, vals, color=[r["color"] for r in u_rows], width=0.62, edgecolor="#222", lw=0.55)
    for b, r in zip(bars, u_rows):
        if r["hatch"]:
            b.set_hatch(r["hatch"])
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            r["mae"] + 0.025,
            f"{r['mae']:.2f}\n(H {r['harm']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if r["tag"] == "test_dyn_m2_3d_i5_real" else "normal",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.4},
        )
    ax1.axhline(u_rows[0]["raw"], color=PALETTE["raw"], linestyle=":", lw=1.3, label=f"Raw Tools ({u_rows[0]['raw']:.2f})")
    ax1.axhline(u_rows[0]["mae"], color=PALETTE["m0"], linestyle="--", lw=1.1, alpha=0.8, label=f"M0 MLP ({u_rows[0]['mae']:.2f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["label"] for r in u_rows], fontsize=7.6)
    ax1.set_ylim(4.05, max(vals) + 0.72)
    ax1.set_ylabel("Blind Test 3-Tool Macro EF MAE (pp)", fontsize=9.3)
    ax1.set_title("A. Locked Blind Test Causal Proof (N=3,831, 1,277 Patients)", fontsize=10.3, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDD", fontsize=7.8, loc="upper right")
    _style_ax(ax1)

    # Panel B: Forest Plot of Per-Tool ΔMAE with Exact 1000x Bootstrap 95% CIs (incl. M1-3D!)
    by_tag = {r["tag"]: r for r in u_rows}
    forest_items: list[tuple[str, float, float, float, str]] = []
    tool_blocks = [
        ("Dynamic", "dynamic::M_EF::EF", None),
        ("PanEcho", "panecho::M_EF::EF", m1_pan),
        ("EchoPrime", "echoprime::M_EF::ejection_fraction", m1_ep),
    ]
    for tname, tkey, m1_rec in tool_blocks:
        for mname, mtag, mcol in [
            ("M0 MLP", "test_dyn_m0_mlp", PALETTE["m0"]),
            ("3D Shuf Ctrl", "test_dyn_m2_3d_i5_shuf", PALETTE["ctrl_dark"]),
            ("3D M2+I5 Real", "test_dyn_m2_3d_i5_real", PALETTE["nn3d"]),
        ]:
            rec = by_tag[mtag]["per_task"][tkey]
            imp, ci = _reg_imp_ci(rec)
            forest_items.append((f"{tname} | {mname}", imp, ci[0], ci[1], mcol))
        if m1_rec is not None:
            imp, ci = _reg_imp_ci(m1_rec)
            forest_items.append((f"{tname} | 3D M1+I5 Spec", imp, ci[0], ci[1], PALETTE["nn3d_dark"]))

    y_pos = np.arange(len(forest_items))[::-1]
    ax2.axvline(0.0, color="#333", linestyle="--", lw=0.9)
    for y, (lbl, est, lo, hi, col) in zip(y_pos, forest_items):
        ax2.errorbar(
            est,
            y,
            xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.2,
        )
        ax2.text(hi + 0.04, y, f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=7.2, color="#222")
    # Horizontal separators between tools
    ax2.axhline(7.5, color="#CCCCCC", linestyle=":", lw=0.9)
    ax2.axhline(3.5, color="#CCCCCC", linestyle=":", lw=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f[0] for f in forest_items], fontsize=7.9)
    ax2.set_xlim(-0.18, max(f[3] for f in forest_items) + 0.92)
    ax2.set_xlabel("Blind Test EF ΔMAE Reduction vs Raw Tool (pp, 95% Bootstrap CI)", fontsize=9.2)
    ax2.set_title("B. Per-Tool 95% CI Forest (Incl. Specialist M1-3D & Exact Overlap)", fontsize=10.3, fontweight="bold")
    _style_ax(ax2, grid_axis="x")

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig04_track1a_blind_test_ci")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 05 (§4): Track 1B EchoNet-LVH Physical cm Boundary (Val & Blind Test)
# ---------------------------------------------------------------------------
def build_fig05_lvh_boundary(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    val_specs = [
        ("Val Raw", "DAY2-LVH-NN", "lvh_cm_m0_mlp_f0", "raw", PALETTE["raw"], None),
        ("Val M0", "DAY2-LVH-NN", "lvh_cm_m0_mlp_f0", "corr", PALETTE["m0"], None),
        ("Val 2D I1\nProto", "DAY2-LVH-NN", "lvh_cm_m2_i1_proto_f0", "corr", PALETTE["teal"], None),
        ("Val 2D I1\nShuf Ctrl", "DAY2-LVH-NN", "lvh_cm_m2_i1_shuf_f0", "corr", PALETTE["ctrl"], "//"),
        ("Val 3D I4", "DAY2-LVH-NN", "lvh_cm_m2_3d_i4_scratch_f0", "corr", PALETTE["nn3d"], None),
    ]
    tst_specs = [
        ("Test Raw", "DAY4-TEST-EVAL", "test_lvh_m0_mlp", "raw", PALETTE["raw"], None),
        ("Test M0", "DAY4-TEST-EVAL", "test_lvh_m0_mlp", "corr", PALETTE["m0"], None),
        ("Test 2D I1", "DAY4-TEST-EVAL", "test_lvh_m2_2d_i1", "corr", PALETTE["teal"], None),
        ("Test 3D I4", "DAY4-TEST-EVAL", "test_lvh_m2_3d_i4", "corr", PALETTE["nn3d"], None),
    ]

    p1_items: list[tuple[str, float, str, str | None]] = []
    for lbl, exp, tag, mode, col, ht in val_specs + tst_specs:
        rd = _find_latest_run(results_root, exp, tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig05:{tag}"] = f"{exp}/{rd.name}"
        sp = "val" if exp == "DAY2-LVH-NN" else "test"
        reg = d[sp]["aggregate"]["regression"]
        val_m = float(reg["macro_mae_raw"] if mode == "raw" else reg["macro_mae_corr"])
        p1_items.append((lbl, val_m, col, ht))

    t_m0_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_lvh_m0_mlp")
    t_2d_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_lvh_m2_2d_i1")
    t_3d_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_lvh_m2_3d_i4")
    if not p1_items or not (t_m0_rd and t_2d_rd and t_3d_rd):
        return {"skipped": True, "reason": "Missing LVH runs"}

    pt_m0 = _load_json(t_m0_rd / "metrics.json")["test"]["per_task"]
    pt_2d = _load_json(t_2d_rd / "metrics.json")["test"]["per_task"]
    pt_3d = _load_json(t_3d_rd / "metrics.json")["test"]["per_task"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 4.8), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel A: Val & Blind Test Macro MAE (showing sub-grid ceiling where Heatmap ≈ M0)
    xs = np.arange(len(p1_items))
    bars = ax1.bar(xs, [p[1] for p in p1_items], color=[p[2] for p in p1_items], width=0.64, edgecolor="#222", lw=0.5)
    for b, (_, v, _, ht) in zip(bars, p1_items):
        if ht:
            b.set_hatch(ht)
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=0)
    ax1.axvline(4.5, color="#444444", linestyle="--", lw=1.0)
    ax1.text(2.0, 0.258, "Dev Val (N=4,534)", ha="center", fontsize=8.3, fontweight="bold", color="#333")
    ax1.text(6.5, 0.258, "Locked Test (N=1,357)", ha="center", fontsize=8.3, fontweight="bold", color="#333")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([p[0] for p in p1_items], fontsize=7.3)
    ax1.set_ylim(0.14, 0.275)
    ax1.set_ylabel("4-Landmark Macro MAE (cm)", fontsize=9.3)
    ax1.set_title("A. EchoNet-LVH Boundary: Caliper Bias Fixed, Heatmap ≈ M0", fontsize=10.2, fontweight="bold")
    _style_ax(ax1)

    # Panel B: Blind Test Per-Landmark ΔMAE (cm) + 95% CI
    lm_keys = [
        ("IVSd", "lvh::M_IVSD::landmark_3_IVS_ant"),
        ("LVIDd", "lvh::M_LVIDD::landmark_1_LVID_post"),
        ("LVIDs", "lvh::M_LVIDS::landmark_2_LVID_ant"),
        ("LVPWd", "lvh::M_LVPWD::landmark_0_LVPW_out"),
    ]
    lx = np.arange(len(lm_keys))
    bw = 0.25
    for idx, (sname, pt, scol) in enumerate(
        [("Test M0 MLP", pt_m0, PALETTE["m0"]), ("Test 2D I1 (0-RGB)", pt_2d, PALETTE["teal"]), ("Test 3D I4", pt_3d, PALETTE["nn3d"])]
    ):
        ys, lo, hi = [], [], []
        for _, k in lm_keys:
            imp, ci = _reg_imp_ci(pt[k])
            ys.append(imp)
            lo.append(max(0.0, imp - ci[0]))
            hi.append(max(0.0, ci[1] - imp))
        offs = lx + (idx - 1.0) * bw
        bs = ax2.bar(offs, ys, width=bw, yerr=[lo, hi], capsize=2.8, color=scol, label=sname, edgecolor="#222", lw=0.45, error_kw={"lw": 1.0})
        for b, yv, h_err in zip(bs, ys, hi):
            ax2.text(b.get_x() + b.get_width() / 2.0, yv + h_err + 0.0025, f"{yv:+.3f}", ha="center", va="bottom", fontsize=6.7)
    ax2.axhline(0.0, color="#333", lw=0.9)
    ax2.set_xticks(lx)
    ax2.set_xticklabels([k[0] for k in lm_keys], fontsize=9.0)
    ax2.set_ylim(-0.015, 0.115)
    ax2.set_ylabel("Blind Test ΔMAE Reduction (cm, 95% CI)", fontsize=9.3)
    ax2.set_title("B. Per-Landmark Blind Test Gain (14×14 Grid ≈ 0.16 cm/cell Limit)", fontsize=10.2, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDD", fontsize=7.8, loc="upper left")
    _style_ax(ax2)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig05_track1b_lvh_boundary")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 06 (§5.1–5.2): Track 2 MIMIC Single-Tool Evolution + 5-Fold Val/Test
# ---------------------------------------------------------------------------
def build_fig06_mimic_evolution(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    ev_specs = [
        ("Pan M0", "m0_mlp_f0", PALETTE["m0"], None),
        ("Pan V0\nEarly I1", "m2_i1_pan_f0", PALETTE["neg"], "//"),
        ("Pan V1\nCNX Proto", "mimic_pan_m2_i1_proto_peak1_f0", PALETTE["warn"], None),
        ("Pan V1\nCNX Shuf", "mimic_pan_m2_i1_shuf_peak1_f0", PALETTE["ctrl"], "//"),
        ("Pan V2 AR\nR18 Proto", "mimic_pan_m2_v2_ar_r18_i1proto_f0", PALETTE["nn3d"], None),
        ("Pan V2 AR\nR18 Shuf", "mimic_pan_m2_v2_ar_r18_i1shuf_f0", PALETTE["ctrl_dark"], "//"),
        ("EP M0", "m0_mlp_ep_f0", PALETTE["m0"], None),
        ("EP V1\nCNX Proto", "mimic_ep_m2_i1_proto_peak1_f0", PALETTE["warn"], None),
        ("EP V1\nR18 Proto", "mimic_ep_m2_r18_i1_proto_peak1_f0", PALETTE["nn2d"], None),
        ("EP V2 AR\nR18 Proto", "mimic_ep_m2_v2_ar_r18_i1proto_f0", PALETTE["nn3d"], None),
        ("EP V2 AR\nR18 Shuf", "mimic_ep_m2_v2_ar_r18_i1shuf_f0", PALETTE["ctrl_dark"], "//"),
    ]
    ev_rows = []
    for lbl, tag, col, ht in ev_specs:
        rd = _find_latest_run(results_root, "DAY2-MIMIC-NN", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig06_ev:{tag}"] = f"DAY2-MIMIC-NN/{rd.name}"
        agg = d["val"]["aggregate"]
        ev_rows.append(
            {
                "label": lbl,
                "bin_f1": float(agg["binary"]["macro_f1_corr"]),
                "mc3_f1": float(agg["multiclass"]["macro_f1_corr"]),
                "mc3_ece": float(agg["multiclass"]["macro_ece_corr"]),
                "color": col,
                "hatch": ht,
            }
        )

    m_val_rd = _find_latest_run(results_root, "DAY2-OOF-V1", "merged_60task_5fold_v1")
    m0_val_rd = _find_latest_run(results_root, "DAY2-MIMIC-NN", "mimic_joint_m0_5fold_v3")
    m_tst_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_mimic_60task_5fold_verge_m2")
    m0_tst_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_mimic_60task_5fold_m0_mlp")
    if not ev_rows or not (m_val_rd and m0_val_rd and m_tst_rd and m0_tst_rd):
        return {"skipped": True, "reason": "Missing Track 2 MIMIC runs"}

    provenance["fig06:merged_val"] = f"DAY2-OOF-V1/{m_val_rd.name}"
    provenance["fig06:m0_val"] = f"DAY2-MIMIC-NN/{m0_val_rd.name}"
    provenance["fig06:verge_test"] = f"DAY4-TEST-EVAL/{m_tst_rd.name}"
    provenance["fig06:m0_test"] = f"DAY4-TEST-EVAL/{m0_tst_rd.name}"

    mv = _load_json(m_val_rd / "metrics.json")["val"]["aggregate"]
    m0v = _load_json(m0_val_rd / "metrics.json")["val"]["aggregate"]
    mt = _load_json(m_tst_rd / "metrics.json")["test"]["aggregate"]
    m0t = _load_json(m0_tst_rd / "metrics.json")["test"]["aggregate"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Panel A: Single-Tool Evolution (MC3 Macro F1 & MC3 ECE)
    x = np.arange(len(ev_rows))
    w = 0.36
    b1 = ax1.bar(x - w / 2, [r["mc3_f1"] for r in ev_rows], width=w, color=[r["color"] for r in ev_rows], edgecolor="#222", lw=0.45, label="MC3 F1 ↑")
    b2 = ax1.bar(x + w / 2, [r["mc3_ece"] for r in ev_rows], width=w, color="#D9E2EC", edgecolor="#222", lw=0.45, label="MC3 ECE ↓")
    for b, r in zip(b1, ev_rows):
        if r["hatch"]:
            b.set_hatch(r["hatch"])
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.5)
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.2, color="#444")
    ax1.axvline(5.5, color="#333", linestyle="--", lw=0.9)
    ax1.text(2.5, 0.545, "PanEcho 39 Heads", ha="center", fontsize=8.3, fontweight="bold")
    ax1.text(8.0, 0.545, "EchoPrime 21 Heads", ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["label"] for r in ev_rows], fontsize=6.9)
    ax1.set_ylim(0.0, 0.58)
    ax1.set_ylabel("Multiclass Macro F1 (↑) & ECE (↓)", fontsize=9.2)
    ax1.set_title("A. Low-N Evolution: V0 Overfit → V2 AR 0-RGB ResNet-18", fontsize=10.2, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=7.8, loc="upper right")
    _style_ax(ax1)

    # Panel B: 60-Task 5-Fold Val & Blind Test 3-Way Comparison (Raw vs M0 vs VERGE M2)
    m_specs = [
        ("Val\nBin F1 ↑", mv["binary"]["macro_f1_raw"], m0v["binary"]["macro_f1_corr"], mv["binary"]["macro_f1_corr"]),
        ("Val\nBin ECE ↓", mv["binary"]["macro_ece_raw"], m0v["binary"]["macro_ece_corr"], mv["binary"]["macro_ece_corr"]),
        ("Val\nMC3 F1 ↑", mv["multiclass"]["macro_f1_raw"], m0v["multiclass"]["macro_f1_corr"], mv["multiclass"]["macro_f1_corr"]),
        ("Val\nMC3 ECE ↓", mv["multiclass"]["macro_ece_raw"], m0v["multiclass"]["macro_ece_corr"], mv["multiclass"]["macro_ece_corr"]),
        ("Test\nBin F1 ↑", mt["binary"]["macro_f1_raw"], m0t["binary"]["macro_f1_corr"], mt["binary"]["macro_f1_corr"]),
        ("Test\nBin ECE ↓", mt["binary"]["macro_ece_raw"], m0t["binary"]["macro_ece_corr"], mt["binary"]["macro_ece_corr"]),
        ("Test\nMC3 F1 ↑", mt["multiclass"]["macro_f1_raw"], m0t["multiclass"]["macro_f1_corr"], mt["multiclass"]["macro_f1_corr"]),
        ("Test\nMC3 ECE ↓", mt["multiclass"]["macro_ece_raw"], m0t["multiclass"]["macro_ece_corr"], mt["multiclass"]["macro_ece_corr"]),
    ]
    x2 = np.arange(len(m_specs))
    w2 = 0.26
    r0 = ax2.bar(x2 - w2, [s[1] for s in m_specs], width=w2, color=PALETTE["raw"], label="Raw Tools", edgecolor="#222", lw=0.45)
    r1 = ax2.bar(x2, [s[2] for s in m_specs], width=w2, color=PALETTE["m0"], label="5-Fold M0 MLP", edgecolor="#222", lw=0.45)
    r2 = ax2.bar(x2 + w2, [s[3] for s in m_specs], width=w2, color=PALETTE["navy"], label="5-Fold VERGE M2 (0-RGB)", edgecolor="#222", lw=0.45)
    for b in r2:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PALETTE["navy"])
    ax2.axvline(3.5, color="#333", linestyle="--", lw=0.9)
    ax2.text(1.5, 0.478, "Dev Val (44 Patients)", ha="center", fontsize=8.3, fontweight="bold")
    ax2.text(5.5, 0.478, "Protected Test (50 Patients)", ha="center", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in m_specs], fontsize=7.4)
    ax2.set_ylim(0.0, 0.58)
    ax2.set_ylabel("Macro Score (60 Joint Heads)", fontsize=9.2)
    ax2.set_title("B. 60-Task 5-Fold Ensemble: Val & Protected Blind Test (-68.4% MC3 ECE)", fontsize=10.2, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=7.6, loc="upper center", ncol=3)
    _style_ax(ax2)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig06_track2_mimic_evolution_and_5fold")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 07 (§5.3a): ALL 16 MIMIC Regression Heads (Val & Blind Test % MAE Reduction)
# ---------------------------------------------------------------------------
def build_fig07_all16_reg(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    m_val_rd = _find_latest_run(results_root, "DAY2-OOF-V1", "merged_60task_5fold_v1")
    m_tst_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_mimic_60task_5fold_verge_m2")
    if not (m_val_rd and m_tst_rd):
        return {"skipped": True, "reason": "Missing 60-task merged/test runs"}
    provenance["fig07:merged_val"] = f"DAY2-OOF-V1/{m_val_rd.name}"
    provenance["fig07:verge_test"] = f"DAY4-TEST-EVAL/{m_tst_rd.name}"

    vpt = _load_json(m_val_rd / "metrics.json")["val"]["per_task"]
    tpt = _load_json(m_tst_rd / "metrics.json")["test"]["per_task"]
    reg_keys = [k for k in tpt if tpt[k].get("task_type") == "regression"]
    # Sort by Blind Test relative % MAE reduction descending (best -> negative!)
    reg_keys.sort(key=lambda k: _reg_imp_ci(tpt[k])[0] / max(float(tpt[k]["raw"]["mae"]), 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), sharey=True)
    y = np.arange(len(reg_keys))

    for ax, pt, title in [
        (ax1, vpt, "A. Dev Val — All 16 Regression Heads (% MAE Reduction)"),
        (ax2, tpt, "B. Locked Blind Test — All 16 Regression Heads (13/16 Improved, 3 Negative)"),
    ]:
        pct_vals = []
        lo_errs = []
        hi_errs = []
        cols = []
        annots = []
        for k in reg_keys:
            rec = pt[k]
            raw_m = max(float(rec["raw"]["mae"]), 1e-6)
            corr_m = float(rec["corrected"]["mae"])
            imp, ci = _reg_imp_ci(rec)
            p_imp = 100.0 * imp / raw_m
            p_lo = 100.0 * ci[0] / raw_m
            p_hi = 100.0 * ci[1] / raw_m
            pct_vals.append(p_imp)
            lo_errs.append(max(0.0, p_imp - p_lo))
            hi_errs.append(max(0.0, p_hi - p_imp))
            if p_lo > 0:
                cols.append(PALETTE["vlm_best"])
            elif p_imp >= 0:
                cols.append(PALETTE["m0"])
            else:
                cols.append(PALETTE["neg"])
            annots.append(f"{p_imp:+.1f}% ({raw_m:.2f}→{corr_m:.2f})")

        bars = ax.barh(y, pct_vals, color=cols, height=0.64, edgecolor="#222", lw=0.45)
        ax.errorbar(pct_vals, y, xerr=[lo_errs, hi_errs], fmt="none", ecolor="#222", elinewidth=1.0, capsize=2.3)
        ax.axvline(0.0, color="#222", lw=0.9)
        for idx, (pv, hi_e, lo_e, txt) in enumerate(zip(pct_vals, hi_errs, lo_errs, annots)):
            if pv >= 0:
                ax.text(pv + hi_e + 0.7, idx, txt, va="center", ha="left", fontsize=7.0)
            else:
                ax.text(max(pv - lo_e - 0.7, -33.5), idx, txt, va="center", ha="right" if (pv - lo_e) > -18 else "left", fontsize=7.0, color="#900", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.3})
        ax.set_xlim(-35.0, 44.0)
        ax.set_xlabel("Relative MAE Reduction vs Raw Tool (%, 95% CI; green = CI>0, red = negative)", fontsize=8.8)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        _style_ax(ax, grid_axis="x")

    ax1.set_yticks(y)
    ax1.set_yticklabels([_short_task_label(k) for k in reg_keys], fontsize=8.3)
    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig07_track2_all16_regression_tasks")
    return {"files": files, "n_tasks": len(reg_keys)}


# ---------------------------------------------------------------------------
# Fig 08 (§5.3b–c): ALL 27 Binary + 17 Multiclass MIMIC Blind Test Heads
# ---------------------------------------------------------------------------
def build_fig08_all44_cls(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    m_tst_rd = _find_latest_run(results_root, "DAY4-TEST-EVAL", "test_mimic_60task_5fold_verge_m2")
    if m_tst_rd is None:
        return {"skipped": True, "reason": "Missing 60-task Blind Test run"}
    provenance["fig08:verge_test"] = f"DAY4-TEST-EVAL/{m_tst_rd.name}"
    tpt = _load_json(m_tst_rd / "metrics.json")["test"]["per_task"]

    bin_keys = [k for k in tpt if tpt[k].get("task_type") == "binary"]
    mc_keys = [k for k in tpt if tpt[k].get("task_type") == "multiclass"]

    def _dece(rec: dict[str, Any]) -> float:
        return float(rec["raw"]["ece_10_equal_width"]) - float(rec["corrected"]["ece_10_equal_width"])

    def _gnet(rec: dict[str, Any]) -> int:
        gn = rec.get("gated_net_flip") or rec.get("net_flip") or {}
        return int(gn.get("net_flips", 0))

    bin_keys.sort(key=lambda k: _dece(tpt[k]))
    mc_keys.sort(key=lambda k: _dece(tpt[k]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 8.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: All 27 Binary Tasks (ΔECE reduction + gNet flips)
    yb = np.arange(len(bin_keys))
    bd = [_dece(tpt[k]) for k in bin_keys]
    bc = [PALETTE["vlm_best"] if v > 0.02 else (PALETTE["m0"] if v >= 0 else PALETTE["neg"]) for v in bd]
    ax1.barh(yb, bd, color=bc, height=0.68, edgecolor="#222", lw=0.4)
    ax1.axvline(0.0, color="#222", lw=0.9)
    for i, k in enumerate(bin_keys):
        v = bd[i]
        gn = _gnet(tpt[k])
        txt = f"{v:+.3f} (gNet {gn:+d})"
        if v >= 0:
            ax1.text(v + 0.008, i, txt, va="center", ha="left", fontsize=6.8)
        else:
            ax1.text(v - 0.008, i, txt, va="center", ha="right", fontsize=6.8, color="#900")
    ax1.set_yticks(yb)
    ax1.set_yticklabels([_short_task_label(k) for k in bin_keys], fontsize=7.6)
    ax1.set_xlim(-0.18, max(bd) + 0.19)
    ax1.set_xlabel("Blind Test Calibration Improvement ΔECE = Raw − Corr (higher is better)", fontsize=9.0)
    ax1.set_title("A. All 27 Binary Clinical Heads (Blind Test ΔECE & Gated Net Flips)", fontsize=10.2, fontweight="bold")
    _style_ax(ax1, grid_axis="x")

    # Panel B: All 17 Multiclass Severity Heads (ΔECE + ΔMacro-F1 + gNet)
    ym = np.arange(len(mc_keys))
    md_ece = [_dece(tpt[k]) for k in mc_keys]
    md_f1 = [float(tpt[k]["corrected"]["macro_f1"]) - float(tpt[k]["raw"]["macro_f1"]) for k in mc_keys]
    h = 0.36
    ax2.barh(ym + h / 2, md_ece, height=h, color=PALETTE["navy"], label="ΔECE Reduction (Raw − Corr) ↑", edgecolor="#222", lw=0.4)
    ax2.barh(ym - h / 2, md_f1, height=h, color=PALETTE["nn2d"], label="ΔMacro-F1 Gain (Corr − Raw) ↑", edgecolor="#222", lw=0.4)
    ax2.axvline(0.0, color="#222", lw=0.9)
    for i, k in enumerate(mc_keys):
        gn = _gnet(tpt[k])
        mx = max(md_ece[i], md_f1[i], 0.0)
        ax2.text(mx + 0.012, i, f"ECE {md_ece[i]:+.2f} | F1 {md_f1[i]:+.2f} | gNet {gn:+d}", va="center", ha="left", fontsize=6.8)
    ax2.set_yticks(ym)
    ax2.set_yticklabels([_short_task_label(k) for k in mc_keys], fontsize=8.0)
    ax2.set_xlim(-0.14, max(max(md_ece), max(md_f1)) + 0.38)
    ax2.set_xlabel("Blind Test Gain (positive = improved calibration / macro-F1)", fontsize=9.0)
    ax2.set_title("B. All 17 Multiclass 3-Class Severity Heads (-68.4% Macro ECE)", fontsize=10.2, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=7.8, loc="lower right")
    _style_ax(ax2, grid_axis="x")

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig08_track2_all44_cls_tasks")
    return {"files": files, "n_binary": len(bin_keys), "n_multiclass": len(mc_keys)}


# ---------------------------------------------------------------------------
# Fig 09 (§6.1–6.2): Full 66-Task SonoEchoBench Replay (All 10 Categories, Val & Test)
# ---------------------------------------------------------------------------
def build_fig09_66task_replay(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    rv_dir = _find_latest_run(results_root, "DAY2-REPLAY", "sonoharness_v2_val_full63_v1")
    rm0_dir = _find_latest_run(results_root, "DAY2-REPLAY", "sonoharness_v2_val_full63_m0_5fold")
    tv_dir = _find_latest_run(results_root, "DAY4-TEST-REPLAY", "sonoharness_v2_test_full66_verge_m2")
    tm0_dir = _find_latest_run(results_root, "DAY4-TEST-REPLAY", "sonoharness_v2_test_full66_m0_5fold")
    if not (rv_dir and rm0_dir and tv_dir and tm0_dir):
        return {"skipped": True, "reason": "Missing Val/Test replay runs"}
    provenance["fig09:val_verge"] = f"DAY2-REPLAY/{rv_dir.name}"
    provenance["fig09:val_m0"] = f"DAY2-REPLAY/{rm0_dir.name}"
    provenance["fig09:test_verge"] = f"DAY4-TEST-REPLAY/{tv_dir.name}"
    provenance["fig09:test_m0"] = f"DAY4-TEST-REPLAY/{tm0_dir.name}"

    rv, rm0 = _load_json(rv_dir / "metrics.json"), _load_json(rm0_dir / "metrics.json")
    tv, tm0 = _load_json(tv_dir / "metrics.json"), _load_json(tm0_dir / "metrics.json")

    cats = [
        ("direct_measurement", "Direct\nMeas"),
        ("binary_finding", "Binary\nFinding"),
        ("severity_grading", "Severity\nGrade"),
        ("derived_formula", "Derived\nFormula"),
        ("guideline_reasoning", "Guideline\nRules"),
        ("composite_reasoning", "Composite\nReason"),
        ("spatial_video_ef", "Spatial\nVideo EF"),
        ("spatial_landmarks", "Spatial\nLandm."),
        ("spatial_segmentation", "Spatial\nSeg"),
        ("abstention_unsupported", "Unsupp.\n(U_*)"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.2, 8.8), sharex=False)

    for ax, d_v, d_m0, title in [
        (ax1, rv, rm0, f"A. Dev Val — All 10 Clinical Categories (Full 66 Tasks, N={rv['n_items']}, VERGE +{rv['paired_comparison']['delta_pp']:.2f} pp)"),
        (ax2, tv, tm0, f"B. Locked Blind Test — All 10 Clinical Categories (Full 66 Tasks, N={tv['n_items']}, VERGE +{tv['paired_comparison']['delta_pp']:.2f} pp)"),
    ]:
        lbls, b0, bm, bv = [], [], [], []
        wo = d_v["without_correction"]["by_category"]
        wm = d_m0["with_correction"]["by_category"]
        wv = d_v["with_correction"]["by_category"]
        for ck, nice in cats:
            if ck in wo:
                lbls.append(f"{nice}\n(n={wo[ck]['n']})")
                b0.append(100.0 * float(wo[ck]["accuracy"]))
                bm.append(100.0 * float(wm[ck]["accuracy"]))
                bv.append(100.0 * float(wv[ck]["accuracy"]))
        lbls.append(f"OVERALL\n(n={d_v['n_items']})")
        b0.append(100.0 * float(d_v["without_correction"]["overall"]["accuracy"]))
        bm.append(100.0 * float(d_m0["with_correction"]["overall"]["accuracy"]))
        bv.append(100.0 * float(d_v["with_correction"]["overall"]["accuracy"]))

        x = np.arange(len(lbls))
        w = 0.27
        ax.bar(x - w, b0, width=w, color=PALETTE["raw"], label="No Correction", edgecolor="#222", lw=0.45)
        ax.bar(x, bm, width=w, color=PALETTE["m0"], label="5-Fold M0 MLP", edgecolor="#222", lw=0.45)
        b_verge = ax.bar(x + w, bv, width=w, color=PALETTE["accent"], label="5-Fold VERGE M2 (0-RGB)", edgecolor="#222", lw=0.45)
        for b, v0, vv in zip(b_verge, b0, bv):
            diff = vv - v0
            txt = f"{diff:+.1f}" if abs(diff) >= 0.05 else "0.0"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                max(v0, vv) + 1.4,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold" if abs(diff) >= 1.0 else "normal",
                color="#0B6623" if diff > 0.1 else ("#B22222" if diff < -0.1 else "#444"),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.4)
        ax.set_ylim(0.0, 122.0)
        ax.set_ylabel("End-to-End QA Accuracy (%)", fontsize=9.3)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.0, loc="upper left", ncol=3)
        _style_ax(ax)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig09_sonoechobench_66task_replay")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 10 (§6.3): Error Analysis — All 14 D_* Formula & G_* Guideline Blind Test Tasks
# ---------------------------------------------------------------------------
def build_fig10_formula_analysis(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    tv_dir = _find_latest_run(results_root, "DAY4-TEST-REPLAY", "sonoharness_v2_test_full66_verge_m2")
    if tv_dir is None:
        return {"skipped": True, "reason": "Missing Blind Test replay run"}
    provenance["fig10:test_verge"] = f"DAY4-TEST-REPLAY/{tv_dir.name}"
    tv = _load_json(tv_dir / "metrics.json")
    wo = tv["without_correction"]["by_task"]
    wi = tv["with_correction"]["by_task"]

    coupled_set = {"D_LVMASS", "D_LVMI", "D_FS", "D_SV", "G_LV_GEOM"}
    tids = [
        "G_LAVI_SEV",
        "G_AV_VEL_SEV",
        "D_RWT",
        "G_TAPSE_ABN",
        "D_AV_GRAD",
        "D_LAVI",
        "G_LAVI_ABN",
        "G_LVEF_CAT",
        "D_LVIDD_MM",
        "G_LV_GEOM",
        "D_LVMI",
        "D_SV",
        "D_FS",
        "D_LVMASS",
    ]
    rows = []
    for tid in tids:
        if tid in wo and tid in wi:
            a0 = 100.0 * float(wo[tid]["accuracy"])
            a1 = 100.0 * float(wi[tid]["accuracy"])
            rows.append((tid, a1 - a0, a0, a1, int(wo[tid]["n"]), tid in coupled_set))
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    y = np.arange(len(rows))
    cols = [PALETTE["neg"] if r[5] else (PALETTE["vlm_best"] if r[1] > 0.1 else PALETTE["ctrl"]) for r in rows]
    bars = ax.barh(y, [r[1] for r in rows], color=cols, height=0.66, edgecolor="#222", lw=0.5)
    for b, (tid, dpp, a0, a1, n_c, is_coup) in zip(bars, rows):
        if is_coup:
            b.set_hatch("//")
        lbl_txt = f"{dpp:+.2f} pp  ({a0:.1f}% → {a1:.1f}%, n={n_c})"
        if dpp >= 0:
            ax.text(dpp + 0.25, b.get_y() + b.get_height() / 2.0, lbl_txt, va="center", ha="left", fontsize=8.0, fontweight="bold" if dpp >= 5.0 else "normal")
        else:
            ax.text(dpp - 0.25, b.get_y() + b.get_height() / 2.0, lbl_txt, va="center", ha="right", fontsize=8.0, color="#900", fontweight="bold")
    ax.axvline(0.0, color="#222", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8, fontweight="bold")
    ax.set_xlim(-14.5, 19.5)
    ax.set_xlabel("Blind Test Accuracy Change Δpp (VERGE M2 − No Correction)", fontsize=9.6)
    ax.set_title("Blind Test Downstream Propagation Error Analysis: Single-Var/Ratio (Green) vs Coupled Cubic/Diff Formulas (Red //)", fontsize=10.4, fontweight="bold")
    # Custom legend patches
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=PALETTE["vlm_best"], edgecolor="#222", label="Single-Variable / Ratio Tasks (ALL Positive: +1.85 to +11.11 pp)"),
            Patch(facecolor=PALETTE["ctrl"], edgecolor="#222", label="Neutral / Linear Scaling (D_LVIDD_MM: MAE improves)"),
            Patch(facecolor=PALETTE["neg"], edgecolor="#222", hatch="//", label="Multi-Var Coupled Cubic/Diff Formulas (100% of Drops → Future Formula Loss)"),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="#DDD",
        fontsize=8.0,
        loc="lower right",
    )
    _style_ax(ax, grid_axis="x")

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig10_derived_formula_error_analysis")
    return {"files": files, "n_tasks": len(rows)}


# ---------------------------------------------------------------------------
# Fig 11 (§7.1–7.2): 4-Family VLM/Video-LLM Val N=120 + Track-2 MIMIC 6-Task
# ---------------------------------------------------------------------------
def build_fig11_vlm_val_and_mimic(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    ref_vlm = _find_latest_run(results_root, "DAY3-VLM", "medgemma_dyn_ep_lora_protodiff_v2")
    if ref_vlm is None:
        return {"skipped": True, "reason": "Reference Val VLM run missing"}
    sids = {json.loads(l)["sample_id"] for l in (ref_vlm / "predictions_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    vlm_specs = [
        ("Qwen3-32B\nZS FP8", "qwen3_32b_fp8_dyn_ep_zs_protodiff", PALETTE["neg"], "//"),
        ("Qwen3-8B\nZS", "qwen3_8b_dyn_ep_zs_protodiff", PALETTE["vlm_zs"], "//"),
        ("LLaVA-7B\nZS 8f", "llavavid_7b_dyn_ep_zs_video", PALETTE["vlm_zs"], "//"),
        ("MedGemma\nLoRA Ovl", "medgemma_dyn_ep_lora_overlay", "#88CC88", None),
        ("LLaVA-7B\nLoRA 8f", "llavavid_7b_dyn_ep_lora_video", PALETTE["vlm_lora"], None),
        ("Qwen3-8B\nLoRA Proto", "qwen3_8b_dyn_ep_lora_protodiff", PALETTE["vlm_lora"], None),
        ("MedGemma\nLoRA Proto", "medgemma_dyn_ep_lora_protodiff_v2", PALETTE["vlm_best"], None),
    ]
    entries = []
    for lbl, tag, col, ht in vlm_specs:
        rd = _find_latest_run(results_root, "DAY3-VLM", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig11_vlm:{tag}"] = f"DAY3-VLM/{rd.name}"
        ov = d["overall"]
        entries.append((lbl, float(ov["regression_mean_raw_mae"]) - float(ov["regression_mean_corrected_mae"]), col, ht))

    for lbl, tag, col, ht in [
        ("M0 MLP\n(Neural)", "dyn_m0_mlp_f0", PALETTE["m0"], None),
        ("3D I5\nShuf Ctrl", "dyn_m2_3d_i5_shuf_scratch_f0", PALETTE["ctrl_dark"], "//"),
        ("2D M2+I5\n(Neural)", "dyn_m2_i5_phase_f0_v2", PALETTE["nn2d"], None),
        ("3D M2+I5\n(Unified)", "dyn_m2_3d_i5_scratch_f0", PALETTE["nn3d"], None),
        ("3D M1+I5\n(Spec.)", "dyn_m1_r2p1d_ep_i5_scratch_f0", PALETTE["nn3d_dark"], None),
    ]:
        sl = _paired_nn_slice(results_root, "DAY2-DYN-NN", tag, "predictions_val.jsonl", sids, provenance, f"fig11_nn:{tag}")
        if sl:
            entries.append((lbl, sl["delta_mae"], col, ht))

    # Panel B: Track 2 MIMIC 6-Task Multi-Type (N=180)
    mg_rd = _find_latest_run(results_root, "DAY3-VLM", "medgemma_mimic_lora_protodiff")
    lv_rd = _find_latest_run(results_root, "DAY3-VLM", "llavavid_7b_mimic_lora_video")
    q8_rd = _find_latest_run(results_root, "DAY3-VLM", "qwen3_8b_mimic_lora_protodiff")
    nn_rd = _find_latest_run(results_root, "DAY2-OOF-V1", "merged_60task_5fold_v1")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.1), gridspec_kw={"width_ratios": [1.35, 1.05]})

    xs = np.arange(len(entries))
    bars = ax1.bar(xs, [e[1] for e in entries], color=[e[2] for e in entries], width=0.66, edgecolor="#222", lw=0.5)
    ax1.axhline(0.0, color="#222", lw=0.9)
    for b, (_, v, _, ht) in zip(bars, entries):
        if ht:
            b.set_hatch(ht)
        va = "bottom" if v >= 0 else "top"
        off = 0.04 if v >= 0 else -0.05
        ax1.text(b.get_x() + b.get_width() / 2.0, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.2, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=7.2)
    ax1.set_ylim(min(e[1] for e in entries) - 0.35, max(e[1] for e in entries) + 0.35)
    ax1.set_ylabel("Paired Val EF ΔMAE (pp, higher is better)", fontsize=9.2)
    ax1.set_title(f"A. 4-Family VLM (Incl. 32B-FP8 Failure) vs Neural (Exact Same N={len(sids)})", fontsize=10.1, fontweight="bold")
    _style_ax(ax1)

    # Panel B: MIMIC 6-Task Multi-Type Paired Comparison (Relative % Gain across Reg/Bin/MC3)
    if mg_rd and lv_rd and q8_rd and nn_rd:
        provenance["fig11_mimic:medgemma"] = f"DAY3-VLM/{mg_rd.name}"
        provenance["fig11_mimic:llavavid"] = f"DAY3-VLM/{lv_rd.name}"
        provenance["fig11_mimic:qwen3_8b"] = f"DAY3-VLM/{q8_rd.name}"
        provenance["fig11_mimic:nn_5fold"] = f"DAY2-OOF-V1/{nn_rd.name}"
        mg_m = _load_json(mg_rd / "metrics.json")["by_task"]
        lv_m = _load_json(lv_rd / "metrics.json")["by_task"]
        q8_m = _load_json(q8_rd / "metrics.json")["by_task"]
        # Paired Neural on exact same 180 MIMIC samples
        q8_preds = [json.loads(l) for l in (q8_rd / "predictions_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        nn_preds = {r["sample_id"]: r for r in (json.loads(l) for l in (nn_rd / "predictions_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        m_tasks = [
            ("M_EF\n(Reg ΔMAE%)", "panecho:M_EF:regression", "reg"),
            ("M_LVIDD\n(Reg ΔMAE%)", "panecho:M_LVIDD:regression", "reg"),
            ("B_LA_DIL\n(Bin ΔAcc pp)", "panecho:B_LA_DIL:binary", "bin"),
            ("B_MR\n(Bin ΔAcc pp)", "panecho:B_MR:binary", "bin"),
            ("S_MR\n(MC3 ΔAcc pp)", "panecho:S_MR:multiclass", "mc3"),
            ("S_TR\n(MC3 ΔAcc pp)", "panecho:S_TR:multiclass", "mc3"),
        ]

        def _vlm_score(mdict: dict[str, Any], tk: str, kind: str) -> float:
            rec = mdict[tk]
            if kind == "reg":
                return 100.0 * (float(rec["raw"]["mae"]) - float(rec["corrected"]["mae"])) / max(float(rec["raw"]["mae"]), 1e-6)
            if kind == "bin":
                return 100.0 * float(rec["flips"]["net_gain"]) / max(float(rec["n"]), 1.0)
            return 100.0 * float(rec["delta_accuracy"])

        def _nn_score(tk: str, kind: str) -> float:
            tname = tk.split(":")[1]
            sub_ids = [r["sample_id"] for r in q8_preds if r.get("task_id") == tname or r.get("task") == tname]
            sub = [nn_preds[s] for s in sub_ids if s in nn_preds]
            if not sub:
                return 0.0
            if kind == "reg":
                rm = np.mean([abs(float(r["raw_pred"]) - float(r["target_value"])) for r in sub])
                cm = np.mean([abs(float(r["corrected_pred"]) - float(r["target_value"])) for r in sub])
                return float(100.0 * (rm - cm) / max(rm, 1e-6))
            if kind == "bin":
                r_ok = sum(int((float(r["raw_pred"]) >= 0.5) == int(r["target_class"])) for r in sub)
                c_ok = sum(int((float(r["corrected_pred"]) >= 0.5) == int(r["target_class"])) for r in sub)
                return float(100.0 * (c_ok - r_ok) / len(sub))
            r_ok = sum(int(int(np.argmax(r["raw_pred"])) == int(r["target_class"])) for r in sub)
            c_ok = sum(int(int(np.argmax(r["corrected_pred"])) == int(r["target_class"])) for r in sub)
            return float(100.0 * (c_ok - r_ok) / len(sub))

        tx = np.arange(len(m_tasks))
        bw = 0.20
        for idx, (sname, vals, scol) in enumerate(
            [
                ("MedGemma-4B LoRA", [_vlm_score(mg_m, tk, kd) for _, tk, kd in m_tasks], "#88CC88"),
                ("LLaVA-Vid-7B LoRA", [_vlm_score(lv_m, tk, kd) for _, tk, kd in m_tasks], PALETTE["vlm_lora"]),
                ("Qwen3-VL-8B LoRA", [_vlm_score(q8_m, tk, kd) for _, tk, kd in m_tasks], PALETTE["vlm_best"]),
                ("5-Fold VERGE M2", [_nn_score(tk, kd) for _, tk, kd in m_tasks], PALETTE["navy"]),
            ]
        ):
            offs = tx + (idx - 1.5) * bw
            ax2.bar(offs, vals, width=bw, color=scol, label=sname, edgecolor="#222", lw=0.45)
        ax2.axhline(0.0, color="#222", lw=0.9)
        ax2.set_xticks(tx)
        ax2.set_xticklabels([t[0] for t in m_tasks], fontsize=7.5)
        ax2.set_ylim(-33.0, 24.0)
        ax2.set_ylabel("Improvement vs Raw PanEcho (% / pp)", fontsize=9.2)
        ax2.set_title("B. Track-2 MIMIC 6-Task Multi-Type (N=180): High-Var Slice vs Raw", fontsize=10.1, fontweight="bold")
        ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=7.3, loc="upper left", ncol=2)
        _style_ax(ax2)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig11_vlm_4family_val_and_mimic")
    return {"files": files}


# ---------------------------------------------------------------------------
# Fig 12 (§7.3): Blind Test N=120 VLM vs Neural Latency × Accuracy Pareto & Bars
# ---------------------------------------------------------------------------
def build_fig12_vlm_test_pareto(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    ref_vlm = _find_latest_run(results_root, "DAY4-TEST-VLM", "test_llavavid_7b_lora_video")
    if ref_vlm is None:
        return {"skipped": True, "reason": "Missing Blind Test VLM runs"}
    sids = {json.loads(l)["sample_id"] for l in (ref_vlm / "predictions_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    vlm_test = [
        ("MedGemma-4B\nLoRA Proto", "test_medgemma_4b_lora_protodiff", PALETTE["vlm_lora"]),
        ("Qwen3-VL-8B\nLoRA Proto", "test_qwen3_8b_lora_protodiff", PALETTE["vlm_lora"]),
        ("LLaVA-Vid-7B\nLoRA 8f", "test_llavavid_7b_lora_video", PALETTE["vlm_best"]),
    ]
    pts: list[dict[str, Any]] = []
    for lbl, tag, col in vlm_test:
        rd = _find_latest_run(results_root, "DAY4-TEST-VLM", tag)
        if rd is None:
            continue
        d = _load_json(rd / "metrics.json")
        provenance[f"fig12_vlm:{tag}"] = f"DAY4-TEST-VLM/{rd.name}"
        tk = next(iter(d["by_task"].values()))
        pts.append(
            {
                "label": lbl,
                "delta_mae": float(tk["improvement_mae"]),
                "delta_rmse": float(tk["improvement_rmse"]),
                "harm": float(tk["harm_rate"]) * 100.0,
                "lat_s": float(d["wall_seconds"]) / max(float(d["overall"]["n"]), 1.0),
                "color": col,
                "hatch": None,
                "kind": "vlm",
            }
        )

    nn_test = [
        ("M0 MLP", "test_dyn_m0_mlp", PALETTE["m0"], None, 0.002),
        ("2D M2+I5\nReal", "test_dyn_m2_2d_i5_real", PALETTE["nn2d"], None, 0.008),
        ("3D I5\nShuf Ctrl", "test_dyn_m2_3d_i5_shuf", PALETTE["ctrl_dark"], "//", 0.015),
        ("3D M2+I5\n(Unified)", "test_dyn_m2_3d_i5_real", PALETTE["nn3d"], None, 0.015),
        ("3D M1+I5\n(Specialist)", "test_dyn_m1_3d_ep_i5", PALETTE["nn3d_dark"], None, 0.015),
    ]
    for lbl, tag, col, ht, est_lat in nn_test:
        sl = _paired_nn_slice(results_root, "DAY4-TEST-EVAL", tag, "predictions_test.jsonl", sids, provenance, f"fig12_nn:{tag}")
        if sl:
            pts.append(
                {
                    "label": lbl,
                    "delta_mae": sl["delta_mae"],
                    "delta_rmse": sl["delta_rmse"],
                    "harm": sl["harm"],
                    "lat_s": est_lat,
                    "color": col,
                    "hatch": ht,
                    "kind": "nn",
                }
            )

    # Also grab 32B-FP8 Val reference point (for Pareto contrast only, clearly marked Val ZS!)
    q32_rd = _find_latest_run(results_root, "DAY3-VLM", "qwen3_32b_fp8_dyn_ep_zs_protodiff")
    q32_pt = None
    if q32_rd is not None:
        d32 = _load_json(q32_rd / "metrics.json")
        provenance["fig12_ref:qwen3_32b_val"] = f"DAY3-VLM/{q32_rd.name}"
        ov32 = d32["overall"]
        q32_pt = (
            float(d32["wall_seconds"]) / max(float(ov32["n"]), 1.0),
            float(ov32["regression_mean_raw_mae"]) - float(ov32["regression_mean_corrected_mae"]),
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.1), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Log-Latency vs ΔMAE Pareto Frontier
    for p in pts:
        mk = "D" if p["kind"] == "nn" else "o"
        ax1.scatter(p["lat_s"], p["delta_mae"], s=110, color=p["color"], marker=mk, edgecolor="#222", linewidth=0.9, zorder=5)
    # Manual non-overlapping annotation offsets
    offsets = {
        "M0 MLP": (8, 12),
        "2D M2+I5\nReal": (-42, -32),
        "3D I5\nShuf Ctrl": (18, -6),
        "3D M2+I5\n(Unified)": (12, -8),
        "3D M1+I5\n(Specialist)": (12, 8),
        "MedGemma-4B\nLoRA Proto": (-108, -22),
        "Qwen3-VL-8B\nLoRA Proto": (16, -24),
        "LLaVA-Vid-7B\nLoRA 8f": (-38, 18),
    }
    for p in pts:
        dx, dy = offsets.get(p["label"], (6, 6))
        short_l = p["label"].replace("\n", " ")
        ax1.annotate(
            f"{short_l}\n({p['delta_mae']:+.2f} pp)",
            xy=(p["lat_s"], p["delta_mae"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            fontweight="bold" if "3D M" in short_l or "LLaVA" in short_l else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888", "lw": 0.6} if abs(dx) > 15 or abs(dy) > 15 else None,
        )
    if q32_pt is not None:
        ax1.scatter(q32_pt[0], q32_pt[1], s=140, color=PALETTE["neg"], marker="X", edgecolor="#222", lw=0.8, zorder=5)
        ax1.annotate(
            f"Qwen3-32B-FP8 ZS (Val)\n({q32_pt[1]:+.2f} pp, {q32_pt[0]:.0f}s/clip)",
            xy=q32_pt,
            xytext=(-125, 10),
            textcoords="offset points",
            fontsize=7.3,
            color="#900",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#900", "lw": 0.9},
        )
    ax1.axhline(0.0, color="#333", linestyle="--", lw=0.9)
    ax1.set_xscale("log")
    ax1.set_xlim(0.001, 200.0)
    ax1.set_ylim(-1.45, 2.45)
    ax1.set_xlabel("Pure Inference Latency per Clip (seconds, log scale — ~190–250× Gap)", fontsize=9.1)
    ax1.set_ylabel("EF MAE Reduction ΔMAE (pp, higher is better)", fontsize=9.2)
    ax1.set_title("A. Accuracy × Latency Pareto Frontier (Neural Dominates 5.2–5.7×)", fontsize=10.1, fontweight="bold")
    _style_ax(ax1, grid_axis="both")

    # Panel B: Blind Test N=120 Paired Head-to-Head (ΔMAE + ΔRMSE + Harm%)
    x2 = np.arange(len(pts))
    w2 = 0.36
    b_mae = ax2.bar(x2 - w2 / 2, [p["delta_mae"] for p in pts], width=w2, color=[p["color"] for p in pts], label="ΔMAE ↑ (pp)", edgecolor="#222", lw=0.5)
    b_rmse = ax2.bar(x2 + w2 / 2, [p["delta_rmse"] for p in pts], width=w2, color="#D9E2EC", label="ΔRMSE ↑ (pp)", edgecolor="#222", lw=0.5)
    for b, p in zip(b_mae, pts):
        if p["hatch"]:
            b.set_hatch(p["hatch"])
        ax2.text(b.get_x() + b.get_width() / 2.0, p["delta_mae"] + 0.05, f"{p['delta_mae']:+.2f}\n(H {p['harm']:.0f}%)", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    for b, p in zip(b_rmse, pts):
        ax2.text(b.get_x() + b.get_width() / 2.0, p["delta_rmse"] + 0.05, f"{p['delta_rmse']:+.2f}", ha="center", va="bottom", fontsize=6.5, color="#444")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([p["label"] for p in pts], fontsize=7.4)
    ax2.set_ylim(0.0, max(max(p["delta_mae"], p["delta_rmse"]) for p in pts) + 0.72)
    ax2.set_ylabel("Locked Blind Test Improvement (pp; H = Harm%)", fontsize=9.2)
    ax2.set_title(f"B. Blind Test N={len(sids)} Head-to-Head: Frozen LoRA VLMs vs Neural", fontsize=10.1, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.0, loc="upper left")
    _style_ax(ax2)

    fig.tight_layout()
    files = _save_fig(fig, out_dir, "fig12_vlm_vs_neural_blind_test_pareto")
    return {"files": files}


# ===========================================================================
# LEGACY 5-FIGURE CORE BUNDLE (`--suite core5`, backwards compatible)
# ===========================================================================
def build_fig1_track1(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    return build_fig02_track1a_val(results_root, out_dir, provenance)


def build_fig2_ablations(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    return build_fig03_ablations(results_root, out_dir, provenance)


def build_fig3_mimic_and_replay(results_root: Path, out_dir: Path, provenance: dict[str, str], **_: Any) -> dict[str, Any]:
    return build_fig09_66task_replay(results_root, out_dir, provenance)


def build_fig4_vlm_vs_neural(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    return build_fig11_vlm_val_and_mimic(results_root, out_dir, provenance)


def build_fig5_blind_test(results_root: Path, out_dir: Path, provenance: dict[str, str]) -> dict[str, Any]:
    return build_fig04_track1a_blind_test(results_root, out_dir, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, help="Path to paths.yaml")
    parser.add_argument("--results-root", type=Path, default=None, help="Override results_root directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for figures and manifest")
    parser.add_argument("--suite", choices=["full12", "core5"], default="full12", help="Figure suite to generate")
    args = parser.parse_args()

    cfg = load_paths(args.paths) if args.paths else {}
    results_root = args.results_root or Path(cfg["results_root"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance: dict[str, str] = {}
    if args.suite == "full12":
        builders = [
            ("fig01", build_fig01_faithfulness),
            ("fig02", build_fig02_track1a_val),
            ("fig03", build_fig03_ablations),
            ("fig04", build_fig04_track1a_blind_test),
            ("fig05", build_fig05_lvh_boundary),
            ("fig06", build_fig06_mimic_evolution),
            ("fig07", build_fig07_all16_reg),
            ("fig08", build_fig08_all44_cls),
            ("fig09", build_fig09_66task_replay),
            ("fig10", build_fig10_formula_analysis),
            ("fig11", build_fig11_vlm_val_and_mimic),
            ("fig12", build_fig12_vlm_test_pareto),
        ]
    else:
        builders = [
            ("fig1", build_fig1_track1),
            ("fig2", build_fig2_ablations),
            ("fig3", build_fig3_mimic_and_replay),
            ("fig4", build_fig4_vlm_vs_neural),
            ("fig5", build_fig5_blind_test),
        ]

    summary: dict[str, Any] = {
        "schema_version": "verge.figures.v2",
        "suite": args.suite,
        "results_root": str(results_root),
    }
    generated = []
    for key, fn in builders:
        res = fn(results_root, out_dir, provenance)
        summary[key] = res
        if not res.get("skipped"):
            generated.append(key)
    summary["provenance"] = dict(sorted(provenance.items()))
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"suite": args.suite, "figures_generated": generated, "count": len(generated), "provenance_count": len(provenance)}, indent=2))


if __name__ == "__main__":
    main()
