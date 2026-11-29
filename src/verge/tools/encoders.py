"""Pinned model loading/preprocessing migrated from the existing platform.

See docs/verge/CODE_REUSE.md for provenance and known native-layout limitations.
"""
import importlib.util
import io
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

ECHOPRIME_MEAN = (29.110628, 28.076836, 29.096405)
ECHOPRIME_STD = (47.989223, 46.456997, 47.20083)
ECHOPRIME_COARSE_VIEWS = (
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
)


def iter_pixels(*args, **kwargs):
    from pydicom.pixels import iter_pixels as decode

    return decode(*args, **kwargs)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_panecho(cfg, device):
    import torch
    import torchvision

    vendor = Path(cfg["cache_root"]) / "a2/wp3_vendor/panecho_836c46ef6bc4"
    allowed = {
        (module, name): value
        for module, name, value in [
            ("numpy.core.multiarray", "_reconstruct", np.core.multiarray._reconstruct),
            ("numpy._core.multiarray", "_reconstruct", np.core.multiarray._reconstruct),
            ("numpy", "ndarray", np.ndarray),
            ("numpy", "dtype", np.dtype),
            ("numpy.core.multiarray", "scalar", np.core.multiarray.scalar),
            ("numpy._core.multiarray", "scalar", np.core.multiarray.scalar),
        ]
    }

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise ValueError("Unexpected task metadata class")
            return allowed[module, name]

    raw = Restricted(io.BytesIO((vendor / "content/tasks.pkl").read_bytes())).load()
    specs = [
        {
            "name": k,
            "type": v["task_type"],
            "classes": v["class_names"].tolist(),
            "mean": float(v["mean"]) if np.isfinite(v["mean"]) else None,
        }
        for k, v in raw.items()
    ]
    module = load_module("a2_panecho_models", vendor / "src/models.py")
    original = torchvision.models.convnext_tiny

    def no_download(*args, **kwargs):
        kwargs["weights"] = None
        return original(*args, **kwargs)

    with patch.object(torchvision.models, "convnext_tiny", no_download):
        encoder = module.FrameTransformer("convnext_tiny", 8, 4, 0.0, "mean", 16)
    tasks = [
        SimpleNamespace(
            task_name=s["name"],
            task_type=s["type"],
            class_names=np.array(s["classes"]),
            mean=s["mean"],
        )
        for s in specs
    ]
    model = module.MultiTaskModel(
        encoder, encoder.encoder.n_features, tasks, 0.25, True
    )
    checkpoint = Path(cfg["pretrained_root"]) / "a2/panecho/v1.0/panecho.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
    del weights["encoder.time_encoder.pe"]
    result = model.load_state_dict(weights, strict=False)
    assert (
        result.missing_keys == ["encoder.time_encoder.pe"]
        and not result.unexpected_keys
    )
    model.eval().to(device)
    return model, {
        "upstream_commit": "836c46ef6bc4eace50b7dc36704ecef2d33affde",
        "output_fields": len(specs),
        "learned_task_heads": len(specs),
        "task_specs": specs,
        "missing_keys": result.missing_keys,
        "input_layout": "upstream B,C,T,H,W and native reshape retained",
    }


def panecho_clip(frames):
    import torch

    # The pinned loader uses cv2 BGR, resize256, center224, ImageNet normalization.
    bgr = [
        cv2.resize(frame[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA)[
            16:240, 16:240
        ]
        for frame in frames
    ]
    x = torch.from_numpy(np.stack(bgr).transpose(3, 0, 1, 2).copy()).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None, None]
    return x


def echoprime_crop_and_scale(img, res=(224, 224), interpolation=cv2.INTER_CUBIC, zoom=0.1):
    """EchoPrime native aspect-ratio center crop + optional zoom + resize."""
    h, w = img.shape[:2]
    r_in = w / h
    r_out = res[0] / res[1]
    if r_in > r_out:
        padding = int(round((w - r_out * h) / 2))
        if padding > 0:
            img = img[:, padding:-padding]
    elif r_in < r_out:
        padding = int(round((h - w / r_out) / 2))
        if padding > 0:
            img = img[padding:-padding]
    if zoom:
        pad_x = int(round(int(img.shape[1] * zoom)))
        pad_y = int(round(int(img.shape[0] * zoom)))
        if pad_y > 0 and pad_x > 0 and 2 * pad_y < img.shape[0] and 2 * pad_x < img.shape[1]:
            img = img[pad_y:-pad_y, pad_x:-pad_x]
    return cv2.resize(img, res, interpolation=interpolation)


def echoprime_clip_from_frames(frames, *, zoom=0.1, pad_to=16):
    """Preprocess RGB uint8 frames (T, H, W, 3) into EchoPrime (3, T', 224, 224) float32 tensor."""
    import torch

    arr = [
        echoprime_crop_and_scale(np.asarray(frame), res=(224, 224), zoom=zoom)
        for frame in frames
    ]
    x = torch.from_numpy(np.stack(arr).astype(np.float32)).permute(3, 0, 1, 2).contiguous()
    mean = torch.tensor(ECHOPRIME_MEAN, dtype=torch.float32).view(3, 1, 1, 1)
    std = torch.tensor(ECHOPRIME_STD, dtype=torch.float32).view(3, 1, 1, 1)
    x = (x - mean) / std
    if pad_to is not None and x.shape[1] < pad_to:
        pad = torch.zeros((3, pad_to - x.shape[1], 224, 224), dtype=torch.float32)
        x = torch.cat([x, pad], dim=1)
    return x


class EchoPrimeScorer:
    """Fast GPU/CPU EchoPrime retrieval scorer with corrected section-to-MIL alignment.

    Fixes upstream EchoPrime's section-index mismatch (matching
    `sonoharness.models.study.EchoPrimeRetrieval(corrected=True)`) so every
    phenotype uses the exact MIL view weights of its corresponding anatomical section.
    """

    def __init__(
        self,
        sections,
        section_weights,
        section_to_phenotypes,
        candidate_embeddings,
        candidate_studies,
        candidate_labels,
        *,
        device="cpu",
        coarse_views=ECHOPRIME_COARSE_VIEWS,
    ):
        import torch

        self.device = torch.device(device)
        self.coarse_views = tuple(coarse_views)
        raw_sections = list(sections)
        raw_weights = np.asarray(section_weights, dtype=np.float32)
        self.section_to_phenotypes = {
            str(k): list(v) for k, v in section_to_phenotypes.items()
        }

        # Corrected order: align non_empty_sections[0..len(s2p)-1] directly to s2p keys.
        order = [raw_sections.index(k) for k in self.section_to_phenotypes] + [
            i for i, s in enumerate(raw_sections) if s not in self.section_to_phenotypes
        ]
        self.raw_sections = raw_sections
        self.raw_section_weights = raw_weights
        self.non_empty_sections = [raw_sections[i] for i in order]
        self.section_weights = raw_weights[order].copy()
        self.section_weights_t = torch.from_numpy(self.section_weights).to(self.device)

        self.phenotype_to_section = {}
        self.phenotype_to_section_idx = {}
        for s_dx, sec in enumerate(self.section_to_phenotypes.keys()):
            for pheno in self.section_to_phenotypes[sec]:
                self.phenotype_to_section[pheno] = sec
                self.phenotype_to_section_idx[pheno] = s_dx

        self.candidate_embeddings = candidate_embeddings.to(
            device=self.device, dtype=torch.float32
        )
        self.candidate_norms = (
            self.candidate_embeddings.norm(dim=1).clamp_min(1e-8)
        )
        self.n_candidates = int(self.candidate_embeddings.shape[0])

        # Dense per-phenotype candidate label tensors (NaN for missing studies)
        self.phenotype_labels = {}
        self.positive_indices = {}
        study_list = list(candidate_studies)
        for pheno in self.phenotype_to_section:
            mapping = candidate_labels.get(pheno, {})
            vals = np.fromiter(
                (
                    float(mapping[s]) if s in mapping else np.nan
                    for s in study_list
                ),
                dtype=np.float32,
                count=len(study_list),
            )
            t_vals = torch.from_numpy(vals).to(self.device)
            self.phenotype_labels[pheno] = t_vals
            finite = torch.isfinite(t_vals)
            if finite.any():
                vmax = float(t_vals[finite].max().item())
                vmin = float(t_vals[finite].min().item())
                if vmin >= 0.0 and vmax <= 1.0:
                    pos = torch.nonzero(finite & (t_vals > 0.5), as_tuple=False).squeeze(-1)
                    if pos.numel() > 0:
                        self.positive_indices[pheno] = pos

    def section_weights_for(self, phenotype):
        s_dx = self.phenotype_to_section_idx[phenotype]
        return self.section_weights[s_dx].copy()

    @staticmethod
    def _extract_view_indices(view_enc):
        import torch

        if view_enc.ndim == 1:
            return view_enc.long()
        return torch.argmax(view_enc, dim=1).long()

    def predict_study(self, study_embeddings, *, k=50, phenotypes=None):
        """Exact corrected EchoPrime study retrieval matching upstream predict_metrics."""
        import torch
        import torch.nn.functional as F

        emb = torch.as_tensor(study_embeddings, dtype=torch.float32, device=self.device)
        if emb.ndim != 2 or emb.shape[1] != 523:
            raise ValueError(f"Expected (N, 523) study_embeddings, got {tuple(emb.shape)}")
        vid_emb = emb[:, :512]
        view_idx = self._extract_view_indices(emb[:, 512:])

        n_active_sections = len(self.section_to_phenotypes)
        # (n_active_sections, N) weights for each video
        sec_w = self.section_weights_t[:n_active_sections, view_idx]
        per_sec = sec_w @ vid_emb  # (n_active_sections, 512)
        per_sec = F.normalize(per_sec, dim=1)

        with torch.no_grad():
            sims = per_sec @ self.candidate_embeddings.T  # (S, N_cand)
            top_idx = torch.topk(sims, k=min(k, self.n_candidates), dim=1).indices

        target_phenos = (
            list(self.phenotype_to_section.keys()) if phenotypes is None else list(phenotypes)
        )
        preds = {}
        for pheno in target_phenos:
            s_dx = self.phenotype_to_section_idx[pheno]
            c_ids = top_idx[s_dx]
            vals = self.phenotype_labels[pheno][c_ids]
            valid = torch.isfinite(vals)
            preds[pheno] = float(vals[valid].mean().item()) if valid.any() else float("nan")
        return preds

    def predict_study_lovo(self, study_embeddings, *, phenotypes=None, k=50):
        """Compute study-level prediction, exact MIL view weights, cosine alignment, and LOVO shifts."""
        import torch
        import torch.nn.functional as F

        emb = torch.as_tensor(study_embeddings, dtype=torch.float32, device=self.device)
        n_videos = emb.shape[0]
        target_phenos = (
            list(self.phenotype_to_section.keys()) if phenotypes is None else list(phenotypes)
        )
        full_preds = self.predict_study(emb, k=k, phenotypes=target_phenos)

        vid_emb = emb[:, :512]
        vid_norm = F.normalize(vid_emb, dim=1)
        view_idx = self._extract_view_indices(emb[:, 512:])

        lovo_per_video = []
        if n_videos > 1:
            for v in range(n_videos):
                mask = torch.ones(n_videos, dtype=torch.bool, device=self.device)
                mask[v] = False
                lovo_per_video.append(self.predict_study(emb[mask], k=k, phenotypes=target_phenos))

        out = {}
        for pheno in target_phenos:
            s_dx = self.phenotype_to_section_idx[pheno]
            mil_w = self.section_weights_t[s_dx, view_idx]
            sec_vec = F.normalize((mil_w.unsqueeze(1) * vid_emb).sum(dim=0, keepdim=True), dim=1)
            cos_align = (vid_norm @ sec_vec.T).squeeze(1).detach().cpu().tolist()
            y_all = full_preds[pheno]
            if n_videos > 1:
                lovo_vals = [lp[pheno] for lp in lovo_per_video]
                lovo_shifts = [
                    float(y_all - lv) if np.isfinite(y_all) and np.isfinite(lv) else 0.0
                    for lv in lovo_vals
                ]
            else:
                lovo_vals = [float("nan")]
                lovo_shifts = [0.0]
            out[pheno] = {
                "study_pred": y_all,
                "lovo_preds": lovo_vals,
                "lovo_shifts": lovo_shifts,
                "video_mil_weights": mil_w.detach().cpu().tolist(),
                "video_cos_align": cos_align,
                "section": self.phenotype_to_section[pheno],
            }
        return out

    def soft_retrieval_targets(self, video_embed, phenotypes, *, k=50, tau=20.0, k_grad=None):
        """Differentiable soft-retrieval proxy targets for single-video EchoPrime attribution.

        Selects exact top-k candidates under no_grad (matching upstream inner-product
        retrieval for `hard_pred`), then forms differentiable cosine-temperature softmax
        weights `alpha = softmax(tau * cos_sim_topk)` over `k_grad` (default `k`)
        neighbors so `y_tilde = sum(alpha * y_topk)` backpropagates cleanly into
        `video_embed` without storing a 1.23M backward graph.
        """
        import torch
        import torch.nn.functional as F

        if video_embed.ndim == 2:
            video_embed = video_embed[0]
        emb_norm = F.normalize(video_embed.unsqueeze(0), dim=-1)  # (1, 512)
        k_eff = min(int(k), self.n_candidates)
        kg_eff = min(int(k_grad) if k_grad is not None else k_eff, self.n_candidates)
        k_max = max(k_eff, kg_eff)

        with torch.no_grad():
            raw_sims = (emb_norm.detach() @ self.candidate_embeddings.T).squeeze(0)
            top_all = torch.topk(raw_sims, k=k_max, dim=0).indices
            top_idx = top_all[:k_eff]
            top_grad_idx = top_all[:kg_eff]

        cand_grad = self.candidate_embeddings[top_grad_idx]  # (kg, 512)
        cand_grad_norm = cand_grad / self.candidate_norms[top_grad_idx].unsqueeze(1)
        cos_sims_grad = (emb_norm @ cand_grad_norm.T).squeeze(0)  # (kg,) differentiable!
        cos_sims_top = cos_sims_grad[:k_eff] if kg_eff >= k_eff else (
            emb_norm @ (self.candidate_embeddings[top_idx] / self.candidate_norms[top_idx].unsqueeze(1)).T
        ).squeeze(0)

        results = {}
        for pheno in phenotypes:
            labels_top = self.phenotype_labels[pheno][top_idx]
            valid = torch.isfinite(labels_top)
            if not valid.any():
                zero = (emb_norm * 0.0).sum()
                results[pheno] = {
                    "hard_pred": float("nan"),
                    "soft_pred": float("nan"),
                    "topk_std": float("nan"),
                    "topk_mean_sim": float("nan"),
                    "grad_target": zero,
                    "used_contrastive_fallback": True,
                }
                continue

            v_labels = labels_top[valid]
            v_sims = cos_sims_top[valid]
            hard_pred = float(v_labels.mean().item())
            alpha = F.softmax(tau * v_sims, dim=0)
            soft_tensor = (alpha * v_labels).sum()
            topk_std = float(v_labels.std(unbiased=False).item()) if v_labels.numel() > 1 else 0.0
            topk_mean_sim = float(v_sims.mean().item())

            # Use expanded k_grad neighborhood for smoother, lower-variance retrieval gradient
            g_labels_all = self.phenotype_labels[pheno][top_grad_idx]
            g_valid = torch.isfinite(g_labels_all)
            gv_labels = g_labels_all[g_valid]
            gv_sims = cos_sims_grad[g_valid]
            gv_std = float(gv_labels.std(unbiased=False).item()) if gv_labels.numel() > 1 else 0.0

            used_fallback = False
            if gv_labels.numel() >= 2 and gv_std >= 1e-6:
                g_alpha = F.softmax(tau * gv_sims, dim=0)
                grad_target = (g_alpha * gv_labels).sum()
            elif pheno in self.positive_indices:
                # Contrastive retrieval fallback for rare binary phenotypes with all-zero neighborhood.
                used_fallback = True
                with torch.no_grad():
                    pos_pool = self.positive_indices[pheno]
                    pos_sims = raw_sims[pos_pool]
                    kp = min(32, pos_pool.numel())
                    pos_top = pos_pool[torch.topk(pos_sims, k=kp, dim=0).indices]
                    kn = min(32, top_idx.numel())
                    neg_top = top_idx[:kn]
                cand_pos = self.candidate_embeddings[pos_top]
                cand_pos_norm = cand_pos / self.candidate_norms[pos_top].unsqueeze(1)
                cand_neg = self.candidate_embeddings[neg_top]
                cand_neg_norm = cand_neg / self.candidate_norms[neg_top].unsqueeze(1)
                grad_target = (emb_norm @ cand_pos_norm.T).mean() - (emb_norm @ cand_neg_norm.T).mean()
            else:
                used_fallback = True
                grad_target = gv_sims.mean()

            results[pheno] = {
                "hard_pred": hard_pred,
                "soft_pred": float(soft_tensor.detach().item()),
                "topk_std": topk_std,
                "topk_mean_sim": topk_mean_sim,
                "grad_target": grad_target,
                "used_contrastive_fallback": used_fallback,
            }
        return results


def load_echoprime(cfg, device):
    """Load pinned EchoPrime MViT-v2-S encoder, view classifier, and corrected EchoPrimeScorer."""
    import pandas as pd
    import torch
    import torchvision

    dev = torch.device(device)
    vendor = Path(cfg["cache_root"]) / "a2/wp3_vendor/echoprime_6d9c1eee02ec"

    echo_encoder = torchvision.models.video.mvit_v2_s(weights=None)
    echo_encoder.head[-1] = torch.nn.Linear(echo_encoder.head[-1].in_features, 512)
    enc_sd = torch.load(
        vendor / "model_data/weights/echo_prime_encoder.pt",
        map_location="cpu",
        weights_only=True,
    )
    echo_encoder.load_state_dict(enc_sd, strict=True)
    echo_encoder.eval().to(dev)
    for p in echo_encoder.parameters():
        p.requires_grad_(False)

    view_classifier = torchvision.models.convnext_base(weights=None)
    view_classifier.classifier[-1] = torch.nn.Linear(
        view_classifier.classifier[-1].in_features, len(ECHOPRIME_COARSE_VIEWS)
    )
    vc_sd = torch.load(
        vendor / "model_data/weights/view_classifier.pt",
        map_location="cpu",
        weights_only=True,
    )
    view_classifier.load_state_dict(vc_sd, strict=True)
    view_classifier.eval().to(dev)
    for p in view_classifier.parameters():
        p.requires_grad_(False)

    mil = pd.read_csv(vendor / "assets/MIL_weights.csv")
    data_dir = vendor / "model_data/candidates_data"
    cand_emb = torch.cat(
        [
            torch.load(
                data_dir / f"candidate_embeddings_p{i}.pt",
                map_location="cpu",
                weights_only=True,
            )
            for i in (1, 2)
        ],
        dim=0,
    )
    cand_studies = list(pd.read_csv(data_dir / "candidate_studies.csv")["Study"])
    cand_labels = pd.read_pickle(data_dir / "candidate_labels.pkl")
    sec_to_pheno = pd.read_pickle(vendor / "assets/section_to_phenotypes.pkl")

    scorer = EchoPrimeScorer(
        sections=list(mil["Section"]),
        section_weights=mil.iloc[:, 1:].to_numpy(),
        section_to_phenotypes=sec_to_pheno,
        candidate_embeddings=cand_emb,
        candidate_studies=cand_studies,
        candidate_labels=cand_labels,
        device=dev,
        coarse_views=ECHOPRIME_COARSE_VIEWS,
    )

    bundle = SimpleNamespace(
        echo_encoder=echo_encoder,
        view_classifier=view_classifier,
        scorer=scorer,
        device=dev,
        coarse_views=ECHOPRIME_COARSE_VIEWS,
        vendor=vendor,
    )
    metric_names = [x for vals in scorer.section_to_phenotypes.values() for x in vals]
    meta = {
        "upstream_commit": "6d9c1eee02eca040dfb45c0a59cbf7377510f4ec",
        "output_fields": len(metric_names),
        "metric_names": metric_names,
        "coarse_views": list(ECHOPRIME_COARSE_VIEWS),
        "section_order_corrected": True,
        "candidate_embeddings_shape": list(cand_emb.shape),
    }
    return bundle, meta
