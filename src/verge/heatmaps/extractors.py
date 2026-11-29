"""3-level (Video / Frame / Pixel) attribution heatmap extractors for frozen echo tools.

Supports:
- PanEchoExtractor: 33 active SonoEchoBench heads in a single shared forward pass
  (ConvNeXt stage 3+4 LayerCAM + unrolled 4-layer FrameTransformer Chefer relevance).
- EchoPrimeExtractor: 15 active SonoEchoBench phenotypes via differentiable soft-retrieval
  proxy targets backpropagated through MViT-v2-S blocks 13-15, plus corrected MIL/LOVO.
- DynamicExtractor: EchoNet-Dynamic R(2+1)D-18 3D LayerCAM on layer3 + layer4.
- LvhExtractor: EchoNet-LVH PlaxModel native 4-landmark spatial heatmaps + peak/entropy QC.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..tools.encoders import ECHOPRIME_COARSE_VIEWS

PANECHO_REGRESSION_HEADS = (
    "EF",
    "LVIDd",
    "LVIDs",
    "IVSd",
    "LVPWd",
    "LAVol",
    "LAIDs2D",
    "AORoot",
    "LVOTDiam",
    "LVEDV",
    "LVESV",
    "AVPkVel(m|s)",
    "TVPkGrad",
    "E|EAvg",
    "TAPSE",
    "RVSP",
    "RVIDd",
    "RADimensionM-L(cm)",
)

PANECHO_BINARY_HEADS = (
    "pericardial-effusion",
    "LVWallThickness-increased-any",
    "LVWallThickness-increased-modsev",
    "LVWallMotionAbnormalities",
    "RVSystolicFunction",
    "RASize",
    "RAP-8-or-higher",
)

PANECHO_MULTICLASS_HEADS = (
    "LVSize",
    "LVSystolicFunction",
    "RVSize",
    "LASize",
    "AVStenosis",
    "AVRegurg",
    "MVRegurgitation",
    "TVRegurgitation",
)

PANECHO_ACTIVE_HEADS = (
    PANECHO_REGRESSION_HEADS + PANECHO_BINARY_HEADS + PANECHO_MULTICLASS_HEADS
)

# Exact 7 inverted binary heads in upstream PanEcho src/models.py line 163
# where activated P(positive_class) = 1 - sigmoid(raw_logit) = sigmoid(-raw_logit).
PANECHO_INVERTED_BINARY_HEADS = frozenset(
    {
        "MVStenosis",
        "AVStructure",
        "RASize",
        "RVSystolicFunction",
        "LVWallThickness-increased-modsev",
        "LVWallThickness-increased-any",
        "pericardial-effusion",
    }
)

PANECHO_MULTICLASS_NORMAL_IDX = {
    "LVSize": 2,
    "LVSystolicFunction": 2,
    "LVDiastolicFunction": 2,
    "RVSize": 2,
    "LASize": 2,
    "AVStenosis": 1,
    "AVRegurg": 2,
    "MVRegurgitation": 2,
    "TVRegurgitation": 2,
}

ECHOPRIME_ACTIVE_PHENOTYPES = (
    "ejection_fraction",
    "pulmonary_artery_pressure_continuous",
    "rv_systolic_function_depressed",
    "right_ventricle_dilation",
    "left_atrium_dilation",
    "right_atrium_dilation",
    "mitral_regurgitation",
    "aortic_stenosis",
    "aortic_regurgitation",
    "tricuspid_valve_regurgitation",
    "pericardial_effusion",
    "aortic_root_dilation",
    "dilated_ivc",
    "bicuspid_aov_morphology",
    "mitral_stenosis",
)

LVH_HEAD_NAMES = (
    "landmark_0_LVPW_out",
    "landmark_1_LVID_post",
    "landmark_2_LVID_ant",
    "landmark_3_IVS_ant",
)

# Complete canonical mapping for all 39 SonoEchoBench M_*/B_*/S_* raw tasks.
SONOECHOBENCH_TASK_MAP = {
    # 15 Direct Measurements (M_*)
    "M_EF": {"task_type": "regression", "panecho": "EF", "echoprime": "ejection_fraction", "views": ("A4C", "A2C", "A3C", "Parasternal_Long")},
    "M_LVIDD": {"task_type": "regression", "panecho": "LVIDd", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short", "A4C")},
    "M_LVIDS": {"task_type": "regression", "panecho": "LVIDs", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short", "A4C")},
    "M_IVSD": {"task_type": "regression", "panecho": "IVSd", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short")},
    "M_LVPWD": {"task_type": "regression", "panecho": "LVPWd", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short")},
    "M_LAVOL": {"task_type": "regression", "panecho": "LAVol", "echoprime": None, "views": ("A4C", "A2C", "Parasternal_Long")},
    "M_LAIDS": {"task_type": "regression", "panecho": "LAIDs2D", "echoprime": None, "views": ("Parasternal_Long", "A4C", "A2C")},
    "M_AOROOT": {"task_type": "regression", "panecho": "AORoot", "echoprime": None, "views": ("Parasternal_Long", "A3C", "SSN")},
    "M_LVOT": {"task_type": "regression", "panecho": "LVOTDiam", "echoprime": None, "views": ("Parasternal_Long", "A3C", "A5C")},
    "M_LVEDV": {"task_type": "regression", "panecho": "LVEDV", "echoprime": None, "views": ("A4C", "A2C")},
    "M_LVESV": {"task_type": "regression", "panecho": "LVESV", "echoprime": None, "views": ("A4C", "A2C")},
    "M_AV_VMAX": {"task_type": "regression", "panecho": "AVPkVel(m|s)", "echoprime": None, "views": ("Apical_Doppler", "A5C", "A3C", "Doppler_Parasternal_Long")},
    "M_TR_GRAD": {"task_type": "regression", "panecho": "TVPkGrad", "echoprime": None, "views": ("Apical_Doppler", "A4C", "Doppler_Parasternal_Long", "Subcostal")},
    "M_EE_AVG": {"task_type": "regression", "panecho": "E|EAvg", "echoprime": None, "views": ("A4C", "Apical_Doppler", "A2C")},
    "M_TAPSE": {"task_type": "regression", "panecho": "TAPSE", "echoprime": None, "views": ("A4C", "Subcostal")},
    # 15 Binary Findings (B_*)
    "B_LA_DIL": {"task_type": "binary", "panecho": "LASize", "echoprime": "left_atrium_dilation", "views": ("A4C", "A2C", "Parasternal_Long")},
    "B_LVH": {"task_type": "binary", "panecho": "LVWallThickness-increased-any", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short", "A4C")},
    "B_LV_DIL": {"task_type": "binary", "panecho": "LVSize", "echoprime": None, "views": ("A4C", "A2C", "Parasternal_Long")},
    "B_RV_DIL": {"task_type": "binary", "panecho": "RVSize", "echoprime": "right_ventricle_dilation", "views": ("A4C", "Subcostal", "Parasternal_Short")},
    "B_RV_DYSF": {"task_type": "binary", "panecho": "RVSystolicFunction", "echoprime": "rv_systolic_function_depressed", "views": ("A4C", "Subcostal", "Parasternal_Short")},
    "B_RA_DIL": {"task_type": "binary", "panecho": "RASize", "echoprime": "right_atrium_dilation", "views": ("A4C", "Subcostal")},
    "B_AOROOT_DIL": {"task_type": "binary", "panecho": "AORoot", "echoprime": "aortic_root_dilation", "views": ("Parasternal_Long", "SSN", "A3C")},
    "B_MR": {"task_type": "binary", "panecho": "MVRegurgitation", "echoprime": "mitral_regurgitation", "views": ("Apical_Doppler", "A4C", "A2C", "Doppler_Parasternal_Long", "Parasternal_Long")},
    "B_TR": {"task_type": "binary", "panecho": "TVRegurgitation", "echoprime": "tricuspid_valve_regurgitation", "views": ("Apical_Doppler", "A4C", "Doppler_Parasternal_Long", "Subcostal")},
    "B_AR": {"task_type": "binary", "panecho": "AVRegurg", "echoprime": "aortic_regurgitation", "views": ("Doppler_Parasternal_Long", "Apical_Doppler", "A5C", "A3C", "Parasternal_Long")},
    "B_AS": {"task_type": "binary", "panecho": "AVStenosis", "echoprime": "aortic_stenosis", "views": ("Parasternal_Long", "Parasternal_Short", "A5C", "A3C", "Apical_Doppler")},
    "B_EFFUSION": {"task_type": "binary", "panecho": "pericardial-effusion", "echoprime": "pericardial_effusion", "views": ("Subcostal", "Parasternal_Long", "A4C", "Parasternal_Short")},
    "B_WMA": {"task_type": "binary", "panecho": "LVWallMotionAbnormalities", "echoprime": None, "views": ("A4C", "A2C", "A3C", "Parasternal_Short", "Parasternal_Long")},
    "B_PHTN": {"task_type": "binary", "panecho": "RVSP", "echoprime": "pulmonary_artery_pressure_continuous", "views": ("Apical_Doppler", "A4C", "Subcostal", "Doppler_Parasternal_Long")},
    "B_RAP": {"task_type": "binary", "panecho": "RAP-8-or-higher", "echoprime": "dilated_ivc", "views": ("Subcostal", "A4C")},
    # 9 Severity Grading (S_*)
    "S_MR": {"task_type": "multiclass", "panecho": "MVRegurgitation", "echoprime": "mitral_regurgitation", "views": ("Apical_Doppler", "A4C", "A2C", "Doppler_Parasternal_Long")},
    "S_TR": {"task_type": "multiclass", "panecho": "TVRegurgitation", "echoprime": "tricuspid_valve_regurgitation", "views": ("Apical_Doppler", "A4C", "Doppler_Parasternal_Long", "Subcostal")},
    "S_AR": {"task_type": "multiclass", "panecho": "AVRegurg", "echoprime": "aortic_regurgitation", "views": ("Doppler_Parasternal_Long", "Apical_Doppler", "A5C", "A3C")},
    "S_AS": {"task_type": "multiclass", "panecho": "AVStenosis", "echoprime": "aortic_stenosis", "views": ("Parasternal_Long", "Parasternal_Short", "A5C", "Apical_Doppler")},
    "S_LA_DIL": {"task_type": "multiclass", "panecho": "LASize", "echoprime": "left_atrium_dilation", "views": ("A4C", "A2C", "Parasternal_Long")},
    "S_LVH": {"task_type": "multiclass", "panecho": "LVWallThickness-increased-any", "echoprime": None, "views": ("Parasternal_Long", "Parasternal_Short", "A4C")},
    "S_RA_DIL": {"task_type": "multiclass", "panecho": "RASize", "echoprime": "right_atrium_dilation", "views": ("A4C", "Subcostal")},
    "S_RV_DIL": {"task_type": "multiclass", "panecho": "RVSize", "echoprime": "right_ventricle_dilation", "views": ("A4C", "Subcostal", "Parasternal_Short")},
    "S_PHTN": {"task_type": "multiclass", "panecho": "RVSP", "echoprime": "pulmonary_artery_pressure_continuous", "views": ("Apical_Doppler", "A4C", "Subcostal")},
}


def panecho_slot_to_frame_matrix(n_frames: int = 16) -> np.ndarray:
    """Exact doubly-stochastic matrix P[t, s] mapping PanEcho reshaped slots s to true frames t.

    Upstream PanEcho reshapes `(1, 3, T, H, W)` directly to `(T, 3, H, W)` without
    transposing C and T, so each chronological frame `t` appears across 3 slots
    `s = (c * T + t) // 3` for `c in {0, 1, 2}`. Multiplying by `P` projects slot-space
    attributions back onto the exact chronological video timeline `t = 0..T-1`.
    """
    mat = np.zeros((n_frames, n_frames), dtype=np.float32)
    for t in range(n_frames):
        for c in range(3):
            s = (c * n_frames + t) // 3
            mat[t, s] += 1.0 / 3.0
    return mat


def quantize_pixel_maps(pixel_maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 `(K, T, H, W)` pixel maps to `(uint8, float16[K, 2])` preserving scale."""
    arr = np.asarray(pixel_maps, dtype=np.float32)
    k = arr.shape[0]
    u8 = np.zeros(arr.shape, dtype=np.uint8)
    scales = np.zeros((k, 2), dtype=np.float16)
    for i in range(k):
        m = np.nan_to_num(arr[i], nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(m.min())
        hi = float(m.max())
        lo_c = float(np.clip(lo, -65500.0, 65500.0))
        hi_c = float(np.clip(hi, -65500.0, 65500.0))
        scales[i, 0] = np.float16(lo_c)
        scales[i, 1] = np.float16(hi_c)
        if hi > lo + 1e-12:
            norm = (m - lo) / (hi - lo)
            u8[i] = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    return u8, scales


def dequantize_pixel_maps(pixel_maps_u8: np.ndarray, pixel_scales: np.ndarray) -> np.ndarray:
    """Reconstruct float32 `(K, T, H, W)` pixel maps from quantized uint8 + float16 scales."""
    u8 = np.asarray(pixel_maps_u8, dtype=np.float32)
    sc = np.asarray(pixel_scales, dtype=np.float32)
    lo = sc[:, 0].reshape((-1,) + (1,) * (u8.ndim - 1))
    hi = sc[:, 1].reshape((-1,) + (1,) * (u8.ndim - 1))
    return lo + (u8 / 255.0) * (hi - lo)


def _normalize_weights(w: torch.Tensor) -> torch.Tensor:
    w = torch.nan_to_num(w.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    s = w.sum()
    if float(s.item()) <= 1e-12:
        return torch.full_like(w, 1.0 / max(1, w.numel()))
    return w / s


def _fuse_cams(cam_hi: torch.Tensor, cam_lo: torch.Tensor) -> torch.Tensor:
    """Scale-balanced average of high-res and upsampled low-res LayerCAM preserving magnitude."""
    m_hi = cam_hi.mean()
    m_lo = cam_lo.mean()
    if float(m_hi.item()) > 1e-11 and float(m_lo.item()) > 1e-11:
        scale = 0.5 * (m_hi + m_lo)
        return 0.5 * (cam_hi / m_hi + cam_lo / m_lo) * scale
    return 0.5 * (cam_hi + cam_lo)


def _as_5d_clip(clip_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = torch.as_tensor(clip_tensor, dtype=torch.float32, device=device)
    if x.ndim == 4:
        x = x.unsqueeze(0)
    if x.ndim != 5:
        raise ValueError(f"Expected 4D or 5D clip tensor, got shape {tuple(x.shape)}")
    return x


class PanEchoExtractor:
    """Fast shared-forward 3-level heatmap extractor for PanEcho (all 33 active heads).

    Runs ConvNeXt `features[0..4]` once under `no_grad`, enables gradients from stage-3
    input through `features[5..7]` and manually unrolled 4-layer `FrameTransformer`
    (with differentiable QKV attention weights), and computes LayerCAM (`14x14` + `7x7`)
    and Chefer temporal relevance + frame-embedding gradient norm per head.
    """

    def __init__(self, model, task_specs, device="cuda", head_names=None):
        self.model = model
        self.device = torch.device(device)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.specs_by_name = {s["name"]: s for s in task_specs}
        if head_names is None:
            self.head_names = tuple(
                h for h in PANECHO_ACTIVE_HEADS if h in self.specs_by_name
            )
        else:
            missing = [h for h in head_names if h not in self.specs_by_name]
            if missing:
                raise ValueError(f"Unknown PanEcho head(s): {missing}")
            self.head_names = tuple(head_names)
        self._slot_to_frame = torch.from_numpy(panecho_slot_to_frame_matrix(16)).to(
            self.device
        )

    def _head_target_and_outputs(self, head_name: str, raw_out: torch.Tensor):
        spec = self.specs_by_name[head_name]
        ttype = spec["type"]
        raw_pred = np.full((3,), np.nan, dtype=np.float32)
        raw_logit = np.full((3,), np.nan, dtype=np.float32)
        if ttype == "regression":
            target = raw_out[0, 0]
            val = float(target.detach().item())
            raw_pred[0] = val
            raw_logit[0] = val
        elif ttype == "binary_classification":
            z = raw_out[0, 0]
            logit_pos = -z if head_name in PANECHO_INVERTED_BINARY_HEADS else z
            prob_pos = torch.sigmoid(logit_pos)
            target = logit_pos
            raw_pred[0] = float(prob_pos.detach().item())
            raw_logit[0] = float(logit_pos.detach().item())
        elif ttype == "multi-class_classification":
            logits = raw_out[0]
            probs = torch.softmax(logits, dim=0)
            n_cls = min(3, int(logits.numel()))
            raw_pred[:n_cls] = probs[:n_cls].detach().cpu().numpy()
            raw_logit[:n_cls] = logits[:n_cls].detach().cpu().numpy()
            normal_idx = PANECHO_MULTICLASS_NORMAL_IDX.get(head_name, n_cls - 1)
            abn_idx = [i for i in range(int(logits.numel())) if i != normal_idx]
            target = torch.logsumexp(logits[abn_idx], dim=0) - logits[normal_idx]
        else:
            raise ValueError(f"Unsupported PanEcho task type: {ttype}")
        return target, raw_pred, raw_logit

    def _unroll_transformer(self, seq: torch.Tensor):
        attn_list = []
        transformer = self.model.encoder.transformer
        for layer in transformer.layers:
            mha = layer.self_attn
            qkv = F.linear(seq, mha.in_proj_weight, mha.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            bsz, t_len, dim = q.shape
            n_heads = mha.num_heads
            head_dim = dim // n_heads
            q = q.view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            k = k.view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            v = v.view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            attn_w = torch.softmax((q @ k.transpose(-2, -1)) * (head_dim ** -0.5), dim=-1)
            attn_list.append(attn_w)
            sa_out = (attn_w @ v).transpose(1, 2).reshape(bsz, t_len, dim)
            sa_out = F.linear(sa_out, mha.out_proj.weight, mha.out_proj.bias)
            if getattr(layer, "norm_first", False):
                seq = seq + layer.dropout1(sa_out)
                seq = seq + layer._ff_block(layer.norm2(seq))
            else:
                seq = layer.norm1(seq + layer.dropout1(sa_out))
                seq = layer.norm2(seq + layer._ff_block(seq))
        if getattr(transformer, "norm", None) is not None:
            seq = transformer.norm(seq)
        return seq, attn_list

    def extract(self, clip_tensor: torch.Tensor, head_names=None, align_frames: bool = True):
        """Extract compressed pixel/frame heatmaps and predictions for requested heads."""
        heads = self.head_names if head_names is None else tuple(head_names)
        x = _as_5d_clip(clip_tensor, self.device)
        b, c, t_len, h, w = x.shape
        if b != 1:
            raise ValueError("PanEchoExtractor expects single-clip batch size 1")

        # Preserve exact upstream PanEcho layout reshape (B,C,T,H,W) -> (B*T,C,H,W).
        x_flat = x.reshape(b * t_len, c, h, w)
        cn = self.model.encoder.encoder.model

        with torch.no_grad():
            h5 = x_flat
            for idx in range(6):
                h5 = cn.features[idx](h5)

        with torch.enable_grad():
            # Start autograd graph directly at features[5] output (14x14) so the 9 blocks
            # of stage-3 run under no_grad while yielding bit-identical gradients w.r.t. feat5.
            feat5 = h5.detach().requires_grad_(True)  # (T, 384, 14, 14)
            feat6 = cn.features[6](feat5)
            feat7 = cn.features[7](feat6)  # (T, 768, 7, 7)
            pooled_spatial = cn.classifier(cn.avgpool(feat7))  # (T, 768)
            frame_embeds = pooled_spatial.reshape(b, t_len, -1)  # (1, T, 768)
            seq = self.model.encoder.time_encoder(frame_embeds)
            seq, attn_list = self._unroll_transformer(seq)

            if self.model.encoder.pooling == "mean":
                pooled_feats = seq.mean(dim=1)
            else:
                pooled_feats = torch.cat([seq.mean(dim=1), seq.max(dim=1)[0]], dim=1)
            pooled_feats = self.model.encoder.classifier(pooled_feats)

            k_count = len(heads)
            pixel_maps = np.zeros((k_count, 16, 14, 14), dtype=np.float32)
            frame_weights = np.zeros((k_count, 16), dtype=np.float16)
            raw_preds = np.full((k_count, 3), np.nan, dtype=np.float32)
            raw_logits = np.full((k_count, 3), np.nan, dtype=np.float32)

            proj = (
                self._slot_to_frame
                if t_len == 16
                else torch.from_numpy(panecho_slot_to_frame_matrix(t_len)).to(self.device)
            )
            grad_targets = [feat5, feat7, frame_embeds, *attn_list]

            for idx, head_name in enumerate(heads):
                raw_out = self.model.get_submodule(f"{head_name}_head")(pooled_feats)
                target, r_pred, r_logit = self._head_target_and_outputs(head_name, raw_out)
                raw_preds[idx] = r_pred
                raw_logits[idx] = r_logit

                grads = torch.autograd.grad(
                    target,
                    grad_targets,
                    retain_graph=(idx < k_count - 1),
                    allow_unused=False,
                )
                g_feat5, g_feat7, g_embeds = grads[0], grads[1], grads[2]
                g_attns = grads[3:]

                cam5 = F.relu(g_feat5 * feat5).sum(dim=1)  # (T, 14, 14)
                cam7 = F.relu(g_feat7 * feat7).sum(dim=1)  # (T, 7, 7)
                cam7_up = F.interpolate(
                    cam7.unsqueeze(1), size=(14, 14), mode="bilinear", align_corners=False
                ).squeeze(1)
                cam_slot = _fuse_cams(cam5, cam7_up)  # (T, 14, 14)

                # Chefer temporal relevance across layers & heads + frame embed grad norm
                chefer_layers = [
                    F.relu(ga * a).mean(dim=1)[0] for ga, a in zip(g_attns, attn_list)
                ]
                chefer_slot = torch.stack(chefer_layers, dim=0).mean(dim=0).mean(dim=0)
                grad_slot = g_embeds[0].norm(dim=-1)
                w_slot = 0.5 * _normalize_weights(chefer_slot) + 0.5 * _normalize_weights(
                    grad_slot
                )

                if align_frames:
                    cam_frame = torch.einsum("ts,shw->thw", proj, cam_slot)
                    w_frame = proj @ w_slot
                else:
                    cam_frame = cam_slot
                    w_frame = w_slot

                if t_len != 16:
                    cam_frame = F.interpolate(
                        cam_frame.unsqueeze(0).unsqueeze(0),
                        size=(16, 14, 14),
                        mode="trilinear",
                        align_corners=False,
                    )[0, 0]
                    w_frame = F.interpolate(
                        w_frame.view(1, 1, t_len), size=16, mode="linear", align_corners=False
                    )[0, 0]

                w_frame = _normalize_weights(w_frame)
                pixel_maps[idx] = cam_frame.detach().cpu().numpy()
                frame_weights[idx] = w_frame.detach().cpu().numpy().astype(np.float16)

            clip_embed = pooled_feats[0].detach().cpu().numpy().astype(np.float16)

        pixel_maps_u8, pixel_scales = quantize_pixel_maps(pixel_maps)
        return {
            "head_names": np.asarray(heads, dtype=str),
            "pixel_maps": pixel_maps,
            "pixel_maps_u8": pixel_maps_u8,
            "pixel_scales": pixel_scales,
            "frame_weights": frame_weights,
            "raw_preds": raw_preds,
            "raw_logits": raw_logits,
            "clip_embed": clip_embed,
            "view_probs": np.full((len(ECHOPRIME_COARSE_VIEWS),), np.nan, dtype=np.float16),
        }

    def predict_scalar(self, clip_tensor: torch.Tensor, head_name: str, use_logit: bool = False) -> float:
        """Fast inference-only scalar prediction for Deletion/Insertion faithfulness evaluation."""
        x = _as_5d_clip(clip_tensor, self.device)
        with torch.inference_mode():
            feats = self.model.forward_features(x)
            raw_out = self.model.get_submodule(f"{head_name}_head")(feats)
            target, r_pred, _ = self._head_target_and_outputs(head_name, raw_out)
            if use_logit:
                return float(target.item())
            spec = self.specs_by_name[head_name]
            if spec["type"] == "multi-class_classification":
                normal_idx = PANECHO_MULTICLASS_NORMAL_IDX.get(head_name, 2)
                return float(1.0 - r_pred[normal_idx])
            return float(r_pred[0])


class EchoPrimeExtractor:
    """3-level heatmap extractor for EchoPrime (all 15 active SonoEchoBench phenotypes).

    Backpropagates differentiable soft-retrieval targets through the final 3 blocks of
    `mvit_v2_s` (blocks 13-15), capturing native `(8, 14, 14)` and `(8, 7, 7)` token
    LayerCAMs interpolated to `(16, 14, 14)` plus 16-frame temporal weights and 11-view probs.
    """

    def __init__(self, bundle, device="cuda", phenotypes=None, k: int = 50, tau: float = 20.0, k_grad: int = 256):
        self.bundle = bundle
        self.echo_encoder = bundle.echo_encoder
        self.view_classifier = bundle.view_classifier
        self.scorer = bundle.scorer
        self.device = torch.device(device)
        self.k = int(k)
        self.k_grad = int(k_grad)
        self.tau = float(tau)
        self.phenotypes = (
            tuple(ECHOPRIME_ACTIVE_PHENOTYPES)
            if phenotypes is None
            else tuple(phenotypes)
        )

    def extract(self, clip_tensor: torch.Tensor, phenotypes=None):
        phenos = self.phenotypes if phenotypes is None else tuple(phenotypes)
        x = _as_5d_clip(clip_tensor, self.device)
        if x.shape[0] != 1:
            raise ValueError("EchoPrimeExtractor expects single-clip batch size 1")

        # 1. View probabilities from first frame (no_grad)
        with torch.no_grad():
            view_logits = self.view_classifier(x[:, :, 0, :, :])[0]
            view_probs = F.softmax(view_logits, dim=0).cpu().numpy().astype(np.float16)

        # 2. MViT-v2-S prefix (blocks 0..10) under no_grad; stage-3 blocks 11 & 13 keep
        # native (8, 14, 14) spatiotemporal token geometry before stage-4 register collapse.
        enc = self.echo_encoder
        with torch.no_grad():
            tok = enc.conv_proj(x)
            tok = tok.flatten(2).transpose(1, 2)
            tok = enc.pos_encoding(tok)
            thw = (enc.pos_encoding.temporal_size,) + enc.pos_encoding.spatial_size
            for blk in enc.blocks[:11]:
                tok, thw = blk(tok, thw)

        # 3. Differentiable tail (blocks 11..15 -> norm -> CLS -> head -> soft retrieval)
        with torch.enable_grad():
            tok11 = tok.detach().requires_grad_(True)
            thw11 = thw  # (8, 14, 14)
            cur, cthw = enc.blocks[11](tok11, thw11)
            cur, cthw = enc.blocks[12](cur, cthw)
            tok13, thw13 = enc.blocks[13](cur, cthw)  # (8, 14, 14)
            cur, cthw = enc.blocks[14](tok13, thw13)  # (8, 7, 7)
            tok15, _ = enc.blocks[15](cur, cthw)
            cls_tok = enc.norm(tok15)[:, 0]
            video_embed = enc.head(cls_tok)[0]  # (512,)

            targets = self.scorer.soft_retrieval_targets(
                video_embed, phenos, k=self.k, tau=self.tau, k_grad=self.k_grad
            )

            p_count = len(phenos)
            pixel_maps = np.zeros((p_count, 16, 14, 14), dtype=np.float32)
            frame_weights = np.zeros((p_count, 16), dtype=np.float16)
            raw_preds = np.full((p_count, 3), np.nan, dtype=np.float32)
            raw_logits = np.full((p_count, 3), np.nan, dtype=np.float32)

            for idx, pheno in enumerate(phenos):
                info = targets[pheno]
                raw_preds[idx, 0] = info["hard_pred"]
                raw_logits[idx, 0] = info["soft_pred"]
                raw_logits[idx, 1] = info["topk_std"]
                raw_logits[idx, 2] = info["topk_mean_sim"]

                g11, g13 = torch.autograd.grad(
                    info["grad_target"],
                    [tok11, tok13],
                    retain_graph=(idx < p_count - 1),
                    allow_unused=False,
                )
                # Combine token gradient L2-norm (suppresses ViT border register sinks)
                # with positive LayerCAM at native (8, 14, 14) resolution.
                gn11 = g11[0, 1:].norm(dim=-1).view(*thw11)
                gn13 = g13[0, 1:].norm(dim=-1).view(*thw13)
                lc11 = F.relu(g11[0, 1:] * tok11[0, 1:]).sum(dim=-1).view(*thw11)
                lc13 = F.relu(g13[0, 1:] * tok13[0, 1:]).sum(dim=-1).view(*thw13)
                cam_gn = _fuse_cams(gn11, gn13)
                cam_lc = _fuse_cams(lc11, lc13)
                cam_8 = _fuse_cams(cam_gn, cam_lc)  # (8, 14, 14)
                cam_16 = F.interpolate(
                    cam_8.unsqueeze(0).unsqueeze(0),
                    size=(16, 14, 14),
                    mode="trilinear",
                    align_corners=False,
                )[0, 0]

                # Temporal frame curve: spatial mean of sensitivity-fused cam_16
                w_frame = _normalize_weights(cam_16.mean(dim=(1, 2)))

                pixel_maps[idx] = cam_16.detach().cpu().numpy()
                frame_weights[idx] = w_frame.detach().cpu().numpy().astype(np.float16)

            clip_embed = video_embed.detach().cpu().numpy().astype(np.float16)

        pixel_maps_u8, pixel_scales = quantize_pixel_maps(pixel_maps)
        return {
            "head_names": np.asarray(phenos, dtype=str),
            "pixel_maps": pixel_maps,
            "pixel_maps_u8": pixel_maps_u8,
            "pixel_scales": pixel_scales,
            "frame_weights": frame_weights,
            "raw_preds": raw_preds,
            "raw_logits": raw_logits,
            "clip_embed": clip_embed,
            "view_probs": view_probs,
        }

    def predict_scalar(self, clip_tensor: torch.Tensor, phenotype: str, use_soft: bool = True) -> float:
        """Fast single-clip prediction for Deletion/Insertion faithfulness evaluation."""
        x = _as_5d_clip(clip_tensor, self.device)
        with torch.inference_mode():
            emb = self.echo_encoder(x)[0]
            info = self.scorer.soft_retrieval_targets(
                emb, (phenotype,), k=self.k, tau=self.tau
            )[phenotype]
            return float(info["soft_pred"] if use_soft else info["hard_pred"])


HEATMAP_ALGOS = ("layercam", "gradcam", "signed_grad_act", "input_grad")


class DynamicExtractor:
    """3-level heatmap extractor for EchoNet-Dynamic R(2+1)D-18 EF regressor.

    Hooks `layer3` (`8x14x14`) and `layer4` (`4x7x7`), supporting `layercam` (default),
    `gradcam`, `signed_grad_act` (bipolar signed attribution), and `input_grad`.
    """

    def __init__(self, ef_model, device="cuda"):
        self.model = ef_model
        self.device = torch.device(device)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def extract(self, clip_tensor: torch.Tensor, algo: str = "layercam"):
        if algo not in HEATMAP_ALGOS:
            raise ValueError(f"Unknown algo {algo!r}; expected one of {HEATMAP_ALGOS}")
        x = _as_5d_clip(clip_tensor, self.device)
        if x.shape[0] != 1:
            raise ValueError("DynamicExtractor expects single-clip batch size 1")

        if algo == "input_grad":
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                h = self.model.stem(x_in)
                h = self.model.layer1(h)
                h = self.model.layer2(h)
                feat3 = self.model.layer3(h)
                feat4 = self.model.layer4(feat3)
                emb = self.model.avgpool(feat4).flatten(1)
                pred = self.model.fc(emb)[0, 0]
                gx = torch.autograd.grad(pred, x_in, allow_unused=False)[0]
                ig_raw = (gx * x_in).abs().sum(dim=1, keepdim=True)  # (1, 1, 32, 112, 112)
                cam_16 = F.interpolate(
                    ig_raw, size=(16, 14, 14), mode="trilinear", align_corners=False
                )[0, 0]
                w_frame = _normalize_weights(cam_16.mean(dim=(1, 2)))
                pred_val = float(pred.detach().item())
                clip_embed = emb[0].detach().cpu().numpy().astype(np.float16)
        else:
            with torch.no_grad():
                h = self.model.stem(x)
                h = self.model.layer1(h)
                h = self.model.layer2(h)

            with torch.enable_grad():
                h2 = h.detach().requires_grad_(True)
                feat3 = self.model.layer3(h2)  # (1, 256, 8, 14, 14)
                feat4 = self.model.layer4(feat3)  # (1, 512, 4, 7, 7)
                emb = self.model.avgpool(feat4).flatten(1)  # (1, 512)
                pred = self.model.fc(emb)[0, 0]

                g3, g4 = torch.autograd.grad(pred, [feat3, feat4], allow_unused=False)
                if algo == "layercam":
                    cam3 = F.relu(g3 * feat3).sum(dim=1)  # (1, 8, 14, 14)
                    cam4 = F.relu(g4 * feat4).sum(dim=1)  # (1, 4, 7, 7)
                elif algo == "gradcam":
                    w3 = g3.mean(dim=(2, 3, 4), keepdim=True)
                    w4 = g4.mean(dim=(2, 3, 4), keepdim=True)
                    cam3 = F.relu((w3 * feat3).sum(dim=1))
                    cam4 = F.relu((w4 * feat4).sum(dim=1))
                else:  # signed_grad_act (bipolar)
                    cam3 = (g3 * feat3).sum(dim=1)
                    cam4 = (g4 * feat4).sum(dim=1)

                cam3_16 = F.interpolate(
                    cam3.unsqueeze(1), size=(16, 14, 14), mode="trilinear", align_corners=False
                )[0, 0]
                cam4_16 = F.interpolate(
                    cam4.unsqueeze(1), size=(16, 14, 14), mode="trilinear", align_corners=False
                )[0, 0]
                if algo == "signed_grad_act":
                    s3 = cam3_16 / cam3_16.abs().amax().clamp_min(1e-8)
                    s4 = cam4_16 / cam4_16.abs().amax().clamp_min(1e-8)
                    cam_16 = 0.5 * (s3 + s4)
                    t_cam = cam_16.abs().mean(dim=(1, 2))
                else:
                    cam_16 = _fuse_cams(cam3_16, cam4_16)
                    t_cam = cam_16.mean(dim=(1, 2))

                t_g3 = g3[0].norm(dim=0).mean(dim=(1, 2))  # (8,)
                t_g16 = F.interpolate(
                    t_g3.view(1, 1, -1), size=16, mode="linear", align_corners=False
                )[0, 0]
                w_frame = _normalize_weights(
                    0.5 * _normalize_weights(t_cam) + 0.5 * _normalize_weights(t_g16)
                )

                pred_val = float(pred.detach().item())
                clip_embed = emb[0].detach().cpu().numpy().astype(np.float16)

        pixel_maps = cam_16.detach().cpu().numpy()[None]  # (1, 16, 14, 14)
        pixel_maps_u8, pixel_scales = quantize_pixel_maps(pixel_maps)
        frame_weights = w_frame.detach().cpu().numpy().astype(np.float16)[None]
        raw_preds = np.array([[pred_val, np.nan, np.nan]], dtype=np.float32)
        raw_logits = np.array([[pred_val, np.nan, np.nan]], dtype=np.float32)
        return {
            "head_names": np.asarray(["EF"], dtype=str),
            "pixel_maps": pixel_maps,
            "pixel_maps_u8": pixel_maps_u8,
            "pixel_scales": pixel_scales,
            "frame_weights": frame_weights,
            "raw_preds": raw_preds,
            "raw_logits": raw_logits,
            "clip_embed": clip_embed,
            "view_probs": np.full((len(ECHOPRIME_COARSE_VIEWS),), np.nan, dtype=np.float16),
        }

    def predict_scalar(self, clip_tensor: torch.Tensor) -> float:
        x = _as_5d_clip(clip_tensor, self.device)
        with torch.inference_mode():
            return float(self.model(x)[0, 0].item())


class LvhExtractor:
    """Native 4-landmark spatial probability map & quality extractor for EchoNet-LVH."""

    def __init__(self, lvh_model, device="cuda", batch_size: int = 16):
        self.model = lvh_model
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _centroids_from_probs(probs: np.ndarray, threshold: float = 0.3) -> np.ndarray:
        """Compute `(T, 4, 2)` `(x, y)` landmark centroids matching EchoNet-LVH utils."""
        p = probs.copy()
        p[p < threshold] = 0.0
        _, _, h, w = p.shape
        yy, xx = np.mgrid[:h, :w]
        denom = p.sum(axis=(-2, -1))
        with np.errstate(divide="ignore", invalid="ignore"):
            x_pts = (p * xx[None, None]).sum(axis=(-2, -1)) / denom
            y_pts = (p * yy[None, None]).sum(axis=(-2, -1)) / denom
        return np.stack([x_pts, y_pts], axis=-1)

    def extract(self, frames_tensor: torch.Tensor):
        """Extract `(4, 16, 14, 14)` native landmark maps, peak confidence, entropy & centroids."""
        x = torch.as_tensor(frames_tensor, dtype=torch.float32)
        if x.ndim != 4:
            raise ValueError(f"Expected (T, 3, H, W) tensor for LVH, got {tuple(x.shape)}")
        t_len = int(x.shape[0])

        captured_embeds = []
        hook = None
        if (
            hasattr(self.model, "model")
            and hasattr(self.model.model, "classifier")
            and len(self.model.model.classifier) >= 4
        ):
            hook = self.model.model.classifier[3].register_forward_hook(
                lambda _m, _i, out: captured_embeds.append(out.detach().mean(dim=(2, 3)).cpu())
            )

        prob_chunks = []
        try:
            with torch.inference_mode():
                for start in range(0, t_len, self.batch_size):
                    xb = x[start : start + self.batch_size].to(self.device)
                    prob_chunks.append(self.model(xb).detach().cpu())
        finally:
            if hook is not None:
                hook.remove()

        probs_t = torch.cat(prob_chunks, dim=0)  # (T, 4, H, W)
        # Preserve sharp Gaussian landmark peaks when downsampling to 14x14.
        maps_14 = F.adaptive_max_pool2d(probs_t, output_size=(14, 14))  # (T, 4, 14, 14)
        if t_len != 16:
            maps_14 = F.interpolate(
                maps_14.permute(1, 0, 2, 3).unsqueeze(0),
                size=(16, 14, 14),
                mode="trilinear",
                align_corners=False,
            )[0]  # (4, 16, 14, 14)
        else:
            maps_14 = maps_14.permute(1, 0, 2, 3).contiguous()

        probs_np = probs_t.numpy()  # (T, 4, H, W)
        centroids = self._centroids_from_probs(probs_np, threshold=0.3)  # (T, 4, 2)

        # Peak confidence & normalized spatial entropy per frame and landmark channel
        h_dim, w_dim = probs_np.shape[-2:]
        max_ent = float(np.log(max(2, h_dim * w_dim)))
        peak_conf = probs_np.max(axis=(-2, -1))  # (T, 4)
        flat_p = np.clip(probs_np.reshape(t_len, 4, -1), 0.0, None)
        p_sum = flat_p.sum(axis=-1, keepdims=True)
        p_norm = np.where(p_sum > 1e-12, flat_p / np.maximum(p_sum, 1e-12), 1.0 / flat_p.shape[-1])
        entropy = -(p_norm * np.log(np.clip(p_norm, 1e-12, 1.0))).sum(axis=-1) / max_ent  # (T, 4)

        frame_scores = peak_conf / (entropy + 0.05)  # (T, 4)
        fw = np.zeros((4, 16), dtype=np.float16)
        raw_preds = np.full((4, 3), np.nan, dtype=np.float32)
        raw_logits = np.full((4, 3), np.nan, dtype=np.float32)
        for c_idx in range(4):
            sc = torch.from_numpy(frame_scores[:, c_idx]).float()
            if t_len != 16:
                sc = F.interpolate(sc.view(1, 1, t_len), size=16, mode="linear", align_corners=False)[0, 0]
            fw[c_idx] = _normalize_weights(sc).numpy().astype(np.float16)
            valid_xy = np.isfinite(centroids[:, c_idx]).all(axis=1)
            mx = float(np.nanmean(centroids[:, c_idx, 0])) if valid_xy.any() else float("nan")
            my = float(np.nanmean(centroids[:, c_idx, 1])) if valid_xy.any() else float("nan")
            if valid_xy.sum() > 1:
                pts_v = centroids[valid_xy, c_idx]
                disp = float(np.linalg.norm(np.diff(pts_v, axis=0), axis=1).mean())
            else:
                disp = float("nan")
            raw_preds[c_idx] = [float(peak_conf[:, c_idx].mean()), mx, my]
            raw_logits[c_idx] = [float(peak_conf[:, c_idx].mean()), float(entropy[:, c_idx].mean()), disp]

        if captured_embeds:
            clip_embed = torch.cat(captured_embeds, dim=0).mean(dim=0).numpy().astype(np.float16)
        else:
            clip_embed = maps_14.mean(dim=(1, 2, 3)).numpy().astype(np.float16)

        pixel_maps = maps_14.numpy().astype(np.float32)
        pixel_maps_u8, pixel_scales = quantize_pixel_maps(pixel_maps)
        return {
            "head_names": np.asarray(LVH_HEAD_NAMES, dtype=str),
            "pixel_maps": pixel_maps,
            "pixel_maps_u8": pixel_maps_u8,
            "pixel_scales": pixel_scales,
            "frame_weights": fw,
            "raw_preds": raw_preds,
            "raw_logits": raw_logits,
            "clip_embed": clip_embed,
            "view_probs": np.full((len(ECHOPRIME_COARSE_VIEWS),), np.nan, dtype=np.float16),
            "centroids_640x480": centroids,
            "peak_conf_per_frame": peak_conf,
            "entropy_per_frame": entropy,
            "full_probs": probs_np,
        }


def panecho_video_attribution(
    clip_preds: list[float] | np.ndarray,
    view_labels: list[str | None] | None = None,
    relevant_views: tuple[str, ...] | None = None,
) -> dict:
    """Video-level attribution for study/subset PanEcho mean aggregation (deviation + LOVO)."""
    preds = np.asarray(clip_preds, dtype=np.float64)
    n = len(preds)
    if n == 0:
        raise ValueError("clip_preds cannot be empty")
    study_pred = float(np.nanmean(preds))
    deviations = (preds - study_pred).tolist()
    lovo_shifts = []
    for i in range(n):
        if n == 1:
            lovo_shifts.append(0.0)
        else:
            others = np.delete(preds, i)
            y_minus = float(np.nanmean(others))
            lovo_shifts.append(float(study_pred - y_minus) if np.isfinite(y_minus) else 0.0)

    if view_labels is not None and relevant_views:
        rel_set = set(relevant_views)
        view_rel = [1.0 if (v in rel_set) else 0.25 for v in view_labels]
    else:
        view_rel = [1.0] * n
    w = np.asarray(view_rel, dtype=np.float64)
    w = (w / w.sum()).tolist()
    return {
        "study_pred": study_pred,
        "clip_preds": preds.tolist(),
        "deviations": deviations,
        "lovo_shifts": lovo_shifts,
        "view_relevance": view_rel,
        "video_weights": w,
        "clip_std": float(np.nanstd(preds)) if n > 1 else 0.0,
    }
