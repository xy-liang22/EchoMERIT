"""Neural heatmap-driven correction architectures (M0, M1-2D+T, M1-R2+1D, M2-Unified FiLM-MIL) and losses."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MODEL_NAMES = ('m0_mlp', 'm1_convnext', 'm1_r2plus1d', 'm2_unified')
INIT_MODES = ('scratch', 'imagenet', 'tinyusfm', 'panecho')
BACKBONE_NAMES = ('auto', 'convnext_tiny', 'resnet18', 'vit_tiny', 'r2plus1d_18')


def adapt_first_conv(conv: nn.Conv2d | nn.Conv3d, in_channels: int) -> nn.Conv2d | nn.Conv3d:
    """Adapt a Conv2d/Conv3d layer from 3 channels to C_in, preserving pretrained RGB weights on [:3]."""
    if conv.in_channels == in_channels:
        return conv
    is_3d = isinstance(conv, nn.Conv3d)
    cls = nn.Conv3d if is_3d else nn.Conv2d
    new_conv = cls(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        old_w = conv.weight.detach()
        copy_c = min(in_channels, conv.in_channels)
        new_conv.weight[:, :copy_c].copy_(old_w[:, :copy_c])
        if in_channels > conv.in_channels:
            old_std = float(old_w.std().item())
            scale = max(old_std * 0.02, 1e-4)
            # Small zero-mean init preserves pretrained RGB activations at step 0 while breaking channel symmetry
            extra = torch.randn_like(new_conv.weight[:, conv.in_channels:]) * scale
            new_conv.weight[:, conv.in_channels:].copy_(extra)
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias.detach())
    return new_conv


def resolve_panecho_weights(pretrained_root: Path) -> Path:
    path = pretrained_root / 'a2/panecho/v1.0/panecho.pt'
    if not path.is_file():
        raise FileNotFoundError(f'PanEcho checkpoint not found at {path}')
    return path


def resolve_tinyusfm_weights(pretrained_root: Path) -> Path:
    pinned = pretrained_root / 'b/tinyusfm/776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c/TinyUSFM.pth'
    if pinned.is_file():
        return pinned
    cands = sorted(pretrained_root.glob('b/tinyusfm/*/TinyUSFM.pth'))
    if cands:
        return cands[0]
    raise FileNotFoundError(f'TinyUSFM checkpoint not found under {pretrained_root / "b/tinyusfm"}')


def resolve_r2plus1d_weights(pretrained_root: Path) -> Path | None:
    path = pretrained_root / 'a2/dynamic/v1.0.0/r2plus1d_18_32_2_pretrained.pt'
    return path if path.is_file() else None


def resolve_imagenet_local_weights(pretrained_root: Path, backbone: str) -> tuple[str, Path | None]:
    """Find offline ImageNet weights under pretrained_root or local torch cache without network downloads."""
    if backbone in ('auto', 'convnext_tiny'):
        search_dirs = [
            pretrained_root,
            pretrained_root / 'torchvision',
            Path.home() / '.cache/torch/hub/checkpoints',
        ]
        for d in search_dirs:
            if d.is_dir():
                cands = sorted(d.glob('convnext_tiny*.pth')) + sorted(d.glob('convnext_tiny*.pt'))
                if cands:
                    return 'convnext_tiny', cands[0]
    if backbone in ('auto', 'resnet18'):
        r18 = pretrained_root / 'resnet18-f37072fd.pth'
        if r18.is_file():
            return 'resnet18', r18
        cache_r18 = Path.home() / '.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
        if cache_r18.is_file():
            return 'resnet18', cache_r18
    return ('convnext_tiny' if backbone == 'auto' else backbone), None


def resolve_biomedbert_dir(pretrained_root: Path) -> Path:
    pinned = pretrained_root / 'biomedbert/e1354b7a3a09615f6aba48dfad4b7a613eef7062'
    if pinned.is_dir():
        return pinned
    cands = [p for p in sorted(pretrained_root.glob('biomedbert/*')) if p.is_dir() and (p / 'config.json').is_file()]
    if cands:
        return cands[0]
    raise FileNotFoundError(f'BiomedBERT directory not found under {pretrained_root / "biomedbert"}')


class BiomedBertPromptCache:
    """Offline BiomedBERT prompt encoder caching one 768-d embedding per unique prompt string."""

    def __init__(
        self,
        pretrained_root: str | Path | None = None,
        *,
        embed_dim: int = 768,
        initial_cache: Mapping[str, Sequence[float]] | None = None,
    ):
        self.pretrained_root = Path(pretrained_root) if pretrained_root is not None else None
        self.embed_dim = int(embed_dim)
        self.encoder_type = 'biomedbert_local' if self.pretrained_root is not None else 'deterministic_test_hash'
        self._cache: dict[str, torch.Tensor] = {}
        if initial_cache:
            for k, v in initial_cache.items():
                self._cache[str(k)] = torch.tensor(v, dtype=torch.float32)

    @staticmethod
    def _hash_embed(text: str, dim: int) -> torch.Tensor:
        digest = hashlib.sha256(text.encode('utf-8')).digest()
        seed = int.from_bytes(digest[:8], 'little')
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        return torch.from_numpy(vec)

    def precompute(self, prompts: Sequence[str], device: torch.device | str = 'cpu') -> None:
        missing = sorted({str(p) for p in prompts if str(p) not in self._cache})
        if not missing:
            return
        if self.pretrained_root is None:
            for text in missing:
                self._cache[text] = self._hash_embed(text, self.embed_dim)
            return

        from transformers import AutoModel, AutoTokenizer

        model_dir = resolve_biomedbert_dir(self.pretrained_root)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        bert = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        bert.eval()
        dev = torch.device(device)
        bert.to(dev)
        with torch.no_grad():
            for start in range(0, len(missing), 32):
                chunk = missing[start:start + 32]
                toks = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=96,
                    return_tensors='pt',
                )
                toks = {k: v.to(dev) for k, v in toks.items()}
                out = bert(**toks).last_hidden_state  # (B, L, 768)
                mask = toks['attention_mask'].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                pooled = F.normalize(pooled, p=2, dim=-1).cpu().float()
                for text, vec in zip(chunk, pooled):
                    self._cache[text] = vec
        # Immediately release BiomedBERT from GPU memory -> zero overhead during training
        del bert
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    def encode_batch(self, prompts: Sequence[str], device: torch.device | str = 'cpu') -> torch.Tensor:
        unseen = [p for p in prompts if str(p) not in self._cache]
        if unseen:
            self.precompute(unseen, device=device)
        stacked = torch.stack([self._cache[str(p)] for p in prompts], dim=0)
        return stacked.to(device)

    def to_dict(self) -> dict[str, Any]:
        return {
            'embed_dim': self.embed_dim,
            'encoder_type': self.encoder_type,
            'embeddings': {k: v.detach().cpu().tolist() for k, v in self._cache.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], pretrained_root: str | Path | None = None) -> 'BiomedBertPromptCache':
        obj = cls(
            pretrained_root=pretrained_root,
            embed_dim=int(data.get('embed_dim', 768)),
            initial_cache=data.get('embeddings', {}),
        )
        if 'encoder_type' in data:
            obj.encoder_type = str(data['encoder_type'])
        return obj


class FiLM2d(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation for (N, C, H, W) feature maps."""

    def __init__(self, cond_dim: int, num_channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * num_channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        return (1.0 + gamma[:, :, None, None]) * x + beta[:, :, None, None]


class FiLMSequence(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation for (N, L, D) token/frame sequences."""

    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * feat_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        return (1.0 + gamma.unsqueeze(1)) * x + beta.unsqueeze(1)


class VisualFrameBackbone(nn.Module):
    """Offline-safe 2D frame encoder supporting scratch, imagenet, tinyusfm (ViT-Tiny), and panecho (ConvNeXt-Tiny)."""

    def __init__(
        self,
        in_channels: int,
        init_mode: str = 'panecho',
        *,
        backbone: str = 'auto',
        pretrained_root: str | Path | None = None,
        cond_dim: int | None = None,
        allow_missing_weights: bool = False,
    ):
        super().__init__()
        if init_mode not in INIT_MODES:
            raise ValueError(f'Unknown init_mode {init_mode!r}; expected one of {INIT_MODES}')
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f'Unknown backbone {backbone!r}; expected one of {BACKBONE_NAMES}')
        self.in_channels = int(in_channels)
        self.init_mode = init_mode
        self.init_source = 'random_scratch'
        pre = Path(pretrained_root) if pretrained_root is not None else None

        # Choose backbone family
        if init_mode == 'tinyusfm':
            chosen = 'vit_tiny'
        elif init_mode == 'panecho':
            chosen = 'convnext_tiny'
        elif init_mode == 'imagenet':
            if pre is not None:
                chosen, local_w = resolve_imagenet_local_weights(pre, backbone)
            else:
                chosen, local_w = ('convnext_tiny' if backbone == 'auto' else backbone), None
        else:
            chosen = 'convnext_tiny' if backbone == 'auto' else backbone
            local_w = None

        self.backbone_name = chosen

        if chosen == 'convnext_tiny':
            net = torchvision.models.convnext_tiny(weights=None)
            if init_mode == 'panecho':
                if pre is not None:
                    ckpt_path = resolve_panecho_weights(pre)
                    raw = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                    weights = raw.get('weights', raw)
                    enc_sd = {
                        k.removeprefix('encoder.encoder.model.'): v
                        for k, v in weights.items()
                        if k.startswith('encoder.encoder.model.')
                    }
                    res = net.load_state_dict(enc_sd, strict=False)
                    missing_feat = [k for k in res.missing_keys if k.startswith('features.')]
                    if missing_feat or res.unexpected_keys:
                        raise RuntimeError(
                            f'PanEcho ConvNeXt load mismatch: missing={missing_feat}, unexpected={res.unexpected_keys}'
                        )
                    self.init_source = f'panecho:{ckpt_path.name}'
                elif not allow_missing_weights:
                    raise FileNotFoundError('pretrained_root is required for init_mode="panecho"')
                else:
                    self.init_source = 'panecho_missing_fallback_scratch'
            elif init_mode == 'imagenet':
                if local_w is not None:
                    sd = torch.load(local_w, map_location='cpu', weights_only=True)
                    net.load_state_dict(sd.get('state_dict', sd), strict=False)
                    self.init_source = f'imagenet_local:{local_w.name}'
                elif not allow_missing_weights:
                    raise FileNotFoundError(
                        'No local convnext_tiny ImageNet weights found; use backbone="auto" to use local resnet18-f37072fd.pth'
                    )
                else:
                    self.init_source = 'imagenet_missing_fallback_scratch'

            net.features[0][0] = adapt_first_conv(net.features[0][0], in_channels)
            self.stage1 = nn.Sequential(*list(net.features[:6]))  # -> (N, 384, 7, 7) for 112x112
            self.stage2 = nn.Sequential(*list(net.features[6:]))  # -> (N, 768, 3, 3)
            self.norm = net.classifier[0]  # LayerNorm2d(768)
            self.mid_dim = 384
            self.out_dim = 768
            self.spatial_film = FiLM2d(cond_dim, self.mid_dim) if cond_dim is not None else None

        elif chosen == 'resnet18':
            net = torchvision.models.resnet18(weights=None)
            if init_mode == 'imagenet':
                if local_w is not None:
                    sd = torch.load(local_w, map_location='cpu', weights_only=True)
                    res = net.load_state_dict(sd.get('state_dict', sd), strict=False)
                    if res.missing_keys or res.unexpected_keys:
                        raise RuntimeError(f'ResNet18 load mismatch: {res}')
                    self.init_source = f'imagenet_local:{local_w.name}'
                elif not allow_missing_weights:
                    raise FileNotFoundError('pretrained_root with resnet18-f37072fd.pth required for init_mode="imagenet"')
                else:
                    self.init_source = 'imagenet_missing_fallback_scratch'
            net.conv1 = adapt_first_conv(net.conv1, in_channels)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
            self.layer4 = net.layer4
            self.mid_dim = 256
            self.out_dim = 512
            self.spatial_film = FiLM2d(cond_dim, self.mid_dim) if cond_dim is not None else None

        elif chosen == 'vit_tiny':
            import timm

            vit = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, dynamic_img_size=True)
            if init_mode == 'tinyusfm':
                if pre is not None:
                    ckpt_path = resolve_tinyusfm_weights(pre)
                    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                    sd_raw = raw.get('model', raw.get('state_dict', raw)) if isinstance(raw, dict) else raw
                    sd = {k.removeprefix('model.'): v for k, v in sd_raw.items()}
                    res = vit.load_state_dict(sd, strict=False)
                    if res.missing_keys or res.unexpected_keys:
                        raise RuntimeError(
                            f'TinyUSFM load mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}'
                        )
                    self.init_source = f'tinyusfm:{ckpt_path.name}'
                elif not allow_missing_weights:
                    raise FileNotFoundError('pretrained_root is required for init_mode="tinyusfm"')
                else:
                    self.init_source = 'tinyusfm_missing_fallback_scratch'
            vit.patch_embed.proj = adapt_first_conv(vit.patch_embed.proj, in_channels)
            self.vit = vit
            self.mid_dim = 192
            self.out_dim = 192
            self.spatial_film = FiLMSequence(cond_dim, self.mid_dim) if cond_dim is not None else None
        else:
            raise ValueError(f'Unsupported backbone {chosen}')

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Encode (N_frames, C_in, 112, 112) -> (N_frames, out_dim) with optional spatial FiLM modulation."""
        if self.backbone_name == 'convnext_tiny':
            h = self.stage1(x)
            if self.spatial_film is not None and cond is not None:
                h = self.spatial_film(h, cond)
            h = self.stage2(h)
            h = h.mean(dim=(-2, -1), keepdim=True)
            h = self.norm(h).flatten(1)
            return h
        if self.backbone_name == 'resnet18':
            h = self.stem(x)
            if self.spatial_film is not None and cond is not None:
                h = self.spatial_film(h, cond)
            h = self.layer4(h)
            return h.mean(dim=(-2, -1))
        # vit_tiny
        h = self.vit.patch_embed(x)
        h = self.vit._pos_embed(h)
        h = self.vit.patch_drop(h)
        h = self.vit.norm_pre(h)
        mid = len(self.vit.blocks) // 2
        for blk in self.vit.blocks[:mid]:
            h = blk(h)
        if self.spatial_film is not None and cond is not None:
            h = self.spatial_film(h, cond)
        for blk in self.vit.blocks[mid:]:
            h = blk(h)
        h = self.vit.norm(h)
        return self.vit.forward_head(h)


def _sinusoidal_pos_encoding(seq_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(seq_len, dim, dtype=torch.float32)
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1, T, D)


def _compute_clip_dispersion(
    clip_raw_z: torch.Tensor,
    video_weights: torch.Tensor,
    video_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked cross-video weighted standard deviation of clip_raw_z -> (B, 3)."""
    w = torch.where(video_mask, video_weights.clamp_min(0.0), torch.zeros_like(video_weights))
    w_sum = w.sum(dim=1, keepdim=True)
    # Fallback to uniform over valid videos if weights sum to 0
    uniform = video_mask.float() / video_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    w = torch.where(w_sum > 1e-6, w / w_sum.clamp_min(1e-6), uniform)
    mean = (clip_raw_z * w.unsqueeze(-1)).sum(dim=1, keepdim=True)
    var = (((clip_raw_z - mean) ** 2) * w.unsqueeze(-1)).sum(dim=1)
    return torch.sqrt(var.clamp_min(0.0) + 1e-6) * (video_mask.sum(dim=1, keepdim=True) > 1).float()


class GatedAttentionPool(nn.Module):
    """Ilse et al. gated attention pooling with optional boolean validity mask."""

    def __init__(self, in_dim: int, attn_dim: int = 128):
        super().__init__()
        self.v_proj = nn.Linear(in_dim, attn_dim)
        self.u_proj = nn.Linear(in_dim, attn_dim)
        self.w_proj = nn.Linear(attn_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, L, D), mask: (N, L) bool (True=valid)
        scores = self.w_proj(torch.tanh(self.v_proj(x)) * torch.sigmoid(self.u_proj(x))).squeeze(-1)
        scores_f32 = scores.float()
        if mask is not None:
            scores_f32 = scores_f32.masked_fill(~mask, -1e4)
        attn = torch.softmax(scores_f32, dim=-1)
        if mask is not None:
            attn = attn * mask.float()
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.bmm(attn.to(x.dtype).unsqueeze(1), x).squeeze(1)
        return pooled, attn


class HierarchicalAttentionMIL(nn.Module):
    """Frame Attention Pooling (16 frames -> video_emb) -> Masked Video Attention-MIL (1..V videos -> study_emb)."""

    VIDEO_META_DIM = 3 + 3 + 11 + 1 + 3  # clip_raw_z, clip_raw_logits, view_probs, video_weight, pixel_scale_stats

    def __init__(
        self,
        frame_in_dim: int,
        hidden_dim: int = 256,
        *,
        cond_dim: int | None = None,
        num_frames: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.frame_proj = nn.Sequential(
            nn.Linear(frame_in_dim + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.register_buffer('pos_enc', _sinusoidal_pos_encoding(num_frames, hidden_dim), persistent=False)
        self.temporal_film = FiLMSequence(cond_dim, hidden_dim) if cond_dim is not None else None
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.frame_pool = GatedAttentionPool(hidden_dim, attn_dim=hidden_dim // 2)

        self.video_meta_proj = nn.Sequential(
            nn.Linear(self.VIDEO_META_DIM, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.video_fuse = nn.Sequential(
            nn.Linear(hidden_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.video_pool = GatedAttentionPool(hidden_dim, attn_dim=hidden_dim // 2)

    def forward(
        self,
        valid_frame_feats: torch.Tensor,
        batch: Mapping[str, torch.Tensor],
        cond_per_valid_video: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool valid_frame_feats (N_valid, T, frame_in_dim) -> (study_emb, video_attn, frame_attn, clip_disp)."""
        video_mask = batch['video_mask']  # (B, V)
        bsz, v_max = video_mask.shape
        t_len = valid_frame_feats.shape[1]

        fw_valid = batch['frame_weights'][video_mask].unsqueeze(-1)  # (N_valid, T, 1)
        fpd_valid = batch['frame_proto_diff'][video_mask].unsqueeze(-1)  # (N_valid, T, 1)

        h = self.frame_proj(torch.cat([valid_frame_feats, fw_valid.to(valid_frame_feats.dtype), fpd_valid.to(valid_frame_feats.dtype)], dim=-1))
        h = h + self.pos_enc[:, :t_len].to(h.dtype)
        if self.temporal_film is not None and cond_per_valid_video is not None:
            h = self.temporal_film(h, cond_per_valid_video)
        h = self.temporal_transformer(h)
        vid_vis_valid, frame_attn_valid = self.frame_pool(h)  # (N_valid, D), (N_valid, T)

        # Scatter back to (B, V, D) and (B, V, T)
        vid_vis = torch.zeros((bsz, v_max, self.hidden_dim), dtype=vid_vis_valid.dtype, device=vid_vis_valid.device)
        vid_vis[video_mask] = vid_vis_valid
        frame_attn = torch.zeros((bsz, v_max, t_len), dtype=torch.float32, device=vid_vis_valid.device)
        frame_attn[video_mask] = frame_attn_valid.float()

        vid_meta = torch.cat([
            batch['clip_raw_z'],
            batch['clip_raw_logits'],
            batch['view_probs'],
            batch['video_weights'].unsqueeze(-1),
            batch['pixel_scale_stats'],
        ], dim=-1)
        vid_meta_emb = self.video_meta_proj(vid_meta.to(vid_vis.dtype))
        vid_fused = self.video_fuse(torch.cat([vid_vis, vid_meta_emb], dim=-1))

        study_emb, video_attn = self.video_pool(vid_fused, mask=video_mask)
        clip_disp = _compute_clip_dispersion(batch['clip_raw_z'], batch['video_weights'], video_mask)
        return study_emb, video_attn, frame_attn, clip_disp


class DualCorrectionHeads(nn.Module):
    """Zero-initialized bounded residual correction + uncertainty/error-risk heads for reg, binary, multiclass."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        *,
        max_delta: float = 2.5,
        max_dz: float = 3.0,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.max_delta = float(max_delta)
        self.max_dz = float(max_dz)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_delta = nn.Linear(hidden_dim, 1)
        self.reg_log_sigma = nn.Linear(hidden_dim, 1)
        self.bin_delta = nn.Linear(hidden_dim, 1)
        self.bin_risk = nn.Linear(hidden_dim, 1)
        self.mc_delta = nn.Linear(hidden_dim, 3)
        self.mc_risk = nn.Linear(hidden_dim, 1)

        # Zero-init residual projections so epoch 0 starts cleanly at exact no_op
        for layer in (self.reg_delta, self.reg_log_sigma, self.bin_delta, self.mc_delta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def raw_outputs(self, feat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.trunk(feat)
        return (
            self.reg_delta(h).squeeze(-1).float(),
            self.reg_log_sigma(h).squeeze(-1).float(),
            self.bin_delta(h).squeeze(-1).float(),
            self.bin_risk(h).squeeze(-1).float(),
            self.mc_delta(h).float(),
            self.mc_risk(h).squeeze(-1).float(),
        )

    def format_outputs(
        self,
        raw: tuple[torch.Tensor, ...],
        study_raw_anchor: torch.Tensor,
        *,
        video_attn: torch.Tensor,
        frame_attn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        reg_r, lsig_r, bin_r, brisk_r, mc_r, mcrisk_r = raw
        anchor = study_raw_anchor.float()

        delta_reg_z = self.max_delta * torch.tanh(reg_r)
        log_sigma_reg = torch.clamp(lsig_r, min=-3.0, max=2.0)
        pred_reg_z = anchor[:, 0] + delta_reg_z

        delta_logit_bin = self.max_dz * torch.tanh(bin_r)
        corr_logit_bin = anchor[:, 0] + delta_logit_bin

        delta_logit_mc = self.max_dz * torch.tanh(mc_r)
        corr_logits_mc = anchor + delta_logit_mc

        return {
            'delta_reg_z': delta_reg_z,
            'pred_reg_z': pred_reg_z,
            'log_sigma_reg': log_sigma_reg,
            'delta_logit_bin': delta_logit_bin,
            'corr_logit_bin': corr_logit_bin,
            'error_risk_logit_bin': brisk_r,
            'delta_logit_mc': delta_logit_mc,
            'corr_logits_mc': corr_logits_mc,
            'error_risk_logit_mc': mcrisk_r,
            'video_attn': video_attn,
            'frame_attn': frame_attn,
        }

    def forward(
        self,
        feat: torch.Tensor,
        study_raw_anchor: torch.Tensor,
        *,
        video_attn: torch.Tensor,
        frame_attn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        return self.format_outputs(
            self.raw_outputs(feat),
            study_raw_anchor,
            video_attn=video_attn,
            frame_attn=frame_attn,
        )


class M0_OutputOnlyMLP(nn.Module):
    """M0 baseline: strictly output/view/task-conditioning MLP with ZERO visual or heatmap inputs."""

    def __init__(
        self,
        *,
        text_dim: int = 768,
        hidden_dim: int = 192,
        max_delta: float = 2.5,
        max_dz: float = 3.0,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.model_name = 'm0_mlp'
        self.backbone_name = 'none'
        self.init_source = 'none'
        # Explicitly excludes video_tensor, frame_weights, frame_proto_diff, pixel_scale_stats
        per_vid_dim = 3 + 3 + 11 + 1  # clip_raw_z, clip_raw_logits, view_probs, video_weights
        self.vid_enc = nn.Sequential(
            nn.Linear(per_vid_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vid_pool = GatedAttentionPool(hidden_dim, attn_dim=hidden_dim // 2)
        self.task_proj = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.heads = DualCorrectionHeads(
            hidden_dim + 128 + 3 + 3,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
            max_dz=max_dz,
            dropout=dropout,
        )

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.2, weight_decay: float = 1e-2) -> list[dict[str, Any]]:
        return [{'params': list(self.parameters()), 'lr': lr, 'weight_decay': weight_decay}]

    def forward_fused(self, batch: Mapping[str, torch.Tensor], task_cond_embed: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        video_mask = batch['video_mask']
        bsz = video_mask.shape[0]
        device = video_mask.device
        per_vid = torch.cat([
            batch['clip_raw_z'],
            batch['clip_raw_logits'],
            batch['view_probs'],
            batch['video_weights'].unsqueeze(-1),
        ], dim=-1)
        h_vid = self.vid_enc(per_vid)
        study_emb, video_attn = self.vid_pool(h_vid, mask=video_mask)
        if task_cond_embed is None:
            task_cond_embed = torch.zeros((bsz, 768), dtype=study_emb.dtype, device=device)
        t_emb = self.task_proj(task_cond_embed.to(study_emb.dtype))
        clip_disp = _compute_clip_dispersion(batch['clip_raw_z'], batch['video_weights'], video_mask)
        fused = torch.cat([study_emb, t_emb, batch['study_raw_anchor'].to(study_emb.dtype), clip_disp.to(study_emb.dtype)], dim=-1)
        return fused, video_attn

    def forward(self, batch: Mapping[str, torch.Tensor], task_cond_embed: torch.Tensor | None = None) -> dict[str, Any]:
        fused, video_attn = self.forward_fused(batch, task_cond_embed=task_cond_embed)
        return self.heads(fused, batch['study_raw_anchor'], video_attn=video_attn, frame_attn=None)


class M1_PerTaskConvNeXt2DT(nn.Module):
    """M1 per-(tool, task) specialized 2D+T ConvNeXt/ResNet/ViT model with first-conv channel adaptation."""

    def __init__(
        self,
        in_channels: int,
        init_mode: str = 'panecho',
        *,
        backbone: str = 'auto',
        pretrained_root: str | Path | None = None,
        hidden_dim: int = 256,
        max_delta: float = 2.5,
        max_dz: float = 3.0,
        dropout: float = 0.15,
        allow_missing_weights: bool = False,
    ):
        super().__init__()
        self.model_name = 'm1_convnext'
        self.visual = VisualFrameBackbone(
            in_channels=in_channels,
            init_mode=init_mode,
            backbone=backbone,
            pretrained_root=pretrained_root,
            cond_dim=None,
            allow_missing_weights=allow_missing_weights,
        )
        self.backbone_name = self.visual.backbone_name
        self.init_source = self.visual.init_source
        self.mil = HierarchicalAttentionMIL(
            frame_in_dim=self.visual.out_dim,
            hidden_dim=hidden_dim,
            cond_dim=None,
            dropout=dropout,
        )
        self.heads = DualCorrectionHeads(
            hidden_dim + 3 + 3,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
            max_dz=max_dz,
            dropout=dropout,
        )

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.2, weight_decay: float = 1e-2) -> list[dict[str, Any]]:
        mult = 1.0 if self.visual.init_mode == 'scratch' else float(backbone_lr_mult)
        bb_params = list(self.visual.parameters())
        bb_ids = {id(p) for p in bb_params}
        rest = [p for p in self.parameters() if id(p) not in bb_ids]
        return [
            {'params': bb_params, 'lr': lr * mult, 'weight_decay': weight_decay},
            {'params': rest, 'lr': lr, 'weight_decay': weight_decay},
        ]

    def forward(self, batch: Mapping[str, torch.Tensor], task_cond_embed: torch.Tensor | None = None) -> dict[str, Any]:
        video_mask = batch['video_mask']  # (B, V)
        valid_vids = batch['video_tensor'][video_mask]  # (N_valid, C, T, H, W)
        n_valid, c_in, t_len, h, w = valid_vids.shape
        frames = valid_vids.permute(0, 2, 1, 3, 4).reshape(n_valid * t_len, c_in, h, w)
        frame_feats = self.visual(frames, cond=None).reshape(n_valid, t_len, -1)
        study_emb, video_attn, frame_attn, clip_disp = self.mil(frame_feats, batch, cond_per_valid_video=None)
        fused = torch.cat([study_emb, batch['study_raw_anchor'].to(study_emb.dtype), clip_disp.to(study_emb.dtype)], dim=-1)
        return self.heads(fused, batch['study_raw_anchor'], video_attn=video_attn, frame_attn=frame_attn)


class M1_PerTaskR2Plus1D(nn.Module):
    """M1 per-(tool, task) specialized 3D R(2+1)D-18 spatiotemporal CNN with first-conv channel adaptation."""

    def __init__(
        self,
        in_channels: int,
        init_mode: str = 'scratch',
        *,
        pretrained_root: str | Path | None = None,
        hidden_dim: int = 256,
        max_delta: float = 2.5,
        max_dz: float = 3.0,
        dropout: float = 0.15,
        allow_missing_weights: bool = False,
    ):
        super().__init__()
        self.model_name = 'm1_r2plus1d'
        self.backbone_name = 'r2plus1d_18'
        self.init_mode = init_mode
        self.init_source = 'random_scratch'

        net = torchvision.models.video.r2plus1d_18(weights=None)
        if init_mode != 'scratch':
            ckpt = resolve_r2plus1d_weights(Path(pretrained_root)) if pretrained_root is not None else None
            if ckpt is not None:
                raw = torch.load(ckpt, map_location='cpu', weights_only=False)
                sd = raw.get('state_dict', raw)
                clean_sd = {k.removeprefix('module.'): v for k, v in sd.items() if not k.removeprefix('module.').startswith('fc.')}
                net.load_state_dict(clean_sd, strict=False)
                self.init_source = f'echonet_r2plus1d:{ckpt.name}'
            elif not allow_missing_weights:
                raise FileNotFoundError(f'Local r2plus1d_18 weights not found for init_mode={init_mode!r}')
            else:
                self.init_source = f'{init_mode}_missing_fallback_scratch'

        net.stem[0] = adapt_first_conv(net.stem[0], in_channels)
        net.fc = nn.Identity()
        self.backbone = net

        meta_dim = 3 + 3 + 11 + 1 + 3 + 16 + 16  # clip metadata + frame_weights + frame_proto_diff
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.video_fuse = nn.Sequential(
            nn.Linear(512 + 96, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.video_pool = GatedAttentionPool(hidden_dim, attn_dim=hidden_dim // 2)
        self.heads = DualCorrectionHeads(
            hidden_dim + 3 + 3,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
            max_dz=max_dz,
            dropout=dropout,
        )

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.2, weight_decay: float = 1e-2) -> list[dict[str, Any]]:
        mult = 1.0 if self.init_mode == 'scratch' else float(backbone_lr_mult)
        bb_params = list(self.backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        rest = [p for p in self.parameters() if id(p) not in bb_ids]
        return [
            {'params': bb_params, 'lr': lr * mult, 'weight_decay': weight_decay},
            {'params': rest, 'lr': lr, 'weight_decay': weight_decay},
        ]

    def forward(self, batch: Mapping[str, torch.Tensor], task_cond_embed: torch.Tensor | None = None) -> dict[str, Any]:
        video_mask = batch['video_mask']
        bsz, v_max = video_mask.shape
        valid_vids = batch['video_tensor'][video_mask]  # (N_valid, C, T, H, W)
        vid_emb_valid = self.backbone(valid_vids)  # (N_valid, 512)
        vid_emb = torch.zeros((bsz, v_max, 512), dtype=vid_emb_valid.dtype, device=vid_emb_valid.device)
        vid_emb[video_mask] = vid_emb_valid

        meta = torch.cat([
            batch['clip_raw_z'],
            batch['clip_raw_logits'],
            batch['view_probs'],
            batch['video_weights'].unsqueeze(-1),
            batch['pixel_scale_stats'],
            batch['frame_weights'],
            batch['frame_proto_diff'],
        ], dim=-1)
        m_emb = self.meta_proj(meta.to(vid_emb.dtype))
        fused_vids = self.video_fuse(torch.cat([vid_emb, m_emb], dim=-1))
        study_emb, video_attn = self.video_pool(fused_vids, mask=video_mask)
        clip_disp = _compute_clip_dispersion(batch['clip_raw_z'], batch['video_weights'], video_mask)
        fused = torch.cat([study_emb, batch['study_raw_anchor'].to(study_emb.dtype), clip_disp.to(study_emb.dtype)], dim=-1)
        return self.heads(fused, batch['study_raw_anchor'], video_attn=video_attn, frame_attn=None)


class VisualVideo3DBackbone(nn.Module):
    """3D spatiotemporal R(2+1)D-18 video backbone with FiLM3d conditioning returning (N_valid, T, 512)."""

    def __init__(
        self,
        in_channels: int,
        init_mode: str = 'scratch',
        *,
        pretrained_root: str | Path | None = None,
        cond_dim: int | None = None,
        allow_missing_weights: bool = False,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.init_mode = init_mode
        self.backbone_name = 'r2plus1d_18'
        self.init_source = 'random_scratch'
        self.out_dim = 512

        net = torchvision.models.video.r2plus1d_18(weights=None)
        if init_mode != 'scratch':
            ckpt = resolve_r2plus1d_weights(Path(pretrained_root)) if pretrained_root is not None else None
            if ckpt is not None:
                raw = torch.load(ckpt, map_location='cpu', weights_only=False)
                sd = raw.get('state_dict', raw)
                clean_sd = {k.removeprefix('module.'): v for k, v in sd.items() if not k.removeprefix('module.').startswith('fc.')}
                net.load_state_dict(clean_sd, strict=False)
                self.init_source = f'echonet_r2plus1d:{ckpt.name}'
            elif not allow_missing_weights:
                raise FileNotFoundError(f'Local r2plus1d_18 weights not found for init_mode={init_mode!r}')
            else:
                self.init_source = f'{init_mode}_missing_fallback_scratch'

        net.stem[0] = adapt_first_conv(net.stem[0], in_channels)
        self.stage1 = nn.Sequential(net.stem, net.layer1, net.layer2, net.layer3)  # -> (N, 256, T', H', W')
        self.stage2 = net.layer4  # -> (N, 512, T'', H'', W'')
        self.spatial_film = FiLM2d(cond_dim, 256) if cond_dim is not None else None

    def forward(self, valid_vids: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Encode (N_valid, C, T, H, W) -> (N_valid, T, 512) preserving temporal granularity."""
        t_len = int(valid_vids.shape[2])
        h = self.stage1(valid_vids)  # (N, 256, T', H', W')
        if self.spatial_film is not None and cond is not None:
            gb = self.spatial_film.proj(cond.to(h.dtype))
            gamma, beta = gb.chunk(2, dim=-1)
            h = (1.0 + gamma[:, :, None, None, None]) * h + beta[:, :, None, None, None]
        h = self.stage2(h)  # (N, 512, T'', H'', W'')
        h = h.mean(dim=(-2, -1))  # (N, 512, T'')
        if h.shape[-1] != t_len:
            mode = 'linear' if h.shape[-1] > 1 else 'nearest'
            kw = {'align_corners': False} if mode == 'linear' else {}
            h = F.interpolate(h, size=t_len, mode=mode, **kw)
        return h.transpose(1, 2).contiguous()  # (N, T, 512)


class M2_UnifiedHMapCorrector(nn.Module):
    """Flagship unified cross-tool/cross-task heatmap corrector: Visual Backbone (2D or 3D) + BiomedBERT FiLM + Hierarchical MIL."""

    def __init__(
        self,
        in_channels: int,
        init_mode: str = 'panecho',
        *,
        backbone: str = 'auto',
        pretrained_root: str | Path | None = None,
        text_dim: int = 768,
        cond_dim: int = 256,
        hidden_dim: int = 256,
        max_delta: float = 2.5,
        max_dz: float = 3.0,
        dropout: float = 0.15,
        allow_missing_weights: bool = False,
        anchor_residual: bool = False,
    ):
        super().__init__()
        self.model_name = 'm2_unified'
        self.text_dim = int(text_dim)
        self.cond_dim = int(cond_dim)
        self.is_3d_visual = (backbone == 'r2plus1d_18')
        self.anchor_residual = bool(anchor_residual)

        # Conditioning vector combines BiomedBERT prompt embedding + per-video/study raw_pred/logits/views/frame curves
        cond_in_dim = text_dim + 3 + 3 + 3 + 11 + 16 + 16  # text, study_anchor, clip_raw_z, clip_logits, view_probs, fw, fpd
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_in_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cond_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
        )
        if self.is_3d_visual:
            self.visual: nn.Module = VisualVideo3DBackbone(
                in_channels=in_channels,
                init_mode=init_mode,
                pretrained_root=pretrained_root,
                cond_dim=cond_dim,
                allow_missing_weights=allow_missing_weights,
            )
        else:
            self.visual = VisualFrameBackbone(
                in_channels=in_channels,
                init_mode=init_mode,
                backbone=backbone,
                pretrained_root=pretrained_root,
                cond_dim=cond_dim,
                allow_missing_weights=allow_missing_weights,
            )
        self.backbone_name = self.visual.backbone_name
        self.init_source = self.visual.init_source
        self.mil = HierarchicalAttentionMIL(
            frame_in_dim=self.visual.out_dim,
            hidden_dim=hidden_dim,
            cond_dim=cond_dim,
            dropout=dropout,
        )
        self.heads = DualCorrectionHeads(
            hidden_dim + cond_dim + 3 + 3,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
            max_dz=max_dz,
            dropout=dropout,
        )
        if self.anchor_residual:
            # Dedicated M0 output/view calibration anchor stream; visual branch adds zero-init residual refinement
            self.anchor_branch: M0_OutputOnlyMLP | None = M0_OutputOnlyMLP(
                text_dim=text_dim,
                hidden_dim=192,
                max_delta=max_delta,
                max_dz=max_dz,
                dropout=dropout,
            )
            for layer in (self.heads.bin_risk, self.heads.mc_risk):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        else:
            self.anchor_branch = None

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.2, weight_decay: float = 1e-2) -> list[dict[str, Any]]:
        mult = 1.0 if self.visual.init_mode == 'scratch' else float(backbone_lr_mult)
        # Keep spatial FiLM layers inside visual at full LR so conditioning adapts fast
        film_ids = {id(p) for p in self.visual.spatial_film.parameters()} if self.visual.spatial_film is not None else set()
        bb_params = [p for p in self.visual.parameters() if id(p) not in film_ids]
        bb_ids = {id(p) for p in bb_params}
        rest = [p for p in self.parameters() if id(p) not in bb_ids]
        return [
            {'params': bb_params, 'lr': lr * mult, 'weight_decay': weight_decay},
            {'params': rest, 'lr': lr, 'weight_decay': weight_decay},
        ]

    def forward(self, batch: Mapping[str, torch.Tensor], task_cond_embed: torch.Tensor | None = None) -> dict[str, Any]:
        video_mask = batch['video_mask']  # (B, V)
        bsz, v_max = video_mask.shape
        device = video_mask.device
        dtype = batch['video_tensor'].dtype

        if task_cond_embed is None:
            task_cond_embed = torch.zeros((bsz, self.text_dim), dtype=dtype, device=device)
        else:
            task_cond_embed = task_cond_embed.to(device=device, dtype=dtype)

        # Build per-video conditioning vector for valid videos (spatial + temporal FiLM)
        fw_c = batch['frame_weights'].to(dtype)
        fpd_c = batch['frame_proto_diff'].to(dtype)
        if fw_c.shape[-1] != 16:
            mode_1d = 'linear' if fw_c.shape[-1] > 1 else 'nearest'
            kw_1d = {'align_corners': False} if mode_1d == 'linear' else {}
            fw_c = F.interpolate(fw_c.reshape(bsz * v_max, 1, -1), size=16, mode=mode_1d, **kw_1d).reshape(bsz, v_max, 16)
            fpd_c = F.interpolate(fpd_c.reshape(bsz * v_max, 1, -1), size=16, mode=mode_1d, **kw_1d).reshape(bsz, v_max, 16)
        text_exp = task_cond_embed.unsqueeze(1).expand(bsz, v_max, self.text_dim)
        anchor_exp = batch['study_raw_anchor'].to(dtype).unsqueeze(1).expand(bsz, v_max, 3)
        per_vid_cond_in = torch.cat([
            text_exp,
            anchor_exp,
            batch['clip_raw_z'].to(dtype),
            batch['clip_raw_logits'].to(dtype),
            batch['view_probs'].to(dtype),
            fw_c,
            fpd_c,
        ], dim=-1)  # (B, V, cond_in_dim)
        valid_cond_in = per_vid_cond_in[video_mask]  # (N_valid, cond_in_dim)
        valid_cond = self.cond_encoder(valid_cond_in)  # (N_valid, cond_dim)

        # Visual encoding on valid videos ONLY (saves compute/VRAM & protects BatchNorm from zero padding)
        valid_vids = batch['video_tensor'][video_mask]  # (N_valid, C, T, H, W)
        n_valid, c_in, t_len, h, w = valid_vids.shape
        if self.is_3d_visual:
            frame_feats = self.visual(valid_vids, cond=valid_cond)  # (N_valid, T, 512)
        else:
            frames = valid_vids.permute(0, 2, 1, 3, 4).reshape(n_valid * t_len, c_in, h, w)
            cond_frames = valid_cond.unsqueeze(1).expand(n_valid, t_len, self.cond_dim).reshape(n_valid * t_len, self.cond_dim)
            frame_feats = self.visual(frames, cond=cond_frames).reshape(n_valid, t_len, -1)

        study_emb, video_attn, frame_attn, clip_disp = self.mil(frame_feats, batch, cond_per_valid_video=valid_cond)

        # Aggregate conditioning embedding across valid videos using learned video attention
        cond_full = torch.zeros((bsz, v_max, self.cond_dim), dtype=valid_cond.dtype, device=device)
        cond_full[video_mask] = valid_cond
        study_cond = torch.bmm(video_attn.to(cond_full.dtype).unsqueeze(1), cond_full).squeeze(1)

        fused = torch.cat([
            study_emb,
            study_cond.to(study_emb.dtype),
            batch['study_raw_anchor'].to(study_emb.dtype),
            clip_disp.to(study_emb.dtype),
        ], dim=-1)
        if self.anchor_branch is not None:
            a_fused, _ = self.anchor_branch.forward_fused(batch, task_cond_embed=task_cond_embed)
            a_raw = self.anchor_branch.heads.raw_outputs(a_fused)
            v_raw = self.heads.raw_outputs(fused)
            combined = tuple(a + v for a, v in zip(a_raw, v_raw))
            return self.heads.format_outputs(
                combined,
                batch['study_raw_anchor'],
                video_attn=video_attn,
                frame_attn=frame_attn,
            )
        return self.heads(fused, batch['study_raw_anchor'], video_attn=video_attn, frame_attn=frame_attn)


def build_model(
    model_name: str,
    *,
    in_channels: int,
    init_mode: str = 'panecho',
    backbone: str = 'auto',
    pretrained_root: str | Path | None = None,
    max_delta: float = 2.5,
    max_dz: float = 3.0,
    allow_missing_weights: bool = False,
    anchor_residual: bool = False,
) -> nn.Module:
    if model_name == 'm0_mlp':
        return M0_OutputOnlyMLP(max_delta=max_delta, max_dz=max_dz)
    if model_name == 'm1_convnext':
        return M1_PerTaskConvNeXt2DT(
            in_channels=in_channels,
            init_mode=init_mode,
            backbone=backbone,
            pretrained_root=pretrained_root,
            max_delta=max_delta,
            max_dz=max_dz,
            allow_missing_weights=allow_missing_weights,
        )
    if model_name == 'm1_r2plus1d':
        return M1_PerTaskR2Plus1D(
            in_channels=in_channels,
            init_mode=init_mode,
            pretrained_root=pretrained_root,
            max_delta=max_delta,
            max_dz=max_dz,
            allow_missing_weights=allow_missing_weights,
        )
    if model_name == 'm2_unified':
        return M2_UnifiedHMapCorrector(
            in_channels=in_channels,
            init_mode=init_mode,
            backbone=backbone,
            pretrained_root=pretrained_root,
            max_delta=max_delta,
            max_dz=max_dz,
            allow_missing_weights=allow_missing_weights,
            anchor_residual=anchor_residual,
        )
    raise ValueError(f'Unknown model_name {model_name!r}; expected one of {MODEL_NAMES}')


class CorrectionLoss(nn.Module):
    """Multi-task correction loss: Huber + Gaussian NLL + Pairwise Ranking (reg) + CE/BCE + ConfidNet Risk (cls)."""

    def __init__(
        self,
        *,
        huber_beta: float = 0.5,
        nll_weight: float = 0.2,
        pairwise_weight: float = 0.0,
        pairwise_margin: float = 0.1,
        risk_weight: float = 0.3,
        reg_l2_weight: float = 1e-3,
    ):
        super().__init__()
        self.huber_beta = float(huber_beta)
        self.nll_weight = float(nll_weight)
        self.pairwise_weight = float(pairwise_weight)
        self.pairwise_margin = float(pairwise_margin)
        self.risk_weight = float(risk_weight)
        self.reg_l2_weight = float(reg_l2_weight)

    def _pairwise_error_ranking_loss(self, abs_err: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if abs_err.numel() < 2:
            return abs_err.new_zeros(())
        # Pairwise ranking: whenever true error_i > error_j + margin, push sigma_i > sigma_j
        err_diff = abs_err.unsqueeze(1) - abs_err.unsqueeze(0)  # (N, N)
        valid_pairs = err_diff > self.pairwise_margin
        if not valid_pairs.any():
            return abs_err.new_zeros(())
        sig_diff = sigma.unsqueeze(1) - sigma.unsqueeze(0)
        return F.softplus(-sig_diff[valid_pairs] * 2.0).mean()

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ttype = batch['task_type_id']
        anchor = batch['study_raw_anchor'].float()
        losses: list[torch.Tensor] = []
        stats: dict[str, float] = {}

        # 1. Regression (task_type_id == 0)
        reg_mask = ttype == 0
        if reg_mask.any():
            pred_z = outputs['pred_reg_z'][reg_mask]
            delta_z = outputs['delta_reg_z'][reg_mask]
            log_sig = outputs['log_sigma_reg'][reg_mask]
            target_z = batch['target_reg_z'][reg_mask].float()

            huber = F.smooth_l1_loss(pred_z, target_z, beta=self.huber_beta, reduction='mean')
            # Detach squared residual slightly? No, full heteroscedastic NLL with bounded variance learns jointly
            sq_err = (pred_z - target_z) ** 2
            nll = (0.5 * torch.exp(-2.0 * log_sig) * sq_err + log_sig).mean()
            reg_total = huber + self.nll_weight * nll + self.reg_l2_weight * (delta_z ** 2).mean()

            if self.pairwise_weight > 0.0:
                abs_err = torch.abs(pred_z.detach() - target_z)
                sigma = torch.exp(log_sig)
                pw = self._pairwise_error_ranking_loss(abs_err, sigma)
                reg_total = reg_total + self.pairwise_weight * pw
                stats['loss_reg_pairwise'] = float(pw.detach().item())

            losses.append(reg_total)
            stats['loss_reg_huber'] = float(huber.detach().item())
            stats['loss_reg_nll'] = float(nll.detach().item())

        # 2. Binary classification (task_type_id == 1)
        bin_mask = (ttype == 1) & (batch['target_cls'] >= 0)
        if bin_mask.any():
            corr_logit = outputs['corr_logit_bin'][bin_mask]
            delta_logit = outputs['delta_logit_bin'][bin_mask]
            risk_logit = outputs['error_risk_logit_bin'][bin_mask]
            y_bin = batch['target_cls'][bin_mask].float()
            raw_pred_bin = (torch.sigmoid(anchor[bin_mask, 0]) >= 0.5).float()
            raw_wrong = (raw_pred_bin != y_bin).float()

            bce_corr = F.binary_cross_entropy_with_logits(corr_logit, y_bin)
            bce_risk = F.binary_cross_entropy_with_logits(risk_logit, raw_wrong)
            bin_total = bce_corr + self.risk_weight * bce_risk + self.reg_l2_weight * (delta_logit ** 2).mean()
            losses.append(bin_total)
            stats['loss_bin_bce'] = float(bce_corr.detach().item())
            stats['loss_bin_risk'] = float(bce_risk.detach().item())

        # 3. Multiclass (3-class) classification (task_type_id == 2)
        mc_mask = (ttype == 2) & (batch['target_cls'] >= 0)
        if mc_mask.any():
            corr_logits = outputs['corr_logits_mc'][mc_mask]
            delta_logits = outputs['delta_logit_mc'][mc_mask]
            risk_logit = outputs['error_risk_logit_mc'][mc_mask]
            y_mc = batch['target_cls'][mc_mask].long()
            raw_pred_mc = torch.argmax(anchor[mc_mask], dim=-1)
            raw_wrong = (raw_pred_mc != y_mc).float()

            ce_corr = F.cross_entropy(corr_logits, y_mc)
            bce_risk = F.binary_cross_entropy_with_logits(risk_logit, raw_wrong)
            mc_total = ce_corr + self.risk_weight * bce_risk + self.reg_l2_weight * (delta_logits ** 2).mean()
            losses.append(mc_total)
            stats['loss_mc_ce'] = float(ce_corr.detach().item())
            stats['loss_mc_risk'] = float(bce_risk.detach().item())

        if not losses:
            zero = outputs['pred_reg_z'].sum() * 0.0
            return zero, {'loss_total': 0.0}

        total = sum(losses) / len(losses)
        stats['loss_total'] = float(total.detach().item())
        return total, stats
