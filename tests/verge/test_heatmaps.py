"""Unit tests for Layer 1 tool extensions and Layer 2 heatmap extraction, faithfulness, and cache."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from verge.heatmaps.cache import (
    load_frames_npz,
    load_maps_npz,
    overlay_heatmap_rgb,
    panecho_ordinal_probs,
    parse_sonoechobench_target,
    sample_cycle_windows,
    save_frames_npz,
    save_maps_npz,
)
from verge.heatmaps.extractors import (
    ECHOPRIME_ACTIVE_PHENOTYPES,
    PANECHO_ACTIVE_HEADS,
    PANECHO_INVERTED_BINARY_HEADS,
    SONOECHOBENCH_TASK_MAP,
    DynamicExtractor,
    EchoPrimeExtractor,
    LvhExtractor,
    PanEchoExtractor,
    dequantize_pixel_maps,
    panecho_slot_to_frame_matrix,
    panecho_video_attribution,
    quantize_pixel_maps,
)
from verge.heatmaps.faithfulness import (
    compute_prototype_residual,
    compute_task_prototypes,
    spatial_faithfulness,
    temporal_frame_deletion,
)
from verge.tools.echo import EchoModels
from verge.tools.encoders import (
    ECHOPRIME_COARSE_VIEWS,
    EchoPrimeScorer,
    echoprime_clip_from_frames,
    echoprime_crop_and_scale,
)


# ---------------------------------------------------------------------------
# Lightweight architecture-faithful mock models for fast deterministic CPU tests
# ---------------------------------------------------------------------------


class _MockConvNeXt(nn.Module):
    def __init__(self, dim5=16, dim7=32):
        super().__init__()
        self.features = nn.ModuleList(
            [
                nn.Conv2d(3, 8, kernel_size=4, stride=4),  # 0: 56x56
                nn.ReLU(),  # 1
                nn.Conv2d(8, 12, kernel_size=2, stride=2),  # 2: 28x28
                nn.ReLU(),  # 3
                nn.Conv2d(12, dim5, kernel_size=2, stride=2),  # 4: 14x14
                nn.Sequential(nn.Conv2d(dim5, dim5, 3, padding=1), nn.ReLU()),  # 5: 14x14
                nn.Conv2d(dim5, dim7, kernel_size=2, stride=2),  # 6: 7x7
                nn.Sequential(nn.Conv2d(dim7, dim7, 3, padding=1), nn.ReLU()),  # 7: 7x7
            ]
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(1), nn.Identity())

    def forward(self, x):
        for m in self.features:
            x = m(x)
        return self.classifier(self.avgpool(x))


class _MockPanEchoModel(nn.Module):
    def __init__(self, task_specs, dim=32):
        super().__init__()
        cn = _MockConvNeXt(dim5=16, dim7=dim)
        img_enc = SimpleNamespace(model=cn, n_features=dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim, dropout=0.0, activation="relu", batch_first=True
        )
        transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.encoder = nn.Module()
        self.encoder.encoder = nn.Module()
        self.encoder.encoder.model = cn
        self.encoder.encoder.n_features = dim
        self.encoder.transformer = transformer
        self.encoder.time_encoder = nn.Identity()
        self.encoder.pooling = "mean"
        self.encoder.classifier = nn.Identity()
        self._task_specs = task_specs
        for s in task_specs:
            out_dim = len(s["classes"]) if s["type"] == "multi-class_classification" else 1
            self.add_module(s["name"] + "_head", nn.Sequential(nn.Dropout(0.0), nn.Linear(dim, out_dim)))

    def forward_features(self, x):
        b, c, l, h, w = x.shape
        x = x.reshape(b * l, c, h, w)
        emb = self.encoder.encoder.model(x).reshape(b, l, self.encoder.encoder.n_features)
        emb = self.encoder.time_encoder(emb)
        feats = self.encoder.transformer(emb)
        return feats.mean(dim=1)

    def forward(self, x):
        f = self.forward_features(x)
        out = {}
        for s in self._task_specs:
            raw = self.get_submodule(s["name"] + "_head")(f)
            if s["type"] == "binary_classification":
                if s["name"] in PANECHO_INVERTED_BINARY_HEADS:
                    out[s["name"]] = 1.0 - torch.sigmoid(raw)
                else:
                    out[s["name"]] = torch.sigmoid(raw)
            elif s["type"] == "multi-class_classification":
                out[s["name"]] = torch.softmax(raw, dim=1)
            else:
                out[s["name"]] = raw
        return out


class _MockMViTBlock(nn.Module):
    def __init__(self, in_dim, out_dim, pool_spatial=False):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.cls_mix = nn.Linear(out_dim, out_dim)
        self.pool_spatial = pool_spatial

    def forward(self, x, thw):
        t, h, w = thw
        cls = self.proj(x[:, :1])
        patch = self.proj(x[:, 1:])
        if self.pool_spatial:
            # Downsample spatial grid by 2x
            patch_5d = patch.view(x.shape[0], t, h, w, -1).permute(0, 4, 1, 2, 3)
            patch_5d = torch.nn.functional.avg_pool3d(patch_5d, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            h, w = h // 2, w // 2
            patch = patch_5d.permute(0, 2, 3, 4, 1).reshape(x.shape[0], t * h * w, -1)
        # Mix patch mean into CLS token so patch tokens receive non-zero gradient from CLS
        cls = cls + 0.5 * self.cls_mix(torch.relu(patch).mean(dim=1, keepdim=True))
        return torch.cat([cls, torch.relu(patch)], dim=1), (t, h, w)


class _MockMViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_proj = nn.Conv3d(3, 16, kernel_size=(2, 16, 16), stride=(2, 16, 16))  # -> (B, 16, 8, 14, 14)

        class _PosEnc(nn.Module):
            temporal_size = 8
            spatial_size = (14, 14)

            def __init__(self):
                super().__init__()
                self.cls_token = nn.Parameter(torch.zeros(1, 1, 16))

            def forward(self, x):
                cls = self.cls_token.expand(x.shape[0], -1, -1)
                return torch.cat([cls, x], dim=1)

        self.pos_encoding = _PosEnc()
        blocks = []
        for i in range(16):
            if i < 14:
                blocks.append(_MockMViTBlock(16, 16, pool_spatial=False))
            elif i == 14:
                blocks.append(_MockMViTBlock(16, 32, pool_spatial=True))  # (8, 14, 14) -> (8, 7, 7)
            else:
                blocks.append(_MockMViTBlock(32, 32, pool_spatial=False))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Sequential(nn.Linear(32, 512))

    def forward(self, x):
        tok = self.conv_proj(x).flatten(2).transpose(1, 2)
        tok = self.pos_encoding(tok)
        thw = (self.pos_encoding.temporal_size,) + self.pos_encoding.spatial_size
        for blk in self.blocks:
            tok, thw = blk(tok, thw)
        return self.head(self.norm(tok)[:, 0])


class _MockR2Plus1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(3, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2)), nn.ReLU())  # 32x56x56
        self.layer1 = nn.Sequential(nn.Conv3d(8, 8, kernel_size=3, padding=1), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Conv3d(8, 16, kernel_size=(2, 2, 2), stride=(2, 2, 2)), nn.ReLU())  # 16x28x28
        self.layer3 = nn.Sequential(nn.Conv3d(16, 24, kernel_size=(2, 2, 2), stride=(2, 2, 2)), nn.ReLU())  # 8x14x14
        self.layer4 = nn.Sequential(nn.Conv3d(24, 32, kernel_size=(2, 2, 2), stride=(2, 2, 2)), nn.ReLU())  # 4x7x7
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.fc(self.avgpool(h).flatten(1))


class _MockPlaxModel(nn.Module):
    def __init__(self, centers_xy):
        super().__init__()
        self.centers_xy = centers_xy

    def forward(self, x):
        b, _, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=torch.float32),
            torch.arange(w, device=x.device, dtype=torch.float32),
            indexing="ij",
        )
        out = []
        for cx, cy in self.centers_xy:
            blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 6.0 ** 2))
            out.append(blob)
        maps = torch.stack(out, dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return maps


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestHeatmapToolsAndExtractors(unittest.TestCase):
    def test_panecho_slot_to_frame_matrix_doubly_stochastic(self):
        p = panecho_slot_to_frame_matrix(16)
        self.assertEqual(p.shape, (16, 16))
        self.assertTrue((p >= 0).all())
        np.testing.assert_allclose(p.sum(axis=1), np.ones(16), atol=1e-6)
        np.testing.assert_allclose(p.sum(axis=0), np.ones(16), atol=1e-6)
        # Frame 0 appears at flat indices 0, 16, 32 -> slots 0, 5, 10
        for s in (0, 5, 10):
            self.assertAlmostEqual(float(p[0, s]), 1.0 / 3.0, places=6)

    def test_quantize_dequantize_preserves_scale(self):
        rng = np.random.default_rng(7)
        maps = np.stack(
            [
                rng.uniform(0.0, 0.01, size=(16, 14, 14)),
                rng.uniform(5.0, 250.0, size=(16, 14, 14)),
                np.zeros((16, 14, 14)),
            ],
            axis=0,
        ).astype(np.float32)
        u8, scales = quantize_pixel_maps(maps)
        self.assertEqual(u8.dtype, np.uint8)
        self.assertEqual(scales.dtype, np.float16)
        self.assertEqual(u8.shape, (3, 16, 14, 14))
        self.assertEqual(scales.shape, (3, 2))
        rec = dequantize_pixel_maps(u8, scales)
        # Head 0 & Head 1 scale preserved accurately, Head 2 stays all-zero
        np.testing.assert_allclose(rec[0], maps[0], atol=1e-4)
        np.testing.assert_allclose(rec[1], maps[1], atol=1.5)
        np.testing.assert_allclose(rec[2], 0.0, atol=1e-6)

    def test_panecho_extractor_parity_and_inverted_binary(self):
        torch.manual_seed(42)
        specs = [
            {"name": "EF", "type": "regression", "classes": [], "mean": 55.0},
            {"name": "pericardial-effusion", "type": "binary_classification", "classes": ["pos", "neg"], "mean": 0.0},
            {"name": "LVWallMotionAbnormalities", "type": "binary_classification", "classes": ["neg", "pos"], "mean": 0.0},
            {"name": "LASize", "type": "multi-class_classification", "classes": ["Mild", "ModSev", "Normal"], "mean": None},
            {"name": "AVStenosis", "type": "multi-class_classification", "classes": ["MildMod", "None", "Severe"], "mean": None},
        ]
        model = _MockPanEchoModel(specs)
        model.eval()
        x = torch.randn(1, 3, 16, 224, 224)
        with torch.no_grad():
            native = model(x)

        ext = PanEchoExtractor(model, specs, device="cpu", head_names=[s["name"] for s in specs])
        res = ext.extract(x)

        self.assertEqual(res["pixel_maps_u8"].shape, (5, 16, 14, 14))
        self.assertEqual(res["pixel_scales"].shape, (5, 2))
        self.assertEqual(res["frame_weights"].shape, (5, 16))
        self.assertEqual(res["raw_preds"].shape, (5, 3))
        self.assertEqual(res["raw_logits"].shape, (5, 3))

        # Exact parity with native model predictions including inverted binary head!
        self.assertAlmostEqual(float(res["raw_preds"][0, 0]), float(native["EF"][0, 0]), places=5)
        self.assertAlmostEqual(float(res["raw_preds"][1, 0]), float(native["pericardial-effusion"][0, 0]), places=5)
        self.assertAlmostEqual(float(res["raw_preds"][2, 0]), float(native["LVWallMotionAbnormalities"][0, 0]), places=5)
        np.testing.assert_allclose(res["raw_preds"][3], native["LASize"][0].numpy(), atol=1e-5)
        np.testing.assert_allclose(res["raw_preds"][4], native["AVStenosis"][0].numpy(), atol=1e-5)

        # Positive-aligned binary logit satisfies sigmoid(logit_pos) == prob_pos
        for idx in (1, 2):
            prob_from_logit = float(torch.sigmoid(torch.tensor(res["raw_logits"][idx, 0])))
            self.assertAlmostEqual(prob_from_logit, float(res["raw_preds"][idx, 0]), places=5)

        # Normalized frame weights sum to 1 and pixel maps are non-trivial & finite
        np.testing.assert_allclose(res["frame_weights"].astype(np.float32).sum(axis=1), np.ones(5), atol=1e-2)
        self.assertTrue(np.isfinite(res["pixel_maps"]).all())
        self.assertGreater(float(res["pixel_maps"].max()), 0.0)

    def test_echoprime_scorer_corrected_section_order_and_extractor(self):
        torch.manual_seed(11)
        # Deliberately insert dummy section between Left Ventricle and Right Ventricle (upstream bug!)
        raw_sections = [
            "Left Ventricle",
            "Resting Segmental Wall Motion Analysis",
            "Right Ventricle",
            "Left Atrium",
        ]
        raw_weights = np.array(
            [
                [1.0, 0.2, 0.8, 0.0, 0.5, 0.4, 0.3, 0.5, 0.6, 0.7, 0.6],  # LV
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # RSWMA (dummy)
                [0.1, 0.0, 0.7, 0.0, 0.2, 0.9, 0.4, 0.3, 0.4, 0.6, 1.0],  # RV
                [0.7, 0.5, 1.0, 0.5, 0.8, 0.1, 0.2, 0.0, 0.2, 0.0, 0.2],  # LA
            ],
            dtype=np.float32,
        )
        s2p = {
            "Left Ventricle": ["ejection_fraction"],
            "Right Ventricle": ["right_ventricle_dilation"],
            "Left Atrium": ["left_atrium_dilation"],
        }
        n_cand = 80
        cand_emb = torch.randn(n_cand, 512) * 1.5
        cand_studies = [f"S{i}" for i in range(n_cand)]
        cand_labels = {
            "ejection_fraction": {f"S{i}": 40.0 + 0.5 * i for i in range(n_cand) if i % 2 == 0},
            "right_ventricle_dilation": {f"S{i}": 1.0 if i < 10 else 0.0 for i in range(n_cand)},
            "left_atrium_dilation": {f"S{i}": 1.0 if i >= 75 else 0.0 for i in range(n_cand)},
        }

        scorer = EchoPrimeScorer(
            raw_sections, raw_weights, s2p, cand_emb, cand_studies, cand_labels, device="cpu"
        )
        # Verify corrected section order aligns RV to row 2 (NOT dummy row 1!)
        np.testing.assert_allclose(scorer.section_weights_for("right_ventricle_dilation"), raw_weights[2])
        np.testing.assert_allclose(scorer.section_weights_for("left_atrium_dilation"), raw_weights[3])

        # Verify study prediction & LOVO shift
        study_emb = torch.zeros(3, 523)
        study_emb[:, :512] = torch.randn(3, 512)
        study_emb[0, 512 + 2] = 1.0  # A4C
        study_emb[1, 512 + 10] = 1.0  # Subcostal
        study_emb[2, 512 + 7] = 1.0  # PLAX
        lovo = scorer.predict_study_lovo(study_emb, k=20)
        self.assertAlmostEqual(lovo["right_ventricle_dilation"]["video_mil_weights"][1], 1.0, places=5)
        self.assertEqual(len(lovo["ejection_fraction"]["lovo_shifts"]), 3)

        # Verify EchoPrimeExtractor end-to-end with mock MViT-v2-S + view classifier
        enc = _MockMViTEncoder().eval()
        vc = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1), nn.Linear(3, 11)).eval()
        bundle = SimpleNamespace(echo_encoder=enc, view_classifier=vc, scorer=scorer, device=torch.device("cpu"))
        ext = EchoPrimeExtractor(
            bundle,
            device="cpu",
            phenotypes=("ejection_fraction", "right_ventricle_dilation", "left_atrium_dilation"),
            k=20,
        )
        x = torch.randn(1, 3, 16, 224, 224)
        res = ext.extract(x)
        self.assertEqual(res["pixel_maps_u8"].shape, (3, 16, 14, 14))
        self.assertEqual(res["frame_weights"].shape, (3, 16))
        self.assertEqual(res["view_probs"].shape, (11,))
        self.assertAlmostEqual(float(res["view_probs"].astype(np.float32).sum()), 1.0, places=3)
        np.testing.assert_allclose(res["frame_weights"].astype(np.float32).sum(axis=1), np.ones(3), atol=1e-2)
        self.assertGreater(float(res["pixel_maps"].max()), 0.0)

    def test_dynamic_and_lvh_extractors(self):
        torch.manual_seed(9)
        dyn_model = _MockR2Plus1D().eval()
        x_dyn = torch.randn(1, 3, 32, 112, 112)
        with torch.no_grad():
            native_ef = float(dyn_model(x_dyn)[0, 0])
        dyn_ext = DynamicExtractor(dyn_model, device="cpu")
        dyn_res = dyn_ext.extract(x_dyn)
        self.assertAlmostEqual(float(dyn_res["raw_preds"][0, 0]), native_ef, places=5)
        self.assertEqual(dyn_res["pixel_maps_u8"].shape, (1, 16, 14, 14))
        self.assertAlmostEqual(float(dyn_res["frame_weights"][0].sum()), 1.0, places=2)

        centers = [(120.0, 200.0), (220.0, 220.0), (380.0, 240.0), (480.0, 260.0)]
        lvh_model = _MockPlaxModel(centers).eval()
        lvh_ext = LvhExtractor(lvh_model, device="cpu", batch_size=4)
        x_lvh = torch.zeros(16, 3, 480, 640)
        lvh_res = lvh_ext.extract(x_lvh)
        self.assertEqual(lvh_res["pixel_maps_u8"].shape, (4, 16, 14, 14))
        for i, (cx, cy) in enumerate(centers):
            self.assertAlmostEqual(float(lvh_res["centroids_640x480"][0, i, 0]), cx, delta=0.5)
            self.assertAlmostEqual(float(lvh_res["centroids_640x480"][0, i, 1]), cy, delta=0.5)
        tr = EchoModels.lvh_transform((768, 1024))
        pts_orig = EchoModels.lvh_original_points(np.array([[320.0, 240.0]]), tr)
        self.assertAlmostEqual(float(pts_orig[0, 0]), 512.0, delta=1.5)
        self.assertAlmostEqual(float(pts_orig[0, 1]), 384.0, delta=1.5)

    def test_echoprime_preprocessing_shapes_and_no_empty_crop(self):
        frames_sq = np.random.randint(0, 255, size=(10, 112, 112, 3), dtype=np.uint8)
        x = echoprime_clip_from_frames(frames_sq, zoom=0.0, pad_to=16)
        self.assertEqual(tuple(x.shape), (3, 16, 224, 224))
        self.assertTrue(torch.isfinite(x).all())
        # Odd aspect ratio where padding could round to 0
        img_almost_sq = np.zeros((224, 225, 3), dtype=np.uint8)
        cropped = echoprime_crop_and_scale(img_almost_sq, res=(224, 224), zoom=0.0)
        self.assertEqual(cropped.shape, (224, 224, 3))


class TestFaithfulnessAndPrototypes(unittest.TestCase):
    def test_spatial_and_temporal_faithfulness_beat_controls_on_oracle_roi(self):
        # Construct deterministic video where oracle reads bright patch at spatial [16:48, 16:48] on frames 4..7
        x = torch.zeros(1, 3, 16, 112, 112)
        x[:, :, 4:8, 16:48, 16:48] = 10.0
        base = torch.zeros_like(x)

        def oracle(z):
            return float(z[:, :, 4:8, 16:48, 16:48].mean().item() * 10.0)

        true_pmap = np.zeros((16, 14, 14), dtype=np.float32)
        true_pmap[4:8, 2:6, 2:6] = 1.0
        true_fw = np.full((16,), 0.01, dtype=np.float32)
        true_fw[4:8] = 1.0
        true_fw /= true_fw.sum()

        sp = spatial_faithfulness(oracle, x, true_pmap, baseline=base)
        self.assertGreater(sp["deletion_auc"], sp["random_deletion_auc"])
        self.assertGreater(sp["deletion_auc"], sp["shifted_deletion_auc"])
        self.assertGreater(sp["insertion_recovery_auc"], sp["random_insertion_recovery_auc"])

        tp = temporal_frame_deletion(oracle, x, true_fw)
        self.assertGreater(tp["top_auc"], tp["bottom_auc"])
        self.assertGreater(tp["top_auc"], tp["random_auc"])

    def test_task_prototypes_strict_train_only_guard(self):
        rng = np.random.default_rng(123)
        maps = rng.random((10, 16, 14, 14)).astype(np.float32)
        errors = np.linspace(0.5, 9.5, 10)
        fw = np.full((10, 16), 1.0 / 16.0, dtype=np.float32)

        # Must reject Val/Test leakage
        with self.assertRaises(ValueError):
            compute_task_prototypes(maps, errors, splits=["train"] * 9 + ["val"])
        with self.assertRaises(ValueError):
            compute_task_prototypes(maps, errors, splits=["train"] * 9 + ["test"])

        proto = compute_task_prototypes(maps, errors, low_err_quantile=0.5, frame_weights=fw, splits=["train"] * 10)
        self.assertEqual(proto["n_selected"], 5)
        self.assertEqual(proto["pixel_mean"].shape, (16, 14, 14))
        self.assertEqual(proto["frame_mean"].shape, (16,))
        resid = compute_prototype_residual(maps[0], proto["pixel_mean"], proto["pixel_std"])
        self.assertEqual(resid.shape, (16, 14, 14))
        self.assertTrue(np.isfinite(resid).all())


class TestCacheWindowingAndSchema(unittest.TestCase):
    def test_sample_cycle_windows_preserves_cardiac_cycle(self):
        wins = sample_cycle_windows(n_frames=90, fps=30.0, n_windows=3, min_seconds=1.2)
        self.assertEqual(len(wins), 3)
        starts = [w["start_frame"] for w in wins]
        self.assertEqual(len(set(starts)), 3)
        for w in wins:
            self.assertGreaterEqual(w["span_frames"], 36)
            self.assertGreaterEqual(w["duration_s"], 1.2 - 1e-6)
            self.assertEqual(len(w["frame_indices_16"]), 16)
            self.assertEqual(len(w["frame_indices_32"]), 32)
        # Short video edge case
        short = sample_cycle_windows(n_frames=20, fps=30.0, n_windows=3, min_seconds=1.2)
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0]["start_frame"], 0)
        self.assertEqual(short[0]["end_frame"], 19)

    def test_compressed_cache_roundtrip_and_color_doppler_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Synthetic RGB Color Doppler jet (distinct R, G, B channels!)
            frames = np.zeros((16, 128, 160, 3), dtype=np.uint8)
            frames[:, 30:70, 50:100, 0] = 220  # Red jet
            frames[:, 30:70, 50:100, 2] = 40   # Blue edge
            fr_p = root / "frames/clip_0.npz"
            save_frames_npz(fr_p, frames, fps=30.0, start_frame=0, end_frame=45, duration_s=1.5, orig_hw=[128, 160])
            loaded_f = load_frames_npz(fr_p)
            self.assertEqual(loaded_f["frames_u8"].shape, (16, 112, 112, 3))
            self.assertEqual(loaded_f["frames_u8"].dtype, np.uint8)
            # Confirm Color Doppler red channel preserved distinctly over blue/green
            self.assertGreater(int(loaded_f["frames_u8"][:, :, :, 0].max()), 200)
            self.assertLess(int(loaded_f["frames_u8"][:, :, :, 1].max()), 10)

            maps_f = np.random.default_rng(1).random((4, 16, 14, 14)).astype(np.float32)
            u8, sc = quantize_pixel_maps(maps_f)
            mp = root / "maps/panecho/clip_0.npz"
            save_maps_npz(
                mp,
                {
                    "head_names": np.array(["EF", "LVIDd", "LASize", "RASize"]),
                    "pixel_maps_u8": u8,
                    "pixel_scales": sc,
                    "frame_weights": np.full((4, 16), 1.0 / 16.0, dtype=np.float16),
                    "raw_preds": np.full((4, 3), 0.5, dtype=np.float32),
                    "raw_logits": np.full((4, 3), 0.1, dtype=np.float32),
                    "clip_embed": np.zeros((768,), dtype=np.float16),
                    "view_probs": np.full((11,), np.nan, dtype=np.float16),
                },
            )
            loaded_m = load_maps_npz(mp, dequantize=True)
            self.assertEqual(loaded_m["pixel_maps_u8"].shape, (4, 16, 14, 14))
            self.assertEqual(loaded_m["pixel_maps"].shape, (4, 16, 14, 14))
            self.assertEqual(loaded_m["view_probs"].shape, (11,))
            ov = overlay_heatmap_rgb(loaded_f["frames_u8"][0], loaded_m["pixel_maps"][0, 0])
            self.assertEqual(ov.shape, (112, 112, 3))

    def test_sonoechobench_task_coverage_and_ordinal_mapping(self):
        # All 39 raw SonoEchoBench tasks (15 M + 15 B + 9 S) mapped cleanly
        self.assertEqual(len(SONOECHOBENCH_TASK_MAP), 39)
        self.assertEqual(len(PANECHO_ACTIVE_HEADS), 33)
        self.assertEqual(len(ECHOPRIME_ACTIVE_PHENOTYPES), 15)
        for tid, spec in SONOECHOBENCH_TASK_MAP.items():
            self.assertIn(spec["panecho"], PANECHO_ACTIVE_HEADS, msg=f"Missing PanEcho head for {tid}")
            if spec["echoprime"] is not None:
                self.assertIn(spec["echoprime"], ECHOPRIME_ACTIVE_PHENOTYPES, msg=f"Missing EchoPrime pheno for {tid}")

        # AVStenosis raw order [Mild|Moderate, None, Severe] -> ordinal [None, Mild|Moderate, Severe]
        ord_as = panecho_ordinal_probs(np.array([0.2, 0.7, 0.1]), "AVStenosis")
        np.testing.assert_allclose(ord_as, [0.7, 0.2, 0.1], atol=1e-6)
        ord_mr = panecho_ordinal_probs(np.array([0.3, 0.1, 0.6]), "MVRegurgitation")
        np.testing.assert_allclose(ord_mr, [0.6, 0.3, 0.1], atol=1e-6)

        self.assertEqual(parse_sonoechobench_target({"answer_value": 55.0}, "regression"), (55.0, None))
        self.assertEqual(parse_sonoechobench_target({"answer_label": "Yes"}, "binary"), (1.0, 1))
        self.assertEqual(parse_sonoechobench_target({"answer_label": "Moderate-to-Severe"}, "multiclass"), (2.0, 2))

        va = panecho_video_attribution([50.0, 60.0, 70.0], view_labels=["A4C", "Subcostal", "A2C"], relevant_views=("A4C", "A2C"))
        self.assertAlmostEqual(va["study_pred"], 60.0, places=6)
        # Dropping 70 leaves mean 55 -> LOVO shift = +5
        self.assertAlmostEqual(va["lovo_shifts"][2], 5.0, places=6)


if __name__ == "__main__":
    unittest.main()
