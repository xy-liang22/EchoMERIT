"""Comprehensive unit and end-to-end CUDA smoke tests for VERGE Layer 3+4 neural correction pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from verge.engine.train_nn import (
    build_arg_parser,
    calibrate_risk_gate_thresholds,
    read_jsonl,
    run_training,
)
from verge.metrics import (
    classification,
    classification_multiclass,
    net_flip_metrics,
    paired_bootstrap,
    paired_value_bootstrap,
    regression,
    risk_curve,
    selective,
)
from verge.models.dataset import (
    INPUT_MODES,
    INPUT_MODE_CHANNELS,
    HeatmapCorrectionDataset,
    TaskNormalizer,
    _parse_raw_prob_binary,
    _parse_raw_prob_multiclass,
    assert_patient_disjoint,
    collate_heatmap_batch,
    compute_task_prototypes,
    load_prototypes_npz,
    make_patient_group_folds,
    save_prototypes_npz,
)
from verge.models.neural import (
    BiomedBertPromptCache,
    CorrectionLoss,
    M0_OutputOnlyMLP,
    M1_PerTaskConvNeXt2DT,
    M1_PerTaskR2Plus1D,
    M2_UnifiedHMapCorrector,
    adapt_first_conv,
    build_model,
)


def _discover_local_pretrained_root() -> Path | None:
    """Locate RobUS/configured pretrained_root read-only if present on this host."""
    configured = os.environ.get('ECHOMERIT_PRETRAINED_ROOT')
    candidates = [Path(configured)] if configured else []
    for p in candidates:
        if (p / 'a2/panecho/v1.0/panecho.pt').is_file() and (p / 'resnet18-f37072fd.pth').is_file():
            return p
    return None


def _create_synthetic_heatmap_cache(root: Path, seed: int = 12345) -> Path:
    """Build a compact compressed heatmap cache strictly adhering to the Subagent A contract."""
    rng = np.random.default_rng(seed)
    cache_dir = root / 'heatmap_cache_v1'
    frames_dir = cache_dir / 'frames'
    maps_pe = cache_dir / 'maps/panecho'
    maps_ep = cache_dir / 'maps/echoprime'
    manifests_dir = cache_dir / 'manifests'
    for d in (frames_dir, maps_pe, maps_ep, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    pe_heads = np.array(['EF', 'LVIDd', 'MR_bin', 'TR_sev'])
    ep_heads = np.array(['EF'])

    splits_cfg = [
        ('train', [f'p_tr_{i}' for i in range(8)]),
        ('val', [f'p_va_{i}' for i in range(4)]),
        ('test', [f'p_te_{i}' for i in range(3)]),
    ]

    for split, patients in splits_cfg:
        rows = []
        for idx, pt in enumerate(patients):
            study_key = f'st_{split}_{idx}'
            n_clips = (idx % 3) + 1  # Variable video counts: 1, 2, or 3 clips per study
            clip_keys = []
            weights = []
            views = []

            # Distinct spatial/temporal signals so prototype diffs & shuffle controls are non-degenerate
            y_ef = float(45.0 + 18.0 * (idx % 3) + rng.normal(0.0, 2.0))
            raw_ef = float(y_ef + rng.normal(0.0, 4.0))
            y_lvidd = float(4.2 + 0.6 * (idx % 3) + rng.normal(0.0, 0.2))
            raw_lvidd = float(y_lvidd + rng.normal(0.0, 0.35))
            y_mr = int(idx % 2)
            raw_mr_p = float(np.clip(0.35 + 0.35 * y_mr + rng.normal(0.0, 0.12), 0.05, 0.95))
            y_tr = int(idx % 3)
            raw_tr_logits = np.array([0.2, 0.2, 0.2], dtype=np.float32)
            raw_tr_logits[y_tr] += 0.9
            raw_tr_logits += rng.normal(0.0, 0.3, size=3).astype(np.float32)
            raw_tr_p = np.exp(raw_tr_logits - raw_tr_logits.max())
            raw_tr_p = (raw_tr_p / raw_tr_p.sum()).astype(np.float32)

            for c_i in range(n_clips):
                ck = f'{study_key}_c{c_i}'
                clip_keys.append(ck)
                weights.append(float(n_clips - c_i))
                views.append(['A4C', 'PLAX', 'A2C'][c_i % 3])

                # Synthetic frames (16, 112, 112, 3) uint8 with patient/frame gradient
                base = rng.integers(20, 220, size=(16, 112, 112, 3), dtype=np.uint8)
                np.savez_compressed(
                    frames_dir / f'{ck}.npz',
                    frames_u8=base,
                    fps=np.float32(30.0),
                    start_frame=np.int32(0),
                    end_frame=np.int32(45),
                    duration_s=np.float32(1.5),
                    orig_hw=np.array([480, 640], dtype=np.int32),
                )

                # Synthetic PanEcho map (K=4)
                pm_pe = rng.integers(0, 256, size=(4, 16, 14, 14), dtype=np.uint8)
                # Inject localized spatial hotspot tied to patient idx so shuffle differs strongly
                cx = 2 + (idx * 3 + c_i) % 10
                cy = 2 + (idx * 5 + c_i) % 10
                pm_pe[:, :, max(0, cy - 2):min(14, cy + 2), max(0, cx - 2):min(14, cx + 2)] = 240
                scales_pe = np.array([[0.0, 1.0], [0.0, 0.8], [0.0, 1.2], [0.0, 0.9]], dtype=np.float16)
                fw_pe = rng.uniform(0.1, 1.0, size=(4, 16)).astype(np.float16)
                rp_pe = np.zeros((4, 3), dtype=np.float32)
                rl_pe = np.zeros((4, 3), dtype=np.float32)
                rp_pe[0, 0] = raw_ef + float(rng.normal(0.0, 1.0))
                rp_pe[1, 0] = raw_lvidd + float(rng.normal(0.0, 0.1))
                rp_pe[2, 0] = raw_mr_p
                rl_pe[2, 0] = float(np.log(raw_mr_p / (1.0 - raw_mr_p)))
                rp_pe[3, :] = raw_tr_p
                rl_pe[3, :] = raw_tr_logits
                vp = rng.dirichlet(np.ones(11)).astype(np.float16)

                np.savez_compressed(
                    maps_pe / f'{ck}.npz',
                    head_names=pe_heads,
                    pixel_maps_u8=pm_pe,
                    pixel_scales=scales_pe,
                    frame_weights=fw_pe,
                    raw_preds=rp_pe,
                    raw_logits=rl_pe,
                    clip_embed=rng.standard_normal(768).astype(np.float16),
                    view_probs=vp,
                )

                # Synthetic EchoPrime map (K=1, different clip_embed dim=512 to test cross-tool resilience)
                np.savez_compressed(
                    maps_ep / f'{ck}.npz',
                    head_names=ep_heads,
                    pixel_maps_u8=pm_pe[:1],
                    pixel_scales=scales_pe[:1],
                    frame_weights=fw_pe[:1],
                    raw_preds=rp_pe[:1],
                    raw_logits=rl_pe[:1],
                    clip_embed=rng.standard_normal(512).astype(np.float16),
                    view_probs=vp,
                )

            w_sum = sum(weights)
            w_norm = [w / w_sum for w in weights]
            gran = 'single' if n_clips == 1 else 'subset'

            rows.append({
                'sample_id': f'{study_key}_pe_ef',
                'track': 'synth',
                'split': split,
                'patient_key': pt,
                'study_key': study_key,
                'tool': 'panecho',
                'task_id': 'M_EF',
                'native_head': 'EF',
                'task_type': 'regression',
                'target_value': y_ef,
                'target_class': None,
                'clip_keys': clip_keys,
                'video_weights': w_norm,
                'view_labels': views,
                'study_raw_pred': raw_ef,
                'clip_raw_preds': [raw_ef] * n_clips,
                'gran_level': gran,
            })
            rows.append({
                'sample_id': f'{study_key}_ep_ef',
                'track': 'synth',
                'split': split,
                'patient_key': pt,
                'study_key': study_key,
                'tool': 'echoprime',
                'task_id': 'M_EF',
                'native_head': 'EF',
                'task_type': 'regression',
                'target_value': y_ef,
                'target_class': None,
                'clip_keys': clip_keys[:1],
                'video_weights': [1.0],
                'view_labels': views[:1],
                'study_raw_pred': raw_ef + 1.5,
                'clip_raw_preds': [raw_ef + 1.5],
                'gran_level': 'single',
            })
            rows.append({
                'sample_id': f'{study_key}_pe_mr',
                'track': 'synth',
                'split': split,
                'patient_key': pt,
                'study_key': study_key,
                'tool': 'panecho',
                'task_id': 'B_MR',
                'native_head': 'MR_bin',
                'task_type': 'binary',
                'target_value': None,
                'target_class': y_mr,
                'clip_keys': clip_keys,
                'video_weights': w_norm,
                'view_labels': views,
                'study_raw_pred': raw_mr_p,
                'clip_raw_preds': [raw_mr_p] * n_clips,
                'gran_level': gran,
            })
            rows.append({
                'sample_id': f'{study_key}_pe_tr',
                'track': 'synth',
                'split': split,
                'patient_key': pt,
                'study_key': study_key,
                'tool': 'panecho',
                'task_id': 'S_TR',
                'native_head': 'TR_sev',
                'task_type': 'multiclass',
                'target_value': None,
                'target_class': y_tr,
                'clip_keys': clip_keys,
                'video_weights': w_norm,
                'view_labels': views,
                'study_raw_pred': raw_tr_p.tolist(),
                'clip_raw_preds': [raw_tr_p.tolist()] * n_clips,
                'gran_level': gran,
            })

        with (manifests_dir / f'synth_{split}.jsonl').open('w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')

    return cache_dir


class MetricsExtensionsTest(unittest.TestCase):
    def test_legacy_metrics_backward_compatible(self):
        reg = regression([10.0, 20.0, 30.0], [11.0, 19.0, 30.0])
        self.assertAlmostEqual(reg['mae'], 2.0 / 3.0)
        c, r = risk_curve([9.0, 1.0, 5.0], [9.0, 1.0, 5.0])
        np.testing.assert_allclose(c, [1 / 3, 2 / 3, 1.0])
        np.testing.assert_allclose(r, [1.0, 3.0, 5.0])
        sel = selective([2.0, 4.0, 6.0], [1.0, 1.0, 1.0])
        self.assertAlmostEqual(sel['aurc'], 4.0)
        cls_m = classification([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        self.assertAlmostEqual(cls_m['auroc'], 1.0)
        pb = paired_bootstrap([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], ['p1', 'p2', 'p3', 'p4'], n=50)
        self.assertLess(pb['delta_aurc'], 0.0)

    def test_classification_multiclass_full_and_missing_class(self):
        y = [0, 1, 2, 0, 1, 2]
        probs = [
            [0.85, 0.10, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
            [0.70, 0.20, 0.10],
            [0.20, 0.60, 0.20],
            [0.10, 0.20, 0.70],
        ]
        m = classification_multiclass(y, probs)
        self.assertAlmostEqual(m['accuracy'], 1.0)
        self.assertAlmostEqual(m['macro_f1'], 1.0)
        self.assertAlmostEqual(m['macro_auroc'], 1.0)
        self.assertGreaterEqual(m['brier'], 0.0)
        self.assertGreaterEqual(m['ece_10_equal_width'], 0.0)

        # Only 2 of 3 classes present must not crash
        m_sub = classification_multiclass([0, 1, 0, 1], [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1]])
        self.assertAlmostEqual(m_sub['macro_auroc'], 1.0)
        m_one = classification_multiclass([0, 0], [[0.8, 0.1, 0.1], [0.6, 0.2, 0.2]])
        self.assertIsNone(m_one['macro_auroc'])

    def test_net_flip_metrics_binary_and_multiclass(self):
        y = [0, 0, 1, 1, 1]
        p_raw = [0.6, 0.2, 0.4, 0.8, 0.3]   # preds: 1(W), 0(R), 0(W), 1(R), 0(W) -> acc 2/5
        p_corr = [0.3, 0.7, 0.7, 0.9, 0.8]  # preds: 0(R), 1(W), 1(R), 1(R), 1(R) -> acc 4/5
        nf = net_flip_metrics(y, p_raw, p_corr, thresh=0.5)
        self.assertEqual(nf['helped_flips'], 3)
        self.assertEqual(nf['harmed_flips'], 1)
        self.assertEqual(nf['net_flips'], 2)
        self.assertAlmostEqual(nf['net_flip_rate'], 0.4)
        self.assertAlmostEqual(nf['net_flip_rate'], nf['delta_acc'])
        self.assertAlmostEqual(nf['flip_precision'], 0.75)

        # No flips -> flip_precision is None
        nf_zero = net_flip_metrics(y, p_raw, p_raw)
        self.assertEqual(nf_zero['n_flips'], 0)
        self.assertIsNone(nf_zero['flip_precision'])

        # Multiclass including neutral wrong->wrong flip
        y_mc = [0, 1, 2]
        pr_mc = [[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1]]  # 1(W), 1(R), 0(W)
        pc_mc = [[0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]  # 2(W neutral), 1(R), 2(R helped)
        nf_mc = net_flip_metrics(y_mc, pr_mc, pc_mc)
        self.assertEqual(nf_mc['helped_flips'], 1)
        self.assertEqual(nf_mc['harmed_flips'], 0)
        self.assertEqual(nf_mc['neutral_flips'], 1)
        self.assertEqual(nf_mc['net_flips'], 1)

    def test_paired_value_bootstrap_all_task_types_and_json_clean(self):
        pts = [f'p{i}' for i in range(10)]
        y_reg = np.linspace(40.0, 70.0, 10)
        raw_reg = y_reg + 5.0
        corr_reg = y_reg + 2.0
        pb_reg = paired_value_bootstrap(y_reg, raw_reg, corr_reg, pts, seed=7, n=100, task_type='regression')
        self.assertAlmostEqual(pb_reg['delta_mae'], 3.0)
        self.assertAlmostEqual(pb_reg['delta_rmse'], 3.0)
        self.assertAlmostEqual(pb_reg['harm_rate'], 0.0)
        self.assertGreater(pb_reg['delta_mae_ci95'][0], 0.0)

        pb_same = paired_value_bootstrap(y_reg, raw_reg, raw_reg, pts, seed=7, n=100, task_type='regression')
        self.assertEqual(pb_same['delta_mae_ci95'], [0.0, 0.0])

        y_bin = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        p_raw_b = np.array([0.6, 0.4, 0.3, 0.55, 0.2, 0.4, 0.6, 0.7, 0.45, 0.8])
        p_corr_b = np.array([0.2, 0.2, 0.1, 0.3, 0.1, 0.8, 0.85, 0.9, 0.75, 0.95])
        pb_bin = paired_value_bootstrap(y_bin, p_raw_b, p_corr_b, pts, seed=7, n=100, task_type='binary')
        self.assertGreater(pb_bin['delta_auroc'], 0.0)
        self.assertGreater(pb_bin['delta_f1'], 0.0)
        self.assertGreater(pb_bin['delta_ece'], 0.0)
        self.assertGreater(pb_bin['net_flip_rate'], 0.0)

        y_mc = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        p_raw_m = np.full((10, 3), 1.0 / 3.0)
        p_corr_m = np.eye(3)[y_mc] * 0.8 + 0.2 / 3.0
        pb_mc = paired_value_bootstrap(y_mc, p_raw_m, p_corr_m, pts, seed=7, n=60, task_type='multiclass')
        self.assertGreater(pb_mc['delta_macro_f1'], 0.0)
        self.assertGreater(pb_mc['delta_brier'], 0.0)

        # Must serialize cleanly with allow_nan=False
        json.dumps({'reg': pb_reg, 'bin': pb_bin, 'mc': pb_mc}, allow_nan=False)


class DatasetAndContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmp.name)
        cls.cache_dir = _create_synthetic_heatmap_cache(cls.tmp_root)
        cls.train_rows = read_jsonl(cls.cache_dir / 'manifests/synth_train.jsonl')
        cls.val_rows = read_jsonl(cls.cache_dir / 'manifests/synth_val.jsonl')

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_patient_disjoint_validator_and_folds(self):
        assert_patient_disjoint(self.train_rows, self.val_rows)
        leaked = list(self.val_rows) + [self.train_rows[0]]
        with self.assertRaisesRegex(AssertionError, 'Patient leakage'):
            assert_patient_disjoint(self.train_rows, leaked)
        with self.assertRaisesRegex(AssertionError, 'Missing patient_key'):
            assert_patient_disjoint([{'patient_key': ''}], self.val_rows)

        folds = make_patient_group_folds(self.train_rows, n_folds=4, seed=42)
        self.assertEqual(len(folds), 4)
        covered_ids = set()
        for f_tr, f_va in folds:
            assert_patient_disjoint(f_tr, f_va)
            covered_ids.update(r['sample_id'] for r in f_va)
        self.assertEqual(covered_ids, {r['sample_id'] for r in self.train_rows})

    def test_normalizer_and_prototypes_roundtrip(self):
        norm = TaskNormalizer.fit(self.train_rows)
        m, s = norm.get('panecho', 'EF')
        self.assertGreater(s, 0.0)
        z = norm.normalize('panecho', 'EF', m + 2.0 * s)
        self.assertAlmostEqual(z, 2.0, places=5)
        self.assertAlmostEqual(norm.denormalize_value('panecho', 'EF', z), m + 2.0 * s, places=5)
        norm2 = TaskNormalizer.from_dict(norm.to_dict())
        self.assertEqual(norm2.get('panecho', 'EF'), (m, s))

        protos = compute_task_prototypes(self.train_rows, self.cache_dir)
        self.assertIn(('panecho', 'EF'), protos)
        self.assertEqual(protos[('panecho', 'EF')]['mean_pixel_map'].shape, (16, 14, 14))
        self.assertEqual(protos[('panecho', 'EF')]['std_pixel_map'].shape, (14, 14))
        self.assertEqual(protos[('panecho', 'EF')]['mean_frame_weights'].shape, (16,))

        npz_path = self.tmp_root / 'proto_panecho.npz'
        save_prototypes_npz(npz_path, protos, tool='panecho')
        loaded = load_prototypes_npz(npz_path, tool='panecho')
        self.assertIn(('panecho', 'EF'), loaded)
        np.testing.assert_allclose(
            loaded[('panecho', 'EF')]['spatial_mean_pixel_map'],
            protos[('panecho', 'EF')]['spatial_mean_pixel_map'],
            atol=1e-2,
        )

    def test_all_input_modes_and_collate_variable_videos(self):
        norm = TaskNormalizer.fit(self.train_rows)
        protos = compute_task_prototypes(self.train_rows, self.cache_dir)

        samples_by_mode = {}
        for mode in INPUT_MODES:
            ds = HeatmapCorrectionDataset(
                self.train_rows,
                self.cache_dir,
                input_mode=mode,
                normalizer=norm,
                prototypes=protos,
                is_train=False,
                seed=99,
            )
            # Pick samples with V=1, V=2, V=3 clips
            items = [ds[0], ds[4], ds[8]]
            batch = collate_heatmap_batch(items)
            c_exp = INPUT_MODE_CHANNELS[mode]
            self.assertEqual(batch['video_tensor'].shape, (3, 3, c_exp, 16, 112, 112))
            self.assertEqual(batch['video_mask'].shape, (3, 3))
            self.assertEqual(batch['video_mask'].sum(dim=1).tolist(), [1, 2, 3])
            self.assertTrue(torch.isfinite(batch['video_tensor']).all())
            # Padded slots must be exact zeros
            self.assertEqual(float(batch['video_tensor'][0, 1:].abs().sum().item()), 0.0)
            samples_by_mode[mode] = items[0]

        # I0_zero_heatmap must zero channels [3:] and frame_weights/frame_proto_diff
        z_item = samples_by_mode['I0_zero_heatmap']
        self.assertEqual(float(z_item['video_tensor'][:, 3:].abs().sum().item()), 0.0)
        self.assertEqual(float(z_item['frame_weights'].abs().sum().item()), 0.0)
        self.assertEqual(float(z_item['frame_proto_diff'].abs().sum().item()), 0.0)

        # I0_shuf_heatmap keeps exact RGB channels [:3] identical to I4_proto_diff while replacing heatmap channels [3:]
        i4 = samples_by_mode['I4_proto_diff']
        sh = samples_by_mode['I0_shuf_heatmap']
        torch.testing.assert_close(i4['video_tensor'][:, :3], sh['video_tensor'][:, :3])
        self.assertGreater(float((i4['video_tensor'][:, 3:] - sh['video_tensor'][:, 3:]).abs().mean().item()), 1e-3)

        # I2_overlay modifies RGB relative to I0_no_heatmap
        i0 = samples_by_mode['I0_no_heatmap']
        i2 = samples_by_mode['I2_overlay']
        self.assertGreater(float((i0['video_tensor'] - i2['video_tensor']).abs().mean().item()), 1e-2)

    def test_train_augmentation_preserves_heatmap_values(self):
        norm = TaskNormalizer.fit(self.train_rows)
        protos = compute_task_prototypes(self.train_rows, self.cache_dir)
        ds_eval = HeatmapCorrectionDataset(
            self.train_rows, self.cache_dir, input_mode='I3_decoupled', normalizer=norm, prototypes=protos, is_train=False
        )
        ds_train = HeatmapCorrectionDataset(
            self.train_rows, self.cache_dir, input_mode='I3_decoupled', normalizer=norm, prototypes=protos,
            is_train=True, video_dropout_p=0.0,
        )
        ev = ds_eval[0]
        tr = ds_train[0]
        # Cyclic roll preserves spatial-temporal mean of pixel_hmap (ch 3) even though RGB (ch 0..2) is jittered
        self.assertAlmostEqual(
            float(ev['video_tensor'][0, 3].mean().item()),
            float(tr['video_tensor'][0, 3].mean().item()),
            places=5,
        )

    def test_subagent_a_manifest_multiclass_and_continuous_backed_heads(self):
        # PanEcho MVRegurgitation native order is [Mild, ModSev, None] -> ordinal [None, Mild, ModSev]
        p_mr = _parse_raw_prob_multiclass(
            0.70,  # scalar 1 - p_normal stored by cache.py
            tool='panecho',
            native_head='MVRegurgitation',
            clip_raw_preds_3=[np.array([0.20, 0.50, 0.30], dtype=np.float32)],
            video_weights=np.array([1.0], dtype=np.float32),
        )
        np.testing.assert_allclose(p_mr, [0.30, 0.20, 0.50], atol=1e-4)

        # PanEcho AVStenosis native order is [MildMod, None, Severe] -> ordinal [None, MildMod, Severe]
        p_as = _parse_raw_prob_multiclass(
            0.40,
            tool='panecho',
            native_head='AVStenosis',
            clip_raw_preds_3=[np.array([0.30, 0.60, 0.10], dtype=np.float32)],
            video_weights=np.array([1.0], dtype=np.float32),
        )
        np.testing.assert_allclose(p_as, [0.60, 0.30, 0.10], atol=1e-4)

        # Continuous-backed B_PHTN (RVSP mmHg) and B_AOROOT_DIL (AORoot cm) must NOT saturate at 0.99999
        p_rvsp_lo = _parse_raw_prob_binary(25.0, native_head='RVSP')
        p_rvsp_hi = _parse_raw_prob_binary(50.0, native_head='RVSP')
        self.assertLess(p_rvsp_lo, 0.35)
        self.assertGreater(p_rvsp_hi, 0.80)
        self.assertLess(p_rvsp_hi, 0.99)

        p_ao_lo = _parse_raw_prob_binary(3.2, native_head='AORoot')
        p_ao_hi = _parse_raw_prob_binary(4.4, native_head='AORoot')
        self.assertLess(p_ao_lo, 0.30)
        self.assertGreater(p_ao_hi, 0.75)

        # Continuous-backed S_PHTN (RVSP mmHg) gives monotone ordinal 3-class probs
        p_sphtn_norm = _parse_raw_prob_multiclass(22.0, tool='panecho', native_head='RVSP')
        p_sphtn_sev = _parse_raw_prob_multiclass(65.0, tool='panecho', native_head='RVSP')
        self.assertEqual(int(np.argmax(p_sphtn_norm)), 0)
        self.assertEqual(int(np.argmax(p_sphtn_sev)), 2)

    def test_frame_sampling_modes_shapes_and_m2_forward(self):
        from verge.models.dataset import FRAME_SAMPLING_MODES
        norm = TaskNormalizer.fit(self.train_rows)
        protos = compute_task_prototypes(self.train_rows, self.cache_dir)
        expected_t = {
            'all_16': 16,
            'uniform_8': 8,
            'uniform_4': 4,
            'topk_attn_8': 8,
            'topk_attn_4': 4,
            'top4_bot2': 6,
            'peak_1': 1,
            'temporal_pool_1': 1,
        }
        pc = BiomedBertPromptCache(pretrained_root=None)
        model = build_model(
            'm2_unified',
            in_channels=INPUT_MODE_CHANNELS['I4_proto_diff'],
            init_mode='scratch',
            allow_missing_weights=True,
        )
        model.eval()
        for fs in FRAME_SAMPLING_MODES:
            ds = HeatmapCorrectionDataset(
                self.train_rows,
                self.cache_dir,
                input_mode='I4_proto_diff',
                frame_sampling=fs,
                normalizer=norm,
                prototypes=protos,
                is_train=False,
            )
            batch = collate_heatmap_batch([ds[0], ds[2]])
            self.assertEqual(batch['video_tensor'].shape[3], expected_t[fs], f'Bad T for {fs}')
            self.assertEqual(batch['frame_weights'].shape[2], expected_t[fs])
            emb = pc.encode_batch(batch['prompt_text'], device=torch.device('cpu'))
            with torch.no_grad():
                out = model(batch, task_cond_embed=emb)
            self.assertTrue(torch.isfinite(out['pred_reg_z']).all())

        # Also verify I5_proto_phase_seg (10ch) fallback & forward cleanly
        ds5 = HeatmapCorrectionDataset(
            self.train_rows,
            self.cache_dir,
            input_mode='I5_proto_phase_seg',
            normalizer=norm,
            prototypes=protos,
            is_train=False,
        )
        b5 = collate_heatmap_batch([ds5[0], ds5[2]])
        self.assertEqual(b5['video_tensor'].shape[2], 10)
        self.assertEqual(b5['video_tensor'].shape[3], 16)
        m5 = build_model(
            'm2_unified',
            in_channels=INPUT_MODE_CHANNELS['I5_proto_phase_seg'],
            init_mode='scratch',
            allow_missing_weights=True,
        ).eval()
        with torch.no_grad():
            o5 = m5(b5, task_cond_embed=pc.encode_batch(b5['prompt_text'], device=torch.device('cpu')))
        self.assertTrue(torch.isfinite(o5['pred_reg_z']).all())


class NeuralModelsAndOfflineInitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmp.name)
        cls.cache_dir = _create_synthetic_heatmap_cache(cls.tmp_root)
        cls.train_rows = read_jsonl(cls.cache_dir / 'manifests/synth_train.jsonl')
        cls.norm = TaskNormalizer.fit(cls.train_rows)
        cls.protos = compute_task_prototypes(cls.train_rows, cls.cache_dir)
        cls.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cls.pretrained_root = _discover_local_pretrained_root()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _sample_batch(self, input_mode: str = 'I4_proto_diff') -> dict:
        ds = HeatmapCorrectionDataset(
            self.train_rows,
            self.cache_dir,
            input_mode=input_mode,
            normalizer=self.norm,
            prototypes=self.protos,
            is_train=False,
        )
        # Include regression, binary, multiclass & variable V (1 and 2) in one mixed batch
        batch = collate_heatmap_batch([ds[0], ds[2], ds[3], ds[4]])
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    def test_adapt_first_conv_preserves_rgb_weights(self):
        c2 = torch.nn.Conv2d(3, 16, kernel_size=4, stride=4)
        orig2 = c2.weight.detach().clone()
        c2_new = adapt_first_conv(c2, 8)
        self.assertEqual(c2_new.in_channels, 8)
        torch.testing.assert_close(c2_new.weight[:, :3], orig2)

        c3 = torch.nn.Conv3d(3, 12, kernel_size=(1, 7, 7), stride=(1, 2, 2), bias=False)
        orig3 = c3.weight.detach().clone()
        c3_new = adapt_first_conv(c3, 6)
        self.assertEqual(c3_new.in_channels, 6)
        torch.testing.assert_close(c3_new.weight[:, :3], orig3)

    def test_m0_ignores_visual_and_heatmap_inputs_and_starts_at_noop(self):
        batch = self._sample_batch('I4_proto_diff')
        pc = BiomedBertPromptCache(pretrained_root=None)
        emb = pc.encode_batch(batch['prompt_text'], device=self.device)
        m0 = M0_OutputOnlyMLP().to(self.device).eval()

        with torch.no_grad():
            out1 = m0(batch, task_cond_embed=emb)
            # Zero-initialized residual projections -> exact no_op at init!
            self.assertLess(float(out1['delta_reg_z'].abs().max().item()), 1e-6)
            self.assertLess(float(out1['delta_logit_bin'].abs().max().item()), 1e-6)
            self.assertLess(float(out1['delta_logit_mc'].abs().max().item()), 1e-6)

            batch_pert = dict(batch)
            batch_pert['video_tensor'] = torch.randn_like(batch['video_tensor']) * 100.0
            batch_pert['frame_weights'] = torch.randn_like(batch['frame_weights']) * 50.0
            batch_pert['frame_proto_diff'] = torch.randn_like(batch['frame_proto_diff']) * 50.0
            batch_pert['pixel_scale_stats'] = torch.randn_like(batch['pixel_scale_stats']) * 50.0
            out2 = m0(batch_pert, task_cond_embed=emb)
            torch.testing.assert_close(out1['pred_reg_z'], out2['pred_reg_z'])
            torch.testing.assert_close(out1['corr_logit_bin'], out2['corr_logit_bin'])
            torch.testing.assert_close(out1['corr_logits_mc'], out2['corr_logits_mc'])

    def test_all_models_forward_backward_with_pairwise_loss(self):
        criterion = CorrectionLoss(pairwise_weight=0.25)
        pc = BiomedBertPromptCache(pretrained_root=None)
        for model_name, mode in [
            ('m0_mlp', 'I0_no_heatmap'),
            ('m1_convnext', 'I3_decoupled'),
            ('m1_r2plus1d', 'I3_decoupled'),
            ('m2_unified', 'I1_heatmap_only'),
            ('m2_unified', 'I2_overlay'),
            ('m2_unified', 'I4_proto_diff'),
        ]:
            batch = self._sample_batch(mode)
            emb = pc.encode_batch(batch['prompt_text'], device=self.device)
            model = build_model(
                model_name,
                in_channels=INPUT_MODE_CHANNELS[mode],
                init_mode='scratch',
                allow_missing_weights=True,
            ).to(self.device)
            out = model(batch, task_cond_embed=emb)
            loss, stats = criterion(out, batch)
            self.assertTrue(torch.isfinite(loss), f'Nonfinite loss for {model_name}/{mode}')
            loss.backward()
            grad_norm = sum(
                float(p.grad.detach().abs().sum().item())
                for p in model.parameters()
                if p.grad is not None
            )
            self.assertGreater(grad_norm, 0.0, f'Zero gradients for {model_name}/{mode}')
            self.assertIn('loss_total', stats)

    def test_real_offline_weights_biomedbert_and_all_four_inits(self):
        if self.pretrained_root is None:
            self.skipTest('Local RobUS pretrained_root not mounted on this host')

        # Verify local BiomedBERT offline loading
        pc = BiomedBertPromptCache(pretrained_root=self.pretrained_root)
        batch = self._sample_batch('I4_proto_diff')
        emb = pc.encode_batch(batch['prompt_text'], device=self.device)
        self.assertEqual(pc.encoder_type, 'biomedbert_local')
        self.assertEqual(tuple(emb.shape), (4, 768))
        self.assertTrue(torch.isfinite(emb).all())

        # Verify all 4 offline inits for M2_UnifiedHMapCorrector with allow_missing_weights=False
        criterion = CorrectionLoss(pairwise_weight=0.2)
        for init_mode in ('scratch', 'imagenet', 'tinyusfm', 'panecho'):
            model = M2_UnifiedHMapCorrector(
                in_channels=INPUT_MODE_CHANNELS['I4_proto_diff'],
                init_mode=init_mode,
                pretrained_root=self.pretrained_root,
                allow_missing_weights=False,
            ).to(self.device)
            if self.device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = model(batch, task_cond_embed=emb)
                    loss, _ = criterion(out, batch)
            else:
                out = model(batch, task_cond_embed=emb)
                loss, _ = criterion(out, batch)
            self.assertTrue(torch.isfinite(loss), f'Nonfinite loss for init={init_mode}')
            loss.backward()

        # Verify M1_PerTaskR2Plus1D offline weights
        r2 = M1_PerTaskR2Plus1D(
            in_channels=INPUT_MODE_CHANNELS['I3_decoupled'],
            init_mode='panecho',
            pretrained_root=self.pretrained_root,
            allow_missing_weights=False,
        ).to(self.device)
        self.assertIn('r2plus1d', r2.init_source)
        b3 = self._sample_batch('I3_decoupled')
        out_r2 = r2(b3)
        self.assertTrue(torch.isfinite(out_r2['pred_reg_z']).all())


class EndToEndSmokeTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmp.name)
        cls.cache_dir = _create_synthetic_heatmap_cache(cls.tmp_root)
        cls.pretrained_root = _discover_local_pretrained_root()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_cli(self, cli_args: list[str]) -> dict:
        parser = build_arg_parser()
        args = parser.parse_args(cli_args)
        return run_training(args)

    def test_smoke_2epoch_cv_m0_m1_m2_and_hook_cache_schema(self):
        required_hook_keys = {
            'sample_id', 'track', 'split', 'fold', 'patient_key', 'study_key', 'clip_key',
            'tool', 'source_model', 'model', 'corrector_model', 'model_version',
            'task_id', 'task', 'native_head', 'task_type', 'gran_level',
            'clip_keys', 'raw_pred', 'corrected_pred', 'delta', 'corrected_value',
            'delta_y', 'predicted_error', 'corrected_probs', 'predicted_class',
            'uncertainty', 'error_risk', 'gated_corrected_pred', 'risk_gate_tau',
            'risk_gate_applied', 'input_mode', 'init', 'backbone', 'video_attn',
        }

        # 1. M0 2-fold CV (verifies OOF + Val ensemble + test_evaluations == 0)
        out_m0 = self.tmp_root / 'run_m0_cv'
        s_m0 = self._run_cli([
            '--cache-dir', str(self.cache_dir),
            '--out', str(out_m0),
            '--model', 'm0_mlp',
            '--input-mode', 'I0_no_heatmap',
            '--init', 'scratch',
            '--cv-folds', '2',
            '--fold', 'all',
            '--epochs', '2',
            '--batch-size', '8',
            '--num-workers', '0',
            '--bootstrap-n', '30',
        ])
        self.assertEqual(s_m0['test_evaluations'], 0)
        self.assertFalse((out_m0 / 'predictions_test.jsonl').exists())
        self.assertTrue((out_m0 / 'checkpoint.pt').is_file())
        self.assertTrue((out_m0 / 'metrics.json').is_file())
        oof_rows = read_jsonl(out_m0 / 'predictions_oof_train.jsonl')
        val_rows = read_jsonl(out_m0 / 'predictions_val.jsonl')
        self.assertEqual(len(oof_rows), 32)  # 8 train patients * 4 tasks
        self.assertEqual(len(val_rows), 16)  # 4 val patients * 4 tasks
        for row in oof_rows + val_rows:
            self.assertTrue(required_hook_keys.issubset(row.keys()))

        # Verify zero-friction compatibility with VergeCorrectionHook cache ingestion
        try:
            from verge.harness.hook import VergeCorrectionHook, export_actor_safe_cache
        except ImportError:
            VergeCorrectionHook = None
        if VergeCorrectionHook is not None:
            safe_cache = out_m0 / 'actor_safe_cache.jsonl'
            n_exp = export_actor_safe_cache([out_m0 / 'predictions_oof_train.jsonl', out_m0 / 'predictions_val.jsonl'], safe_cache)
            self.assertEqual(n_exp, len(oof_rows) + len(val_rows))
            hook = VergeCorrectionHook(cache_path=safe_cache, strict_gt_free_cache=True)
            self.assertGreater(hook.cache_size, 0)
            sample_val = next(r for r in val_rows if r['native_head'] == 'EF' and r['source_model'] == 'panecho')
            ev = {
                'source_model': 'panecho',
                'native_head': 'EF',
                'concept': 'EF',
                'value': float(sample_val['raw_pred']),
                'provenance': {'study_id': sample_val['study_key']},
            }
            dec = hook.assess_and_correct(ev, {}, 'What is the ejection fraction?')
            self.assertEqual(hook.stats['cache_hits'], 1)
            self.assertIn(dec.action, ('no_op', 'adjust_value', 'flag_uncertain', 'recommend_crosscheck'))

        # 2. M1 ConvNeXt 2D+T & M1 R(2+1)D 2-epoch smoke runs
        for m1_name in ('m1_convnext', 'm1_r2plus1d'):
            out_m1 = self.tmp_root / f'run_{m1_name}'
            s_m1 = self._run_cli([
                '--cache-dir', str(self.cache_dir),
                '--out', str(out_m1),
                '--tool', 'panecho',
                '--task-id', 'M_EF',
                '--model', m1_name,
                '--input-mode', 'I3_decoupled',
                '--init', 'scratch',
                '--cv-folds', '0',
                '--epochs', '2',
                '--batch-size', '4',
                '--num-workers', '0',
                '--bootstrap-n', '20',
            ])
            self.assertEqual(s_m1['test_evaluations'], 0)
            self.assertTrue((out_m1 / 'checkpoint.pt').is_file())
            self.assertEqual(s_m1['val']['aggregate']['regression']['tasks'], 1)

        # 3. M2 Unified across ALL input modes I0-I4 (2-epoch smoke)
        for mode in INPUT_MODES:
            out_mode = self.tmp_root / f'run_m2_{mode}'
            s_mode = self._run_cli([
                '--cache-dir', str(self.cache_dir),
                '--out', str(out_mode),
                '--model', 'm2_unified',
                '--input-mode', mode,
                '--init', 'scratch',
                '--cv-folds', '0',
                '--epochs', '2',
                '--batch-size', '8',
                '--pairwise-weight', '0.2' if mode == 'I4_proto_diff' else '0.0',
                '--num-workers', '0',
                '--bootstrap-n', '20',
            ])
            self.assertEqual(s_mode['config']['input_mode'], mode)
            self.assertEqual(s_mode['test_evaluations'], 0)
            self.assertIsNotNone(s_mode['val'])

        # 4. M2 Unified across ALL 4 offline initializations (uses real RobUS weights when mounted!)
        pre_args = (
            ['--pretrained-root', str(self.pretrained_root)]
            if self.pretrained_root is not None
            else ['--allow-missing-weights']
        )
        for init_mode in ('scratch', 'imagenet', 'tinyusfm', 'panecho'):
            out_init = self.tmp_root / f'run_m2_init_{init_mode}'
            s_init = self._run_cli([
                '--cache-dir', str(self.cache_dir),
                '--out', str(out_init),
                '--model', 'm2_unified',
                '--input-mode', 'I4_proto_diff',
                '--init', init_mode,
                '--cv-folds', '0',
                '--epochs', '2',
                '--batch-size', '8',
                '--num-workers', '0',
                '--bootstrap-n', '20',
                *pre_args,
            ])
            self.assertEqual(s_init['config']['init'], init_mode)
            if self.pretrained_root is not None:
                self.assertEqual(s_init['config']['prompt_encoder'], 'biomedbert_local')
                if init_mode != 'scratch':
                    self.assertNotIn('fallback', s_init['config']['init_source'])

    def test_parallel_fold_execution_merge_and_explicit_eval_test(self):
        f0_dir = self.tmp_root / 'par_fold_0'
        f1_dir = self.tmp_root / 'par_fold_1'
        merged_dir = self.tmp_root / 'par_merged'

        for fi, fdir in [(0, f0_dir), (1, f1_dir)]:
            s = self._run_cli([
                '--cache-dir', str(self.cache_dir),
                '--out', str(fdir),
                '--model', 'm0_mlp',
                '--input-mode', 'I0_no_heatmap',
                '--init', 'scratch',
                '--cv-folds', '2',
                '--fold', str(fi),
                '--epochs', '2',
                '--batch-size', '8',
                '--num-workers', '0',
                '--bootstrap-n', '20',
                '--eval-test',
            ])
            self.assertEqual(s['config']['folds_executed'], [fi])
            self.assertGreater(s['test_evaluations'], 0)
            self.assertTrue((fdir / 'predictions_test.jsonl').is_file())

        merged = self._run_cli([
            '--out', str(merged_dir),
            '--merge-fold-dirs', f'{f0_dir},{f1_dir}',
            '--bootstrap-n', '20',
            '--eval-test',
        ])
        self.assertEqual(merged['mode'], 'merged_cv_folds')
        self.assertEqual(merged['n_folds'], 2)
        self.assertGreater(merged['test_evaluations'], 0)
        oof_m = read_jsonl(merged_dir / 'predictions_oof_train.jsonl')
        val_m = read_jsonl(merged_dir / 'predictions_val.jsonl')
        test_m = read_jsonl(merged_dir / 'predictions_test.jsonl')
        self.assertEqual(len(oof_m), 32)
        self.assertEqual(len(val_m), 16)
        self.assertEqual(len(test_m), 12)
        # Ensure risk-gate calibration ran cleanly
        taus = calibrate_risk_gate_thresholds(oof_m)
        self.assertIn('binary', taus)
        self.assertIn('multiclass', taus)


if __name__ == '__main__':
    unittest.main()
