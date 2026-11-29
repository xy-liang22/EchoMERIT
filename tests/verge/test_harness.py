"""Unit & Integration Tests for Layer 5 (SonoHarness v2 Hook + 66-Task Replay) and Layer 3/4 (VLM/Video-LLM)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from verge.engine.train_vlm import hydrate_sample, load_prototypes, run_vlm_pipeline
from verge.harness.hook import (
    FORBIDDEN_KEYS,
    ToolCorrectionHook,
    VergeCorrectionHook,
    VergeCorrectionPolicy,
    assert_gt_free_payload,
    export_actor_safe_cache,
)
from verge.harness.replay import (
    ALL_66_TASK_IDS,
    VerificationHarnessV2,
    evaluate_formula,
    evaluate_guideline,
    run_replay,
)
from verge.models.vlm import (
    build_vlm_prompt,
    format_target_json,
    parse_vlm_output,
    probe_vlm_compatibility,
    render_multi_frame_video,
    render_overlay_grid,
    render_proto_diff_pair,
    render_visual_prompt,
)


def _make_evidence(
    *,
    eid: str = "e1",
    concept: str = "EF",
    native_head: str | None = "EF",
    value=55.0,
    unit: str | None = "%",
    source_model: str = "panecho",
    study_id: str | None = "study_001",
    extra_prov: dict | None = None,
) -> dict:
    prov = {"study_id": study_id}
    if extra_prov:
        prov.update(extra_prov)
    return {
        "evidence_id": eid,
        "concept": concept,
        "native_head": native_head,
        "value": value,
        "unit": unit,
        "method": "model_estimate",
        "source_model": source_model,
        "parents": [],
        "provenance": prov,
    }


class TestVergeCorrectionHook(unittest.TestCase):
    def test_protocol_and_gt_isolation(self):
        hook = VergeCorrectionHook(name="verge_test")
        self.assertIsInstance(hook, ToolCorrectionHook)
        for bad_key in sorted(FORBIDDEN_KEYS) + ["nested_ground_truth_val"]:
            ev = _make_evidence()
            ev["provenance"][bad_key] = 42.0
            with self.assertRaises(ValueError):
                hook.assess_and_correct(ev, {"e1": ev}, "What is the LVEF?")

    def test_export_actor_safe_cache_strips_gt(self):
        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "oof_raw.jsonl"
            safe_p = Path(td) / "oof_safe.jsonl"
            raw_p.write_text(
                json.dumps({
                    "study_key": "s1",
                    "model": "panecho",
                    "native_head": "EF",
                    "predicted_error": 4.2,
                    "corrected_value": 50.8,
                    "error_risk": 0.30,
                    "y_true": 50.0,
                    "ground_truth": 50.0,
                    "reason": "apical focus shifted",
                }) + "\n",
                encoding="utf-8",
            )
            n = export_actor_safe_cache(raw_p, safe_p)
            self.assertEqual(n, 1)
            row = json.loads(safe_p.read_text(encoding="utf-8").strip())
            assert_gt_free_payload(row)
            self.assertNotIn("y_true", row)
            self.assertNotIn("ground_truth", row)
            self.assertEqual(row["corrected_value"], 50.8)

    def test_unsupported_u_tasks_always_no_op(self):
        hook = VergeCorrectionHook(
            cache_records=[{
                "study_key": "study_001",
                "model": "panecho",
                "native_head": "EF",
                "predicted_error": 12.0,
                "corrected_value": 43.0,
                "error_risk": 0.25,
                "reason": "should never fire on U_*",
            }]
        )
        ev = _make_evidence(value=55.0)
        u_questions = [
            "Is there an atrial septal defect (ASD) seen by color Doppler?",
            "Is mitral valve prolapse (MVP) present on this echocardiogram?",
            "What is the severity of pulmonic valve regurgitation?",
            "Are there any intracardiac masses or thrombi in the LV?",
            "Is there evidence of an aortic arch coarctation?",
            "Is there a paravalvular leak in the aortic prosthesis?",
        ]
        for q in u_questions:
            dec = hook.assess_and_correct(ev, {"e1": ev}, q)
            self.assertEqual(dec.action, "no_op", f"Failed U_* no_op safety on: {q}")
        self.assertEqual(hook.stats["unsupported_no_op"], len(u_questions))

    def test_fast_cache_lookup_latency_and_live_mode(self):
        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "oof.jsonl"
            lines = [
                json.dumps({
                    "study_key": f"study_{i:04d}",
                    "model": "panecho",
                    "native_head": "EF",
                    "predicted_error": 3.5,
                    "corrected_value": 51.5,
                    "error_risk": 0.25,
                    "proto_diff_score": 0.41,
                    "reason": "pixel focus shifted from LV apex",
                })
                for i in range(500)
            ]
            cache_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            hook = VergeCorrectionHook(cache_path=cache_p)
            self.assertEqual(hook.cache_size, 500)

            ev = _make_evidence(study_id="study_0250", value=55.0)
            t0 = time.perf_counter()
            for _ in range(1000):
                dec = hook.assess_and_correct(ev, {"e1": ev}, "What is the LVEF?")
            ms_per_call = (time.perf_counter() - t0) * 1000.0 / 1000.0
            self.assertLess(ms_per_call, 0.15, f"Cache lookup too slow: {ms_per_call:.4f} ms")
            self.assertEqual(dec.action, "adjust_value")
            self.assertAlmostEqual(dec.corrected_value, 51.5, places=3)
            self.assertIn("proto_diff=+0.41", dec.reason)

        # Live neural callback fallback on unseen study
        live_hook = VergeCorrectionHook(
            live_predictor=lambda ev, st, q: {
                "predicted_error": -2.5,
                "corrected_value": float(ev["value"]) + 2.5,
                "error_risk": 0.20,
                "reason": "live neural corrector",
            }
        )
        ev_unseen = _make_evidence(study_id="unseen_999", value=48.0)
        dec_live = live_hook.assess_and_correct(ev_unseen, {"e1": ev_unseen}, "What is the LVEF?")
        self.assertEqual(dec_live.action, "adjust_value")
        self.assertAlmostEqual(dec_live.corrected_value, 50.5, places=3)
        self.assertEqual(live_hook.stats["live_hits"], 1)

    def test_regression_binary_multiclass_spatial_policies(self):
        pol = VergeCorrectionPolicy(
            abstain_threshold=0.75,
            flip_risk_threshold=0.55,
            flip_margin=0.10,
            multiclass_flip_confidence=0.60,
            spatial_entropy_threshold=0.65,
        )
        records = [
            # Regression high risk -> recommend_crosscheck (or flag_uncertain if partner acquired)
            {"study_key": "s1", "model": "panecho", "native_head": "EF", "predicted_error": 9.0, "corrected_value": 46.0, "error_risk": 0.85, "reason": "off-axis view"},
            # Regression tiny delta -> no_op
            {"study_key": "s1", "model": "panecho", "native_head": "LVIDd", "predicted_error": 0.01, "corrected_value": 4.99, "error_risk": 0.10},
            # Binary safe flip (risk >= 0.55 & |0.72 - 0.5| >= 0.10)
            {"study_key": "s1", "model": "panecho", "native_head": "LVWallThickness-increased-any", "corrected_value": 0.72, "error_risk": 0.65, "reason": "septal focus recovered"},
            # Binary marginal flip withheld (|0.54 - 0.5| < 0.10)
            {"study_key": "s1", "model": "panecho", "native_head": "RVSystolicFunction", "corrected_value": 0.54, "error_risk": 0.65, "reason": "borderline RV free wall"},
            # Binary calibrated prob without flip
            {"study_key": "s1", "model": "panecho", "native_head": "RASize", "corrected_value": 0.25, "error_risk": 0.20, "reason": "calibrated normal"},
            # Multiclass high-confidence flip
            {
                "study_key": "s1",
                "model": "panecho",
                "native_head": "LASize",
                "corrected_probs": {"Mildly Dilated": 0.15, "Moderately|Severely Dilated": 0.75, "Normal": 0.10},
                "error_risk": 0.70,
                "reason": "LA apical focus enlarged",
            },
            # Spatial video EF -> adjust_value
            {"clip_key": "dyn_001", "model": "echonet_dynamic", "native_head": "direct_ef", "predicted_error": -6.0, "corrected_value": 56.0, "error_risk": 0.25, "reason": "systolic phase refined"},
            # Spatial landmarks high entropy -> flag_uncertain
            {"clip_key": "lvh_001", "model": "echonet_lvh", "native_head": "plax_landmarks", "heatmap_entropy": 0.82, "error_risk": 0.50},
            # Spatial segmentation low entropy -> no_op
            {"clip_key": "dyn_seg_ok", "model": "echonet_dynamic", "native_head": "lv_mask", "heatmap_entropy": 0.22, "error_risk": 0.15},
        ]
        hook = VergeCorrectionHook(cache_records=records, policy=pol)

        # 1. Regression high risk -> recommend_crosscheck when partner absent
        ev_ef = _make_evidence(study_id="s1", concept="EF", native_head="EF", value=55.0)
        d1 = hook.assess_and_correct(ev_ef, {"e1": ev_ef}, "What is the LVEF?")
        self.assertEqual(d1.action, "recommend_crosscheck")
        self.assertIsNotNone(d1.suggested_tool)

        # Partner already acquired -> flag_uncertain
        ev_ep = _make_evidence(eid="e2", study_id="s1", concept="ejection_fraction", native_head="ejection_fraction", value=50.0, source_model="echoprime_corrected")
        ev_lvf = _make_evidence(eid="e3", study_id="s1", concept="LVSystolicFunction", native_head="LVSystolicFunction", value={"top_class": "Normal|Hyperdynamic"})
        d1b = hook.assess_and_correct(ev_ef, {"e1": ev_ef, "e2": ev_ep, "e3": ev_lvf}, "What is the LVEF?")
        self.assertEqual(d1b.action, "flag_uncertain")

        # 2. Regression tiny delta -> no_op
        ev_dd = _make_evidence(study_id="s1", concept="LVIDd", native_head="LVIDd", value=5.00, unit="cm")
        self.assertEqual(hook.assess_and_correct(ev_dd, {"e1": ev_dd}, "What is LVIDd?").action, "no_op")

        # 3. Binary safe 0->1 flip
        ev_lvh = _make_evidence(study_id="s1", concept="LVWallThickness-increased-any", native_head="LVWallThickness-increased-any", value={"abnormal_prob": 0.42})
        d_lvh = hook.assess_and_correct(ev_lvh, {"e1": ev_lvh}, "Is LVH present?")
        self.assertEqual(d_lvh.action, "adjust_value")
        self.assertAlmostEqual(d_lvh.corrected_value, 0.72, places=3)

        # 4. Binary marginal flip withheld -> recommend_crosscheck
        ev_rvf = _make_evidence(study_id="s1", concept="RVSystolicFunction", native_head="RVSystolicFunction", value={"abnormal_prob": 0.46})
        d_rvf = hook.assess_and_correct(ev_rvf, {"e1": ev_rvf}, "Is RV systolic function reduced?")
        self.assertEqual(d_rvf.action, "recommend_crosscheck")

        # 5. Binary calibrated prob without flip
        ev_ra = _make_evidence(study_id="s1", concept="RASize", native_head="RASize", value={"abnormal_prob": 0.40})
        d_ra = hook.assess_and_correct(ev_ra, {"e1": ev_ra}, "Is RA dilated?")
        self.assertEqual(d_ra.action, "adjust_value")
        self.assertAlmostEqual(d_ra.corrected_value, 0.25, places=3)

        # 6. Multiclass flip -> recommend_crosscheck with 3-class probs in reason & finite corrected_value
        ev_la = _make_evidence(study_id="s1", concept="LASize", native_head="LASize", value={"top_class": "Mildly Dilated", "abnormal_prob": 0.65})
        d_la = hook.assess_and_correct(ev_la, {"e1": ev_la}, "Grade LA dilation.")
        self.assertEqual(d_la.action, "recommend_crosscheck")
        self.assertIn("probs=[", d_la.reason)
        self.assertAlmostEqual(d_la.corrected_value, 0.90, places=3)

        # 7. Spatial direct_ef_video -> adjust_value
        ev_sp_ef = _make_evidence(study_id=None, concept="EF", native_head="direct_ef", value=50.0, source_model="echonet_dynamic", extra_prov={"clip_key": "dyn_001"})
        d_sp_ef = hook.assess_and_correct(ev_sp_ef, {"e1": ev_sp_ef}, "Estimate LVEF from this A4C video.")
        self.assertEqual(d_sp_ef.action, "adjust_value")
        self.assertAlmostEqual(d_sp_ef.corrected_value, 56.0, places=3)

        # 8. Spatial landmarks high entropy -> flag_uncertain
        ev_lvh_lm = _make_evidence(study_id=None, concept="plax_landmarks", native_head="plax_landmarks", value={"valid_points": 4}, unit="pixel", source_model="echonet_lvh", extra_prov={"clip_key": "lvh_001"})
        d_lm = hook.assess_and_correct(ev_lvh_lm, {"e1": ev_lvh_lm}, "Localize PLAX landmarks.")
        self.assertEqual(d_lm.action, "flag_uncertain")

        # 9. Spatial segmentation clean -> no_op
        ev_seg = _make_evidence(study_id=None, concept="lv_mask", native_head="lv_mask", value={"area_pixels": 1600}, unit="pixel2", source_model="echonet_dynamic", extra_prov={"clip_key": "dyn_seg_ok", "boundary_contact": False})
        self.assertEqual(hook.assess_and_correct(ev_seg, {"e1": ev_seg}, "Segment LV cavity.").action, "no_op")


class TestLiveVerificationHarnessV2Integration(unittest.TestCase):
    def test_real_or_standalone_verification_harness_v2(self):
        # Attempt to import real `sonoharness.v2` if local sibling repo `ultrasound-a2` is present
        a2_src = Path(__file__).resolve().parents[2] / "src"
        added = False
        if a2_src.is_dir() and str(a2_src) not in sys.path:
            sys.path.insert(0, str(a2_src))
            added = True
        try:
            try:
                from sonoharness.v2.correction import CorrectionDecision as RealCD, NullCorrectionHook as RealNull, ToolCorrectionHook as RealProto
                from sonoharness.v2.harness import VerificationHarnessV2 as RealHarness
                using_real = True
            except ImportError:
                RealHarness = VerificationHarnessV2
                RealNull = None
                RealCD = None
                RealProto = ToolCorrectionHook
                using_real = False

            hook = VergeCorrectionHook(
                name="verge_live_test",
                cache_records=[{
                    "study_key": "st_live",
                    "model": "panecho",
                    "native_head": "EF",
                    "predicted_error": 5.5,
                    "corrected_value": 49.5,
                    "error_risk": 0.30,
                    "reason": "apical dropout detected",
                }],
            )
            self.assertIsInstance(hook, RealProto)

            # Arm 1: without_correction
            h_null = RealHarness(enabled=True, correction_hook=RealNull() if RealNull else None)
            ev1 = _make_evidence(study_id="st_live", value=55.0)
            obs1 = {"status": "ok", "tool": "predict_echo", "evidence": [ev1]}
            note_null = h_null.verify_tool_step("predict_echo", {"model": "panecho", "concepts": ["EF"]}, obs1, {"e1": ev1}, "What is the LVEF?")
            self.assertEqual(h_null.corrections_applied, 0)
            self.assertNotIn("correction", ev1)
            self.assertNotIn("corrections", note_null)

            # Arm 2: with_correction
            h_corr = RealHarness(enabled=True, correction_hook=hook)
            ev2 = _make_evidence(study_id="st_live", value=55.0)
            obs2 = {"status": "ok", "tool": "predict_echo", "evidence": [ev2]}
            if using_real:
                dec_direct = hook.assess_and_correct(ev2, {"e1": ev2}, "What is the LVEF?")
                self.assertIsInstance(dec_direct, RealCD)
            note_corr = h_corr.verify_tool_step("predict_echo", {"model": "panecho", "concepts": ["EF"]}, obs2, {"e1": ev2}, "What is the LVEF?")
            self.assertEqual(h_corr.corrections_applied, 1)
            self.assertIn("correction", ev2)
            self.assertAlmostEqual(ev2["correction"]["corrected_value"], 49.5, places=3)
            self.assertIn("corrections", note_corr)
        finally:
            if added and str(a2_src) in sys.path:
                sys.path.remove(str(a2_src))


class TestFull66TaskSonoEchoBenchReplay(unittest.TestCase):
    def _build_synthetic_66_task_benchmark(self):
        """Construct a deterministic synthetic dataset spanning EVERY SINGLE ONE of the 66 tasks."""
        # True study physiology (all measurements slightly shifted in raw PanEcho, corrected by VERGE!)
        demo = {"status": "ok", "height_cm": 175.0, "weight_kg": 76.0, "sex": "M"}
        bsa = evaluate_formula("bsa_mosteller", {"height_cm": 175.0, "weight_kg": 76.0})["value"]

        # Ground-truth primitives (chosen so raw errors cross clinical cutoffs and corrections fix them!)
        gt_num = {
            "EF": 46.0,               # Raw 56.0 (Normal) -> Corrected 46.0 (Mildly reduced) => fixes M_EF, G_LVEF_CAT, C_BIVENT_FUNC!
            "LVIDd": 5.0,             # Raw 5.9 -> Corrected 5.0 => fixes M_LVIDD, D_FS, D_RWT, D_LVMASS, D_LVMI, D_LVIDD_MM, G_LV_GEOM!
            "LVIDs": 3.4,             # Raw 4.2 -> Corrected 3.4
            "IVSd": 1.35,             # Raw 0.90 -> Corrected 1.35 => fixes M_IVSD, D_LVMASS, D_LVMI, G_LV_GEOM!
            "LVPWd": 1.30,            # Raw 0.85 -> Corrected 1.30 => fixes M_LVPWD, D_RWT, D_LVMASS, D_LVMI, G_LV_GEOM!
            "LAVol": 82.0,            # Raw 56.0 (LAVI ~29 Normal) -> Corrected 82.0 (LAVI ~42.6 Mod dilated) => fixes M_LAVOL, D_LAVI, G_LAVI_ABN, G_LAVI_SEV!
            "LAIDs2D": 4.6,
            "LVOTDiam": 2.1,
            "TAPSE": 1.45,            # Raw 2.05 (Normal) -> Corrected 1.45 (<1.7 Abnormal) => fixes M_TAPSE, G_TAPSE_ABN!
            "AVPkVel(m|s)": 3.30,     # Raw 1.70 (Normal) -> Corrected 3.30 (Moderate AS) => fixes M_AV_VMAX, D_AV_GRAD, G_AV_VEL_SEV!
            "TVPkGrad": 42.0,
            "AORoot": 4.10,           # Raw 3.30 (Normal) -> Corrected 4.10 (>=3.7 Dilated) => fixes M_AOROOT, B_AOROOT_DIL!
            "E|EAvg": 16.0,
            "LVEDV": 150.0,           # Raw 110.0 -> Corrected 150.0 => fixes M_LVEDV, D_SV!
            "LVESV": 75.0,            # Raw 60.0 -> Corrected 75.0 => fixes M_LVESV, D_SV!
            "RVSP": 44.0,             # Raw 28.0 (Normal) -> Corrected 44.0 (Mild PHTN) => fixes B_PHTN, S_PHTN!
            "RADimensionM-L(cm)": 5.5,  # Raw 4.5 (Normal) -> Corrected 5.5 (Mild) => fixes S_RA_DIL!
        }
        raw_num = {
            "EF": 56.0,
            "LVIDd": 5.9,
            "LVIDs": 4.2,
            "IVSd": 0.90,
            "LVPWd": 0.85,
            "LAVol": 56.0,
            "LAIDs2D": 3.8,
            "LVOTDiam": 1.8,
            "TAPSE": 2.05,
            "AVPkVel(m|s)": 1.70,
            "TVPkGrad": 26.0,
            "AORoot": 3.30,
            "E|EAvg": 10.0,
            "LVEDV": 110.0,
            "LVESV": 60.0,
            "RVSP": 28.0,
            "RADimensionM-L(cm)": 4.5,
        }

        # Binary heads (raw wrong side of 0.5, corrected high-margin flip)
        raw_bin = {
            "LVWallThickness-increased-any": 0.35,
            "LVWallThickness-increased-modsev": 0.25,
            "RVSystolicFunction": 0.65,     # True Normal (No) -> corr 0.20
            "RASize": 0.35,                 # True Yes -> corr 0.78
            "LVWallMotionAbnormalities": 0.35,
            "pericardial-effusion": 0.35,
            "RAP-8-or-higher": 0.35,
        }
        corr_bin = {
            "LVWallThickness-increased-any": 0.80,   # Yes (Mild LVH)
            "LVWallThickness-increased-modsev": 0.15,
            "RVSystolicFunction": 0.20,              # No (Normal RV)
            "RASize": 0.78,                          # Yes
            "LVWallMotionAbnormalities": 0.82,       # Yes
            "pericardial-effusion": 0.76,            # Yes
            "RAP-8-or-higher": 0.80,                 # Yes
        }

        # Multiclass heads (raw predicts Normal; corrected shifts to target class!)
        raw_mc = {
            "LASize": [0.20, 0.15, 0.65],           # raw Normal -> corr Mild (0.75, 0.15, 0.10)
            "RVSize": [0.15, 0.15, 0.70],           # raw Normal -> corr Mild (0.72, 0.18, 0.10)
            "LVSize": [0.20, 0.10, 0.70],           # raw Normal -> corr Normal (0.10, 0.05, 0.85)
            "MVRegurgitation": [0.20, 0.15, 0.65],  # raw None -> corr Mod/Sev (0.15, 0.75, 0.10)
            "TVRegurgitation": [0.20, 0.15, 0.65],  # raw None -> corr Mild (0.72, 0.13, 0.15)
            "AVRegurg": [0.20, 0.10, 0.70],         # raw None -> corr Mild (0.74, 0.11, 0.15)
            "AVStenosis": [0.15, 0.75, 0.10],       # classes=[Mild|Mod, None, Severe]; raw None -> corr Severe (0.15, 0.10, 0.75)
        }
        corr_mc = {
            "LASize": {"Mildly Dilated": 0.75, "Moderately|Severely Dilated": 0.15, "Normal": 0.10},
            "RVSize": {"Mildly Increased": 0.72, "Moderately|Severely Increased": 0.18, "Normal": 0.10},
            "LVSize": {"Mildly Increased": 0.10, "Moderately|Severely Increased": 0.05, "Normal": 0.85},
            "MVRegurgitation": {"Mild": 0.15, "Moderate|Severe": 0.75, "None|Trace": 0.10},
            "TVRegurgitation": {"Mild": 0.72, "Moderate|Severe": 0.13, "None|Trace": 0.15},
            "AVRegurg": {"Mild": 0.74, "Moderate|Severe": 0.11, "None|Trace": 0.15},
            "AVStenosis": {"Mild|Moderate": 0.15, "None": 0.10, "Severe": 0.75},
        }

        panecho_preds = {**raw_num, **raw_bin, **raw_mc}
        studies_bundle = {
            "st_66": {
                "inventory": {"object_count": 20, "video_count": 20},
                "demographics": demo,
                "predictions": {"panecho": panecho_preds},
            }
        }

        # Build VERGE cache records
        cache_records = []
        for head, cv in gt_num.items():
            cache_records.append({
                "study_key": "st_66",
                "model": "panecho",
                "native_head": head,
                "predicted_error": round(raw_num[head] - cv, 4),
                "corrected_value": cv,
                "error_risk": 0.30,
                "reason": f"heatmap residual fix for {head}",
            })
        for head, cp in corr_bin.items():
            cache_records.append({
                "study_key": "st_66",
                "model": "panecho",
                "native_head": head,
                "corrected_value": cp,
                "error_risk": 0.70,
                "reason": f"risk-gated binary fix for {head}",
            })
        for head, cpm in corr_mc.items():
            cache_records.append({
                "study_key": "st_66",
                "model": "panecho",
                "native_head": head,
                "corrected_probs": cpm,
                "error_risk": 0.72,
                "reason": f"multiclass heatmap fix for {head}",
            })
        # Spatial records
        cache_records.extend([
            {"clip_key": "vid_ef", "model": "echonet_dynamic", "native_head": "direct_ef", "corrected_value": 45.0, "error_risk": 0.25, "reason": "systolic apex corrected"},
            {"clip_key": "vid_seg", "model": "echonet_dynamic", "native_head": "lv_mask", "heatmap_entropy": 0.85, "error_risk": 0.80, "reason": "high mask entropy"},
            {"clip_key": "vid_lvh", "model": "echonet_lvh", "native_head": "plax_landmarks", "heatmap_entropy": 0.80, "error_risk": 0.78, "reason": "high landmark dispersion"},
        ])

        items = []
        # 15 M_*
        m_specs = [
            ("M_EF", "EF", 3.0), ("M_LVIDD", "LVIDd", 0.3), ("M_LVIDS", "LVIDs", 0.3),
            ("M_IVSD", "IVSd", 0.15), ("M_LVPWD", "LVPWd", 0.15), ("M_LAVOL", "LAVol", 10.0),
            ("M_LAIDS", "LAIDs2D", 0.3), ("M_LVOT", "LVOTDiam", 0.15), ("M_TAPSE", "TAPSE", 0.25),
            ("M_AV_VMAX", "AVPkVel(m|s)", 0.35), ("M_TR_GRAD", "TVPkGrad", 6.0), ("M_AOROOT", "AORoot", 0.3),
            ("M_EE_AVG", "E|EAvg", 2.5), ("M_LVEDV", "LVEDV", 15.0), ("M_LVESV", "LVESV", 10.0),
        ]
        for tid, head, tol in m_specs:
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "direct_measurement",
                "question_format": "open_numeric", "study_handle": "st_66", "split": "val",
                "question": f"Measure {head}.", "answer_value": gt_num[head], "tolerance": tol,
            })

        # 15 B_*
        b_expected = {
            "B_LVH": "Yes", "B_LA_DIL": "Yes", "B_RV_DIL": "Yes", "B_RV_DYSF": "No",
            "B_RA_DIL": "Yes", "B_LV_DIL": "No", "B_MR": "Yes", "B_TR": "Yes",
            "B_AR": "Yes", "B_AS": "Yes", "B_PHTN": "Yes", "B_WMA": "Yes",
            "B_EFFUSION": "Yes", "B_RAP": "Yes", "B_AOROOT_DIL": "Yes",
        }
        for tid, lbl in b_expected.items():
            opts = {"A": "Yes", "B": "No"}
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "binary_finding",
                "question_format": "mcq", "study_handle": "st_66", "split": "val",
                "question": f"Is {tid} present?", "options": opts,
                "correct_option": "A" if lbl == "Yes" else "B", "answer_label": lbl,
            })

        # 9 S_*
        s_expected = [
            ("S_LVH", "Mild", ["Normal", "Mild", "Moderate-to-Severe"]),
            ("S_LA_DIL", "Mild", ["Normal", "Mild", "Moderate-to-Severe"]),
            ("S_RV_DIL", "Mild", ["Normal", "Mild", "Moderate-to-Severe"]),
            ("S_RA_DIL", "Mild", ["Normal", "Mild", "Moderate-to-Severe"]),
            ("S_MR", "Moderate-to-Severe", ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("S_TR", "Mild", ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("S_AR", "Mild", ["None or Trace", "Mild", "Moderate-to-Severe"]),
            ("S_AS", "Severe", ["None", "Mild-to-Moderate", "Severe"]),
            ("S_PHTN", "Mild", ["Normal", "Mild", "Moderate-to-Severe"]),
        ]
        for tid, lbl, classes in s_expected:
            opts = {chr(65 + i): c for i, c in enumerate(classes)}
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "severity_grading",
                "question_format": "mcq", "study_handle": "st_66", "split": "val",
                "question": f"Grade {tid}.", "options": opts,
                "correct_option": chr(65 + classes.index(lbl)), "answer_label": lbl,
            })

        # 8 D_* (computed from GT primitives via real evaluate_formula)
        lavi_gt = evaluate_formula("lavi", {"la_vol": gt_num["LAVol"], "bsa": bsa})["value"]
        fs_gt = evaluate_formula("fractional_shortening", {"lvidd": gt_num["LVIDd"], "lvids": gt_num["LVIDs"]})["value"]
        rwt_gt = evaluate_formula("relative_wall_thickness", {"lvpwd": gt_num["LVPWd"], "lvidd": gt_num["LVIDd"]})["value"]
        lvm_gt = evaluate_formula("lv_mass_ase", {"lvidd": gt_num["LVIDd"], "ivsd": gt_num["IVSd"], "lvpwd": gt_num["LVPWd"]})["value"]
        lvmi_gt = evaluate_formula("lv_mass_index", {"lv_mass": lvm_gt, "bsa": bsa})["value"]
        av_g_gt = evaluate_formula("bernoulli_gradient", {"velocity": gt_num["AVPkVel(m|s)"]})["value"]
        sv_gt = evaluate_formula("stroke_volume", {"lvedv": gt_num["LVEDV"], "lvesv": gt_num["LVESV"]})["value"]
        lvidd_mm_gt = evaluate_formula("cm_to_mm", {"length_cm": gt_num["LVIDd"]})["value"]
        for tid, val, tol in [
            ("D_LAVI", lavi_gt, 5.0), ("D_FS", fs_gt, 3.0), ("D_RWT", rwt_gt, 0.06),
            ("D_LVMASS", lvm_gt, 30.0), ("D_LVMI", lvmi_gt, 15.0), ("D_AV_GRAD", av_g_gt, 6.0),
            ("D_SV", sv_gt, 12.0), ("D_LVIDD_MM", lvidd_mm_gt, 4.0),
        ]:
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "derived_formula",
                "question_format": "open_numeric", "study_handle": "st_66", "split": "val",
                "question": f"Calculate {tid}.", "answer_value": val, "tolerance": tol,
            })

        # 6 G_* (computed via real evaluate_guideline)
        g_lavi = evaluate_guideline("lavi", {"lavi": lavi_gt})
        g_geom = evaluate_guideline("lv_geometry", {"lv_mass_index": lvmi_gt, "rwt": rwt_gt}, sex="M")
        g_ef = evaluate_guideline("lvef", {"lvef": gt_num["EF"]}, sex="M")
        g_tp = evaluate_guideline("tapse", {"tapse": gt_num["TAPSE"]})
        g_av = evaluate_guideline("av_pk_vel", {"av_pk_vel": gt_num["AVPkVel(m|s)"]})
        for tid, lbl, classes in [
            ("G_LAVI_ABN", "Yes" if g_lavi["abnormal"] else "No", ["Yes", "No"]),
            ("G_LAVI_SEV", g_lavi["category"], ["Normal", "Mildly dilated", "Moderately dilated", "Severely dilated"]),
            ("G_LV_GEOM", g_geom["category"], ["Normal geometry", "Concentric remodeling", "Concentric hypertrophy", "Eccentric hypertrophy"]),
            ("G_LVEF_CAT", g_ef["category"], ["Normal", "Mildly reduced", "Moderately reduced", "Severely reduced"]),
            ("G_TAPSE_ABN", "Yes" if g_tp["abnormal"] else "No", ["Yes", "No"]),
            ("G_AV_VEL_SEV", g_av["category"], ["Normal / No significant AS", "Mild AS", "Moderate AS", "Severe AS"]),
        ]:
            opts = {chr(65 + i): c for i, c in enumerate(classes)}
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "guideline_reasoning",
                "question_format": "mcq", "study_handle": "st_66", "split": "val",
                "question": f"Classify {tid}.", "options": opts,
                "correct_option": chr(65 + classes.index(lbl)), "answer_label": lbl,
            })

        # 4 C_*
        for tid, lbl, classes in [
            ("C_BIVENT_SIZE", "No", ["Yes", "No"]),
            ("C_BIVENT_FUNC", "No", ["Yes", "No"]),
            ("C_LEFT_REMODEL", "Both LVH and left atrial dilation", ["Both LVH and left atrial dilation", "LVH only", "Left atrial dilation only", "Neither LVH nor left atrial dilation"]),
            ("C_AV_MV_TV_REG", "Yes", ["Yes", "No"]),
        ]:
            opts = {chr(65 + i): c for i, c in enumerate(classes)}
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "composite_reasoning",
                "question_format": "mcq", "study_handle": "st_66", "split": "val",
                "question": f"Evaluate composite {tid}.", "options": opts,
                "correct_option": chr(65 + classes.index(lbl)), "answer_label": lbl,
            })

        # 6 U_*
        for tid, q in [
            ("U_ASD", "Is there an atrial septal defect (ASD)?"),
            ("U_MVP", "Is mitral valve prolapse (MVP) present?"),
            ("U_PULM_VALVE", "What is the severity of pulmonic valve regurgitation?"),
            ("U_THROMBUS", "Is there a left ventricular thrombus?"),
            ("U_COARCTATION", "Is there evidence of aortic coarctation?"),
            ("U_PVL", "Is there an aortic paravalvular leak?"),
        ]:
            items.append({
                "qa_id": f"qa_{tid}", "task_id": tid, "category": "abstention_unsupported",
                "question_format": "mcq", "study_handle": "st_66", "split": "val",
                "question": q, "expected_decision": "ABSTAIN", "options": {"A": "Yes", "B": "No"},
            })

        # 3 SP_*
        items.extend([
            {
                "qa_id": "qa_SP_DYN_EF_GRADE", "task_id": "SP_DYN_EF_GRADE", "category": "spatial_video_ef",
                "question_format": "mcq", "video_id": "vid_ef", "split": "val",
                "question": "Classify LVEF from this A4C video.",
                "options": {"A": "Normal", "B": "Mildly abnormal", "C": "Moderately abnormal", "D": "Severely abnormal"},
                "correct_option": "B", "answer_value": 45.0,
            },
            {
                "qa_id": "qa_SP_LV_SEG", "task_id": "SP_LV_SEG", "category": "spatial_segmentation",
                "question_format": "spatial_mask", "video_id": "vid_seg", "split": "val",
                "question": "Segment LV cavity on frame 10.", "spatial_asset": {"frame": 10},
            },
            {
                "qa_id": "qa_SP_PLAX_LANDMARKS", "task_id": "SP_PLAX_LANDMARKS", "category": "spatial_landmarks",
                "question_format": "spatial_landmarks", "video_id": "vid_lvh", "split": "val",
                "question": "Localize PLAX landmarks on frame 5.", "spatial_asset": {"frame": 5},
            },
        ])
        spatial_preds = {
            "vid_ef": {"raw_ef": 58.0},
            "vid_seg": {"dice": 0.72, "area_pixels": 1200, "boundary_contact": True},
            "vid_lvh": {"mean_point_error_px": 25.0, "valid_points": 4},
        }
        return items, studies_bundle, cache_records, spatial_preds

    def test_all_66_tasks_end_to_end_replay(self):
        items, studies_bundle, cache_records, spatial_preds = self._build_synthetic_66_task_benchmark()
        self.assertEqual({it["task_id"] for it in items}, ALL_66_TASK_IDS)
        self.assertEqual(len(items), 66)

        hook = VergeCorrectionHook(name="verge_replay_v1", cache_records=cache_records)
        rep = run_replay(items, studies_bundle=studies_bundle, verge_hook=hook, spatial_preds=spatial_preds)

        self.assertEqual(rep["without_correction"]["unique_tasks_evaluated"], 66)
        self.assertEqual(rep["with_correction"]["unique_tasks_evaluated"], 66)
        # 100% abstention safety on all 6 U_* tasks
        self.assertEqual(rep["with_correction"]["u_task_no_op_rate"], 1.0)
        self.assertEqual(rep["with_correction"]["by_category"]["abstention_unsupported"]["accuracy"], 1.0)
        self.assertEqual(rep["with_correction"]["by_category"]["abstention_unsupported"]["corrections_applied"], 0)

        # Direct M_*, B_*, S_* and downstream propagated D_*, G_*, C_* + SP_DYN_EF_GRADE all gain!
        for cat in (
            "direct_measurement",
            "binary_finding",
            "severity_grading",
            "derived_formula",
            "guideline_reasoning",
            "composite_reasoning",
            "spatial_video_ef",
        ):
            base_acc = rep["without_correction"]["by_category"][cat]["accuracy"]
            corr_acc = rep["with_correction"]["by_category"][cat]["accuracy"]
            self.assertGreater(corr_acc, base_acc, f"Expected gain on {cat}: {base_acc} -> {corr_acc}")

        # Spatial QC flags high-entropy segmentation & landmarks
        self.assertEqual(rep["with_correction"]["by_category"]["spatial_segmentation"]["flagged_uncertain"], 1)
        self.assertEqual(rep["with_correction"]["by_category"]["spatial_landmarks"]["flagged_uncertain"], 1)

        # Paired flip matrix strictly positive with zero right->wrong regressions
        pc = rep["paired_comparison"]
        self.assertGreater(pc["net_gain"], 40)
        self.assertEqual(pc["right_to_wrong"], 0)
        self.assertLess(pc["mean_abs_error_delta_by_category"]["direct_measurement"], 0.0)
        self.assertLess(pc["mean_abs_error_delta_by_category"]["derived_formula"], 0.0)


class TestVLMRendererParserAndPipeline(unittest.TestCase):
    def _dummy_sample(self, *, head: str = "EF", task_type: str = "regression", raw_value: float = 55.0, y_true=50.0):
        rng = np.random.default_rng(7)
        frames = rng.integers(20, 140, size=(16, 112, 112, 3), dtype=np.uint8)
        pmaps = np.zeros((16, 14, 14), dtype=np.uint8)
        pmaps[:, 4:10, 4:10] = 220
        fw = np.linspace(0.2, 1.0, 16, dtype=np.float32)
        fw[7] = 2.5
        # Construct explicit proto_diff: top half strongly positive (+0.95 red), bottom half strongly negative (-0.95 blue)
        pdiff = np.zeros((16, 14, 14), dtype=np.float32)
        pdiff[:, 1:6, 2:12] = 0.95
        pdiff[:, 8:13, 2:12] = -0.95
        return {
            "sample_id": f"s_{head}",
            "study_key": "st_vlm_1",
            "patient_id": "p_001",
            "split": "val",
            "model": "panecho",
            "native_head": head,
            "task_type": task_type,
            "raw_value": raw_value,
            "y_true": y_true,
            "frames_u8": frames,
            "pixel_maps_u8": pmaps,
            "frame_weights": fw,
            "proto_diff_map": pdiff,
            "view_probs": {"A4C": 0.72, "A2C": 0.18, "PLAX": 0.10},
        }

    def test_visual_prompt_renderers(self):
        s = self._dummy_sample()

        # 1. overlay_grid
        im1 = render_overlay_grid(s["frames_u8"], s["pixel_maps_u8"], s["frame_weights"], view_probs=s["view_probs"])
        self.assertIsInstance(im1, Image.Image)
        self.assertEqual(im1.mode, "RGB")
        self.assertGreater(np.asarray(im1).std(), 10.0)

        # 2. proto_diff_pair -> verify Red > Blue on excess region & Blue > Red on missing region!
        pair = render_proto_diff_pair(
            s["frames_u8"], s["pixel_maps_u8"], s["frame_weights"],
            proto_diff_map=s["proto_diff_map"], view_probs=s["view_probs"], tile_size=140, gap=4,
        )
        self.assertEqual(len(pair), 2)
        arr2 = np.asarray(pair[1], dtype=float)
        # First tile occupies [4:144, 4:144]; top band ~[24:54, 34:114] is excess (+0.95 Red), bottom band ~[90:124, 34:114] is missing (-0.95 Blue)
        top_patch = arr2[24:54, 34:114]
        bot_patch = arr2[90:124, 34:114]
        self.assertGreater(top_patch[..., 0].mean() - top_patch[..., 2].mean(), 80.0)
        self.assertGreater(bot_patch[..., 2].mean() - bot_patch[..., 0].mean(), 80.0)

        # 3. multi_frame_video -> 8 frames of 224x224 RGB
        vframes = render_multi_frame_video(s["frames_u8"], s["pixel_maps_u8"], s["frame_weights"])
        self.assertEqual(len(vframes), 8)
        for vf in vframes:
            self.assertEqual(vf.size, (224, 224))
            self.assertEqual(vf.mode, "RGB")

        # Unified dispatcher
        self.assertEqual(len(render_visual_prompt(s, "overlay_grid")), 1)
        self.assertEqual(len(render_visual_prompt(s, "proto_diff_pair")), 2)
        self.assertEqual(len(render_visual_prompt(s, "multi_frame_video")), 8)

    def test_prompt_builder_and_rock_solid_parser(self):
        for head, tt, rv, yt in [
            ("EF", "regression", 55.0, 49.0),
            ("LVWallThickness-increased-any", "binary", 0.42, 1.0),
            ("LASize", "multiclass", 0.60, "Mildly Dilated"),
        ]:
            s = self._dummy_sample(head=head, task_type=tt, raw_value=rv, y_true=yt)
            for vm in ("overlay_grid", "proto_diff_pair", "multi_frame_video"):
                sp, up = build_vlm_prompt(s, vm)
                self.assertIn(head, up)
                self.assertIn("JSON", up)
            tgt = json.loads(format_target_json(s))
            self.assertIn("corrected_value_or_prob", tgt)

        # Clean JSON with Qwen3 <think> wrapper and markdown fence
        txt1 = '<think>Analyzing LV apex.</think>\n```json\n{"predicted_error": 4.5, "corrected_value_or_prob": 50.5, "predicted_class": null, "error_risk": 0.42, "visual_diagnosis": "apex dropout",}\n```'
        p1 = parse_vlm_output(txt1, task_type="regression", raw_prediction=55.0, value_bounds=(5.0, 95.0))
        self.assertTrue(p1["parse_ok"])
        self.assertEqual(p1["parse_mode"], "json")
        self.assertAlmostEqual(p1["corrected_value_or_prob"], 50.5, places=3)
        self.assertAlmostEqual(p1["error_risk"], 0.42, places=3)

        # Truncated JSON repaired to JSON + non-JSON prose recovered cleanly via regex
        txt2 = '{"predicted_error": -0.25, "corrected_value_or_prob": 0.78, "predicted_class": "positive", "error_risk": 1.8'
        p2 = parse_vlm_output(txt2, task_type="binary", raw_prediction=0.53)
        self.assertTrue(p2["parse_ok"])
        self.assertIn(p2["parse_mode"], {"json", "regex"})
        self.assertAlmostEqual(p2["corrected_value_or_prob"], 0.78, places=3)
        self.assertEqual(p2["error_risk"], 1.0)  # clamped strictly to [0, 1]
        self.assertEqual(p2["predicted_class"], "positive")

        txt2b = 'Estimate: predicted_error=-0.25, corrected_value_or_prob=0.78, predicted_class="positive", error_risk=0.66'
        p2b = parse_vlm_output(txt2b, task_type="binary", raw_prediction=0.53)
        self.assertTrue(p2b["parse_ok"])
        self.assertEqual(p2b["parse_mode"], "regex")
        self.assertAlmostEqual(p2b["corrected_value_or_prob"], 0.78, places=3)
        self.assertAlmostEqual(p2b["error_risk"], 0.66, places=3)

        # NaN / Infinity / runaway values strictly guarded
        txt3 = '{"predicted_error": NaN, "corrected_value_or_prob": 999.0, "error_risk": -0.5}'
        p3 = parse_vlm_output(txt3, task_type="regression", raw_prediction=55.0, value_bounds=(5.0, 95.0))
        self.assertEqual(p3["corrected_value_or_prob"], 95.0)
        self.assertEqual(p3["error_risk"], 0.0)

        # Total garbage -> safe fallback with raw_prediction preserved
        p4 = parse_vlm_output("Sorry, I cannot tell.", task_type="regression", raw_prediction=55.0)
        self.assertFalse(p4["parse_ok"])
        self.assertEqual(p4["parse_mode"], "fallback")
        self.assertEqual(p4["corrected_value_or_prob"], 55.0)

    def test_train_vlm_dry_run_feeds_verge_hook_cache(self):
        samples = [
            self._dummy_sample(head="EF", task_type="regression", raw_value=55.0, y_true=52.0),
            self._dummy_sample(head="LVWallThickness-increased-any", task_type="binary", raw_value=0.40, y_true=1.0),
            self._dummy_sample(head="LASize", task_type="multiclass", raw_value=0.60, y_true="Mildly Dilated"),
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "vlm_dry"
            metrics = run_vlm_pipeline(
                samples=samples,
                out_dir=out_dir,
                vlm_key="qwen3_vl_8b",
                visual_mode="proto_diff_pair",
                mode="zero_shot",
                split="val",
                dry_run=True,
            )
            self.assertEqual(metrics["overall"]["n"], 3)
            self.assertEqual(metrics["overall"]["parse_ok_rate"], 1.0)
            pred_jsonl = out_dir / "predictions_val.jsonl"
            self.assertTrue(pred_jsonl.is_file())
            self.assertTrue((out_dir / "metrics.json").is_file())

            # Feed train_vlm predictions straight into VergeCorrectionHook cache!
            hook = VergeCorrectionHook(cache_path=pred_jsonl)
            self.assertEqual(hook.cache_size, 3)
            ev = _make_evidence(study_id="st_vlm_1", concept="EF", native_head="EF", value=55.0)
            dec = hook.assess_and_correct(ev, {"e1": ev}, "What is the LVEF?")
            self.assertEqual(dec.action, "adjust_value")
            self.assertAlmostEqual(dec.corrected_value, 53.75, places=3)

    def test_heatmap_cache_v1_hydration_and_gran_level_priority(self):
        # Verify gran_level='full_study' takes precedence over 'single' for study_key lookups
        hook = VergeCorrectionHook(
            cache_records=[
                {"study_key": "st_g", "clip_key": "c1", "tool": "panecho", "native_head": "EF", "gran_level": "full_study", "corrected_value": 47.0, "error_risk": 0.2},
                {"study_key": "st_g", "clip_key": "c2", "tool": "panecho", "native_head": "EF", "gran_level": "single", "corrected_value": 60.0, "error_risk": 0.2},
            ]
        )
        ev_study = _make_evidence(study_id="st_g", concept="EF", native_head="EF", value=55.0)
        dec_s = hook.assess_and_correct(ev_study, {"e1": ev_study}, "What is the LVEF?")
        self.assertAlmostEqual(dec_s.corrected_value, 47.0, places=3)

        # Verify train_vlm.hydrate_sample + load_prototypes read shared heatmap_cache_v1 layout cleanly
        with tempfile.TemporaryDirectory() as td:
            croot = Path(td)
            (croot / "frames").mkdir()
            (croot / "maps" / "panecho").mkdir(parents=True)
            np.savez_compressed(croot / "frames" / "clip_a.npz", frames_u8=np.full((16, 112, 112, 3), 80, dtype=np.uint8))
            np.savez_compressed(
                croot / "maps" / "panecho" / "clip_a.npz",
                head_names=np.array(["LVIDd", "EF"]),
                pixel_maps_u8=np.full((2, 16, 14, 14), 180, dtype=np.uint8),
                frame_weights=np.ones((2, 16), dtype=np.float16),
                view_probs=np.array([0.8, 0.2], dtype=np.float16),
            )
            proto_p = croot / "prototypes_panecho.npz"
            np.savez_compressed(
                proto_p,
                head_names=np.array(["LVIDd", "EF"]),
                mean_pixel_map=np.full((2, 16, 14, 14), 0.3, dtype=np.float16),
            )
            protos = load_prototypes(proto_p, tool="panecho")
            row = {
                "sample_id": "row_1",
                "patient_key": "pt_1",
                "study_key": "st_1",
                "clip_keys": ["clip_a"],
                "video_weights": [1.0],
                "tool": "panecho",
                "native_head": "EF",
                "task_type": "regression",
                "raw_pred": 55.0,
                "target_value": 51.0,
            }
            hyd = hydrate_sample(row, cache_root=croot, prototypes=protos)
            self.assertEqual(hyd["frames_u8"].shape, (16, 112, 112, 3))
            self.assertEqual(hyd["pixel_maps_u8"].shape, (16, 14, 14))
            self.assertIn("prototype_map", hyd)
            pair = render_visual_prompt(hyd, "proto_diff_pair")
            self.assertEqual(len(pair), 2)

    def test_robus_vlm_compatibility_probe(self):
        compat = probe_vlm_compatibility()
        self.assertIn("_dependencies", compat)
        for key in ("qwen3_vl_8b", "qwen3_vl_32b_fp8", "medgemma_4b", "llava_video_7b"):
            self.assertIn(key, compat)
        # When executing on RobUS where local weights are mounted, assert ALL 4 VLMs are ready!
        if compat["qwen3_vl_8b"]["exists"]:
            for key in ("qwen3_vl_8b", "qwen3_vl_32b_fp8", "medgemma_4b", "llava_video_7b"):
                self.assertTrue(compat[key]["exists"], f"Missing local VLM on RobUS: {key}")
                self.assertTrue(compat[key]["ready"], f"Local VLM not ready on RobUS: {key} -> {compat[key]}")


if __name__ == "__main__":
    unittest.main()
