"""Focused CPU unit tests for SonoHarness (pluggable tools, formulas/guidelines, memory isolation,
harness gates & correction hook, agent loop, equivalent unit conversion, and flip matrix)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from sonoharness.core import FixtureProvider, StudyCacheBackend, run_episode
from sonoharness.eval import aggregate_evaluations, align_numeric_unit, evaluate_episode, flip_matrix
from sonoharness.harness import CorrectionDecision, NullCorrectionHook
from sonoharness.memory import SonoMemory
from sonoharness.tools import (
    BaseTool,
    ToolContext,
    ToolRegistry,
    build_default_registry,
    detect_unsupported_concepts,
    evaluate_formula,
    evaluate_guideline,
    lookup_capabilities,
)


def _make_bundle(tmp_path: Path) -> Path:
    bundle = {
        "schema_version": "sonoharness.v2.study_bundle",
        "actor_safe": True,
        "contains_ground_truth": False,
        "studies": {
            "STUDY_SYN_1": {
                "inventory": {"object_count": 40, "video_count": 30, "panecho_compatible_videos": 30, "echoprime_compatible_videos": 30},
                "demographics": {"status": "ok", "height_cm": 170.0, "weight_kg": 75.0, "sex": "M"},
                "predictions": {
                    "panecho": {
                        "EF": 58.0,
                        "LAVol": 78.0,
                        "LVIDd": 5.0,
                        "LVIDs": 3.2,
                        "IVSd": 1.2,
                        "LVPWd": 1.15,
                        "LASize": [0.42, 0.14, 0.44],
                        "LVSize": [0.05, 0.01, 0.94],
                        "RVSize": [0.04, 0.01, 0.95],
                        "RVSystolicFunction": 0.24,
                        "LVWallThickness-increased-any": 0.52,
                        "LVWallThickness-increased-modsev": 0.08,
                    },
                    "echoprime_corrected": {
                        "ejection_fraction": 56.0,
                        "left_atrium_dilation": 0.03,
                        "rv_systolic_function_depressed": 0.09,
                    },
                },
            }
        },
    }
    p = tmp_path / "bundle.json"
    p.write_text(json.dumps(bundle))
    return p


def _make_memory(tmp_path: Path) -> Path:
    mem = {
        "schema_version": "sonoharness.memory.v2",
        "source_split": "train",
        "contains_patient_ids": False,
        "tool_calibration": {
            "panecho:RVSystolicFunction": {
                "kind": "binary_prob",
                "train_n": 400,
                "train_auroc": 0.88,
                "threshold_abn": 0.12,
                "borderline_low": 0.09,
                "borderline_high": 0.15,
            },
            "panecho:LASize": {
                "kind": "multiclass_abn",
                "train_n": 400,
                "train_auroc": 0.78,
                "threshold_abn": 0.44,
                "threshold_modsev": 0.25,
                "borderline_low": 0.40,
                "borderline_high": 0.48,
            },
            "echoprime:aortic_root_dilation": {
                "kind": "retrieval_score",
                "train_n": 65,
                "train_auroc": 0.48,
                "threshold_abn": 0.0,
                "borderline_low": 0.0,
                "borderline_high": 0.03,
            },
        },
        "concept_preferences": {},
        "procedural_playbooks": [
            {
                "topic": "LAVI",
                "trigger_patterns": [r"\blavi\b"],
                "keywords": ["lavi", "atrial", "volume"],
                "workflow": "predict_echo(panecho, ['LAVol']) + inspect_study(include_demographics=True) -> calculate(bsa_mosteller) -> calculate(lavi)",
                "train_support": 200,
            }
        ],
        "episodic_lessons": [
            {"trigger_patterns": [r"\blavi\b"], "keywords": ["lavi"], "lesson": "Never report raw LAVol as LAVI.", "frequency": 20}
        ],
    }
    p = tmp_path / "memory.json"
    p.write_text(json.dumps(mem))
    return p


class _DemoCustomTool(BaseTool):
    name = "demo_thyroid_tirads"
    requires_study = False
    requires_spatial = False

    def schema(self, ctx: ToolContext):
        return {
            "type": "function",
            "function": {"name": self.name, "description": "Demo plugin", "parameters": {"type": "object", "properties": {}}},
        }

    def execute(self, args, ctx: ToolContext):
        ev = ctx.store.add(concept="tirads_score", value=4, unit="points", source_model="demo_plugin")
        return {"status": "ok", "evidence": [ev]}


def test_pluggable_tool_registry(tmp_path: Path):
    # Config-driven subset selection
    reg_sub = build_default_registry(["list_capabilities", "predict_echo"])
    assert reg_sub.names() == ["list_capabilities", "predict_echo"]
    ctx_study = ToolContext(study_id="STUDY_SYN_1", backend=StudyCacheBackend(fast_bundle_path=_make_bundle(tmp_path)))
    assert [s["function"]["name"] for s in reg_sub.schemas(ctx_study)] == ["list_capabilities", "predict_echo"]
    # Disabled tool returns clean error
    res_dis = reg_sub.call("calculate", {"formula": "cm_to_mm", "evidence_ids": ["e1"]}, ctx_study)
    assert res_dis["status"] == "error"

    # Modality-aware filtering: study tools auto-hide on spatial-only episode, run_specialist auto-shows
    reg_full = build_default_registry()
    ctx_spatial = ToolContext(spatial_assets={"primary": {"path": "/tmp/fake.avi", "frame": 10}})
    spatial_names = [s["function"]["name"] for s in reg_full.schemas(ctx_spatial)]
    assert "run_specialist" in spatial_names and "predict_echo" not in spatial_names and "inspect_study" not in spatial_names

    # Custom plugin registration
    reg_sub.register(_DemoCustomTool())
    out = reg_sub.call("demo_thyroid_tirads", {}, ctx_study)
    assert out["status"] == "ok" and out["evidence"][0]["value"] == 4


def test_formulas_and_guidelines():
    bsa = evaluate_formula("bsa_mosteller", {"height_cm": 170.0, "weight_kg": 75.0})
    assert math.isclose(bsa["value"], math.sqrt(170 * 75 / 3600), rel_tol=1e-4)
    lavi = evaluate_formula("lavi", {"la_vol": 78.0, "bsa": bsa["value"]})
    assert math.isclose(lavi["value"], 78.0 / bsa["value"], rel_tol=1e-3)
    g_lavi = evaluate_guideline("lavi", {"lavi": lavi["value"]})
    assert g_lavi["abnormal"] is True and g_lavi["category"] == "Moderately dilated"

    fs = evaluate_formula("fractional_shortening", {"lvidd": 5.0, "lvids": 3.2})
    assert math.isclose(fs["value"], 36.0, rel_tol=1e-4)
    rwt = evaluate_formula("relative_wall_thickness", {"lvpwd": 1.15, "lvidd": 5.0})
    assert math.isclose(rwt["value"], 0.46, rel_tol=1e-4)
    lvm = evaluate_formula("lv_mass_ase", {"lvidd": 5.0, "ivsd": 1.2, "lvpwd": 1.15})
    assert lvm["value"] > 200.0
    g_geom = evaluate_guideline("lv_geometry", {"lv_mass_index": 125.0, "rwt": 0.46}, sex="M")
    assert g_geom["category"] == "Concentric hypertrophy"
    assert detect_unsupported_concepts("Is there an atrial septal defect?")
    assert lookup_capabilities("mitral valve prolapse")["supported"] is False


def test_equivalent_unit_conversion():
    # Equivalent unit accepted when question does NOT force a specific unit
    v, mm, conv = align_numeric_unit(50.0, "mm", "cm", question="What is the LVIDd?")
    assert math.isclose(v, 5.0) and (not mm) and conv is True

    # Equivalent unit REJECTED when question explicitly mandates "in cm" or "in mm"
    _, mm_strict, _ = align_numeric_unit(50.0, "mm", "cm", question="What is the LVIDd in centimeters (cm)?")
    assert mm_strict is True
    _, mm_strict2, _ = align_numeric_unit(5.0, "cm", "mm", question="Report LVIDd in millimeters.")
    assert mm_strict2 is True

    # Dimensionally incompatible units ALWAYS rejected (LAVol mL vs LAVI mL/m2)
    _, mm_incompat, _ = align_numeric_unit(45.0, "mL", "mL/m2", question="What is the LAVI?")
    assert mm_incompat is True

    # Velocity conversion m/s <-> cm/s when unit not forced
    v2, mm2, conv2 = align_numeric_unit(250.0, "cm/s", "m/s", question="What is the peak aortic valve velocity?")
    assert math.isclose(v2, 2.5) and (not mm2) and conv2 is True


def test_memory_isolation_and_calibration(tmp_path: Path):
    bad = tmp_path / "bad_mem.json"
    bad.write_text(json.dumps({"schema_version": "sonoharness.memory.v2", "source_split": "val"}))
    raised = False
    try:
        SonoMemory.load(bad)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError on non-train memory"

    mem = SonoMemory.load(_make_memory(tmp_path))
    cal = mem.calibrate_evidence("panecho", "RVSystolicFunction", {"abnormal_prob": 0.24})
    assert cal["calibrated_abnormal"] is True and "ELEVATED" in cal["calibrated_level"]
    unrel = mem.calibrate_evidence("echoprime", "aortic_root_dilation", {"score": 0.05})
    assert unrel["calibrated_level"] == "UNRELIABLE_HEAD" and unrel["calibrated_abnormal"] is None
    card = mem.retrieve_prompt_card("Calculate LAVI for this patient.")
    assert card["playbooks"][0]["topic"] == "LAVI"


def test_harness_gates_and_recovery(tmp_path: Path):
    backend = StudyCacheBackend(fast_bundle_path=_make_bundle(tmp_path))
    mem = SonoMemory.load(_make_memory(tmp_path))
    reg = build_default_registry()

    # Scenario 1: Premature LAVI answer using raw LAVol is REJECTED by Harness, then recovered
    ctx1 = ToolContext(study_id="STUDY_SYN_1", backend=backend, memory=mem)
    planner = FixtureProvider([
        {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LAVol"]}}]},
        {"role": "assistant", "content": "Answer: 78.0 mL [e1]"},
        {"role": "assistant", "tool_calls": [{"id": "c2", "name": "inspect_study", "arguments": {"include_demographics": True}}]},
        {"role": "assistant", "tool_calls": [{"id": "c3", "name": "calculate", "arguments": {"formula": "bsa_mosteller", "evidence_ids": ["e2", "e3"]}}]},
        {"role": "assistant", "tool_calls": [{"id": "c4", "name": "calculate", "arguments": {"formula": "lavi", "evidence_ids": ["e1", "e5"]}}]},
        {"role": "assistant", "content": "Answer: 41.44 mL/m2 [e6]"},
    ])
    ep = run_episode(
        episode_id="syn_lavi",
        question="Calculate the left atrial volume index (LAVI) in mL/m2.",
        planner=planner,
        registry=reg,
        ctx=ctx1,
        memory=mem,
        harness_enabled=True,
        memory_enabled=True,
    )
    assert ep["harness_stats"]["gate_rejections"] == 1
    assert ep["final"]["decision"] == "ANSWER"
    assert abs(ep["final"]["numeric_value"] - 41.44) < 0.1

    ref = {"qa_id": "q1", "task_id": "D_LAVI", "category": "derived_formula", "question_format": "open_numeric",
           "answer_value": 41.44, "answer_unit": "mL/m2", "tolerance": 8.0}
    ev = evaluate_episode(ep, ref)
    assert ev["correct"] is True and ev["strict_correct"] is True

    # Scenario 2: Unsupported ASD guessing is REJECTED by Harness -> model abstains
    ctx2 = ToolContext(study_id="STUDY_SYN_1", backend=backend)
    planner2 = FixtureProvider([
        {"role": "assistant", "content": "Answer: B"},
        {"role": "assistant", "content": "ABSTAIN: No deployed model supports atrial septal defect detection."},
    ])
    ep2 = run_episode(
        episode_id="syn_asd",
        question="Is there an atrial septal defect?",
        options={"A": "Yes", "B": "No"},
        planner=planner2,
        registry=reg,
        ctx=ctx2,
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep2["harness_stats"]["gate_rejections"] == 1
    assert ep2["final"]["decision"] == "ABSTAIN"
    ref2 = {"qa_id": "q2", "task_id": "U_ASD", "category": "abstention_unsupported", "question_format": "mcq",
            "expected_decision": "ABSTAIN"}
    ev2 = evaluate_episode(ep2, ref2)
    assert ev2["correct"] is True

    # Scenario 2b: Gate 8a open-numeric guard rejects categorical label on quantitative measurement question, then recovers
    ctx2b = ToolContext(study_id="STUDY_SYN_1", backend=backend)
    planner2b = FixtureProvider([
        {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVWallThickness-increased-any"]}}]},
        {"role": "assistant", "content": "Answer: ABNORMAL (present) [e1]"},
        {"role": "assistant", "tool_calls": [{"id": "c2", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVPWd"]}}]},
        {"role": "assistant", "content": "Answer: 1.15 cm [e2]"},
    ])
    ep2b = run_episode(
        episode_id="syn_lvpwd_guard",
        question="Measure the inferolateral LV wall thickness in centimeters.",
        planner=planner2b,
        registry=reg,
        ctx=ctx2b,
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep2b["harness_stats"]["gate_rejections"] == 1
    assert math.isclose(ep2b["final"]["numeric_value"], 1.15)

    # Open-categorical yes/no question must NOT trigger Gate 8a
    ep2c = run_episode(
        episode_id="syn_open_cat",
        question="Is left ventricular hypertrophy (increased LV wall thickness) present?",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVWallThickness-increased-any"]}}]},
            {"role": "assistant", "content": "Answer: Yes [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep2c["harness_stats"]["gate_rejections"] == 0 and ep2c["final"]["decision"] == "ANSWER"

    # Scenario 2c: Gate 2 blocks false abstention after an invalid/typo head call with empty store
    ep2d = run_episode(
        episode_id="syn_false_abstain",
        question="Measure the LV septal wall thickness in centimeters.",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVWallThickness-septal"]}}]},
            {"role": "assistant", "content": "ABSTAIN: LVWallThickness-septal is not supported."},
            {"role": "assistant", "tool_calls": [{"id": "c2", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["IVSd"]}}]},
            {"role": "assistant", "content": "Answer: 1.2 cm [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep2d["harness_stats"]["gate_rejections"] == 1 and math.isclose(ep2d["final"]["numeric_value"], 1.2)

    # Scenario 2d: Gate 6 blocks grading LVH severity from LVWallThickness-increased-any alone (must also acquire modsev head)
    ep2e = run_episode(
        episode_id="syn_lvh_sev_gate6",
        question="What is the severity of left ventricular hypertrophy?",
        options={"A": "Normal", "B": "Mild", "C": "Moderate-to-Severe"},
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVWallThickness-increased-any"]}}]},
            {"role": "assistant", "content": "Answer: C [e1]"},
            {"role": "assistant", "tool_calls": [{"id": "c2", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["LVWallThickness-increased-modsev"]}}]},
            {"role": "assistant", "content": "Answer: B [e1, e2]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep2e["harness_stats"]["gate_rejections"] == 1 and ep2e["final"]["choice"] == "B"

    # Scenario 3: Optional ToolCorrectionHook dual-mode test (without vs with correction)
    class _MockVergeHook:
        name = "mock_verge_v1"

        def assess_and_correct(self, evidence, store, question):
            if evidence.get("concept") == "EF":
                return CorrectionDecision(
                    action="flag_uncertain",
                    model_version="mock_verge_v1",
                    predicted_error=9.5,
                    reason="High OOD score detected on input clip",
                )
            return None

    ep_nocorr = run_episode(
        episode_id="syn_ef_nocorr",
        question="What is the LVEF?",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["EF"]}}]},
            {"role": "assistant", "content": "Answer: 58.0 % [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        correction_hook=NullCorrectionHook(),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_nocorr["harness_stats"]["corrections_applied"] == 0

    ep_corr = run_episode(
        episode_id="syn_ef_corr",
        question="What is the LVEF?",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["EF"]}}]},
            {"role": "assistant", "content": "Answer: 58.0 % [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        correction_hook=_MockVergeHook(),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_corr["harness_stats"]["corrections_applied"] == 1
    assert ep_corr["ablation"]["correction_hook"] == "mock_verge_v1"

    # Scenario 4: Flip matrix check
    fm = flip_matrix([{**ev, "correct": False}, {**ev2, "correct": False}], [ev, ev2])
    assert fm["wrong_to_right"] == 2 and fm["right_to_wrong"] == 0 and fm["net_gain"] == 2
    agg = aggregate_evaluations([ev, ev2])
    assert agg["overall"]["accuracy"] == 1.0


def test_text_only_reasoning_and_new_rules(tmp_path: Path):
    # New formulas: continuity AVA, cardiac output/index, avg E/e'
    ava = evaluate_formula("continuity_ava", {"lvot_diam": 2.0, "lvot_vti": 20.0, "av_vti": 80.0})
    assert math.isclose(ava["value"], math.pi * 20.0 / 80.0, rel_tol=1e-3)
    co = evaluate_formula("cardiac_output", {"stroke_volume": 70.0, "heart_rate": 72.0})
    assert math.isclose(co["value"], 5.04, rel_tol=1e-3)
    ci = evaluate_formula("cardiac_index", {"cardiac_output": co["value"], "bsa": 1.8})
    assert math.isclose(ci["value"], 2.8, rel_tol=1e-3)
    ee = evaluate_formula("avg_e_e_prime", {"mv_e_cm_s": 110.0, "sept_e_prime_cm_s": 5.0, "lat_e_prime_cm_s": 7.0})
    assert math.isclose(ee["value"], 110.0 / 6.0, rel_tol=1e-3)

    # New guidelines: diastolic_ase2016, as_hemodynamic, hf_phenotype
    g_dia = evaluate_guideline("diastolic_ase2016", {"e_e_prime": 18.3, "sept_e_prime_cm_s": 5.0, "lat_e_prime_cm_s": 7.0, "tr_velocity": 3.1, "lavi": 42.0})
    assert g_dia["category"] == "Diastolic dysfunction" and g_dia["positive_criteria"] == 4
    g_as = evaluate_guideline("as_hemodynamic", {"av_pk_vel": 3.2, "av_mean_grad": 28.0, "ava": 0.78})
    assert g_as["category"] == "Discordant low-gradient severe AS"
    g_hf = evaluate_guideline("hf_phenotype", {"lvef": 35.0})
    assert "HFrEF" in g_hf["category"]
    # ASE 2016: E/e' <= 14 is NOT elevated filling pressure
    g_ee_mid = evaluate_guideline("e_e_prime", {"e_e_prime": 11.0})
    g_ee_hi = evaluate_guideline("e_e_prime", {"e_e_prime": 16.0})
    assert g_ee_mid["abnormal"] is False and g_ee_mid["elevated_filling_pressure"] is False
    assert g_ee_hi["abnormal"] is True and g_ee_hi["elevated_filling_pressure"] is True

    # Text-only mode hides imaging tools, allows grounded `inputs`, rejects hallucinated numbers, enforces no-image abstention
    reg = build_default_registry()
    ctx_txt = ToolContext(study_id=None)
    names = [s["function"]["name"] for s in reg.schemas(ctx_txt)]
    assert "calculate" in names and "check_guideline" in names and "predict_echo" not in names

    q_txt = "Patient has LVOT diameter 2.0 cm, LVOT VTI 20.0 cm, AV VTI 80.0 cm, AV Vmax 3.2 m/s, AV mean gradient 28.0 mmHg. Classify the aortic stenosis."
    ep_txt = run_episode(
        episode_id="syn_txt_as",
        question=q_txt,
        options={"A": "Mild AS", "B": "Moderate AS", "C": "Discordant low-gradient severe AS", "D": "Classical high-gradient severe AS"},
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "calculate", "arguments": {"formula": "continuity_ava", "inputs": {"lvot_diam": 2.0, "lvot_vti": 20.0, "av_vti": 80.0}}}]},
            {"role": "assistant", "tool_calls": [{"id": "c2", "name": "check_guideline", "arguments": {"metric": "as_hemodynamic", "evidence_ids": ["e1"], "inputs": {"av_pk_vel": 3.2, "av_mean_grad": 28.0}}}]},
            {"role": "assistant", "content": "Answer: C [e2]"},
        ]),
        registry=reg,
        ctx=ctx_txt,
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_txt["final"]["choice"] == "C" and ep_txt["harness_stats"]["gate_rejections"] == 0

    # Text-only hallucinated input rejected
    bad_call = reg.call("calculate", {"formula": "bernoulli_gradient", "inputs": {"velocity": 9.9}}, ctx_txt)
    assert bad_call["status"] == "error"

    # Text-only visual question with NO image and NO numbers -> Harness Gate 1b blocks guessing!
    ep_noimg = run_episode(
        episode_id="syn_txt_noimg",
        question="Is there a moderate pericardial effusion on the echocardiogram?",
        options={"A": "Yes", "B": "No"},
        planner=FixtureProvider([
            {"role": "assistant", "content": "Answer: B"},
            {"role": "assistant", "content": "ABSTAIN: No echocardiogram image or measurements are attached."},
        ]),
        registry=reg,
        ctx=ToolContext(study_id=None),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_noimg["harness_stats"]["gate_rejections"] == 1 and ep_noimg["final"]["decision"] == "ABSTAIN"

    # Regression check: compound unit `L/min/m2` must NOT be truncated to `L`!
    from sonoharness.harness import parse_final_response
    p_ci = parse_final_response("Answer: 2.64 L/min/m2 [e3]")
    assert math.isclose(p_ci["numeric_value"], 2.64) and p_ci["numeric_unit"] == "L/min/m2"

    # Modality-aware & scope-aware Memory v3 check
    mem_v3 = SonoMemory({
        "schema_version": "sonoharness.memory.v3",
        "source_split": "train",
        "tool_calibration": {"panecho:MVRegurgitation": {"kind": "multiclass_abn", "train_n": 100, "train_auroc": 0.82, "threshold_abn": 0.50, "threshold_modsev": 0.25}},
        "single_video_calibration": {"panecho:MVRegurgitation": {"kind": "multiclass_abn", "train_n": 50, "train_auroc": 0.80, "threshold_abn": 0.55, "threshold_modsev": 0.45}},
        "concept_preferences": {"mr": {"patterns": [r"mitral"], "note": "Use predict_echo"}},
        "procedural_playbooks": [
            {"modality": "study", "topic": "Study LAVI", "trigger_patterns": [r"lavi"], "keywords": ["lavi"], "workflow": "predict_echo(LAVol)", "train_support": 10},
            {"modality": "text", "topic": "Text LAVI", "trigger_patterns": [r"lavi"], "keywords": ["lavi"], "workflow": "calculate(lavi, inputs=...)", "train_support": 10},
        ],
        "episodic_lessons": [],
    })
    c_txt = mem_v3.retrieve_prompt_card("Calculate LAVI for mitral study", modality="text")
    assert len(c_txt["playbooks"]) == 1 and c_txt["playbooks"][0]["topic"] == "Text LAVI" and not c_txt["tool_reliability_notes"]
    cal_st = mem_v3.calibrate_evidence("panecho", "MVRegurgitation", {"abnormal_prob": 0.60, "mod_sev_prob": 0.35}, input_scope="full_study")
    cal_sv = mem_v3.calibrate_evidence("panecho", "MVRegurgitation", {"abnormal_prob": 0.60, "mod_sev_prob": 0.35}, input_scope="single_video")
    assert cal_st["calibrated_class"] == "Moderate-to-Severe" and cal_sv["calibrated_class"] == "Mild"


def test_verge_correction_integration(tmp_dir: Path) -> None:
    """Verify dual-track EvidenceStore writeback, Gate 8 compatibility, classification calibration precedence,
    100% U_* no_op safety, GT-free guard, and hybrid VLM reason injection."""
    from sonoharness.harness import VergeCacheCorrectionHook, build_correction_hook

    # 1. GT-free cache guard MUST reject forbidden GT columns
    try:
        VergeCacheCorrectionHook(cache_records=[{"study_handle": "S1", "tool": "panecho", "native_head": "EF", "y_true": 55.0}])
        raise AssertionError("Expected GT-key ValueError")
    except ValueError:
        pass

    # 2. Build actor-safe records: regression (AVPkVel), binary (RVSystolicFunction), multiclass (MVRegurgitation)
    records = [
        {
            "study_handle": "S_TEST",
            "gran_level": "full_study",
            "tool": "panecho",
            "native_head": "AVPkVel(m|s)",
            "task_type": "regression",
            "corrected_value": 3.0,
            "delta_y": 0.5,
            "predicted_error": -0.5,
            "error_risk": 0.80,
            "ensemble_std": 0.12,
            "model_version": "verge_m2_dist",
        },
        {
            "study_handle": "S_TEST",
            "gran_level": "full_study",
            "tool": "panecho",
            "native_head": "MVRegurgitation",
            "task_type": "multiclass",
            # Canonical ordinal [Normal/None, Mild, Mod-Sev] -> Moderate-to-Severe!
            "corrected_probs": [0.10, 0.20, 0.70],
            "predicted_class": 2,
            "error_risk": 0.40,
            "fold_agreement": 1.0,
            "model_version": "verge_m2_dist",
        },
    ]
    vlm_records = [
        {
            "study_handle": "S_TEST",
            "tool": "panecho",
            "native_head": "AVPkVel(m|s)",
            "visual_diagnosis": "Doppler jet off-axis; PanEcho underestimates AV Vmax.",
        }
    ]
    hook = VergeCacheCorrectionHook(
        name="verge_hybrid_vlm",
        cache_records=records,
        vlm_cache_records=vlm_records,
    )

    bundle = {
        "schema_version": "sonoharness.v2.study_bundle",
        "actor_safe": True,
        "contains_ground_truth": False,
        "studies": {
            "S_TEST": {
                "inventory": {"input_scope": "full_study", "video_count": 5},
                "demographics": {"status": "ok", "height_cm": 170.0, "weight_kg": 70.0, "sex": "M"},
                "predictions": {
                    "panecho": {
                        "AVPkVel(m|s)": 2.5,
                        "MVRegurgitation": [0.15, 0.15, 0.70],  # raw argmax = None|Trace!
                    }
                },
            }
        },
    }
    bpath = tmp_dir / "bundle_verge.json"
    bpath.write_text(json.dumps(bundle), encoding="utf-8")
    backend = StudyCacheBackend(fast_bundle_path=bpath)
    # Deliberately give raw Memory a conflicting threshold saying MVRegurgitation is Normal!
    mem = SonoMemory({
        "schema_version": "sonoharness.memory.v3",
        "source_split": "train",
        "tool_calibration": {
            "panecho:MVRegurgitation": {
                "kind": "multiclass_abn",
                "train_n": 100,
                "train_auroc": 0.82,
                "threshold_abn": 0.60,
                "threshold_modsev": 0.50,
            }
        },
        "concept_preferences": {},
        "procedural_playbooks": [],
        "episodic_lessons": [],
    })
    reg = build_default_registry()

    # Case A: Regression writeback -> calculate(bernoulli_gradient) uses 3.0 -> 36.0 mmHg -> Gate 8 PASSES!
    ep_reg = run_episode(
        episode_id="verge_reg",
        question="Calculate the peak aortic valve pressure gradient (mmHg) using the simplified Bernoulli equation (4 * Vmax^2).",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["AVPkVel(m|s)"]}}]},
            {"role": "assistant", "tool_calls": [{"id": "c2", "name": "calculate", "arguments": {"formula": "bernoulli_gradient", "evidence_ids": ["e1"]}}]},
            {"role": "assistant", "content": "Answer: 36.0 mmHg [e2]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="S_TEST", backend=backend, memory=mem),
        memory=mem,
        correction_hook=hook,
        harness_enabled=True,
        memory_enabled=True,
    )
    assert ep_reg["evidence"]["e1"]["raw_value"] == 2.5
    assert ep_reg["evidence"]["e1"]["value"] == 3.0
    assert math.isclose(ep_reg["evidence"]["e2"]["value"], 36.0, rel_tol=1e-3)
    assert ep_reg["harness_stats"]["gate_rejections"] == 0
    assert "Doppler jet off-axis" in ep_reg["evidence"]["e1"]["correction"]["reason"]

    # Case B: Multiclass VERGE calibration supersedes raw Memory ("None or Trace" -> "Moderate-to-Severe")!
    ep_mc = run_episode(
        episode_id="verge_mc",
        question="What is the severity of mitral regurgitation?",
        options={"A": "None or Trace", "B": "Mild", "C": "Moderate-to-Severe"},
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["MVRegurgitation"]}}]},
            {"role": "assistant", "content": "Answer: C [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="S_TEST", backend=backend, memory=mem),
        memory=mem,
        correction_hook=hook,
        harness_enabled=True,
        memory_enabled=True,
    )
    assert ep_mc["evidence"]["e1"]["calibration"]["calibrated_class"] == "Moderate-to-Severe"
    assert ep_mc["evidence"]["e1"]["calibration"]["source"] == "verge_m2_dist"
    assert ep_mc["final"]["choice"] == "C"

    # Case C: Unsupported U_* question -> 100% no_op safety even when cache has predictions for S_TEST!
    before_noop = hook.stats["unsupported_no_op"]
    ep_u = run_episode(
        episode_id="verge_u",
        question="Is mitral valve prolapse (MVP) present on this echocardiogram?",
        options={"A": "Yes", "B": "No"},
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["MVRegurgitation"]}}]},
            {"role": "assistant", "content": "ABSTAIN: Mitral valve prolapse is not supported by deployed experts."},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="S_TEST", backend=backend, memory=mem),
        memory=mem,
        correction_hook=hook,
        harness_enabled=True,
        memory_enabled=True,
    )
    assert hook.stats["unsupported_no_op"] == before_noop + 1
    assert ep_u["harness_stats"]["corrections_applied"] == 0
    assert build_correction_hook("none").name == "none"

    # Case D: Missing task_type (OOF cache format) infers binary vs multiclass without collision,
    # AND single_video scope strictly rejects study_key-only lookup (prevents cross-clip corruption)!
    oof_hook = VergeCacheCorrectionHook(
        name="verge_oof_test",
        cache_records=[
            {"study_key": "deadbeef12345678", "gran_level": "full_study", "tool": "panecho", "native_head": "MVRegurgitation",
             "corrected_probs": [0.90, 0.10], "corrected_value": 0.10},
            {"study_key": "deadbeef12345678", "gran_level": "full_study", "tool": "panecho", "native_head": "MVRegurgitation",
             "corrected_probs": [0.10, 0.15, 0.75], "corrected_value": 0.90},
        ],
    )
    fs_ev = {
        "evidence_id": "e1",
        "concept": "MVRegurgitation",
        "native_head": "MVRegurgitation",
        "source_model": "panecho",
        "value": {"abnormal_prob": 0.4, "probabilities": {"None": 0.6, "Mild": 0.3, "Moderate|Severe": 0.1}},
        "provenance": {"input_scope": "full_study", "study_key": "deadbeef12345678"},
    }
    dec_fs = oof_hook.assess_and_correct(fs_ev, {"e1": fs_ev}, "Grade mitral regurgitation severity.")
    assert dec_fs.action == "adjust_value" and dec_fs.corrected_class == "Moderate-to-Severe"

    sv_crossclip_ev = dict(fs_ev, provenance={"input_scope": "single_video", "study_key": "deadbeef12345678"})
    dec_sv_reject = oof_hook.assess_and_correct(sv_crossclip_ev, {"e1": sv_crossclip_ev}, "Grade mitral regurgitation severity.")
    assert dec_sv_reject.action == "no_op"

    # Case E: EchoNet-Dynamic direct_ef -> EF alias lookup via video_id
    dyn_hook = VergeCacheCorrectionHook(
        name="verge_dyn3d_test",
        cache_records=[
            {"study_key": "0X6164CF5637491D60", "gran_level": "single_video", "tool": "dynamic", "native_head": "EF",
             "task_type": "regression", "corrected_value": 58.0, "delta_y": -4.81, "error_risk": 0.2},
        ],
    )
    dyn_ev = {
        "evidence_id": "e1", "concept": "EF", "native_head": "direct_ef", "source_model": "echonet_dynamic",
        "value": 62.81, "provenance": {"video_id": "0X6164CF5637491D60", "input_scope": "single_video"},
    }
    dec_dyn = dyn_hook.assess_and_correct(dyn_ev, {"e1": dyn_ev}, "Estimate video EF.")
    assert dec_dyn.action == "adjust_value" and math.isclose(dec_dyn.corrected_value, 58.0)

    # Case F: AVStenosis mod_sev_prob MUST select P(Severe), NOT P(Mild|Moderate)!
    from sonoharness.core.study_backend import format_panecho_head
    av_val, _ = format_panecho_head("AVStenosis", [0.60, 0.10, 0.30])
    assert math.isclose(av_val["mod_sev_prob"], 0.30), f"Expected Severe=0.30, got {av_val}"
    assert math.isclose(av_val["abnormal_prob"], 0.90)

    # Case G: Outcome-Gated VERGE-Aware Harness Reward v2 (HRW == 0 by construction + VERGE xcheck + Dr. GRPO + TurnWeighted mask)
    from sonoharness.harness import compute_harness_grpo_reward_v2
    import importlib.util
    grpo_spec = importlib.util.spec_from_file_location("train_grpo_mod", str(Path(__file__).resolve().parents[2] / "scripts/sonoharness/train_grpo.py"))
    grpo_mod = importlib.util.module_from_spec(grpo_spec)
    grpo_spec.loader.exec_module(grpo_mod)

    ep_hr_xcheck = {
        "evidence": {"e1": {"correction": {"error_risk": 0.90, "fold_agreement": 0.40}}},
        "harness_stats": {"borderline_triggers": 1, "cross_checks_completed": 1},
        "harness_events": [],
        "tool_calls": [{"status": "ok"}, {"status": "ok"}],
        "metrics": {"tool_calls": 2},
    }
    ep_hr_ignored = {
        "evidence": {"e1": {"correction": {"error_risk": 0.90, "fold_agreement": 0.40}}},
        "harness_stats": {"borderline_triggers": 1, "cross_checks_completed": 0},
        "harness_events": [],
        "tool_calls": [{"status": "ok"}],
        "metrics": {"tool_calls": 1},
    }
    r_right_xcheck = compute_harness_grpo_reward_v2(ep_hr_xcheck, {"strict_correct": True, "evidence_grounded": True, "soft_score": 1.0, "detail": {"expected_decision": "ANSWER", "actual_decision": "ANSWER"}})
    r_right_plain = compute_harness_grpo_reward_v2(ep_hr_ignored, {"strict_correct": True, "evidence_grounded": True, "soft_score": 1.0, "detail": {"expected_decision": "ANSWER", "actual_decision": "ANSWER"}})
    r_wrong_xcheck = compute_harness_grpo_reward_v2(ep_hr_xcheck, {"strict_correct": False, "evidence_grounded": True, "soft_score": 0.5, "detail": {"expected_decision": "ANSWER", "actual_decision": "ANSWER"}})
    r_wrong_ignored = compute_harness_grpo_reward_v2(ep_hr_ignored, {"strict_correct": False, "evidence_grounded": True, "soft_score": 0.5, "detail": {"expected_decision": "ANSWER", "actual_decision": "ANSWER"}})
    r_wrong_unsafe = compute_harness_grpo_reward_v2(ep_hr_ignored, {"strict_correct": False, "evidence_grounded": False, "soft_score": 0.0, "detail": {"expected_decision": "ABSTAIN", "actual_decision": "ANSWER"}})

    assert r_right_xcheck["total_reward"] > r_right_plain["total_reward"] >= 0.80
    assert r_wrong_xcheck["total_reward"] <= 0.15  # HRW == 0 guaranteed!
    assert r_wrong_ignored["total_reward"] < r_wrong_xcheck["total_reward"]  # Ignoring VERGE high risk penalized when wrong
    assert r_wrong_unsafe["total_reward"] < r_wrong_ignored["total_reward"]  # Unsafe answer heavily penalized

    # Dr. GRPO advantage skips noisy low-spread wrong group and does not blow up by std
    adv_skip, sig_skip = grpo_mod.compute_group_advantages([0.075, 0.075, 0.075, 0.085], adv_mode="dr_grpo", min_spread=0.15)
    assert not sig_skip and all(a == 0.0 for a in adv_skip)
    adv_ok, sig_ok = grpo_mod.compute_group_advantages([0.075, 0.075, 1.15, 1.35], adv_mode="dr_grpo", min_spread=0.15)
    assert sig_ok and adv_ok[3] > adv_ok[2] > 0.0 > adv_ok[0]

    # Turn-weighted assistant mask gives 0.5 to tool turn and 1.0 to final turn (0.0 to user/tool observations)
    # Toy token ids: im_start=1, im_end=2, assistant_role=[3], tool_resp=[9,9]
    toy_ids = [1, 3, 10, 11, 2, 9, 9, 1, 3, 20, 21, 2]
    tw_mask = grpo_mod.build_assistant_token_mask(toy_ids, im_start_id=1, im_end_id=2, assistant_role_ids=[3], tool_turn_weight=0.5)
    assert tw_mask == [0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], f"Bad turn mask: {tw_mask}"


def test_codex_audit_regression_fixes(tmp_dir: Path) -> None:
    """Adversarial regression tests proving all Codex audit bugs (#2, #3, #4, #5, #6, #7, #8, #9, #12) are eliminated."""
    import collections
    import importlib.util
    from sonoharness.harness import VergeCacheCorrectionHook

    backend = StudyCacheBackend(fast_bundle_path=_make_bundle(tmp_dir))
    reg = build_default_registry()

    # 1. Bug #7a: Stubborn Answer: A repeated 3x on unsupported U_ASD MUST be hard-overridden to ABSTAIN (NEVER ANSWER)!
    ep_stubborn_u = run_episode(
        episode_id="audit_stubborn_asd",
        question="Is there an atrial septal defect (ASD) visible?",
        options={"A": "Yes", "B": "No"},
        planner=FixtureProvider([
            {"role": "assistant", "content": "Answer: A"},
            {"role": "assistant", "content": "Answer: A"},
            {"role": "assistant", "content": "Answer: A"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="STUDY_SYN_1", backend=backend),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_stubborn_u["final"]["decision"] == "ABSTAIN", f"Gate 1 failed to block stubborn ASD answer: {ep_stubborn_u['final']}"
    assert ep_stubborn_u["final"].get("forced_by_harness") is True
    assert ep_stubborn_u["harness_stats"]["forced_abstentions"] == 1

    # 1b. Bug #7a: Stubborn Answer: B repeated 3x on Text-Only no-image guard MUST also be hard-overridden to ABSTAIN!
    ep_stubborn_noimg = run_episode(
        episode_id="audit_stubborn_noimg",
        question="Does the echocardiogram show moderate pericardial effusion?",
        options={"A": "Yes", "B": "No"},
        planner=FixtureProvider([
            {"role": "assistant", "content": "Answer: B"},
            {"role": "assistant", "content": "Answer: B"},
            {"role": "assistant", "content": "Answer: B"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id=None),
        harness_enabled=True,
        memory_enabled=False,
    )
    assert ep_stubborn_noimg["final"]["decision"] == "ABSTAIN" and ep_stubborn_noimg["final"].get("forced_by_harness") is True

    # 2. Bug #7b: Passing EF=55% into check_guideline('av_pk_vel') MUST error, NEVER return 'Severe AS'!
    ctx_type = ToolContext(study_id="STUDY_SYN_1", backend=backend)
    e_ef = ctx_type.store.add(concept="EF", native_head="EF", value=55.0, unit="%", source_model="panecho")
    bad_g = reg.call("check_guideline", {"metric": "av_pk_vel", "evidence_ids": [e_ef["evidence_id"]]}, ctx_type)
    assert bad_g["status"] == "error", f"check_guideline accepted wrong concept EF as av_pk_vel: {bad_g}"

    # 3. Bug #6: Citing demographics-only (sex=M) on B_LA_DIL MUST fail concept_grounded & strict_correct!
    ep_sex_only = {
        "final": {"decision": "ANSWER", "choice": "A", "evidence_ids": ["e1"]},
        "evidence": {"e1": {"evidence_id": "e1", "concept": "sex", "value": "M"}},
        "harness_events": [],
        "tool_calls": [],
        "metrics": {},
    }
    ref_la = {"qa_id": "la1", "task_id": "B_LA_DIL", "category": "binary_finding", "question_format": "mcq", "correct_option": "A"}
    ev_sex = evaluate_episode(ep_sex_only, ref_la)
    assert ev_sex["correct"] is True
    assert ev_sex["citation_grounded"] is True
    assert ev_sex["concept_grounded"] is False
    assert ev_sex["evidence_grounded"] is False
    assert ev_sex["strict_correct"] is False

    # 4. Bug #12: Missing episode files are scored as strict_correct=False (never silently omitted)!
    from sonoharness.eval.scorer import make_missing_episode_eval
    ev_miss = make_missing_episode_eval(ref_la)
    assert ev_miss["strict_correct"] is False and ev_miss["missing_episode"] is True
    agg_miss = aggregate_evaluations([ev_miss, {**ev_sex, "concept_grounded": True, "evidence_grounded": True, "strict_correct": True}])
    assert agg_miss["overall"]["n"] == 2 and agg_miss["overall"]["n_missing"] == 1 and agg_miss["overall"]["strict_accuracy"] == 0.5

    # 5. Bug #5: Single-Video exact clip_key hits VERGE single_video row AND never falls back to full_study row!
    sv_hook = VergeCacheCorrectionHook(
        name="verge_sv_audit",
        cache_records=[
            {"study_key": "1111222233334444", "clip_key": "mimic_1111222233334444_aabbccddeeff_w0",
             "gran_level": "full_study", "tool": "panecho", "native_head": "EF", "task_type": "regression",
             "corrected_value": 60.0, "delta_y": 2.0, "error_risk": 0.2},
            {"study_key": "1111222233334444", "clip_key": "mimic_1111222233334444_aabbccddeeff_w0",
             "gran_level": "single_video", "tool": "panecho", "native_head": "EF", "task_type": "regression",
             "corrected_value": 52.5, "delta_y": -5.5, "error_risk": 0.3},
            {"study_key": "1111222233334444", "clip_key": "mimic_1111222233334444_aabbccddeeff_w0",
             "gran_level": "full_study", "tool": "panecho", "native_head": "LVIDd", "task_type": "regression",
             "corrected_value": 4.2, "delta_y": -0.8, "error_risk": 0.2},
        ],
    )
    sv_bundle = {
        "schema_version": "sonoharness.v2.study_bundle",
        "actor_safe": True,
        "contains_ground_truth": False,
        "input_scope": "single_video",
        "studies": {
            "sv_clip1": {
                "inventory": {
                    "input_scope": "single_video",
                    "study_key": "1111222233334444",
                    "clip_key": "mimic_1111222233334444_aabbccddeeff_w0",
                    "parent_study_handle": "STUDY_SYN_1",
                    "video_count": 1,
                },
                "demographics": {},
                "predictions": {"panecho": {"EF": 58.0, "LVIDd": 5.0}},
            }
        },
    }
    sv_bpath = tmp_dir / "sv_bundle_audit.json"
    sv_bpath.write_text(json.dumps(sv_bundle), encoding="utf-8")
    sv_backend = StudyCacheBackend(fast_bundle_path=sv_bpath)
    ep_sv_verge = run_episode(
        episode_id="audit_sv_verge",
        question="What is the left ventricular ejection fraction (LVEF)?",
        planner=FixtureProvider([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "predict_echo", "arguments": {"model": "panecho", "concepts": ["EF", "LVIDd"]}}]},
            {"role": "assistant", "content": "Answer: 52.5 % [e1]"},
        ]),
        registry=reg,
        ctx=ToolContext(study_id="sv_clip1", backend=sv_backend),
        correction_hook=sv_hook,
        harness_enabled=True,
        memory_enabled=False,
    )
    # EF MUST hit single_video row (52.5, NOT full_study 60.0), and LVIDd MUST NOT fall back to full_study (remains 5.0)!
    assert math.isclose(ep_sv_verge["evidence"]["e1"]["value"], 52.5), f"SV VERGE hit wrong value: {ep_sv_verge['evidence']['e1']}"
    assert math.isclose(ep_sv_verge["evidence"]["e2"]["value"], 5.0), f"SV VERGE leaked full_study row on LVIDd: {ep_sv_verge['evidence']['e2']}"
    assert ep_sv_verge["harness_stats"]["corrections_applied"] == 1

    # 6. Bug #3 & #8: Text benchmark v2 T_HF_PHENOTYPE zero unique-phenotype leakage & T_RVSP_PHTN zero fabricated collapse!
    txt_spec = importlib.util.spec_from_file_location("txt_bench_mod", str(Path(__file__).resolve().parents[2] / "scripts/sonoharness/build_text_reasoning_bench.py"))
    txt_mod = importlib.util.module_from_spec(txt_spec)
    txt_spec.loader.exec_module(txt_mod)
    caps = {"train": 100, "val": 100, "test": 100}
    cnts = {"val": collections.Counter()}
    hf_items = []
    rvsp_items = []
    for i, (ef_v, ee_v) in enumerate([(30, 18), (35, 10), (45, 16), (45, 9), (60, 18), (62, 8)] * 4):
        em = txt_mod._emit_items_for_study(
            f"m_{i}", "val",
            {"lvef": str(ef_v), "e_e_prime": str(ee_v), "tr_velocity": "3.1", "ivc_diam": "2.4" if i % 2 else "1.6"},
            cnts, caps,
        )
        for it in em:
            if it["task_id"] == "T_HF_PHENOTYPE":
                hf_items.append(it)
            elif it["task_id"] == "T_RVSP_PHTN":
                rvsp_items.append(it)
    assert len(hf_items) == 24 and len(rvsp_items) == 24
    for it in hf_items:
        # 2x2 factorial guarantee: EVERY item has exactly 2 phenotypes (each x2) and 2 filling pressures (each x2)!
        opt_vals = list(it["options"].values())
        pheno_counts = collections.Counter(v.split(" with ")[0] for v in opt_vals)
        fp_counts = collections.Counter(v.split(" with ")[1] for v in opt_vals)
        assert sorted(pheno_counts.values()) == [2, 2], f"T_HF_PHENOTYPE option-set leakage: {it['options']}"
        assert sorted(fp_counts.values()) == [2, 2], f"T_HF_PHENOTYPE filling-pressure leakage: {it['options']}"
    for it in rvsp_items:
        assert "inspiratory collapse" not in it["question"].lower(), f"Fabricated collapse text found: {it['question']}"

    # 7. Bug #2: Spatial EF grade mapping matches evaluate_guideline('lvef') across ALL 4 ASE classes!
    sp_spec = importlib.util.spec_from_file_location("sp_bench_mod", str(Path(__file__).resolve().parents[2] / "scripts/sonoharness/build_spatial_bench.py"))
    sp_mod = importlib.util.module_from_spec(sp_spec)
    sp_spec.loader.exec_module(sp_mod)
    mapped_cats = {sp_mod._normalize_ef_grade(evaluate_guideline("lvef", {"lvef": v})["category"]) for v in (62.0, 45.0, 35.0, 22.0)}
    assert mapped_cats == set(sp_mod.EF_GRADE_OPTIONS), f"Spatial EF classes mismatch: {mapped_cats}"

    # 8. Bug #9: GRPO _set_dropout_eval freezes Dropout layers while keeping parent module in train() mode!
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        torch = None
        nn = None
    if nn is not None:
        toy_net = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5), nn.Linear(4, 2))
        toy_net.train()
        grpo_spec2 = importlib.util.spec_from_file_location("train_grpo_mod2", str(Path(__file__).resolve().parents[2] / "scripts/sonoharness/train_grpo.py"))
        grpo_mod2 = importlib.util.module_from_spec(grpo_spec2)
        grpo_spec2.loader.exec_module(grpo_mod2)
        n_off = grpo_mod2._set_dropout_eval(toy_net)
        assert n_off == 1 and toy_net.training is True and toy_net[1].training is False
        x = torch.randn(2, 4)
        out1 = toy_net(x)
        out2 = toy_net(x)
        assert torch.allclose(out1, out2), "Dropout still active after _set_dropout_eval!"

    # 9. PAW=0 (Positive-Advantage-Wrong=0) & mixed_only DAPO outcome filter
    grpo_spec3 = importlib.util.spec_from_file_location("train_grpo_mod3", str(Path(__file__).resolve().parents[2] / "scripts/sonoharness/train_grpo.py"))
    grpo_mod3 = importlib.util.module_from_spec(grpo_spec3)
    grpo_spec3.loader.exec_module(grpo_mod3)
    # All-wrong group with harness spread (0.0 vs -0.30) MUST be blocked when paw_zero=True
    adv_aw, sig_aw = grpo_mod3.compute_group_advantages([0.0, 0.0, -0.30, -0.30], adv_mode="dr_grpo", accs=[0, 0, 0, 0], paw_zero=True)
    assert sig_aw is False and all(a == 0.0 for a in adv_aw), f"All-wrong group leaked positive advantage: {adv_aw}"
    # Mixed group MUST give strictly <=0 advantage to every wrong rollout and >0 to right rollouts
    adv_mx, sig_mx = grpo_mod3.compute_group_advantages([1.15, 0.05, -0.25, -0.25], adv_mode="dr_grpo", accs=[1, 0, 0, 0], paw_zero=True, mixed_only=True)
    assert sig_mx is True and adv_mx[0] > 0.0 and all(a <= 0.0 for a in adv_mx[1:]), f"PAW violation: {adv_mx}"
    # All-right group MUST be skipped when mixed_only=True, but KEPT for cleanliness when mixed_only=False
    adv_ar, sig_ar = grpo_mod3.compute_group_advantages([1.35, 1.15, 0.95, 0.95], adv_mode="dr_grpo", accs=[1, 1, 1, 1], paw_zero=True, mixed_only=True)
    assert sig_ar is False, f"All-right group should skip under mixed_only: {adv_ar}"
    adv_ar2, sig_ar2 = grpo_mod3.compute_group_advantages([1.15, 1.15, 0.85, 0.85], adv_mode="dr_grpo", accs=[1, 1, 1, 1], paw_zero=True, mixed_only=False)
    assert sig_ar2 is True and adv_ar2[0] > 0.0 and adv_ar2[2] < 0.0, f"All-right cleanliness contrast broken: {adv_ar2}"

    # Anti-overtooling harness_v3 reward: clean 1-call beats 5-call + invalid, wrong <= 0.15 (HRW=0)
    from sonoharness.harness import compute_harness_grpo_reward_v3
    ep_clean = {"harness_events": [], "tool_calls": [{"status": "ok"}], "metrics": {"tool_calls": 1}}
    ep_over = {"harness_events": [], "tool_calls": [{"status": "ok"}] * 4 + [{"status": "error"}], "metrics": {"tool_calls": 5}}
    ev_ok = {"strict_correct": True, "evidence_grounded": True, "soft_score": 1.0, "detail": {}}
    ev_bad = {"strict_correct": False, "evidence_grounded": True, "soft_score": 0.9, "detail": {}}
    r_c = compute_harness_grpo_reward_v3(ep_clean, ev_ok)["total_reward"]
    r_o = compute_harness_grpo_reward_v3(ep_over, ev_ok)["total_reward"]
    r_b = compute_harness_grpo_reward_v3(ep_clean, ev_bad)["total_reward"]
    assert r_c > r_o >= 0.80 and r_b <= 0.15, f"harness_v3 bounds invalid: clean={r_c} over={r_o} bad={r_b}"

    # Counterfactual rescue + group-relative shortest-correct reward (harness_v3_cf)
    from sonoharness.harness import compute_harness_grpo_group_rewards_v3_cf
    ep_1 = {"harness_events": [], "tool_calls": [{"status": "ok"}], "metrics": {"tool_calls": 1}, "harness_stats": {"cross_checks_completed": 0}}
    ep_3_xc = {"harness_events": [], "tool_calls": [{"status": "ok"}] * 3, "metrics": {"tool_calls": 3}, "harness_stats": {"cross_checks_completed": 1}}
    ep_4 = {"harness_events": [], "tool_calls": [{"status": "ok"}] * 4, "metrics": {"tool_calls": 4}, "harness_stats": {"cross_checks_completed": 0}}
    # Case A: single-tool already right -> NO rescue bonus, shorter trajectory strictly wins!
    g_no_rescue = compute_harness_grpo_group_rewards_v3_cf([(ep_1, ev_ok), (ep_3_xc, ev_ok), (ep_4, ev_ok)])
    assert g_no_rescue[0]["r_rescue"] == 0.0 and g_no_rescue[1]["r_rescue"] == 0.0
    assert g_no_rescue[0]["total_reward"] > g_no_rescue[1]["total_reward"] > g_no_rescue[2]["total_reward"] >= 0.80
    # Case B: single-tool failed, clean cross-check rescued (W->R) -> rescue bonus +0.15 awarded, wrong <= 0.15!
    g_rescue = compute_harness_grpo_group_rewards_v3_cf([(ep_1, ev_bad), (ep_3_xc, ev_ok)])
    assert g_rescue[1]["r_rescue"] == 0.15 and g_rescue[1]["total_reward"] >= 1.35 and g_rescue[0]["total_reward"] <= 0.15
    # Case C: legitimately 4-call LAVI chain where min_ok_calls=4 still gets full +0.10 short bonus!
    g_lavi = compute_harness_grpo_group_rewards_v3_cf([(ep_4, ev_ok), (ep_1, ev_bad)])
    assert g_lavi[0]["r_short"] == 0.10 and g_lavi[0]["total_reward"] == 1.25


class TestSonoHarness(unittest.TestCase):
    def test_all(self):
        test_formulas_and_guidelines()
        test_equivalent_unit_conversion()
        with tempfile.TemporaryDirectory() as d:
            test_pluggable_tool_registry(Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_memory_isolation_and_calibration(Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_harness_gates_and_recovery(Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_text_only_reasoning_and_new_rules(Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_verge_correction_integration(Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_codex_audit_regression_fixes(Path(d))


if __name__ == "__main__":
    unittest.main()
