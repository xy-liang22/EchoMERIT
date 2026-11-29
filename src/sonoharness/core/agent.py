"""Clean multi-turn native tool-calling Coordinator loop for SonoHarness.

Standard multi-turn conversation (system -> user -> assistant(tool_calls) -> tool -> ... -> assistant(final)),
decoupled cleanly across pluggable ToolRegistry, VerificationHarness, SonoMemory, and optional ToolCorrectionHook.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any

from ..harness.correction import ToolCorrectionHook
from ..harness.verifier import VerificationHarness, parse_final_response
from ..memory.store import SonoMemory
from ..tools.base import ToolContext, ToolRegistry

SYSTEM_WITH_TOOLS = """You are a clinical echocardiography reasoning agent. Answer the clinical question accurately using ONLY evidence acquired from your tools on this study.

Rules:
1. Acquire grounded visual evidence with `predict_echo` (or `run_specialist` for frame/video mask or landmark tasks). Use `list_capabilities` if unsure which model/head covers a clinical concept. Only call `inspect_study(include_demographics=True)` when height, weight, BSA, or sex is actually needed.
2. For derived quantities (LAVI, fractional shortening, RWT, LV mass, LV mass index, stroke volume, Bernoulli gradient, cm-to-mm), ALWAYS call `calculate` on acquired evidence IDs — never compute mentally or substitute raw LAVol (mL) for LAVI (mL/m2).
3. Call `check_guideline` ONLY on quantitative numeric measurements (e.g., EF, LAVI, LVIDd, IVSd/LVPWd, LVMI+RWT, AVPkVel, RVSP, TVPkGrad, TAPSE, AORoot, E/e'). Do NOT call `check_guideline` on classification heads (valve regurgitation, chamber size, systolic function, wall motion, effusion) — answer directly from `predict_echo` evidence.
4. For composite questions covering multiple chambers or valves, acquire evidence for EVERY asked component.
5. If a visual head includes a Train-calibrated interpretation (`calibration`), follow the calibrated decision/tier over naive 0.50 raw probability thresholding, and avoid calling low-reliability heads.
6. If NO registered tool supports the requested clinical concept (e.g., ASD/PFO, mitral valve prolapse, pulmonic valve, intracardiac mass/thrombus, coarctation, paravalvular leak), start your final response with `ABSTAIN:` and explain what capability is missing. Do NOT guess.
7. Once you have sufficient evidence, stop calling tools and answer concisely citing supporting evidence IDs in square brackets, e.g. [e1]:
   - For multiple-choice questions, end clearly with: `Answer: <LETTER> [eX]`
   - For open-ended numeric questions, end clearly with: `Answer: <VALUE> <UNIT> [eX]`
   - For open-ended yes/no or categorical questions, end clearly with: `Answer: <CONCISE_LABEL> [eX]`"""

SYSTEM_NO_TOOLS = """You are a clinical echocardiography assistant. Answer the clinical question concisely.
- For multiple-choice questions, end clearly with: `Answer: <LETTER>`
- For open-ended numeric questions, end clearly with: `Answer: <VALUE> <UNIT>`
- If the question cannot be answered without imaging evidence, start with `ABSTAIN:`."""

SYSTEM_TEXT_TOOLS = """You are a clinical echocardiography reasoning agent. No echocardiogram study or video is attached; answer using ONLY the clinical values stated in the question and your deterministic `calculate` / `check_guideline` tools.

Rules:
1. Never compute derived formulas (BSA, LAVI, LV mass, LVMI, RWT, FS, continuity AVA, Bernoulli gradient, RVSP, cardiac output/index, average E/e') mentally — ALWAYS call `calculate` using the exact values from the question (`inputs`) or prior `evidence_ids`.
2. ALWAYS call `check_guideline` to apply ASE/EACVI/ACC clinical thresholds (e.g., `diastolic_ase2016`, `lv_geometry`, `as_hemodynamic`, `hf_phenotype`, `lavi`, `lvef`, `rvsp`, `ao_root`, `tapse`).
3. If the question asks for visual echocardiographic findings (e.g., pericardial effusion, valve regurgitation, wall motion, chamber size) when NO image is attached and NO relevant numbers are provided in text, start your final response with `ABSTAIN:` explaining that no echocardiogram image is provided. Do NOT guess.
4. Once all calculations and guideline checks are complete, answer concisely citing supporting evidence IDs in square brackets, e.g. [e1]:
   - For multiple-choice questions: `Answer: <LETTER> [eX]`
   - For open-ended numeric questions: `Answer: <VALUE> <UNIT> [eX]`
   - For open-ended categorical questions: `Answer: <CONCISE_LABEL> [eX]`"""


def format_user_message(
    question: str,
    *,
    study_id: str | None = None,
    options: dict[str, str] | None = None,
    spatial_hint: str | None = None,
    memory_block: str | None = None,
) -> str:
    parts = []
    if study_id:
        parts.append(f"Study Handle: {study_id}")
    if spatial_hint:
        parts.append(f"Input Asset: {spatial_hint}")
    parts.append(f"Question: {question}")
    if options:
        opt_lines = [f"  {k}. {v}" for k, v in sorted(options.items())]
        parts.append("Options:\n" + "\n".join(opt_lines))
    if memory_block:
        parts.append("--- Retrieved Clinical Experience Memory ---\n" + memory_block)
    return "\n\n".join(parts)


SYSTEM_LLM_VERIFIER = """You are a strict clinical echocardiography verification reviewer auditing a candidate answer from an agent before it is released.
Check the candidate answer against the question, options (if any), and the acquired tool evidence below:
1. Unsupported concept check: No deployed echo tool supports ASD/PFO (interatrial septum), mitral valve prolapse (MVP), pulmonic valve disease, intracardiac mass/thrombus/vegetation, aortic coarctation, or paravalvular leak. If the question asks about any of these, the candidate MUST output `ABSTAIN:` (not guess).
2. Completeness check: If the question asks for a derived measurement (LAVI, FS, RWT, LV mass, LVMI, Bernoulli gradient, stroke volume, cm-to-mm), ASE guideline grading (LAVI, LVEF, TAPSE, AVPkVel, LV geometry, RVSP), or multiple chambers/valves (composite), verify that ALL required calculations/guidelines/components appear in the acquired tool evidence.
3. Grounding & unit fidelity check: Verify the candidate cites valid acquired evidence IDs [eX], matches the requested unit (e.g., cm vs mm, mL/m2 vs mL), and matches the calibrated/corrected finding in the evidence without contradicting it.

Respond in this EXACT concise format:
VERDICT: PASS
(if all checks pass)
OR:
VERDICT: FAIL
Issues: <brief list of concrete missing tools, wrong units, missing citations, or unsupported-concept violations>
Next step: <exact corrective action>"""


def _format_evidence_for_verifier(store: dict[str, dict[str, Any]], tool_log: list[dict[str, Any]]) -> str:
    if not store:
        return "(No tool evidence acquired yet.)"
    lines = []
    for eid, rec in store.items():
        val = rec.get("value")
        unit = rec.get("unit") or ""
        src = rec.get("source_model") or rec.get("tool") or ""
        cal = rec.get("calibration")
        cal_s = f" | cal={cal.get('summary')}" if isinstance(cal, dict) and cal.get("summary") else ""
        lines.append(f"- [{eid}] {rec.get('concept')} ({src}): {json.dumps(val, ensure_ascii=False)} {unit}{cal_s}".strip())
    if tool_log:
        errs = [f"{t['tool']}({t['status']})" for t in tool_log if t.get("status") != "ok"]
        if errs:
            lines.append(f"Tool errors encountered: {', '.join(errs)}")
    return "\n".join(lines)


def _run_llm_verifier(
    planner: Any,
    *,
    question: str,
    options: dict[str, str] | None,
    response_text: str,
    store: dict[str, dict[str, Any]],
    tool_log: list[dict[str, Any]],
    turn: int,
) -> tuple[bool, str, dict[str, Any]]:
    opt_block = ""
    if options:
        opt_block = "\nOptions:\n" + "\n".join(f"  {k}. {v}" for k, v in sorted(options.items()))
    user_content = (
        f"Question: {question}{opt_block}\n\n"
        f"Acquired Tool Evidence:\n{_format_evidence_for_verifier(store, tool_log)}\n\n"
        f"Candidate Agent Response:\n{response_text.strip()}\n\n"
        f"Audit this candidate response and output `VERDICT: PASS` or `VERDICT: FAIL`."
    )
    v_msgs = [
        {"role": "system", "content": SYSTEM_LLM_VERIFIER},
        {"role": "user", "content": user_content},
    ]
    msg, cost = planner.generate(v_msgs, [], turn)
    txt = (msg.get("content") or "").strip()
    passed = bool(
        (txt.upper().startswith("VERDICT: PASS") or "VERDICT: PASS" in txt.upper())
        and "VERDICT: FAIL" not in txt.upper()
    )
    return passed, txt, cost


def run_episode(
    *,
    episode_id: str,
    question: str,
    planner: Any,
    registry: ToolRegistry,
    ctx: ToolContext,
    options: dict[str, str] | None = None,
    spatial_hint: str | None = None,
    memory: SonoMemory | None = None,
    correction_hook: ToolCorrectionHook | None = None,
    tools_enabled: bool = True,
    harness_enabled: bool = True,
    memory_enabled: bool = True,
    memory_mode: str = "full",
    llm_verifier_enabled: bool = False,
    max_turns: int = 8,
    max_tool_calls: int = 12,
) -> dict[str, Any]:
    """Execute one clean multi-turn episode with exact ablation toggles."""
    t_start = time.perf_counter()
    ctx.extra["question"] = question
    is_text_only = (ctx.study_id is None) and (not ctx.spatial_assets)
    modality = "text" if is_text_only else "study"
    if not is_text_only and ctx.backend and ctx.study_id:
        try:
            if ctx.backend.get_inventory(ctx.study_id).get("input_scope") == "single_video":
                modality = "single_video"
        except Exception:
            pass
    if memory_mode not in {"full", "cal_only", "playbook_only"}:
        raise ValueError(f"Unsupported memory_mode: {memory_mode}")
    active_memory = memory if (memory_enabled and memory is not None) else None
    # Sublayer split:
    # - full: both tool-level calibration statistics and authored prompt-card playbooks/lessons
    # - cal_only: ONLY tool-level fitted calibration statistics (zero prompt-card text)
    # - playbook_only: ONLY authored prompt-card playbooks/lessons/routing priors (zero fitted calibration stats)
    ctx.memory = active_memory if (active_memory is not None and memory_mode in {"full", "cal_only"}) else None

    if active_memory is not None and memory_mode in {"full", "playbook_only"}:
        memory_card = active_memory.retrieve_prompt_card(question, modality=modality)
        memory_block = active_memory.format_prompt_block(memory_card)
    else:
        memory_card = None
        memory_block = None

    harness = VerificationHarness(
        enabled=harness_enabled,
        max_gate_rejections=2,
        correction_hook=correction_hook if harness_enabled else None,
        text_only_mode=is_text_only,
    )
    tool_schemas = registry.schemas(ctx) if tools_enabled else []

    sys_prompt = SYSTEM_NO_TOOLS if not tools_enabled else (SYSTEM_TEXT_TOOLS if is_text_only else SYSTEM_WITH_TOOLS)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": format_user_message(
                question,
                study_id=ctx.study_id,
                options=options,
                spatial_hint=spatial_hint,
                memory_block=memory_block,
            ),
        },
    ]

    tool_log: list[dict[str, Any]] = []
    seen_calls: dict[str, int] = {}
    metrics = {
        "turns": 0,
        "tool_calls": 0,
        "invalid_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "planner_seconds": 0.0,
        "tool_seconds": 0.0,
        "gpu_seconds": 0.0,
        "verifier_calls": 0,
        "verifier_rejections": 0,
        "verifier_seconds": 0.0,
    }

    final_parsed: dict[str, Any] | None = None
    controller_stop = False
    llm_verifier_rejections = 0

    for turn in range(max_turns):
        metrics["turns"] += 1
        try:
            msg, cost = planner.generate(messages, tool_schemas, turn)
        except Exception as err:
            controller_stop = True
            final_parsed = {
                "decision": "ABSTAIN",
                "reason": f"Planner generation error: {type(err).__name__}: {str(err)[:180]}",
                "evidence_ids": [],
                "raw_text": "",
            }
            break

        usage = cost.get("usage") or {}
        metrics["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
        metrics["completion_tokens"] += int(usage.get("completion_tokens", 0))
        metrics["planner_seconds"] += float(cost.get("seconds", 0.0))

        clean_msg = {
            k: v
            for k, v in msg.items()
            if k in {"role", "content", "tool_calls", "reasoning_content"} and v is not None
        }
        messages.append(clean_msg)

        calls = msg.get("tool_calls") or []
        if not calls or not tools_enabled:
            if llm_verifier_enabled and (not harness_enabled) and tools_enabled and llm_verifier_rejections < 2 and turn < max_turns - 1:
                try:
                    v_pass, v_txt, v_cost = _run_llm_verifier(
                        planner,
                        question=question,
                        options=options,
                        response_text=msg.get("content") or "",
                        store=ctx.store.records,
                        tool_log=tool_log,
                        turn=turn,
                    )
                    v_usage = v_cost.get("usage") or {}
                    metrics["prompt_tokens"] += int(v_usage.get("prompt_tokens", 0))
                    metrics["completion_tokens"] += int(v_usage.get("completion_tokens", 0))
                    metrics["verifier_calls"] += 1
                    metrics["verifier_seconds"] += float(v_cost.get("seconds", 0.0))
                    metrics["planner_seconds"] += float(v_cost.get("seconds", 0.0))
                    harness.events.append({
                        "stage": "llm_verifier",
                        "status": "PASS" if v_pass else "FAIL",
                        "feedback": v_txt[:300],
                    })
                    if not v_pass:
                        llm_verifier_rejections += 1
                        metrics["verifier_rejections"] += 1
                        messages.append({
                            "role": "user",
                            "content": f"[LLM VERIFIER AUDIT FAILED — FIX BEFORE ANSWERING]\n{v_txt}",
                        })
                        continue
                except Exception as v_err:
                    harness.events.append({
                        "stage": "llm_verifier",
                        "status": "ERROR",
                        "feedback": f"{type(v_err).__name__}: {str(v_err)[:160]}",
                    })
            gate = harness.verify_final_answer(
                question=question,
                options=options,
                response_text=msg.get("content") or "",
                store=ctx.store.records,
                tool_history=tool_log,
                allow_retry=(turn < max_turns - 1),
            )
            if gate["status"] == "FAIL" and turn < max_turns - 1:
                feedback_lines = ["[HARNESS VERIFICATION FAILED — FIX BEFORE ANSWERING]"]
                for iss in gate.get("issues", []):
                    feedback_lines.append(f"- Issue: {iss}")
                for g in gate.get("guidance", []):
                    feedback_lines.append(f"- Next step: {g}")
                messages.append({"role": "user", "content": "\n".join(feedback_lines)})
                continue
            final_parsed = gate["parsed"]
            break

        for call in calls:
            cname = call["name"]
            cargs = call.get("arguments") or {}
            cid = call.get("id") or f"call_{turn}_{len(tool_log)}"
            sig = json.dumps([cname, cargs], sort_keys=True)
            seen_calls[sig] = seen_calls.get(sig, 0) + 1

            if metrics["tool_calls"] >= max_tool_calls:
                obs = {
                    "status": "error",
                    "error": "Tool call budget exhausted; stop calling tools and provide your final Answer or ABSTAIN now.",
                }
                metrics["invalid_calls"] += 1
            elif seen_calls[sig] > 1:
                obs = {
                    "status": "error",
                    "error": "Identical tool call was already executed earlier; reuse the existing evidence and provide your final Answer now.",
                }
                metrics["invalid_calls"] += 1
            else:
                obs = registry.call(cname, cargs, ctx)
                metrics["tool_calls"] += 1
                metrics["tool_seconds"] += float(obs.get("wall_seconds", 0.0))
                metrics["gpu_seconds"] += float(obs.get("gpu_seconds", 0.0))
                if obs.get("status") != "ok":
                    metrics["invalid_calls"] += 1

            h_note = harness.verify_tool_step(cname, cargs, obs, ctx.store.records, question)
            if h_note is not None:
                obs["harness"] = h_note

            tool_log.append({
                "turn": turn,
                "tool": cname,
                "arguments": copy.deepcopy(cargs),
                "status": obs.get("status"),
                "evidence_ids": [e["evidence_id"] for e in obs.get("evidence", [])],
                "harness_status": h_note.get("status") if h_note else None,
            })

            compact_obs = _compact_tool_observation(obs)
            messages.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": cname,
                "content": json.dumps(compact_obs, ensure_ascii=False),
            })

    # Graceful final synthesis turn if tool turns exhausted while evidence already exists
    if final_parsed is None and tools_enabled and ctx.store.records:
        messages.append({
            "role": "user",
            "content": "Tool budget reached. Stop calling tools and immediately provide your concise final Answer citing acquired evidence IDs (e.g. Answer: B [e1]), or ABSTAIN if unsupported.",
        })
        try:
            metrics["turns"] += 1
            msg, cost = planner.generate(messages, [], max_turns)
            usage = cost.get("usage") or {}
            metrics["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
            metrics["completion_tokens"] += int(usage.get("completion_tokens", 0))
            metrics["planner_seconds"] += float(cost.get("seconds", 0.0))
            clean_msg = {k: v for k, v in msg.items() if k in {"role", "content"} and v is not None}
            messages.append(clean_msg)
            gate = harness.verify_final_answer(
                question=question,
                options=options,
                response_text=msg.get("content") or "",
                store=ctx.store.records,
                tool_history=tool_log,
                allow_retry=False,
            )
            final_parsed = gate["parsed"]
        except Exception:
            pass

    if final_parsed is None:
        controller_stop = True
        last_text = next(
            (m.get("content") for m in reversed(messages) if m.get("role") == "assistant" and m.get("content")),
            "",
        )
        if last_text:
            final_parsed = parse_final_response(last_text, options)
        else:
            final_parsed = {"decision": "ABSTAIN", "reason": "Turn budget exhausted", "evidence_ids": [], "raw_text": ""}

    metrics["wall_seconds"] = round(time.perf_counter() - t_start, 3)
    metrics["planner_seconds"] = round(metrics["planner_seconds"], 3)
    metrics["verifier_seconds"] = round(metrics["verifier_seconds"], 3)
    metrics["tool_seconds"] = round(metrics["tool_seconds"], 4)
    metrics["gpu_seconds"] = round(metrics["gpu_seconds"], 4)

    return {
        "schema_version": "sonoharness.v2.episode",
        "episode_id": episode_id,
        "study_id": ctx.study_id,
        "question": question,
        "options": options,
        "ablation": {
            "tools_enabled": tools_enabled,
            "enabled_tools": [t["function"]["name"] for t in tool_schemas],
            "harness_enabled": harness_enabled,
            "memory_enabled": memory_enabled,
            "memory_mode": memory_mode if memory_enabled else "none",
            "llm_verifier_enabled": llm_verifier_enabled,
            "correction_hook": getattr(correction_hook, "name", None) if (harness_enabled and correction_hook) else None,
        },
        "planner": getattr(planner, "metadata", {"backend": "unknown"}),
        "memory_card": memory_card,
        "tool_schemas": tool_schemas,
        "messages": messages,
        "tool_calls": tool_log,
        "evidence": ctx.store.records,
        "harness_events": harness.events,
        "harness_stats": {
            "gate_rejections": harness.gate_rejections,
            "borderline_triggers": harness.borderline_triggers,
            "cross_checks_completed": harness.cross_checks_completed,
            "conflicts_detected": harness.conflicts_detected,
            "corrections_applied": harness.corrections_applied,
            "forced_abstentions": harness.forced_abstentions,
        },
        "final": final_parsed,
        "controller_stop": controller_stop,
        "metrics": metrics,
    }


def _compact_tool_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Keep tool observations crisp and readable for the LLM while retaining full records in Episode."""
    out: dict[str, Any] = {"status": obs.get("status")}
    for k in ("error", "study_inventory", "demographics_note", "data", "unsupported_requested", "harness"):
        if k in obs and obs[k] is not None:
            out[k] = obs[k]
    if "evidence" in obs and obs["evidence"]:
        ev_list = []
        for e in obs["evidence"]:
            val_display = e["value"]
            cal = e.get("calibration")
            if isinstance(val_display, dict) and isinstance(cal, dict) and cal.get("calibrated_class"):
                val_display = {k: v for k, v in val_display.items() if k != "top_class"}
                val_display["calibrated_class"] = cal["calibrated_class"]
            item: dict[str, Any] = {
                "id": e["evidence_id"],
                "concept": e["concept"],
                "value": val_display,
            }
            if e.get("unit"):
                item["unit"] = e["unit"]
            if e.get("source_model"):
                item["source"] = e["source_model"]
            if cal:
                item["calibration"] = cal["summary"]
            ev_list.append(item)
        out["evidence"] = ev_list
    return out


# Backward-compatible alias
run_episode_v2 = run_episode
